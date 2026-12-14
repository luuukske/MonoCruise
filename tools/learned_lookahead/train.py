"""Scene lookahead trainer (GPU): left-right mirroring, humans weighted over AI, K modes.

usage:
  python tools/learned_lookahead/train.py train <ds_dir> <model.pt> [holdout|all]
  python tools/learned_lookahead/train.py eval <ds_dir> <model.pt> <older.npz|-> [out.json]
env: LE_K (6), LE_HID (768), LE_LAYERS (4), LE_EPOCHS (24), LE_MIRROR (1), LE_AIW (0.3), LE_NOHIST etc.
"""
import sys
import os
import glob
import json
import numpy as np
SCR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCR)
import features as F

K = int(os.environ.get("LE_K", "6"))
HID = int(os.environ.get("LE_HID", "768"))
LAYERS = int(os.environ.get("LE_LAYERS", "4"))
ND = F.ND
COL = {c: i for i, c in enumerate(("is_ego", "is_tmp", "has_route", "lc", "dpsi", "slow_ahead", "signed", "branch",
                                   "v", "switched", "truck", "drive"))}
SHAPE0 = 9 + 7 + 1 + 11


def load(ds_dir):
    parts = sorted(glob.glob(os.path.join(ds_dir, "part*.npz")))
    d = [np.load(p) for p in parts]
    def cat(k):
        return np.concatenate([x[k] for x in d])
    out = dict(X=cat("X"), Y=cat("Y"), M=cat("M"), B=cat("B"), META=cat("META"), clip=cat("clip"), test=cat("test"))
    if os.environ.get("LE_ZERO_DRIVE") == "1":
        out["X"][:, -1] = 0
        out["META"][:, COL["drive"]] = 0
    return out


class SceneNet:
    pass


def _scene_net(nin, k, d=256, depth=3, heads=4):
    """Tokens from the flat feature vector: the subject, lane slots, nearby vehicles, alternative routes, history."""
    import torch
    nn = torch.nn
    base = F.N_BASE
    self_cols = list(range(0, 68)) + list(range(base, base + 7)) + [F.N_FEAT - 1]
    groups = [("slot", 68, 5, 5), ("veh", F._SET0, F.N_SET, 7), ("alt", F._ALT0, F.N_ALT, 1 + len(F.ALT_D)),
              ("hist", F._HIST0, len(F.LAGS), 7)]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("self_cols", torch.tensor(self_cols))
            self.self_in = nn.Sequential(nn.Linear(len(self_cols), d), nn.GELU(), nn.Linear(d, d))
            self.tok_in = nn.ModuleDict({g: nn.Sequential(nn.Linear(w, d), nn.GELU(), nn.Linear(d, d))
                                         for g, _, _, w in groups})
            self.pos = nn.ParameterDict({g: nn.Parameter(torch.zeros(n, d)) for g, _, n, _ in groups})
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=float(os.environ.get("LE_DROPOUT", "0")), batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, depth)
            self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 2 * d), nn.GELU(),
                                      nn.Linear(2 * d, k * ND * 2 + k))

        def forward(self, x):
            s = self.self_in(x[:, self.self_cols])
            toks, pads = [s[:, None]], [torch.zeros(len(x), 1, dtype=torch.bool, device=x.device)]
            for g, c0, n, w in groups:
                blk = x[:, c0:c0 + n * w].reshape(len(x), n, w)
                toks.append(self.tok_in[g](blk) + self.pos[g][None])
                pads.append(blk[:, :, 0] < 0.5 if g != "slot" else blk[:, :, 0] < 0.5)
            h = self.enc(torch.cat(toks, 1), src_key_padding_mask=torch.cat(pads, 1))
            return self.head(torch.cat([h[:, 0], s], 1))
    return Net()


def net_for(nin, k=None, hid=None, layers=None):
    import torch
    k, hid, layers = k or K, hid or HID, layers or LAYERS
    if os.environ.get("LE_ARCH") == "scene":
        return _scene_net(nin, k)
    p = float(os.environ.get("LE_DROPOUT", "0"))
    drop = [torch.nn.Dropout(p)] if p > 0 else []
    mods = [torch.nn.Linear(nin, hid), torch.nn.GELU(), *drop]
    for _ in range(layers - 1):
        mods += [torch.nn.Linear(hid, hid), torch.nn.GELU(), *([torch.nn.Dropout(p)] if p > 0 else [])]
    return torch.nn.Sequential(*mods, torch.nn.Linear(hid, k * ND * 2 + k))


ANCH = None          # (KA, ND, 2) anchor paths when classes are fixed, else None (free modes)
CLSW = float(os.environ.get("LE_CLSW", "0.2"))


def split(out, k):
    prof = out[:, :k * ND * 2].reshape(-1, k, ND, 2) * 3.0
    if ANCH is not None:
        prof = prof + ANCH[None]
    return prof, out[:, k * ND * 2:]


def kmeans_anchors(Y, M, n, dev, iters=40):
    """Path classes: k-means on samples whose truth reaches 100 m, mirrored copies included."""
    import torch
    full = M[:, 7] > 0
    y = torch.tensor(Y[full], device=dev)
    y = torch.cat([y, y * torch.tensor([1.0, -1.0], device=dev)], 0)
    g = torch.Generator(device="cpu").manual_seed(0)
    flat = y[:, :8].reshape(len(y), -1)
    c = flat[torch.randperm(len(flat), generator=g)[:n].to(dev)].clone()
    for _ in range(iters):
        lab = torch.cdist(flat, c).argmin(1)
        for i in range(n):
            s = lab == i
            if s.any():
                c[i] = flat[s].mean(0)
    lab = torch.cdist(flat, c).argmin(1)
    A = torch.zeros(n, ND, 2, device=dev)
    for i in range(n):
        A[i] = y[lab == i].mean(0) if (lab == i).any() else 0.0
    return A


def loss_fn(out, Y, M, W, k):
    import torch
    prof, logit = split(out, k)
    err = torch.nn.functional.huber_loss(prof, Y[:, None].expand_as(prof), reduction="none", delta=1.0).sum(-1)
    err = (err * M[:, None, :]).sum(-1) / M.sum(-1, keepdim=True).clamp(min=1e-3)
    if ANCH is None:
        win = err.argmin(1)
    else:
        da = ((ANCH[None] - Y[:, None]) ** 2).sum(-1)
        win = ((da * M[:, None, :]).sum(-1) / M.sum(-1, keepdim=True).clamp(min=1e-3)).argmin(1)
    reg = err.gather(1, win[:, None]).squeeze(1)
    cls = torch.nn.functional.cross_entropy(logit, win, reduction="none")
    return ((reg + CLSW * cls) * W).sum() / W.sum()


def train_mask(META, Y, M):
    near = [i for i, dist in enumerate(F.D) if dist <= 60.0]
    big = ((np.abs(Y[:, near, 1]) > 1.75) & (M[:, near] > 0)).any(1)
    avoid = (META[:, COL["slow_ahead"]] > 0) & (META[:, COL["signed"]] == 0) & big
    return ~avoid


class Mirror:
    """Left-right mirror of a GPU batch, the same transform as features.mirror."""

    def __init__(self, dev):
        import torch
        perm, sign = F._mirror_spec()
        self.perm = torch.tensor(perm, device=dev)
        self.sign = torch.tensor(sign, device=dev)
        self.w = 1 + len(F.ALT_D)
        self.dev = dev

    def __call__(self, X, Y):
        import torch
        Xm = X[:, self.perm] * self.sign.to(X.dtype)
        a0, n, w = F._ALT0, F.N_ALT, self.w
        blk = Xm[:, a0:a0 + n * w].reshape(len(Xm), n, w)
        cnt = (blk[:, :, 0] > 0.5).sum(1, keepdim=True)
        j = torch.arange(n, device=self.dev)[None, :]
        src = torch.where(j < cnt, cnt - 1 - j, j)
        blk = torch.gather(blk, 1, src[:, :, None].expand(-1, -1, w))
        Xm = torch.cat([Xm[:, :a0], blk.reshape(len(Xm), -1), Xm[:, a0 + n * w:]], 1)
        Ym = Y.clone()
        Ym[..., 1] = -Ym[..., 1]
        return Xm, Ym


def train(ds_dir, model_path, mode="holdout"):
    import torch
    torch.manual_seed(0)
    dev = "cuda"
    d = load(ds_dir)
    META = d["META"]
    keep = train_mask(META, d["Y"], d["M"])
    if mode == "holdout":
        keep &= ~d["test"]
    aiw = float(os.environ.get("LE_AIW", "0.3"))
    is_ego, is_tmp = META[:, COL["is_ego"]] > 0, META[:, COL["is_tmp"]] > 0
    w = np.where(is_ego, 2.0, np.where(is_tmp, 1.0, aiw)).astype(np.float32)
    print(f"samples {len(keep)} train {int(keep.sum())} ego {int((keep & is_ego).sum())} tmp {int((keep & is_tmp).sum())} "
          f"ai {int((keep & ~is_ego & ~is_tmp).sum())} uk {int((keep & (META[:, COL['drive']] < 0)).sum())} "
          f"K {K} HID {HID} LAYERS {LAYERS}", flush=True)
    global ANCH
    na = int(os.environ.get("LE_ANCHORS", "0"))
    if na:
        ANCH = kmeans_anchors(d["Y"][keep & ~d["test"]], d["M"][keep & ~d["test"]], na, dev)
    X = torch.tensor(d["X"][keep], device=dev)                       # float16 on the GPU
    Y = torch.tensor(d["Y"][keep], device=dev)
    M = torch.tensor(d["M"][keep], device=dev)
    W = torch.tensor(w[keep], device=dev)
    clip = d["clip"][keep]
    del d
    val = torch.tensor(((clip // 2) % 10) == 0, device=dev)
    tr_idx = torch.nonzero(~val).squeeze(1)
    va_idx = torch.nonzero(val).squeeze(1)
    net = net_for(X.shape[1], na or None).to(dev)
    kk = na or K
    mirror = Mirror(dev) if os.environ.get("LE_MIRROR", "1") == "1" else None
    bs = int(os.environ.get("LE_BS", "8192"))
    epochs = int(os.environ.get("LE_EPOCHS", "24"))
    lr = float(os.environ.get("LE_LR", "2e-3"))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(os.environ.get("LE_WD", "1e-4")))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(tr_idx) + bs - 1) // bs))
    best = (1e9, None)

    def batch(idx, flip):
        x, y = X[idx].float(), Y[idx]
        if flip is not None:
            xm, ym = mirror(x, y)
            x = torch.where(flip[:, None], xm, x)
            y = torch.where(flip[:, None, None], ym, y)
        return x, y

    for ep in range(epochs):
        net.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=dev)]
        for b in range(0, len(perm), bs):
            idx = perm[b:b + bs]
            flip = (torch.rand(len(idx), device=dev) < 0.5) if mirror is not None else None
            x, y = batch(idx, flip)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)
            loss = loss_fn(out.float(), y, M[idx], W[idx], kk)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        vl = 0.0
        with torch.no_grad():
            for b in range(0, len(va_idx), 16384):
                idx = va_idx[b:b + 16384]
                x, y = batch(idx, None)
                vl += float(loss_fn(net(x), y, M[idx], W[idx], kk)) * len(idx)
        vl /= len(va_idx)
        if vl < best[0]:
            best = (vl, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        print(f"epoch {ep + 1} val {vl:.4f}", flush=True)
    torch.save(dict(state=best[1], nin=X.shape[1], K=kk, HID=HID, LAYERS=LAYERS, arch=os.environ.get("LE_ARCH", "mlp"),
                    dropout=float(os.environ.get("LE_DROPOUT", "0")),
                    anchors=None if ANCH is None else ANCH.cpu()), model_path)
    print("saved", model_path, "best val", round(best[0], 4), flush=True)


def predict_torch(model_path, X, mirror_in=False):
    import torch
    global ANCH
    ck = torch.load(model_path)
    os.environ["LE_ARCH"] = ck.get("arch", "mlp")
    if "dropout" in ck:
        os.environ["LE_DROPOUT"] = str(ck["dropout"])
    net = net_for(ck["nin"], ck["K"], ck["HID"], ck["LAYERS"]).cuda()
    net.load_state_dict(ck["state"])
    net.eval()
    ANCH = None if ck.get("anchors") is None else ck["anchors"].cuda()
    mir = Mirror("cuda")
    out = []
    with torch.no_grad():
        for b in range(0, len(X), 16384):
            x = torch.tensor(X[b:b + 16384], device="cuda").float()
            if mirror_in:
                x, _ = mir(x, torch.zeros(len(x), ND, 2, device="cuda"))
            prof, logit = split(net(x), ck["K"])
            top = logit.argmax(1)
            p = prof[torch.arange(len(top)), top]
            if mirror_in:
                p[..., 1] = -p[..., 1]
            out.append(p.cpu().numpy())
    return np.concatenate(out)


def predict_npz(npz_path, X):
    """The v2 model (numpy export) on the first 93 columns, which are its own features; exact GELU on the GPU."""
    import torch
    w = np.load(npz_path)
    n, k = int(w["n_layers"]), int(w["K"])
    Ws = [(torch.tensor(w[f"w{i}"], device="cuda"), torch.tensor(w[f"b{i}"], device="cuda")) for i in range(n)]
    out = []
    with torch.no_grad():
        for b in range(0, len(X), 65536):
            h = torch.tensor(X[b:b + 65536, :F.N_BASE], device="cuda").float()
            for i, (wi, bi) in enumerate(Ws):
                h = h @ wi.T + bi
                if i < n - 1:
                    h = torch.nn.functional.gelu(h)
            prof = h[:, :k * ND * 2].reshape(-1, k, ND, 2) * 3.0
            top = h[:, k * ND * 2:].argmax(1)
            out.append(prof[torch.arange(len(top)), top].cpu().numpy())
    return np.concatenate(out)


def ref_normals(X):
    xs = X[:, SHAPE0:SHAPE0 + 4 * ND:4].astype(np.float32) * 100.0
    ys = X[:, SHAPE0 + 1:SHAPE0 + 4 * ND:4].astype(np.float32) * 20.0
    px = np.concatenate([np.zeros((len(X), 1), np.float32), xs], 1)
    py = np.concatenate([np.zeros((len(X), 1), np.float32), ys], 1)
    nx = np.zeros((len(X), ND), np.float32)
    ny = np.zeros((len(X), ND), np.float32)
    for i in range(ND):
        a, b = i, min(i + 2, ND)
        hx, hy = px[:, b] - px[:, a], py[:, b] - py[:, a]
        n = np.hypot(hx, hy) + 1e-6
        nx[:, i], ny[:, i] = -hy / n, hx / n
    return nx, ny


def gate(P, X, META):
    """v2's hand rules: calm keeps within 0.9 m of the map path, a route that just switched lanes is followed."""
    P = P.copy()
    nx, ny = ref_normals(X)
    lat = P[:, :, 0] * nx + P[:, :, 1] * ny
    has = META[:, COL["has_route"]] > 0
    calm = has & (META[:, COL["signed"]] == 0)
    adj = np.where(calm[:, None], np.clip(lat, -0.9, 0.9) - lat, 0.0)
    P[:, :, 0] += adj * nx
    P[:, :, 1] += adj * ny
    P[has & (META[:, COL["switched"]] > 0)] = 0.0
    return P


def evaluate(ds_dir, model_path, v2_path, out_json=None):
    d = load(ds_dir)
    sel = d["test"] & ((d["META"][:, COL["is_ego"]] > 0) | (d["META"][:, COL["is_tmp"]] > 0))
    X, Y, M, B, META = (d[k][sel] for k in ("X", "Y", "M", "B", "META"))
    del d
    nx, ny = ref_normals(X)
    def lat(R):
        return np.abs((Y[:, :, 0] - R[:, :, 0]) * nx + (Y[:, :, 1] - R[:, :, 1]) * ny)
    zero = np.zeros_like(Y)
    p3 = predict_torch(model_path, X)
    errs = {
        "ACC today (fused)": np.abs(np.where(np.isnan(B[:, :, 1]), B[:, :, 2], B[:, :, 1])),
        "map path / arc": lat(zero),
        "v3": lat(p3),
        "v3 + rules": lat(gate(p3, X, META)),
    }
    if v2_path != "-":
        errs["older + rules"] = lat(gate(predict_npz(v2_path, X), X, META))
    is_ego = META[:, COL["is_ego"]] > 0
    has = META[:, COL["has_route"]] > 0
    lc = META[:, COL["lc"]] > 0
    dpsi = META[:, COL["dpsi"]]
    br = META[:, COL["branch"]] < 150
    uk = META[:, COL["drive"]] < 0
    groups = {"ego, all": is_ego, "ego, no map": is_ego & ~has,
              "ego, straight": is_ego & has & ~lc & (dpsi < 15) & ~br,
              "ego, bend": is_ego & has & ~lc & (dpsi >= 15) & (dpsi < 45),
              "ego, sharp bend/turn/roundabout": is_ego & has & (dpsi >= 45),
              "ego, branch ahead": is_ego & has & br, "ego, lane change": is_ego & has & lc,
              "ego, UK (left-hand traffic)": is_ego & uk,
              "TMP players": ~is_ego, "TMP players, lane change": ~is_ego & has & lc}
    res = {}
    for name, g in groups.items():
        res[name] = {}
        for di, dist in enumerate(F.D):
            if dist not in (10.0, 30.0, 60.0, 100.0):
                continue
            ok = g & (M[:, di] > 0)
            if ok.sum() < 30:
                continue
            res[name][int(dist)] = {"n": int(ok.sum()), **{k: round(100 * float(np.mean(e[ok, di] > 1.0)), 1)
                                                         for k, e in errs.items()}}
    # Mirrored test: the model on each sample's mirror image, mirrored back (left/right consistency).
    pm = predict_torch(model_path, X, mirror_in=True)
    res["mirror consistency, ego 30 m: median |v3 - mirrored v3| m"] = round(float(np.median(np.abs(
        (p3[is_ego, 3] - pm[is_ego, 3])[:, 1]))), 3)
    if out_json:
        json.dump(res, open(out_json, "w"), indent=1)
    print("share of samples more than 1.0 m off where the vehicle really drove (lower is better)")
    for name, rows in res.items():
        if not isinstance(rows, dict):
            print(name, rows)
            continue
        print(f"\n{name}")
        for dist, r in rows.items():
            print(f"  {dist:4d} m n={r['n']:7d} " + " | ".join(f"{k} {r[k]:5.1f}%" for k in errs))
    return res


def export(model_path, out):
    import torch
    ck = torch.load(model_path)
    st = ck["state"]
    lin = [k[:-len(".weight")] for k in st if k.endswith(".weight")]
    w = {"n_layers": np.array(len(lin)), "K": np.array(ck["K"]), "nd": np.array(ND), "nin": np.array(ck["nin"])}
    for i, k in enumerate(lin):
        w[f"w{i}"] = st[k + ".weight"].float().numpy()
        w[f"b{i}"] = st[k + ".bias"].float().numpy()
    np.savez(out, **w)
    print("exported", out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "holdout")
    elif cmd == "eval":
        evaluate(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
    elif cmd == "export":
        export(sys.argv[2], sys.argv[3])
