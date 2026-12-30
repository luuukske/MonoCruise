"""Trains the shared scene network (GPU) and exports the numpy weights the app reads.

usage: python tools/scene_net/train.py train <ds_dir> <model.pt> [--d 192] [--depth 3] [--epochs 12] [--bend 3]
       python tools/scene_net/train.py export <model.pt> core/scene_net/scene_net.npz
Half of the samples lose their map each step, so one network serves both cases.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from core.road_layout.scene_lookahead import D, LAGS, N_ALT, ND  # noqa: E402
from core.scene_net import inputs as I  # noqa: E402

nn = torch.nn
DEV = "cuda"
VERSION = 1
BLOCKS = ("ego", "alt", "hist", "trail", "veh", "own")
SCALE = 3.0


def mlp(w, d, out=None):
    return nn.Sequential(nn.Linear(w, d), nn.GELU(), nn.Linear(d, out or d))


class Net(nn.Module):
    """Names and shapes match ``core.scene_net.model.SceneNet``, which runs these weights."""

    def __init__(self, d=192, depth=3, heads=4, k=6, drop=0.05):
        super().__init__()
        self.k, self.d = k, d
        self.ego_in, self.alt_in, self.hist_in = mlp(I.NE, d), mlp(I.N_ALT_W, d), mlp(I.N_HIST_W, d)
        self.trail_in, self.veh_in = mlp(I.N_EGO_TRAIL, d), mlp(I.NVW, d)
        self.alt_pos, self.hist_pos = nn.Parameter(torch.zeros(N_ALT, d)), nn.Parameter(torch.zeros(len(LAGS), d))
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=drop, batch_first=True, norm_first=True, activation="gelu"),
            depth, enable_nested_tensor=False)
        self.path_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, k * ND * 2 + k))
        self.lane_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2))
        self.veh_mix = nn.Linear(d, 32)
        self.veh_head = mlp(32 + I.NOWN, 64, 2 * I.NVD)

    def forward(self, b):
        z = self.ego_in(b["ego"])
        toks = [z[:, None], self.alt_in(b["alt"]) + self.alt_pos, self.hist_in(b["hist"]) + self.hist_pos,
                self.trail_in(b["trail"])[:, None], self.veh_in(b["veh"])]
        n = len(z)
        on = torch.zeros(n, 1, dtype=torch.bool, device=z.device)
        pad = torch.cat([on, b["alt"][..., 0] < 0.5, b["hist"][..., 0] < 0.5, on, b["veh"][..., 0] < 0.5], 1)
        h = self.enc(torch.cat(toks, 1), src_key_padding_mask=pad)
        out = self.path_head(torch.cat([h[:, 0], z], 1))
        cut = self.k * ND * 2
        vh = h[:, -I.NV:]
        lane = self.lane_head(torch.cat([vh, h[:, :1].expand(-1, I.NV, -1)], -1))
        own = self.veh_head(torch.cat([self.veh_mix(vh), b["own"]], -1))
        paths = b["ref"][:, None] + out[:, :cut].reshape(n, self.k, ND, 2) * SCALE
        return paths, out[:, cut:], lane, b["own_ref"] + own.reshape(n, I.NV, I.NVD, 2) * SCALE


_SIGN = {k: torch.tensor(v, device=DEV) for k, v in I.mirror_signs().items()}


def drop_map(b, drop):
    """The same scene as ``SceneInputs`` builds it with no route: arc references, no lane fields."""
    b = dict(b)
    f = drop[:, None]
    ego = b["ego"].clone()
    k = ego[:, 3] / 50.0
    d = torch.tensor(D, device=DEV)[None]
    kk = torch.where(k.abs() < 1e-6, torch.full_like(k, 1e-6), k)[:, None]
    arc = torch.stack([torch.sin(kk * d) / kk, -(1.0 - torch.cos(kk * d)) / kk], -1)
    bare = ego.clone()
    bare[:, 21:35] = 0.0
    bare[:, 35::4][:, :ND] = arc[..., 0] / 100.0
    bare[:, 36::4][:, :ND] = arc[..., 1] / 20.0
    bare[:, 37::4][:, :ND] = 0.0
    bare[:, 38::4][:, :ND] = 0.0
    bare[:, -1] = 0.0
    b["ego"] = torch.where(f, bare, ego)
    b["ref"] = torch.where(f[..., None], arc, b["ref"])
    b["alt"] = torch.where(f[..., None], torch.zeros_like(b["alt"]), b["alt"])
    hist = b["hist"].clone()
    hist[drop, :, 6] = 0.0
    b["hist"] = hist
    veh = b["veh"].clone()
    veh[drop, :, 16:20] = 0.0
    b["veh"] = veh
    own = b["own"].clone()
    kv = own[..., 0] / 50.0
    kv = torch.where(kv.abs() < 1e-6, torch.full_like(kv, 1e-6), kv)[..., None]
    dv = torch.tensor(I.VD, device=DEV)[None, None]
    arcv = torch.stack([torch.sin(kv * dv) / kv, -(1.0 - torch.cos(kv * dv)) / kv], -1)
    own[drop, :, 5] = 0.0
    own[drop, :, 6:6 + 2 * I.NVD] = 0.0
    b["own"] = own
    b["own_ref"] = torch.where(f[..., None, None], arcv, b["own_ref"])
    return b


def mirror(b, flip):
    out = dict(b)
    for name in BLOCKS:
        x = b[name] * _SIGN[name]
        if name == "ego":
            x = x.clone()
            for i, j in I.MIRROR_SWAPS:
                x[:, [i, j]] = x[:, [j, i]]
        out[name] = torch.where(flip.view(-1, *[1] * (x.dim() - 1)), x, b[name])
    s = torch.tensor([1.0, -1.0], device=DEV)
    for name in ("ref", "own_ref", "Y", "VY"):
        out[name] = torch.where(flip.view(-1, *[1] * (b[name].dim() - 1)), b[name] * s, b[name])
    out["lat"] = torch.where(flip[:, None], -b["lat"], b["lat"])
    return out


def load(ds):
    parts = sorted(Path(ds).glob("part*.npz"))
    names = BLOCKS + ("ref", "own_ref", "Y", "M", "VL", "VY", "VM", "meta")
    cols = {k: [] for k in names}
    clip = []
    for p in parts:
        with np.load(p) as z:
            keep = z["meta"][:, 3] < 0.5
            clip.append(z["clip"][keep])
            for k in names:
                cols[k].append(torch.tensor(z[k][keep].astype(np.float16) if k in ("VY", "own_ref") else z[k][keep]))
    return {k: torch.cat(v).to(DEV) for k, v in cols.items()}, np.concatenate(clip)


def losses(net, b, bend_w):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        paths, logit, lane, vp = net(b)
    paths, logit, lane, vp = paths.float(), logit.float(), lane.float(), vp.float()
    huber = nn.functional.huber_loss
    y, m = b["Y"], b["M"]
    has = m.sum(-1)
    err = (huber(paths, y[:, None].expand_as(paths), reduction="none").sum(-1) * m[:, None]).sum(-1) \
        / has[:, None].clamp(min=1.0)
    win = err.argmin(1)
    w = (has > 0).float() * (1.0 + (bend_w - 1.0) * (b["meta"][:, 4] > 30.0).float())
    path = ((err.gather(1, win[:, None])[:, 0] + 0.2 * nn.functional.cross_entropy(logit, win, reduction="none")) * w
            ).sum() / w.sum().clamp(min=1.0)
    lat, bend = b["lat"], b["VL"][..., 2]
    ok = ~torch.isnan(lat)
    lat, bend, lane = lat[ok], bend[ok], lane[ok]
    a = lat.abs()
    lw = 1.0 + (bend_w - 1.0) * ((bend - 10.0) / 20.0).clamp(0.0, 1.0)
    # Between 1.5 and 2.5 m a body is half in the lane: no label, the lateral output still learns.
    sure = (a < 1.5) | (a > 2.5)
    # The next lane is the hard negative; far-off traffic teaches little.
    cw = lw * sure * torch.where(a > 8.0, 0.3, 1.0)
    cls = (nn.functional.binary_cross_entropy_with_logits(lane[:, 0], (a < 1.5).float(), reduction="none") * cw
           ).sum() / cw.sum().clamp(min=1.0)
    side = (huber(lane[:, 1], lat.clamp(-15.0, 15.0) / SCALE, reduction="none") * lw).sum() / lw.sum().clamp(min=1.0)
    vm = b["VM"].float()
    veh = (huber(vp, b["VY"].float(), reduction="none").sum(-1) * vm).sum() / vm.sum().clamp(min=1.0)
    return path + cls + 0.2 * side + 0.3 * veh, torch.stack([path, cls, side, veh]).detach()


def take(c, i, drop, flip):
    b = {k: v[i].float() for k, v in c.items()}
    b["lat"] = b["VL"][..., 0]
    return mirror(drop_map(b, drop), flip)


def train(a):
    torch.manual_seed(a.seed)
    c, clip = load(a.ds)
    val = torch.tensor((clip // 3) % 15 == 0, device=DEV)
    tr, va = torch.nonzero(~val)[:, 0], torch.nonzero(val)[:, 0]
    net = Net(a.d, a.depth).to(DEV)
    print("rows", len(tr), "val", len(va), "params", sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * (len(tr) // a.bs + 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    t0, step, best = time.time(), 0, (9e9, None)
    for ep in range(a.epochs):
        net.train()
        for i in tr[torch.randperm(len(tr), device=DEV)].split(a.bs):
            b = take(c, i, torch.rand(len(i), device=DEV) < 0.5, torch.rand(len(i), device=DEV) < 0.5)
            loss, _ = losses(net, b, a.bend)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            step += 1
            decay = min(0.999, step / (step + 10.0))
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    ema[k].lerp_(v, 1.0 - decay)
        live = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(ema)
        net.eval()
        tot = torch.zeros(2, 4, device=DEV)
        with torch.no_grad():
            for nomap in (0, 1):
                for i in va.split(4096):
                    b = take(c, i, torch.full((len(i),), bool(nomap), device=DEV), torch.zeros(len(i), dtype=torch.bool, device=DEV))
                    tot[nomap] += losses(net, b, a.bend)[1] * len(i) / len(va)
        score = float((tot * torch.tensor([1.0, 1.0, 0.2, 0.3], device=DEV)).sum() / 2)
        if score < best[0]:
            best = (score, {k: v.cpu().clone() for k, v in ema.items()})
        net.load_state_dict(live)
        print(ep + 1, round(score, 4), "map", [round(float(x), 3) for x in tot[0]], "none",
              [round(float(x), 3) for x in tot[1]], round(time.time() - t0), "s", flush=True)
    torch.save(dict(state=best[1], d=a.d, depth=a.depth, k=6), a.model)


def export(a):
    ck = torch.load(a.ds, weights_only=True)
    w = {k: v.numpy().astype(np.float16) for k, v in ck["state"].items()}
    np.savez_compressed(a.model, K=ck["k"], heads=4, depth=ck["depth"], version=VERSION, **w)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("train", "export"))
    ap.add_argument("ds")
    ap.add_argument("model")
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--bend", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    (train if args.cmd == "train" else export)(args)
