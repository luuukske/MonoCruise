"""Numpy forward pass of the attention model, checked against torch and timed.

usage: python tools/learned_lookahead/export.py export <model.pt> core/road_layout/scene_lookahead_model.npz
       python tools/learned_lookahead/export.py check <model.pt> <weights.npz> <ds_dir>
"""
import sys
import os
import math
import time
import numpy as np
SCR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCR)
import features as F

ND = 10
_P = 0.3275911
_A = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)


def _erf(x):
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + _P * a)
    y = 1.0 - (((((_A[4] * t + _A[3]) * t) + _A[2]) * t + _A[1]) * t + _A[0]) * t * np.exp(-a * a)
    return s * y


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x * 0.7071067811865476))


def ln(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


GROUPS = [("slot", 68, 5, 5), ("veh", F._SET0, F.N_SET, 7), ("alt", F._ALT0, F.N_ALT, 1 + len(F.ALT_D)),
          ("hist", F._HIST0, len(F.LAGS), 7)]
SELF_COLS = np.array(list(range(0, 68)) + list(range(F.N_BASE, F.N_BASE + 7)) + [F.N_FEAT - 1])


class SceneNP:
    def __init__(self, path):
        w = np.load(path)
        self.w = {k: w[k].astype(np.float32) for k in w.files if k not in ("K", "heads", "depth")}
        self.K, self.heads, self.depth = int(w["K"]), int(w["heads"]), int(w["depth"])

    def _mlp2(self, x, p):
        w = self.w
        h = gelu(x @ w[p + ".0.weight"].T + w[p + ".0.bias"])
        return h @ w[p + ".2.weight"].T + w[p + ".2.bias"]

    def __call__(self, X):
        """X: (n, N_FEAT) float32. Returns paths (n, K, ND, 2) and probabilities (n, K)."""
        w, n = self.w, len(X)
        s = self._mlp2(X[:, SELF_COLS], "self_in")
        toks, pads = [s[:, None]], [np.zeros((n, 1), bool)]
        for g, c0, k, wd in GROUPS:
            blk = X[:, c0:c0 + k * wd].reshape(n, k, wd)
            toks.append(self._mlp2(blk, f"tok_in.{g}") + w[f"pos.{g}"][None])
            pads.append(blk[:, :, 0] < 0.5)
        h = np.concatenate(toks, 1)
        mask = np.where(np.concatenate(pads, 1), -1e9, 0.0).astype(np.float32)[:, None, None, :]
        d = h.shape[-1]
        hd = d // self.heads
        for i in range(self.depth):
            p = f"enc.layers.{i}."
            x = ln(h, w[p + "norm1.weight"], w[p + "norm1.bias"])
            qkv = x @ w[p + "self_attn.in_proj_weight"].T + w[p + "self_attn.in_proj_bias"]
            q, k_, v = np.split(qkv, 3, -1)
            T = h.shape[1]
            q = q.reshape(n, T, self.heads, hd).transpose(0, 2, 1, 3)
            k_ = k_.reshape(n, T, self.heads, hd).transpose(0, 2, 1, 3)
            v = v.reshape(n, T, self.heads, hd).transpose(0, 2, 1, 3)
            a = q @ k_.transpose(0, 1, 3, 2) / math.sqrt(hd) + mask
            a = np.exp(a - a.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            o = (a @ v).transpose(0, 2, 1, 3).reshape(n, T, d)
            h = h + o @ w[p + "self_attn.out_proj.weight"].T + w[p + "self_attn.out_proj.bias"]
            x = ln(h, w[p + "norm2.weight"], w[p + "norm2.bias"])
            ff = gelu(x @ w[p + "linear1.weight"].T + w[p + "linear1.bias"]) @ w[p + "linear2.weight"].T + w[p + "linear2.bias"]
            h = h + ff
        z = np.concatenate([h[:, 0], s], 1)
        z = ln(z, w["head.0.weight"], w["head.0.bias"])
        z = gelu(z @ w["head.1.weight"].T + w["head.1.bias"])
        out = z @ w["head.3.weight"].T + w["head.3.bias"]
        K = self.K
        prof = out[:, :K * ND * 2].reshape(n, K, ND, 2) * 3.0
        lg = out[:, K * ND * 2:]
        e = np.exp(lg - lg.max(1, keepdims=True))
        return prof, e / e.sum(1, keepdims=True)


def export(pt, out):
    import torch
    ck = torch.load(pt, map_location="cpu")
    arr = {k: v.float().numpy() for k, v in ck["state"].items() if k != "self_cols"}
    np.savez(out, K=ck["K"], heads=4, depth=3, **arr)
    print("params", sum(a.size for a in arr.values()), "bytes", os.path.getsize(out))


def check(pt, wpath, ds):
    import torch
    import train as T
    os.environ["LE_ARCH"] = "scene"
    ck = torch.load(pt, map_location="cpu")
    net = T.net_for(ck["nin"], ck["K"])
    net.load_state_dict(ck["state"])
    net.eval()
    part = sorted(f for f in os.listdir(ds) if f.startswith("part"))[-1]
    X = np.load(os.path.join(ds, part))["X"][:2000].astype(np.float32)
    m = SceneNP(wpath)
    with torch.no_grad():
        pt_prof, lg = T.split(net(torch.tensor(X)), ck["K"])
        pt_pr = torch.softmax(lg, 1).numpy()
    pr, pp = m(X)
    print("max path diff (m)", float(np.abs(pr - pt_prof.numpy()).max()), "max prob diff", float(np.abs(pp - pt_pr).max()))
    for threads in ("1", None):
        for n in (1, 8, 30):
            xs = X[:n]
            m(xs)
            t0 = time.perf_counter()
            reps = 200 if n == 1 else 50
            for _ in range(reps):
                m(xs)
            dt = (time.perf_counter() - t0) / reps
            print(f"numpy, {n:2d} subjects per call: {dt * 1000:.2f} ms")
        break


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3])
    else:
        check(sys.argv[2], sys.argv[3], sys.argv[4])
