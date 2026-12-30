"""The shared scene network's forward pass in plain numpy (README, Network).

One encoder pass per tick gives ego's candidate paths, an in-lane answer for every vehicle in the
scene, and a short path for each of them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.road_layout.scene_lookahead import ND, _gelu, _ln
from core.scene_net.inputs import NVD, SceneTokens

MODEL_PATH = Path(__file__).with_name("scene_net.npz")
# Metres per unit of a path output, and of the in-lane head's lateral.
PATH_SCALE = 3.0
_META = ("K", "heads", "depth", "version")


@dataclass(frozen=True)
class SceneOutput:
    """Everything one pass says; rows follow ``SceneTokens.ids``."""

    paths: np.ndarray       # (K, ND, 2) ego candidates, ego frame
    prob: np.ndarray        # (K,)
    logit: np.ndarray       # (n,) in-lane logit: is the vehicle on ego's way
    lateral: np.ndarray     # (n,) metres right of ego's way
    veh_paths: np.ndarray   # (n, NVD, 2) each vehicle's path in its own frame

    @property
    def in_lane(self) -> np.ndarray:
        """The logit as a probability."""
        return 1.0 / (1.0 + np.exp(-np.clip(self.logit, -30.0, 30.0)))


class SceneNet:
    """Weights stored as float16, run as float32. Absent tokens are left out, not masked."""

    def __init__(self, path: Path = MODEL_PATH) -> None:
        with np.load(path) as w:
            self.w = {k: w[k].astype(np.float32) for k in w.files if k not in _META}
            self.K, self.heads, self.depth = int(w["K"]), int(w["heads"]), int(w["depth"])

    def _mlp(self, x: np.ndarray, p: str, first: int = 0) -> np.ndarray:
        w, a, b = self.w, f"{p}.{first}", f"{p}.{first + 2}"
        return _gelu(x @ w[a + ".weight"].T + w[a + ".bias"]) @ w[b + ".weight"].T + w[b + ".bias"]

    def _block(self, h: np.ndarray, p: str) -> np.ndarray:
        w = self.w
        n, d = h.shape
        x = _ln(h, w[p + "norm1.weight"], w[p + "norm1.bias"])
        qkv = x @ w[p + "self_attn.in_proj_weight"].T + w[p + "self_attn.in_proj_bias"]
        q, k, v = (a.reshape(n, self.heads, -1).transpose(1, 0, 2) for a in np.split(qkv, 3, -1))
        a = q @ k.transpose(0, 2, 1) / math.sqrt(d // self.heads)
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        o = (a @ v).transpose(1, 0, 2).reshape(n, d)
        h = h + o @ w[p + "self_attn.out_proj.weight"].T + w[p + "self_attn.out_proj.bias"]
        x = _ln(h, w[p + "norm2.weight"], w[p + "norm2.bias"])
        return h + _gelu(x @ w[p + "linear1.weight"].T + w[p + "linear1.bias"]) @ w[p + "linear2.weight"].T \
            + w[p + "linear2.bias"]

    def __call__(self, t: SceneTokens) -> SceneOutput:
        w, n = self.w, len(t.ids)
        z = self._mlp(t.ego[None], "ego_in")
        toks = [z]
        for name, blk in (("alt", t.alt), ("hist", t.hist)):
            on = blk[:, 0] > 0.5
            if on.any():
                toks.append(self._mlp(blk[on], f"{name}_in") + w[f"{name}_pos"][on])
        toks.append(self._mlp(t.trail[None], "trail_in"))
        first = sum(len(x) for x in toks)
        if n:
            toks.append(self._mlp(t.veh[:n], "veh_in"))
        h = np.concatenate(toks, 0)
        for i in range(self.depth):
            h = self._block(h, f"enc.layers.{i}.")
        out = np.concatenate([h[:1], z], 1)
        out = self._mlp(_ln(out, w["path_head.0.weight"], w["path_head.0.bias"]), "path_head", 1)[0]
        cut = self.K * ND * 2
        logit = out[cut:]
        prob = np.exp(logit - logit.max())
        vh = h[first:]
        x = np.concatenate([vh, np.repeat(h[:1], n, 0)], 1)
        lane = self._mlp(_ln(x, w["lane_head.0.weight"], w["lane_head.0.bias"]), "lane_head", 1)
        own = self._mlp(np.concatenate([vh @ w["veh_mix.weight"].T + w["veh_mix.bias"], t.own[:n]], 1), "veh_head")
        return SceneOutput(
            paths=t.ref[None] + out[:cut].reshape(self.K, ND, 2) * PATH_SCALE,
            prob=prob / prob.sum(),
            logit=lane[:, 0],
            lateral=lane[:, 1] * PATH_SCALE,
            veh_paths=t.own_ref[:n] + own.reshape(n, NVD, 2) * PATH_SCALE,
        )
