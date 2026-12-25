"""The outline the ghosts and small trees must stay inside: a signed distance grid of the trees the forest was planted against,
filled from the skin to the nearest stem.
Run once, with the first versions in assets/trees_cache_v1. Writes assets/ghosts_hull.npz."""
import json
import math
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np                            # noqa: E402
from shared import config as C                # noqa: E402
from numba import njit                       # noqa: E402
from trees import ghosts, grow                # noqa: E402

HV, CLOSE = 0.03, 0.10


@njit
def fill(a, p, sx, sy, ox, oy, oz, h):
    """Marks every cell on the way from the surface points to the nearest stem at the same height."""
    ns, nz = sx.shape
    for q in range(len(p)):
        x, y, z = p[q]; k = int((z - oz) / h); b, m = 0, 1e9
        for s in range(ns):
            d = (x - sx[s, k]) ** 2 + (y - sy[s, k]) ** 2
            if d < m:
                b, m = s, d
        n = int(math.sqrt(m) / (0.5 * h)) + 1
        for i in range(n + 1):
            t = i / n; a[int((x + (sx[b, k] - x) * t - ox) / h), int((y + (sy[b, k] - y) * t - oy) / h), k] = True


src = os.path.join(C.ASSETS, "trees_cache_v1"); out = {}; old = json.load(open(os.path.join(C.ASSETS, "trees_calib_v1.json")))
for name in ("ghost_0", "ghost_1", "ghost_2", "small_0", "small_1", "small_2", "small_3"):
    z = np.load(os.path.join(src, name + ".npz")); v, f = z["L0_v"].astype(float), z["L0_f"]
    p = np.concatenate([v, v[f].mean(1)] + [0.5 * (v[f[:, a]] + v[f[:, b]]) for a, b in ((0, 1), (1, 2), (2, 0))]); p = p[p[:, 2] > -0.9]
    P = ghosts.VARIANTS[name]; stems = [grow.stem(seed=P["seed"] + 17 * i, **sp) for i, sp in enumerate(P["stems"])]
    o = p.min(0) - 0.25; o[2] = -0.9; n = np.ceil((p.max(0) + 0.25 - o) / HV).astype(int); a = np.zeros(n, bool); zz = o[2] + (np.arange(n[2]) + 0.5) * HV
    sx, sy = [np.stack([np.interp(zz, np.maximum.accumulate(st[:, 2]), st[:, c]) for st in stems]) for c in (0, 1)]
    fill(a, p, sx, sy, *o, HV); a[:, :, 0] |= a[:, :, 1:4].any(2)
    inside = ghosts.edt(~(ghosts.edt(a, HV) <= CLOSE), HV) > CLOSE                # notches narrower than twice CLOSE are filled
    d = ghosts.edt(inside, HV) - ghosts.edt(~inside, HV)
    out[name + "_w"], out[name + "_r"] = ghosts.shadow(v, f, float(v[:, 2].max())); H = float(v[:, 2].max())
    far = [ghosts.reach(z[f"L{l}_v"].astype(float) * np.array([old[name][f"L{l}"][0] if l > 1 else 1.0] * 2 + [1.0]), H) for l in range(4)]; out[name + "_far"] = np.maximum(far, far[0])        # largest reach per level as it was used
    out[name + "_top"] = np.array([z[f"L{l}_v"][:, 2].max() for l in range(4)]); out[name + "_o"] = o; out[name + "_d"] = np.clip(np.round(d * 100), -120, 120).astype(np.int8)          # centimetres
    print(name, n, "inside m3", round(inside.sum() * HV ** 3, 2), "height", round(float(o[2] + HV * np.nonzero(inside.any((0, 1)))[0].max()), 2), flush=True)
np.savez_compressed(os.path.join(C.ASSETS, "ghosts_hull.npz"), h=HV, **out)
print("saved", round(os.path.getsize(os.path.join(C.ASSETS, "ghosts_hull.npz")) / 1e6, 2), "MB")
