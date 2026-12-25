"""Which lumps of snow fly in bunches in the two whiteouts (events.WHITE): every lump gets its value once, from where it is in the cloud when the view opens, and keeps it, so
none blinks on and off. Also how far the snow near the lens has drifted, so the torn veil rides along with it. Run again after a new spray bake:
  python tools/spray_bunch.py [first]  -> assets/spray/white_<first picture>.npz (only whiteouts that begin at picture <first> or later)"""
import os, sys, numpy as np
from numba import njit, prange
R_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(R_, "src"))
from shared import config as C, noise as N                     # noqa: E402
from spray import data as D, events as EV, render as R         # noqa: E402


@njit(parallel=True)
def field(P, cell, out):
    for i in prange(len(P)): out[i] = N.fbm3(P[i, 0], 0.6 * P[i, 1], P[i, 2], cell, 3, 0.55, 2.1, 787)


for w in EV.WHITE:
    if w["on"][0] < int((sys.argv + ["0"])[1]): continue
    a, b = w["on"]; ref = int(round(w["open_at"])); dat = {}; V = {}
    for f in range(a, b + 1):
        d = D.load(f); eye = R._pose(f / C.FPS)[:3, 3]; at = [d[k].astype(np.float32) + d["eye"] for k in ("gp", "cp")] + [np.asarray(d["kp"], np.float64)]
        dat[f] = np.concatenate([d["gi"], d["ci"], d["ki"]]).astype(np.int64), np.concatenate(at).astype(np.float64); r = at[0] - eye; m = (r * r).sum(1) < 3.5 ** 2; V[f] = np.median(d["gv"][m].astype(np.float32), 0) if m.sum() > 50 else V[f - 1]
    v = np.array([V[f] for f in range(a, b + 1)]); k = np.array([.25, .5, .25]); v = np.stack([np.convolve(np.pad(v[:, i], 1, "edge"), k, "valid") for i in range(3)], 1)
    X = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (v[1:] + v[:-1]) / C.FPS, 0)]); X -= X[ref - a]
    ids = np.zeros(0, np.int64); pos = np.zeros((0, 3))
    for f in sorted(dat, key=lambda f: abs(f - ref)):                       # its place at the picture nearest to the opening, moved with the cloud to that moment
        i, p = dat[f]; i, j = np.unique(i, return_index=True); new = ~np.isin(i, ids); ids = np.concatenate([ids, i[new]]); pos = np.concatenate([pos, p[j[new]] - X[f - a]])
    s = np.argsort(ids); n = np.empty(len(ids)); field(pos[s], w["bunch"], n); path = os.path.join(C.ASSETS, "spray", f"white_{a:04d}.npz"); np.savez_compressed(path, ids=ids[s], n=n.astype(np.float32), drift=X.astype(np.float32)); print(path, len(ids), "lumps, drift", X[0].round(2), X[-1].round(2), os.path.getsize(path) // 1024, "kB")
