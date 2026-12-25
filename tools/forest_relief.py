"""After a change of the relief beside the nose (film/surface.py, y < 44): every tree follows its ground, and the forest that is seen from the nose gets
gaps, slide paths and uneven heights.   python tools/forest_relief.py <old surface.py> <forest before> <forest_start before>     writes assets/forest.npz and assets/forest_start.npz
forest_start is used until the snow of the landing has closed the view (pictures 0-180), forest after that, so nobody sees the change."""
import importlib.util, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from film import surface                       # noqa: E402
from shared import config as C, noise as N     # noqa: E402
m = importlib.util.spec_from_file_location("old_surface", sys.argv[1]); old = importlib.util.module_from_spec(m); sys.modules["old_surface"] = old; m.loader.exec_module(old)
p = np.load(os.path.join(C.ASSETS, "telemetry.npz"))["pillow"].astype(float); A, B = (dict(np.load(f)) for f in sys.argv[2:4])
for F in (A, B):
    x, y = F["x"].astype(float), F["y"].astype(float); d = surface.surf(x, y, p) - old.surf(x, y, p); F["z"] = (F["z"] + d).astype(F["z"].dtype); print("trees moved: %d, by %.2f to %.2f m, last at y = %.0f" % ((np.abs(d) > .01).sum(), d.min(), d.max(), y[np.abs(d) > .01].max()))
F = B; x, y = F["x"].astype(float), F["y"].astype(float); n = len(x); rng = np.random.default_rng(9); r = rng.random(n); n2 = np.vectorize(lambda a, b, s: N.n2(float(a), float(b), int(s)))
f = np.clip((y - 78) / 30, 0, 1); q = n2(x / 34, y / 27, 901) + 0.45 * n2(x / 13, y / 11, 902)                       # f: only the forest further down, not the little firs on the face
hold = (np.abs(x - 10) < 20) & (y > 205) & (y < 300)           # the trees that hide the glade where the run ends
gone = r < f * 0.92 * np.clip((-q - 0.06) / 0.24, 0, 1)
for x0, k, w, y0, y1 in ((-74.0, .16, 7.0, 90, 260), (47.0, -.10, 5.5, 85, 230), (118.0, .22, 9.0, 60, 300), (-150.0, -.12, 10.0, 60, 330)):      # paths that slides have cut
    c = x0 + k * (y - y0) + 6 * n2(y / 40, x0, 903); gone |= (np.abs(x - c) < w * (0.75 + 0.5 * n2(y / 12, x0, 904))) & (y > y0) & (y < y1) & (r < 0.93)
s = 1 + f * (0.38 * n2(x / 26, y / 21, 905) + 0.24 * n2(x / 9, y / 8, 906) + 0.12 * rng.normal(0, 1, n)); s = np.clip(s, 0.50, 1.50); gone &= ~hold; s[hold] = np.maximum(s[hold], 1.0)
for k in ("scale", "height", "radius"):
    F[k] = (F[k] * s).astype(F[k].dtype)
F["z"] = (F["z"] - 0.04 * (s - 1)).astype(F["z"].dtype); keep = ~gone; print("start: %d of %d trees kept; heights %.2f to %.2f times" % (keep.sum(), n, s[keep].min(), s[keep].max()))
for k in list(F):
    if F[k].ndim and len(F[k]) == n:
        F[k] = F[k][keep]
for F, name in ((A, "forest"), (B, "forest_start")):
    q = os.path.join(C.ASSETS, name + ".npz")
    if os.path.islink(q): os.remove(q)
    np.savez_compressed(q, **F); print(name, len(F["x"]), "trees")
