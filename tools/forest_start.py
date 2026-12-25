"""Trees for the first six seconds only: seen from the nose, the glade where the run ends is a small bright square in the forest that looks like a sign.
Ten more trees in front of it close the gap.   python tools/forest_start.py [from=assets/forest.npz] [to=assets/forest_start.npz]
The pictures before the landing are rendered with FOREST=forest_start in the environment, all others with the forest as it is."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from film import surface                       # noqa: E402
from shared import config as C                 # noqa: E402
a, b = (sys.argv[1:] + [None, None])[:2]; F = dict(np.load(a or os.path.join(C.ASSETS, "forest.npz"))); p = np.load(os.path.join(C.ASSETS, "telemetry.npz"))["pillow"].astype(float)
rng = np.random.default_rng(5); far = F["lod"][(F["dist"] > 38) & (F["y"] > 200)]; lod = int(np.bincount(far).argmax()); print("level of detail", lod)
H = {v: np.median(F["height"][F["variant"] == v] / F["scale"][F["variant"] == v]) for v in np.unique(F["variant"])}; R = {v: np.median(F["radius"][F["variant"] == v] / F["scale"][F["variant"] == v]) for v in H}
for x, y, v, h in ((1.4, 252.5, "hero_4", 17.5), (3.6, 246.0, "hero_1", 19.5), (5.6, 251.0, "hero_3", 16.0), (7.9, 245.0, "hero_4", 20.5), (9.6, 252.0, "hero_5", 14.5), (11.6, 246.5, "hero_1", 18.0),
                   (13.7, 251.5, "hero_4", 21.0), (15.6, 245.5, "hero_3", 15.5), (17.8, 250.0, "hero_1", 19.0), (20.5, 247.0, "hero_5", 15.0)):
    s = h / H[v]
    for k, q in dict(x=x, y=y, z=float(surface.surf(x, y, p)) - .1, scale=s, height=h, radius=R[v] * s, variant=v, yaw=rng.uniform(0, 6.28), lean=np.radians(rng.uniform(0, 2)), lean_dir=rng.uniform(0, 6.28), lod=lod, dist=40.0).items():
        F[k] = np.append(F[k], np.array([q]).astype(F[k].dtype))
np.savez_compressed(b or os.path.join(C.ASSETS, "forest_start.npz"), **F); print(len(F["x"]), "trees")
