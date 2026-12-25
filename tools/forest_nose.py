"""Fits the finished forest to the new start (film/surface.py: nose and bowls): every tree follows the ground it stands on, and a few wind-bent little firs
come up through the snow beside the nose.   python tools/forest_nose.py <forest before> <forest after>     (from the workspace)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from film import surface                       # noqa: E402
from shared import config as C                 # noqa: E402

# x, y, variant, scale, how deep it is buried (share of its height), lean (deg), towards (deg from downhill to the right)
KRUMMHOLZ = [(2.35, -5.15, "small_3", .62, .30, 13, 25), (3.05, -4.55, "small_2", .50, .34, 10, 60), (3.9, -5.6, "small_1", .52, .36, 9, 10), (4.6, -4.1, "small_3", .85, .30, 12, 35),
             (5.4, -6.4, "small_0", .46, .34, 8, 40), (6.3, -4.9, "small_2", .80, .28, 7, 20), (2.6, -3.35, "small_3", .48, .36, 15, 30),
             (-3.6, -4.55, "small_3", .74, .32, 14, 5), (-4.3, -5.35, "small_2", .62, .34, 11, -15), (-5.2, -4.35, "small_1", .58, .36, 9, 20), (-3.0, -3.55, "small_3", .50, .36, 13, 10),
             (-6.4, -5.9, "small_0", .50, .32, 8, 0), (-7.6, -4.6, "small_1", .72, .28, 6, 15), (7.6, -6.6, "small_1", .75, .28, 7, 30)]


def fit(a, b):
    F = dict(np.load(a)); T = np.load(os.path.join(C.ASSETS, "telemetry.npz")); p = T["pillow"].astype(float); x, y = F["x"], F["y"]
    d = surface.surf(x, y, p) - surface.plain(x, y, p); F["z"] = F["z"] + d; print("trees moved: %d, by %.1f to %.1f m" % ((np.abs(d) > .01).sum(), d.min(), d.max()))
    H = {"small_0": (4.8, .99), "small_1": (3.3, .83), "small_2": (2.3, .59), "small_3": (1.6, .71)}; rng = np.random.default_rng(77); n = {k: [] for k in F if k != "twigs"}
    for i, (u, v, var, s, sink, lean, to) in enumerate(KRUMMHOLZ):
        h, r = H[var]; z = float(surface.surf(u, v, p)) - sink * h * s
        for k, q in dict(x=u, y=v, z=z, scale=s, height=h * s * (1 - sink), radius=r * s, variant=var, yaw=rng.uniform(0, 6.28), lean=np.radians(lean), lean_dir=np.radians(to + 180), lod=0, dist=3.0).items():
            n[k].append(q)
    for k in n:
        F[k] = np.concatenate([F[k], np.array(n[k]).astype(F[k].dtype)])
    gone = (np.abs(F["y"]) < 6.0) & (np.abs(F["x"]) > 8.0) & (np.abs(F["x"]) < 40.0); print("taken away (steep under the nose, there they seem to lie down):", int(gone.sum()))
    for k in n:
        F[k] = F[k][~gone]
    np.savez_compressed(b, **F); print(len(F["x"]), "trees written to", b)


if __name__ == "__main__":
    fit(*sys.argv[1:3])
