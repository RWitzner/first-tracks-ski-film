"""Rocks for the new start (24/12): builds the outcrops layout.NOSE and joins them with the untouched rock islands of the old build.
  python tools/rocks_nose.py <old rocks.npz> <old rocks_drift.npz> [cell=0.020]      writes assets/rocks.npz and assets/rocks_drift.npz
The snow under his skis is that of the old build: near his line and from y = 14 on its drifts stay as they were."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rocks import build as B, field, layout                       # noqa: E402
from shared import config as C                                    # noqa: E402

old, olddrift = sys.argv[1:3]; cell = float(sys.argv[3]) if len(sys.argv) > 3 else 0.020; t0 = time.time()
O = np.load(old); D0 = np.load(olddrift); was = D0["D"].astype(np.float64); s = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
feet = np.load(os.path.join(C.ASSETS, "telemetry.npz")); feet = feet["feet"][(feet["t"] < 17.0)][::6].astype(np.float64)
rig = np.load(os.path.join(C.ASSETS, "rig.npz")); skis = np.concatenate([feet[:, :2]] + [rig[a][rig["t"] < 17.0][::4, :2, 3].astype(np.float64) for a in ("ski_L", "ski_R")])


def hold(self, first, d):
    y = self.y[None]; near = s(1.65, 2.5, d); assert self.D.shape == was.shape and np.allclose(self.o, D0["o"])
    keep = np.maximum(1 - near, np.broadcast_to(s(13.4, 14.4, y), near.shape)) * s(2.2, 2.9, y)
    self.D = self.D * (1 - keep) * np.where(y < 2.9, near, 1.0) + was * keep


B.Raster.hold = hold
M, pos, ra = B.build(cell, layout.NOSE)
names = [str(n) for n in O["names"] if str(n) not in ("right", "left", "low")]; P = O["positions"]; P = P[P[:, 1] > 14.5]
for n in names:
    M[n] = {k: O[f"{n}_{k}"] for k in ("V", "T", "rk", "rl", "sV", "sT", "o")}
B.save(M, np.concatenate([pos, P]), ra); print("rocks:", list(M), "%d triangles, %.0f s" % (sum(len(m["T"]) + len(m["sT"]) for m in M.values()), time.time() - t0)); print(pos.round(1))
