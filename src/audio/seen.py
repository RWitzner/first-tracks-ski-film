"""How much snow hangs in the air around the head, frame by frame, left and right: measured in the baked spray of the picture, so that the bright
hiss of a turn rises, moves and dies with the snow one sees.

  python src/audio/seen.py        assets/spray/ -> src/audio/seen.npz (run it again when the spray has been baked again)

near: grains around him, weighted with 1 / distance^2; body: grains that fly against legs and jacket; head: against helmet and goggles."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from audio import scene

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seen.npz"); FPS = 30


def measure():
    s = scene.Scene(); n = int(s.dur * FPS); o = {k: np.zeros((2, n), np.float32) for k in ("near", "body", "head")}
    for f in range(n):
        z = np.load(os.path.join(scene.ASSETS, "spray", "f%04d.npz" % f)); i = s.at(f / FPS); P = z["gp"].astype(np.float32)
        if not len(P):
            continue
        V = np.linalg.norm(z["gv"].astype(np.float32) - s.Vh[i].astype(np.float32), axis=1); r = np.linalg.norm(P, axis=1); m = float(z["gm"]) / 1e-4
        side = np.clip(1.3 * (P @ s.R[i][:, 0].astype(np.float32)) / np.maximum(r, 0.05), -1, 1); q = P.copy(); q[:, 2] += np.clip(-P[:, 2], 0, 1.3)
        w = m * V * (np.linalg.norm(q, axis=1) < 0.45)
        for e, k in enumerate((0.5 - 0.5 * side, 0.5 + 0.5 * side)):
            o["near"][e, f] = m * np.sum(k / np.maximum(r, 0.35) ** 2); o["body"][e, f] = np.sum(k * w); o["head"][e, f] = m * np.sum(k * V * (r < 0.35))
    np.savez_compressed(PATH, **o); print(PATH, {k: float(v.max()) for k, v in o.items()})


def load(s):
    """The three curves at the control rate (2 x m), 1 = the middle of a big turn (near), a deep turn (body), a face full of snow (head)."""
    z = np.load(PATH); t = np.arange(z["near"].shape[1]) / FPS; unit = dict(near=5.0e4, body=1.45e4, head=4.0e3)
    return {k: np.stack([scene.sm(np.interp(s.t, t, a), 0.022) for a in z[k]]) / u for k, u in unit.items()}


if __name__ == "__main__":
    measure()
