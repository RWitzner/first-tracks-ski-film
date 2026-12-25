"""Auto exposure and black level like the camera's: reads s####.npy from a first compositing pass, then drifts slowly after it.

  meter.py <dir with s####.npy>      writes assets/ae.npy (1200, 2): stops, black level"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from shared import config as C
from film.comp import METER, GAIN, EV, BLACK

d = sys.argv[1]; N = 1200; s = np.full((N, 2), np.nan)
for f in range(N):
    p = f"{d}/s{f:04d}.npy"
    if os.path.exists(p): s[f] = np.load(p)
i = np.arange(N); ok = ~np.isnan(s[:, 0]); print("[meter] frames", ok.sum())
s = np.stack([np.interp(i, i[ok], s[ok, k]) for k in (0, 1)], 1)


def med(x, k):
    p = np.pad(x, k, mode="edge"); return np.median(np.lib.stride_tricks.sliding_window_view(p, 2 * k + 1), axis=1)


def ease(want, up, down, lag=5):
    e = np.empty(N); v = want[:20].mean(); q = [v] * lag           # a few frames of delay, then an ease that never overshoots
    for f in range(N):
        q = [want[f]] + q[:-1]; v += (q[-1] - v) * (up if q[-1] > v else down); e[f] = v
    return e


ev = ease(np.clip(GAIN * (METER - med(s[:, 0], 7)), *EV), 0.050, 0.080)
k = np.hanning(121); k /= k.sum(); bk = np.convolve(np.pad(np.minimum(med(s[:, 1], 20), 0.075), 60, mode="edge"), k, "valid") * BLACK
np.save(os.path.join(C.ASSETS, "ae.npy"), np.stack([ev, bk], 1).astype(np.float32))
print("[meter] stops %.2f .. %.2f, fastest %.3f per frame; black %.4f .. %.4f" % (ev.min(), ev.max(), np.abs(np.diff(ev)).max(), bk.min(), bk.max()))
print("[meter] every 2 s:", " ".join("%.2f" % v for v in ev[::60]))
