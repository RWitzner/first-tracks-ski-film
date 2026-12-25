"""Wind scoops and drifts around the rocks, as a height to add to the film's snow surface (assets/rocks_drift.npz).
The slope itself takes this shape, so there is no second snow body and no seam at the foot of the rocks."""
import math
import os
import numpy as np
from numba import njit, prange
from shared import config as C

PATH = os.path.join(C.ASSETS, "rocks_drift.npz")
_K = None


@njit(parallel=True, fastmath=True, cache=True)
def add(V, D, x0, y0, c):
    """V[:, 2] += D at x, y; cubic B-spline, so the raster never shows."""
    n0, n1 = D.shape
    for i in prange(len(V)):
        u = (V[i, 0] - x0) / c; v = (V[i, 1] - y0) / c
        if u < 2.0 or v < 2.0 or u > n0 - 3.0 or v > n1 - 3.0:
            continue
        a = int(u); b = int(v)
        if D[a, b] == 0.0 and D[a + 1, b + 1] == 0.0 and D[a - 1, b - 1] == 0.0:
            continue
        f = u - a; g = v - b; s = 0.0
        wu = ((1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f * f + 4) / 6, (-3 * f ** 3 + 3 * f * f + 3 * f + 1) / 6, f ** 3 / 6)
        wv = ((1 - g) ** 3 / 6, (3 * g ** 3 - 6 * g * g + 4) / 6, (-3 * g ** 3 + 3 * g * g + 3 * g + 1) / 6, g ** 3 / 6)
        for p in range(4):
            for q in range(4):
                s += wu[p] * wv[q] * D[a - 1 + p, b - 1 + q]
        V[i, 2] += s


def raise_snow(V):
    """Adds the drifts to the z of points V (n, 3), in place. Does nothing before the rocks are built."""
    global _K
    if _K is None:
        if not os.path.exists(PATH):
            return V
        k = np.load(PATH); _K = (k["D"].astype(np.float32), *map(float, k["o"]))
    add(V, *_K); return V
