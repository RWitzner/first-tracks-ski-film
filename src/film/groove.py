"""The track round the skis exactly as it is at one moment: every footprint up to now pressed into the snow and slumped.
track.npz holds the finished track; what is still being cut must follow the skis themselves, or the edge of the groove
jumps from frame to frame. Same footprint, same slump and same smoothing as film.track, so the two meet without a seam."""
import math
import numpy as np
from numba import njit
from shared import noise as N
from shared.slope import PROFILE
from film.surface import surf_at

X0, X1, Y0, Y1, RES = -12.0, 12.0, -10.0, 268.0, 0.02          # the raster of film.track (Blender's Python has no scipy, so it is not imported)
_F = dict(fastmath=True, cache=True)
IN, OUT = 1.2, 2.0              # the window is used this far from the skis and computed this far
FINE = 4                        # footprints per 1/240 s: with fewer the tails leave a step every few centimetres
SOFT = 1.15                     # rounding of the finished shape (cells)
SLUMP = 0.20                    # seconds the walls need to fall to their final slope: right behind the tips they still stand


def fine(t, M, air):
    """The ride with FINE times as many footprints. M: list of ski matrices. Returns t, [(origin, forward, up)], air."""
    n = len(t); u = np.linspace(0, n - 1, (n - 1) * FINE + 1); i = np.minimum(u.astype(int), n - 2); f = (u - i)[:, None]
    g = lambda a: a[i] * (1 - f) + a[i + 1] * f          # noqa: E731
    M = [np.asarray(m, np.float64) for m in M]
    return np.interp(u, np.arange(n), t), [(g(m[:, :3, 3]), g(m[:, :3, 1]), g(m[:, :3, 2])) for m in M], np.asarray(air, np.float64)[i]


def wall_slope(nx, ny):
    """How steep the walls of the track stay (rise over run): some stretches stand, others have slid into the track."""
    gx, gy = np.meshgrid(X0 + 4 * RES * np.arange(nx // 4 + 1), Y0 + 4 * RES * np.arange(ny // 4 + 1), indexing="ij")
    k = 1.75 + 0.75 * N.fbm2_grid(gx, gy, 0.42, 3, 0.6, 2.1, 411); b = N.fbm2_grid(gx, gy, 2.3, 2, 0.5, 2.1, 412)
    k = np.clip(k * np.clip(0.82 + 0.75 * b, 0.42, 1.35), 0.55, 3.2)
    # the last stretch is the one he looks back at from close by: dry powder that has run into the track, here more and there less, no edge like a cut
    u = np.clip((gy - 236.0) / 8.0, 0, 1); u = u * u * (3 - 2 * u); c = N.fbm2_grid(gx, gy, 1.25, 3, 0.6, 2.1, 413); d = N.fbm2_grid(gx, gy, 6.0, 2, 0.6, 2.1, 414)
    return (k * (1 - u) + np.clip(0.74 + 0.62 * c + 0.34 * d, 0.30, 1.7) * u).astype(np.float32)


@njit(inline="always", **_F)
def steep(k, T, now, ts):
    """Wall slope of snow that was cut at time T, at the time `now`. After ts (the stop) the snow is ploughed and falls back more."""
    if T > 1e8:
        return k * 25.0
    a = (now - T) / SLUMP
    if T > ts:
        k *= 1.0 - 0.45 * min((T - ts) / 0.6, 1.0)
    return k / min(max(a, 0.04), 1.0)


@njit(**_F)
def _press(D, T, t, x0, y0, k0, k1, F, Y, Z, air, px, py, tab):
    nx, ny = D.shape
    for k in range(k0, k1):
        if air[k] > 0.5:
            continue
        ox, oy, oz = F[k]
        h = math.sqrt(Y[k, 0] ** 2 + Y[k, 1] ** 2); ux, uy = Y[k, 0] / h, Y[k, 1] / h
        ax, ay = ox - 0.88 * ux, oy - 0.88 * uy; bx, by = ox + 1.00 * ux, oy + 1.00 * uy
        i0 = max(int((min(ax, bx) - 0.12 - x0) / RES), 0); i1 = min(int((max(ax, bx) + 0.12 - x0) / RES) + 2, nx)
        j0 = max(int((min(ay, by) - 0.12 - y0) / RES), 0); j1 = min(int((max(ay, by) + 0.12 - y0) / RES) + 2, ny)
        for i in range(i0, i1):
            x = x0 + i * RES
            for j in range(j0, j1):
                y = y0 + j * RES; dx, dy = x - ox, y - oy
                a = dx * ux + dy * uy
                if a < -0.88 or a > 1.0:
                    continue
                w = 0.0675 if a > 0.55 else 0.060
                if a > 0.80:
                    w *= math.sqrt(max(0.0, 1.0 - ((a - 0.80) / 0.21) ** 2))
                if abs(dx * uy - dy * ux) > w:
                    continue
                zb = oz - (dx * Z[k, 0] + dy * Z[k, 1]) / Z[k, 2]
                if a > 0.62:
                    zb += 0.55 * (a - 0.62) ** 2
                d = surf_at(x, y, px, py, tab) - zb + 0.022
                if d > 0.0 and t[k] < T[i, j]:
                    T[i, j] = t[k]
                if d > D[i, j]:
                    D[i, j] = d


@njit(**_F)
def _slump(D, T, K, I0, J0, now, ts):
    """Cone dilation like film.track, but walls need a moment to fall. The time of the cut travels with the snow."""
    nx, ny = D.shape; s = RES; q = RES * math.sqrt(2.0)
    for it in range(2):
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                k = K[(i + I0) >> 2, (j + J0) >> 2]
                for a, b, d in ((-1, 0, s), (0, -1, s), (-1, -1, q), (-1, 1, q)):
                    if D[i + a, j + b] > D[i, j]:
                        v = D[i + a, j + b] - steep(k, T[i + a, j + b], now, ts) * d
                        if v > D[i, j]:
                            D[i, j] = v; T[i, j] = T[i + a, j + b]
        for i in range(nx - 2, 0, -1):
            for j in range(ny - 2, 0, -1):
                k = K[(i + I0) >> 2, (j + J0) >> 2]
                for a, b, d in ((1, 0, s), (0, 1, s), (1, 1, q), (1, -1, q)):
                    if D[i + a, j + b] > D[i, j]:
                        v = D[i + a, j + b] - steep(k, T[i + a, j + b], now, ts) * d
                        if v > D[i, j]:
                            D[i, j] = v; T[i, j] = T[i + a, j + b]


@njit(**_F)
def _soft(D, w):
    """The same Gaussian as film.track lays on the finished track."""
    nx, ny = D.shape; r = len(w) - 1; A = D.copy(); B = D.copy()
    for i in range(r, nx - r):
        for j in range(ny):
            v = w[0] * D[i, j]
            for k in range(1, r + 1):
                v += w[k] * (D[i - k, j] + D[i + k, j])
            A[i, j] = v
    for i in range(nx):
        for j in range(r, ny - r):
            v = w[0] * A[i, j]
            for k in range(1, r + 1):
                v += w[k] * (A[i, j - k] + A[i, j + k])
            B[i, j] = v
    return B


class Groove:
    NONE = (np.zeros((4, 4), np.float32), np.array([0.0, 0.0, 1.0, 0.0, 1.0, 0.0]))         # an empty window

    def __init__(self, rig, te):
        self.t, self.sk, self.air = fine(rig["t"], [rig["ski_" + s] for s in "LR"], te["air"]); self.t = self.t.copy(); self.p = te["pillow"].astype(float); self.last = (None, None)
        g = np.exp(-0.5 * (np.arange(int(4 * SOFT + 0.5) + 1) / SOFT) ** 2); self.w = (g / (g[0] + 2 * g[1:].sum())).astype(np.float32)
        self.nx, self.ny = int((X1 - X0) / RES) + 1, int((Y1 - Y0) / RES) + 1; self.K = wall_slope(self.nx, self.ny); self.ts = float(te["t_slash"]); self.go = min(3.40, float(te["t_push"]) - 0.05)

    def at(self, t):
        """(depth raster, [first cell x, y in the big raster, used cells from-to in x, in y]) or an empty window when nothing is being cut."""
        if not self.go <= t <= 35.30:
            return self.NONE
        if self.last[0] == t:
            return self.last[1]
        kt = int(np.searchsorted(self.t, t + 1e-6)); q = []
        for F, Y, _ in self.sk:
            h = Y[kt - 1, :2] / np.linalg.norm(Y[kt - 1, :2]); q += [F[kt - 1, :2] - 0.88 * h, F[kt - 1, :2] + 1.0 * h]
        q = np.array(q); lo, hi = q.min(0), q.max(0)
        c = lambda v, o: int(math.floor((v - o) / RES))          # noqa: E731
        i0, j0 = max(c(lo[0] - OUT, X0), 0) // 4 * 4, max(c(lo[1] - OUT, Y0), 0) // 4 * 4
        i1, j1 = min(c(hi[0] + OUT, X0), self.nx), min(c(hi[1] + OUT, Y0), self.ny)
        D = np.zeros((i1 - i0, j1 - j0), np.float32); T = np.full(D.shape, 1e9, np.float32); x0, y0 = X0 + i0 * RES, Y0 + j0 * RES
        for F, Y, Z in self.sk:
            near = (np.abs(F[:kt, 0] - (lo[0] + hi[0]) / 2) < (hi[0] - lo[0]) / 2 + OUT + 1.1) & (np.abs(F[:kt, 1] - (lo[1] + hi[1]) / 2) < (hi[1] - lo[1]) / 2 + OUT + 1.1)
            k0 = int(np.argmax(near)); _press(D, T, self.t, x0, y0, k0, kt, F, Y, Z, self.air, float(self.p[0]), float(self.p[1]), PROFILE)
        _slump(D, T, self.K, i0, j0, float(t), self.ts)
        w = np.array([i0, j0, max(c(lo[0] - IN, X0) - i0, 2), min(c(hi[0] + IN, X0) - i0, i1 - i0 - 4), max(c(lo[1] - IN, Y0) - j0, 2), min(c(hi[1] + IN, Y0) - j0, j1 - j0 - 4)], np.float64)
        self.last = (t, (_soft(D, self.w), w))
        return self.last[1]
