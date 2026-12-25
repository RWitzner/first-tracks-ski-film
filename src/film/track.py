"""What the skis do to the snow: a height map of the track, cut by the skis' real footprint at 240 Hz, with walls that
slump to a natural angle, plus the apron of thrown snow on the outside of the turns. Every cell knows when it is cut,
so any moment of the film can be evaluated on its own. Writes assets/track.npz.

  python -m film.track        (from src/, after film.rig)
"""
import math
import os
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from shared import config as C, noise as N
from shared.slope import PROFILE
from film.surface import surf_at
from film.groove import fine, steep, wall_slope, SOFT

X0, X1, Y0, Y1, RES = -12.0, 12.0, -10.0, 268.0, 0.02
AX0, AX1, AY0, AY1, ARES = -14.0, 16.0, -10.0, 272.0, 0.06
FAR = 1e9


@njit(cache=True, fastmath=True)
def _cut(D, D1, T1, T2, t, F, Y, Z, air, px, py, tab):
    """Press the footprint of one ski into the snow for every time sample."""
    nx, ny = D.shape
    for k in range(len(t)):
        if air[k] > 0.5:
            continue
        ox, oy, oz = F[k]
        sx, sy, sz = Y[k]
        h = math.sqrt(sx * sx + sy * sy)
        ux, uy = sx / h, sy / h
        nxn, nyn, nzn = Z[k]
        # plan-view box around the ski
        ax, ay = ox - 0.88 * ux, oy - 0.88 * uy
        bx, by = ox + 1.00 * ux, oy + 1.00 * uy
        i0 = max(int((min(ax, bx) - 0.12 - X0) / RES), 1); i1 = min(int((max(ax, bx) + 0.12 - X0) / RES) + 2, nx - 1)
        j0 = max(int((min(ay, by) - 0.12 - Y0) / RES), 1); j1 = min(int((max(ay, by) + 0.12 - Y0) / RES) + 2, ny - 1)
        for i in range(i0, i1):
            x = X0 + i * RES
            for j in range(j0, j1):
                y = Y0 + j * RES
                dx, dy = x - ox, y - oy
                a = dx * ux + dy * uy
                if a < -0.88 or a > 1.0:
                    continue
                c = dx * uy - dy * ux
                w = 0.0675 if a > 0.55 else 0.060
                if a > 0.80:
                    w *= math.sqrt(max(0.0, 1.0 - ((a - 0.80) / 0.21) ** 2))
                if abs(c) > w:
                    continue
                zb = oz - (dx * nxn + dy * nyn) / nzn
                if a > 0.62:
                    zb += 0.55 * (a - 0.62) ** 2        # rockered tip
                d = surf_at(x, y, px, py, tab) - zb + 0.022        # the slot is a little deeper than the base, so the top sheet stays clear
                if d <= 0.0:
                    continue
                if d > D[i, j]:
                    D[i, j] = d; T2[i, j] = t[k]
                if t[k] < T1[i, j]:
                    T1[i, j] = t[k]; D1[i, j] = d


@njit(cache=True, fastmath=True)
def _slump(D, D1, T1, T2, K, ts):
    """Cone dilation: walls no steeper than K (rise over run, varies in space). Times travel with the snow."""
    nx, ny = D.shape
    s = RES; q = RES * math.sqrt(2.0)
    for it in range(2):
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                k = K[i >> 2, j >> 2]
                for a, b, d in ((-1, 0, s), (0, -1, s), (-1, -1, q), (-1, 1, q)):
                    v = D[i + a, j + b] - steep(k, T1[i + a, j + b], FAR, ts) * d if D[i + a, j + b] > D[i, j] else 0.0
                    if v > D[i, j]:
                        r = D1[i + a, j + b] / max(D[i + a, j + b], 1e-4); D[i, j] = v; D1[i, j] = r * v; T1[i, j] = T1[i + a, j + b]; T2[i, j] = T2[i + a, j + b]
        for i in range(nx - 2, 0, -1):
            for j in range(ny - 2, 0, -1):
                k = K[i >> 2, j >> 2]
                for a, b, d in ((1, 0, s), (0, 1, s), (1, 1, q), (1, -1, q)):
                    v = D[i + a, j + b] - steep(k, T1[i + a, j + b], FAR, ts) * d if D[i + a, j + b] > D[i, j] else 0.0
                    if v > D[i, j]:
                        r = D1[i + a, j + b] / max(D[i + a, j + b], 1e-4); D[i, j] = v; D1[i, j] = r * v; T1[i, j] = T1[i + a, j + b]; T2[i, j] = T2[i + a, j + b]


@njit(cache=True, fastmath=True)
def _apron(A, TA, t, F, vel, an, load, depth, air, slash, rng):
    nx, ny = A.shape
    for k in range(len(t)):
        if air[k] > 0.5:
            continue
        v = math.sqrt(vel[k, 0] ** 2 + vel[k, 1] ** 2)
        if v < 1.0:
            continue
        ux, uy = vel[k, 0] / v, vel[k, 1] / v
        side = -1.0 if an[k] > 0 else 1.0                   # outside of the turn, as seen along the travel direction
        flux = v * max(depth[k], 0.0) * (0.25 + min(abs(an[k]) / 9.0, 1.3)) * load[k] / 240.0
        m = 26
        for q in range(m):
            r = rng.random(5)
            if slash[k] > 0.05:
                d = 0.3 + 5.5 * r[0] ** 1.6
                fx, fy = ux * d + (r[1] - 0.5) * 2.2, uy * d + (r[2] - 0.5) * 0.8
                w = flux * 5.0 * slash[k] * math.exp(-d / 2.2) / m
            else:
                s = side if r[3] < 0.5 + 0.45 * min(abs(an[k]) / 6.0, 1.0) else -side
                d = 0.22 - 0.75 * math.log(1.0 - 0.97 * r[0])
                f = (r[1] - 0.2) * 1.6
                fx, fy = uy * d * s + ux * f, -ux * d * s + uy * f
                w = flux / m
            x, y = F[k, 0] + fx, F[k, 1] + fy
            i, j = int((x - AX0) / ARES), int((y - AY0) / ARES)
            if 1 <= i < nx - 1 and 1 <= j < ny - 1:
                A[i, j] += w / (ARES * ARES)
                tt = t[k] + 0.12 + 0.10 * d
                if tt < TA[i, j]:
                    TA[i, j] = tt


def build():
    r = np.load(os.path.join(C.ASSETS, "rig.npz")); te = np.load(os.path.join(C.ASSETS, "telemetry.npz"))
    t = r["t"]
    nx, ny = int((X1 - X0) / RES) + 1, int((Y1 - Y0) / RES) + 1
    D = np.zeros((nx, ny), np.float32); D1 = np.zeros((nx, ny), np.float32); T1 = np.full((nx, ny), FAR, np.float32); T2 = np.full((nx, ny), FAR, np.float32)
    px, py = te["pillow"]; ts = float(te["t_slash"])
    tf, sk, af = fine(t, [r["ski_" + s] for s in "LR"], te["air"])
    for F, Y, Z in sk:
        _cut(D, D1, T1, T2, tf, F, Y, Z, af, float(px), float(py), PROFILE)
    K = wall_slope(nx, ny); stop = (T1 > ts + 0.25) & (T1 < FAR) & (D > 0.05)
    _slump(D, D1, T1, T2, K, ts)
    m = T1 < FAR
    def fill(a, sig=1.3):
        """Smooth inside the cut and continue a little outside it, so no cell edges show at the moving front."""
        w = gaussian_filter(m.astype(np.float32), sig); return np.where(w > 1e-4, gaussian_filter(np.where(m, a, 0).astype(np.float32), sig) / np.maximum(w, 1e-4), FAR)
    R1 = np.clip(fill(np.where(D > 1e-3, D1 / np.maximum(D, 1e-3), 1.0)), 0, 1); T1, T2 = fill(T1), fill(T2)
    # the slots he stands in before pushing off, as a small raster of their own
    n0 = np.searchsorted(t, float(te["t_push"]) - 0.05); bi, bj = int((-2.2 - X0) / RES), int((-8.8 - Y0) / RES); ni, nj = int(3.2 / RES), int(4.6 / RES)
    d0 = np.zeros((nx, ny), np.float32); q0 = np.zeros((nx, ny), np.float32); q1 = np.full((nx, ny), FAR, np.float32); q2 = q1.copy()
    for s in "LR":
        M = r["ski_" + s].astype(np.float64)[:n0:40]
        _cut(d0, q0, q1, q2, t[:n0:40], M[:, :3, 3].copy(), M[:, :3, 1].copy(), M[:, :3, 2].copy(), te["air"].astype(np.float64)[:n0:40], float(px), float(py), PROFILE)
    _slump(d0, q0, q1, q2, K, FAR)
    D0 = gaussian_filter(d0, 0.8)[bi:bi + ni, bj:bj + nj]; box0 = np.array([X0 + bi * RES, Y0 + bj * RES, RES])
    # skis are thinner than the slot they plough: soften the bottom, keep the rim fairly crisp
    D2 = gaussian_filter(D, SOFT)
    A = np.zeros((int((AX1 - AX0) / ARES) + 1, int((AY1 - AY0) / ARES) + 1)); TA = np.full(A.shape, FAR)
    rng = np.random.default_rng(5)
    _apron(A, TA, t, te["feet"].astype(np.float64), te["vel"], te["a_lat"], np.clip(te["load"], 0, 4), te["depth"], te["air"].astype(np.float64), te["slash"], rng)
    A = gaussian_filter(A, 1.3)
    m = TA < FAR
    w = gaussian_filter(m.astype(float), 1.5); TA = np.where(w > 1e-4, gaussian_filter(np.where(m, TA, 0), 1.5) / np.maximum(w, 1e-4), FAR)
    A = 0.16 * A; A = A / (1.0 + A / 0.16)
    # where he brakes, the snow in front of the skis escapes past tips and tails and is left as low banks on both sides
    w = gaussian_filter(stop.astype(np.float32), 8.0); b = np.clip(w * (1.0 - gaussian_filter((D > 0.04).astype(np.float32), 2.0)) / 0.30, 0, 1)
    gx, gy = np.meshgrid(AX0 + ARES * np.arange(A.shape[0]), AY0 + ARES * np.arange(A.shape[1]), indexing="ij")
    i, j = np.round((gx - X0) / RES).astype(int), np.round((gy - Y0) / RES).astype(int); ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny); i, j = np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)
    b = np.where(ok, b[i, j], 0.0) * (0.55 + 0.75 * N.fbm2_grid(gx, gy, 0.55, 3, 0.6, 2.1, 415)); tb = gaussian_filter(np.where(stop, T1, 0).astype(np.float32), 8.0) / np.maximum(w, 1e-4)
    b = np.clip(b, 0, None) * 0.13; TA = np.where((b > 0.002) & (TA > 1e8), tb[i, j] + 0.25, TA); A = np.maximum(A, gaussian_filter(b, 0.8))
    np.savez_compressed(os.path.join(C.ASSETS, "track.npz"), D=D2.astype(np.float32), R1=np.clip(R1, 0, 1).astype(np.float32), T1=T1.astype(np.float32), T2=T2.astype(np.float32), D0=D0.astype(np.float32), box0=box0, A=A.astype(np.float32), TA=TA.astype(np.float32),
             box=np.array([X0, Y0, RES, AX0, AY0, ARES]))
    print("track cells cut %.1f m2, max depth %.2f m, apron max %.3f m, sum %.1f m3" % ((D > 0.01).sum() * RES * RES, D.max(), A.max(), A.sum() * ARES * ARES))


if __name__ == "__main__":
    build()
