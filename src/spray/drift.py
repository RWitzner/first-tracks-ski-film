"""Spindrift: fine snow that the wind drags along the crest of the snow nose in thin ribbons and blows out over its edge, until he has landed.
Too thin to push the air around, so it simply follows an analytic wind with eddies. On the windward side the stream climbs the flank and runs
along the crest. At the edge and at the sharp lee side it lets go of the snow, hangs in free air, mixes and thins out: the ground 15 m further
down never sees it."""
import math
import os
import numpy as np
from numba import njit, prange
from shared import config as C, noise as N
from shared.slope import PROFILE
from film.surface import surf_at, edge_y, crest_x, nose_at, EDGE
from spray import air as A, data as D, events as EV

_P = dict(parallel=True, fastmath=True, cache=True)
FROM, WIDE = -14.0, (-1.6, 0.7)      # where the wind picks it up: y of the far end, metres to the windward and to the lee side of the crest line
RATE, KG = 1400.0, 1.45e-5            # parents per square metre and second, before they gather in ribbons; kilograms of one


@njit(**_P)
def _crest(y):
    o = np.empty(y.size)
    for i in prange(y.size):
        o[i] = crest_x(y[i])
    return o


@njit(**_P)
def _edge(x):
    o = np.empty(x.size)
    for i in prange(x.size):
        o[i] = edge_y(x[i])
    return o


@njit(**_P)
def _step(P, I, t, dt, px, py, tab, wx, wy, seed):
    for a in prange(len(P)):
        if P[a, A.MASS] <= 0:
            continue
        x, y, z = P[a, 0], P[a, 1], P[a, 2]
        ly = edge_y(x); yc = min(y, ly - 0.15); xc = crest_x(yc); d = x - xc
        zc = nose_at(xc, yc); fall = (zc - nose_at(crest_x(yc - 0.4), yc - 0.4)) / 0.4        # height of the crest beside it, and how it falls towards the edge
        ahead = max(y - ly, 0.0); aside = max(d - 0.25, 0.0); q = ahead + aside
        free = 1.0 - (1.0 - N.smoothstep(-0.1, 1.2, y - ly)) * (1.0 - N.smoothstep(0.30, 1.30, d))
        # boundary layer on the snow; past the edge and the lee side the stream goes straight on and mixes with the still air below it
        g = surf_at(x, y, px, py, tab); hgt = z - g
        prof = min(max(math.log(max(hgt, 0.002) / 0.0006) / 7.8, 0.12), 1.15)
        jet = 1.0 / (1.0 + math.exp(-(z - zc + 0.05 + 0.28 * ahead * math.exp(-ahead / 5.0) + 0.12 * aside) / (0.05 + 0.13 * q)))
        s = prof * (1 - free) + free * (0.10 + 0.95 * jet) / (1.0 + 0.09 * q)
        gust = 0.80 + 0.40 * N.n2(t * 0.42, 1.7, 881) + 0.22 * N.n2(t * 1.3 - y * 0.2, x * 0.10, 882)
        u = wx * s * gust; v = wy * s * gust; w = free * v * fall * math.exp(-q / 2.5)
        # eddies: small near the snow, large in the mixing layer
        ex = P[a, A.DX]; ey = P[a, A.DY]
        P[a, A.DX] += u * dt; P[a, A.DY] += v * dt
        e1, e2, e3 = N.curl3(x - ex, y - ey, z + 0.5 * t, 0.62, 891)
        f1, f2, f3 = N.curl3(x - ex, y - ey, z + 0.8 * t, 0.20, 895)
        m = (0.10 + 0.42 * free) * (0.35 + 0.65 * s)
        k = min(hgt / 0.10, 1.0)
        u += m * (0.75 * e1 + 0.45 * f1); v += m * (0.75 * e2 + 0.45 * f2); w += m * k * (0.75 * e3 + 0.45 * f3)
        # the snow itself carries the flow: up the windward side and down along the crest
        if free < 0.95:
            gx = max((surf_at(x + 0.2, y, px, py, tab) - g) / 0.2, 0.0)
            w += (1.0 - free) * ((u * gx + v * fall) * math.exp(-hgt / 0.5) + 0.55 * math.exp(-hgt / 0.05) * max(0.0, N.n2(x / 0.7 + 3.0 * t, y / 0.7 - 6.0 * t, 885)) * prof)
        w -= P[a, A.TAU]
        b = dt / (0.03 + dt)
        for c, o in ((3, u), (4, v), (5, w)):
            P[a, c] += b * (o - P[a, c])
        x += P[a, 3] * dt; y += P[a, 4] * dt; z += P[a, 5] * dt
        g = surf_at(x, y, px, py, tab)
        if z < g + 0.003:
            z = g + 0.003 + 0.02 * N.rnd(int(I[a]), int(t * 240), 3, seed) ** 3
            P[a, 5] = abs(P[a, 5]) * 0.4
            if free > 0.5:
                P[a, A.MASS] = 0.0
        P[a, 0] = x; P[a, 1] = y; P[a, 2] = z; P[a, A.AGE] += dt
        P[a, A.SIZE] += dt * (0.004 + 0.022 * free); P[a, A.MASS] *= 1.0 - 0.80 * free * dt


def bake(ride, hz=120, wid=62):
    rng = np.random.default_rng(4401); path = os.path.join(D.PARTS, "drift"); os.makedirs(path, exist_ok=True)
    for f in os.listdir(path):
        os.remove(os.path.join(path, f))
    wx, wy = EV.RIDGE_WIND; px, py = ride.pillow; dt = 1 / hz; end = float(ride.te["landings"][0, 0]) + 0.3      # by then he is in his own cloud
    P = np.zeros((0, A.NCOL), np.float32); I = np.zeros(0, np.uint32); made = 0; t = -4.5
    while t < end:
        n = int(rng.poisson(RATE * (EDGE - FROM) * (WIDE[1] - WIDE[0]) * dt)) if t < end - 0.6 else 0
        if n:
            q = np.zeros((n, A.NCOL), np.float32)
            y = rng.uniform(FROM, EDGE, n); d = rng.uniform(*WIDE, n); x = _crest(y) + d
            # ribbons: long along the wind, narrow across, drifting with it
            c = x - wx / wy * y
            rib = N.fbm3_points(np.stack([c / 0.40, (y - 2.6 * t) / 6.5, np.full(n, t * 0.35)], -1), 1.0, 3, 0.6, 2.1, 871)
            gust = 0.6 + 0.6 * N.fbm3_points(np.stack([np.full(n, t * 0.45), y / 9.0, c / 14.0], -1), 1.0, 2, 0.5, 2.0, 874)
            keep = rng.random(n) < np.clip(1.5 * rib + 0.10, 0.015, 1.0) * np.clip(gust, 0.1, 1.2) * np.clip((d - WIDE[0]) / 0.5, 0, 1) * np.clip((WIDE[1] - d) / 0.4, 0, 1)
            keep &= y < _edge(x) - 0.05
            x, y = x[keep], y[keep]; n = len(x); q = q[:n]
            q[:, 0], q[:, 1] = x, y; q[:, 2] = ride.surf(x, y) + 0.004 + rng.exponential(0.085, n)
            q[:, 4] = 1.5; q[:, A.MASS] = KG * EV.SPINDRIFT; q[:, A.TAU] = rng.uniform(0.18, 0.60, n); q[:, A.SIZE] = 0.010
            P = np.concatenate([P, q]); I = np.concatenate([I, np.arange(made, made + n, dtype=np.uint32)]); made += n
        _step(P, I, t, dt, px, py, PROFILE, wx, wy, 5)
        t += dt
        k = int(round(t * hz))
        if k % 24 == 0:
            a = (P[:, A.MASS] > 0.04 * KG * EV.SPINDRIFT) & (P[:, A.AGE] < 7.0) & (P[:, 1] < 16.0); P, I = P[a], I[a]
        if k % (hz // C.FPS) == 0 and k >= 0:
            f = k // (hz // C.FPS); H = ride.at(ride.head, f / C.FPS)
            np.savez(os.path.join(path, "%04d.npz" % f), **D.pack(H[:3, 3], H[:3, 1], P[:, :3].astype(np.float64), P[:, 3:6].astype(np.float64), P, np.zeros(len(P), np.int8), I, wid, rmax=40.0))
    print("[drift] made %d, alive at the end %d" % (made, len(P)), flush=True)
