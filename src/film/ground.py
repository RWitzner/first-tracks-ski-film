"""The snow surface for the camera: one fan-shaped mesh per frame, dense where the lens looks, holding everything from
millimetre crumbs in the track to the shape of the slope. All texture is a pure function of world position (and time,
for the track), band-limited by the local vertex spacing, so it stands still while the camera flies over it."""
import math
import os
import numpy as np
from numba import njit, prange
from shared import config as C, noise as N
from shared.slope import PROFILE
from film.surface import surf_at
from film.groove import Groove
from rocks.drift import raise_snow

_F = dict(fastmath=True, cache=True)
NA, SHARE = 1700, 0.86          # angular samples, share of them inside the view fan


@njit(inline="always", **_F)
def _bil(a, u, v):
    i = int(u); j = int(v)
    fu = u - i; fv = v - j
    return (a[i, j] * (1 - fu) + a[i + 1, j] * fu) * (1 - fv) + (a[i, j + 1] * (1 - fu) + a[i + 1, j + 1] * fu) * fv


@njit(inline="always", **_F)
def _cub(a, u, v):
    """Catmull-Rom sampling of a raster."""
    i = int(u); j = int(v); fu = u - i; fv = v - j
    wu0 = fu * (-0.5 + fu * (1.0 - 0.5 * fu)); wu1 = 1.0 + fu * fu * (-2.5 + 1.5 * fu); wu2 = fu * (0.5 + fu * (2.0 - 1.5 * fu)); wu3 = fu * fu * (-0.5 + 0.5 * fu)
    wv0 = fv * (-0.5 + fv * (1.0 - 0.5 * fv)); wv1 = 1.0 + fv * fv * (-2.5 + 1.5 * fv); wv2 = fv * (0.5 + fv * (2.0 - 1.5 * fv)); wv3 = fv * fv * (-0.5 + 0.5 * fv)
    s = 0.0
    for p, wp in ((-1, wu0), (0, wu1), (1, wu2), (2, wu3)):
        s += wp * (a[i + p, j - 1] * wv0 + a[i + p, j] * wv1 + a[i + p, j + 1] * wv2 + a[i + p, j + 2] * wv3)
    return s


@njit(**_F)
def _pocks(x, y, cell, seed, dens, sp):
    """Dents and lumps left by snow that fell from branches: a bowl with a soft rim and often the clump still in it."""
    k = N.lod(cell * 0.45, sp)
    if k <= 0.0 or dens <= 0.01:
        return 0.0
    ix = int(math.floor(x / cell)); iy = int(math.floor(y / cell)); z = 0.0
    for i in range(ix - 1, ix + 2):
        for j in range(iy - 1, iy + 2):
            w = (dens - N.rnd(i, j, 5, seed)) / (0.22 * dens + 0.004)      # a dent fades in with the density, it is never cut
            if w <= 0.0:
                continue
            if w > 1.0:
                w = 1.0
            cx = (i + N.rnd(i, j, 1, seed)) * cell; cy = (j + N.rnd(i, j, 2, seed)) * cell
            r = cell * (0.16 + 0.30 * N.rnd(i, j, 3, seed) ** 2)
            e = N.rnd(i, j, 7, seed); ca = math.cos(3.1 * e); sa = math.sin(3.1 * e); st = 0.62 + 0.38 * N.rnd(i, j, 8, seed)
            qx = (x - cx) * ca + (y - cy) * sa; qy = ((y - cy) * ca - (x - cx) * sa) * st
            d = math.hypot(qx, qy) / r
            if d > 2.4:
                continue
            d *= 1.0 + 0.34 * N.n2(x / (1.1 * r) + i, y / (1.1 * r), seed + 3) + 0.16 * N.n2(x / (0.45 * r), y / (0.45 * r) + j, seed + 4)
            fresh = N.rnd(i, j, 4, seed)
            if fresh < 0.62:            # half filled in again by later snowfall
                z -= w * r * (0.10 + 0.26 * fresh) * math.exp(-d * d * 1.1)
            else:
                z += w * r * (0.36 - 0.35 * r) * (-math.exp(-d * d * 1.25)) + w * r * (0.05 * math.exp(-((d - 1.35) / 0.42) ** 2) * (1.0 + N.n2(x / (0.5 * r), y / (0.5 * r), seed + 6)))
                q = 1.0 - (d / (0.35 + 0.35 * e)) ** 2
                if q > 0:
                    # the clump broke when it hit: a few angular bits, never one smooth ball
                    c = 0.62 + 0.85 * N.n2(x / (0.34 * r), y / (0.34 * r), seed + 9) + 0.40 * N.n2(x / (0.13 * r), y / (0.13 * r), seed + 10)
                    if c > 0:
                        z += w * r * 0.36 * min(1.35 * q, 0.8) * min(c, 1.25)
    return z * k


@njit(**_F)
def _crumbs(x, y, cell, seed, dens, sp):
    """Lumps that rolled down from the walls and came to rest: rounded, uneven, half sunk in."""
    k = N.lod(cell * 0.7, sp)
    if k <= 0.0 or dens <= 0.01:
        return 0.0
    ix = int(math.floor(x / cell)); iy = int(math.floor(y / cell)); z = 0.0
    for i in range(ix - 1, ix + 2):
        for j in range(iy - 1, iy + 2):
            w = (dens - N.rnd(i, j, 5, seed)) / (0.18 * dens + 0.004)
            if w <= 0.0:
                continue
            r = cell * (0.13 + 0.30 * N.rnd(i, j, 3, seed) ** 2.2) * min(w, 1.0) ** 0.5
            dx = x - (i + N.rnd(i, j, 1, seed)) * cell; dy = y - (j + N.rnd(i, j, 2, seed)) * cell
            e = 6.283 * N.rnd(i, j, 7, seed); ca = math.cos(e); sa = math.sin(e)
            qx = dx * ca + dy * sa; qy = (dy * ca - dx * sa) * (1.0 + 0.7 * N.rnd(i, j, 8, seed))
            d = math.sqrt(qx * qx + qy * qy) / r
            if d > 1.7:
                continue
            d *= 1.0 + 0.30 * N.n2(x / (0.8 * r) + i, y / (0.8 * r) + j, seed + 3)
            if d < 1.0:
                z = max(z, r * (0.95 * math.sqrt(1.0 - d * d) - 0.25))
    return z * k


def hare_track(P, seed=3):
    """A snowshoe hare has crossed the glade: groups of four prints, two small forefeet and the two long hind feet ahead of them.
    P: points it passes. Rows: x, y, direction, half length, half width, depth. The first row holds the bounding box."""
    P = np.asarray(P, float); rng = np.random.default_rng(seed); q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); C_ = []
    for k in range(1, len(q) - 2):
        u = np.linspace(0, 1, 60, endpoint=False)[:, None]; a, b, c, d = q[k - 1:k + 3]
        C_.append(b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a))))
    c = np.vstack(C_ + [P[-1:]]); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))]); s = 0.3; out = []
    while s < L[-1] - 0.5:
        x, y = np.interp(s, L, c[:, 0]), np.interp(s, L, c[:, 1]); x1, y1 = np.interp(s + 0.4, L, c[:, 0]), np.interp(s + 0.4, L, c[:, 1])
        a = math.atan2(y1 - y, x1 - x) + rng.normal(0, 0.07); ca, sa = math.cos(a), math.sin(a); w = rng.uniform(0.85, 1.15)
        for al, sd, ln, wd, dp in ((0.0, -0.028, 0.038, 0.029, 0.040), (0.105, 0.030, 0.038, 0.029, 0.042), (0.30, -0.082 * w, 0.078, 0.043, 0.060), (0.32, 0.080 * w, 0.078, 0.043, 0.062)):
            al += rng.normal(0, 0.012); sd += rng.normal(0, 0.007)
            out.append((x + al * ca - sd * sa, y + al * sa + sd * ca, a + math.copysign(0.13, -sd) * (ln > 0.05) + rng.normal(0, 0.06), ln * rng.uniform(.9, 1.15), wd * rng.uniform(.9, 1.15), dp * rng.uniform(.75, 1.25)))
        s += rng.uniform(0.80, 1.35)
    o = np.array(out); return np.vstack([[o[:, 0].min() - 0.4, o[:, 0].max() + 0.4, o[:, 1].min() - 0.4, o[:, 1].max() + 0.4, 0, 0], o])


@njit(**_F)
def _prints(x, y, sp, pr):
    k = N.lod(0.05, sp); z = 0.0
    if k <= 0.0:
        return 0.0
    for q in range(1, pr.shape[0]):
        dx = x - pr[q, 0]; dy = y - pr[q, 1]
        if dx * dx + dy * dy > 0.05:
            continue
        c = math.cos(pr[q, 2]); s = math.sin(pr[q, 2]); a = (dx * c + dy * s) / pr[q, 3]; b = (dy * c - dx * s) / pr[q, 4]
        b *= 1.0 + 0.16 * a                                  # toes spread, heels are narrow
        d = math.sqrt(a * a + b * b) * (1.0 + 0.16 * N.n2(x / 0.045, y / 0.045, 583)); m = d * d
        z += pr[q, 5] * (-1.0 / (1.0 + 0.8 * m * m * m) + 0.20 * math.exp(-((d - 1.55) / 0.42) ** 2) * (1.0 - 0.5 * a / (1.0 + abs(a))))
    return z * k


@njit(**_F)
def _floor(x, y, u, v, sp, cut, D, T1, res):
    """The packed bottom of the track: smooth, combed along the skis' travel, with crumbs from the walls."""
    z = 0.010 * N.n2(x / 0.62, y / 0.62, 631) + 0.0055 * N.n2(x / 0.23, y / 0.23, 632) + 0.0012 * N.fbm2(x, y, 0.05, 3, 0.6, 2.1, 633, sp)
    k = N.lod(0.020, sp)
    if k > 0.0:
        c = 0.45; qx = x / c - 0.5; qy = y / c - 0.5; i0 = int(math.floor(qx)); j0 = int(math.floor(qy)); fx = qx - i0; fy = qy - j0
        fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); g = 0.0
        for i in range(2):
            for j in range(2):
                cx = (i0 + i + 0.5) * c; cy = (j0 + j + 0.5) * c; uu = u + (cx - x) / res; vv = v + (cy - y) / res
                if not (8.0 < uu < D.shape[0] - 9.0 and 8.0 < vv < D.shape[1] - 9.0):
                    continue
                a = _bil(T1, uu + 6, vv); b = _bil(T1, uu - 6, vv); e = _bil(T1, uu, vv + 6); f = _bil(T1, uu, vv - 6)
                if a > 1e6 or b > 1e6 or e > 1e6 or f > 1e6:
                    continue
                tx = a - b; ty = e - f; L = math.hypot(tx, ty)
                if L < 1e-6:
                    continue
                tx /= L; ty /= L; al = (x - cx) * tx + (y - cy) * ty; ac = (y - cy) * tx - (x - cx) * ty; h = (i0 + i) * 7 + (j0 + j) * 13
                g += (fx if i else 1 - fx) * (fy if j else 1 - fy) * (N.n2(ac / 0.021 + h * 3.7, al / 0.85, 641) + 0.7 * N.n2(ac / 0.052 + h * 1.9, al / 1.3, 642))
        z += k * 0.0032 * g
    s = math.hypot(_bil(D, u + 7, v) - _bil(D, u - 7, v), _bil(D, u, v + 7) - _bil(D, u, v - 7)) / (14.0 * res)
    near = N.smoothstep(0.10, 0.55, s); cl = N.smoothstep(-0.10, 0.45, N.n2(x / 0.55, y / 0.55, 651))
    den = 0.05 + 0.30 * cl + 0.42 * near
    return z + _crumbs(x, y, 0.21, 661, 0.55 * den, sp) + _crumbs(x, y, 0.095, 671, 0.8 * den, sp) + _crumbs(x, y, 0.045, 681, den, sp)


ROLLS = np.array([(-1.05, 1.2, 6.9, .034, .12), (0.70, 2.6, 4.6, .024, .06), (1.75, 1.5, 8.2, .040, .14), (-2.10, 2.9, 5.0, .027, .07), (2.65, 0.9, 4.2, .030, .09), (-0.30, 3.6, 8.8, .029, .08),
                  (-2.90, 1.4, 7.4, .036, .11)])       # x where it starts, y from .. to, half width of the furrow, radius of the ball (m)


@njit(**_F)
def _fallen(x, y, sp):
    """At the foot of the drop: snow has come off the edge before him. Dents and broken lumps where it hit, and balls that rolled on and left a dotted furrow."""
    d = N.smoothstep(0.9, 1.9, y) * (1.0 - N.smoothstep(4.5, 10.0, y)) * (1.0 - N.smoothstep(2.6, 5.2, abs(x)))
    if d <= 0.0:
        return 0.0
    q = d * (0.15 + 0.85 * N.smoothstep(-0.25, 0.40, N.n2(x / 1.3, y / 1.6, 701)))
    z = 0.85 * _pocks(x, y, 0.62, 703, 0.34 * q, sp) + _pocks(x, y, 0.27, 705, 0.32 * q, sp) + _crumbs(x, y, 0.24, 707, 0.16 * q, sp) + _crumbs(x, y, 0.10, 709, 0.22 * q, sp) + _crumbs(x, y, 0.05, 711, 0.20 * q, sp)
    for i in range(ROLLS.shape[0]):
        x0, a, b, w, r = ROLLS[i, 0], ROLLS[i, 1], ROLLS[i, 2], ROLLS[i, 3], ROLLS[i, 4]
        c = x0 + 0.42 * N.n2(y / 1.7, 3.0 * i, 713) + 0.10 * N.n2(y / 0.55, 5.0 * i, 714) + (0.16 * N.rnd(i, 3, 1, 717) - 0.03) * (y - a) * math.copysign(1.0, x0); e = abs(x - c)
        if e > 0.6 or y < a - 0.3 or y > b + 0.4:
            continue
        on = N.smoothstep(a - 0.1, a + 0.2, y) * (1.0 - N.smoothstep(b - 0.10, b + 0.02, y)); hop = N.smoothstep(-0.45, 0.35, math.sin(y * 6.283 / (4.6 * r + 0.16) + 2.1 * i) + 0.9 * N.n2(y / 0.5, 7.0 * i, 716))
        u = e / (w * (0.75 + 0.5 * hop)); z += on * w * (-(0.12 + 0.62 * hop) * math.exp(-u * u) + 0.09 * hop * math.exp(-((u - 1.8) / 0.6) ** 2)) * N.lod(w, sp)
        g = math.hypot(x - c, (y - b) * 0.9) / r * (1.0 + 0.22 * N.n2(x / (0.7 * r), y / (0.7 * r), 715 + i))
        if g < 1.0:
            z += r * (0.95 * math.sqrt(1.0 - g * g) - 0.10) * N.lod(r, sp)
    return z


@njit(**_F)
def height_at(x, y, sp, t, px, py, tab, tr, gi, gs, pr, D, R1, T1, T2, D0, A, TA, box, now, nw):
    """Returns height, disturbed-snow weight, litter weight."""
    z = surf_at(x, y, px, py, tab)
    dist = 0.0; litter = 0.0; chop = 1.0
    # --- wind work near the crest, soft storm snow below -------------------------------------------
    ridge = 1.0 - N.smoothstep(-0.5, 9.0, y - 0.25 * max(abs(x) - 15.0, 0.0))
    lee = 1.0 - ridge
    if ridge > 0.0:
        wx = x + 0.35 * N.n2(x / 2.3, y / 2.3, 501); wy = y + 0.30 * N.n2(x / 1.9, y / 1.9, 502)
        rip = N.n2(wx / 1.9, wy / 0.42, 503)
        z += ridge * 0.011 * N.lod(0.42, sp) * (1.0 - abs(rip) * 1.7)
        z += ridge * 0.045 * N.lod(0.9, sp) * (N.n2(wx / 0.85, wy / 3.1, 505) + 0.45 * N.n2(wx / 0.40, wy / 1.7, 506))
        # sastrugi: rounded backs with a torn, steep front, drawn out along the wind
        hard = 0.10 + 0.90 * N.smoothstep(-0.12, 0.42, N.n2(x / 1.45 + 0.5 * N.n2(x / 0.8, y / 1.3, 548), y / 2.7, 547))
        # wide wind-packed panes, almost smooth, between the torn patches
        chop = 1.0 - 0.80 * N.smoothstep(-0.22, 0.20, N.n2(x / 2.6 + 0.5 * N.n2(x / 1.2, y / 1.6, 552), y / 4.4, 553))
        hard *= 0.35 + 0.65 * chop
        z += ridge * chop * (0.0012 + 0.0030 * hard + 0.0012 * N.smoothstep(0.0, 0.5, N.n2(x / 0.55, y / 0.8, 549))) * N.fbm2(x, y, 0.13, 4, 0.64, 2.1, 508, sp)
        for wl, hh, sd in ((0.46, 0.0105, 541), (0.19, 0.0058, 543), (0.080, 0.0034, 545)):
            k = N.lod(wl * 0.42, sp) * hard
            if k > 0.0:
                a = N.n2(wx / wl + 0.35 * N.n2(wx / (0.6 * wl), wy / (1.1 * wl), sd + 60), wy / (wl * 3.4), sd)
                z += ridge * k * hh * (N.smoothstep(-0.05, 0.16, a) * (1.0 - 0.75 * N.smoothstep(0.10, 0.75, a)) + 0.35 * a)
    z += lee * (0.020 * N.fbm2(x, y * 0.8, 1.25, 2, 0.45, 2.3, 511, sp) + (0.0034 + 0.0022 * N.smoothstep(-0.2, 0.5, N.n2(x / 1.9, y / 2.6, 516))) * N.fbm2(x, y, 0.19, 5, 0.66, 2.05, 515, sp))
    # wind has worked the new snow in patches: low scales with a steep front, a fine chop on top, smooth powder between
    buff = 1.10 * ridge * chop * (0.45 + 0.55 * N.smoothstep(-0.3, 0.35, N.n2(x / 1.7, y / 2.6, 530))) + lee * N.smoothstep(-0.25, 0.45, N.n2(x / 9.0 + 0.4 * N.n2(x / 3.0, y / 3.0, 531), y / 13.0, 532)) * (1.0 - 0.55 * N.smoothstep(95.0, 130.0, y))
    if buff > 0.0 and sp < 0.5:
        qx = x * 0.94 + y * 0.34 + 0.22 * N.n2(x / 0.9, y / 0.9, 533); qy = -x * 0.34 + y * 0.94 + 0.16 * N.n2(x / 0.7, y / 0.7, 534)
        for wl, hh, sd in ((0.62, 0.0170, 535), (0.27, 0.0085, 536), (0.115, 0.0036, 537)):
            k = N.lod(wl * 0.6, sp)
            if k > 0.0:
                a = N.n2(qx / wl, qy / (wl * 2.6), sd); a = a - 0.55 * abs(N.n2(qx / wl + 0.31, qy / (wl * 2.2), sd + 20))
                z += buff * k * hh * a
        z += buff * 0.0034 * N.fbm2(x, y, 0.060, 3, 0.70, 2.1, 538, sp)
    # faint runnels combed down the fall line by trickling snow
    fl = lee * N.lod(0.35, sp)
    if fl > 0:
        z += fl * 0.0075 * N.n2(x / 0.30 + 0.6 * N.n2(x / 1.1, y / 4.0, 521), y / 5.5, 522) * N.smoothstep(-0.2, 0.5, N.n2(x / 7.0, y / 19.0, 523))
    if 0.9 < y < 10.0 and abs(x) < 5.2 and sp < 0.2:
        z += _fallen(x, y, sp)
    # --- trees: wells, skirts, pocks under the branches ----------------------------------------------
    gx = int((x - gi[0]) / gi[2]); gy = int((y - gi[1]) / gi[2])
    if 0 <= gx < gs.shape[0] - 1 and 0 <= gy < gs.shape[1] - 1:
        drop = 0.0; well = 0.0
        for a in range(max(gx - 1, 0), min(gx + 2, gs.shape[0])):
            for b in range(max(gy - 1, 0), min(gy + 2, gs.shape[1])):
                for q in range(gs[a, b, 0], gs[a, b, 1]):
                    dx = x - tr[q, 0]; dy = y - tr[q, 1]
                    r2 = dx * dx + dy * dy
                    if r2 > 25.0:
                        continue
                    H = tr[q, 2]; R = tr[q, 3]; r = math.sqrt(r2) + 1e-6
                    big = N.smoothstep(2.0, 11.0, H); win = 1.0 - N.smoothstep(3.3, 4.95, r)       # nothing may be cut off at 5 m
                    down = dy / r
                    e = R * (0.95 + 0.25 * N.n2(dx / r * 1.3 + q * 0.71, down * 1.3, 541))
                    h1 = N.rnd(int(tr[q, 0] * 64), int(tr[q, 1] * 64), 1, 87); h2 = N.rnd(int(tr[q, 0] * 64), int(tr[q, 1] * 64), 2, 87)
                    we = e * (0.62 + 0.62 * h1) * (1.0 + 0.20 * N.n2(x / 0.62, y / 0.62, 544) + 0.09 * N.n2(x / 0.21, y / 0.21, 545))     # no two wells alike, no smooth funnels
                    ww = big * (0.31 + 0.27 * h2 + 0.20 * down) * (1.0 - N.smoothstep(0.14 * we, 1.08 * we, r))
                    if ww > well:
                        well = ww
                    z += win * big * 0.10 * math.exp(-((r - 1.30 * e) / (0.42 * e)) ** 2) * (1.0 - 0.4 * down)
                    # what falls off the branches lands under and just downhill of them
                    rr = math.hypot(dx, dy - 0.25 * R) / (R + 0.75)
                    g = win * big * math.exp(-rr * rr * 0.9)
                    drop = drop + g * (1.0 - drop)
        z -= well
        litter = drop
        if drop > 0.004:
            z += _pocks(x, y, 0.85, 551, 0.60 * drop, sp) + _pocks(x, y, 0.34, 561, 0.55 * drop, sp) + 0.8 * _pocks(x, y, 0.12, 571, 0.6 * drop * drop, sp)
        if lee > 0.9 and y > 60.0:
            z += _pocks(x, y, 0.55, 581, 0.0025, sp) * (1.0 - N.smoothstep(0.0, 0.10, drop))
    if pr[0, 0] < x < pr[0, 1] and pr[0, 2] < y < pr[0, 3]:
        z += _prints(x, y, sp, pr)
    # --- the skier's own track ----------------------------------------------------------------------
    u = (x - box[0]) / box[2]; v = (y - box[1]) / box[2]
    if 2.0 < u < D.shape[0] - 3.0 and 2.0 < v < D.shape[1] - 3.0:
        cut = 0.0
        a = u - nw[0]; b = v - nw[1]
        if nw[2] <= a <= nw[3] and nw[4] <= b <= nw[5]:
            cut = max(_cub(now, a, b), 0.0)             # round the skis: the footprints up to this moment
        elif _bil(T1, u, v) < t:
            cut = max(_cub(D, u, v), 0.0)
        u = (x - box[6]) / box[8]; v = (y - box[7]) / box[8]
        if 1.0 < u < D0.shape[0] - 2.0 and 1.0 < v < D0.shape[1] - 2.0:
            cut = max(cut, _cub(D0, u, v))
        if cut > 0.002:
            # what was thrown up rains back into the track for a second or two and rounds it off, more in some places than in others
            age = t - _bil(T1, (x - box[0]) / box[2], (y - box[1]) / box[2])
            if 0.3 < age < 1e6:
                cut *= 1.0 - N.smoothstep(0.3, 1.8, age) * (0.06 + 0.26 * N.smoothstep(-0.35, 0.55, N.n2(x / 1.15, y / 1.35, 597) + 0.5 * N.n2(x / 0.42, y / 0.42, 598)))
            w = min(cut / 0.06, 1.0)
            c = 0.016 * N.fbm2(x, y, 0.13, 4, 0.62, 2.1, 591, sp) + 0.010 * abs(N.n2(x / 0.055, y / 0.055, 596)) * N.lod(0.055, sp)
            c = w * c * (0.5 + cut * 1.6)
            deep = N.smoothstep(0.14, 0.34, cut); u = (x - box[0]) / box[2]; v = (y - box[1]) / box[2]
            if deep > 0.0 and 9.0 < u < D.shape[0] - 10.0 and 9.0 < v < D.shape[1] - 10.0:
                c = c * (1.0 - 0.86 * deep) + deep * _floor(x, y, u, v, sp, cut, D, T1, box[2])
            z += -cut + c
            dist = w
    u = (x - box[3]) / box[5]; v = (y - box[4]) / box[5]
    if 1.0 < u < A.shape[0] - 2.0 and 1.0 < v < A.shape[1] - 2.0:
        a = _bil(A, u, v)
        if a > 0.0008:
            ta = TA[int(u + 0.5), int(v + 0.5)]
            k = N.smoothstep(ta, ta + 0.30, t)
            if k > 0.0:
                q = min(a / 0.05, 1.0)
                z += k * (0.55 * a + _pocks(x, y, 0.16, 601, 0.55 * q, sp) * 0.9 + _pocks(x, y, 0.07, 611, 0.65 * q, sp) + 0.35 * a * N.fbm2(x, y, 0.10, 3, 0.6, 2.1, 621, sp))
                dist = max(dist, 0.75 * k * math.sqrt(q))
    return z, dist, litter


@njit(parallel=True, **_F)
def _eval(X, Y, S, t, px, py, tab, tr, gi, gs, pr, D, R1, T1, T2, D0, A, TA, box, now, nw):
    n = X.size
    V = np.empty((n, 3), np.float32); W = np.empty((n, 2), np.float32)
    for i in prange(n):
        z, d, l = height_at(X[i], Y[i], S[i], t, px, py, tab, tr, gi, gs, pr, D, R1, T1, T2, D0, A, TA, box, now, nw)
        V[i, 0] = X[i]; V[i, 1] = Y[i]; V[i, 2] = z; W[i, 0] = d; W[i, 1] = l
    return V, W


class Ground:
    def __init__(self, track=True, forest=True, rocks=True):
        a = C.ASSETS; self.rocks = rocks            # wind scoops and drifts around the ridge rocks
        self.te = dict(np.load(os.path.join(a, "telemetry.npz"))); self.rig = dict(np.load(os.path.join(a, "rig.npz")))
        self.t = self.te["t"]; self.pil = self.te["pillow"].astype(float)
        h = self.rig["head"].astype(np.float64)
        self.eye = h[:, :3, 3]; self.gaze = self.te["gaze_yaw"]
        self.groove = Groove(self.rig, self.te) if track else None
        if track:
            k = np.load(os.path.join(a, "track.npz"))
            self.tk = tuple(np.ascontiguousarray(k[n]) for n in ("D", "R1", "T1", "T2", "D0", "A", "TA")) + (np.concatenate([k["box"], k["box0"]]).astype(float),)
        else:
            z = np.zeros((4, 4), np.float32); f = np.full((4, 4), 1e9, np.float32)
            self.tk = (z, z, f, f, z, z, f, np.array([1e9, 1e9, .02, 1e9, 1e9, .06, 1e9, 1e9, .02]))
        cell = 5.0
        if forest and os.path.exists(os.path.join(a, "forest.npz")):
            f = dict(np.load(os.path.join(a, "forest.npz")))
            T = np.stack([f["x"], f["y"], f["height"], f["radius"]], 1)
        else:
            T = np.zeros((0, 4))
        self.gi = np.array([-380.0, -80.0, cell]); nx, ny = int(760 / cell), int(600 / cell)
        ix = np.clip(((T[:, 0] - self.gi[0]) / cell).astype(int), 0, nx - 1); iy = np.clip(((T[:, 1] - self.gi[1]) / cell).astype(int), 0, ny - 1)
        o = np.argsort(ix * ny + iy, kind="stable"); T = T[o]; key = (ix * ny + iy)[o]
        gs = np.zeros((nx * ny, 2), np.int64)
        gs[:, 0] = np.searchsorted(key, np.arange(nx * ny)); gs[:, 1] = np.searchsorted(key, np.arange(nx * ny), side="right")
        self.gs = gs.reshape(nx, ny, 2); self.tr = T if len(T) else np.zeros((1, 4))
        self.pr = hare_track([(-14.5, 103.0), (-9.8, 107.5), (-4.5, 111.8), (0.5, 116.4), (5.2, 118.2), (9.6, 121.6), (13.5, 119.0), (17.0, 121.0)])

    def heights(self, x, y, sp, t):
        x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
        s = np.broadcast_to(np.asarray(sp, np.float64), x.shape)
        V, W = _eval(x.ravel().copy(), y.ravel().copy(), s.ravel().copy(), float(t), self.pil[0], self.pil[1], PROFILE, self.tr, self.gi, self.gs, self.pr, *self.tk, *(self.groove.at(float(t)) if self.groove else Groove.NONE))
        if self.rocks:
            raise_snow(V)
        return V, W

    def anchor(self, t):
        """Where the fan is centred and which way it opens. Fixed while he stands still, so nothing can shimmer."""
        go = float(self.te["t_push"])
        if t < go:
            i = np.searchsorted(self.t, go - 1.0); zg = float(self.heights([self.eye[i, 0]], [self.eye[i, 1]], 0.5, 0)[0][0, 2]); return self.eye[i, 0], self.eye[i, 1], self.eye[i, 2] - zg, 0.0, math.radians(200)
        if t > 34.45:
            i = np.searchsorted(self.t, 36.0)
            return self.eye[i, 0], self.eye[i, 1], 1.35, math.radians(110), math.radians(262)
        i = min(np.searchsorted(self.t, t), len(self.t) - 1)
        zg = float(self.heights([self.eye[i, 0]], [self.eye[i, 1]], 0.5, 0)[0][0, 2])
        return self.eye[i, 0], self.eye[i, 1], max(self.eye[i, 2] - zg, 0.8), self.gaze[i], math.radians(160)

    def grid(self, t, q=1.0, rmax=430.0):
        cx, cy, h, yaw, fov = self.anchor(t); rmax += 45.0 * (t < 6.0)
        na = int(NA * q * (1.0 if fov < 3.0 else 1.35))
        nf = int(na * SHARE); nb = na - nf
        ph = np.concatenate([np.linspace(-fov / 2, fov / 2, nf, endpoint=False), np.linspace(fov / 2, 2 * np.pi - fov / 2, nb + 1)]) + yaw
        r = [0.002]
        e1, e2 = 0.0017 / q, 0.0100 / q
        while r[-1] < rmax:
            a = r[-1]
            r.append(a + min(e1 * (a * a + h * h) / h, max(e2 * a, 0.004 / q)))
        r = np.array(r); R, P = np.meshgrid(r, ph, indexing="ij")
        dr = np.gradient(r)[:, None] * np.ones_like(P); dp = np.abs(np.gradient(ph))[None, :] * R
        return cx + R * np.sin(P), cy + R * np.cos(P), np.maximum(dr, dp), len(r), len(ph)

    def mesh(self, t, q=1.0):
        X, Y, S, nr, na = self.grid(t, q)
        V, W = self.heights(X, Y, S, t)
        return V, W, nr, na


if __name__ == "__main__":
    import time
    g = Ground()
    for tt in (1.0, 9.0, 19.0, 36.0):
        a = time.time(); V, W, nr, na = g.mesh(tt); print(tt, len(V), nr, na, round(time.time() - a, 2), "s")
