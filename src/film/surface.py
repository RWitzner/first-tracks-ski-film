"""The untouched snow surface as the skis feel it: the smooth run plus the cornice lip, the pillow drop and soft lumps.
Fine texture for the camera is added on top in ground.py."""
import math
import numpy as np
from numba import njit, prange
from scipy.interpolate import PchipInterpolator
from shared import noise as N
from shared.slope import base_at, PROFILE

_F = dict(fastmath=True, cache=True)

LIP_Y = 0.55            # where the cornice edge crosses the line of the drop-in
PILLOW = np.array([2.0, 171.0])     # set by the ride: centre of the pillow drop (x, y of its lip)


@njit(**_F)
def lip_y(x):
    return LIP_Y + 0.35 * N.n2(x / 6.0, 0.7, 311) + 0.9 * N.smoothstep(5.0, 25.0, abs(x)) * N.n2(x / 17.0, 2.7, 312)


@njit(**_F)
def lip_drop(x):
    return 2.15 + 0.8 * N.smoothstep(4.0, 30.0, abs(x)) * (0.2 + N.n2(x / 23.0, 9.3, 313))


# --- the start: a narrow snow nose between two bowls. He stands on its crest, slides to its edge and drops onto the rib below -----------
EDGE = -2.50            # y of the edge on the crest line
STAND = -6.90           # y of the boots while he stands
_ny = np.arange(-60.0, 4.0, 0.05)
_k = np.array([(-60, -21.0), (-40, -9.0), (-26, 0.2), (-17.6, 5.0), (-12.6, 6.85), (-9.6, 7.25), (-8.0, 7.20), (-6.9, 7.05), (-5.6, 6.70), (-4.1, 6.11), (-2.5, 5.40), (-1.6, 4.98), (4.0, 2.3)])
NOSE = PchipInterpolator(_k[:, 0], _k[:, 1])(_ny); NOSE = np.convolve(np.pad(NOSE, 6, mode="edge"), np.hanning(15)[1:-1] / np.hanning(15).sum(), mode="valid")


@njit(**_F)
def crest_x(y):
    """The crest line bends a little; at the edge it points straight down the hill."""
    u = EDGE - y
    if u <= 0.0:
        return 0.0
    w = N.smoothstep(0.0, 3.0, u)
    return -0.30 * (1.0 - math.cos(min(u, 9.0) * 0.698)) + w * (0.10 * N.n2(y / 3.1, 2.2, 340) + 0.5 * N.smoothstep(9.0, 30.0, u) * N.n2(y / 11.0, 6.2, 341))


@njit(**_F)
def edge_y(x):
    """Plan of the edge: a rounded prow, bitten into by the wind."""
    ax = abs(x)
    return EDGE - (0.085 * x * x if ax < 2.6 else 0.575 + 0.44 * (ax - 2.6)) + 0.16 * N.n2(x / 0.95, 3.3, 344) * min(abs(x) / 0.6, 1.0) + 0.30 * N.n2(x / 2.6 + 0.37, 1.1, 345) * min(abs(x) / 1.2, 1.0)


@njit(**_F)
def wind_at(dx, d, y):
    """What the wind has left on the nose, beside the crest (m): a lip of uneven width and height on the lee side, with bites taken out of it, and hard
    little ridges on the windward side. Nothing within 0.3 m of the crest, where the skis run."""
    if d < 0.30 or d > 7.0:
        return 0.0
    if dx > 0.0:
        c = 0.95 + 0.42 * N.n2(y / 1.9, 0.4, 361) + 0.18 * N.n2(y / 0.75, 2.4, 362); w = 0.50 + 0.18 * N.n2(y / 2.7, 5.1, 363); u = (d - c) / w
        a = 0.34 * N.smoothstep(-0.45, 0.45, N.n2(y / 2.2 + 0.31, 7.7, 364)); bump = a * math.exp(-u * u)
        bump += 0.16 * N.smoothstep(1.2, 2.4, d) * N.n2(d / 1.5 + 0.4 * y, y / 2.4, 365) * (1.0 - N.smoothstep(4.5, 7.0, d))
        return bump * N.smoothstep(0.30, 0.62, d)
    q = y + 0.38 * d + 0.30 * N.n2(d / 0.9, y / 1.3, 366); m = N.smoothstep(-0.10, 0.45, N.n2(d / 1.9, y / 2.3 + 3.0, 367))
    r = N.n2(q / 0.42, d / 2.2, 368); ridge = 0.11 * m * (0.55 - 1.6 * abs(r))
    lump = 0.32 * N.smoothstep(0.02, 0.55, N.n2(d / 1.25 + 3.0, y / 1.7, 369))
    return (ridge + lump) * N.smoothstep(0.30, 0.85, d) * (1.0 - N.smoothstep(4.5, 7.0, d))


@njit(**_F)
def nose_at(x, y):
    """Height of the nose (m), far below everything where there is none."""
    if y < -55.0 or y > 1.0 or abs(x) > 34.0:
        return -1.0e3
    q = (y + 60.0) / 0.05; i = int(q); f = q - i
    z = NOSE[i] * (1.0 - f) + NOSE[i + 1] * f
    dx = x - crest_x(y); d = abs(dx)
    if dx > 0:      # the lee side: a sharp break, then a steep even flank
        k = 1.22; a = 0.30; sd = 350; k = k + 0.36 * math.exp(-d / 1.1)
    else:           # the windward side is rounder
        k = 1.36; a = 0.55; sd = 360
    k *= 1.0 + 0.13 * N.n2(y / 4.6, 7.1, sd) + 0.30 * N.smoothstep(0.35, 1.5, d) * N.n2(y / 2.1, 3.7, sd + 9)
    fl = k * (math.sqrt(d * d + a * a) - a)
    # flutes and small spines run down the flanks
    g = N.smoothstep(0.7, 4.5, d); r = y + 0.22 * d + 0.5 * N.n2(d / 3.4, y / 5.0, sd + 1)
    fl -= g * ((0.34 + 0.035 * d) * N.n2(r / 2.05, d / 13.0, sd + 2) + 0.15 * N.n2(r / 0.83, d / 6.0, sd + 3))
    fl -= wind_at(dx, d, y)
    ye = edge_y(x)
    wall = 9.5 * (1.0 - N.smoothstep(1.6, 6.5, d)) + 0.6
    return z - fl - wall * N.smoothstep(ye - 0.08, ye + 0.80 + 0.12 * d, y) - 1.35 * max(y - ye, 0.0)


_wy = np.array([-20.0, -2.5, 2.3, 8.0, 16.0, 21.0, 25.0, 29.0, 34.0, 42.0, 49.0, 53.5, 58.0, 64.0, 70.0, 76.5, 80.0, 84.0, 91.0, 100.0, 110.0, 200.0])
_wl = np.array([0.5, 0.6, 3.0, 4.6, 6.4, 11.2, 14.4, 13.4, 10.2, 8.0, 6.4, 5.9, 5.8, 6.2, 8.0, 12.6, 13.9, 12.6, 11.2, 10.0, 9.0, 9.0])      # half width of the rib to his left ..
_wr = np.array([0.5, 0.6, 3.0, 4.0, 5.0, 4.9, 5.0, 5.0, 5.3, 6.6, 9.6, 12.4, 11.0, 9.2, 8.8, 7.8, 7.4, 7.0, 6.8, 7.6, 9.0, 9.0])          # .. and to his right: it follows his line, and the rock islands i2, i4 and i6 keep their ground
WL, WR = (PchipInterpolator(_wy, a)(np.arange(-20.0, 200.0, 0.5)) for a in (_wl, _wr))


@njit(**_F)
def bowl_at(x, y):
    """How far (m) the face is shifted back beside his line: two bowls that bite into the ridge, and between them a rib that widens downhill."""
    ax = abs(x); right = x > 0.0; q = min(max((y + 20.0) / 0.5, 0.0), 437.0); i = int(q); W = WR if right else WL
    w = W[i] + (W[i + 1] - W[i]) * (q - i)
    b = 8.5 + 3.0 * N.smoothstep(-2.0, 3.0, y) + 6.0 * N.smoothstep(3.0, 40.0, y)
    w += N.smoothstep(6.0, 26.0, y) * (1.6 * abs(N.n2(y / 17.0, 3.0 if right else 8.0, 371)) + 1.2 * abs(N.n2(y / 6.0, 2.0 if right else 5.0, 372)))
    if ax <= w:
        return 0.0
    amp = (20.0 if right else 18.0) * (1.0 - N.smoothstep(95.0, 185.0, y)) * N.smoothstep(-130.0, -60.0, y)
    out = 1.0 - (N.smoothstep(44.0, 96.0, ax) if right else N.smoothstep(36.0, 78.0, ax))
    return amp * N.smoothstep(w, w + b, ax) * out


@njit(**_F)
def spines_at(x, y, s):
    """Relief of the bowls: spines and runnels down the fall line, highest just under the ridge. s: the shift from bowl_at."""
    g = N.smoothstep(4.0, 15.0, s)
    if g <= 0.0:
        return 0.0
    ys = y + s; top = N.smoothstep(0.5, 9.0, ys) * (1.0 - 0.62 * N.smoothstep(24.0, 70.0, ys)); u = x + 2.6 * N.n2(ys / 12.0, x / 17.0, 381) + 0.9 * N.n2(ys / 4.7, x / 6.5, 386)
    a = N.n2(u / 6.8, ys / 52.0, 382); b = N.n2(u / 3.1, ys / 15.0, 383)
    far = N.smoothstep(31.0, 44.0, y); old = 0.0
    if far > 0.0:
        old = top * (1.25 * (0.55 - abs(a) * 1.9) + 0.30 * b) + 1.10 * N.n2(x / 15.0, ys / 38.0, 384) + 0.38 * N.n2(x / 9.0, ys / 6.5, 385)
        if far >= 1.0:
            return g * old
    v = x + 6.5 * N.n2(ys / 21.0, x / 26.0, 391) + 2.4 * N.n2(ys / 8.0, x / 9.0, 392)
    m = N.smoothstep(-0.22, 0.42, N.n2(x / 17.0 + 0.7, ys / 24.0, 393)); m2 = N.smoothstep(0.05, 0.50, N.n2(x / 9.0, ys / 13.0 + 1.7, 394))
    p = N.n2(v / 9.5, ys / 40.0, 395); q = N.n2(v / 4.0 + 0.3 * p, ys / 17.0, 396)
    new = top * (m * 1.45 * (0.42 - abs(p) * 1.7) + 0.55 * m2 * (0.30 - abs(q) * 1.2)) + 1.25 * N.n2(x / 17.0, ys / 26.0, 397) + 0.45 * N.n2(x / 7.5 + 0.2 * ys, ys / 11.0, 398)
    new += 0.16 * m2 * N.n2((x + 0.6 * ys) / 1.9, (ys - 0.5 * x) / 5.0, 399)
    return g * (new + (old - new) * far)


@njit(**_F)
def _lumps(x, y):
    """soft storm-snow undulation"""
    return 0.085 * N.n2(x / 5.5, y / 6.5, 331) + 0.035 * N.n2(x / 2.1, y / 2.6, 332)


@njit(**_F)
def face_at(x, y, ys, px, py, tab):
    """The face without the nose: base, cornice, pillow. ys: y moved by the bowls beside his line (ys = y: the plain face he was first simulated on)."""
    z = base_at(x, ys, tab)
    # cornice: the ridge ends in a rounded lip, then a scooped wall, then the slope catches up again further down
    if -12.0 < ys < 66.0:
        ly = lip_y(x)
        d = lip_drop(x)
        s = N.smoothstep(ly - 0.12, ly + 0.55, ys)
        back = 1.0 - N.smoothstep(8.0, 66.0, ys)
        z -= d * s * back
        # the wind packs a slight rise up to the lip
        z += 0.10 * N.smoothstep(-6.0, -0.5, ys) * (1.0 - N.smoothstep(ly - 0.45, ly + 0.10, ys))
    # pillow drop in the trees: a snow-covered boulder with a rounded lip
    dx = (x - px) / 3.6
    if abs(dx) < 2.2 and py - 16.0 < y < py + 26.0:
        w = math.exp(-dx * dx * dx * dx)
        edge = py + 0.45 * dx * dx + 0.18 * N.n2(x / 1.7, 4.4, 321)
        up = 1.15 * N.smoothstep(py - 12.0, edge - 0.3, y)
        dn = N.smoothstep(edge - 0.15, edge + 0.75, y)
        out = 1.0 - N.smoothstep(edge + 3.0, py + 25.0, y)
        z += w * (up * (1.0 - dn) - 0.90 * dn * out)
    return z


@njit(**_F)
def surf_at(x, y, px, py, tab):
    s = bowl_at(x, y)
    z = face_at(x, y, y + s, px, py, tab) + spines_at(x, y, s)
    if y < 2.35 and abs(x) < 9.0:
        # snow that slides off the nose lies as a steep cone at its foot, down to where he lands
        t = (1.0 - N.smoothstep(0.9, 2.30, y)) * (1.0 - N.smoothstep(2.5, 8.5, abs(x)))
        c = -3.42 + 1.30 * (2.2 - y) - 0.10 * x * x
        c = min(c, 3.1 - 0.16 * x * x + 0.35 * N.n2(x / 1.9, 0.0, 347)) + 0.10 * N.n2(x / 0.9, y / 2.6, 348) * N.smoothstep(1.4, 0.2, y)
        z += t * (c - z)
    if y < 1.0:
        q = nose_at(x, y); h = 1.3 - abs(q - z)
        z = max(z, q)
        if h > 0.0:
            z += h * h / 5.2
    return z + _lumps(x, y)


@njit(parallel=True, **_F)
def _surf(x, y, px, py, tab):
    o = np.empty(x.size)
    for i in prange(x.size):
        o[i] = surf_at(x[i], y[i], px, py, tab)
    return o


@njit(parallel=True, **_F)
def _plain(x, y, px, py, tab):
    o = np.empty(x.size)
    for i in prange(x.size):
        o[i] = face_at(x[i], y[i], y[i], px, py, tab) + _lumps(x[i], y[i])
    return o


def plain(x, y, pillow):
    """The face without nose and bowls, on which the run after the landing is simulated. On his line it is the same surface from the landing on."""
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    return _plain(x.ravel().copy(), y.ravel().copy(), float(pillow[0]), float(pillow[1]), PROFILE).reshape(x.shape)


def surf(x, y, pillow=None):
    p = PILLOW if pillow is None else pillow
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    return _surf(x.ravel().copy(), y.ravel().copy(), float(p[0]), float(p[1]), PROFILE).reshape(x.shape)
