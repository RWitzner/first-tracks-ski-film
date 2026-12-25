"""The mountains beyond the ski run.

height(x, y)          snow surface in metres (z = 0 at the ridge lip), any array shape, smooth (bicubic)
forest_density(x, y)  0..1, where 1 is closed forest of about 550 trees per hectare
snow_depth(x, y)      metres of snow on the rock; below about 0.7 bare rock shows
Data: assets/vista_height.npz, built by src/vista/terrain.py. Near the run height() is exactly shared.slope.base."""
import os
import numpy as np
from numba import njit, prange
from shared import config as C, noise as N, slope as SL

_F = dict(fastmath=True, cache=True)
PATH = os.path.join(C.ASSETS, "vista_height.npz")
_data = {}


def data(name):
    """One array of the packed terrain, loaded once. Names: h, snow, forest, path, water + level 0 (2 m) .. 3 (64 m); levels."""
    if name not in _data:
        with np.load(PATH) as z:
            _data[name] = z[name]
    return _data[name]


@njit(inline="always", **_F)
def _cr(a, b, c, d, f):
    return b + 0.5 * f * (c - a + f * (2.0 * a - 5.0 * b + 4.0 * c - d + f * (3.0 * (b - c) + d - a)))


@njit(**_F)
def _cubic(g, u, v):
    j = int(u); i = int(v); fu = u - j; fv = v - i
    a = _cr(float(g[i - 1, j - 1]), float(g[i - 1, j]), float(g[i - 1, j + 1]), float(g[i - 1, j + 2]), fu)
    b = _cr(float(g[i, j - 1]), float(g[i, j]), float(g[i, j + 1]), float(g[i, j + 2]), fu)
    c = _cr(float(g[i + 1, j - 1]), float(g[i + 1, j]), float(g[i + 1, j + 1]), float(g[i + 1, j + 2]), fu)
    d = _cr(float(g[i + 2, j - 1]), float(g[i + 2, j]), float(g[i + 2, j + 1]), float(g[i + 2, j + 2]), fu)
    return _cr(a, b, c, d, fv)


@njit(inline="always", **_F)
def _bilinear(g, u, v):
    j = int(u); i = int(v); fu = u - j; fv = v - i
    return ((float(g[i, j]) * (1 - fu) + float(g[i, j + 1]) * fu) * (1 - fv)
            + (float(g[i + 1, j]) * (1 - fu) + float(g[i + 1, j + 1]) * fu) * fv)


# cells over which a finer level fades into the next one at its border
MARGIN = 50.0


@njit(**_F)
def multi_at(g0, g1, g2, g3, lev, x, y, cubic):
    """Sample a nested field: the finest level that covers the point, faded into the next at its border."""
    left = 1.0; s = 0.0
    for k in range(4):
        g = g0 if k == 0 else (g1 if k == 1 else (g2 if k == 2 else g3))
        ny, nx = g.shape
        u = (x - lev[k, 0]) / lev[k, 2]; v = (y - lev[k, 1]) / lev[k, 2]
        e = min(min(u, nx - 1.0 - u), min(v, ny - 1.0 - v)) - 3.0
        if k == 3:
            u = min(max(u, 2.0), nx - 4.0); v = min(max(v, 2.0), ny - 4.0); w = 1.0
        else:
            w = N.smoothstep(0.0, MARGIN, e)
        if w <= 0.0:
            continue
        s += left * w * (_cubic(g, u, v) if cubic else _bilinear(g, u, v))
        left *= 1.0 - w
        if left <= 0.0:
            break
    return s


@njit(parallel=True, **_F)
def _multi(g0, g1, g2, g3, lev, x, y, cubic):
    out = np.empty(x.size, np.float64)
    for k in prange(x.size):
        out[k] = multi_at(g0, g1, g2, g3, lev, x[k], y[k], cubic)
    return out


@njit(**_F)
def run_weight_at(x, y):
    """1 wherever the film's own ground disc (430 m around the skier) can lie: there height() is exactly slope.base, so the
    two surfaces meet without a step. 0 where only the eroded terrain counts."""
    return ((1.0 - N.smoothstep(435.0, 860.0, abs(x))) * N.smoothstep(-760.0, -430.0, y) * (1.0 - N.smoothstep(725.0, 1200.0, y)))


@njit(parallel=True, **_F)
def _height(g0, g1, g2, g3, lev, prof, x, y):
    out = np.empty(x.size, np.float64)
    for k in prange(x.size):
        w = run_weight_at(x[k], y[k])
        z = 0.0
        if w < 1.0:
            z = (1.0 - w) * multi_at(g0, g1, g2, g3, lev, x[k], y[k], True)
        if w > 0.0:
            z += w * SL.base_at(x[k], y[k], prof)
        out[k] = z
    return out


def _xy(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    return x.shape, x.ravel().copy(), y.ravel().copy()


def grids(name):
    return tuple(data(name + str(k)) for k in range(4))


def height(x, y):
    """Snow surface of the whole world in metres. Equals slope.base within about 430 m of every point of the run."""
    sh, x, y = _xy(x, y)
    return _height(*grids("h"), data("levels"), SL.PROFILE, x, y).reshape(sh)


def field(name, x, y):
    """Raw bytes of a mask, bilinear, 0..255."""
    sh, x, y = _xy(x, y)
    return _multi(*grids(name), data("levels"), x, y, False).reshape(sh)


def forest_density(x, y):
    return field("forest", x, y) / 255.0


def snow_depth(x, y):
    return field("snow", x, y) / 40.0


def add_to_scene(scene, forest=True):
    """Blender only: ground mesh from about 330 m to the horizon plus the instanced forest. Returns the objects."""
    from vista import build
    return build.add_to_scene(scene, forest)
