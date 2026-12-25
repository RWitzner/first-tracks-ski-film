"""The big shape of the ski run: the smooth surface every other part of the film agrees on.

base(x, y) is the snow surface without wind texture, lumps, tracks or the cornice lip. It is valid everywhere,
but only 'true' near the run; further out the macro terrain (src/vista) takes over, see local_weight().
"""
import math
import numpy as np
from numba import njit, prange
from shared import noise as N

# Slope angle in degrees along +Y (horizontal metres from the ridge crest).
_Y = np.array([-400., -120., -40., -12., -3.5, 0.0, 1.2, 4.0, 14.0, 45.0, 80.0, 120.0, 170.0, 215.0, 240.0, 275.0, 330.0, 420.0, 700.0, 1100.0, 1600.0, 2000.0, 2600.0])
_S = np.array([-28., -26., -20., -11., -2.0, 9.0, 30.0, 41.0, 41.0, 37.5, 34.0, 31.5, 30.5, 28.0, 23.0, 22.0, 27.0, 31.0, 32.0, 31.0, 27.0, 18.0, 6.0])
_DY = 0.25
_T0 = -400.0
_yy = np.arange(_T0, 2600.0 + _DY, _DY)
_tan = np.tan(np.radians(np.interp(_yy, _Y, _S)))
_k = np.hanning(9); _k /= _k.sum()
_tan = np.convolve(np.pad(_tan, 4, mode="edge"), _k, mode="valid")
_z = -np.concatenate([[0.0], np.cumsum(0.5 * (_tan[1:] + _tan[:-1]) * _DY)])
PROFILE = _z - np.interp(0.0, _yy, _z)

_F = dict(fastmath=True, cache=True)


@njit(**_F)
def _profile(y, tab):
    u = (y - _T0) / _DY
    n = len(tab)
    if u < 1.0:
        return tab[1] + (u - 1.0) * (tab[1] - tab[0])
    if u > n - 3:
        return tab[n - 3] + (u - (n - 3)) * (tab[n - 3] - tab[n - 4])
    i = int(u); f = u - i
    a, b, c, d = tab[i - 1], tab[i], tab[i + 1], tab[i + 2]
    return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))


@njit(**_F)
def base_at(x, y, tab):
    """Height of the smooth run at one point."""
    ax = abs(x)
    far = N.smoothstep(12.0, 90.0, ax)
    # the crest wanders and undulates away from the drop-in point
    yc = far * (9.0 * N.n2(x / 95.0, 3.7, 901) + 3.0 * N.n2(x / 31.0, 8.1, 902))
    zc = far * (7.0 * N.n2(x / 140.0, 1.3, 903) + 1.6 * N.n2(x / 38.0, 5.2, 904)) + 0.9 * far
    z = _profile(y - yc, tab) + zc
    # shallow gullies and ribs that run down the fall line, growing below the crest
    g = N.smoothstep(4.0, 60.0, y)
    side = 0.35 + 0.65 * N.smoothstep(8.0, 60.0, ax)
    z += g * side * (3.4 * N.n2(x / 62.0 + 0.31, y / 210.0, 905) + 1.1 * N.n2(x / 21.0, y / 75.0, 906))
    # long rolls across the fall line (pillows and benches), gentle on the run itself
    z += g * 0.55 * N.n2(x / 48.0, y / 33.0, 907)
    return z


@njit(parallel=True, **_F)
def _base(x, y, tab):
    out = np.empty(x.size)
    for i in prange(x.size):
        out[i] = base_at(x[i], y[i], tab)
    return out


def base(x, y):
    """Vectorised base height for arrays (or scalars) x, y in metres."""
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    return _base(x.ravel().copy(), y.ravel().copy(), PROFILE).reshape(x.shape)


@njit(**_F)
def local_weight_at(x, y):
    """1 on and around the run, 0 where only the macro terrain counts."""
    wx = 1.0 - N.smoothstep(150.0, 420.0, abs(x))
    wy = N.smoothstep(-160.0, -50.0, y) * (1.0 - N.smoothstep(380.0, 760.0, y))
    return wx * wy


@njit(parallel=True, **_F)
def _lw(x, y):
    out = np.empty(x.size)
    for i in prange(x.size):
        out[i] = local_weight_at(x[i], y[i])
    return out


def local_weight(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    return _lw(x.ravel().copy(), y.ravel().copy()).reshape(x.shape)


if __name__ == "__main__":
    for q in (-40, -10, 0, 2, 5, 14, 45, 80, 120, 170, 215, 240, 275, 330, 420, 700, 1100, 1600, 2000, 2600):
        print(q, round(float(base(0.0, q)), 2))
