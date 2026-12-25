"""Deterministic procedural noise (numba). Everything in the film that looks random comes from here,
so any frame can be rendered again, on either machine, and match its neighbours."""
import math
import numpy as np
from numba import njit, prange

_F = dict(fastmath=True, cache=True)


@njit(inline="always", **_F)
def _h(ix, iy, iz, seed):
    h = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 2246822519) & 0xFFFFFFFF
    return (h ^ (h >> 13)) & 0xFFFFFFFF


@njit(inline="always", **_F)
def rnd(ix, iy, iz, seed):
    """Uniform [0, 1) from integers."""
    return _h(ix, iy, iz, seed) * 2.3283064365386963e-10


@njit(inline="always", **_F)
def _fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


@njit(inline="always", **_F)
def _g2(h, x, y):
    a = (h & 0xFFFF) * 9.587379924285257e-05        # 2 pi / 65536
    return math.cos(a) * x + math.sin(a) * y


@njit(**_F)
def n2(x, y, seed):
    """2D gradient noise, about [-1, 1]."""
    fx = math.floor(x); fy = math.floor(y)
    ix = int(fx); iy = int(fy)
    x -= fx; y -= fy
    u = _fade(x); v = _fade(y)
    a = _g2(_h(ix, iy, 0, seed), x, y)
    b = _g2(_h(ix + 1, iy, 0, seed), x - 1.0, y)
    c = _g2(_h(ix, iy + 1, 0, seed), x, y - 1.0)
    d = _g2(_h(ix + 1, iy + 1, 0, seed), x - 1.0, y - 1.0)
    return 1.45 * ((a + u * (b - a)) * (1.0 - v) + (c + u * (d - c)) * v)


@njit(inline="always", **_F)
def _g3(h, x, y, z):
    h &= 15
    u = x if h < 8 else y
    v = y if h < 4 else (x if (h == 12 or h == 14) else z)
    return (u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v)


@njit(**_F)
def n3(x, y, z, seed):
    """3D gradient noise, about [-1, 1]."""
    fx = math.floor(x); fy = math.floor(y); fz = math.floor(z)
    ix = int(fx); iy = int(fy); iz = int(fz)
    x -= fx; y -= fy; z -= fz
    u = _fade(x); v = _fade(y); w = _fade(z)
    def_a = _g3(_h(ix, iy, iz, seed), x, y, z)
    b = _g3(_h(ix + 1, iy, iz, seed), x - 1.0, y, z)
    c = _g3(_h(ix, iy + 1, iz, seed), x, y - 1.0, z)
    d = _g3(_h(ix + 1, iy + 1, iz, seed), x - 1.0, y - 1.0, z)
    e = _g3(_h(ix, iy, iz + 1, seed), x, y, z - 1.0)
    f = _g3(_h(ix + 1, iy, iz + 1, seed), x - 1.0, y, z - 1.0)
    g = _g3(_h(ix, iy + 1, iz + 1, seed), x, y - 1.0, z - 1.0)
    h = _g3(_h(ix + 1, iy + 1, iz + 1, seed), x - 1.0, y - 1.0, z - 1.0)
    x1 = def_a + u * (b - def_a); x2 = c + u * (d - c)
    x3 = e + u * (f - e); x4 = g + u * (h - g)
    y1 = x1 + v * (x2 - x1); y2 = x3 + v * (x4 - x3)
    return 0.97 * (y1 + w * (y2 - y1))


@njit(inline="always", **_F)
def lod(wavelength, spacing):
    """1 while a wavelength is well sampled by the local vertex spacing, fading to 0 before it aliases."""
    if spacing <= 0.0:
        return 1.0
    t = (wavelength / spacing - 2.2) / 2.8
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


@njit(**_F)
def fbm2(x, y, wavelength, octaves, gain, lac, seed, spacing):
    """Fractal noise with a first wavelength in metres and unit first amplitude; band-limited by spacing."""
    s = 0.0; a = 1.0; w = wavelength
    for o in range(octaves):
        k = lod(w, spacing)
        if k <= 0.0:
            break
        s += a * k * n2(x / w + 17.31 * o, y / w - 9.17 * o, seed + o)
        a *= gain; w /= lac
    return s


@njit(**_F)
def ridged2(x, y, wavelength, octaves, gain, lac, seed, spacing):
    """Ridged multifractal in [0, ~1.6]."""
    s = 0.0; a = 1.0; w = wavelength; prev = 1.0
    for o in range(octaves):
        k = lod(w, spacing)
        if k <= 0.0:
            break
        v = 1.0 - abs(n2(x / w + 31.7 * o, y / w + 11.9 * o, seed + o))
        v *= v
        s += a * k * v * prev
        prev = min(max(v * 1.6, 0.0), 1.0)
        a *= gain; w /= lac
    return s


@njit(**_F)
def fbm3(x, y, z, wavelength, octaves, gain, lac, seed):
    s = 0.0; a = 1.0; w = wavelength
    for o in range(octaves):
        s += a * n3(x / w + 5.3 * o, y / w - 7.7 * o, z / w + 2.9 * o, seed + o)
        a *= gain; w /= lac
    return s


@njit(**_F)
def cell2(x, y, seed):
    """Worley noise: distance to the nearest and second nearest feature point, and that cell's random id."""
    ix = int(math.floor(x)); iy = int(math.floor(y))
    d1 = 1e9; d2 = 1e9; cid = 0.0
    for j in range(iy - 1, iy + 2):
        for i in range(ix - 1, ix + 2):
            px = i + rnd(i, j, 1, seed); py = j + rnd(i, j, 2, seed)
            d = (px - x) ** 2 + (py - y) ** 2
            if d < d1:
                d2 = d1; d1 = d; cid = rnd(i, j, 3, seed)
            elif d < d2:
                d2 = d
    return math.sqrt(d1), math.sqrt(d2), cid


@njit(inline="always", **_F)
def smoothstep(a, b, x):
    t = (x - a) / (b - a)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


@njit(**_F)
def curl3(x, y, z, wavelength, seed):
    """Divergence-free turbulence velocity (unit-ish) from three noise potentials."""
    e = 0.03
    x /= wavelength; y /= wavelength; z /= wavelength
    p1y = n3(x, y + e, z, seed) - n3(x, y - e, z, seed)
    p1z = n3(x, y, z + e, seed) - n3(x, y, z - e, seed)
    p2x = n3(x + e, y, z, seed + 1) - n3(x - e, y, z, seed + 1)
    p2z = n3(x, y, z + e, seed + 1) - n3(x, y, z - e, seed + 1)
    p3x = n3(x + e, y, z, seed + 2) - n3(x - e, y, z, seed + 2)
    p3y = n3(x, y + e, z, seed + 2) - n3(x, y - e, z, seed + 2)
    k = 0.5 / e
    return (p3y - p2z) * k, (p1z - p3x) * k, (p2x - p1y) * k


# --- Array front ends (parallel) --------------------------------------------------------------------

@njit(parallel=True, **_F)
def fbm2_grid(x, y, wavelength, octaves, gain, lac, seed, spacing=0.0):
    out = np.empty(x.shape, dtype=np.float64)
    fx = x.ravel(); fy = y.ravel(); fo = out.ravel()
    for i in prange(fx.size):
        fo[i] = fbm2(fx[i], fy[i], wavelength, octaves, gain, lac, seed, spacing)
    return out


@njit(parallel=True, **_F)
def ridged2_grid(x, y, wavelength, octaves, gain, lac, seed, spacing=0.0):
    out = np.empty(x.shape, dtype=np.float64)
    fx = x.ravel(); fy = y.ravel(); fo = out.ravel()
    for i in prange(fx.size):
        fo[i] = ridged2(fx[i], fy[i], wavelength, octaves, gain, lac, seed, spacing)
    return out


@njit(parallel=True, **_F)
def fbm3_points(p, wavelength, octaves, gain, lac, seed):
    out = np.empty(len(p), dtype=np.float64)
    for i in prange(len(p)):
        out[i] = fbm3(p[i, 0], p[i, 1], p[i, 2], wavelength, octaves, gain, lac, seed)
    return out
