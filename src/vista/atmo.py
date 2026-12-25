"""The air between the lens and the landscape: haze, valley fog, clouds. Plain numpy/numba, no bpy.

  composite(rgb, dist, pos, viewdir, t)     everything in the right order; this is what the film should call
  apply(rgb, dist, pos, viewdir, cfg)       haze and valley fog only (cfg: t, haze, fog)
  sky_clouds(viewdir, t) -> rgb, alpha      clouds in front of the sky, premultiplied

rgb: linear radiance as rendered with shared.bl.add_sky_sun. dist: metres along the ray (Blender's mist pass, linear,
0..100 km, times 1e5; it is antialiased, the depth pass is not); 9e4 and more means sky. pos: eye in world coordinates.
viewdir: (h, w, 3) unit vectors. t: seconds of film. Every result is a pure function of these, so frames can be made in
any order on any machine."""
import math
import os
import numpy as np
from numba import njit, prange
from shared import config as C, noise as N

F = dict(fastmath=True, cache=True)
SKY = 9.98e4                                        # open sky (100 km in the mist pass)
EDGE = 8.3e4                                        # the last mountains end at 82 km; anything between is an edge against the sky
E_SUN = 149.93 * np.array([1.0, 0.8293, 0.6094])    # the sun lamp
SUN = C.SUN_DIR
FLOOR = -1200.0

# --- clear air -------------------------------------------------------------------------------------------------------------
BETA_R = np.array([5.8, 13.5, 33.1]) * 1e-6 * math.exp(-C.ALTITUDE / 8000.0)    # Rayleigh at the ridge
H_R = 8000.0
BETA_M, H_M = 1.4e-5, 1300.0                        # fine haze, density at the ridge: 150 km of view, a normal clear winter day
BETA_V, H_V = 1.7e-5, 230.0                         # thicker, still valley air, density at the valley floor
G = 0.70
AMB = np.array([4.6, 5.6, 7.4])                     # light from sky and snow all around

_cache = {}


def horizon_light():
    """Source colour of clear air by azimuth, chosen so that infinitely far mountains take exactly the sky's colour."""
    if "J" not in _cache:
        sky = np.load(os.path.join(C.ASSETS, "vista_sky.npz"))["sky"]
        n = sky.shape[0]
        el = 90 - (np.arange(n) + 0.5) * 180 / n
        row = sky[(el > 0.05) & (el < 0.9)].mean(0)                               # by azimuth, -180..180
        k = 41
        ker = np.hanning(k + 2)[1:-1]; ker /= ker.sum()
        pad = np.concatenate([row[-k:], row, row[:k]])
        row = np.stack([np.convolve(pad[:, c], ker, "same") for c in range(3)], 1)[k:-k]
        tau = BETA_R * math.sqrt(0.5 * math.pi * H_R * 6.371e6)
        _cache["J"] = (row / (1 - np.exp(-tau))).astype(np.float64)
    return _cache["J"]


@njit(inline="always", **F)
def _hg(c, g):
    q = 1.0 + g * g - 2.0 * g * c
    return (1.0 - g * g) / (12.566370614 * q * math.sqrt(q))


@njit(inline="always", **F)
def _path(z0, z1, d, H, zr):
    """Metres of air at density 1 (as at height zr) along a straight ray of length d between two heights."""
    a = math.exp(-min(max((z0 - zr) / H, -8.0), 30.0))
    dz = (z1 - z0) / H
    if abs(dz) < 1e-3:
        return d * a * (1.0 - 0.5 * dz)
    return d * a * (1.0 - math.exp(-min(max(dz, -30.0), 30.0))) / dz


@njit(**F)
def _haze(pz, dx, dy, dz, d, J, br, bm, bv, esun, sun, amb, out):
    """out[0:3] light added, out[3:6] transmittance, for d metres of clear air."""
    z1 = pz + dz * d - 0.0
    z1 = max(z1, -1230.0)
    lr = _path(pz, z1, d, H_R, 0.0)
    tm = bm * _path(pz, z1, d, H_M, 0.0) + bv * _path(pz, z1, d, H_V, FLOOR)
    a = (math.atan2(dx, dy) / 6.283185307 + 0.5) * J.shape[0] - 0.5
    i = int(math.floor(a)); f = a - i; i0 = i % J.shape[0]; i1 = (i + 1) % J.shape[0]
    p = _hg(dx * sun[0] + dy * sun[1] + dz * sun[2], G)
    for c in range(3):
        tr = br[c] * lr
        t = tr + tm
        T = math.exp(-t)
        j = J[i0, c] * (1 - f) + J[i1, c] * f
        m = 0.92 * esun[c] * p + amb[c]
        out[c] = (1.0 - T) * (j * tr + m * tm) / max(t, 1e-12)
        out[3 + c] = T


# --- valley fog ---------------------------------------------------------------------------------------------------------------
# A thin, flat layer on the valley floor, 20 to 60 m deep, with a fainter sheet floating above it. It has no modelled shape,
# only density: it fades over some 40 m at the top and over 50 to 300 m at the edges, so river, trees and flats show through.
# One small map per frame holds cover and depth; streaks along the valley are 3D noise added while marching.
FX0, FY0, FDX, FNX, FNY = -17000.0, 900.0, 32.0, 1064, 590
TOP = 170.0                                          # nothing above this height over the floor
SIGMA = 0.0036                                       # extinction per metre in full fog
SOFT = 10.0                                          # softness of the upper surface (m)
SHEET, SHEET_H, SHEET_W = 0.42, 92.0, 15.0           # density, height and half depth of the upper sheet
WIND = (1.7, 0.55)


@njit(**F)
def _cover(x, y):
    """Where fog likes to lie: far down the right arm (into the sun), in the left arm, a trace in the side valley ahead."""
    a = N.smoothstep(4200.0, 9500.0, x + 0.25 * (y - 3000.0))
    b = N.smoothstep(4600.0, 9500.0, -x)
    c = math.exp(-((x - 900.0) / 900.0) ** 2 - ((y - 5600.0) / 1500.0) ** 2)
    return -0.72 + 1.06 * a + 0.96 * b + 0.62 * c


@njit(inline="always", **F)
def _along(x, y):
    """Coordinates along and across the main valley, which bends from east-south-east to north-east."""
    k = N.smoothstep(-6000.0, 7000.0, x); an = -0.30 + 0.80 * k
    ca = math.cos(an); sa = math.sin(an)
    return x * ca + y * sa, -x * sa + y * ca


@njit(inline="always", **F)
def _bil(g, u, v):
    ny, nx = g.shape
    u = min(max(u, 0.0), nx - 1.001); v = min(max(v, 0.0), ny - 1.001)
    j = int(u); i = int(v); a = u - j; b = v - i
    return (g[i, j] * (1 - a) + g[i, j + 1] * a) * (1 - b) + (g[i + 1, j] * (1 - a) + g[i + 1, j + 1] * a) * b


@njit(inline="always", **F)
def _bic(g, u, v, c):
    ny, nx, _ = g.shape
    u = min(max(u, 0.0), nx - 1.001); v = min(max(v, 0.0), ny - 1.001)
    j = int(u); i = int(v); a = u - j; b = v - i
    return (g[i, j, c] * (1 - a) + g[i, j + 1, c] * a) * (1 - b) + (g[i + 1, j, c] * (1 - a) + g[i + 1, j + 1, c] * a) * b


@njit(parallel=True, **F)
def fog_map(t, x0, y0, dx, nx, ny, shade, sx0, sy0, sdx):
    """Channels: cover of the layer 0..1, its depth (m), cover of the upper sheet, sunlight past the mountains 0..1."""
    out = np.empty((ny, nx, 4), np.float32)
    for i in prange(ny):
        for j in range(nx):
            X = x0 + j * dx; Y = y0 + i * dx
            u, v = _along(X, Y); u -= WIND[0] * t; v -= WIND[1] * t
            wu = u + 320.0 * N.n2(u / 1700.0, v / 1100.0, 901); wv = v + 190.0 * N.n2(u / 1700.0, v / 1100.0, 902)
            n = 0.52 * N.n2(wu / 4200.0, wv / 1700.0, 903) + 0.32 * N.n2(wu / 1700.0, wv / 700.0, 904) + 0.18 * N.n2(wu / 720.0, wv / 300.0, 905) + 0.09 * N.n2(wu / 300.0, wv / 140.0, 906)
            e = min(min(j, nx - 1 - j), min(i, ny - 1 - i))
            c = N.smoothstep(-0.12, 0.98, _cover(X, Y) + 1.15 * n) * N.smoothstep(4.0, 60.0, e)
            out[i, j, 0] = c
            out[i, j, 1] = 20.0 + 38.0 * c + 9.0 * N.n2(wu / 900.0, wv / 380.0, 907) + 4.0 * N.n2(wu / 330.0, wv / 170.0, 908)
            m = 0.55 * N.n2(wu / 3100.0 + 7.0, wv / 900.0, 909) + 0.35 * N.n2(wu / 1150.0, wv / 330.0, 910) + 0.16 * N.n2(wu / 430.0, wv / 150.0, 911)
            out[i, j, 2] = N.smoothstep(0.10, 1.05, _cover(X, Y) + 0.10 + 1.2 * m) * N.smoothstep(4.0, 60.0, e)
            out[i, j, 3] = N.smoothstep(-55.0, 55.0, FLOOR + 40.0 - _bil(shade, (X - sx0) / sdx, (Y - sy0) / sdx))
    return out


@njit(**F)
def _march(px, py, pz, dx, dy, dz, d1, t, top, sun, esun, amb, out):
    """Fog from the eye to distance d1; out[0:3] light, out[3] transmittance."""
    T = 1.0; r0 = r1 = r2 = 0.0
    out[0] = out[1] = out[2] = 0.0; out[3] = 1.0
    if dz > -0.004:
        return
    s = max((FLOOR + TOP - pz) / dz, 0.0)
    send = min(d1, (FLOOR - 5.0 - pz) / dz)
    step = 5.0 / -dz                                      # samples lie on fixed heights, so nothing crawls over time
    c = dx * sun[0] + dy * sun[1] + dz * sun[2]
    ph0 = 0.75 * _hg(c, 0.50) + 0.25 * _hg(c, -0.20)
    ph1 = 0.6 * _hg(c, 0.22) + 0.4 / 12.566
    ph2 = 1.0 / 12.566
    while s < send:
        ds = min(min(step, 90.0), send - s)
        m = s + 0.5 * ds
        s += ds
        x = px + dx * m; y = py + dy * m; h = pz + dz * m - FLOOR
        u = (x - FX0) / FDX; v = (y - FY0) / FDX
        if u < 1 or v < 1 or u > FNX - 2 or v > FNY - 2:
            continue
        cv = _bic(top, u, v, 0); cs = _bic(top, u, v, 2)
        if cv < 0.004 and cs < 0.004:
            continue
        th = _bic(top, u, v, 1)
        a_, b_ = _along(x, y); a_ -= WIND[0] * t; b_ -= WIND[1] * t
        lod = m * 0.0032                                 # two film pixels
        n = 0.62 * N.n3(a_ / 260.0, b_ / 105.0, h / 46.0 + t * 0.006, 921) * N.lod(105.0, lod)
        n += 0.42 * N.n3(a_ / 105.0, b_ / 46.0, h / 23.0 + t * 0.012, 922) * N.lod(46.0, lod)
        n += 0.26 * N.n3(a_ / 44.0, b_ / 22.0, h / 12.0 + t * 0.02, 923) * N.lod(22.0, lod)
        e = (h - th) / SOFT
        lay = 1.0 / (1.0 + math.exp(e)) if e < 30.0 else 0.0
        g = (h - SHEET_H - 9.0 * n) / SHEET_W
        dens = (cv * lay + SHEET * cs * math.exp(-g * g)) * min(max(1.0 + 1.1 * n, 0.12), 2.2)
        if dens < 0.0015:
            continue
        # fog above this point on the way to the sun, taken a little sunwards: edges facing the sun are brighter
        q = 70.0 / FDX
        c1 = _bic(top, u + q * sun[0], v + q * sun[1], 0); c2 = _bic(top, u + 2.0 * q * sun[0], v + 2.0 * q * sun[1], 2)
        col = c1 * SOFT * math.log1p(math.exp(min(-e, 30.0))) + SHEET * c2 * 1.77 * SHEET_W * (1.0 - N.smoothstep(SHEET_H - 20.0, SHEET_H + 20.0, h))
        tau = SIGMA * col / sun[2]
        sh = _bic(top, u, v, 3)
        q0 = math.exp(-tau) * ph0 + 0.55 * math.exp(-0.45 * tau) * ph1 + 0.46 * math.exp(-0.17 * tau) * ph2 + 0.14 * math.exp(-0.05 * tau) * ph2
        q0 = sh * (0.76 * q0 + 0.010)                     # the last bit: light thrown up by the snow below
        sk = 0.62 + 0.38 * math.exp(-0.5 * tau)
        a = math.exp(-SIGMA * dens * ds); w = T * (1.0 - a)
        r0 += w * (esun[0] * q0 + 0.80 * amb[0] * sk); r1 += w * (esun[1] * q0 + 0.88 * amb[1] * sk); r2 += w * (esun[2] * q0 + 1.02 * amb[2] * sk)
        T *= a
        if T < 0.004:
            T = 0.0
            break
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = T


@njit(**F)
def _layer(px, py, pz, dx, dy, dz, d, J, br, haze, esun, sun, amb, fog, t, top, f, v, out):
    """All the air in front of a thing at distance d: out[0:3] light added, out[3:6] transmittance."""
    for c in range(3):
        out[c] = 0.0; out[3 + c] = 1.0
    if d < SKY:
        _haze(pz, dx, dy, dz, d, J, br, BETA_M * haze, BETA_V * haze, esun, sun, amb, out)
    if fog > 0.0 and d > 1400.0 and dz < -0.004:
        _march(px, py, pz, dx, dy, dz, min(d, 60000.0), t, top, sun, esun, amb, f)
        if f[3] < 0.999:
            # the fog itself is seen through clear air
            _haze(pz, dx, dy, dz, min((FLOOR + 40.0 - pz) / dz, d), J, br, BETA_M * haze, BETA_V * haze * 0.3, esun, sun, amb, v)
            T = 1.0 - fog * (1.0 - f[3])
            for c in range(3):
                out[c] = out[c] * T + fog * (f[c] * v[3 + c] + (1.0 - f[3]) * v[c]); out[3 + c] *= T


@njit(parallel=True, **F)
def _air(rgb, dist, pos, vd, J, br, haze, esun, sun, amb, fog, t, top):
    """Haze and fog in front of the picture. An edge pixel mixes two things at different distances; each gets its own air."""
    h, w = dist.shape
    out = np.empty((h, w, 3), np.float32)
    px, py, pz = pos[0], pos[1], pos[2]
    for row in prange(h):
        i = np.int64(row)
        a = np.empty(6); b = np.empty(6); m = np.empty(6); f = np.empty(4); v = np.empty(6)
        for j in range(w):
            d = dist[i, j]; dx = vd[i, j, 0]; dy = vd[i, j, 1]; dz = vd[i, j, 2]
            # nearest and farthest thing this pixel may contain
            lo = d; hi = d; i0 = i1 = i; j0 = j1 = j
            for p in range(max(i - 1, 0), min(i + 2, h)):
                for q in range(max(j - 1, 0), min(j + 2, w)):
                    e = dist[p, q]
                    if e < lo:
                        lo = e; i0 = p; j0 = q
                    if e > hi:
                        hi = e; i1 = p; j1 = q
            if hi > EDGE:                                     # some sky in here, perhaps with a sliver of mountain
                hi = 1.0e5; lo = hi if lo >= SKY else min(lo, EDGE)
            if hi - lo < 0.04 * lo:
                _layer(px, py, pz, dx, dy, dz, hi if hi >= SKY else d, J, br, haze, esun, sun, amb, fog, t, top, f, v, a)
                for c in range(3):
                    out[i, j, c] = rgb[i, j, c] * a[3 + c] + a[c]
                continue
            k = min(max((d - lo) / (hi - lo), 0.0), 1.0)
            # a strip one pixel wide between something nearer and something farther looks like a mix of the two; its colour tells
            own = 0.0
            if d > 1.04 * lo and d < min(0.96 * hi, EDGE):
                r = 0.0; g = 0.05
                for c in range(3):
                    n0 = min(rgb[i0, j0, c], 60.0); n1 = min(rgb[i1, j1, c], 60.0)
                    r += abs(min(rgb[i, j, c], 60.0) - n0 * (1 - k) - n1 * k); g += abs(n0 - n1)
                own = N.smoothstep(0.20, 0.55, r / g)
                if hi >= SKY:
                    own *= 1.0 - N.smoothstep(0.05, 0.10, dz)
            _layer(px, py, pz, dx, dy, dz, lo, J, br, haze, esun, sun, amb, fog, t, top, f, v, a)
            _layer(px, py, pz, dx, dy, dz, hi, J, br, haze, esun, sun, amb, fog, t, top, f, v, b)
            if own > 0.0:
                _layer(px, py, pz, dx, dy, dz, d, J, br, haze, esun, sun, amb, fog, t, top, f, v, m)
            for c in range(3):
                y = rgb[i, j, c]
                x = y * (a[3 + c] * (1 - k) + b[3 + c] * k) + a[c] * (1 - k) + b[c] * k
                x += k * (1 - k) * (a[3 + c] - b[3 + c]) * (min(rgb[i0, j0, c], 60.0) - min(rgb[i1, j1, c], 60.0))
                if own > 0.0:
                    x = x * (1 - own) + own * (y * m[3 + c] + m[c])
                out[i, j, c] = max(x, 0.0)
    return out


# --- cirrus -----------------------------------------------------------------------------------------------------------------------
@njit(**F)
def _cirrus(dx, dy, dz, t, sun, esun, J, out):
    """Thin ice cloud 6.5 km above the ridge: a few soft veils made of fine combed fibres, low in the sky and mostly to the
    left; overhead and around them plain blue. out: rgb premultiplied, alpha."""
    out[3] = 0.0
    if dz < 0.008 or dz > 0.62:
        return
    R = 6.371e6; H = 6500.0
    s = -R * dz + math.sqrt(R * R * dz * dz + 2 * R * H + H * H)
    x = dx * s + 14.0 * t; y = dy * s - 5.0 * t
    px = s / 640.0 / max(dz, 0.05)                        # metres per pixel across the sheet, roughly
    ca, sa = 0.93, 0.37                                   # the fibres' direction
    qx = x * ca + y * sa; qy = -x * sa + y * ca
    qy += 2600.0 * N.n2(qx / 21000.0, qy / 12000.0, 951) + 1050.0 * N.n2(qx / 7400.0, qy / 5200.0, 952) + 300.0 * N.n2(qx / 2600.0, qy / 2300.0, 955)       # the wind up there turns and shears
    az = math.atan2(dx, dy)
    veil = 0.62 * N.n2(qx / 34000.0 + 0.7, qy / 12500.0, 953) + 0.34 * N.n2(qx / 13000.0, qy / 4300.0, 954)
    room = -0.30 + 0.26 * math.cos(az + 0.95) + 0.20 * math.exp(-(dz / 0.20) ** 2)
    v = N.smoothstep(0.0, 0.85, veil + room) * (1.0 - N.smoothstep(0.50, 0.80, az) * (1.0 - N.smoothstep(1.9, 2.3, az)))
    if v <= 0.0:
        return
    # fibres: many thin parallel hairs, coarser bundles underneath
    fib = 0.0; tot = 0.0; a = 1.0; w = 1500.0
    for o in range(7):
        k = N.lod(w * 0.8, px)
        n = N.n2(qx / (w * 6.5) + 3.1 * o, qy / w + 0.30 * N.n2(qx / (w * 5.0), qy / (w * 3.0), 960 + o), 970 + o)
        fib += a * (k * (1.0 - abs(n)) ** 3 + (1.0 - k) * 0.36); tot += a
        a *= 0.80; w *= 0.52
    fib = fib / tot
    tex = N.smoothstep(0.22, 0.66, fib + 0.10 * veil) * (0.30 + 0.90 * N.smoothstep(-0.45, 0.50, N.n2(qx / 6100.0, qy / 2100.0, 956) + 0.5 * N.n2(qx / 2300.0, qy / 1000.0, 957)))      # torn, never one long stroke
    al = 1.0 - math.exp(-0.30 * v * (0.14 + 0.86 * tex) * min(0.20 / max(dz, 0.10), 1.7))
    al *= N.smoothstep(0.008, 0.06, dz) * (1.0 - N.smoothstep(0.34, 0.60, dz))
    if al <= 0.0005:
        return
    cs = dx * sun[0] + dy * sun[1] + dz * sun[2]
    ph = 0.70 * _hg(cs, 0.72) + 0.30 / 12.566 + 0.035
    for c_ in range(3):
        out[c_] = al * (esun[c_] ** 0.92 * 1.45 * ph * (0.80, 1.0, 1.08)[c_] + (3.4, 5.6, 7.6)[c_])
    out[3] = al


@njit(parallel=True, **F)
def _sky_clouds(vd, mask, t, sun, esun, J):
    h, w, _ = vd.shape
    rgb = np.zeros((h, w, 3), np.float32); al = np.zeros((h, w), np.float32)
    for i in prange(h):
        ci = np.empty(4)
        for j in range(w):
            if mask[i, j]:
                _cirrus(vd[i, j, 0], vd[i, j, 1], vd[i, j, 2], t, sun, esun, J, ci)
                if ci[3] > 0:
                    for c in range(3):
                        rgb[i, j, c] = ci[c]
                    al[i, j] = ci[3]
    return rgb, al


def _fog_state(t):
    k = ("fog", round(float(t), 4))
    if _cache.get("fogkey") != k:
        z = np.load(os.path.join(C.ASSETS, "vista_air.npz")) if "shade" not in _cache else None
        if z is not None:
            _cache["shade"] = z["shade"].astype(np.float32), z["grid"].astype(np.float64)
        sh, g = _cache["shade"]
        _cache["fog"] = fog_map(float(t), FX0, FY0, FDX, FNX, FNY, sh, g[0], g[1], g[2])
        _cache["fogkey"] = k
    return _cache["fog"]


def apply(rgb, dist, pos, viewdir, cfg=None):
    """Haze and valley fog in front of the rendered picture. cfg: t (seconds), haze and fog (strength, 1 = as designed)."""
    c = dict(t=0.0, haze=1.0, fog=1.0); c.update(cfg or {})
    rgb = np.ascontiguousarray(rgb, np.float32); dist = np.ascontiguousarray(dist, np.float32); vd = np.ascontiguousarray(viewdir, np.float32)
    top = _fog_state(c["t"]) if c["fog"] > 0 else np.zeros((2, 2, 4), np.float32)
    return _air(rgb, dist, np.asarray(pos, np.float64), vd, horizon_light(), BETA_R, float(c["haze"]), E_SUN, SUN, AMB, float(c["fog"]), float(c["t"]), top)


def sky_clouds(viewdir, t, low=True, mask=None):
    """Cirrus against the sky: premultiplied radiance and coverage. (low is ignored; there are no low cloud banks.)"""
    vd = np.ascontiguousarray(viewdir, np.float32)
    mask = np.ones(vd.shape[:2], np.bool_) if mask is None else np.ascontiguousarray(mask, np.bool_)
    return _sky_clouds(vd, mask, float(t), SUN, E_SUN, horizon_light())


def composite(rgb, dist, pos, viewdir, t, haze=1.0, fog=1.0):
    """The rendered picture with cirrus on the sky, haze in front of the mountains and fog in the valley."""
    dist = np.ascontiguousarray(dist, np.float32)
    # how much of each pixel is open sky (two-layer guess from the neighbourhood, as in _air)
    cov = _sky_share(dist)
    c, a = sky_clouds(viewdir, t, mask=cov > 0)
    return apply(rgb * (1 - (a * cov)[..., None]) + c * cov[..., None], dist, pos, viewdir, dict(t=t, haze=haze, fog=fog))


@njit(parallel=True, **F)
def _sky_share(dist):
    h, w = dist.shape
    out = np.zeros((h, w), np.float32)
    for i in prange(h):
        for j in range(w):
            d = dist[i, j]; lo = d; hi = d
            for p in range(max(i - 1, 0), min(i + 2, h)):
                for q in range(max(j - 1, 0), min(j + 2, w)):
                    lo = min(lo, dist[p, q]); hi = max(hi, dist[p, q])
            if hi > EDGE:
                lo = min(lo, EDGE) if lo < SKY else 1.0e5
                out[i, j] = 1.0 if lo >= SKY else min(max((d - lo) / (1.0e5 - lo), 0.0), 1.0)
    return out
