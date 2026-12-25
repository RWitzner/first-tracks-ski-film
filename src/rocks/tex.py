"""Tileable rock textures, computed once (numba): 2.5 mm per texel.

rocks_side.png    faces that cut the layers. u along the strike, v across the foliation. RGB colour, A height
rocks_plane.png   split surfaces, the foliation seen from above. RGB colour, A height
rocks_grow.png    rank fields 0..1 that the shader cuts at the wanted share: R black lichen, G map lichen, B orange lichen, A snow dust
Heights: 0..1 is -10..+10 mm."""
import math
import os
import numpy as np
from numba import njit, prange
from shared import config as C
from shared import noise as N

_F = dict(fastmath=True, cache=True)
PX = 0.0025
FILES = {k: os.path.join(C.ASSETS, "rocks_%s.png" % k) for k in ("side", "plane", "grow")}


@njit(inline="always", **_F)
def pn(x, y, px, py, seed):
    """Gradient noise, period px, py lattice cells; about -1..1."""
    i = int(math.floor(x)); j = int(math.floor(y)); a = x - i; b = y - j
    u = a * a * a * (a * (a * 6 - 15) + 10); v = b * b * b * (b * (b * 6 - 15) + 10); s = 0.0
    for q in range(2):
        for r in range(2):
            t = 6.2831853 * N.rnd((i + q) % px, (j + r) % py, 3, seed); g = math.cos(t) * (a - q) + math.sin(t) * (b - r)
            s += g * (u if q else 1 - u) * (v if r else 1 - v)
    return 1.5 * s


@njit(inline="always", **_F)
def pf(x, y, px, py, seed, o):
    s = 0.0; a = 1.0; t = 0.0
    for k in range(o):
        s += a * pn(x, y, px, py, seed + 17 * k); t += a; x *= 2; y *= 2; px *= 2; py *= 2; a *= 0.55
    return s / t * 1.25


@njit(inline="always", **_F)
def step(x, j, n, seed):
    """Unevenly spaced steps, period n. Which step, distance to its lower and upper end (in steps)."""
    i = int(math.floor(x)); b = i + 0.8 * (N.rnd(i % n, j, 7, seed) - 0.5)
    if x < b:
        i -= 1
    elif x >= i + 1 + 0.8 * (N.rnd((i + 1) % n, j, 7, seed) - 0.5):
        i += 1
    lo = i + 0.8 * (N.rnd(i % n, j, 7, seed) - 0.5); hi = i + 1 + 0.8 * (N.rnd((i + 1) % n, j, 7, seed) - 0.5)
    return i % n, x - lo, hi - x


@njit(parallel=True, **_F)
def cracks(w, h, n, seed, lmin, lmax, a0, spread, wid):
    """Depth 0..1 of thin cracks: ragged lines that thin out towards their ends."""
    D = np.zeros((h, w), np.float32); L = np.empty((n, 7))
    for c in range(n):
        for q in range(7):
            L[c, q] = N.rnd(c, q, 5, seed)
    for c in range(n):
        x = L[c, 0] * w; y = L[c, 1] * h; ln = (lmin + (lmax - lmin) * L[c, 2] ** 2) / PX; a = a0 + spread * (2 * L[c, 3] - 1); wd = wid * (0.35 + L[c, 4] ** 2)
        s = 0.0; aa = a
        while s < ln:
            if int(s) % 14 == 0:
                aa = a + 0.9 * (N.rnd(c, int(s) // 14, 9, seed) - 0.5)
            x += math.cos(aa); y += math.sin(aa); s += 1.0
            f = min(1.0, 4.0 * min(s, ln - s) / ln) * (0.55 + 0.45 * N.rnd(c, int(s) // 23, 11, seed)); r = wd * (0.4 + 0.6 * f); m = int(r + 1.5)
            for i in range(-m, m + 1):
                for j in range(-m, m + 1):
                    e = math.hypot(int(x) + i - x, int(y) + j - y); k = f * min(max(1.2 - e / max(r, 0.5), 0.0), 1.0); yy = (int(y) + j) % h; xx = (int(x) + i) % w
                    if k > D[yy, xx]:
                        D[yy, xx] = k
    return D


@njit(parallel=True, **_F)
def side(w, h, CR, seed):
    o = np.empty((h, w, 4), np.float32); U = w * PX; Vv = h * PX
    for y in prange(h):
        for x in range(w):
            u = x * PX; v = y * PX
            v1 = v + 0.085 * pn(u / 1.28, v / 1.28, 8, 4, seed + 1) + 0.046 * pn(u / 0.32, v / 0.32, 32, 16, seed + 2) + 0.0130 * pn(u / 0.08, v / 0.08, 128, 64, seed + 3)
            # weathered skin hides the layers on most of the face; scars where shells of a few mm have come off, in any direction
            vis = 0.12 + 0.88 * N.smoothstep(0.02, 0.45, pf(u / 0.64 + 7.1, v / 0.32, 16, 16, seed + 30, 3))
            ts = 2.4 * pf(u / 0.64, v / 0.32, 16, 16, seed + 31, 2) + 0.80 * pn(u / 0.16, v / 0.08, 64, 64, seed + 32) + 0.30 * pn(u / 0.04, v / 0.04, 256, 128, seed + 33) + 0.10 * pn(u / 0.01, v / 0.01, 1024, 512, seed + 34) + 40.0
            js = int(ts); fs = ts - js; scar = N.rnd(js, 21, 1, seed + 35)
            # thick layers: grey gneiss, brown gneiss, quartzite, amphibolite
            i, a, b = step(v1 / 0.16 % 32, 0, 32, seed + 4); q = N.rnd(i, 1, 1, seed + 4); tone = 0.86 + 0.28 * N.rnd(i, 2, 1, seed + 4)
            if q < 0.44:
                r, g, bl, k = 0.245, 0.222, 0.196, 1.0
            elif q < 0.76:
                r, g, bl, k = 0.285, 0.222, 0.165, 1.1
            elif q < 0.90:
                r, g, bl, k = 0.405, 0.362, 0.305, 0.55
            else:
                r, g, bl, k = 0.105, 0.098, 0.090, 0.7
            # thin layers and laminae
            j, c, d = step(v1 / 0.02 % 256, 1, 256, seed + 5); m = N.rnd(j, 3, 1, seed + 5); k *= vis; tone *= (0.80 + 0.40 * scar) * (1.0 - 0.30 * N.smoothstep(0.10, 0.0, fs))
            tone *= 1.0 + 0.42 * pf(u / 0.08, v / 0.08, 128, 64, seed + 25, 3) + k * (0.17 * (m - 0.5) + 0.10 * pn(u / 0.16, v1 / 0.005, 64, 1024, seed + 6) * (0.5 + 0.5 * pn(u / 0.64, v / 0.32, 16, 16, seed + 7)))
            z = pn(u / 0.64, (j % 64) * 7.0 + 0.5, 16, 512, seed + 8)
            if m > 0.93 and z > 0.05:                       # quartz lenses
                e = N.smoothstep(0.0, 0.18, min(c, d) * min((z - 0.05) * 4, 1.0)); r += e * (0.50 - r); g += e * (0.47 - g); bl += e * (0.42 - bl)
            elif m < 0.06:                                  # dark mica seams
                e = N.smoothstep(0.0, 0.2, min(c, d)) * 0.5 * vis * N.smoothstep(-0.3, 0.2, z); r *= 1 - 0.65 * e; g *= 1 - 0.65 * e; bl *= 1 - 0.62 * e
            # weathering: rusty brown and bleached areas
            p = pf(u / 0.64, v / 0.64, 16, 8, seed + 9, 4); e = N.smoothstep(0.0, 0.55, p); r *= 1 + 0.16 * e; g *= 1 - 0.03 * e; bl *= 1 - 0.20 * e
            e = N.smoothstep(0.05, 0.6, -p); r += e * 0.10 * (0.42 - r); g += e * 0.12 * (0.42 - g); bl += e * 0.14 * (0.41 - bl)
            gr = N.rnd(x, y, 1, seed + 10) - 0.5; g2 = pn(u / 0.01, v / 0.01, 1024, 512, seed + 11)
            tone *= 1.0 + 0.16 * gr + 0.12 * g2 + (0.35 * (N.rnd(x // 2, y // 2, 2, seed + 12) > 0.965) - 0.4 * (N.rnd(x // 2, (y + 1) // 2, 3, seed + 12) > 0.965))
            # flakes: thin shells broken off along the layers
            i2, a2, b2 = step((v1 + 0.004 * pn(u / 0.04, v / 0.04, 256, 128, seed + 13)) / 0.032 % 160, 2, 160, seed + 14)
            uu = u + 0.006 * pn(u / 0.04, v / 0.02, 256, 256, seed + 15) + 0.35 * (v1 / 0.032 % 1.0) * 0.032 * (N.rnd(i2, 8, 1, seed) - 0.5) * 6
            i3, a3, b3 = step(uu / 0.16 % 64, i2, 64, seed + 16); ro = N.smoothstep(-0.4, 0.4, pn(u / 0.64, v / 0.64, 16, 8, seed + 17))
            hh = 0.0036 * (0.25 + 0.75 * ro) * vis * (N.rnd(i2, i3, 4, seed + 18) ** 2 - 0.33)
            i4, a4, b4 = step((v1 + 0.0015 * pn(u / 0.02, v / 0.02, 512, 256, seed + 19)) / 0.01 % 512, 3, 512, seed + 20); i5, a5, b5 = step((uu + 0.05 * N.rnd(i4, 9, 1, seed)) / 0.08 % 128, i4, 128, seed + 21)
            hh += 0.0021 * (js - 40.0) * 0.8 + 0.0024 * N.smoothstep(0.0, 0.07, fs) + 0.0028 * pf(u / 0.16, v / 0.16, 64, 32, seed + 36, 4) + 0.0016 * vis * (0.3 + 0.7 * ro) * (N.rnd(i4, i5, 5, seed + 22) ** 2 - 0.33) + 0.0009 * g2 + 0.0005 * gr + 0.0010 * pf(u / 0.08, v / 0.08, 128, 64, seed + 23, 3)
            open_ = vis * (N.rnd(j, 6, 1, seed + 5) > 0.86) * N.smoothstep(0.10, 0.40, pn(u / 0.32, j % 64 * 3.0 + 0.5, 32, 192, seed + 24)) * N.smoothstep(0.16, 0.03, c)     # open bedding cracks
            cr = max(CR[y, x], open_); hh -= 0.0075 * cr
            t = tone * (1 - 0.72 * cr)
            o[y, x, 0] = r * t; o[y, x, 1] = g * t; o[y, x, 2] = bl * t; o[y, x, 3] = hh
    return o


@njit(parallel=True, **_F)
def plane(w, h, CR, seed):
    o = np.empty((h, w, 4), np.float32); n = w * PX
    for y in prange(h):
        for x in range(w):
            u = x * PX; v = y * PX
            # which lamina lies open: sheets with ragged edges
            t = 2.6 * pf(u / 0.64, v / 0.64, 8, 8, seed + 1, 2) + 0.75 * pn(u / 0.16, v / 0.08, 32, 64, seed + 2) + 0.26 * pn(u / 0.04, v / 0.02, 128, 256, seed + 3) + 0.10 * pn(u / 0.01, v / 0.01, 512, 512, seed + 4) + 40.0
            i = int(t); f = t - i; q = N.rnd(i, 1, 1, seed + 5); tone = 0.84 + 0.32 * N.rnd(i, 2, 1, seed + 5)
            if q < 0.55:
                r, g, b = 0.250, 0.226, 0.198
            elif q < 0.88:
                r, g, b = 0.278, 0.224, 0.172
            else:
                r, g, b = 0.365, 0.335, 0.290
            p = pf(u / 0.64 + 3.3, v / 0.64, 8, 8, seed + 6, 4); e = N.smoothstep(0.0, 0.6, p); r *= 1 + 0.14 * e; g *= 1 - 0.03 * e; b *= 1 - 0.18 * e
            gr = N.rnd(x, y, 1, seed + 7) - 0.5; g2 = pn(u / 0.01, v / 0.01, 512, 512, seed + 8); li = pn(u / 0.16, (v + 0.02 * pn(u / 0.32, v / 0.32, 16, 16, seed + 12)) / 0.02, 32, 256, seed + 9) * (0.4 + 0.6 * p)
            tone *= 1.0 + 0.15 * gr + 0.10 * g2 + 0.10 * li + 0.30 * (N.rnd(x // 2, y // 2, 2, seed + 10) > 0.97) - 0.35 * (N.rnd(x // 2, (y + 1) // 2, 3, seed + 10) > 0.965)
            hh = 0.0034 * (i - 40.0) * 0.55 + 0.0020 * N.smoothstep(0.0, 0.07, f) + 0.0011 * li + 0.0008 * g2 + 0.0005 * gr + 0.0016 * pf(u / 0.08, v / 0.08, 64, 64, seed + 11, 3)
            ed = N.smoothstep(0.10, 0.0, f)
            c = CR[y, x]; hh -= 0.007 * c; t2 = tone * (1 - 0.70 * c) * (1 - 0.25 * ed)
            o[y, x, 0] = r * t2; o[y, x, 1] = g * t2; o[y, x, 2] = b * t2; o[y, x, 3] = hh
    return o


@njit(parallel=True, **_F)
def grow(w, seed):
    """Fields whose high values form the shapes of lichen colonies; ranked afterwards."""
    o = np.empty((w, w, 4), np.float32)
    for y in prange(w):
        for x in range(w):
            u = x * PX; v = y * PX
            wx = u + 0.006 * pn(u / 0.02, v / 0.02, 256, 256, seed + 1); wy = v + 0.006 * pn(u / 0.02 + 5.5, v / 0.02, 256, 256, seed + 2)
            patch = pf(u / 0.64, v / 0.64, 8, 8, seed + 3, 3)
            for ch in range(3):
                best = -9.0
                for s in range(3):
                    cell = (0.064, 0.032, 0.016)[s] if ch < 2 else (0.032, 0.016, 0.008)[s]; m = int(round(w * PX / cell)); a = wx / cell; b = wy / cell; i0 = int(math.floor(a)); j0 = int(math.floor(b))
                    for i in range(i0 - 1, i0 + 2):
                        for j in range(j0 - 1, j0 + 2):
                            ii = i % m; jj = j % m; r = N.rnd(ii, jj, 10 * ch + s, seed + 4); k = N.rnd(ii, jj, 10 * ch + s, seed + 7)
                            d = math.hypot(a - i - 0.15 - 0.7 * N.rnd(ii, jj, 10 * ch + s, seed + 5), b - j - 0.15 - 0.7 * N.rnd(ii, jj, 10 * ch + s, seed + 6))
                            best = max(best, 1.3 * k - d / (0.25 + 0.45 * r))
                o[y, x, ch] = best + (1.5 if ch == 0 else 0.9) * pf(u / 0.64 + 2.7 * ch, v / 0.64, 8, 8, seed + 8 + ch, 3) + (0.25 if ch == 0 else 0.08) * (N.rnd(x, y, ch, seed + 12) - 0.5)
            o[y, x, 3] = 0.9 * pf(u / 0.16, v / 0.16, 32, 32, seed + 13, 4) + 0.55 * pn(u / 0.01, v / 0.01, 512, 512, seed + 14) + 0.35 * (N.rnd(x, y, 9, seed + 15) - 0.5)
    return o


def rank(a):
    """Values replaced by their share of the area, 0..1."""
    s = np.sort(a.ravel()[::7]); return np.interp(a, s, np.linspace(0, 1, len(s))).astype(np.float32)


def save(path, rgb, a, depth):
    """PNG with colour and data channels as they are (no alpha premultiplication)."""
    import struct
    import zlib
    q = np.concatenate([rgb, a[..., None]], -1); m = 65535 if depth == 16 else 255
    d = np.clip(q * m + 0.5, 0, m).astype(">u2" if depth == 16 else np.uint8); h, w = d.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), np.frombuffer(d.tobytes(), np.uint8).reshape(h, -1)], 1).tobytes()
    ch = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, 6, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 2)) + ch(b"IEND", b""))


def srgb(x):
    x = np.clip(x, 0, 1); return np.where(x < 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def build(preview=None):
    w, h = 4096, 2048
    c = np.maximum(cracks(w, h, 260, 11, 0.10, 0.9, math.pi / 2, 0.30, 1.5), 0.7 * cracks(w, h, 260, 12, 0.05, 0.5, math.pi / 2, 1.0, 0.9))
    S = side(w, h, c, 500)
    c = np.maximum(cracks(h, h, 110, 13, 0.15, 1.2, 0.35, 0.25, 1.4), cracks(h, h, 110, 14, 0.15, 1.0, 1.75, 0.35, 1.2))
    P = plane(h, h, c, 600)
    P[..., 3] -= P[..., 3].mean()
    G = grow(h, 700)
    for q in range(4):
        G[..., q] = rank(G[..., q])
    print("height range mm: side %.1f %.1f, plane %.1f %.1f" % (*(1e3 * np.percentile(S[..., 3], (0.1, 99.9))), *(1e3 * np.percentile(P[..., 3], (0.1, 99.9)))), " mean colour", S[..., :3].mean((0, 1)).round(3), P[..., :3].mean((0, 1)).round(3))
    save(FILES["side"], srgb(S[..., :3]), S[..., 3] / 0.02 + 0.5, 16); save(FILES["plane"], srgb(P[..., :3]), P[..., 3] / 0.02 + 0.5, 16); save(FILES["grow"], G[..., :3], G[..., 3], 8)
    if preview:                                              # lit from the upper left, to judge without a render
        out = []
        for T in (S[:1024, :1024], P[:1024, :1024]):
            gx = np.gradient(T[..., 3], PX, axis=1); gy = np.gradient(T[..., 3], PX, axis=0); n = 1 / np.sqrt(1 + gx * gx + gy * gy); l = np.clip((0.62 * gx - 0.42 * gy + 0.66) * n, 0.02, 2)
            out.append(srgb(T[..., :3] * l[..., None] * 1.6))
        g = G[:1024, :1024]; k = np.full((1024, 1024, 3), 0.45); k[g[..., 0] > 0.8] = 0.1; k[g[..., 1] > 0.93] = (0.55, 0.6, 0.2); k[g[..., 2] > 0.965] = (0.8, 0.4, 0.1); out.append(k)
        im = np.concatenate(out, 1); save(preview, im, np.ones(im.shape[:2]), 8)


if __name__ == "__main__":
    import sys
    import time
    from rocks import _cache                    # noqa: F401
    t = time.time(); build(sys.argv[1] if len(sys.argv) > 1 else None); print("textures %.1fs" % (time.time() - t), {k: round(os.path.getsize(v) / 1e6, 1) for k, v in FILES.items()})
