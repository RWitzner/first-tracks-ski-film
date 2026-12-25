"""From render layers to the finished camera picture.

Physics first (sun and sky layers, air, plume, crystals that glitter), then the action camera (glare, specks on the
glass, vignette, lens softness, sharpening, tone curve, noise). Everything is a pure function of the frame number.
"""
import math
import os
import numpy as np
from numba import njit, prange
from shared import config as C, noise as N

_F = dict(fastmath=True, cache=True)
WB = np.array([0.905, 1.0, 1.145], np.float32)      # daylight balance: sunlit snow a hair warm, shade clearly blue


# --- small image helpers ----------------------------------------------------------------------------------
@njit(parallel=True, **_F)
def _blur1(a, k, out):
    h, w, c = a.shape; r = len(k) // 2
    for y in prange(h):
        for x in range(w):
            for q in range(c):
                s = 0.0
                for i in range(-r, r + 1):
                    xx = min(max(x + i, 0), w - 1)
                    s += k[i + r] * a[y, xx, q]
                out[y, x, q] = s


def blur(a, sig):
    """Gaussian blur of (h, w, c) float32."""
    if sig < 0.25:
        return a.copy()
    r = max(int(math.ceil(sig * 2.8)), 1); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2); k = (k / k.sum()).astype(np.float32)
    a = np.ascontiguousarray(a, np.float32); o = np.empty_like(a); _blur1(a, k, o)
    b = np.ascontiguousarray(o.transpose(1, 0, 2)); o2 = np.empty_like(b); _blur1(b, k, o2)
    return np.ascontiguousarray(o2.transpose(1, 0, 2))


def half(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w]
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


@njit(parallel=True, **_F)
def sample(a, U, V):
    """Bilinear lookup of image a (h, w, c) at pixel-centre coordinates U (x), V (y)."""
    h, w, c = a.shape; H, W = U.shape
    o = np.empty((H, W, c), np.float32)
    for y in prange(H):
        for x in range(W):
            u = min(max(U[y, x], 0.0), w - 1.001); v = min(max(V[y, x], 0.0), h - 1.001)
            i = int(u); j = int(v); fu = u - i; fv = v - j
            for q in range(c):
                o[y, x, q] = (a[j, i, q] * (1 - fu) + a[j, i + 1, q] * fu) * (1 - fv) + (a[j + 1, i, q] * (1 - fu) + a[j + 1, i + 1, q] * fu) * fv
    return o


def upsample(a, h, w):
    U, V = np.meshgrid((np.arange(w) + 0.5) * a.shape[1] / w - 0.5, (np.arange(h) + 0.5) * a.shape[0] / h - 0.5)
    return sample(a, U, V)


# --- camera -------------------------------------------------------------------------------------------------
_dirs = {}


def cam_dirs(w, h):
    """Unit view rays in head axes (X right, Y forward, Z up), exactly as Cycles traces them."""
    if (w, h) not in _dirs:
        x = np.arange(w) + 0.5 - w / 2; y = h / 2 - (np.arange(h) + 0.5)
        X, Y = np.meshgrid(x, y); r = np.hypot(X, Y) + 1e-9; th = C.lens_theta_poly(r, w)
        s = np.sin(th) / r
        _dirs[w, h] = np.stack([X * s, np.cos(th), Y * s], -1).astype(np.float32)
    return _dirs[w, h]


def project(P, M, w, h):
    """World points (n, 3) to pixels through head matrix M. Returns (n, 2) and the angle from the axis."""
    d = (np.asarray(P, float) - M[:3, 3]) @ M[:3, :3]
    th = np.arctan2(np.hypot(d[:, 0], d[:, 2]), d[:, 1]); r = C.lens_radius(np.minimum(th, 2.05), w)
    a = np.arctan2(d[:, 2], d[:, 0])
    return np.stack([w / 2 + r * np.cos(a), h / 2 - r * np.sin(a)], 1), th


class Rig:
    def __init__(self):
        r = np.load(os.path.join(C.ASSETS, "rig.npz")); self.t = r["t"]; self.head = r["head"].astype(np.float64)

    def at(self, t):
        x = min(max(t * 240.0, 0.0), len(self.t) - 1.001); i = int(x); f = x - i
        M = self.head[i] * (1 - f) + self.head[i + 1] * f
        for k in range(3):
            M[:3, k] /= np.linalg.norm(M[:3, k])
        return M


# --- crystals ---------------------------------------------------------------------------------------------------
@njit(parallel=True, **_F)
def _glint(dirs, depth, snow, sunl, R, o, sun, mot, frame, out):
    """Surface hoar and stellar crystals: every few square millimetres holds a mirror with its own fixed tilt. It flashes when
    it happens to bisect the angle between sun and lens, so the glitter wanders when the head moves and stands still otherwise."""
    h, w = depth.shape
    for y in prange(h):
        for x in range(w):
            z = depth[y, x]
            if snow[y, x] < 0.5 or z > 26.0 or sunl[y, x] < 0.02:
                continue
            dx = R[0, 0] * dirs[y, x, 0] + R[0, 1] * dirs[y, x, 1] + R[0, 2] * dirs[y, x, 2]
            dy = R[1, 0] * dirs[y, x, 0] + R[1, 1] * dirs[y, x, 1] + R[1, 2] * dirs[y, x, 2]
            dz = R[2, 0] * dirs[y, x, 0] + R[2, 1] * dirs[y, x, 1] + R[2, 2] * dirs[y, x, 2]
            px = o[0] + dx * z; py = o[1] + dy * z; pz = o[2] + dz * z
            hx = sun[0] - dx; hy = sun[1] - dy; hz = sun[2] - dz; q = 1.0 / math.sqrt(hx * hx + hy * hy + hz * hz)
            hx *= q; hy *= q; hz *= q
            foot = max(z * 0.00165, 0.0012); lev = int(math.ceil(math.log2(foot / 0.0012))); cell = 0.0012 * 2.0 ** lev
            cx = int(math.floor(px / cell)); cy = int(math.floor(py / cell)); cz = int(math.floor(pz / (cell * 2.0)))
            # number of mirrors in the cell grows with its area; the brightest one decides
            n = 1 + min(lev, 2)
            for k in range(n):
                s = 7001 + 13 * lev + k
                a = 6.2831853 * N.rnd(cx, cy, cz, s); c = N.rnd(cx, cy, cz, s + 50)
                c = 1.0 - 0.80 * c; sn = math.sqrt(max(0.0, 1.0 - c * c))
                d = hx * sn * math.cos(a) + hy * sn * math.sin(a) + hz * c
                if d < 0.99925:
                    continue
                b = N.rnd(cx, cy, cz, s + 90)
                g = (d - 0.99925) / 0.00075; g = g * g * (0.05 + 3.2 * b ** 7)
                area = min((0.0016 / foot) ** 1.15, 1.6)
                m = 1.0 / (1.0 + (mot[y, x] / 1.6) ** 1.5)
                e = 520.0 * g * area * m * min(sunl[y, x], 1.0)
                hue = N.rnd(cx, cy, cz, s + 130) - 0.5          # crystals split the light a little
                out[y, x, 0] += e * (1.0 + 0.50 * hue); out[y, x, 1] += e * (1.0 - 0.20 * abs(hue)); out[y, x, 2] += e * (0.94 - 0.55 * hue)


def motion(dirs, depth, M0, M1, w):
    """Length in pixels of the smear during the exposure for static points."""
    P = dirs @ M0[:3, :3].T.astype(np.float32) * np.minimum(depth, 1e4)[..., None] + M0[:3, 3].astype(np.float32)
    d = (P - M1[:3, 3].astype(np.float32)) @ M1[:3, :3].astype(np.float32); d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.linalg.norm(d - dirs, axis=-1) * C.LENS_F * w / 1920.0


# --- sun in the glass ---------------------------------------------------------------------------------------------
@njit(parallel=True, **_F)
def _sun_glare(h, w, sx, sy, s, cx, cy, ang, amp, wid, lng, out):
    """Overexposed blob, tight halo, wide veil and a few uneven rays, the way a small lens with a hard-coated cover does it."""
    n = len(ang); ox = cx - sx; oy = cy - sy; ol = math.sqrt(ox * ox + oy * oy) + 1e-3; ox /= ol; oy /= ol
    smear = min(ol / (0.55 * w), 1.0)                           # the blob stretches along the radius near the corners
    for y in prange(h):
        for x in range(w):
            dx = (x + 0.5 - sx) / s; dy = (y + 0.5 - sy) / s
            r = math.sqrt(dx * dx + dy * dy) + 1e-4
            al = dx * ox + dy * oy; ac = -dx * oy + dy * ox
            rb = math.sqrt((al / (1.0 + 0.55 * smear)) ** 2 + ac * ac)
            core = 1100.0 / (1.0 + (rb / 15.0) ** 5.5)
            halo = 66.0 / (1.0 + (rb / 20.0) ** 2.5)
            veil = 2.3 / (1.0 + (r / 190.0) ** 1.8)
            a = math.atan2(dy, dx); st = 0.0
            for i in range(n):
                d = (a - ang[i] + 9.42477796) % 6.28318531 - 3.14159265
                if abs(d) > 0.9:
                    continue
                e = math.sin(d) * r / wid[i]
                st += amp[i] * math.exp(-e * e) * math.exp(-(r / lng[i]) ** 1.4)
            g = core + halo + veil + st
            t = min(r / 420.0, 1.0)
            out[y, x, 0] = g * (1.0 - 0.18 * t); out[y, x, 1] = g * (0.97 - 0.07 * t); out[y, x, 2] = g * (0.93 + 0.07 * t)


def sun_star(h, w, sx, sy, roll=0.0):
    # the rays belong to the glass: six short, soft, uneven ones from the aperture, two long faint streaks from the cover's coating.
    # A burnt-out disc in a veil of stray light carries the brightness, not the star
    ang = np.radians([24, 78, 151, 207, 262, 331, 12, 193, 128]) + roll
    amp = np.array([5.5, 2.2, 3.4, 7.0, 1.8, 3.8, 0.40, 0.60, 0.30]) * 2.6
    wid = np.array([6.4, 5.2, 7.2, 5.6, 5.0, 6.0, 3.4, 3.8, 3.0]); lng = np.array([58, 40, 48, 72, 38, 50, 190, 240, 150.0])
    out = np.empty((h, w, 3), np.float32); _sun_glare(h, w, sx, sy, w / 1920.0, w / 2, h / 2, ang, amp, wid, lng, out)
    return out


def ghosts(h, w, sx, sy):
    """Faint reflections between the lens elements, on the line through the centre of the picture."""
    s = w / 1920.0; cx, cy = w / 2, h / 2; X, Y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    o = np.zeros((h, w, 3), np.float32); vx, vy = cx - sx, cy - sy
    for k, r, a, col, ring in ((0.62, 13, .055, (.5, 1, .75), 0), (1.28, 26, .030, (.45, .75, 1), .5), (1.52, 9, .075, (1, .75, .45), 0), (1.86, 62, .016, (.55, 1, .8), .8), (2.15, 20, .035, (.9, .5, 1), .3)):
        d = np.hypot(X - (sx + vx * k), Y - (sy + vy * k)) / (r * s)
        m = 1 / (1 + np.exp(np.clip((d - 1) * 14, -40, 40))); m = m * (1 - ring + ring * np.clip(d, 0, 1) ** 3)
        o += (a * m)[..., None].astype(np.float32) * np.array(col, np.float32)
    return o * 13.0


# --- finishing ------------------------------------------------------------------------------------------------------
KEY, KEY_OUT = 19.5, 0.73            # scene luminance of sunlit snow and where it lands (0..1 linear display)
BASE, DETAIL, TOE = 0.85, 1.27, 0.014
HI = 0.40                            # stops a large area can rise above sunlit snow at most
BLACK = 0.28                         # share of the darkest tone in the frame that is taken away as veil; real photos of snow forest keep the shade at 5-20 of 255, not 0
VIGNETTE = 0.11                      # the action camera corrects its lens: snow at the left and right edge is about a quarter stop darker than in the middle
METER, GAIN, EV = 3.2, 0.30, (-0.15, 0.45)         # auto exposure: metered level it aims for (log2), how far it follows, limits in stops


def meter(x):
    """What the exposure meter reads: mean log luminance, centre-weighted, speculars and black holes ignored."""
    y = x[::6, ::6] @ np.array([.26, .60, .14], np.float32); h, w = y.shape; Y, X = np.mgrid[0:h, 0:w]
    g = np.exp(-(((X - w / 2) / (0.42 * w)) ** 2 + ((Y - h * 0.55) / (0.42 * h)) ** 2))
    return float((g * np.log2(np.clip(y, KEY / 60, KEY * 1.4))).sum() / g.sum())


def tone(x, s=1.0, black=None, stat=None):
    """The camera's local tone mapping: big light and shade are compressed, small relief keeps its full contrast.
    black: level to pull to black (None: from this picture alone). stat: dict that receives the measured level."""
    lum = np.maximum(x @ np.array([.26, .60, .14], np.float32), 1e-5)
    L = np.log2(lum)[..., None].astype(np.float32); q = half(half(np.clip(L, -7.0, 5.0)))
    m = blur(q, 20.0 * s); v = blur(q * q, 20.0 * s) - m * m; a = v / (v + 0.35); b = m * (1 - a)
    a = blur(a, 20.0 * s); b = blur(b, 20.0 * s); h, w = L.shape[:2]
    base = (upsample(a, h, w) * L + upsample(b, h, w))[..., 0]; L = L[..., 0]
    k = math.log2(KEY); e = BASE * (base - k)
    e = np.where(e > 0, HI * (1 - np.exp(-np.maximum(e, 0) / HI)), e) + DETAIL * (L - base)      # large areas brighter than sunlit snow are held back, their relief is not
    y = KEY_OUT * 2.0 ** e
    p = float(np.percentile(y[::4, ::4], 0.7))
    if stat is not None: stat["dark"] = p
    b = BLACK * p if black is None else black                                  # it also pulls the darkest part of every scene down to black
    y = np.maximum(y - b, 0.0) * (KEY_OUT / (KEY_OUT - b))
    blue = (x[..., 2] - x[..., 0]) / np.maximum(x[..., 2], 1e-4)        # this camera renders clear sky and open shade deep
    y = y * (1.0 - 0.12 * smoothstep(0.22, 0.78, blue))
    y = y * y / (y + TOE) * (1.0 + 1.6 * TOE)                                   # toe: blacks stay black
    y = np.where(y > 0.55, 0.55 + 0.45 * (1 - np.exp(-(y - 0.55) / 0.45)), y)          # shoulder
    c = x / lum[..., None]; sat = 1.0 - 0.75 * smoothstep(0.55, 1.0, y)
    c = np.maximum(1.0 + (c - 1.0) * (sat * (1.06 + 0.16 * smoothstep(0.52, 0.85, blue)))[..., None], 0.0)
    c[..., 1] *= 1.0 - 0.09 * smoothstep(0.60, 0.88, blue)             # towards cobalt instead of cyan
    o = c * y[..., None]
    over = np.maximum(o - 0.97, 0).sum(-1, keepdims=True)              # clipped channels spill into the others
    return np.clip(o + 0.25 * over, 0, 1)


def encode(y):
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.maximum(y, 1e-9) ** (1 / 2.4) - 0.055)


@njit(parallel=True, **_F)
def _grain(h, w, frame, out):
    for y in prange(h):
        for x in range(w):
            for q in range(3):
                a = N.rnd(x, y, frame, 9001 + q); b = N.rnd(x, y, frame, 9101 + q)
                out[y, x, q] = math.sqrt(-2.0 * math.log(max(a, 1e-7))) * math.cos(6.2831853 * b)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def fill(a, m):
    """Continues image a (h, w, c) smoothly from the pixels where the mask m is 1 into all others."""
    A = [np.ascontiguousarray(a * m[..., None], np.float32)]; W = [np.ascontiguousarray(m, np.float32)]
    while min(W[-1].shape) > 7:
        A.append(half(A[-1])); W.append(half(W[-1]))
    mean = A[0].sum((0, 1)) / max(float(W[0].sum()), 1.0)
    s = np.where(W[-1][..., None] > 1e-6, A[-1] / np.maximum(W[-1], 1e-6)[..., None], mean).astype(np.float32)
    for p, q in zip(A[-2::-1], W[-2::-1]):
        s = ((p + 0.02 * upsample(s, *q.shape)) / (q + 0.02)[..., None]).astype(np.float32)
    return s


def mixture(dist, depth):
    """Needles and motion blur put things a few metres away and open sky into the same pixel. dist is the mean over the
    pixel, depth a single random sample of it, so the samples around tell what lies behind and the mean tells how much of it
    shows. Returns the shares of sky and of mountains in each pixel, the mountains' distance, and where to use this (0..1)."""
    s = dist.shape[1] / 1920.0; sky = depth > 1e6; far = (depth > 1500.0) & ~sky; near = ~sky & ~far
    beside = blur(near[..., None].astype(np.float32), 1.0 * s)[..., 0]; mountain = blur(far[..., None].astype(np.float32), 1.0 * s)[..., 0]
    use = np.where(mountain < 0.01, 1.0, smoothstep(0.0, 0.02, beside)) * (dist < 9.98e4)       # a bare skyline is left alone
    use *= np.abs(dist - depth) > 0.02 * np.minimum(depth, 1e5)                    # the rest shows one thing only
    if not use.any() or not sky.any():
        return None
    behind = np.clip(blur(fill(sky[..., None].astype(np.float32), sky | far), 1.5 * s)[..., 0], 0, 1)
    dm = fill(np.minimum(depth, 1e5)[..., None], far)[..., 0] if far.any() else np.full_like(dist, 1e4)
    dn = fill(np.minimum(depth, 1500.0)[..., None], near)[..., 0]
    v = np.clip((dist - dn) / np.maximum(behind * 1e5 + (1 - behind) * dm - dn, 1.0), 0, 1)
    return v * behind, v * (1 - behind), dm, (use * smoothstep(0.02, 0.15, behind)).astype(np.float32)


class Comp:
    def __init__(self, spray=True, atmo=True, shutter=1 / 300.0):
        self.rig = Rig(); self.shutter = shutter; self.spray = self.atmo = None
        p = os.path.join(C.ASSETS, "ae.npy")            # (frame, 2): exposure drift in stops and black level, from tools/meter.py
        self.ae = np.load(p) if os.path.exists(p) else None; self.stat = {}
        if spray:
            try:
                from spray import render as R
                self.spray = R
            except Exception as e:            # noqa: BLE001
                print("[comp] no spray:", e)
        if atmo:
            try:
                from vista import atmo as A
                self.atmo = A
            except Exception as e:            # noqa: BLE001
                print("[comp] no atmo:", e)

    def edges(self, base, raw, sky, dist, deep, V, eye, t, fs, fm, dm, use):
        """Pixels that show near things and the sky or the mountains behind them at once: each part gets its own air."""
        h, w = dist.shape; S = fill(sky, dist >= 9.98e4)                            # the sky as rendered, continued behind the trees
        c, a = self.atmo.sky_clouds(V, t, mask=use > 0)
        x = raw - fs[..., None] * S * deep; x = x + fs[..., None] * (c - a[..., None] * S * (1 - deep))
        if float((fm * use).max()) > 0.02:
            q = (slice(2, None, 4), slice(2, None, 4)); z = np.zeros((*dm[q].shape, 3), np.float32)
            air = self.atmo.apply(z, dm[q], eye, V[q], dict(t=t)); thru = self.atmo.apply(z + 1.0, dm[q], eye, V[q], dict(t=t)) - air
            x = x * (1 - fm[..., None] * (1 - upsample(thru, h, w))) + fm[..., None] * upsample(air, h, w)
        return base + use[..., None] * (np.maximum(x, 0.0) - base)

    def scene(self, f, L):
        """Scene-referred picture without the camera. L: sun, sky, depth, snow (as saved by the renderer)."""
        t = f / C.FPS; M = self.rig.at(t); sun = L["sun"].astype(np.float32); sky = L["sky"].astype(np.float32); z = L["depth"].astype(np.float32)
        h, w = z.shape; D = cam_dirs(w, h); isky = z > 1e6
        V = D @ M[:3, :3].T.astype(np.float32); V /= np.linalg.norm(V, axis=-1, keepdims=True)
        # thin, dry winter air: the sky overhead is darker and purer blue than the model's
        deep = ((0.30 + 0.70 * smoothstep(0.0, 0.62, V[..., 2]))[..., None] * np.array([0.66, 0.38, 0.05], np.float32)).astype(np.float32)
        dist = L["dist"].astype(np.float32) if "dist" in L else None
        base = sun + sky * (1.0 - (smoothstep(4.0e4, 1.0e5, dist) if dist is not None else isky).astype(np.float32)[..., None] * deep)
        if self.atmo is not None and dist is not None:
            base = np.asarray(self.atmo.composite(base, dist, M[:3, 3], V, t), np.float32)
            mix = mixture(dist, z)
            if mix is not None:
                base = self.edges(base, sun + sky, sky, dist, deep, V, M[:3, 3], t, *mix)
        M0, M1 = self.rig.at(t - self.shutter / 2), self.rig.at(t + self.shutter / 2)
        g = np.zeros_like(base); lum = sun @ np.array([.3, .5, .2], np.float32)
        near = z < 30.0
        if near.any():
            mot = motion(D, z, M0, M1, w)
            _glint(D, z, L["snow"].astype(np.float32), smoothstep(3.0, 11.0, lum).astype(np.float32), M[:3, :3], M[:3, 3], C.SUN_DIR, mot, f, g)
            g = 0.72 * g + 0.28 * blur(g, 0.6 * w / 1920)
        base = base + g
        # sun disc: how much of it is free, seen past trees and hands
        p, th = project(M[:3, 3] + C.SUN_DIR[None] * 1e5, M, w, h); sx, sy = p[0]
        vis = 0.0
        r = 3.4 * w / 1920; m = int(r) + 2
        if th[0] < 1.75:
            xs, ys = np.meshgrid(np.arange(int(sx) - m, int(sx) + m + 1), np.arange(int(sy) - m, int(sy) + m + 1)); k = np.hypot(xs + .5 - sx, ys + .5 - sy) < r
            inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            if (inside & k).any():
                vis = float(isky[ys[inside & k], xs[inside & k]].mean())
            elif 0 <= sx + 400 <= w + 800 and 0 <= sy + 400 <= h + 800:
                vis = 0.6            # just outside the frame it still lights the glass
        Tsun = 1.0
        if self.spray is not None:
            from spray import data as SD, events as SE
            lay = lambda b, **kw: self.spray.composite(f, M, b, sun, z, L["dist"].astype(np.float32) if "dist" in L else z, None, dict(chunks_here=True, shutter=self.shutter, **kw))          # noqa: E731
            far = SE.apart(f)
            if far is None:
                base, Tsun = lay(base)
            else:                    # snow falling from a tree is lit and laid in by itself, before his own spray: in one box of light with it, the spray would turn paler from one picture to the next, and the fall flicker
                try:
                    SD.PICK[0] = (SD.DUMP_ID + far, True); base, a = lay(base, crystals=0.0); SD.PICK[0] = (SD.DUMP_ID + far, False); base, Tsun = lay(base); Tsun = Tsun * a
                finally:
                    SD.PICK[0] = None
        if not np.isfinite(base).all():
            raise ValueError(f"picture {f}: {int((~np.isfinite(base)).any(-1).sum())} pixels are not numbers")
        return base, (sx, sy, vis * Tsun)

    def camera(self, f, x, sunp, lens=None):
        """Scene light through the glass, sensor and picture engine. Returns display RGB 0..1."""
        h, w, _ = x.shape; s = w / 1920.0; sx, sy, vis = sunp
        x = x * WB
        if vis > 0.01:
            x = x + sun_star(h, w, sx, sy) * vis * np.array([1.0, 1.0, 1.0], np.float32) + ghosts(h, w, sx, sy) * vis
        # scattering in the lens: a small share of every pixel's light spreads widely (highlights bleed over dark trees)
        c = np.minimum(x, 160.0); a = half(half(c)); b1 = blur(a, 2.2 * s); b2 = blur(half(half(a)), 3.0 * s); b3 = blur(half(half(a)), 11.0 * s)
        x = 0.915 * x + 0.040 * upsample(b1, h, w) + 0.028 * upsample(b2, h, w) + 0.017 * upsample(b3, h, w)
        if lens is not None:
            x = lens(x)
        X, Y = np.meshgrid((np.arange(w) + 0.5 - w / 2) / (w / 2), (np.arange(h) + 0.5 - h / 2) / (w / 2)); r2 = X * X + Y * Y
        # lateral colour and softer corners
        cols = [sample(x[..., q:q + 1], (X * (1 + k * r2) + 1) * w / 2 - 0.5, (Y * (1 + k * r2) + h / w) * w / 2 - 0.5) for q, k in ((0, 0.00055), (1, 0.0), (2, -0.00065))]
        x = np.concatenate(cols, -1)
        soft = blur(x, 1.0 * s); k = (0.05 + 0.50 * smoothstep(0.60, 1.1, np.sqrt(r2)))[..., None].astype(np.float32); x = x * (1 - k) + soft * k
        x = x * (1.0 / (1.0 + VIGNETTE * r2) ** 2)[..., None].astype(np.float32)
        m = meter(x); self.stat = {"meter": m}
        ev, bk = (np.clip(GAIN * (METER - m), *EV), None) if self.ae is None else self.ae[min(int(f), len(self.ae) - 1)]
        x = x * np.float32(2.0 ** float(ev))
        # sensor noise (daylight, base sensitivity), then the picture engine's sharpening
        n = np.empty_like(x); _grain(h, w, f, n); n = 0.6 * n + 0.4 * blur(n, 0.8)
        x = np.maximum(x + n * np.sqrt(np.maximum(x, 0.0) * 0.0011 + 0.00004), 0)
        e = encode(tone(x, s, bk, self.stat)).astype(np.float32)
        d = e - blur(e, 1.25 * s); dl = d @ np.array([.3, .59, .11], np.float32)
        e = e + (0.62 * dl / (1 + 6.0 * np.abs(dl)))[..., None]
        t = f / C.FPS
        fade = smoothstep(0.0, 0.35, t + 0.10) * (1 - smoothstep(39.1, 39.93, t))
        return np.clip(e * float(fade), 0, 1)

    def frame(self, f, L):
        x, sp = self.scene(f, L)
        lens = None
        if self.spray is not None and hasattr(self.spray, "apply_lens"):
            lens = lambda im: self.spray.apply_lens(f, im)          # noqa: E731
        return self.camera(f, x, sp, lens)


def save_png(path, e):
    import os as _os
    o = (np.clip(e, 0, 1) * 255 + 0.5).astype(np.uint8); tmp = path + ".part.png"
    try:
        import cv2
        cv2.imwrite(tmp, o[..., ::-1])
    except ImportError:
        import OpenImageIO as oiio
        b = oiio.ImageBuf(oiio.ImageSpec(o.shape[1], o.shape[0], 3, oiio.UINT8)); b.set_pixels(oiio.ROI(), np.ascontiguousarray(o)); b.write(tmp)
    _os.replace(tmp, path)
