"""Picture of the airborne snow for one film frame, plain numpy/numba (no Blender).

    out = render(frame, cam4x4, depth, scene=None, cfg=None, dist=None, sun=None, base=None)      -> dict
      cam4x4   rig 'head' matrix (X right, Y gaze, Z up, origin = eye), world metres
      depth    (H, W) distance in metres from the eye to what Cycles sees in each pixel (sky: anything > 1000)
      dist     optional (H, W): the same distance averaged over the pixel (layers 'dist'); gives clean, soft silhouettes
      sun      optional (H, W, 3): the picture's direct sunlight layer; puts crumbs that lie in a shadow into that shadow
      base     optional (H, W, 3): the picture without snow in the air; gives loose grains the light of the scene around them
      scene    optional object with sunvis(points) -> 0..1 (trees shading a point); default film.sunmap.sunvis
      out      rgb (H, W, 3) linear radiance, already multiplied by coverage; alpha (H, W); glints (H, W, 3) to be added;
               sun_T(points) -> 0..1 sunlight that gets through the cloud to world points; sun_seen 0..1 how much of the
               sun disc still reaches the lens
    picture = background * (1 - alpha) + rgb + glints,  background = sky_part + sun_part * sun_T(surface points)

    composite(frame, cam4x4, base, sun, depth, dist=None, ...) -> picture, sun_seen      all of that in one call
    apply_lens(frame, picture) -> picture with the specks and drops that sit on the glass
    chunks(frame) -> positions (n, 3), radii (n,), rotations (n, 4) quaternions w x y z     biggest pieces, for Cycles
    lens(frame)   -> (H, W, 4) the specks alone, premultiplied, for a white scene of 1.0

How it works: every simulated parent is multiplied into many children by hashing (the same children in every frame).
Each child is placed at a random moment of the shutter interval, so motion blur comes out by itself, and is spread into
a pyramid of screen-space grids with depth slices: soft things land on coarse levels, fine things on fine ones. The
columns are then integrated front to back with the light from light.py. Grains and crumbs are drawn one by one on top,
each behind exactly the mist that is in front of it.
"""
import math
import os
from types import SimpleNamespace
import numpy as np
from numba import njit, prange, get_num_threads
import spray                                                  # noqa: F401
from shared import config as C, noise as N
from shared.slope import PROFILE
from film.surface import surf_at
from spray import data as D, edges as E, light as L

_F = dict(fastmath=True, cache=True)
_P = dict(parallel=True, fastmath=True, cache=True)

DEFAULT = dict(
    shutter=1 / 300.0,      # film.scene.SHUTTER_S
    crisp=0.3,              # share of that time in which snow in the air is drawn: real cameras stop down on snow, flakes are hardly streaked
    kappa_mist=11.0,        # m2 of cross-section per kg of fine mist
    kappa_grain=3.2,        # same for the share of the grains that is too small to be drawn one by one
    children=1.0,           # multiplier on the number of mist children
    detail=1.0,             # strength of the fine lacy structure below the size of the parents
    wisps=1.0,              # strength of the larger tears in older dust
    shadow_soft=0.62,       # the cloud's shadow: share of the light scattered in the cloud that comes out below as soft light (0 = beam only)
    shadow_bounce=0.62,     # the same for the snow that lights the cloud from below
    inside=1.0,             # face shots: more light where the lens is in dense dust (0 = off)
    inside_from=5.0,        # 1/m, dust round the lens from which that begins
    inside_thin=0.68, inside_lift=0.68, inside_lean=0.0,
    inside_still=0.60,      # face shots: snow right in front of the lens is drawn this much sharper and less stringy (within about a metre). His own
                            # speed would else draw every grain and string there towards one point, like a zoom
    inside_flat=0.85,       # and the light and shade on the puffs (relief) is this much weaker: so close to the lens it would show as rays from the sun's side
    ribbons=1.0,            # how far spindrift is drawn out along the wind
    clumps=1.0,             # how far a parcel of dust is torn into unequal puffs instead of an even ball (near the lens)
    relief=0.45,            # light and shade on those puffs (0 = off)
    relief_front=1.40,      # the same where the sun stands behind the camera and a cloud would otherwise be one white sheet
    shade_relief=1.15,      # in the shade of trees light comes from all sides: no puff is brighter than this times its surroundings (1.9 in the sun),
    shade_dark=0.72,        # none darker than this (0.45 in the sun),
    shade_soft=0.60,        # and the differences are smaller by this factor;
    shade_glow=0.15,        # dust seen against the light is at most this much brighter,
    shade_face=0.80,        # and a clod is lit from above: difference between its top and its side
    rim=0.022,              # m, how far dust hangs over the rim of a snow bank that hides the cloud behind it (0 = off)
    clod_dim=0.12,          # in dense dust that no direct sun reaches single clods are lost in the white: this much of them is left there (1 = off)
    clods=30.0,             # small clods per parcel of grains near the lens (0 = off)
    clod_max=0.025, clod_slope=1.6, clod_px=16.0,      # largest radius in m, N(>r) ~ r^-slope, largest radius in the picture at 1920
    grain_children=14,
    aperture=0.0022,        # m, for defocus of things close to the lens
    focus=1.6,              # m
    near=0.16,              # m, mist closer than this fades out (it would only be a veil)
    chunks_here=False,      # True: also draw the chunks here (when Cycles does not)
    crystals=0.12,          # brightness of the glittering ice crystals in the air
    glint=1.0,
    sky_scale=None,         # share of the sky that trees leave open; None = from the forest around the skier
    grains=True, mist=True,
    light_cell=0.10,
)

DMIN, DMAX, ND = 0.12, 60.0, 104
LR = math.log(DMAX / DMIN) / ND
LEV = 5                     # pyramid levels: cells of 2, 4, 8, 16, 32 pixels


def settings(cfg=None):
    d = dict(DEFAULT)
    if cfg is not None:
        d.update(cfg if isinstance(cfg, dict) else {k: getattr(cfg, k) for k in DEFAULT if hasattr(cfg, k)})
    return SimpleNamespace(**d)


# --- lens -----------------------------------------------------------------------------------------------------

def lens_tables(W):
    """theta -> image radius (px), and solid angle per pixel, on a uniform grid of theta."""
    r = np.linspace(0, 1330 * W / 1920, 6000); lim = 1120 * W / 1920
    th = C.lens_theta_poly(np.minimum(r, lim), W); sl = (C.lens_theta_poly(lim, W) - C.lens_theta_poly(lim - 1, W))
    th = th + np.maximum(r - lim, 0) * sl
    t = np.linspace(0, th[-1], 4096); rt = np.interp(t, th, r)
    dth = np.gradient(th, r); w = np.where(r > 0.5, np.sin(th) * dth / np.maximum(r, 1e-6), dth[0] ** 2)
    return rt.astype(np.float64), float((len(t) - 1) / t[-1]), np.interp(rt, r, w).astype(np.float64)


@njit(inline="always", **_F)
def project(cx, cy, cz, rt, kt, W, H):
    """Camera coordinates to pixel position, distance, radius index. Returns ok flag."""
    d = math.sqrt(cx * cx + cy * cy + cz * cz) + 1e-9
    rho = math.sqrt(cx * cx + cz * cz)
    u = math.atan2(rho, cy) * kt
    if u >= len(rt) - 1.001:
        return False, 0.0, 0.0, d, 0.0
    i = int(u); r = rt[i] + (u - i) * (rt[i + 1] - rt[i])
    q = r / max(rho, 1e-9)
    return True, 0.5 * W + q * cx, 0.5 * H - q * cz, d, u


@njit(inline="always", **_F)
def _hash(a, b):
    h = (a * 2654435761 + b * 2246822519 + 374761393) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 3266489917) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0xFFFFFFFF


def gauss_table(n=8192):
    """Well spread normal deviates (R3 sequence), so a handful of consecutive points already fills a ball evenly."""
    g = 1.2207440846057596
    a = np.array([1 / g, 1 / g ** 2, 1 / g ** 3]); u = (0.5 + np.outer(np.arange(1, n + 1), a)) % 1.0
    # uniform in a ball of radius from the chi distribution (inverse by table)
    x = np.linspace(0, 4, 4001); pdf = x * x * np.exp(-x * x / 2); cdf = np.cumsum(pdf); cdf /= cdf[-1]
    r = np.minimum(np.interp(u[:, 0], cdf, x), 2.6); z = 2 * u[:, 1] - 1; s = np.sqrt(1 - z * z); p = 2 * np.pi * u[:, 2]
    return (np.stack([s * np.cos(p), s * np.sin(p), z], -1) * r[:, None]).astype(np.float32)


GT = gauss_table()


# --- fine structure --------------------------------------------------------------------------------------------------
# The simulation knows eddies down to about 10 cm. Smaller ones pull dust into threads and sheets: every child is pushed by a
# noise field that travels with the local flow and is renewed every few tenths of a second (two phases, cross-faded).

# Two larger sizes tear older dust into wisps; fresh dust has those eddies from the simulation itself.

WL = np.array([0.64, 0.31, 0.150, 0.071, 0.034, 0.017]); LIFE = np.array([1.30, 0.70, 0.26, 0.18, 0.12, 0.09])


@njit(inline="always", **_F)
def _vn(x, y, z, s):
    """Three independent value-noise channels, -1..1."""
    i = int(math.floor(x)); j = int(math.floor(y)); k = int(math.floor(z)); u = x - i; v = y - j; w = z - k
    u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v); w = w * w * (3 - 2 * w); a = b = c = 0.0
    for p in range(2):
        for q in range(2):
            for r in range(2):
                h = ((i + p) * 73856093) ^ ((j + q) * 19349663) ^ ((k + r) * 83492791) ^ (s * 1274126177)
                h = (h ^ ((h >> 13) & 0x7FFFF)) * 1540483477 & 0xFFFFFFFF; h = (h ^ (h >> 15)) * 2246822519 & 0xFFFFFFFF; h ^= h >> 13
                m = (u if p else 1 - u) * (v if q else 1 - v) * (w if r else 1 - w)
                a += m * (h & 1023); b += m * ((h >> 10) & 1023); c += m * ((h >> 20) & 1023)
    return a / 511.5 - 1.0, b / 511.5 - 1.0, c / 511.5 - 1.0


def phases(t):
    """Per wavelength and phase: seconds since the middle of its life, weight, seed."""
    out = np.empty((len(WL), 2, 3))
    for i, T in enumerate(LIFE):
        w = []
        for p in range(2):
            u = t / T + 0.5 * p + 0.13 * i; k = math.floor(u); f = u - k; w.append(1 - abs(2 * f - 1)); out[i, p] = ((f - 0.5) * T, 0, 100 * i + 50 * p + (k % 40) + 1)
        n = math.hypot(*w); out[i, 0, 1] = w[0] / n; out[i, 1, 1] = w[1] / n
    return out


@njit(**_P)
def _flow(P, V, A, org, h, out):
    """Mean velocity of the snow on a coarse grid, so that neighbouring children share the same moving noise."""
    n = out.shape; acc = np.zeros((n[0], n[1], n[2], 4))
    for i in range(len(P)):
        a = int((P[i, 0] - org[0]) / h); b = int((P[i, 1] - org[1]) / h); c = int((P[i, 2] - org[2]) / h)
        if a < 0 or b < 0 or c < 0 or a >= n[0] or b >= n[1] or c >= n[2]:
            continue
        w = A[i]; acc[a, b, c, 0] += w; acc[a, b, c, 1] += w * V[i, 0]; acc[a, b, c, 2] += w * V[i, 1]; acc[a, b, c, 3] += w * V[i, 2]
    for a_ in prange(n[0]):
        a = np.int64(a_)
        for b in range(n[1]):
            for c in range(n[2]):
                s0 = 1e-12; s1 = s2 = s3 = 0.0
                for i in range(max(a - 1, 0), min(a + 2, n[0])):
                    for j in range(max(b - 1, 0), min(b + 2, n[1])):
                        for k in range(max(c - 1, 0), min(c + 2, n[2])):
                            m = 1.0 / (1 + abs(i - a) + abs(j - b) + abs(k - c)); s0 += m * acc[i, j, k, 0]; s1 += m * acc[i, j, k, 1]; s2 += m * acc[i, j, k, 2]; s3 += m * acc[i, j, k, 3]
                out[a, b, c, 0] = s1 / s0; out[a, b, c, 1] = s2 / s0; out[a, b, c, 2] = s3 / s0


@njit(inline="always", **_F)
def _push(x, y, z, FL, fo, fh, eye, ph, amp, big, lo):
    """Displacement of a point (relative to the eye) by the fine structure; wavelengths below `lo` are left out."""
    a = min(max((x - fo[0]) / fh - 0.5, 0.0), FL.shape[0] - 1.001); b = min(max((y - fo[1]) / fh - 0.5, 0.0), FL.shape[1] - 1.001); c = min(max((z - fo[2]) / fh - 0.5, 0.0), FL.shape[2] - 1.001)
    i = int(a); j = int(b); k = int(c); a -= i; b -= j; c -= k; u = v = w = 0.0
    for p in range(2):
        for q in range(2):
            for r in range(2):
                m = (a if p else 1 - a) * (b if q else 1 - b) * (c if r else 1 - c)
                u += m * FL[i + p, j + q, k + r, 0]; v += m * FL[i + p, j + q, k + r, 1]; w += m * FL[i + p, j + q, k + r, 2]
    X = x + eye[0]; Y = y + eye[1]; Z = z + eye[2]; d0 = d1 = d2 = 0.0
    for l in range(6):
        L_ = WL[l]
        if L_ < lo:
            break
        g = amp * L_ * 0.30 * (big if l == 0 else (0.35 + 0.65 * big if l == 1 else 1.0))
        for p in range(2):
            wt = ph[l, p, 1]
            if wt <= 0.0:
                continue
            s = ph[l, p, 0]; e0, e1, e2 = _vn((X - u * s) / L_ + d0 / L_, (Y - v * s) / L_ + d1 / L_, (Z - w * s) / L_ + d2 / L_, int(ph[l, p, 2]))
            d0 += g * wt * e0; d1 += g * wt * e1; d2 += g * wt * e2
    return d0, d1, d2


@njit(**_P)
def _push_all(P, K, B, FL, fo, fh, eye, ph, amp, lo):
    for i in prange(len(P)):
        a, b, c = _push(P[i, 0], P[i, 1], P[i, 2], FL, fo, fh, eye, ph, amp * K[i], B[i], lo)
        P[i, 0] += a; P[i, 1] += b; P[i, 2] += c


# --- mist: children into the pyramid -------------------------------------------------------------------------------

@njit(inline="always", **_F)
def _quiet(still, x, y, z):
    """Share by which the exposure of a piece at this place (relative to the eye) is shortened."""
    return still * math.exp(-(x * x + y * y + z * z) / 1.1) if still > 0.0 else 0.0


@njit(**_P)
def _counts(P, S, cam, mult, fpx, ymin):
    n = len(P); o = np.zeros(n, np.int32)
    for i in prange(n):
        x, y, z = P[i, 0], P[i, 1], P[i, 2]
        cy = x * cam[0, 1] + y * cam[1, 1] + z * cam[2, 1]
        d = math.sqrt(x * x + y * y + z * z)
        if cy < ymin * d - 0.25:
            continue
        s = S[i] * fpx / max(d, 0.12)
        o[i] = int(min(max(mult * 0.42 * s * s, 3.0), 800.0) + 0.5)
    return o


@njit(**_P)
def _children(P, V, S, A, ID, AMP, BIG, LONG, cnt, off, R0, dR, dE, sh, still, rt, kt, om, W, H, aper, focus, near, gt, FL, fo, fh, eye, ph, clump, lv, cx, cy, cs, cw):
    """Fill the child arrays: level (255 = not visible), cell position, slice position, optical depth. Near the lens a parent is not an even
    ball but 7 puffs of 6 smaller ones (and very near 6 smaller ones again), of very unequal weight and always the same for the same parent,
    so the structure moves with the snow."""
    n = len(P); fp = W / 3.0
    for i in prange(n):
        N_ = cnt[i]
        if N_ == 0:
            continue
        h0 = _hash(ID[i], 17); st = h0 & 8191; fl = _hash(ID[i], 91)
        sx = 1.0 if fl & 1 else -1.0; sy = 1.0 if fl & 2 else -1.0; sz = 1.0 if fl & 4 else -1.0
        s = S[i]; a = A[i] / N_; amp = AMP[i]
        cb = s * fp / math.sqrt(P[i, 0] ** 2 + P[i, 1] ** 2 + P[i, 2] ** 2) * 1920 / W; cl = min(max((cb - 4.0) / 6.0, 0.0), 1.0) * clump; cb = min(max((cb - 16.0) / 24.0, 0.0), 1.0) * clump; z2 = 0.70 - 0.20 * cb; sc = s * (1.15 - 0.45 * cl) / N_ ** 0.33333
        v0 = 1.0 / (math.sqrt(V[i, 0] ** 2 + V[i, 1] ** 2 + V[i, 2] ** 2) + 0.2); v1 = V[i, 1] * v0; v2 = V[i, 2] * v0; v0 *= V[i, 0]
        lo = max(1.6 * sc, 4.0 * math.sqrt(P[i, 0] ** 2 + P[i, 1] ** 2 + P[i, 2] ** 2) / fp); sq = _quiet(still, P[i, 0], P[i, 1], P[i, 2]); le = 0.6 * (1.0 - min(1.5 * sq, 1.0)); sq = 1.0 - sq
        for k in range(N_):
            e = off[i] + k; q = (st + k) & 8191
            u = (_hash(ID[i], 1000 + k) * 2.3283064365386963e-10 - 0.5) * sq; t = u * sh
            g0 = sx * gt[q, 0]; g1 = sy * gt[q, 1]; g2 = sz * gt[q, 2]; wk = 1.0
            if cl > 0.0:
                ha = _hash(ID[i], 7001 + k % 7); hb = _hash(ID[i], 7101 + k % 42); q0 = ha & 8191; q1 = hb & 8191
                a0 = gt[q0, 0]; a1 = gt[q0, 1]; a2 = gt[q0, 2]; f = le * (a0 * v0 + a1 * v1 + a2 * v2); a0 += f * v0; a1 += f * v1; a2 += f * v2
                f = 0.85 * cl + 0.08 * cb
                g0 += cl * (0.74 * a0 + 0.36 * gt[q1, 0]) - f * g0; g1 += cl * (0.74 * a1 + 0.36 * gt[q1, 1]) - f * g1; g2 += cl * (0.74 * a2 + 0.36 * gt[q1, 2]) - f * g2
                wk = math.exp(cl * (0.80 * gt[(ha >> 13) & 8191, 0] + z2 * gt[(hb >> 13) & 8191, 0]) - 0.5 * (0.64 + z2 * z2) * cl * cl)
                if cb > 0.0:
                    ha = _hash(ID[i], 7201 + k % 252); q0 = ha & 8191; g0 += cb * 0.20 * gt[q0, 0]; g1 += cb * 0.20 * gt[q0, 1]; g2 += cb * 0.20 * gt[q0, 2]
                    wk *= math.exp(cb * 0.60 * gt[(ha >> 13) & 8191, 0] - 0.18 * cb * cb)
            x = P[i, 0] + g0 * s; y = P[i, 1] + g1 * s; z = P[i, 2] + g2 * s
            if LONG[i] > 0.0:                                                 # drawn out along the way it moves
                g = gt[(q * 5 + 1733) & 8191, 0] * LONG[i]; x += V[i, 0] * g; y += V[i, 1] * g; z += V[i, 2] * g
            if amp > 0.0:
                e0, e1, e2 = _push(x, y, z, FL, fo, fh, eye, ph, amp, BIG[i], lo)
                x += e0; y += e1; z += e2
            x += V[i, 0] * t - u * dE[0]; y += V[i, 1] * t - u * dE[1]; z += V[i, 2] * t - u * dE[2]
            c0 = x * (R0[0, 0] + u * dR[0, 0]) + y * (R0[1, 0] + u * dR[1, 0]) + z * (R0[2, 0] + u * dR[2, 0])
            c1 = x * (R0[0, 1] + u * dR[0, 1]) + y * (R0[1, 1] + u * dR[1, 1]) + z * (R0[2, 1] + u * dR[2, 1])
            c2 = x * (R0[0, 2] + u * dR[0, 2]) + y * (R0[1, 2] + u * dR[1, 2]) + z * (R0[2, 2] + u * dR[2, 2])
            ok, px, py, d, ti = project(c0, c1, c2, rt, kt, W, H)
            lv[e] = 255
            if not ok or d < near * 0.75 or d > 59.0:
                continue
            f = min(max((d - near * 0.75) / (near * 0.75), 0.0), 1.0)
            w0 = om[int(ti)]
            ps = 1.0 / math.sqrt(w0)
            blur = aper * abs(1.0 / d - 1.0 / focus) * fp * 0.25
            sp = math.sqrt((sc * ps / d) ** 2 + blur * blur)
            l = math.log2(max(2.0 * sp, 0.5)) + _hash(ID[i], 5000 + k) * 2.3283064365386963e-10
            j = min(max(int(l), 1), 5)
            c = float(1 << j)
            if px < -1.5 * c or py < -1.5 * c or px > W + 1.5 * c or py > H + 1.5 * c:
                continue
            lv[e] = j; cx[e] = px / c; cy[e] = py / c
            cs[e] = math.log(d / DMIN) / LR - 0.5
            cw[e] = a * wk * f * f * (3 - 2 * f) / (d * d * w0 * c * c)


@njit(**_P)
def _sort(lv, cy, keys0, nkey, band):
    """Stable parallel counting sort of children by (level, row band). Fixed chunks keep it independent of threads."""
    n = len(lv); nc = 64; h = np.zeros((nc, nkey + 1), np.int64); sz = n // nc + 1
    for c in prange(nc):
        for e in range(c * sz, min((c + 1) * sz, n)):
            if lv[e] != 255:
                h[c, keys0[lv[e]] + int(cy[e] + 2.0) // band] += 1
    pos = np.zeros((nc, nkey + 1), np.int64); start = np.zeros(nkey + 1, np.int64); s = 0
    for k in range(nkey):
        start[k] = s
        for c in range(nc):
            pos[c, k] = s; s += h[c, k]
    start[nkey] = s
    o = np.empty(s, np.int32)
    for c in prange(nc):
        for e in range(c * sz, min((c + 1) * sz, n)):
            if lv[e] != 255:
                k = keys0[lv[e]] + int(cy[e] + 2.0) // band
                o[pos[c, k]] = e; pos[c, k] += 1
    return o, start


@njit(**_P)
def _splat(T, o, k0, k1, start, cx, cy, cs, cw):
    """Quadratic B-spline in the picture, linear between depth slices."""
    ny, nx, nd = T.shape
    for col in range(2):
        for h in prange((k1 - k0 + 1) // 2):
            b = k0 + 2 * np.int64(h) + col
            if b >= k1:
                continue
            for q in range(start[b], start[b + 1]):
                e = o[q]
                x = cx[e]; y = cy[e]; s = cs[e]
                ix = int(math.floor(x)); iy = int(math.floor(y)); k = int(math.floor(s)); fs = s - k
                if k < 0:
                    k = 0; fs = 0.0
                if k >= nd - 1:
                    continue
                fx = x - ix - 0.5; fy = y - iy - 0.5
                wx = (0.5 * (0.5 - fx) ** 2, 0.75 - fx * fx, 0.5 * (0.5 + fx) ** 2)
                wy = (0.5 * (0.5 - fy) ** 2, 0.75 - fy * fy, 0.5 * (0.5 + fy) ** 2)
                w = cw[e]
                for a in range(3):
                    r = iy - 1 + a
                    if r < 0 or r >= ny:
                        continue
                    for c in range(3):
                        g = ix - 1 + c
                        if g < 0 or g >= nx:
                            continue
                        v = w * wy[a] * wx[c]
                        T[r, g, k] += v * (1 - fs); T[r, g, k + 1] += v * fs


@njit(**_P)
def _up_add(c, f):
    """Add the coarser level to the finer one (bilinear, cell centres)."""
    ny, nx, nd = f.shape; my, mx, _ = c.shape
    for y_ in prange(ny):
        y = np.int64(y_)
        J = y >> 1; J2 = min(max(J + (1 if y & 1 else -1), 0), my - 1); J = min(J, my - 1)
        for x in range(nx):
            I = x >> 1; I2 = min(max(I + (1 if x & 1 else -1), 0), mx - 1); I = min(I, mx - 1)
            for k in range(nd):
                f[y, x, k] += 0.5625 * c[J, I, k] + 0.1875 * (c[J2, I, k] + c[J, I2, k]) + 0.0625 * c[J2, I2, k]


@njit(**_P)
def _mask(T1, m, tot):
    """Where light has to be known: every 4 px cell and slice with snow in it or next to it."""
    ny, nx, nd = m.shape
    for y_ in prange(ny):
        y = np.int64(y_)
        for x in range(nx):
            s = 0.0
            for k in range(nd):
                v = 0.0
                for a in range(2 * y, min(2 * y + 2, T1.shape[0])):
                    for b in range(2 * x, min(2 * x + 2, T1.shape[1])):
                        v += 0.25 * T1[a, b, k]
                m[y, x, k] = 1 if v > 2e-5 else 0
                s += v
            tot[y, x] = s


@njit(**_F)
def _shaded(v):
    """0 = open sun, 1 = in the shade of trees; at the soft edge of the shadow, where less than half of the sun is left, too."""
    return min(max(2.0 * (1.0 - v), 0.0), 1.0)


@njit(**_F)
def _glow(q, most, shade):
    """Factor on the light of dust that is q times as bright as light from all sides would make it: in the shade it ends at 1 + most."""
    if q <= 1.0 or shade <= 0.0:
        return 1.0
    p = (1.0 + (q - 1.0) / (1.0 + (q - 1.0) / most)) / q
    return 1.0 + shade * (p - 1.0)


@njit(**_P)
def _shade(m, tot, St, R0, th, W, H, sT, box, res, resw, su, sv, sw, sun, E, Jg, Gg, vis, org, h, glow):
    """Source radiance at the lattice points (4 px cells x depth slices)."""
    ny, nx, nd = m.shape
    iv = 1.0 / (4 * math.pi)
    for y_ in prange(ny):
        y = np.int64(y_)
        for x in range(nx):
            if tot[y, x] <= 0.0 and not _near(tot, y, x):
                continue
            px = 4.0 * (x + 0.5) - 0.5 * W; py = 0.5 * H - 4.0 * (y + 0.5)
            r = math.sqrt(px * px + py * py) + 1e-9; q = r / len(th) * 0 + r
            i = min(int(q), len(th) - 2); t = th[i] + (q - i) * (th[i + 1] - th[i])
            s = math.sin(t); c0 = s * px / r; c1 = math.cos(t); c2 = s * py / r
            d0 = R0[0, 0] * c0 + R0[0, 1] * c1 + R0[0, 2] * c2; d1 = R0[1, 0] * c0 + R0[1, 1] * c1 + R0[1, 2] * c2; d2 = R0[2, 0] * c0 + R0[2, 1] * c1 + R0[2, 2] * c2
            mu = d0 * sun[0] + d1 * sun[1] + d2 * sun[2]
            for k in range(nd):
                on = False
                for a in range(max(y - 1, 0), min(y + 2, ny)):
                    for b in range(max(x - 1, 0), min(x + 2, nx)):
                        if m[a, b, k]:
                            on = True
                if not on:
                    continue
                d = DMIN * math.exp((k + 1.0) * LR)
                X, Y, Z = d * d0, d * d1, d * d2
                tau = L.sun_tau(sT, box, res, resw, X * su[0] + Y * su[1] + Z * su[2], X * sv[0] + Y * sv[1] + Z * sv[2], X * sw[0] + Y * sw[1] + Z * sw[2])
                gx = (X - org[0]) / h - 0.5; gy = (Y - org[1]) / h - 0.5; gz = (Z - org[2]) / h - 0.5
                v, j0, j1, j2, f0, f1, f2 = _grid(Jg, Gg, vis, gx, gy, gz, d0, d1, d2)
                b = L.beam_source(tau, mu) * v
                g3 = 3.0 * L.G_EFF
                St[y, x, k, 3] = b * E[1] / (b * E[1] + iv * j1 + 1e-9); St[y, x, k, 4] = _shaded(v)
                e = iv * _glow((j1 - g3 * f1) / max(j1, 1e-9), glow, _shaded(v))
                St[y, x, k, 0] = b * E[0] + e * max(j0 - g3 * f0, 0.12 * j0)
                St[y, x, k, 1] = b * E[1] + e * max(j1 - g3 * f1, 0.12 * j1)
                St[y, x, k, 2] = b * E[2] + e * max(j2 - g3 * f2, 0.12 * j2)


@njit(inline="always", **_F)
def _near(tot, y, x):
    for a in range(max(y - 1, 0), min(y + 2, tot.shape[0])):
        for b in range(max(x - 1, 0), min(x + 2, tot.shape[1])):
            if tot[a, b] > 0.0:
                return True
    return False


@njit(inline="always", **_F)
def _grid(Jg, Gg, vis, x, y, z, d0, d1, d2):
    """Visibility, fluence (rgb) and flux along the view ray (rgb) at a grid position."""
    nx, ny, nz = vis.shape
    x = min(max(x, 0.0), nx - 1.001); y = min(max(y, 0.0), ny - 1.001); z = min(max(z, 0.0), nz - 1.001)
    i = int(x); j = int(y); k = int(z); fx = x - i; fy = y - j; fz = z - k
    v = j0 = j1 = j2 = f0 = f1 = f2 = 0.0
    for a in range(2):
        wa = fx if a else 1 - fx
        for b in range(2):
            wb = wa * (fy if b else 1 - fy)
            for c in range(2):
                w = wb * (fz if c else 1 - fz)
                I, J, K = i + a, j + b, k + c
                v += w * vis[I, J, K]
                j0 += w * Jg[I, J, K, 0]; j1 += w * Jg[I, J, K, 1]; j2 += w * Jg[I, J, K, 2]
                f0 += w * (Gg[I, J, K, 0, 0] * d0 + Gg[I, J, K, 1, 0] * d1 + Gg[I, J, K, 2, 0] * d2)
                f1 += w * (Gg[I, J, K, 0, 1] * d0 + Gg[I, J, K, 1, 1] * d1 + Gg[I, J, K, 2, 1] * d2)
                f2 += w * (Gg[I, J, K, 0, 2] * d0 + Gg[I, J, K, 1, 2] * d1 + Gg[I, J, K, 2, 2] * d2)
    return v, j0, j1, j2, f0, f1, f2


@njit(inline="always", **_F)
def _main(Q, y, x):
    """Distance of the surface that fills most of the pixel."""
    i = 0
    for j in range(1, 4):
        if Q[y, x, 2 * j] > Q[y, x, 2 * i]:
            i = j
    return Q[y, x, 2 * i + 1]


@njit(**_P)
def _rims(Q, snow, cd, q, R0, eye, th, size, DZ):
    """Dust that rises out of a trench hangs over its rim too, so a snow bank cannot cut the cloud with a knife edge: on snow, the depth up to
    which the cloud is seen runs smoothly over steps, within a few centimetres (size), unevenly. DZ = factor on the distance."""
    H, W, _ = Q.shape; fp = W / 3.0
    for y_ in prange(H):
        y = np.int64(y_); v = (y + 0.5) / q - 0.5; j = int(math.floor(v)); v -= j; ja = min(max(j, 0), snow.shape[0] - 1); jb = min(max(j + 1, 0), snow.shape[0] - 1)
        for x in range(W):
            u = (x + 0.5) / q - 0.5; i = int(math.floor(u)); u -= i; ia = min(max(i, 0), snow.shape[1] - 1); ib = min(max(i + 1, 0), snow.shape[1] - 1)
            share = (1 - v) * ((1 - u) * snow[ja, ia] + u * snow[ja, ib]) + v * ((1 - u) * snow[jb, ia] + u * snow[jb, ib])
            if share < 0.01:
                continue
            d = _main(Q, y, x)
            if d < 0.95 or d < 0.8 * min(min(cd[ja, ia], cd[ja, ib]), min(cd[jb, ia], cd[jb, ib])):         # his arm or a trunk in front of the snow
                continue
            px = x + 0.5 - 0.5 * W; py = 0.5 * H - y - 0.5; r = math.sqrt(px * px + py * py) + 1e-9; a = min(int(r), len(th) - 2)
            t = th[a] + (r - a) * (th[a + 1] - th[a]); s = math.sin(t) / r; c0 = s * px; c1 = math.cos(t); c2 = s * py
            e = _vn((eye[0] + d * (R0[0, 0] * c0 + R0[0, 1] * c1 + R0[0, 2] * c2)) / 0.11, (eye[1] + d * (R0[1, 0] * c0 + R0[1, 1] * c1 + R0[1, 2] * c2)) / 0.11, (eye[2] + d * (R0[2, 0] * c0 + R0[2, 1] * c1 + R0[2, 2] * c2)) / 0.11, 77)
            sg = min(max(size * (1.0 + 0.8 * e[0]) * fp / d, 1.5 * W / 1920), 0.010 * W); ws = 1.0; wf = 0.0
            for n in range(36):
                r = 2.3 * math.sqrt((n + 0.5) / 36.0); a = 2.399963 * n; g = math.exp(-0.5 * r * r); f = _main(Q, min(max(int(y + 0.5 + sg * r * math.sin(a)), 0), H - 1), min(max(int(x + 0.5 + sg * r * math.cos(a)), 0), W - 1))
                if f > 0.80 * d:
                    ws += g; wf += g * math.log(min(f, 6.0 * d) / d)
            DZ[y, x] = math.exp(share * wf / ws)


@njit(**_P)
def _coarse(T, q, B):
    """Mean over q x q cells."""
    ny, nx, nd = T.shape
    for y_ in prange(B.shape[0]):
        y = np.int64(y_)
        for x in range(B.shape[1]):
            n = 0
            for a in range(y * q, min(y * q + q, ny)):
                for b in range(x * q, min(x * q + q, nx)):
                    n += 1
                    for k in range(nd):
                        B[y, x, k] += T[a, b, k]
            for k in range(nd):
                B[y, x, k] /= max(n, 1)


@njit(inline="always", **_F)
def _read(T, y, x, k):
    """Value between the cells (cell centres at .5), 0 outside in depth."""
    ny, nx, nd = T.shape; y = min(max(y - 0.5, 0.0), ny - 1.001); x = min(max(x - 0.5, 0.0), nx - 1.001)
    if k < 0.0 or k >= nd - 1.0:
        return 0.0
    j = int(y); i = int(x); l = int(k); y -= j; x -= i; k -= l
    return (1 - k) * ((1 - y) * ((1 - x) * T[j, i, l] + x * T[j, i + 1, l]) + y * ((1 - x) * T[j + 1, i, l] + x * T[j + 1, i + 1, l])) + k * ((1 - y) * ((1 - x) * T[j, i, l + 1] + x * T[j, i + 1, l + 1]) + y * ((1 - x) * T[j + 1, i, l + 1] + x * T[j + 1, i + 1, l + 1]))


@njit(inline="always", **_F)
def _facing(c):
    """0 towards the sun or across it, 1 with the sun behind the camera; c = cosine between the view ray and the sun."""
    a = min(max((0.20 - c) / 0.80, 0.0), 1.0)
    return a * a * (3.0 - 2.0 * a)


@njit(inline="always", **_F)
def _soften(f, relief, front, a):
    """Strength of the relief; with the sun behind (a = 1) it is stronger, but levels off instead of making dark holes."""
    g = f * front
    return f * relief * (1.0 - a) + a * g / (1.0 + 2.4 * abs(g))


@njit(**_P)
def _integrate(T1, B, nb, St, Q, rgb, alpha, TL, DZ, strip, relief, front, R0, th, sun, most, dark, soft):
    """Front-to-back integration of 2 px columns, then every pixel reads its own depths from its four columns.
    TL: how much light from each of the pixel's surfaces gets through the mist in front of it.
    relief: the light grid is about 10 cm coarse. Inside that, every visible bit of snow looks 10 cm towards its light (sun, or the sky in the
    shade) and is darker or brighter by the snow it finds there, compared with the mean density B of the surroundings: lit and shaded sides."""
    H, W, _ = Q.shape; ny, nx, nd = T1.shape; my, mx = St.shape[0], St.shape[1]; fp = W / 3.0
    ns = (ny + strip - 1) // strip
    sc0 = R0[0, 0] * sun[0] + R0[1, 0] * sun[1] + R0[2, 0] * sun[2]; sc1 = R0[0, 1] * sun[0] + R0[1, 1] * sun[1] + R0[2, 1] * sun[2]; sc2 = R0[0, 2] * sun[0] + R0[1, 2] * sun[1] + R0[2, 2] * sun[2]
    for s_ in prange(ns):
        s = np.int64(s_)
        y0 = s * strip; y1 = min(y0 + strip, ny); a0 = max(y0 - 1, 0); a1 = min(y1 + 1, ny)
        cum = np.zeros((a1 - a0, nx, nd + 1, 4), np.float32); on = np.zeros((a1 - a0, nx), np.uint8)
        for y in range(a0, a1):
            J = y >> 1; J2 = min(max(J + (1 if y & 1 else -1), 0), my - 1); J = min(J, my - 1)
            for x in range(nx):
                I = x >> 1; I2 = min(max(I + (1 if x & 1 else -1), 0), mx - 1); I = min(I, mx - 1)
                t = 0.0
                for k in range(nd):
                    t += T1[y, x, k]
                c = cum[y - a0, x]
                c[0, 0] = 1.0
                if t < 1e-5:
                    for k in range(nd):
                        c[k + 1, 0] = 1.0
                    continue
                on[y - a0, x] = 1
                su = sun[2]; fr = 0.0; s0 = s1 = s2 = u0 = u1 = u2 = 0.0
                if relief > 0:                    # how a step of 1 m towards the sun, and one upwards, moves a point at 1 m distance: cells right, cells down, away
                    px = 2.0 * (x + 0.5) - 0.5 * W; py = 0.5 * H - 2.0 * (y + 0.5); q = math.sqrt(px * px + py * py) + 1e-6; i = min(int(q), len(th) - 2); e = th[i] + (q - i) * (th[i + 1] - th[i])
                    ex = px / q; ey = py / q; sn = math.sin(e); cn = math.cos(e); p0 = 0.5 / (th[i + 1] - th[i]); p1 = 0.5 * q / max(sn, 1e-6)
                    m0 = (sc0 * ex + sc2 * ey) * cn - sc1 * sn; m1 = sc2 * ex - sc0 * ey; s0 = m0 * p0 * ex - m1 * p1 * ey; s1 = -(m0 * p0 * ey + m1 * p1 * ex); s2 = (sc0 * ex + sc2 * ey) * sn + sc1 * cn
                    m0 = (R0[2, 0] * ex + R0[2, 2] * ey) * cn - R0[2, 1] * sn; m1 = R0[2, 2] * ex - R0[2, 0] * ey; u0 = m0 * p0 * ex - m1 * p1 * ey; u1 = -(m0 * p0 * ey + m1 * p1 * ex); u2 = (R0[2, 0] * ex + R0[2, 2] * ey) * sn + R0[2, 1] * cn
                    fr = _facing(s2)
                T = 1.0; r = g = b = 0.0
                for k in range(nd):
                    q = T1[y, x, k]
                    if q > 1e-7:
                        e = 1.0 - math.exp(-q); w = T * e
                        if relief > 0 and w > 0.003:
                            d = DMIN * math.exp((k + 0.5) * LR); sf = St[J, I, k, 3]; f = 1.0 / math.sqrt(sf * sf + (1 - sf) ** 2 + 2 * sf * (1 - sf) * su + 1e-6)
                            m0 = f * (sf * s0 + (1 - sf) * u0) / d; m1 = f * (sf * s1 + (1 - sf) * u1) / d; m2 = f * (sf * s2 + (1 - sf) * u2) / (d * LR)
                            h = max(0.009, 2.6 * d / fp); f = p = 0.0; ds = h
                            for j in range(5):
                                m = (_read(T1, y + 0.5 + m1 * ds, x + 0.5 + m0 * ds, k + m2 * ds)) - _read(B, (y + 0.5 + m1 * ds) / nb, (x + 0.5 + m0 * ds) / nb, k + m2 * ds)
                                f += m * 0.55 * ds; ds *= 1.6
                            tsh = St[J, I, k, 4]; f = _soften(f / (d * LR), relief, front, fr * (1.0 - tsh)); w *= min(max(math.exp(-f * (1.0 + tsh * (soft - 1.0))), 0.45 + tsh * (dark - 0.45)), 1.9 + tsh * (most - 1.9))
                        r += w * (0.5625 * St[J, I, k, 0] + 0.1875 * (St[J2, I, k, 0] + St[J, I2, k, 0]) + 0.0625 * St[J2, I2, k, 0])
                        g += w * (0.5625 * St[J, I, k, 1] + 0.1875 * (St[J2, I, k, 1] + St[J, I2, k, 1]) + 0.0625 * St[J2, I2, k, 1])
                        b += w * (0.5625 * St[J, I, k, 2] + 0.1875 * (St[J2, I, k, 2] + St[J, I2, k, 2]) + 0.0625 * St[J2, I2, k, 2])
                        T *= 1.0 - e
                    c[k + 1, 0] = T; c[k + 1, 1] = r; c[k + 1, 2] = g; c[k + 1, 3] = b
        for Y in range(2 * y0, min(2 * y1, H)):
            v = (Y + 0.5) * 0.5 - 0.5; j = int(math.floor(v)); fv = v - j; ja = min(max(j, a0), a1 - 1) - a0; jb = min(max(j + 1, a0), a1 - 1) - a0
            for X in range(W):
                u = (X + 0.5) * 0.5 - 0.5; i = int(math.floor(u)); fu = u - i; ia = max(i, 0); ib = min(i + 1, nx - 1)
                if not (on[ja, ia] or on[ja, ib] or on[jb, ia] or on[jb, ib]):
                    continue
                w = ((1 - fv) * (1 - fu), (1 - fv) * fu, fv * (1 - fu), fv * fu)
                o0 = o1 = o2 = o3 = 0.0
                for sf in range(4):
                    ws = Q[Y, X, 2 * sf]
                    if ws <= 0.0:
                        continue
                    # A thin layer that lies on the ground shares a slice with the surface under it. Reading one slice further
                    # counts all of it (nothing hides below the snow); cutting the slice instead draws terraces.
                    ds = Q[Y, X, 2 * sf + 1] * DZ[Y, X]; z = math.log(max(ds, DMIN * 1.0001) / DMIN) / LR + min(max((ds - 0.9) / 0.9, 0.0), 1.0)
                    z = min(z, nd - 0.001); k = int(z); fz = z - k; tl = 0.0
                    for q in range(4):
                        c = cum[ja if q < 2 else jb, ib if q & 1 else ia]; wq = ws * w[q]; tl += w[q] * (c[k, 0] + fz * (c[k + 1, 0] - c[k, 0]))
                        o1 += wq * (c[k, 1] + fz * (c[k + 1, 1] - c[k, 1]))
                        o2 += wq * (c[k, 2] + fz * (c[k + 1, 2] - c[k, 2])); o3 += wq * (c[k, 3] + fz * (c[k + 1, 3] - c[k, 3]))
                    TL[Y, X, sf] = tl; o0 += ws * tl
                alpha[Y, X] = 1.0 - o0; rgb[Y, X, 0] = o1; rgb[Y, X, 1] = o2; rgb[Y, X, 2] = o3


@njit(**_P)
def _columns(T1, St, cum):
    """The same integral on 4 px cells, kept in memory for the grains."""
    ny, nx, nd = St.shape[0], St.shape[1], St.shape[2]
    for y_ in prange(ny):
        y = np.int64(y_)
        for x in range(nx):
            T = 1.0; r = g = b = 0.0; c = cum[y, x]
            c[0, 0] = 1.0; c[0, 1] = 0.0; c[0, 2] = 0.0; c[0, 3] = 0.0
            for k in range(nd):
                q = 0.0
                for a in range(2 * y, min(2 * y + 2, T1.shape[0])):
                    for e in range(2 * x, min(2 * x + 2, T1.shape[1])):
                        q += 0.25 * T1[a, e, k]
                if q > 1e-7:
                    e_ = 1.0 - math.exp(-q); w = T * e_
                    r += w * St[y, x, k, 0]; g += w * St[y, x, k, 1]; b += w * St[y, x, k, 2]; T *= 1.0 - e_
                c[k + 1, 0] = T; c[k + 1, 1] = r; c[k + 1, 2] = g; c[k + 1, 3] = b


# --- grains, crumbs ----------------------------------------------------------------------------------------------------

@njit(**_F)
def _tinted(j0, j1, j2, b0, b1, b2, f):
    """In the shade of trees a clod has the hue of the cloud (b) it is seen against, only darker or brighter."""
    y = 0.25 * b0 + 0.65 * b1 + 0.10 * b2
    if f <= 0.0 or y < 0.05 or min(b0, b1, b2) <= 0.0:
        return j0, j1, j2
    y = (0.25 * j0 + 0.65 * j1 + 0.10 * j2) / y
    return j0 + f * (y * b0 - j0), j1 + f * (y * b1 - j1), j2 + f * (y * b2 - j2)


@njit(**_F)
def _relief(T1, B, nb, x, y, z, R0, rt, kt, W, H, relief):
    """What _integrate does for the dust, for one clod in the shade: light from above, less or more by the dust it finds there."""
    d0 = math.sqrt(x * x + y * y + z * z); ds = max(0.009, 2.6 * d0 / (W / 3.0)); f = 0.0
    for j in range(5):
        zz = z + ds; g, px, py, d, ti = project(x * R0[0, 0] + y * R0[1, 0] + zz * R0[2, 0], x * R0[0, 1] + y * R0[1, 1] + zz * R0[2, 1], x * R0[0, 2] + y * R0[1, 2] + zz * R0[2, 2], rt, kt, W, H)
        if g and px > 0 and py > 0 and px < W and py < H:
            k = math.log(max(d, DMIN) / DMIN) / LR - 0.5; f += (_read(T1, 0.5 * py, 0.5 * px, k) - _read(B, 0.5 * py / nb, 0.5 * px / nb, k)) * 0.55 * ds
        ds *= 1.6
    return math.exp(-f * relief / (d0 * LR))


@njit(**_P)
def _grain_list(P, V, R, ID, AGE, LIT, AIR, FADE, amb_, dir_, K, own, spread, R0, dR, dE, sh, still, rt, kt, om, W, H, aper, focus, gt, cum, haze,
                sT, box, res, resw, su, sv, sw, sun, E, Jg, Gg, vis, org, h, frame, gl, out, ok, T1, B, nb, relief, most, dark, soft, face, left):
    """Screen-space description of every drawn grain: x0 y0 x1 y1 depth radius blur, r g b as a whole, glint, seed, and for the
    bigger ones sunlight (3), sky light (3), light of the mist in front (3), share that shines through, and where the sun
    stands seen from the grain (right, down, towards the lens; the lens is so wide that this changes across the picture)."""
    n = len(P); fp = W / 3.0; iv = 1.0 / (4 * math.pi); my, mx = cum.shape[0], cum.shape[1]; nd = cum.shape[2] - 1
    for i in prange(n):
        st = _hash(ID[i], 23) & 8191; fl = _hash(ID[i], 57)
        s0 = 1.0 if fl & 1 else -1.0; s1 = 1.0 if fl & 2 else -1.0; s2 = 1.0 if fl & 4 else -1.0; sq = 0.5 * (1.0 - _quiet(still, P[i, 0], P[i, 1], P[i, 2]))
        for k in range(K):
            e = i * K + k; ok[e] = 0
            if K > 1:
                q = (st + k) & 8191; sp = spread[i]; s = (0.010 if sp < 0.1 else 0.030) + sp * AGE[i]
                gx, gy, gz = s0 * gt[q, 0], s1 * gt[q, 1], s2 * gt[q, 2]
                if sp < 0.1:
                    gz *= 4.0                         # in calm air big grains run ahead of small ones: strings, not balls
                x, y, z = P[i, 0] + gx * s, P[i, 1] + gy * s, P[i, 2] + gz * s
                vx, vy, vz = V[i, 0] + gx * sp, V[i, 1] + gy * sp, V[i, 2] + gz * sp
                u = _hash(ID[i], 300 + k) * 2.3283064365386963e-10; r = R[i] * (0.20 + 1.30 * u * u * u)
            else:
                x, y, z = P[i, 0], P[i, 1], P[i, 2]; vx, vy, vz = V[i, 0], V[i, 1], V[i, 2]; r = R[i]
            # both ends of the shutter
            bad = False; pt = (0.0, 0.0, 0.0, 0.0); d = 1.0; ti = 0.0
            a0 = a1 = a2 = a3 = 0.0; c0 = 0.0; c1 = 0.0; c2 = 0.0
            for m in range(2):
                f = -sq if m == 0 else sq; t = f * sh
                X = x + vx * t - f * dE[0]; Y = y + vy * t - f * dE[1]; Z = z + vz * t - f * dE[2]
                c0 = X * (R0[0, 0] + f * dR[0, 0]) + Y * (R0[1, 0] + f * dR[1, 0]) + Z * (R0[2, 0] + f * dR[2, 0])
                c1 = X * (R0[0, 1] + f * dR[0, 1]) + Y * (R0[1, 1] + f * dR[1, 1]) + Z * (R0[2, 1] + f * dR[2, 1])
                c2 = X * (R0[0, 2] + f * dR[0, 2]) + Y * (R0[1, 2] + f * dR[1, 2]) + Z * (R0[2, 2] + f * dR[2, 2])
                g, px, py, d, ti = project(c0, c1, c2, rt, kt, W, H)
                if not g or d < 0.07:
                    bad = True
                    break
                if m == 0:
                    a0, a1 = px, py
                else:
                    a2, a3 = px, py
            if bad:
                continue
            d = math.sqrt(x * x + y * y + z * z) + 1e-9
            if d > 45.0:
                continue
            ps = 1.0 / math.sqrt(om[int(ti)]); rp = r * ps / d; bl = 0.5 * aper * abs(1.0 / d - 1.0 / focus) * fp
            m = rp + bl + 2.0
            if max(a0, a2) < -m or min(a0, a2) > W + m or max(a1, a3) < -m or min(a1, a3) > H + m:
                continue
            # the sun as the grain shows it: turned from the camera's axes to those of this line of sight
            w0 = 1.0 / math.sqrt(c0 * c0 + c1 * c1 + c2 * c2); v0 = c0 * w0; v1 = c1 * w0; v2 = c2 * w0; rx = math.sqrt(v0 * v0 + v2 * v2) + 1e-6; e0 = v0 / rx; e1 = v2 / rx
            S0 = R0[0, 0] * sun[0] + R0[1, 0] * sun[1] + R0[2, 0] * sun[2]; S1 = R0[0, 1] * sun[0] + R0[1, 1] * sun[1] + R0[2, 1] * sun[2]
            S2 = R0[0, 2] * sun[0] + R0[1, 2] * sun[1] + R0[2, 2] * sun[2]
            sr = (S0 * e0 + S2 * e1) * v1 - S1 * rx; st_ = S2 * e0 - S0 * e1
            out[e, 22] = sr * e0 - st_ * e1; out[e, 23] = -(sr * e1 + st_ * e0); out[e, 24] = -(S0 * v0 + S1 * v1 + S2 * v2)
            out[e, 25] = 0.0; out[e, 26] = 0.0; out[e, 27] = 0.0; out[e, 28] = FADE[i]
            if K == 1:                                # from where the sky light and the light of cloud and snow comes: 1 + a.n on a face with normal n
                U0 = (x - org[0]) / h - 0.5; U1 = (y - org[1]) / h - 0.5; U2 = (z - org[2]) / h - 0.5
                v_s, _, w0, _, _, g0, _ = _grid(Jg, Gg, vis, U0, U1, U2, 1.0, 0.0, 0.0); g1 = _grid(Jg, Gg, vis, U0, U1, U2, 0.0, 1.0, 0.0)[5]; g2 = _grid(Jg, Gg, vis, U0, U1, U2, 0.0, 0.0, 1.0)[5]
                w = -2.0 / max(w0, 1e-6) * (1.0 - AIR[i]); g0 = g0 * w + AIR[i] * dir_[0]; g1 = g1 * w + AIR[i] * dir_[1]; g2 = g2 * w + AIR[i] * dir_[2]; w = 0.75 / max(math.sqrt(g0 * g0 + g1 * g1 + g2 * g2), 0.75) * dir_[3]
                if own:
                    w *= 1.0 - 1.4 * min(1.0 / (1.0 + 250.0 * r), 0.5)          # loose snow: light from behind comes through, the more the smaller the clod
                g0 *= w; g1 *= w; g2 *= w
                if own:
                    g2 += face * _shaded(v_s)                 # in the shade of trees most light comes from above
                S0 = R0[0, 0] * g0 + R0[1, 0] * g1 + R0[2, 0] * g2; S1 = R0[0, 1] * g0 + R0[1, 1] * g1 + R0[2, 1] * g2; S2 = R0[0, 2] * g0 + R0[1, 2] * g1 + R0[2, 2] * g2
                sr = (S0 * e0 + S2 * e1) * v1 - S1 * rx; st_ = S2 * e0 - S0 * e1
                out[e, 25] = sr * e0 - st_ * e1; out[e, 26] = -(sr * e1 + st_ * e0); out[e, 27] = -(S0 * v0 + S1 * v1 + S2 * v2)
            # the mist between the lens and the grain
            fx = min(max(0.5 * (a0 + a2) * 0.25 - 0.5, 0.0), mx - 1.001); fy = min(max(0.5 * (a1 + a3) * 0.25 - 0.5, 0.0), my - 1.001)
            zz = min(max(math.log(max(d, DMIN) / DMIN) / LR, 0.0), nd - 0.001); kz = int(zz); fz = zz - kz
            ix = int(fx); iy = int(fy); fx -= ix; fy -= iy
            q0 = q1 = q2 = q3 = 0.0; k0 = k1 = k2 = k3 = 0.0
            for a in range(2):
                for b in range(2):
                    w = (fy if a else 1 - fy) * (fx if b else 1 - fx); k0 += w * cum[iy + a, ix + b, nd, 1]; k1 += w * cum[iy + a, ix + b, nd, 2]; k2 += w * cum[iy + a, ix + b, nd, 3]; k3 += w * cum[iy + a, ix + b, nd, 0]
                    q0 += w * (cum[iy + a, ix + b, kz, 0] * (1 - fz) + cum[iy + a, ix + b, kz + 1, 0] * fz)
                    q1 += w * (cum[iy + a, ix + b, kz, 1] * (1 - fz) + cum[iy + a, ix + b, kz + 1, 1] * fz)
                    q2 += w * (cum[iy + a, ix + b, kz, 2] * (1 - fz) + cum[iy + a, ix + b, kz + 1, 2] * fz)
                    q3 += w * (cum[iy + a, ix + b, kz, 3] * (1 - fz) + cum[iy + a, ix + b, kz + 1, 3] * fz)
            if q0 < 0.004:
                continue
            # light on the grain
            tau = L.sun_tau(sT, box, res, resw, x * su[0] + y * su[1] + z * su[2], x * sv[0] + y * sv[1] + z * sv[2], x * sw[0] + y * sw[1] + z * sw[2])
            _, beam = L.beam_loss(tau)
            v, j0, j1, j2, f0, f1, f2 = _grid(Jg, Gg, vis, (x - org[0]) / h - 0.5, (y - org[1]) / h - 0.5, (z - org[2]) / h - 0.5, x / d, y / d, z / d)
            lift = 1.0; v_t = v                                      # v_t = how much of the sun the trees let through here
            if own and relief > 0 and v < 0.99:                      # the same light and shade as on the dust round it
                lift = 1.0 + _shaded(v) * (min(max(_relief(T1, B, nb, x, y, z, R0, rt, kt, W, H, relief * soft), dark), most) - 1.0)
            if own and left < 1.0:                                   # sun that reaches it, and how solid the dust along this line of sight is
                w = min(max((0.60 - beam * v) / 0.45, 0.0), 1.0); f = min(max((0.90 - k3) / 0.55, 0.0), 1.0); out[e, 28] *= 1.0 - (1.0 - left) * w * w * (3 - 2 * w) * f * f * (3 - 2 * f)
            v *= LIT[i]; w = AIR[i]; h0, h1, h2 = j0, j1, j2; j0 += w * (amb_[i, 0] - j0); j1 += w * (amb_[i, 1] - j1); j2 += w * (amb_[i, 2] - j2)        # in clear air: the light of the scene around
            if own:                                                  # a clod in the cloud: the hue of the light in there, only darker or brighter
                w = (0.25 * j0 + 0.65 * j1 + 0.10 * j2) / (0.25 * h0 + 0.65 * h1 + 0.10 * h2 + 1e-9); j0 = w * h0; j1 = w * h1; j2 = w * h2
            if K == 1:                                               # scattered sunlight alone would make a dim clod brown: never warmer than a trace cooler than sunlit snow
                j0 = min(j0, 1.075 * j1); j2 = max(j2, 0.92 * j1)
            l0, l1, l2 = _tinted(j0, j1, j2, k0 - q1, k1 - q2, k2 - q3, _shaded(v_t) * min(max(1.0 - k3 / q0, 0.0), 1.0) if K == 1 else 0.0)
            mu = (x * sun[0] + y * sun[1] + z * sun[2]) / d          # 1 = looking into the sun
            al = math.acos(min(max(mu, -1.0), 1.0))                  # pi - phase angle
            ph = math.pi - al
            lam = 0.6667 * ((math.pi - ph) * math.cos(ph) + math.sin(ph)) / math.pi
            tr = math.exp(-r / 0.0032)
            thin = 0.30 + 0.75 * math.exp(-(al / 0.42) ** 2)
            rnd = _hash(ID[i], 700 + k) * 2.3283064365386963e-10
            sunw = beam * v * ((1 - tr) * 0.80 * lam + tr * thin) * L.ALB / math.pi * (0.75 + 0.5 * rnd)
            dim = 0.0; e_ = 0.0
            if K == 1 and v_t < 0.7:                                 # at the edge of a tree's shadow a dimly sunlit clod before the blue shade would look brown: it takes the hue of the light round it
                dim = 1.0 - v_t / 0.7; dim = dim * dim * (3.0 - 2.0 * dim); e_ = (0.25 * E[0] + 0.65 * E[1] + 0.10 * E[2]) / (0.25 * l0 + 0.65 * l1 + 0.10 * l2 + 1e-9)
            amb = L.ALB * iv * (0.88 + 0.24 * rnd) * max(1.0 + 0.67 * out[e, 27], 0.3) * lift
            pale = 0.8 if K == 1 else 0.0; E0 = E[0] + pale * (1.105 * E[1] - E[0]); E1 = E[1]; E2 = E[2] + pale * (0.873 * E[1] - E[2])        # half dimmed sunlight looks brown on single flakes, a camera shows them grey
            if dim > 0.0:
                E0 += dim * (e_ * l0 - E0); E1 += dim * (e_ * l1 - E1); E2 += dim * (e_ * l2 - E2)
            col0 = sunw * E0 + amb * l0; col1 = sunw * E1 + amb * l1; col2 = sunw * E2 + amb * l2
            thr = 1.0 / (1.0 + 250.0 * r) if K == 1 else 0.0         # in front of a cloud that glows against the sun a loose clod is not black: some of that light comes through it
            thb = 1.5 - 0.5 * _shaded(v_t); b0 = thr * max((k0 - q1) / q0 - thb * col0, 0.0); b1 = thr * max((k1 - q2) / q0 - thb * col1, 0.0); b2 = thr * max((k2 - q3) / q0 - thb * col2, 0.0)
            out[e, 0] = a0; out[e, 1] = a1; out[e, 2] = a2; out[e, 3] = a3; out[e, 4] = d; out[e, 5] = rp; out[e, 6] = bl
            out[e, 7] = q1 + q0 * (col0 + b0); out[e, 8] = q2 + q0 * (col1 + b1); out[e, 9] = q3 + q0 * (col2 + b2)
            # a facet that happens to mirror the sun
            g = 0.0
            if gl > 0:
                fr = _hash(ID[i] + k * 7919, 40 + int(frame * 0.5 + 0.5 * (ID[i] & 1)))
                if fr < 1.6e6 * gl:
                    p = (fr & 1023) / 1023.0
                    g = q0 * beam * v * min((2.0 + 26.0 * p ** 4) * (0.00055 * ps / d) ** 2 * (1.0 + 2.5 * math.exp(-(al / 0.5) ** 2)), 0.16)
            out[e, 10] = g; out[e, 11] = rnd
            # for pieces big enough to have a face: full sunlight and sky light apart (both dimmed by the mist in front)
            fs = q0 * beam * v * L.ALB / math.pi; fa = q0 * L.ALB * iv * lift
            out[e, 12] = fs * E0; out[e, 13] = fs * E1; out[e, 14] = fs * E2; out[e, 15] = fa * l0; out[e, 16] = fa * l1; out[e, 17] = fa * l2
            out[e, 18] = q1 + q0 * b0; out[e, 19] = q2 + q0 * b1; out[e, 20] = q3 + q0 * b2; out[e, 21] = 0.35 * tr * thin + 0.6 / (1.0 + 590.0 * r)         # what shines through: thin ice, and diffusely a small loose clod
            out[e, 29] = _shaded(v_t) if K == 1 else 0.0; out[e, 30] = q0; out[e, 31] = zz; out[e, 32] = q1; out[e, 33] = q2; out[e, 34] = q3      # in the shade of trees: what is in front of it, to be taken pixel by pixel
            ok[e] = 1


@njit(**_P)
def _clods(P, V, ID, AGE, amount, rmin, rmax, a, W, gt, big, still, cnt, st, p, v, r, i, par, fd):
    """The wealth of small clods in dense powder. Every heavy parcel of grains near the lens carries a family of them, with sizes
    N(>r) ~ r^-a and fixed places round it, stretched along the throw: strings and sheets that open while they fly. Families are
    very unequal, most parcels have none. First call (p empty): only counts."""
    n = len(P); fp = W / 3.0; px = W / 1920.0; q0 = 1.0 - (rmin / rmax) ** a; fill = len(p) > 0
    for m in prange(n):
        x, y, z = P[m, 0], P[m, 1], P[m, 2]; d = math.sqrt(x * x + y * y + z * z); e = st[m] if fill else 0; c = 0
        u = _hash(ID[m], 811) * 2.3283064365386963e-10
        if d < 0.12 or d > 9.0 or u < 0.55:
            if not fill:
                cnt[m] = 0
            continue
        u = (u - 0.55) / 0.45; k = min(int(-math.log(1.0 - 0.999 * u) / 0.45 * amount + _hash(ID[m], 812) * 2.3283064365386963e-10), 160)
        vx, vy, vz = V[m, 0], V[m, 1], V[m, 2]; w = 1.0 / (math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-3); ax, ay, az = vx * w, vy * w, vz * w; age = AGE[m]
        u = 1.0 - min(1.6 * _quiet(still, x, y, z), 1.0); s0 = 0.012; g0 = 0.075 + 0.060 * (1.0 - u); s1 = s0 + 0.028 * u; g1 = g0 + (0.34 - g0) * u
        for j in range(k):
            u = _hash(ID[m], 820 + j) * 2.3283064365386963e-10; rr = rmin * (1.0 - u * q0) ** (-1.0 / a); rp = rr * fp / d / px
            if rp < 0.45 or rp > big * 1.3:
                continue
            if fill:
                h = _hash(ID[m], 1201 + j) & 8191; gx, gy, gz = gt[h, 0], gt[h, 1], gt[h, 2]; t = gx * ax + gy * ay + gz * az; gx -= t * ax; gy -= t * ay; gz -= t * az
                f0 = s0 + g0 * age; f1 = (s1 + g1 * age) * t; p[e, 0] = x + f0 * gx + f1 * ax; p[e, 1] = y + f0 * gy + f1 * ay; p[e, 2] = z + f0 * gz + f1 * az
                v[e, 0] = vx + g0 * gx + g1 * t * ax; v[e, 1] = vy + g0 * gy + g1 * t * ay; v[e, 2] = vz + g0 * gz + g1 * t * az
                r[e] = rr; i[e] = _hash(ID[m], 2003 + j); par[e] = m
                f = min(max((rp - 0.45) / 0.35, 0.0), 1.0); g = min(max((rp / big - 0.8) / 0.5, 0.0), 1.0); fd[e] = f * f * (3 - 2 * f) * (1.0 - g * g * (3 - 2 * g))
                e += 1
            c += 1
        if not fill:
            cnt[m] = c


def _whole(p, r, W):
    """How much of a clump is still in one piece, 1..0, by its size in the picture."""
    u = np.clip((r / np.maximum(np.sqrt(np.sum(np.asarray(p, np.float64) ** 2, 1)), 0.05) * W / 3.0 / (10.0 * W / 1920) - 0.75) / 0.60, 0, 1)
    return 1.0 - u * u * (3 - 2 * u)


def _sample(g, q):
    """Nearest cell of a grid, 0 outside."""
    i = np.floor(q + 0.5).astype(np.int64); ok = np.all((i >= 0) & (i < np.array(g.shape)), 1); o = np.zeros(len(q), np.float32)
    o[ok] = g[i[ok, 0], i[ok, 1], i[ok, 2]]
    return o


@njit(**_P)
def _lit(P, sun, base, amb, Q, R0, rt, kt, L_, A_):
    """Pieces close to the snow share its light: how much direct sun reaches the surface right behind each piece, and the
    light that this surface throws back at it."""
    H, W, _ = Q.shape; n = len(P)
    for i in prange(n):
        L_[i] = 1.0; A_[i, 0] = amb[0]; A_[i, 1] = amb[1]; A_[i, 2] = amb[2]
        x, y, z = P[i, 0], P[i, 1], P[i, 2]
        g, px, py, d, _u = project(x * R0[0, 0] + y * R0[1, 0] + z * R0[2, 0], x * R0[0, 1] + y * R0[1, 1] + z * R0[2, 1], x * R0[0, 2] + y * R0[1, 2] + z * R0[2, 2], rt, kt, W, H)
        if not g or px < 0 or py < 0 or px >= W or py >= H:
            continue
        s = w = s0 = s1 = s2 = 0.0
        for b in range(max(int(py) - 2, 0), min(int(py) + 3, H)):
            for a in range(max(int(px) - 2, 0), min(int(px) + 3, W)):
                k = 0
                for l in range(1, 4):                       # the surface that fills most of the pixel
                    if Q[b, a, 2 * l] > Q[b, a, 2 * k]:
                        k = l
                gap = Q[b, a, 2 * k + 1] - d
                if Q[b, a, 2 * k] > 0.5 and gap > -0.25 and gap < 0.60:
                    m = min(max((0.60 - gap) / 0.35, 0.0), 1.0); w += m; s += m * min(sun[b, a, 1] / 6.0, 1.0)
                    s0 += m * min(base[b, a, 0], 30.0); s1 += m * min(base[b, a, 1], 30.0); s2 += m * min(base[b, a, 2], 30.0)
        if w > 0:
            f = min(w / 6.0, 1.0); L_[i] = 1.0 - f + f * s / w; f *= 1.0 - 0.5 * s / w; c = f * 4 * math.pi / w       # in the shade the snow beside it shows all of its skylight
            A_[i, 0] += c * s0 - f * amb[0]; A_[i, 1] += c * s1 - f * amb[1]; A_[i, 2] += c * s2 - f * amb[2]


@njit(**_P)
def _tiles(G, idx, W, H, ts, ntx, nty):
    """Grains per tile (a grain appears in every tile it touches)."""
    n = len(idx); nt = ntx * nty; nc = 64; sz = n // nc + 1
    h = np.zeros((nc, nt), np.int64)
    for ps in range(2):
        if ps == 1:
            pos = np.zeros((nc, nt), np.int64); st = np.zeros(nt + 1, np.int64); s = 0
            for t in range(nt):
                st[t] = s
                for c in range(nc):
                    pos[c, t] = s; s += h[c, t]
            st[nt] = s; o = np.empty(s, np.int32)
        for c in prange(nc):
            for q in range(c * sz, min((c + 1) * sz, n)):
                g = G[idx[q]]; m = g[5] * 1.75 + g[6] + 2.6
                x0 = max(int((min(g[0], g[2]) - m) / ts), 0); x1 = min(int((max(g[0], g[2]) + m) / ts), ntx - 1)
                y0 = max(int((min(g[1], g[3]) - m) / ts), 0); y1 = min(int((max(g[1], g[3]) + m) / ts), nty - 1)
                for ty in range(y0, y1 + 1):
                    for tx in range(x0, x1 + 1):
                        if ps == 0:
                            h[c, ty * ntx + tx] += 1
                        else:
                            o[pos[c, ty * ntx + tx]] = idx[q]; pos[c, ty * ntx + tx] += 1
    return o, st


@njit(inline="always", **_F)
def _seen(Q, y, x, d, s):
    """Share of the pixel in which a piece at distance d, s deep, is in front; it dives softly into a surface."""
    v = 0.0
    for i in range(4):
        w = Q[y, x, 2 * i]
        if w > 0.0:
            v += w * min(max((Q[y, x, 2 * i + 1] - d) / s + 0.5, 0.0), 1.0)
    return v


@njit(**_F)
def _before(cum, u, v, z, nd):
    """How much of what is behind depth z gets through the dust in front of it, and the share of the dust's light (r, g, b) that comes from there. u, v in 4 px cells."""
    u = min(max(u - 0.5, 0.0), cum.shape[1] - 1.001); v = min(max(v - 0.5, 0.0), cum.shape[0] - 1.001); i = int(u); j = int(v); u -= i; v -= j; k = min(int(z), nd - 1); f = z - k
    t = a0 = a1 = a2 = b0 = b1 = b2 = 0.0
    for a in range(2):
        for b in range(2):
            w = (v if a else 1 - v) * (u if b else 1 - u); p = cum[j + a, i + b, k]; q = cum[j + a, i + b, k + 1]; e = cum[j + a, i + b, nd]
            t += w * (p[0] + f * (q[0] - p[0])); a0 += w * (p[1] + f * (q[1] - p[1])); a1 += w * (p[2] + f * (q[2] - p[2])); a2 += w * (p[3] + f * (q[3] - p[3])); b0 += w * e[1]; b1 += w * e[2]; b2 += w * e[3]
    return t, min(a0 / (b0 + 1e-6), 1.0), min(a1 / (b1 + 1e-6), 1.0), min(a2 / (b2 + 1e-6), 1.0)


@njit(**_P)
def _draw(G, o, st, Q, rgb, alpha, glint, ts, ntx, tm, E_, dust, cum):
    """Back to front, tile by tile. dust = the picture of the dust alone, cum = its integral by depth: the part of it that is in front of a clod
    stays as it is, otherwise the clod would show as a flat patch in it."""
    H, W, _ = Q.shape; fp = W / 3.0; nd = cum.shape[2] - 1
    for t_ in prange(len(st) - 1):
        t = np.int64(t_); a, b = st[t], st[t + 1]
        if a == b:
            continue
        l = o[a:b]; z = np.empty(b - a, np.float32); B = np.empty((4, 4))
        for i in range(b - a):
            z[i] = -G[l[i], 4]
        order = np.argsort(z, kind="mergesort")
        ty, tx = t // ntx, t % ntx
        X0, X1, Y0, Y1 = tx * ts, min((tx + 1) * ts, W), ty * ts, min((ty + 1) * ts, H)
        for q in order:
            g = G[l[q]]
            x0, y0, x1, y1, d, r, bl = g[0], g[1], g[2], g[3], g[4], g[5], g[6]
            dx, dy = x1 - x0, y1 - y0; ln = math.sqrt(dx * dx + dy * dy)
            if r < 1.15 or ln > 12.0 * r:
                # a thin streak: gaussian across, box along, total coverage = area of the grain
                sg = math.sqrt(0.20 * r * r + 0.21 * bl * bl + 0.16)
                amp = min(3.14159 * r * r / (2.5066 * sg * ln + 6.2832 * sg * sg), 1.0) * g[28]
                m = 3.0 * sg; ux = dx / max(ln, 1e-6); uy = dy / max(ln, 1e-6); i2 = 0.5 / (sg * sg)
                for y in range(max(int(min(y0, y1) - m), Y0), min(int(max(y0, y1) + m) + 1, Y1)):
                    for x in range(max(int(min(x0, x1) - m), X0), min(int(max(x0, x1) + m) + 1, X1)):
                        px, py = x + 0.5 - x0, y + 0.5 - y0
                        s = min(max(px * ux + py * uy, 0.0), ln); ex, ey = px - s * ux, py - s * uy
                        f = (ex * ex + ey * ey) * i2
                        if f > 4.6:
                            continue
                        c = _seen(Q, y, x, d, 0.004 + 1.5 * r * d / fp)
                        if c <= 0.0:
                            continue
                        c *= math.exp(-f); w = amp * c
                        rgb[y, x, 0] += w * (g[7] - rgb[y, x, 0]); rgb[y, x, 1] += w * (g[8] - rgb[y, x, 1]); rgb[y, x, 2] += w * (g[9] - rgb[y, x, 2])
                        alpha[y, x] += w * (1 - alpha[y, x])
                        if g[10] > 0:
                            k = c * g[10] / (1.0 + ln / 2.5)
                            glint[y, x, 0] += k * E_[0]; glint[y, x, 1] += k * E_[1]; glint[y, x, 2] += k * E_[2]
            else:
                # a crumb with a shape: lit and shaded sides, averaged over the exposure and slowly tumbling
                ns = min(max(int(ln / min(0.33 * r, 1.0)) + 1, 1), 64); sf = 0.55 + bl + 0.10 * r; m = 1.40 * r + sf + 1; sd = int(g[11] * 1.0e6)
                p0 = 6.2832 * ((g[11] * 91.0) % 1.0) + (((g[11] * 37.0) % 1.0) - 0.5) * 16.0 * tm; ca, sa = math.cos(p0), math.sin(p0)
                rough = min(max((r - 1.5) / 3.0, 0.0), 1.0); sx, sy, sz = g[22], g[23], g[24]; o1 = 9.0 * ((g[11] * 17.0) % 1.0)
                # a crumb: one body with three unequal lobes grown into it, more or less long, never round and never a flower
                h = _hash(sd, 9); lg = 0.10 + 0.55 * ((h & 1023) / 1023.0) ** 2; cl = math.cos(p0 + 1.0); sl = math.sin(p0 + 1.0)
                B[0, 0] = 0.0; B[0, 1] = 0.0; B[0, 2] = 0.0; B[0, 3] = 0.52 + 0.12 * ((h >> 10 & 1023) / 1023.0); f = p0
                for k in range(1, 4):
                    h = _hash(sd, k); u0 = (h & 1023) / 1023.0; u1 = (h >> 10 & 1023) / 1023.0; u2 = (h >> 20 & 1023) / 1023.0
                    f += 0.6 + 2.6 * u0; B[k, 3] = (0.52, 0.40, 0.24)[k - 1] * (0.70 + 0.55 * u1); q2 = (0.38, 0.46, 0.58)[k - 1] * (0.55 + 0.75 * u2)
                    B[k, 0] = q2 * math.cos(f); B[k, 1] = q2 * math.sin(f); B[k, 2] = 0.7 * (u1 - 0.5)
                    e0 = B[k, 0] * cl + B[k, 1] * sl; B[k, 0] += lg * e0 * cl; B[k, 1] += lg * e0 * sl
                # out of focus: thinner, and its two sides run together
                th_ = 0.80 * r * r; th_ = th_ / (th_ + 0.20 * sf * sf); fl = min(1.6 * bl / (r + bl), 1.0); fl *= fl; ls = 0.6667 * (math.sqrt(max(1.0 - sz * sz, 0.0)) + (3.14159 - math.acos(min(max(sz, -1.0), 1.0))) * sz) / 3.14159
                for y in range(max(int(min(y0, y1) - m), Y0), min(int(max(y0, y1) + m) + 1, Y1)):
                    for x in range(max(int(min(x0, x1) - m), X0), min(int(max(x0, x1) + m) + 1, X1)):
                        vs = _seen(Q, y, x, d, 0.004 + 2.0 * r * d / fp)
                        if vs <= 0.01:
                            continue
                        cv = 0.0; su = 0.0; am = 0.0; jt = (_hash(x * 8191 + y, sd) & 1023) / 1023.0
                        for k in range(ns):
                            f = (k + jt) / ns; px, py = x + 0.5 - x0 - f * dx, y + 0.5 - y0 - f * dy
                            if px * px + py * py > m * m:
                                continue
                            u = px / r; v = py / r; b0 = b1 = b2 = 0.0
                            if rough > 0.0:
                                a0 = ca * u + sa * v; a1 = ca * v - sa * u
                                b0, b1, b2 = _vn(1.5 * a0 - 1.8 * a1 + o1, 1.8 * a0 + 1.5 * a1, 1.2 * a0 - 0.9 * a1, sd + 13); e0, e1, e2 = _vn(3.9 * a0 + 2.2 * a1 - o1, 3.9 * a1 - 2.2 * a0, 2.0 * a0, sd + 29)
                                b0 = 0.7 * b0 + 0.5 * e0; b1 = 0.8 * b1 + 0.45 * e1; b2 = 0.8 * b2 + 0.45 * e2; u += 0.15 * rough * b1; v += 0.15 * rough * b2
                            c = nx = ny = nz = ws = 0.0
                            for j in range(4):
                                ex, ey, er = u - B[j, 0], v - B[j, 1], B[j, 3]; q2 = ex * ex + ey * ey
                                a_ = min(max((er - math.sqrt(q2)) * r / (2 * sf) + 0.5, 0.0), 1.0)
                                if a_ > 0:
                                    a_ = a_ * a_ * (3 - 2 * a_); c = max(c, a_); hz = math.sqrt(max(er * er - q2, 0.0)); wj = a_ * math.exp(6.0 * (hz + B[j, 2])) / er
                                    nx += wj * ex; ny += wj * ey; nz += wj * hz; ws += wj * er
                            if c > 0:
                                i1 = 1.0 / (math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6); f = min(1.0 / (i1 * ws + 1e-9), 1.0)      # small where two lobes meet
                                f = (0.62 + 0.38 * f * f) * (1.0 + 0.22 * rough * b0)
                                nx = nx * i1 + 0.40 * rough * b1; ny = ny * i1 + 0.40 * rough * b2; nz *= i1
                                i1 = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz + 0.02); nx *= i1; ny *= i1; nz *= i1; fc = nx * sx + ny * sy + nz * sz
                                cv += c; su += c * f * max((fc + 0.12) / 1.12, 0.0); am += c * f * max(1.0 + g[25] * nx + g[26] * ny + g[27] * nz, 0.2)
                        if cv <= 0:
                            continue
                        w = cv / ns * vs * th_ * g[28]; su = (su / cv * (1 - fl) + ls * fl) * 0.44 + g[21]; am = am / cv * (1 - fl) + (1.0 + 0.67 * g[27]) * fl
                        if g[29] <= 0.0:
                            for k in range(3):
                                z_ = g[18 + k] + su * g[12 + k] + am * g[15 + k]; rgb[y, x, k] += w * (z_ - rgb[y, x, k])
                        else:
                            tq, r0, r1, r2 = _before(cum, 0.25 * (x + 0.5), 0.25 * (y + 0.5), g[31], nd); tq /= g[30]; r0 *= dust[y, x, 0]; r1 *= dust[y, x, 1]; r2 *= dust[y, x, 2]
                            for k in range(3):
                                zf = r0 if k == 0 else (r1 if k == 1 else r2); zc = su * g[12 + k] + am * g[15 + k]
                                zp = g[18 + k] + zc + g[29] * (zf + tq * (g[18 + k] - g[32 + k] + zc) - g[18 + k] - zc); rgb[y, x, k] += w * (zp - rgb[y, x, k])
                        alpha[y, x] += w * (1 - alpha[y, x])


# --- ice crystals in the air ---------------------------------------------------------------------------------------------

@njit(**_P)
def _crystals(eye, R0, dR, dE, sh, rt, kt, om, W, H, Q, sun, wind, t, gain, cell, rng_, E_, glint, cum, px, py, tab):
    """Tiny plates that drift and tumble. One flashes for a few milliseconds when a face mirrors or refracts the sun into the
    lens, so at speed it draws a short tapered dash and at rest it twinkles."""
    n = int(rng_ / cell) + 1; nd = cum.shape[2] - 1
    ox, oy, oz = eye[0] - wind[0] * t, eye[1] - wind[1] * t, eye[2] - wind[2] * t        # the lattice drifts with the air
    ix, iy, iz = int(math.floor(ox / cell)), int(math.floor(oy / cell)), int(math.floor(oz / cell))
    for a_ in prange(0, 2 * n + 1):
        a = np.int64(a_) - n
        for b in range(-n, n + 1):
            for c in range(-n, n + 1):
                i, j, k = ix + a, iy + b, iz + c
                s = 6200
                f = 0.5 + 1.6 * N.rnd(i, j, k, s + 3); ph = N.rnd(i, j, k, s + 4)            # half turns per second
                dur = (0.012 + 0.040 * N.rnd(i, j, k, s + 9) ** 2) / math.sqrt(f)
                u = f * t + ph; cyc = math.floor(u + 0.5); tau = (cyc - ph) / f - t          # nearest flash, seconds from now
                if abs(tau) > 0.5 * sh + 2.2 * dur or N.rnd(i, j, k + int(cyc) * 131, s + 5) > 0.12:
                    continue
                wx = 0.05 * math.sin(1.1 * t + 6.28 * ph); wy = 0.05 * math.cos(0.9 * t + 9.1 * ph)
                x = (i + N.rnd(i, j, k, s)) * cell - ox + wx; y = (j + N.rnd(i, j, k, s + 1)) * cell - oy + wy
                z = (k + N.rnd(i, j, k, s + 2)) * cell - oz + 0.03 * math.sin(1.7 * t + 3.3 * ph)
                d = math.sqrt(x * x + y * y + z * z)
                if d < 0.35 or d > rng_:
                    continue
                g, X, Y, dd, ti = project(x * R0[0, 0] + y * R0[1, 0] + z * R0[2, 0], x * R0[0, 1] + y * R0[1, 1] + z * R0[2, 1], x * R0[0, 2] + y * R0[1, 2] + z * R0[2, 2], rt, kt, W, H)
                if not g or X < 2 or Y < 2 or X > W - 3 or Y > H - 3 or E.vis(Q, int(Y), int(X), d) < 0.5:
                    continue
                if z + eye[2] < surf_at(x + eye[0], y + eye[1], px, py, tab):
                    continue
                vx, vy, vz = wind[0] * sh - dE[0], wind[1] * sh - dE[1], wind[2] * sh - dE[2]
                e0 = (x + vx) * (R0[0, 0] + dR[0, 0]) + (y + vy) * (R0[1, 0] + dR[1, 0]) + (z + vz) * (R0[2, 0] + dR[2, 0])
                e1 = (x + vx) * (R0[0, 1] + dR[0, 1]) + (y + vy) * (R0[1, 1] + dR[1, 1]) + (z + vz) * (R0[2, 1] + dR[2, 1])
                e2 = (x + vx) * (R0[0, 2] + dR[0, 2]) + (y + vy) * (R0[1, 2] + dR[1, 2]) + (z + vz) * (R0[2, 2] + dR[2, 2])
                g, X2, Y2, dd, tj = project(e0, e1, e2, rt, kt, W, H)
                if not g:
                    continue
                dx, dy = X2 - X, Y2 - Y; ln = math.sqrt(dx * dx + dy * dy) + 1e-6
                if ln > 90:
                    continue
                al = math.acos(min(max((x * sun[0] + y * sun[1] + z * sun[2]) / d, -1.0), 1.0))
                size = 0.00012 + 0.00020 * N.rnd(i, j, k, s + 6) ** 2
                pw = 0.07 + 2.0 * math.exp(-(al / 0.45) ** 2) + 0.40 * math.exp(-((al - 0.40) / 0.10) ** 2)
                fade = min((rng_ - d) / 1.5, 1.0)
                I = 330.0 * gain * fade * pw * size * size / (d * d * om[int(ti)]) * (0.06 + 2.4 * N.rnd(i, j, k + int(cyc), s + 7) ** 4)
                zz = min(max(math.log(max(d, DMIN) / DMIN) / LR, 0.0), nd - 0.001)
                I *= cum[min(int(Y) // 4, cum.shape[0] - 1), min(int(X) // 4, cum.shape[1] - 1), int(zz), 0]
                sg = 0.60; i2 = 0.5 / (sg * sg); hue = N.rnd(i, j, k + int(cyc), s + 8)
                cr = 1.0 + 0.22 * math.sin(6.28 * hue); cb = 1.0 + 0.22 * math.sin(6.28 * hue + 2.6)
                # walk along the exposure, weighting with the flash
                # close to the lens the line of sight turns during the exposure and leaves the face that mirrors the sun: a short dash
                ns = min(max(int(ln / 0.55) + 1, 3), 160); lw = 0.016 * W / 3.0 * (0.6 + 0.8 * hue) / ln; lo = (N.rnd(i, j, k + int(cyc), s + 10) - 0.5) * max(1.0 - lw, 0.0)
                for q in range(ns):
                    v = (q + 0.5) / ns - 0.5; w_ = math.exp(-((v * sh - tau) / dur) ** 2 - ((v - lo) / lw) ** 2) / ns
                    if w_ * ns < 0.01:
                        continue
                    cx, cy = X + v * dx, Y + v * dy
                    for yy in range(max(int(cy - 1.5), 0), min(int(cy + 2.5), H)):
                        for xx in range(max(int(cx - 1.5), 0), min(int(cx + 2.5), W)):
                            m = I * w_ * math.exp(-((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) * i2)
                            glint[yy, xx, 0] += m * E_[0] * cr; glint[yy, xx, 1] += m * E_[1]; glint[yy, xx, 2] += m * E_[2] * cb


# --- public functions --------------------------------------------------------------------------------------------------------

_rig = {}


def _load_rig():
    if not _rig:
        r = np.load(os.path.join(C.ASSETS, "rig.npz")); te = np.load(os.path.join(C.ASSETS, "telemetry.npz"))
        _rig.update(t=r["t"], head=r["head"].astype(np.float64), pillow=te["pillow"].astype(np.float64), y=te["feet"][:, 1].astype(np.float64))
    return _rig


def _pose(t):
    H = _load_rig()["head"]; u = min(max(t * 240.0, 0.0), len(H) - 1.001); i = int(u); f = u - i
    M = H[i] * (1 - f) + H[i + 1] * f
    q, _ = np.linalg.qr(M[:3, :3]); q *= np.sign(np.sum(q * M[:3, :3], 0)); M = M.copy(); M[:3, :3] = q
    return M


def ground_height(x, y):
    from film import surface
    return surface.surf(x, y, _load_rig()["pillow"])


def open_sky(t):
    """How much of the sky the trees leave open around the skier (1 on the open face, about 0.6 in the glade)."""
    y = float(np.interp(t, _load_rig()["t"], _load_rig()["y"]))
    a = np.clip((y - 95.0) / 40.0, 0, 1); b = np.clip((y - 236.0) / 14.0, 0, 1)
    return 1.0 - 0.42 * a * (1 - b) - 0.12 * a * b


_tab = {}


def _sunvis(scene):
    if scene is not None and getattr(scene, "sunvis", None) is not None:
        return scene.sunvis
    try:
        from film import sunmap
        return sunmap.sunvis if os.path.exists(sunmap.PATH) else None
    except ImportError:
        return None


def scene_light(base, W):
    """Light around the skier, read from the picture itself: mean radiance (times 4 pi) and the side it mostly comes from, in
    camera axes. Directions the lens does not see are taken as average."""
    H = base.shape[0]; s = max(W // 60, 1); h, w = H // s, W // s
    L_ = np.minimum(base[:h * s, :w * s], 40.0).reshape(h, s, w, s, 3).mean((1, 3)).astype(np.float64)
    x = (np.arange(w) + 0.5) * s - 0.5 * W; y = 0.5 * H - (np.arange(h) + 0.5) * s; X, Y = np.meshgrid(x, y); r = np.hypot(X, Y) + 1e-6
    th = _tab[W][3]; t = np.interp(r, np.arange(len(th)), th); wt = np.interp(t, np.arange(len(_tab[W][2])) / _tab[W][1], _tab[W][2])
    d = np.stack([np.sin(t) * X / r, np.cos(t), np.sin(t) * Y / r], -1); om = wt * s * s; g = L_[..., 1]
    m = (L_ * om[..., None]).sum((0, 1)) / om.sum(); a = 2.0 * ((g - m[1]) * om)[..., None] * d
    return 4 * math.pi * m, a.sum((0, 1)) / (4 * math.pi * max(m[1], 1e-6))


def _snowcells(Q, q, R0, eye, th):
    """Per cell of q x q pixels: how much it is snow on the ground nearer than 9 m (not his body, not trees), and how far that is."""
    H, W, _ = Q.shape; y, x = np.meshgrid(np.minimum(np.arange(0, H, q) + q // 2, H - 1), np.minimum(np.arange(0, W, q) + q // 2, W - 1), indexing="ij")
    k = Q[y, x, 0::2].argmax(-1); d = Q[y, x, 2 * k + 1].astype(np.float64)
    px = x + 0.5 - 0.5 * W; py = 0.5 * H - y - 0.5; r = np.hypot(px, py) + 1e-9; t = np.interp(r, np.arange(len(th)), th); s = np.sin(t) / r
    P = eye + (np.stack([s * px, np.cos(t), s * py], -1) @ R0.T) * d[..., None]; near = d < 9.0; o = np.zeros(d.shape, np.float32)
    if near.any():
        h = P[near][:, 2] - np.asarray(ground_height(P[near][:, 0], P[near][:, 1])); o[near] = (h < 0.12) * np.clip((d[near] - 0.92) / 0.08, 0, 1) * np.clip((9.0 - d[near]) / 2.0, 0, 1)
    g = np.pad(o, 1, mode="edge")
    return sum(g[1 + a:1 + a + o.shape[0], 1 + b:1 + b + o.shape[1]] * (2 - abs(a)) * (2 - abs(b)) for a in (-1, 0, 1) for b in (-1, 0, 1)).astype(np.float32) / 16, np.where(o > 0, d, 1e9)


# --- the first landing ----------------------------------------------------------------------------------------------------
# Both landings put the lens into the thick of the cloud, and then the white tears open from one side. Numbers in events.WHITE.

def _first(frame):
    """The settings of such a moment for this picture, None in the rest of the film."""
    from spray import events as EV
    for w in EV.WHITE:
        if w["on"][0] <= frame <= w["on"][1]:
            return SimpleNamespace(**{k: float(np.interp(float(frame), *zip(*v))) if isinstance(v, list) else v for k, v in w.items()})
    return None


def _later(d, t, until):
    """Tells which parcels left the ground after `until` (the skis' own snow, no part of the cloud of the landing). Crumbs carry no age,
    but every simulation numbers its parcels in the order of their birth."""
    i = np.concatenate([d["mi"], d["gi"]]).astype(np.int64); young = t - np.concatenate([d["ma"], d["ga"]]) * 0.02 > until; first = np.full(64, 1 << 26, np.int64)
    np.minimum.at(first, i[young] >> 26, i[young] & ((1 << 26) - 1))
    return lambda q: (q.astype(np.int64) & ((1 << 26) - 1)) >= first[q.astype(np.int64) >> 26]


@njit(**_P)
def _torn(P, eye, R0, f, right, up, large, small, spread, thick, veil, rag, out):
    """Factor on the dust: thick where the cloud is still closed, rags of veil where it has opened (rag = 0: there as it was simulated)."""
    for i in prange(len(P)):
        x, y, z = P[i, 0], P[i, 1], P[i, 2]; d = math.sqrt(x * x + y * y + z * z) + 1e-6
        a = (x * R0[0, 0] + y * R0[1, 0] + z * R0[2, 0]) / d; b = (x * R0[0, 2] + y * R0[1, 2] + z * R0[2, 2]) / d
        x += eye[0]; y += eye[1]; z += eye[2]
        n0 = N.fbm3(x, 0.55 * y, z, 0.95, 2, 0.5, 2.1, 771); n1 = N.fbm3(x, 0.45 * y, z, 0.27, 3, 0.55, 2.1, 773)
        u = (f + right * a + up * b + large * n0 + small * n1) / spread; o = min(max(0.5 + 0.5 * u, 0.0), 1.0); o = o * o * (3.0 - 2.0 * o)
        r = min(max(0.5 + 1.9 * n1 + 1.1 * n0, 0.0), 1.6)
        out[i] = (1.0 + (thick * (0.70 + 0.60 * r) - 1.0) * rag) * (1.0 - o) + (1.0 + (veil * r * 1.5 - 1.0) * rag) * o


_wtab = {}


def _white(one):
    """Per lump its place in the bunches, and the drift of the cloud (tools/spray_bunch.py)."""
    a = one.on[0]
    if a not in _wtab:
        with np.load(os.path.join(C.ASSETS, "spray", f"white_{a:04d}.npz")) as q:
            _wtab[a] = q["ids"], q["n"], q["drift"].astype(np.float64)
    return _wtab[a]


@njit(**_P)
def _bunched(ids, val, ID, share, out):
    """How much of a lump is there, 0..1: lumps fly in bunches, with a few single ones between them. A lump keeps its place in them as long as it flies."""
    c = 0.62 * (0.5 - share)
    for i in prange(len(ID)):
        q = _hash(ID[i], 911) * 2.3283064365386963e-10; k = np.searchsorted(ids, ID[i])
        n = val[k] if k < len(ids) and ids[k] == ID[i] else c; p = min(max((n - c) / 0.22 + 0.5, 0.0), 1.0); p = max(p * p * (3.0 - 2.0 * p), 0.12 * share + max(share - 0.6, 0.0) * 2.5)
        out[i] = min(max((p - q) / 0.12 + 0.5, 0.0), 1.0) if share < 0.999 else 1.0


@njit(**_P)
def _billows(rgb, alpha, R0, th, sun, S1, S2, u, e1, e2, billow, top, curl, sunny, rush, tint, cell):
    """Light and dark inside the cloud. S1 = where the lens is in the slow billows (m), S2 the same in the snow that shoots past along u."""
    H, W, _ = rgb.shape; h = H // cell + 2; w = W // cell + 2; F = np.empty((h, w, 2), np.float32)
    for j in prange(h):
        for i in range(w):
            px = i * cell - 0.5 * W; py = 0.5 * H - j * cell; q = math.sqrt(px * px + py * py) + 1e-6; k = min(int(q), len(th) - 2); e = th[k] + (q - k) * (th[k + 1] - th[k]); sn = math.sin(e)
            a = px / q * sn; b = py / q * sn; c = math.cos(e)
            x = R0[0, 0] * a + R0[0, 1] * c + R0[0, 2] * b; y = R0[1, 0] * a + R0[1, 1] * c + R0[1, 2] * b; z = R0[2, 0] * a + R0[2, 1] * c + R0[2, 2] * b
            s = 0.0
            for l in range(3):
                d = (0.50, 1.00, 2.10)[l]; s += (0.45, 0.65, 0.55)[l] * N.fbm3(x * d + S1[0], y * d + S1[1], z * d + S1[2], (0.42, 0.85, 1.7)[l], 3, 0.5, 2.1, 801 + 10 * l)
            m, n, _q = _vn(3.1 * x + S1[0], 3.1 * y + S1[1], 3.1 * z + S1[2], 857); d = 0.62; s += curl * (0.35 - 1.4 * abs(N.fbm3(x * d + 0.75 * S2[0] + 0.10 * m, y * d + 0.75 * S2[1] + 0.10 * n, z * d + 0.75 * S2[2] + 0.10 * _q, 0.34, 3, 0.55, 2.1, 833)))     # curls, with sharp seams between them
            F[j, i, 0] = billow * min(1.6 * s, top) + sunny * (x * sun[0] + y * sun[1] + z * sun[2]); F[j, i, 1] = min(max(0.45 + 1.8 * N.fbm3(x + S2[0], y + S2[1], z + S2[2], 0.55, 2, 0.5, 2.1, 841), 0.0), 1.0)
    for Y in prange(H):
        for X in range(W):
            a = alpha[Y, X]
            if a < 0.35:
                continue
            v = Y / cell; j = int(v); v -= j; t = X / cell; i = int(t); t -= i
            f = (F[j, i, 0] * (1 - t) + F[j, i + 1, 0] * t) * (1 - v) + (F[j + 1, i, 0] * (1 - t) + F[j + 1, i + 1, 0] * t) * v; g = (F[j, i, 1] * (1 - t) + F[j, i + 1, 1] * t) * (1 - v) + (F[j + 1, i, 1] * (1 - t) + F[j + 1, i + 1, 1] * t) * v
            if rush * g > 0.004:
                px = X + 0.5 - 0.5 * W; py = 0.5 * H - Y - 0.5; q = math.sqrt(px * px + py * py) + 1e-6; k = min(int(q), len(th) - 2); e = th[k] + (q - k) * (th[k + 1] - th[k]); sn = math.sin(e)
                a0 = px / q * sn; b0 = py / q * sn; c = math.cos(e)
                x = R0[0, 0] * a0 + R0[0, 1] * c + R0[0, 2] * b0; y = R0[1, 0] * a0 + R0[1, 1] * c + R0[1, 2] * b0; z = R0[2, 0] * a0 + R0[2, 1] * c + R0[2, 2] * b0
                m, n, _q = _vn(2.6 * x + S1[0], 2.6 * y + S1[1], 2.6 * z + S1[2], 853); r = 0.0                       # neighbouring handfuls fly different ways
                for l in range(2):
                    d = (0.42, 0.80)[l]; p0 = x * d + S2[0]; p1 = y * d + S2[1]; p2 = z * d + S2[2]
                    s0 = p0 * u[0] + p1 * u[1] + p2 * u[2]; s1 = p0 * e1[0] + p1 * e1[1] + p2 * e1[2] + 0.30 * m * d * (x * u[0] + y * u[1] + z * u[2]); s2 = p0 * e2[0] + p1 * e2[1] + p2 * e2[2] + 0.30 * n * d * (x * u[0] + y * u[1] + z * u[2])
                    r += max(N.n3(s0 / 0.045, s1 / 0.0065, s2 / 0.0065, 861 + l) - 0.12, 0.0) * (1.0, 0.8)[l]
                f += rush * g * 2.2 * r
            w_ = min((a - 0.35) / 0.60, 1.0); f *= w_ * w_ * (3.0 - 2.0 * w_)
            rgb[Y, X, 0] *= math.exp((1.0 + tint) * f); rgb[Y, X, 1] *= math.exp(f); rgb[Y, X, 2] *= math.exp((1.0 - tint) * f)


def render(frame, cam4x4, depth, scene=None, cfg=None, dist=None, sun=None, base=None):
    c = settings(cfg); H, W = depth.shape; t = frame / C.FPS; rig = _load_rig()
    one = _first(frame)
    if one is not None:
        c.crisp, c.aperture, c.clod_slope, c.clod_max, c.clod_px = one.crisp, one.aperture, one.clod_slope, one.clod_max, one.clod_px; c.inside_still *= one.still; late = None; share = one.keep
        if one.until is None:
            c.clods *= one.clods
        else:
            share *= one.clods
    if W not in _tab:
        rt, kt, om = lens_tables(W)
        th = C.lens_theta_poly(np.arange(0, int(1110 * W / 1920) + 2, dtype=float), W)
        _tab[W] = (rt, kt, om, np.asarray(th, np.float64))
    rt, kt, om, th = _tab[W]
    M = np.asarray(cam4x4, np.float64); R0 = M[:3, :3].copy(); eye = M[:3, 3].copy()
    # camera movement during the exposure, taken from the rig
    sh = c.shutter * c.crisp; A, B, Z = _pose(t - 0.5 * sh), _pose(t + 0.5 * sh), _pose(t)
    dR = R0 @ (Z[:3, :3].T @ (B[:3, :3] - A[:3, :3])); dE = R0 @ Z[:3, :3].T @ (B[:3, 3] - A[:3, 3])
    rgb = np.zeros((H, W, 3), np.float32); alpha = np.zeros((H, W), np.float32); glint = np.zeros((H, W, 3), np.float32)
    depth = np.ascontiguousarray(np.minimum(depth, 1e5), np.float32)
    Q = E.split(depth, dist, None if base is None or sun is None else (base, sun))
    d = D.load(frame); shift = (d["eye"] - eye).astype(np.float32)
    mp = d["mp"].astype(np.float32) + shift; gp = d["gp"].astype(np.float32) + shift
    # everything that forms the cloud: mist, and the finer part of the grains
    P = np.concatenate([mp, gp]); V = np.concatenate([d["mv"], d["gv"]]).astype(np.float32)
    calm = (d["gi"] >> 26 >= D.DUMP_ID) & (d["gi"] >> 26 < 60)
    S = np.concatenate([d["ms"] * np.float32(0.00025), np.where(calm, np.minimum(0.006 + 0.025 * d["ga"] * 0.02, 0.020), np.minimum(0.012 + 0.10 * d["ga"] * 0.02, 0.05))]).astype(np.float32)
    Ar = np.concatenate([d["mw"] * (float(d["mm"]) / 255 * c.kappa_mist), d["gw"] * (float(d["gm"]) / 255 * c.kappa_grain)]).astype(np.float32)
    ID = np.concatenate([d["mi"], d["gi"] ^ np.uint32(0x5bd1e995)]).astype(np.int64)
    drift = np.concatenate([d["mi"], d["gi"]]) >> 26 == 62; S[drift] *= 1.0 + 0.6 * c.ribbons; LONG = np.where(drift, 0.05 * c.ribbons, 0).astype(np.float32)     # seconds of its own way
    if one is not None:
        w_ids, w_n, w_x = _white(one); g_ = np.empty(len(P), np.float32); _torn(P, eye - w_x[frame - one.on[0]], R0, frame - one.open_at, one.right, one.up, one.large, one.small, one.spread, one.thick, one.veil, one.rag, g_)
        if one.until is not None:
            late = _later(d, t, one.until); g_[late(ID)] = 1.0
        Ar = Ar * np.where(drift, np.float32(1), g_)
    if not c.mist:
        Ar[:] = 0
    # --- light: a few well spread samples per parent are enough here
    k = 6 if len(P) < 400000 else 3
    q = GT[(np.arange(k)[None, :] + (ID % 8191)[:, None]) % 8192]
    Lp = (P[:, None, :] + q * S[:, None, None]).reshape(-1, 3).astype(np.float64); La = np.repeat(Ar / k, k)
    # the moving fine structure, the same for the light and for the picture
    ph = phases(t); fh = 0.22; near_ = np.sum(P * P, 1) < 26.0 ** 2
    if near_.any():
        fo = np.floor((P[near_].min(0) - 0.3 + eye) / fh) * fh - eye; fn = np.minimum(((P[near_].max(0) + 0.3 - fo) / fh).astype(int) + 2, 260)
    else:
        fo = np.zeros(3); fn = np.array([2, 2, 2])
    FL = np.zeros((*fn, 3)); _flow(P, V, Ar, np.asarray(fo, np.float64), fh, FL)
    # A face shot: the lens is in dense dust (only the landings are dense enough: turns < 1.2 per m, slash < 11)
    r2 = np.sum(P * P, 1); w = r2 < 0.64; ins = float(np.sum(Ar[w] * (1.0 - r2[w] / 0.64) ** 2)) / 0.4902
    ins = min(max((ins - c.inside_from) / 20.0, 0.0), 1.0); ins = c.inside * ins * ins * (3.0 - 2.0 * ins); still = float(c.inside_still * min(2.5 * ins, 1.0))
    AMP = (c.detail * np.minimum(0.45 + np.concatenate([d["ma"], d["ga"]]) * 0.02 / 0.35, 1.25)).astype(np.float32)
    u = np.clip((np.concatenate([d["ma"], d["ga"]]) * 0.02 - 0.35) / 1.05, 0, 1); BIG = (c.wisps * u * u * (3 - 2 * u)).astype(np.float32)
    if c.detail > 0:
        _push_all(Lp, np.repeat(AMP, k), np.repeat(BIG, k), FL, np.asarray(fo, np.float64), fh, eye, ph, 1.0, 0.03)
    far = np.sum(Lp * Lp, 1) < 28.0 ** 2
    ss = open_sky(t) if c.sky_scale is None else c.sky_scale
    # Such a cloud is torn, not even, and sun comes in through the gaps: near the eye it counts for less towards the sun, and the light in there
    # leans towards the sun.
    if ins > 0:
        La = La * (1.0 - c.inside_thin * ins * np.exp(-np.sum(Lp * Lp, 1) / 2.6)).astype(La.dtype)
    cl = L.Cloud(Lp[far], La[far], eye, ground_height, sunvis=_sunvis(scene), sky_scale=ss, cell=c.light_cell, soft=c.shadow_soft, bounce=c.shadow_bounce)
    if ins > 0:
        cl.face_shot(ins, c.inside_lift, c.inside_lean)
    lt = (cl.T, cl.box, cl.res, cl.resw, L.SU, L.SV, L.SW, L.SUN, L.SUN_E, cl.J, cl.G, cl.vis, cl.org, cl.h)
    lg = lt[:9] + ((cl.J * np.float32(1.35)).astype(cl.J.dtype), (cl.G * np.float32(1.35)).astype(cl.G.dtype)) + lt[11:]       # grains and clods let light through and stand among bright snow: their shaded sides are pale, never grey dirt
    # --- mist into the pyramid
    n1 = (H + 1) // 2, (W + 1) // 2; lev = [None]
    for l in range(1, LEV + 1):
        s = 1 << l; lev.append(np.zeros(((H + s - 1) // s, (W + s - 1) // s, ND), np.float32))
    if len(P) and c.mist:
        fpx = W / 3.0; cnt = _counts(P, S, R0, c.children, fpx, math.cos(math.radians(82)))
        # in batches, to bound the memory
        cs_ = np.cumsum(cnt, dtype=np.int64); tot = int(cs_[-1]); nb = tot // 12_000_000 + 1
        cut = np.searchsorted(cs_, np.linspace(0, tot, nb + 1)[1:-1]); cut = [0, *[int(a) for a in cut], len(P)]
        band = 4; keys0 = np.zeros(LEV + 2, np.int64); nk = 0
        for l in range(1, LEV + 1):
            keys0[l] = nk; nk += (lev[l].shape[0] + 4) // band + 1
        for a, b in zip(cut[:-1], cut[1:]):
            if b <= a:
                continue
            off = np.concatenate([[0], np.cumsum(cnt[a:b], dtype=np.int64)]); m = int(off[-1])
            lv = np.full(m, 255, np.uint8); cx, cy, cs, cw = (np.empty(m, np.float32) for _ in range(4))
            _children(P[a:b], V[a:b], S[a:b], Ar[a:b], ID[a:b], AMP[a:b], BIG[a:b], LONG[a:b], cnt[a:b], off, R0, dR, dE, sh, still, rt, kt, om, W, H, c.aperture, c.focus, c.near, GT, FL, np.asarray(fo, np.float64), fh, eye, ph, float(c.clumps), lv, cx, cy, cs, cw)
            o, st = _sort(lv, cy, keys0, nk, band)
            for l in range(1, LEV + 1):
                _splat(lev[l], o, int(keys0[l]), int(keys0[l + 1]) if l < LEV else nk, st, cx, cy, cs, cw)
        for l in range(LEV, 1, -1):
            _up_add(lev[l], lev[l - 1])
    T1 = lev[1]; n2 = lev[2].shape; del lev
    m = np.zeros(n2, np.uint8); tot = np.zeros(n2[:2], np.float32); _mask(T1, m, tot)
    tot[tot < 1e-5] = 0
    St = np.zeros(n2 + (5,), np.float32)                      # light (rgb), share of direct sun in it, 1 = in the shade of trees
    _shade(m, tot, St, R0, th, W, H, *lt[:8], L.SUN_M * L.SUN_GAIN, *lt[9:], max(float(c.shade_glow), 1e-3))
    DZ = np.ones((H, W), np.float32)
    if c.rim > 0:
        sn, cd = _snowcells(Q, 8, R0, eye, th)
        if sn.any():
            _rims(Q, sn, cd, 8, R0, eye, th, c.rim, DZ)
    nb = max(int(round(16 * W / 1920)), 2); B = np.zeros(((T1.shape[0] + nb - 1) // nb, (T1.shape[1] + nb - 1) // nb, ND), np.float32)
    if c.relief > 0:
        _coarse(T1, nb, B)
    TL = np.ones((H, W, 4), np.float32); k = 1.0 - c.inside_flat * min(2.5 * ins, 1.0); _integrate(T1, B, float(nb), St, Q, rgb, alpha, TL, DZ, 12, float(k * c.relief), float(k * max(c.relief_front, c.relief)), R0, th, L.SUN, float(c.shade_relief), float(c.shade_dark), float(c.shade_soft))
    if one is not None and one.inside > 0:
        a = _pose(one.on[0] / C.FPS)[:3, 3]; go = _pose(t + 0.02)[:3, 3] - _pose(t - 0.02)[:3, 3]; go /= np.linalg.norm(go) + 1e-9; e1 = np.cross(go, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1) + 1e-9
        _billows(rgb, alpha, R0, th, L.SUN, one.slow * (eye - a) + 3.1, eye - a + 7.7, go, e1, np.cross(e1, go), one.inside * one.billow, one.top, one.curl, one.inside * one.sunny, one.inside * one.rush, one.tint, max(W // 240, 3))
    cum = np.zeros(n2[:2] + (ND + 1, 4), np.float32); _columns(T1, St, cum)
    # --- grains and crumbs
    if c.grains:
        parts = [(gp, d["gv"], d["gr"], d["gi"], d["ga"] * 0.02, int(c.grain_children), np.where(calm, 0.05, 0.28)),
                 (d["cp"].astype(np.float32) + shift, d["cv"], d["cr"], d["ci"], np.zeros(len(d["ci"])), 1, np.zeros(len(d["ci"])))]
        if c.chunks_here:
            parts.append(((d["kp"] - eye).astype(np.float32), d["kv"], d["kr"], d["ki"], np.zeros(len(d["ki"])), 1, np.zeros(len(d["ki"]))))
        lst = []
        if base is not None:
            amb_, a = scene_light(base, W); dir_ = R0 @ a * (1.0 - 0.7 * ins)
        else:
            amb_ = 4 * math.pi * np.array([9.0, 8.8, 8.8]); dir_ = np.array([0.0, 0.0, -0.3])
        dir_ = np.append(dir_, 1.0 - 0.6 * ins)                  # in a white room every side of a clod gets nearly the same light
        # cold powder does not hold together in big clumps: what would grow larger than about 10 px (at 1920) falls apart into grains
        for p, v, r, i, age, K, sp in list(parts):
            if K == 1 and len(p):
                fd = _whole(p, r, W); m = fd < 0.99
                if m.any():
                    parts.append((p[m], v[m], 0.15 * r[m] * np.sqrt(1.0 - fd[m]), i[m], np.full(int(m.sum()), 0.30), 36, np.full(int(m.sum()), 0.28)))
        if c.clods > 0 and len(gp):
            e_ = np.zeros((0, 3), np.float32); z_ = np.zeros(0, np.float32); zi = np.zeros(0, np.int64); gv, gi, ag = d["gv"].astype(np.float32), d["gi"].astype(np.int64), (d["ga"] * 0.02).astype(np.float32); sel = ~calm
            if one is not None:
                kp_ = np.empty(len(gp), np.float32); _bunched(w_ids, w_n, gi, share, kp_)
                if late is not None:
                    kp_[late(gi)] = 1.0
                sel = sel & (kp_ > 0.02)
            a_ = (gp[sel], gv[sel], gi[sel], ag[sel], c.clods * (1.0 - 0.75 * ins), 0.001, c.clod_max, c.clod_slope, W, GT, c.clod_px, still); n = np.zeros(int(sel.sum()), np.int64); _clods(*a_, n, zi, e_, e_, z_, zi, zi, z_)
            st = np.concatenate([[0], np.cumsum(n)]); m = int(st[-1]); pp, vv = np.empty((m, 3), np.float32), np.empty((m, 3), np.float32); rr, ff = np.empty(m, np.float32), np.empty(m, np.float32); ii, par = np.empty(m, np.int64), np.empty(m, np.int64)
            if m:
                _clods(*a_, n, st, pp, vv, rr, ii, par, ff)
                if one is not None:
                    ff *= kp_[sel][par]
                parts.append((pp, vv, rr, ii, np.zeros(m), 1, np.zeros(m), ff))
        for p, v, r, i, age, K, sp, *own in parts:
            if len(p) == 0:
                continue
            if one is not None and not own:                  # far fewer single lumps, in bunches, from tiny to a few large ones
                q = np.empty(len(p), np.float32); _bunched(w_ids, w_n, i.astype(np.int64), one.keep, q)
                if late is not None:
                    q[late(i)] = 1.0
                a = q > 0.02
                if not a.any():
                    continue
                q = q[a]; p, v, r, i, age, sp = p[a], v[a], np.asarray(r, np.float32)[a], i[a], age[a], np.asarray(sp)[a]
                u = ((i.astype(np.uint64) * np.uint64(2654435761) >> np.uint64(7)) % np.uint64(4096)).astype(np.float32) / 4096; u = one.unequal * (1.0 - one.keep) * (0.30 + 1.9 * u ** 6 - 0.55 * (1 - u) - 0.25)
                if late is not None:
                    u[late(i)] = 0.0
                r = r * (1.0 + u)
            fd = own[0] if own else _whole(p, r, W) if K == 1 else np.ones(len(p))
            if one is not None and not own:
                fd = fd * q
            out = np.empty((len(p) * K, 35), np.float32); ok = np.zeros(len(p) * K, np.uint8)
            lit = np.ones(len(p), np.float32); al = np.repeat(np.asarray(amb_, np.float32)[None], len(p), 0)
            if sun is not None and base is not None and K == 1:
                _lit(p, sun, base, amb_, Q, R0, rt, kt, lit, al)
            air = 1.0 / (1.0 + 0.7 * _sample(cl.sg, (p - cl.org) / cl.h - 0.5))
            if own:
                air = 0.35 * air                             # clods belong to the cloud and share its light
            _grain_list(p, v.astype(np.float32), r.astype(np.float32), i.astype(np.int64), age.astype(np.float32), lit, air.astype(np.float32), fd.astype(np.float32), al, dir_, K, len(own) > 0, sp.astype(np.float32), R0, dR, dE, sh, still, rt, kt, om, W, H, c.aperture, c.focus, GT,
                        cum, 0.0, *lg, frame, c.glint, out, ok, T1, B, float(nb), float(c.relief), float(c.shade_relief), float(c.shade_dark), float(c.shade_soft), float(c.shade_face), float(c.clod_dim))
            lst.append(out[ok > 0])
        if lst:
            G = np.concatenate(lst)
            if len(G):
                ts = 48; ntx, nty = (W + ts - 1) // ts, (H + ts - 1) // ts
                o, st = _tiles(G, np.arange(len(G)), W, H, ts, ntx, nty)
                _draw(G, o, st, Q, rgb, alpha, glint, ts, ntx, frame / C.FPS, L.SUN_E, rgb.copy(), cum)
    if c.crystals > 0:
        wind = np.array([0.25, 0.35, -0.10])
        _crystals(eye, R0, dR, dE, sh, rt, kt, om, W, H, Q, L.SUN, wind, t, c.crystals, 0.16, 5.5, L.SUN_E, glint, cum, rig["pillow"][0], rig["pillow"][1], PROFILE)
    # how much of the sun disc is still seen through the cloud from the lens
    seen = float(cl.sun_T(eye[None] + L.SUN[None] * 0.05, 0.02, 0.0)[0])
    return dict(rgb=rgb, alpha=np.clip(alpha, 0, 1), glints=glint, sun_T=cl.sun_T, sun_seen=seen, cloud=cl, layers=Q, through=TL)


@njit(**_P)
def _surfaces(Q, far, n):
    """How many visible surfaces per row are near enough to catch the cloud's shadow."""
    H, W, _ = Q.shape
    for y in prange(H):
        k = 0
        for x in range(W):
            for i in range(4):
                if Q[y, x, 2 * i] > 0.02 and Q[y, x, 2 * i + 1] < far:
                    k += 1
        n[y] = k


@njit(**_P)
def _points(Q, R0, eye, th, far, st, o):
    H, W, _ = Q.shape
    for y_ in prange(H):
        y = np.int64(y_); n = st[y]
        for x in range(W):
            for i in range(4):
                d = Q[y, x, 2 * i + 1]
                if not (Q[y, x, 2 * i] > 0.02 and d < far):
                    continue
                px = x + 0.5 - 0.5 * W; py = 0.5 * H - y - 0.5; r = math.sqrt(px * px + py * py) + 1e-9; a = min(int(r), len(th) - 2)
                t = th[a] + (r - a) * (th[a + 1] - th[a]); s = math.sin(t) / r; c0 = s * px; c1 = math.cos(t); c2 = s * py
                for k in range(3):
                    o[n, k] = eye[k] + d * (R0[k, 0] * c0 + R0[k, 1] * c1 + R0[k, 2] * c2)
                n += 1


@njit(inline="always", **_F)
def _part(p, f1, f2, a, b):
    """Two colours with p = f1 a + f2 b exactly, as close as possible to the ones seen next to the pixel."""
    x = f1 * a; y = f2 * b; l = (p - x - y) / (x * x + y * y + 1e-9); a += l * x * a; b += l * y * b
    if a < 0:
        a = 0.0; b = p / f2
    elif b < 0:
        b = 0.0; a = p / f1
    return a, b


@njit(inline="always", **_F)
def _body(d):
    """1 = his arms, gloves and poles, 0 = snow and trees, by distance; a slope, because the snow comes as near as 1 m."""
    t = min(max((1.15 - d) / 0.3, 0.0), 1.0)
    return t * t * (3 - 2 * t)


@njit(**_P)
def _suncells(base, sun, Q, q, G):
    """Sunlight, skylight, weight and distance of his body (0) and of everything else nearer than 45 m (1) in cells of q x q pixels."""
    H, W, _ = Q.shape
    for a_ in prange(G.shape[0]):
        a = np.int64(a_)
        for b in range(G.shape[1]):
            for y in range(a * q, min((a + 1) * q, H), 2):
                for x in range(b * q, min((b + 1) * q, W), 2):
                    i = 0
                    for j in range(1, 4):
                        if Q[y, x, 2 * j] > Q[y, x, 2 * i]:
                            i = j
                    d = Q[y, x, 2 * i + 1]
                    if Q[y, x, 2 * i] < 0.9 or d > 45.0:
                        continue
                    for c in range(2):
                        w = _body(d) if c == 0 else 1 - _body(d)
                        if w > 0:
                            G[a, b, c, 6] += w; G[a, b, c, 7] += w * d
                            for k in range(3):
                                G[a, b, c, k] += w * sun[y, x, k]; G[a, b, c, 3 + k] += w * max(base[y, x, k] - sun[y, x, k], 0.0)


@njit(**_P)
def _sunround(G, f, O):
    """Sunlight / skylight within about 0.9 m round every cell (his body: a fixed part of the picture); -1 = nothing there.
    f = pixels per radian in cells. Every cell in reach counts: taking every second one makes stripes next to a sharp shadow."""
    h, w, _, _ = G.shape
    for a_ in prange(h):
        a = np.int64(a_); s = np.empty(6)
        for b in range(w):
            for c in range(2):
                n0 = G[a, b, c, 6]; d0 = G[a, b, c, 7] / n0 if n0 > 0 else 0.0
                g = 0.10 * f if c == 0 or d0 <= 0 else min(max(0.45 * f / d0, 1.0), 0.18 * f)
                r = int(2.6 * g) + 1; t = -0.5 / (g * g); s[:] = 0
                for y in range(max(a - r, 0), min(a + r + 1, h)):
                    for x in range(max(b - r, 0), min(b + r + 1, w)):
                        if G[y, x, c, 6] == 0:
                            continue
                        g = t * ((x - b) ** 2 + (y - a) ** 2)
                        if d0 > 0:
                            v = math.log(G[y, x, c, 7] / G[y, x, c, 6] / d0) / 0.35; g -= v * v
                        g = math.exp(g)
                        for k in range(6):
                            s[k] += g * G[y, x, c, k]
                for k in range(3):
                    O[a, b, c, k] = s[k] / s[3 + k] if s[3 + k] > 1e-6 else -1.0


@njit(inline="always", **_F)
def _lerp(O, q, y, x, body, k):
    """Bilinear look-up in the cells, without the empty ones; body = share of the first layer."""
    v = (y + 0.5) / q - 0.5; u = (x + 0.5) / q - 0.5; j = int(math.floor(v)); i = int(math.floor(u)); fv = v - j; fu = u - i; s = t = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                o = O[min(max(j + a, 0), O.shape[0] - 1), min(max(i + b, 0), O.shape[1] - 1), c, k]
                if o >= 0:
                    w = ((fv if a else 1 - fv) * (fu if b else 1 - fu) + 1e-6) * ((1 - body if c else body) + 1e-6); s += w * o; t += w
    return s / t if t > 0 else 0.0


@njit(**_P)
def _over(base, sun, Q, TL, far, st, T, S, O, q, alpha, rgb, R, out):
    """Put the cloud over the picture: every surface of a pixel gets its own shadow and its own mist. Where a sharp silhouette
    mixes two surfaces in one pixel, their colours are first told apart with the help of the clean pixels next to it.
    T = share of the beam per surface; S = the soft light below the cloud, which falls like skylight: it casts no sharp shadows, so
    it goes with the skylight part of the picture times the ratio of sunlight to skylight round about (O)."""
    H, W, _ = Q.shape
    for y_ in prange(H):
        y = np.int64(y_); n = st[y]; N1 = np.empty(6); N2 = np.empty(6); ts = np.empty(4); so = np.empty(4); cb = np.empty(4)
        for x in range(W):
            for i in range(4):
                ts[i] = 1.0; so[i] = 0.0; cb[i] = _body(Q[y, x, 2 * i + 1])
                if Q[y, x, 2 * i] > 0.02 and Q[y, x, 2 * i + 1] < far:
                    ts[i] = T[n]; so[i] = S[n]; n += 1
            m = 0.0; b1 = 0
            for i in range(4):
                m += Q[y, x, 2 * i] * TL[y, x, i]
                if Q[y, x, 2 * i] > Q[y, x, 2 * b1]:
                    b1 = i
            K = min((1.0 - alpha[y, x]) / m, 1.0) if m > 1e-4 else 0.0
            b2 = 0 if b1 != 0 else 1
            for i in range(4):
                if i != b1 and Q[y, x, 2 * i] > Q[y, x, 2 * b2]:
                    b2 = i
            c1 = Q[y, x, 2 * b1]; c2 = Q[y, x, 2 * b2]; done = False
            if c2 > 0.03 and (abs(ts[b1] - ts[b2]) > 0.03 or abs(so[b1] - so[b2]) > 0.03 or abs(TL[y, x, b1] - TL[y, x, b2]) > 0.03):
                w1 = w2 = 0.0; N1[:] = 0; N2[:] = 0
                for a in range(max(y - R, 0), min(y + R + 1, H)):
                    for b in range(max(x - R, 0), min(x + R + 1, W)):
                        w = 1.0 / (1 + (a - y) ** 2 + (b - x) ** 2)
                        if Q[a, b, 2 * b1] > 0.97:
                            w1 += w
                            for k in range(3):
                                N1[k] += w * max(base[a, b, k] - sun[a, b, k], 0.0); N1[3 + k] += w * sun[a, b, k]
                        elif Q[a, b, 2 * b2] > 0.97:
                            w2 += w
                            for k in range(3):
                                N2[k] += w * max(base[a, b, k] - sun[a, b, k], 0.0); N2[3 + k] += w * sun[a, b, k]
                if w1 > 0 or w2 > 0:
                    done = True; s_ = c1 + c2; f1 = c1 / s_; f2 = c2 / s_
                    for k in range(3):
                        o = 0.0; p_s = sun[y, x, k]; p_b = max(base[y, x, k] - p_s, 0.0)          # u = sky light, v = sunlight: apart, so that no shadow can go below black
                        if w1 > 0 and w2 > 0:
                            u1, u2, v1, v2 = N1[k] / w1, N2[k] / w2, N1[3 + k] / w1, N2[3 + k] / w2
                            u1, u2 = _part(p_b, f1, f2, u1, u2); v1, v2 = _part(p_s, f1, f2, v1, v2)
                        elif w1 > 0:
                            u1, v1 = min(N1[k] / w1, p_b / f1), min(N1[3 + k] / w1, p_s / f1); u2 = (p_b - f1 * u1) / f2; v2 = (p_s - f1 * v1) / f2        # never more light than the pixel has
                        else:
                            u2, v2 = min(N2[k] / w2, p_b / f2), min(N2[3 + k] / w2, p_s / f2); u1 = (p_b - f2 * u2) / f1; v1 = (p_s - f2 * v2) / f1
                        if so[b1] > 0.002:
                            u1 *= 1.0 + so[b1] * _lerp(O, q, y, x, cb[b1], k)
                        if so[b2] > 0.002:
                            u2 *= 1.0 + so[b2] * _lerp(O, q, y, x, cb[b2], k)
                        o = f1 * (u1 + v1 * ts[b1]) * TL[y, x, b1] + f2 * (u2 + v2 * ts[b2]) * TL[y, x, b2]
                        out[y, x, k] = o * K + rgb[y, x, k]
            if not done:
                a = b = 0.0; soft = False
                for i in range(4):
                    w = Q[y, x, 2 * i] * TL[y, x, i]; a += w; b += w * (1.0 - ts[i]); soft = soft or (w > 0.02 and so[i] > 0.002)
                for k in range(3):
                    o = max(base[y, x, k] * a - sun[y, x, k] * b, 0.0)
                    if soft:
                        g = 0.0
                        for i in range(4):
                            w = Q[y, x, 2 * i] * TL[y, x, i]
                            if w > 0.02 and so[i] > 0.002:
                                g += w * so[i] * _lerp(O, q, y, x, cb[i], k)
                        o += g * max(base[y, x, k] - sun[y, x, k], 0.0)
                    out[y, x, k] = o * K + rgb[y, x, k]


def composite(frame, cam4x4, base, sun, depth, dist=None, scene=None, cfg=None, far=45.0):
    """base = the picture without snow in the air (sun + sky + distance haze), sun = its direct sunlight part.
    Returns the picture with the cloud, its shadow and the glitter, and how much of the sun disc is still visible."""
    H, W = depth.shape; sun = np.ascontiguousarray(sun, np.float32); base = np.ascontiguousarray(base, np.float32); o = render(frame, cam4x4, depth, scene, cfg, dist, sun, base); M = np.asarray(cam4x4, np.float64)
    if o["cloud"].empty:
        return np.maximum(base, 0) * (1.0 - o["alpha"])[..., None] + o["rgb"] + o["glints"], o["sun_seen"]
    Q = o["layers"]; n = np.zeros(H, np.int64); _surfaces(Q, far, n); st = np.concatenate([[0], np.cumsum(n)])
    P = np.empty((int(st[-1]), 3), np.float64); _points(Q, M[:3, :3].copy(), M[:3, 3].copy(), _tab[W][3], far, st, P)
    T, S = o["sun_T"](P, parts=True); out = np.empty((H, W, 3), np.float32); q = max(W // 240, 1); G = np.zeros((-(-H // q), -(-W // q), 2, 8), np.float32); O = np.empty(G.shape[:3] + (3,), np.float32)
    _suncells(base, sun, Q, q, G); _sunround(G, W / 3.0 / q, O)
    _over(base, sun, Q, o["through"], far, st, T, S, O, q, o["alpha"], o["rgb"], 3 if W > 1200 else 2, out)
    out += o["glints"]
    return out, o["sun_seen"]


def chunks(frame):
    """The biggest pieces of snow in the air or rolling on the surface: positions (n, 3), radii (n,), quaternions (n, 4)."""
    d = D.load(frame); n = len(d["ki"]); i = d["ki"].astype(np.int64)
    h = np.array([[_hash(int(a), 301 + k) for k in range(3)] for a in i], np.float64).reshape(n, 3) / 2 ** 32
    z = 2 * h[:, 0] - 1; s = np.sqrt(1 - z * z); p = 2 * np.pi * h[:, 1]; ax = np.stack([s * np.cos(p), s * np.sin(p), z], -1)
    a = d["ka"] + 2 * np.pi * h[:, 2]
    q = np.concatenate([np.cos(a / 2)[:, None], ax * np.sin(a / 2)[:, None]], 1)
    return d["kp"].astype(np.float64), d["kr"].astype(np.float64), q


def lens(frame, width=C.W, height=C.H):
    from spray import droplets
    return droplets.lens(frame, width, height)


def apply_lens(frame, picture):
    from spray import droplets
    return droplets.apply(frame, picture)
