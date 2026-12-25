"""Snow ghosts and young firs under new snow, built from their boughs.

  python src/trees/ghosts.py gen <variant|all> [...]      -> assets/trees_cache/<variant>.npz, same format as build.py's gen
  then tools/ghosts_far.py calib: puts the width of levels 2 and 3 into these files and their frost into assets/trees_calib.json

Every bough hangs from the stem and carries its own tongue of snow: one level set per bough, thick where the bough turns down,
thin at the rim, with fingers where single shoots end. The tongues are laid over each other from the foot to the top, and each one
keeps a narrow gap to what lies under it, so there are dark creases with needles in them instead of one closed skin. Some shoots
carry nothing. Rime lumps come last, smooth caps where fresh snow lies on top.

The forest is planted against the outlines of the first version. assets/ghosts_hull.npz (tools/ghosts_hull.py) holds them as a
distance grid; no height band of any level reaches more than 3 cm further out than it did. Heights, stems and radii in the meta data stay those of the first version."""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
_lib = os.path.join(os.path.dirname(os.path.dirname(HERE)), "pylib")
if os.path.isdir(_lib) and _lib not in sys.path:
    sys.path.append(_lib)

import numpy as np                              # noqa: E402
from numba import njit, prange                  # noqa: E402
from shared import noise as N                   # noqa: E402
from trees import build, geom, grow, simplify   # noqa: E402
from trees import grow as G                     # noqa: E402
from trees import snowfall as SF                # noqa: E402

_F = dict(fastmath=True, cache=True)
ASSETS, CACHE = build.ASSETS, build.CACHE
_t0 = time.time()


def log(*a):
    print(f"[{time.time() - _t0:7.1f}s]", *a, flush=True)


def S(H, r0, **k):
    return dict(dict(H=H, r0=r0, lean=0.02, lean_az=1.0, wob=0.022, top_len=1.0, top_bend=0.4, top_az=2.0), **k)


# ------------------------------------------------------------------------------------------ variants
# pairs are values at the foot and at the top. step: distance between rings of boughs, wide: width of a tongue, over: how much the
# tongues of a ring overlap, big / tiny: share of very large and of small ones, e0 / e1: elevation of a bough at the stem and at its
# end (degrees), reach: how far towards the outline the boughs go, waist: how much that swells and shrinks round the tree, dark: share
# of the crown where the boughs have lost their snow and the needles show, thick: half thickness of the snow, lift: how far it lies
# above the shoots (at the shoulder, at the rim), gap: width of the dark gap under a tongue, closed: share without a gap, bare: share of
# shoots without snow, poke: share of shoots whose ends stick out, skirt: height of the open skirt at the foot, lump: height and size of
# the rime lumps, thin: how much thinner the snow is at the rim, pit: share and spacing of small holes, core: rime
# packed inside (closes gaps up to twice the first value, set back by the second, the third is the share left open), hoar: rime on the needles, iso: level 2 gets more snow below 1,
# far: size of the snow shingles of level 3, near: distance at which the camera passes.

GHOST = dict(h=0.0125, wind=(0.35, 0.1), start=0.12, fine=0.85, hang=0.6, step=(0.27, 0.13), wide=(0.44, 0.20), over=1.30, big=0.14, tiny=0.30, e0=(8., 12.), e1=(-80., -56.),
             reach=(0.92, 1.06), waist=0.26, dark=0.21, skip=0.05, thick=(0.062, 0.044), lift=(1.10, 0.55), blend=0.013, gap=(0.046, 0.028), closed=0.20, bare=(0.27, 0.10), poke=0.26,
             skirt=0.45, thin=0.56, lump=(0.015, 0.070, 0.0055, 0.032), pit=(0.62, 0.125), core=(0.12, 0.045, 0.46), hoar=(2.4, 0.07), droop=2.0, fill=3, frost=(0.34, 0.50), near=3.0, n_snow=330000, n_needles=70000, n1=(50000, 13000), n2=(5300, 1700),
             crumbs=(1000, 500, 160), drips=60, tiers=8, twig=0.0026, iso=1.0, far=1.4)
SMALL = dict(GHOST, h=0.0100, start=0.05, fine=0.72, hang=0.35, step=(0.23, 0.13), wide=(0.33, 0.14), over=1.05, big=0.08, tiny=0.30, e0=(4., 26.), e1=(-70., -28.), waist=0.18,
             dark=0.12, thick=(0.050, 0.030), lift=(1.25, 0.95), blend=0.011, gap=(0.042, 0.026), closed=0.16, bare=(0.19, 0.12), poke=0.62, skirt=0.25, thin=0.46, lump=(0.0095, 0.050, 0.0046, 0.022), pit=(0.20, 0.110), core=(0.10, 0.032, 0.14), hoar=(2.4, 0.05),
             droop=1.6, frost=(0.20, 0.40), near=2.6, n_snow=190000, n_needles=100000, n1=(29000, 18000), n2=(2900, 1900), crumbs=(900, 700, 140), drips=45, tiers=6, twig=0.0022, iso=1.0, far=1.55)

VARIANTS = {
    # two old spires grown together, broad blankets low down, a dark gully between the stems
    "ghost_0": dict(GHOST, seed=900, n_snow=420000, stems=[S(8.6, 0.12, lean=0.03, top_len=1.2, top_bend=1.2, wob=0.04), S(6.6, 0.09, x0=-0.55, y0=0.25, lean=0.05, lean_az=3.0, top_len=1.0, top_bend=0.9)],
                    R=(0.95, 0.75), near=4.3, wide=(0.74, 0.30), big=0.22, tiny=0.34, step=(0.40, 0.17), over=1.22, thick=(0.076, 0.052), waist=0.34, dark=0.24, gap=(0.060, 0.034), far=1.5),
    # a narrow leaning column with a bent top, long hanging tongues
    "ghost_1": dict(GHOST, seed=910, stems=[S(5.4, 0.085, lean=0.06, lean_az=0.3, top_len=1.1, top_bend=1.7, top_az=0.4, wob=0.05)], R=(0.85,), wide=(0.50, 0.24), step=(0.30, 0.15), thick=(0.066, 0.046), waist=0.30, dark=0.23),
    # low and heavy, a big and a small one, thick caps, much rime
    "ghost_2": dict(GHOST, seed=920, stems=[S(3.3, 0.06, lean=0.10, lean_az=0.2, top_len=0.9, top_bend=1.5, top_az=0.2, wob=0.06),
                                            S(2.3, 0.045, x0=0.6, y0=0.35, lean=0.1, lean_az=0.8, top_len=0.7, top_bend=1.4, top_az=0.3)], R=(0.72, 0.55),
                    n_snow=300000, n_needles=45000, wide=(0.42, 0.26), big=0.24, thick=(0.070, 0.056), lump=(0.017, 0.075, 0.0065, 0.034), closed=0.22, dark=0.25, waist=0.30, pit=(0.45, 0.125), core=(0.12, 0.045, 0.33)),
    # slender, open rings, much green
    "small_0": dict(SMALL, seed=800, stems=[S(4.6, 0.055, lean=0.05, top_len=0.6, top_bend=1.0)], R=(0.90,), near=3.9, n_snow=230000, step=(0.27, 0.14), dark=0.16, over=0.95, core=(0.10, 0.034, 0.24)),
    # full and regular
    "small_1": dict(SMALL, seed=810, stems=[S(3.1, 0.042, lean=0.08, lean_az=2.2, top_len=0.6, top_bend=1.3)], R=(0.80,), near=2.0),
    # loaded on one side, the leader bent over
    "small_2": dict(SMALL, seed=820, stems=[S(2.1, 0.030, lean=0.10, lean_az=4.0, top_len=0.5, top_bend=1.6)], R=(0.72,), near=2.4, thick=(0.055, 0.036), big=0.18, waist=0.24, iso=0.62),
    # half buried, two shoots
    "small_3": dict(SMALL, seed=830, stems=[S(1.35, 0.022, lean=0.05, top_len=0.35, top_bend=1.2), S(0.9, 0.016, x0=0.42, y0=-0.2, lean=0.1, lean_az=5.5, top_len=0.3)], R=(0.56, 0.36), near=2.2,
                    n_snow=165000, step=(0.19, 0.12), wide=(0.32, 0.15), poke=0.60, tiny=0.25, iso=0.62),
}


def mix(ab, k):
    return ab[0] + (ab[1] - ab[0]) * k


# --------------------------------------------------------------------------------------------- outline

EASE = 0.045      # boughs may leave the old outline by this much where it was notched; fit() then holds the reach of every height band


class Hull:
    """Signed distance (m, negative inside) to the outline of the first version of a tree."""

    def __init__(self, name):
        z = np.load(os.path.join(ASSETS, "ghosts_hull.npz")); self.h = float(z["h"]); self.o = z[name + "_o"]; self.d = z[name + "_d"].astype(np.float32) * 0.01 - EASE

    def __call__(self, p):
        q = np.asarray(p, float).reshape(-1, 3); r = SF.sample(self.d, q, *self.o, self.h)
        i = np.floor((q - self.o) / self.h).astype(int); out = ((i < 1) | (i >= np.array(self.d.shape) - 1)).any(1)
        return np.where(out, np.where(q[:, 2] < self.o[2] + 2 * self.h, -1.0, 1.0), r)


    def middle(self, st, reach=0.45):
        """Middle and top of the outline around a stem: arrays z, x, y."""
        nx, ny, nz = self.d.shape; X, Y = np.meshgrid(self.o[0] + (np.arange(nx) + 0.5) * self.h, self.o[1] + (np.arange(ny) + 0.5) * self.h, indexing="ij"); out = []
        x, y = st[-1, :2]; k0 = int((st[-1, 2] - 1.6 - self.o[2]) / self.h)
        x, y = [np.interp(self.o[2] + (k0 + 0.5) * self.h, np.maximum.accumulate(st[:, 2]), st[:, c]) for c in (0, 1)]
        for k in range(max(k0, 0), nz):
            a = (self.d[:, :, k] < 0) & ((X - x) ** 2 + (Y - y) ** 2 < reach * reach)
            if a.sum() < 6:
                break
            x, y = X[a].mean(), Y[a].mean(); out.append((self.o[2] + (k + 0.5) * self.h, x, y))
        return np.array(out).T


# ---------------------------------------------------------------------------------------------- boughs

def lead(st, hull, cap):
    """The upper part of a stem is led through the middle of the outline, its snow cap ends where the first version ended."""
    z, x, y = hull.middle(st); n = 21; kern = np.hanning(n + 2)[1:-1]; kern /= kern.sum(); st = st.copy()
    x, y = [np.convolve(np.pad(a, n // 2, mode="edge"), kern, "valid") for a in (x, y)]; top = z[-1] - cap
    k = st[:, 2].argmax(); up = top - st[k, 2]; s = st[:, 4]; st[:, 2] += up * np.clip((s - s[k] + 1.4) / 1.4, 0, 1) ** 1.5
    w = np.clip((s - s[-1] + 1.5) / 0.9, 0, 1); w = w * w * (3 - 2 * w)
    for c, a in ((0, x), (1, y)):
        st[:, c] += w * (np.interp(st[:, 2], z, a) - st[:, c])
    st[1:, 4] = st[0, 4] + np.cumsum(np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1))
    return st


def path(e0, e1, tu, k=20):
    """Shape of a bough of length 1 in its vertical plane, as grow.branch bends it."""
    s = (np.arange(k) + 0.5) / k; w = s ** 0.75; e = e0 + (e1 - e0) * (w * w * (3 - 2 * w)) + tu * np.clip((s - 0.6) / 0.4, 0, None) ** 2
    return np.cumsum(np.cos(e)) / k, np.cumsum(np.sin(e)) / k


def boughs(P, stems, hull):
    """All boughs of a tree: segments and a table (height on the stem, azimuth, length, dumped, dead, relative height, number, snow)."""
    out = np.empty((900000, grow.NC), np.float32); n, bid, tab = 0, 0, []
    for i, (st, R) in enumerate(zip(stems, P["R"])):
        rng = np.random.default_rng(P["seed"] + 101 * i + 7); top = st[-1, 4]; az = rng.uniform(0, 6.283); s = P["start"] * (0.8 if i else 1.0)

        def add(s, a, wide, reach, snow, small=False):
            nonlocal n, bid
            u = max(s, 0.0) / top; k = u ** 1.3; pos, _, rs = grow.at(st, s); c, q = math.cos(a), math.sin(a)
            e0 = math.radians(mix(P["e0"], k) + rng.normal(0, 9)); e1 = math.radians(max(mix(P["e1"], k) + rng.normal(0, 8), -84.0)); tu = math.radians(rng.uniform(0, 14))
            floor = rng.uniform(0.02, 0.16) if rng.random() < P["hang"] else -0.20; far = 2.2 * R * (1 - u) ** 0.6 + 0.20
            for _ in range(8):                                  # a bough that meets the ground too early is held up by the snow: flatter
                x, z = path(e0, e1, tu); L = 0.10; low = False
                while L < far:
                    p = pos + np.stack([x[7:] * c, x[7:] * q, z[7:]], 1) * (L + 0.03)
                    low = p[-1, 2] < floor
                    if low or hull(p).max() > -0.008 - 0.30 * mix(P["thick"], k):
                        break
                    L += 0.03
                if not low or e1 > math.radians(-12):
                    break
                e1 += math.radians(9); e0 = max(e0, e1 - 0.2)
            L = max(L * reach, 0.12)
            hw = 0.5 * max(wide, 0.40 * L) * math.exp(rng.normal(0, 0.16)); rad = 0.0030 + 0.0062 * L
            n = grow.branch(out, n, pos + 0.5 * rs * np.array([c, q, 0]), a, e0, e1, tu, L, rng.normal(0, 0.22), min(hw / L, 0.75), 0.06 if small or L < 0.5 else 0.16, bid, rad,
                            P["droop"] * rng.uniform(0.7, 1.3), False, 1.0, 0.024, P["fine"], int(rng.integers(1, 2 ** 31 - 1)))
            tab.append((s, a, L, 0, 0, u, bid, snow)); bid += 1

        while s < top - 0.05:
            u = max(s, 0) / top; k = u ** 1.2; step, wide = mix(P["step"], k), mix(P["wide"], k); p, _, _ = grow.at(st, s)
            aa = np.arange(12) * math.pi / 6; rr = np.arange(0.05, 1.6 * R, 0.05)
            d = hull((p + np.stack([np.outer(rr, np.cos(aa)), np.outer(rr, np.sin(aa)), np.full((len(rr), 12), -0.35 * R * (1 - u))], -1)).reshape(-1, 3)).reshape(len(rr), 12) < 0
            r = rr[np.clip(d.argmin(0) - 1, 0, None)].mean()
            m = max(3, int(round(6.283 * 0.72 * r / wide * P["over"]))); az += 2.4
            for j in range(m):
                if rng.random() < P["skip"]:
                    continue
                size = rng.random(); big, tiny = size > 1 - P["big"], size < P["tiny"]; a = az + 6.283 * (j + rng.normal(0, 0.17)) / m; c, q = math.cos(a), math.sin(a); sb = min(s + rng.uniform(-0.55, 0.55) * step, top - 0.03)
                swell = 0.5 + 0.95 * N.n3(0.75 * r * c / 0.55, 0.75 * r * q / 0.55, sb / 0.75, P["seed"] + 21); hollow = 0.5 + 0.95 * N.n3(r * c / 0.36, r * q / 0.36, sb / 1.1, P["seed"] + 22) + 0.10 * (0.5 - u)
                reach = rng.uniform(*P["reach"]) * (1.0 - P["waist"] * float(np.clip(1.15 - swell, 0, 1)) * (1 - 0.5 * u)); snow = rng.uniform(0.75, 1.2)
                if hollow > 1 - 1.55 * P["dark"] and u < 0.93:       # the snow has slid off here
                    add(sb, a, wide * 0.9, reach * 0.80, rng.uniform(0.0, 0.42)); continue
                add(sb, a, wide * (rng.uniform(1.4, 1.9) if big else rng.uniform(0.5, 0.7) if tiny else rng.uniform(0.85, 1.15)), reach * (1.08 if big else 0.86 if tiny else 1.0), snow * (1.30 if big else 0.85 if tiny else 1.0))
            for j in range(P["fill"] if u < 0.85 else 0):       # short inner sprays, hardly any snow on them
                add(min(s + rng.uniform(-0.5, 0.5) * step, top - 0.05), rng.uniform(0, 6.283), 0.8 * wide, rng.uniform(0.30, 0.60), rng.uniform(0.0, 0.7), True)
            s += step * rng.uniform(0.8, 1.2)
        k0, k1 = int(np.searchsorted(st[:, 4], top - min(0.5, 0.14 * top))), len(st) - 1
        for j in range(k0, k1):                                 # the leader
            o = out[n]; o[:3], o[3:6], o[6:9] = st[j, :3], st[j + 1, :3], (1, 0, 0)
            o[G.RAD], o[G.NEED], o[G.TIP], o[G.ORD], o[G.BID], o[G.S], o[G.NLEN], o[G.RND], o[G.SHOOT], o[G.RIM] = st[j, 3], 1.0, j == k1 - 1, 1, bid, 1, 0.024, rng.random(), n, 0
            n += 1
        tab.append((top, 0, 0.5, 0, 0, 1.0, bid, 1.0)); bid += 1
    return out[:n].copy(), np.array(tab, np.float64), bid


# ------------------------------------------------------------------------------------------------ snow

@njit(parallel=True, **_F)
def weigh(seg, thick, bare0, poke, lift, skirt, thin, wx, wy, seed, H):
    """What each piece of shoot carries: radius of its snow (0: none) and where the centre of that snow lies."""
    n = len(seg); r = np.zeros(n); c = np.zeros((n, 3)); wl = math.sqrt(wx * wx + wy * wy) + 1e-9
    for q in prange(n):
        s = seg[q]; b = int(s[G.BID]); x, y, z = 0.5 * (s[0] + s[3]), 0.5 * (s[1] + s[4]), 0.5 * (s[2] + s[5]); ux, uy, uz = s[6], s[7], s[8]
        rim = s[G.RIM]; flat = max(uz, 0.0)
        t = thick[b] * (1.0 - thin * rim ** 1.3) * (1.0 + 0.30 * N.n3(x / 0.24, y / 0.24, z / 0.24, seed + 1) + (0.18 + 0.30 * rim) * N.n3(x / 0.09, y / 0.09, z / 0.09, seed + 2)) * (0.84 + 0.36 * flat)
        w = -(ux * wx + uy * wy) / wl; t *= 1.0 + 0.12 * w
        if s[G.ORD] > 2.5:
            t *= 0.86
        # patches where the shoots have lost their snow: low down and on the lee side more than elsewhere, never on the shoulders
        k = min(max(z / H, 0.0), 1.0); share = bare0[0] + (bare0[1] - bare0[0]) * k ** 0.7; share *= 1.0 - 0.45 * w; foot = 1.0 - N.smoothstep(0.35 * skirt, skirt, z)
        share += 0.26 * foot; t *= 1.0 - 0.25 * foot
        v = 0.5 + 0.62 * N.n3(x / 0.30, y / 0.30, z / 0.24, seed + 3) + 0.30 * N.n3(x / 0.10, y / 0.10, z / 0.10, seed + 4) + 0.16 * (1.0 - rim) + 0.20 * flat
        if s[G.S] >= 1.0 and rim == 0.0:                                       # the leader: a stack of small caps
            r[q] = 0.88 * thick[b] * (1.0 + 0.55 * N.n3(x / 0.2, y / 0.2, z / 0.085, seed + 7)); c[q, 0] = x; c[q, 1] = y; c[q, 2] = z + 0.2 * r[q]
            continue
        t *= N.smoothstep(share, share + 0.16, v)
        if s[G.ORD] > 1.5 and N.rnd(int(s[G.SHOOT]), 5, 1, seed) < poke + 0.3 * foot:       # the end of this shoot sticks out
            lim = 0.62 + 0.30 * N.rnd(int(s[G.SHOOT]), 6, 1, seed); t *= 1.0 - N.smoothstep(lim, lim + 0.10, rim)
        if t < 0.013:
            continue
        o = t * (lift[0] + (lift[1] - lift[0]) * rim * rim)
        r[q] = t; c[q, 0] = x + ux * o; c[q, 1] = y + uy * o; c[q, 2] = z + uz * o + 0.30 * t * flat
    return r, c


@njit(parallel=True, **_F)
def _splat(loc, c, r, a, b, k, x0, y0, z0, h):
    nx, ny, nz = loc.shape
    for i in prange(nx):
        x = x0 + (i + 0.5) * h
        for q in range(a, b):
            if r[q] <= 0.0:
                continue
            m = r[q] + 4.5 * k; dx = x - c[q, 0]
            if abs(dx) >= m:
                continue
            e = math.sqrt(m * m - dx * dx)
            for j in range(max(int((c[q, 1] - e - y0) / h), 0), min(int((c[q, 1] + e - y0) / h) + 1, ny)):
                dy = y0 + (j + 0.5) * h - c[q, 1]; d2 = dx * dx + dy * dy
                if d2 >= m * m:
                    continue
                g = math.sqrt(m * m - d2)
                for l in range(max(int((c[q, 2] - g - z0) / h), 0), min(int((c[q, 2] + g - z0) / h) + 1, nz)):
                    dz = z0 + (l + 0.5) * h - c[q, 2]
                    loc[i, j, l] += math.exp(-(math.sqrt(d2 + dz * dz) - r[q]) / k)


@njit(parallel=True, **_F)
def _lay(D, own, loc, b, i0, j0, l0, ox, oy, oz, h, k, gap, closed, soft, seed):
    """Lay the tongue of bough b over what is there: first a gap is cut into what lies below, then the two are joined."""
    nx, ny, nz = loc.shape
    for i in prange(nx):
        for j in range(ny):
            for l in range(nz):
                v = loc[i, j, l]
                if v < 0.03:
                    continue
                I, J, L = i + i0, j + j0, l + l0; x, y, z = ox + (I + 0.5) * h, oy + (J + 0.5) * h, oz + (L + 0.5) * h
                d = -k * math.log(v) + 0.012 * N.n3(x / 0.13, y / 0.13, z / 0.13, seed + 13 * b)
                e = D[I, J, L]
                g = gap * (N.smoothstep(-0.55 + 1.1 * closed, 0.15 + 1.1 * closed, 0.75 * N.n3(x / 0.20, y / 0.20, z / 0.16, seed + 5) + 0.45 * N.n3(x / 0.07, y / 0.07, z / 0.07, seed + 6)))
                if g > 0.0 and g - d > e:
                    e = g - d
                if d < e:
                    own[I, J, L] = b
                m = max(soft - abs(d - e), 0.0) / soft
                D[I, J, L] = min(d, e) - m * m * soft * 0.25


def tongues(seg, tab, r, c, P, lo, dims, h):
    """Distance field (m, negative inside the snow) of all tongues and the bough each cell belongs to."""
    D = np.full(dims, 0.12, np.float32); own = np.full(dims, -1, np.int16); k = P["blend"]; b = seg[:, G.BID].astype(int)
    a0 = np.searchsorted(b, np.arange(len(tab))); a1 = np.searchsorted(b, np.arange(len(tab)), side="right")
    rng = np.random.default_rng(P["seed"] + 3); z = np.array([c[p:q, 2][r[p:q] > 0].mean() if (r[p:q] > 0).any() else -99 for p, q in zip(a0, a1)])
    for i in np.argsort(z + rng.normal(0, 0.02, len(z))):
        p, q = a0[i], a1[i]; w = r[p:q] > 0
        if not w.any():
            continue
        m = (r[p:q] + 4.5 * k)[w][:, None]; g0 = np.maximum(np.floor(((c[p:q][w] - m).min(0) - lo) / h).astype(int), 0); g1 = np.minimum(np.ceil(((c[p:q][w] + m).max(0) - lo) / h).astype(int) + 1, dims)
        if (g1 <= g0).any():
            continue
        loc = np.zeros(g1 - g0, np.float32); _splat(loc, c, r, p, q, k, *(lo + g0 * h), h)
        _lay(D, own, loc, int(i), *g0, *lo, h, k, mix(P["gap"], tab[i, 5]), P["closed"], 0.010, P["seed"])
    return D, own


@njit(parallel=True)
def edt(a, h):
    """Distance (metres) from every cell to the nearest marked cell."""
    f = np.where(a, 0.0, 1e12)
    for ax in range(3):
        g = f if ax == 0 else (f.transpose(1, 0, 2) if ax == 1 else f.transpose(2, 0, 1))
        n0, n1, n2 = g.shape
        for i in prange(n1):
            for j in range(n2):
                n = n0; v = np.zeros(n, np.int64); z = np.empty(n + 1); s = g[:, i, j].copy(); k = 0; z[0] = -1e18; z[1] = 1e18
                for q in range(1, n):
                    while True:
                        p = v[k]; t = ((s[q] + q * q) - (s[p] + p * p)) / (2.0 * (q - p))
                        if t <= z[k] and k > 0:
                            k -= 1
                        else:
                            break
                    if t <= z[k]:
                        v[0] = q; k = 0; z[1] = 1e18
                    else:
                        k += 1; v[k] = q; z[k] = t; z[k + 1] = 1e18
                k = 0
                for q in range(n):
                    while z[k + 1] < q:
                        k += 1
                    g[q, i, j] = (q - v[k]) ** 2 + s[v[k]]
    return np.sqrt(f) * h


@njit(parallel=True, **_F)
def _pack(D, own, E, R, rec, opened, ox, oy, oz, h, wx, wy, H, seed):
    nx, ny, nz = D.shape; a, b, c = E.shape; wl = math.sqrt(wx * wx + wy * wy) + 1e-9
    for i in prange(nx):
        X = min(max((i - 0.5) * 0.5, 0.0), a - 1.001); I = int(X); X -= I
        for j in range(ny):
            Y = min(max((j - 0.5) * 0.5, 0.0), b - 1.001); J = int(Y); Y -= J
            roof = 1e9                                                                          # height of the lowest tongue above this cell
            for l in range(nz - 1, -1, -1):
                z = oz + (l + 0.5) * h
                if D[i, j, l] < 0:
                    roof = z
                if D[i, j, l] < -0.02 or (z < 0.14 and roof - z > 0.45):                          # beside the tree the ground stays as it is
                    continue
                Z = min(max((l - 0.5) * 0.5, 0.0), c - 1.001); K = int(Z); Z -= K
                e = (((E[I, J, K] * (1 - X) + E[I + 1, J, K] * X) * (1 - Y) + (E[I, J + 1, K] * (1 - X) + E[I + 1, J + 1, K] * X) * Y) * (1 - Z)
                     + ((E[I, J, K + 1] * (1 - X) + E[I + 1, J, K + 1] * X) * (1 - Y) + (E[I, J + 1, K + 1] * (1 - X) + E[I + 1, J + 1, K + 1] * X) * Y) * Z)
                if e < R:
                    continue
                x, y = ox + (i + 0.5) * h, oy + (j + 0.5) * h; r = math.sqrt(x * x + y * y) + 0.05
                lee = (x * wx + y * wy) / (wl * r); k = 0.5 + 0.62 * N.n3(x / 0.30, y / 0.30, z / 0.26, seed + 1) + 0.25 * N.n3(x / 0.11, y / 0.11, z / 0.11, seed + 2) - 0.10 * lee + 0.10 * (z / H - 0.5)
                d = R + rec * (1.0 + 0.6 * N.n3(x / 0.12, y / 0.12, z / 0.12, seed + 3)) - e + 0.012 * N.n3(x / 0.045, y / 0.045, z / 0.045, seed + 4) + 0.35 * (1.0 - N.smoothstep(opened - 0.06, opened + 0.06, k))
                if d < D[i, j, l]:
                    m = max(0.012 - (D[i, j, l] - d), 0.0) / 0.012; D[i, j, l] = d - m * m * 0.003; own[i, j, l] = -1        # belongs to no bough


def pack(D, own, P, lo, h, wx, wy, H):
    """The inside of a loaded tree is packed with rime: gaps up to 2 R wide get a rough grey bottom, set back by rec from the surface.
    A share of them (opened) stays open down to the twigs, more of it low down and on the lee side."""
    R, rec, opened = P["core"]; a = D[: D.shape[0] // 2 * 2, : D.shape[1] // 2 * 2, : D.shape[2] // 2 * 2]
    a = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, a.shape[2] // 2, 2).mean((1, 3, 5)) < 0.004
    a[:, :, : max(int((0.02 - lo[2]) / (2 * h)), 0)] = True                                  # the ground is snow as well
    _pack(D, own, edt(edt(a, 2 * h) > R, 2 * h).astype(np.float32), R, rec, opened, *lo, h, wx, wy, H, P["seed"] + 60)


@njit(parallel=True, **_F)
def rime(D, H, ho, hh, ox, oy, oz, h, a1, w1, a2, w2, pit, pw, wx, wy, seed):
    """Lumps of rime on the faces, crisper to windward, broken undersides, smooth caps on top, deep little pits in flocks where the snow did
    not close over the shoots (pit: share of cells of width pw that hold one). Cuts at the outline. Returns cover 0-1."""
    nx, ny, nz = D.shape; f = np.zeros((nx, ny, nz), np.float32); wl = math.sqrt(wx * wx + wy * wy) + 1e-9; hx, hy, hz = H.shape
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for l in range(1, nz - 1):
                d = D[i, j, l]
                if d > 0.045:
                    continue
                x, y, z = ox + (i + 0.5) * h, oy + (j + 0.5) * h, oz + (l + 0.5) * h
                if d > -0.085:
                    gx, gy, gz = D[i + 1, j, l] - D[i - 1, j, l], D[i, j + 1, l] - D[i, j - 1, l], D[i, j, l + 1] - D[i, j, l - 1]; q = 1.0 / (math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-6)
                    up = gz * q; w = -(gx * wx + gy * wy) * q / wl
                    a = (1.0 - 0.72 * N.smoothstep(0.35, 0.80, up)) * (1.0 + 0.35 * w) * (1.0 + 0.30 * N.smoothstep(0.1, 0.6, -up))
                    c1 = 1.7 * abs(N.n3(x / w1, y / w1, z / w1, seed + 1)) - 0.45; c2 = 1.7 * abs(N.n3(x / w2, y / w2, z / w2, seed + 2)) - 0.45
                    d -= a * (a1 * c1 * (0.35 + 1.5 * N.smoothstep(-0.35, 0.55, N.n3(x / 0.45, y / 0.45, z / 0.35, seed + 4))) + a2 * c2) + 0.007 * N.n3(x / 0.17, y / 0.17, z / 0.17, seed + 3)
                    m = pit * (1.0 - 0.92 * N.smoothstep(0.15, 0.60, up)) * N.smoothstep(-0.05, 0.35, N.n3(x / 0.42, y / 0.42, z / 0.36, seed + 5))
                    if m > 0.02:
                        A, B, Q = int(math.floor(x / pw)), int(math.floor(y / pw)), int(math.floor(z / pw)); e = 9.0             # torn edges, no round holes
                        u, v, w = x + 0.017 * N.n3(x / 0.05, y / 0.05, z / 0.05, seed + 11), y + 0.017 * N.n3(x / 0.05, y / 0.05, z / 0.05, seed + 12), z + 0.013 * N.n3(x / 0.05, y / 0.05, z / 0.05, seed + 13)
                        for a in range(A - 1, A + 2):
                            for b in range(B - 1, B + 2):
                                for c in range(Q - 1, Q + 2):
                                    if N.rnd(a, b, c, seed + 6) > m:
                                        continue
                                    X, Y, Z = u - (a + N.rnd(a, b, c, seed + 7)) * pw, v - (b + N.rnd(a, b, c, seed + 8)) * pw, w - (c + N.rnd(a, b, c, seed + 9)) * pw
                                    n = (X * gx + Y * gy + Z * gz) * q; r = pw * (0.09 + 0.19 * N.rnd(a, b, c, seed + 10)); t = X * X + Y * Y + 2.2 * Z * Z - n * n
                                    e = min(e, math.sqrt(max(t, 0.0) + 0.12 * n * n) - r)
                        m = max(0.012 - abs(d + e), 0.0) / 0.012; d = max(d, -e) + m * m * 0.003
                X, Y, Z = (x - ho[0]) / hh - 0.5, (y - ho[1]) / hh - 0.5, (z - ho[2]) / hh - 0.5; a, b, c = int(math.floor(X)), int(math.floor(Y)), int(math.floor(Z))
                if c >= 0:
                    e = 1.0
                    if 0 <= a < hx - 1 and 0 <= b < hy - 1 and c < hz - 1:
                        X -= a; Y -= b; Z -= c
                        e = (((H[a, b, c] * (1 - X) + H[a + 1, b, c] * X) * (1 - Y) + (H[a, b + 1, c] * (1 - X) + H[a + 1, b + 1, c] * X) * Y) * (1 - Z)
                             + ((H[a, b, c + 1] * (1 - X) + H[a + 1, b, c + 1] * X) * (1 - Y) + (H[a, b + 1, c + 1] * (1 - X) + H[a + 1, b + 1, c + 1] * X) * Y) * Z)
                    e -= 0.004; m = max(0.03 - abs(d - e), 0.0) / 0.03; d = max(d, e) + m * m * 0.0075
                f[i, j, l] = min(max(0.5 - d / (2.4 * h), 0.0), 1.0)
    return f


@njit(parallel=True, **_F)
def _voxels(grid, own, f, bg):
    for i in prange(grid.shape[0]):
        for j in range(grid.shape[1]):
            for l in range(grid.shape[2]):
                if f[i, j, l] > 0.5 and grid[i, j, l] != SF.WOOD:
                    grid[i, j, l] = SF.SNOW; bg[i, j, l] = own[i, j, l]


# ------------------------------------------------------------------------------------------------- fit

def shadow(v, f, H, bands=20, c=0.03, sides=8):
    """Mean width of the silhouette (m) and largest distance from the foot, per height band."""
    v = v.astype(float); q = v[f]; q = q[q[:, :, 2].max(1) > 0]; p = np.concatenate([q[:, 0], q[:, 1], q[:, 2], q.mean(1), q[:, :2].mean(1), q[:, 1:].mean(1)]); p = p[p[:, 2] >= 0]
    k = np.minimum((p[:, 2] / H * bands).astype(int), bands - 1); w = np.zeros(bands); l = np.floor(p[:, 2] / c).astype(int); rows = np.bincount(np.minimum((np.arange(int(H / c) + 1) * c / H * bands).astype(int), bands - 1), minlength=bands)
    for t in np.arange(sides) * math.pi / sides:
        u = np.floor((p[:, 0] * math.cos(t) + p[:, 1] * math.sin(t) + 5) / c).astype(int); m = np.zeros((400, 340), bool); m[np.clip(u, 0, 399), np.clip(l, 0, 339)] = True
        z = np.nonzero(m); w += np.bincount(np.minimum((z[1] * c / H * bands).astype(int), bands - 1), minlength=bands) * c / rows / sides
    return w, reach(v, H, bands)


def reach(v, H, bands=20):
    """Largest distance from the foot per height band (bands overlap by 2 cm)."""
    r = np.hypot(v[:, 0], v[:, 1]); return np.array([r[(v[:, 2] >= i / bands * H - 0.02) & (v[:, 2] < (i + 1) / bands * H + 0.02)].max(initial=0) for i in range(bands)])


def fit(name, lod, hull):
    """Height and width of the first version for all levels: the top is moved by a few cm, bands that came out narrow are widened by up
    to a sixth, never more than 2 cm past the reach the first version had in that band."""
    z = np.load(os.path.join(ASSETS, "ghosts_hull.npz")); top, w0, r0 = z[name + "_top"], z[name + "_w"], z[name + "_r"]; H = float(top[0]); g0 = H - float(lod[0]["v"][:, 2].max())
    for l, p in lod.items():
        q = p["v"][:, 2]; g = float(top[l] - q.max()) / np.clip((q.max() - H + 1.2) / 1.2, 0.3, 1.2) ** 1.5 if l > 1 else g0; p["v"][:, 2] = q + g * np.clip((q - H + 1.2) / 1.2, 0, 1.2) ** 1.5
    n = len(w0); zc = (np.arange(n) + 0.5) / n * H; hz = hull.o[2] + (np.arange(hull.d.shape[2]) + 0.5) * hull.h; X, Y = [hull.o[a] + (np.arange(hull.d.shape[a]) + 0.5) * hull.h for a in (0, 1)]
    ins = hull.d < 0; num = np.maximum(ins.sum((0, 1)), 1); mx, my = (ins * X[:, None, None]).sum((0, 1)) / num, (ins * Y[None, :, None]).sum((0, 1)) / num; ok = ins.any((0, 1)); ker = np.hanning(17); ker /= ker.sum()
    mx, my = [np.convolve(np.pad(np.interp(hz, hz[ok], a[ok]), 8, mode="edge"), ker, "valid") for a in (mx, my)]
    w1, r1 = shadow(lod[0]["v"], lod[0]["f"], H, n); k = np.clip(1.02 * w0 / np.maximum(w1, 0.05), 1.0, 1.16); k = np.convolve(np.pad(k, 1, mode="edge"), (0.25, 0.5, 0.25), "valid")

    def wide(v, k):
        a = np.interp(v[:, 2], zc, k); x, y = np.interp(v[:, 2], hz, mx), np.interp(v[:, 2], hz, my); u = v.copy(); u[:, 0] = x + (v[:, 0] - x) * a; u[:, 1] = y + (v[:, 1] - y) * a; return u

    for _ in range(40):
        r = reach(wide(lod[0]["v"], k), H, n); far = np.maximum(r - r0 - 0.020, 0)
        if far.max() <= 0:
            break
        far = np.maximum(far, 0.6 * np.maximum(np.r_[far[1:], 0], np.r_[0, far[:-1]])); k -= 1.1 * far / np.maximum(r, 0.2)
    w2, r2 = shadow(wide(lod[0]["v"], k), lod[0]["f"], H, n)
    for p in lod.values():
        p["v"] = wide(p["v"], k).astype(np.float32)
    v = hold(lod[1]["v"], name, 1); m = np.hypot(*(v - lod[1]["v"])[:, :2].T); lod[1]["v"] = v; log("level 1: tips pulled in", int((m > 5e-4).sum()), "of", len(m), "by at most cm", round(100 * float(m.max()), 1))
    log("fit: top moved by mm", round(1000 * g0), "| width against the first version", round(float(w1.sum() / w0.sum()), 3), "->", round(float(w2.sum() / w0.sum()), 3), "| widened by", round(float(k.min()), 2), "to", round(float(k.max()), 2),
        "| reach cm", round(100 * float((r2 - r0).min())), "to", round(100 * float((r2 - r0).max())))


def hold(v, name, l):
    """Single tips of level l are pulled back to the largest reach the first version had in their height band, plus 2.8 cm."""
    z = np.load(os.path.join(ASSETS, "ghosts_hull.npz")); far = z[name + "_far"][l] + 0.028; n = len(far); b = np.floor((v[:, 2] + np.array([[-0.021], [0.0], [0.021]])) * n / float(z[name + "_top"][0])).astype(int)
    u = v.astype(np.float64); u[:, :2] *= np.minimum(far[np.clip(b, 0, n - 1)].min(0) / np.maximum(np.hypot(u[:, 0], u[:, 1]), 1e-6), 1.0)[:, None]; return u.astype(np.float32)


# ------------------------------------------------------------------------------------------------- gen

def hoar(p, P):
    """Rime on all sides of the needles, not only on top: hoar = (factor, floor)."""
    k, b = P["hoar"]; p["col"][:, 0] = np.clip(p["col"][:, 0] * k + b, 0, 1); return p


def gen(name):
    P = VARIANTS[name]; h, sd = P["h"], P["seed"]; hull = Hull(name); wx, wy = P["wind"]
    stems = [grow.stem(seed=sd + 17 * i, **sp) for i, sp in enumerate(P["stems"])]; old = json.load(open(os.path.join(ASSETS, "trees.json")))[name]
    stems = [lead(st, hull, 1.55 * P["thick"][1] + 0.015) for st in stems]
    seg, tab, nb = boughs(P, stems, hull); log(name, "boughs", nb, "segments", len(seg)); Hm = max(s[-1, 2] for s in stems)
    keep = hull(0.5 * (seg[:, :3] + seg[:, 3:6])) < -0.012                     # shoots that would leave the outline are cut off
    seg = seg[keep]; log("shoots outside the outline", int((~keep).sum()))
    thick = np.zeros(nb); u = tab[:, 5]; thick[tab[:, 6].astype(int)] = mix(P["thick"], u) * np.clip(tab[:, 2] / 0.55, 0.62, 1.12) * tab[:, 7]
    r, c = weigh(seg.astype(np.float64), thick, np.array(P["bare"]), P["poke"], np.array(P["lift"]), P["skirt"], P["thin"], wx, wy, sd + 40, Hm)

    m = 0.20; pts = np.concatenate([seg[:, :3], seg[:, 3:6]] + [s[:, :3] for s in stems]); lo, hi = pts.min(0) - m, pts.max(0) + m; lo[2] = -0.5
    dims = (np.ceil((hi - lo) / h).astype(int) // 4 + 1) * 4; lo = lo.astype(np.float64)
    D, own = tongues(seg, tab, r, c, P, lo, dims, h); log("tongues", dims)
    if P["core"][2] < 1:
        pack(D, own, P, lo, h, wx, wy, Hm); log("packed")
    f = rime(D, hull.d, hull.o, hull.h, *lo, h, *P["lump"], *P["pit"], wx, wy, sd + 50); del D
    grid = np.zeros(dims, np.uint8); bg = np.full(dims, -1, np.int16)
    for st in stems:
        SF.raster_stem(grid, bg, st, *lo, h, -1)
    _voxels(grid, own, f, bg); pil = SF.pillows(grid, bg, nb, *lo, h); del own

    dirs = SF.directions(72); mid = 0.5 * (seg[:, :3] + seg[:, 3:6]).astype(np.float64); zz = mid[:, 2]
    vg = SF.solid_grid(grid, f); SF.add_foliage(vg, seg, *lo, 2 * h, 0.9); del grid, bg
    vis, upv = SF.visibility(vg, mid, np.zeros_like(mid), dirs, *lo, 2 * h, 1.6); buried = SF.sample(f, mid, *lo, h)

    def seen(v, t, off):
        q = geom.normals(v, t).astype(np.float64); return SF.visibility(vg, v.astype(np.float64) + q * off, q, dirs, *lo, 2 * h, 1.0)[0]

    def dist(z):                                                # from the lens to the tree at height z when the skier passes
        return np.sqrt(P["near"] ** 2 + np.maximum(np.asarray(z, float) - 1.8, 0) ** 2 + np.maximum(0.3 - np.asarray(z, float), 0) ** 2)

    # level 0
    sv, sf = geom.isosurface(f, h, lo, 0.5); sv, sf = geom.drop_small(sv, sf, 200); q = seen(sv, sf, h); a0 = geom.area(sv, sf)
    sv, sf, q = geom.compact(sv, sf[q[sf].max(1) > 0.012], q); log("snow faces", len(sf), "area", round(a0, 1), "visible", round(geom.area(sv, sf), 1), "visible shoots", int((vis > 0.03).sum()))

    def edge(v, q):
        return 0.0075 * dist(v[:, 2]) / P["near"] * np.clip(0.34 / (q + 1e-3), 1, 7) * np.where(v[:, 2] < -0.02, 3.0, 1.0)

    e = edge(sv, q); a = 0.5 * np.linalg.norm(np.cross(sv[sf[:, 1]] - sv[sf[:, 0]], sv[sf[:, 2]] - sv[sf[:, 0]]), axis=1)
    s = max(1.0, math.sqrt((a / (0.6 * e[sf].mean(1) ** 2)).sum() / (0.55 * P["n_snow"])))
    v0, t0 = simplify.simplify(sv, sf, min(int(0.80 * P["n_snow"]), len(sf)), weight=(P["near"] / dist(sv[:, 2])) ** 2.5 * np.clip(q / 0.35, 0.12, 1.0) ** 2.0, keep=1.3 * s * e)
    n0 = len(t0); v0, t0, s2 = geom.refine(v0, t0, edge(v0, seen(v0, t0, h)), P["n_snow"]); log("snow skin simplified", n0, "refined", len(t0), "edges mm", round(7.5 * s, 1), round(7.5 * s2, 1))
    v0 = geom.roughen(v0, t0, sd + 3)
    Q = dict(P, near=(Hm, Hm + 0.1)) if Hm < 4 else dict(P, near=(3.6, 6.0))
    parts = [geom.snow_part(v0, t0)] + build.loose_snow(Q, v0, t0, seen(v0, t0, h), seg, mid, vis, upv, buried)
    mul, num, g = geom.needle_plan(seg, vis, 0.0016 * dist(zz), P["n_needles"], buried=buried)
    log("needles", int(num.sum()), "pressure", round(g, 2), "stand for", np.round(np.percentile(mul[num > 0], [10, 50, 90]), 1))
    parts.append(hoar(geom.needles(seg, upv, mul, num, sd + 9, *P["frost"], wind=(-wx, -wy), blunt=0.25), P))
    show = (buried < 0.80) & (((num > 0.6) & (vis > 0.05)) | ((vis > 0.03) & (seg[:, G.RAD] > P["twig"])))
    parts.append(geom.twigs(seg, np.where(show, vis, 0), upv, sd + 10, rmin=0.0, rthin=0.0030, tilt=0.66))

    def bark(bands):
        out = []
        for i, st in enumerate(stems):
            b = [(max(a, st[0, 4]), min(b, st[-1, 4] - 0.01), d, q) for a, b, d, q in bands]
            out.append(geom.trunk(st, [x for x in b if x[1] > x[0] + 0.1], sd + 11 + i, P["wind"], 1.0))
        return out

    parts += bark([(-1.5, 0.0, 0.05, 24), (-0.05, 2.6, 0.014, 60), (2.55, 99, 0.06, 14)])
    lod = {0: geom.join(parts)}; log("L0", build.count(lod[0]), len(lod[0]["f"]))

    # levels 1 and 2: the same shoots and the same snow, coarser
    f1 = SF.halve(f); del f; v1, t1 = geom.isosurface(f1, 2 * h, lo, build.volume_iso(f1)); v1, t1 = geom.drop_small(v1, t1, 24)
    q = seen(v1, t1, 2 * h); v1, t1, q = geom.compact(v1, t1[q[t1].max(1) > 0.02], q); v1, t1 = simplify.simplify(v1, t1, P["n1"][0], weight=np.clip(q / 0.4, 0.2, 1) ** 2)
    f2 = SF.blur(SF.halve(f1), 0.6); del f1; v2, t2 = geom.isosurface(f2, 4 * h, lo, build.volume_iso(f2) * P["iso"]); v2, t2 = geom.drop_small(v2, t2, 20)
    q = seen(v2, t2, 2 * h); v2, t2, q = geom.compact(v2, t2[q[t2].max(1) > 0.05], q); v2, t2 = simplify.simplify(v2, t2, P["n2"][0], weight=np.clip(q / 0.4, 0.2, 1) ** 2)
    bare = seg[:, G.NEED] < 0.3
    for lv, (v, t), nn, vmin, rmin in ((1, (v1, t1), P["n1"][1], 0.04, 0.006), (2, (v2, t2), P["n2"][1], 0.09, 0.03)):
        parts = [geom.snow_part(v, t)]
        w = np.where(vis > vmin, vis, 0) * np.clip((0.95 - buried) / 0.4, 0, 1)
        mul, num, g = geom.needle_plan(seg, w, np.full(len(seg), 0.02 if lv == 1 else 0.1), nn, per_m=760.0 * (0.88 if lv == 1 else 0.72), inner=1.0)
        parts.append(hoar(geom.needles(seg, upv, mul, num, sd + 9, *P["frost"], wind=(-wx, -wy), le=0.38 if lv == 1 else 0.28), P))
        show = (seg[:, G.RAD] > np.where(bare, 0.5, 1.0) * rmin) & (vis > vmin) & (buried < 0.8)
        parts.append(geom.twigs(seg, np.where(show, 1, 0), upv, sd + 10, rmin=0.0, rthin=0.012 if lv == 1 else 1.0))
        parts += bark([(-1.5, 5.0, 0.12, 12), (4.9, 99, 0.35, 8)] if lv == 1 else [(-1.5, 99, 1.2, 5)])
        lod[lv] = geom.join(parts); log(f"L{lv}", build.count(lod[lv]), len(lod[lv]["f"]))
    lod[3] = build.far_tree(dict(P, rime=1.0), stems, seg, v2, pil, h); log("L3", len(lod[3]["f"]))
    dark = np.unique(lod[3]["f"][lod[3]["m"] == geom.NEEDLES]); lod[3]["col"][dark, 0] = np.clip(3.0 * lod[3]["col"][dark, 0] + 0.10, 0, 1)      # packed with rime, not with needles
    q = lod[3]["f"][lod[3]["m"] == geom.SNOW].reshape(-1, 6)[:, (0, 1, 2, 5)]; mid = lod[3]["v"][q].mean(1, keepdims=True); lod[3]["v"][q] = mid + (lod[3]["v"][q] - mid) * P["far"]         # shingles

    info = dict(old,                                                            # what the forest was planted with stays
                 triangles={f"L{l}": len(p["f"]) for l, p in lod.items()}); mine = build.describe(P, stems, seg, v2, pil, tab, h, lod)
    d = [(a[0], round(b[1] - a[1], 2), round(b[2] - a[2], 2)) for a, b in zip(old["radius_profile"], mine["radius_profile"])]
    log("height", old["height"], "->", mine["height"], "radius against today: mean", round(float(np.mean([x[1] for x in d])), 3), "largest", max(x[2] for x in d))
    log("triangles against today", {k: round(v / old["triangles"][k], 3) for k, v in info["triangles"].items()})
    fit(name, lod, hull)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, name + ".npz"), info=json.dumps(info), **{f"L{l}_{k}": v for l, p in lod.items() for k, v in p.items()})
    log(name, "done, triangles", [len(p["f"]) for p in lod.values()])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "gen":
        for v in (list(VARIANTS) if "all" in a else a[1:]):
            gen(v)
    else:
        sys.exit(__doc__)
