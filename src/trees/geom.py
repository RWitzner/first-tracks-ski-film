"""Turns skeletons and snow grids into triangles: needles, twigs, bark, lichen, snow skins. numpy + numba only.

Every part is a dict: v (n, 3) float32, f (m, 3) int32, col (n, 4) float32 (frost, tint, unused, 1), mat (material index)."""
import math
import numpy as np
from numba import njit, prange
from shared import noise as N
from trees import grow as G

_F = dict(fastmath=True, cache=True)
BARK, NEEDLES, SNOW, LICHEN = 0, 1, 2, 3


@njit(inline="always", **_F)
def _nrm(x, y, z):
    k = 1.0 / math.sqrt(x * x + y * y + z * z + 1e-20)
    return x * k, y * k, z * k


@njit(inline="always", **_F)
def _rn():
    return np.random.standard_normal()


def part(v, f, col, mat):
    return dict(v=np.asarray(v, np.float32).reshape(-1, 3), f=np.asarray(f, np.int32).reshape(-1, 3),
                col=np.asarray(col, np.float32).reshape(-1, 4), mat=mat)


def snow_part(v, f):
    c = np.zeros((len(v), 4), np.float32); c[:, 0] = 1; c[:, 3] = 1
    return part(v, f, c, SNOW)


def join(parts):
    parts = [p for p in parts if p is not None and len(p["f"])]
    v, f, c, m, o = [], [], [], [], 0
    for p in parts:
        v.append(p["v"]); f.append(p["f"] + o); c.append(p["col"]); m.append(np.full(len(p["f"]), p["mat"], np.int8))
        o += len(p["v"])
    return dict(v=np.concatenate(v), f=np.concatenate(f), col=np.concatenate(c), m=np.concatenate(m))


# -------------------------------------------------------------------------------------------- needles

@njit(**_F)
def _needles(seg, upv, mul, num, seed, frost0, frost1, wx, wy, w0, le, cap, blunt):
    """num[q]: number of needles on segment q, mul[q]: how many real needles each of them stands for (it gets that much
    more area, partly in width, partly in length, and lies closer to the twig)."""
    np.random.seed(seed)
    V = np.empty((cap * 3, 3), np.float32); C = np.empty((cap * 3, 4), np.float32)
    n = 0
    for q in range(len(seg)):
        s = seg[q]
        if num[q] <= 0.0:
            continue
        ax, ay, az = s[3] - s[0], s[4] - s[1], s[5] - s[2]
        l = math.sqrt(ax * ax + ay * ay + az * az) + 1e-9
        tx, ty, tz = ax / l, ay / l, az / l
        ux, uy, uz = s[6], s[7], s[8]
        c = ux * tx + uy * ty + uz * tz
        ux, uy, uz = _nrm(ux - c * tx, uy - c * ty, uz - c * tz)
        bx, by, bz = uy * tz - uz * ty, uz * tx - ux * tz, ux * ty - uy * tx
        w = w0 * mul[q] ** (1.0 - le)
        big = mul[q] ** le
        fan = 0.98 - 0.50 * (1.0 - 1.0 / big)
        tipseg = s[G.TIP] > 0.5
        m = int(num[q] + np.random.random())
        nl = s[G.NLEN] * big
        d = 0.5 + 0.5 * N.n3(s[0] / 0.17, s[1] / 0.17, s[2] / 0.12, 77)
        fr = (frost0 + frost1 * min(1.6 * upv[q], 1.0)) * (0.10 + 1.9 * d * d) * (0.55 + 0.9 * s[G.RND])
        tint = s[G.RND]
        # comb-like, as on a real fir: two flat ranks and some needles sweeping up over the twig
        for a in range(m):
            if n >= cap:
                return V[:n * 3], C[:n * 3]
            t = (a + 0.15 + 0.7 * np.random.random()) / m
            tip = tipseg and t > 0.55
            side = 1.0 if a % 2 else -1.0
            th_ = side * (1.32 + 0.24 * _rn()) if a % 5 != 4 else 0.45 * _rn()
            be = fan + 0.09 * _rn()
            if tip:
                be *= max(0.10, 1.0 - 1.9 * (t - 0.55) + 0.12 * _rn())
            cb, sb = math.cos(be), math.sin(be)
            ct, st = math.cos(th_), math.sin(th_)
            rx, ry, rz = ct * ux + st * bx, ct * uy + st * by, ct * uz + st * bz
            dx, dy, dz = cb * tx + sb * rx, cb * ty + sb * ry, cb * tz + sb * rz
            # flat needles, face roughly along the shoot's upper side
            wx_, wy_, wz_ = dy * uz - dz * uy, dz * ux - dx * uz, dx * uy - dy * ux
            k = 0.45 * _rn()
            wx_, wy_, wz_ = _nrm(wx_ + k * ux, wy_ + k * uy, wz_ + k * uz)
            ln = nl * (0.88 + 0.20 * np.random.random())
            if tip:
                ln *= 0.82
            px = s[0] + ax * t + rx * 0.0008; py = s[1] + ay * t + ry * 0.0008; pz = s[2] + az * t + rz * 0.0008
            ex, ey, ez = px + dx * ln, py + dy * ln, pz + dz * ln
            hw = 0.5 * w * (0.85 + 0.3 * np.random.random())
            # frost: on the upper side, more towards the tips; whole shoots differ more than needles do
            g = 0.55 + 0.45 * ct + 0.35 * (dx * wx + dy * wy)
            f0 = fr * g * (0.45 + 0.25 * np.random.random())
            f1 = fr * g * (0.75 + 0.55 * np.random.random())
            ti = min(max(0.75 * tint + 0.25 * np.random.random(), 0.0), 1.0)
            i = n * 3
            if np.random.random() < blunt:      # blunt: the wide end is the tip
                V[i, 0], V[i, 1], V[i, 2] = px, py, pz
                V[i + 1, 0], V[i + 1, 1], V[i + 1, 2] = ex - wx_ * hw, ey - wy_ * hw, ez - wz_ * hw
                V[i + 2, 0], V[i + 2, 1], V[i + 2, 2] = ex + wx_ * hw, ey + wy_ * hw, ez + wz_ * hw
                C[i, 0], C[i + 1, 0], C[i + 2, 0] = f0, f1, f1
            else:
                V[i, 0], V[i, 1], V[i, 2] = px - wx_ * hw, py - wy_ * hw, pz - wz_ * hw
                V[i + 1, 0], V[i + 1, 1], V[i + 1, 2] = px + wx_ * hw, py + wy_ * hw, pz + wz_ * hw
                V[i + 2, 0], V[i + 2, 1], V[i + 2, 2] = ex, ey, ez
                C[i, 0], C[i + 1, 0], C[i + 2, 0] = f0, f0, f1
            for e in range(3):
                C[i + e, 0] = min(max(C[i + e, 0], 0.0), 1.0)
                C[i + e, 1] = ti; C[i + e, 2] = 0.0; C[i + e, 3] = 1.0
            n += 1
    return V[:n * 3], C[:n * 3]


def needle_plan(seg, vis, zpix, budget, per_m=760.0, w0=0.0025, near=0.27, inner=3.0, buried=None):
    """How many needles each segment gets and how many real ones each stands for. zpix: smallest pixel footprint
    (metres) at each segment. Well visible shoots close to the camera path get real needles; hidden and distant ones
    fewer and bigger ones, the total needle area stays the same (except right beside the camera path, where big ones
    would look like shards: there hidden shoots are thinned out). buried: snow field 0-1 at the shoot."""
    l = np.linalg.norm(seg[:, 3:6] - seg[:, :3], axis=1)
    live = np.where(seg[:, G.NEED] > 0.03, seg[:, G.NEED], 0.0)
    base = per_m * l * live * np.where(seg[:, G.TIP] > 0.5, 1.45, 1.0) * np.clip((vis - 0.012) / 0.05, 0, 1) ** 0.5
    far = np.maximum(zpix / w0, 1.0)
    under = np.zeros(len(seg), bool)
    if buried is not None:                              # just under the skin close to the path: a few that break through
        under = (far < 1.4) & (buried > 0.45) & (buried < 0.97) & (vis > 0.08)
        base = base * np.maximum(np.clip((0.88 - buried) / 0.30, 0, 1), 0.13 * under)
    top = 2.7 * far ** 2.2 if buried is not None else np.full(len(seg), 1e9)        # biggest stand-in, by distance to the lens
    # the closer to the budget, the fewer shoots count as being in plain view and the more the hidden ones are thinned out
    for thin, more in ((2.2, 1.0), (3.2, 1.0), (4.5, 1.15), (6.5, 1.3), (9.0, 1.5), (12.0, 1.8), (12.0, 2.2)):
        t = np.clip((vis - 0.08) / (near * more - 0.08), 0, 1); t = t * t * (3 - 2 * t)
        t = np.where(under, 1.0, t)
        first = t * np.clip((1.5 - far) / 0.4, 0, 1)    # 1 = close to the camera and in plain view
        lo, hi = 0.0, 7.0
        for _ in range(40):
            g = math.exp(0.5 * (lo + hi))   # budget pressure enlarges what is far or hidden, near shoots keep their needles
            k = 1.0 + (np.maximum(far ** 1.3 * g * (1 + (inner - 1) * (1 - t)), 1.0) - 1.0) * (1 - first)
            k = np.minimum(k, thin * top)
            if (base / k).sum() > budget:
                lo = 0.5 * (lo + hi)
            else:
                hi = 0.5 * (lo + hi)
        if (base / k).sum() < 1.01 * budget and (g < 6.0 or buried is None):
            break
    return np.minimum(k, top), base / k, g


def needles(seg, upv, mul, num, seed, frost0=0.12, frost1=0.55, wind=(0.0, 0.0), w0=0.0025, le=0.38, blunt=0.65):
    """le: how much of the growth of a stand-in needle goes into its length (the rest into its width)."""
    v, c = _needles(seg, upv, mul, num, seed, frost0, frost1, wind[0], wind[1], w0, le, int(num.sum() * 1.1) + 1000, blunt)
    return part(v.copy(), np.arange(len(v), dtype=np.int32), c.copy(), NEEDLES)


# ---------------------------------------------------------------------------------------------- twigs

@njit(**_F)
def _twigs(seg, vis, upv, vmin, rmin, rthin, seed, frost, cap, tilt):
    np.random.seed(seed)
    V = np.empty((cap, 3), np.float32); C = np.empty((cap, 4), np.float32); T = np.empty((cap * 2, 3), np.int32)
    nv = 0; nt = 0
    for q in range(len(seg)):
        s = seg[q]
        r = s[G.RAD]
        if vis[q] < vmin or r < rmin:
            continue
        sides = 6 if r > 0.012 else (4 if r > 0.0055 else 3)
        if r < rthin:
            sides = 2
        if nv + 2 * sides > cap or nt + 2 * sides > 2 * cap:
            break
        tx, ty, tz = _nrm(s[3] - s[0], s[4] - s[1], s[5] - s[2])
        ux, uy, uz = s[6], s[7], s[8]
        c = ux * tx + uy * ty + uz * tz
        ux, uy, uz = _nrm(ux - c * tx, uy - c * ty, uz - c * tz)
        bx, by, bz = uy * tz - uz * ty, uz * tx - ux * tz, ux * ty - uy * tx
        base = nv
        for e in range(2):
            rr = r * (1.0 if e == 0 else 0.93)
            for a in range(sides):
                if sides == 2:
                    ca, sa = tilt * (1.0 if a else -1.0), math.sqrt(1.0 - tilt * tilt) * (1.0 if a else -1.0)
                else:
                    ph = 2 * math.pi * (a + 0.5) / sides
                    ca, sa = math.cos(ph), math.sin(ph)
                k = rr * (1.0 + (0.12 * _rn() if sides > 3 else 0.0))
                for m in range(3):
                    b = (bx, by, bz)[m]; u = (ux, uy, uz)[m]; t = (tx, ty, tz)[m]
                    V[nv, m] = s[e * 3 + m] + k * (ca * u + sa * b) + (1 if e else -1) * 0.12 * rr * t
                C[nv, 0] = min(max(frost * (0.25 + 0.75 * ca) * (0.3 + upv[q]) * (0.5 + np.random.random()), 0.0), 1.0)
                C[nv, 1] = s[G.RND]; C[nv, 2] = 0.0; C[nv, 3] = 1.0
                nv += 1
        if sides == 2:
            T[nt, 0], T[nt, 1], T[nt, 2] = base, base + 1, base + 3
            T[nt + 1, 0], T[nt + 1, 1], T[nt + 1, 2] = base, base + 3, base + 2
            nt += 2
        else:
            for a in range(sides):
                b2 = (a + 1) % sides
                T[nt, 0], T[nt, 1], T[nt, 2] = base + a, base + b2, base + sides + b2
                T[nt + 1, 0], T[nt + 1, 1], T[nt + 1, 2] = base + a, base + sides + b2, base + sides + a
                nt += 2
    return V[:nv], C[:nv], T[:nt]


def twigs(seg, vis, upv, seed, vmin=0.012, rmin=0.0016, rthin=0.0022, frost=0.7, cap=1200000, tilt=0.0):
    """tilt: how far the ribbons that stand for the thinnest twigs are turned, so that they show from the side as well."""
    v, c, t = _twigs(seg, vis, upv, vmin, rmin, rthin, seed, frost, cap, tilt)
    return part(v.copy(), t.copy(), c.copy(), BARK)


# ---------------------------------------------------------------------------------------------- trunk

@njit(parallel=True, **_F)
def _trunk(st, ss, ns, seed, wx, wy, rime, depth):
    nr = len(ss)
    V = np.empty((nr * ns, 3), np.float32); C = np.empty((nr * ns, 4), np.float32)
    s0 = st[0, 4]; ds = st[1, 4] - st[0, 4]
    for a in prange(nr):
        u = min(max((ss[a] - s0) / ds, 0.0), len(st) - 1.001)
        i = int(u); f = u - i
        cx = st[i, 0] + f * (st[i + 1, 0] - st[i, 0]); cy = st[i, 1] + f * (st[i + 1, 1] - st[i, 1])
        cz = st[i, 2] + f * (st[i + 1, 2] - st[i, 2]); r = st[i, 3] + f * (st[i + 1, 3] - st[i, 3])
        for b in range(ns):
            ph = 2 * math.pi * b / ns
            c, s = math.cos(ph), math.sin(ph)
            x, y, z = r * c, r * s, ss[a]
            # not quite round, fissured into scaly plates that run up the trunk
            k = 1.0 + 0.05 * N.n3(c * 1.1, s * 1.1, z / 0.9, seed)
            q = 0.032 + 0.10 * r
            wob = 0.35 * N.n3(x / 0.05, y / 0.05, z / 0.09, seed + 1)
            p1 = 1.0 - abs(N.n3(x / q + wob, y / q, z / (3.4 * q), seed + 2))
            p2 = 1.0 - abs(N.n3(x / (0.45 * q), y / (0.45 * q) + wob, z / (0.8 * q), seed + 3))
            crack = N.smoothstep(0.80, 0.98, p1)
            fine = N.n3(x / 0.006, y / 0.006, z / 0.011, seed + 4)
            d = depth * min(r / 0.15, 1.2) * (0.35 * N.n3(x / q, y / q, z / (2.2 * q), seed + 5) - 1.0 * crack - 0.30 * N.smoothstep(0.7, 1.0, p2) + 0.10 * fine)
            j = a * ns + b
            # rime and blown-on snow on the windward side, in patches and streaks
            w = -(c * wx + s * wy)
            g = 0.55 * N.n3(x / 0.05, y / 0.05, z / 0.13, seed + 6) + 0.35 * N.n3(x / 0.012, y / 0.012, z / 0.02, seed + 7)
            fr = N.smoothstep(0.10, 0.75, 0.85 * w + g - 0.05) * rime
            rr = r * k + d * (1.0 - 0.8 * fr) + 0.011 * fr * min(r / 0.08, 1.0)       # plastered snow has thickness
            V[j, 0] = cx + rr * c; V[j, 1] = cy + rr * s; V[j, 2] = cz
            C[j, 0] = min(max(0.92 * fr + rime * (0.06 + 0.16 * N.n3(x / 0.16, y / 0.16, z / 0.35, seed + 9)), 0.0), 1.0)
            C[j, 1] = min(max(0.5 + 0.5 * N.n3(x / 0.04, y / 0.04, z / 0.12, seed + 8) - 0.35 * crack, 0.0), 1.0)
            C[j, 2] = crack; C[j, 3] = 1.0
    return V, C


def trunk(st, bands, seed, wind=(0.2, 0.0), rime=0.7, depth=0.007):
    """bands: list of (from, to, ring spacing, sides)."""
    ps = []
    for a, b, d, ns in bands:
        ss = np.arange(a, b + d, d)
        v, c = _trunk(st.astype(np.float64), ss, ns, seed, wind[0], wind[1], rime, depth)
        i = np.arange(len(ss) - 1)[:, None] * ns + np.arange(ns)[None]
        j = np.arange(len(ss) - 1)[:, None] * ns + (np.arange(ns) + 1)[None] % ns
        q = np.stack([i, j, j + ns, i, j + ns, i + ns], -1).reshape(-1, 3)
        ps.append(part(v, q, c, BARK))
    if len(ps) == 1:
        return ps[0]
    r = join(ps)
    return part(r["v"], r["f"], r["col"], BARK)


@njit(inline="always", **_F)
def _cells(x, y, z, seed):
    """Nearest and second nearest random point of a unit lattice: distances and a number of the nearest cell."""
    i0, j0, k0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    d1 = 9.0; d2 = 9.0; best = 0.0; up = 0.0
    for i in range(i0 - 1, i0 + 2):
        for j in range(j0 - 1, j0 + 2):
            for k in range(k0 - 1, k0 + 2):
                q = i * 7919 + j * 104729 + k * 1299709
                a = i + N.rnd(q, 1, 5, seed) - x; b = j + N.rnd(q, 2, 5, seed) - y; c = k + N.rnd(q, 3, 5, seed) - z
                d = math.sqrt(a * a + b * b + c * c)
                if d < d1:
                    d2 = d1; d1 = d; best = N.rnd(q, 4, 5, seed); up = c
                elif d < d2:
                    d2 = d
    return d1, d2, best, up


@njit(parallel=True, **_F)
def _bark_near(st, ss, ns, seed, wx, wy, rime):
    """The part of a trunk that is seen from arm's length: overlapping plates whose lower edges stand off, resin blisters,
    and snow blown against the windward side as a broken crust one or two centimetres thick."""
    nr = len(ss)
    V = np.empty((nr * ns, 3), np.float32); C = np.empty((nr * ns, 4), np.float32); W = np.empty(nr * ns, np.float32)
    s0 = st[0, 4]; ds = st[1, 4] - st[0, 4]
    wl = math.sqrt(wx * wx + wy * wy) + 1e-9
    for a in prange(nr):
        u = min(max((ss[a] - s0) / ds, 0.0), len(st) - 1.001)
        i = int(u); f = u - i
        cx = st[i, 0] + f * (st[i + 1, 0] - st[i, 0]); cy = st[i, 1] + f * (st[i + 1, 1] - st[i, 1])
        cz = st[i, 2] + f * (st[i + 1, 2] - st[i, 2]); r = st[i, 3] + f * (st[i + 1, 3] - st[i, 3])
        z = ss[a]
        for b in range(ns):
            ph = 2 * math.pi * (b + 0.5 * (a % 2)) / ns
            c, s = math.cos(ph), math.sin(ph)
            x, y = r * c, r * s
            k = 1.0 + 0.05 * N.n3(c * 1.1, s * 1.1, z / 0.9, seed)
            j1 = 0.4 * N.n3(x / 0.04, y / 0.04, z / 0.05, seed + 1)
            p = 0.050 + 0.10 * r                                    # big plates, the scales on them come from the material
            d1, d2, cell, up = _cells(x / p + j1, y / p, z / (2.1 * p) + 0.5 * j1, seed + 2)
            gap = 1.0 - N.smoothstep(0.02, 0.17, d2 - d1)           # crack between two plates
            e1, e2, cel2, up2 = _cells(x / (0.42 * p), y / (0.42 * p) + j1, z / (0.62 * p), seed + 3)
            fine = 1.0 - N.smoothstep(0.03, 0.22, e2 - e1)
            old = min(max(0.55 + 0.9 * N.n3(c * 1.3, s * 1.3, z / 0.55, seed + 12) + 0.35 - 0.35 * z, 0.0), 1.0)     # scaly low down, smooth above
            b1, b2, blis, _ = _cells(x / 0.021, y / 0.021, z / 0.012, seed + 4)
            blister = (1.0 - N.smoothstep(0.12, 0.44, b1)) if blis > 0.66 else 0.0
            d = old * (0.0050 * (cell - 0.5) + 0.0085 * up * (1.0 - gap) - 0.0090 * gap - 0.0022 * fine + 0.0022 * (cel2 - 0.5)) \
                + (1.0 - 0.75 * old) * 0.0030 * blister + 0.0007 * N.n3(x / 0.006, y / 0.006, z / 0.009, seed + 5)
            crack = old * max(gap, 0.45 * fine)
            # wind-blown snow
            w = -(c * wx + s * wy) / wl
            g = 0.50 * N.n3(x / 0.11, y / 0.11, z / 0.30, seed + 6) + 0.34 * N.n3(x / 0.035, y / 0.035, z / 0.055, seed + 7) + 0.20 * N.n3(x / 0.012, y / 0.012, z / 0.014, seed + 10)
            m = 0.80 * w + g - 0.34 + 0.25 * crack
            pl = N.smoothstep(0.0, 0.42, m) * rime
            thick = pl * (0.0085 + 0.0065 * N.n3(x / 0.05, y / 0.05, z / 0.07, seed + 11) + 0.0030 * N.n3(x / 0.011, y / 0.011, z / 0.011, seed + 13)) * min(r / 0.08, 1.0)
            rr = r * k + d * (1.0 - pl) + max(thick, 0.0)
            q = a * ns + b
            V[q, 0] = cx + rr * c; V[q, 1] = cy + rr * s; V[q, 2] = cz
            W[q] = m
            C[q, 0] = min(max(pl + 0.02 + 0.20 * N.n3(x / 0.09, y / 0.09, z / 0.16, seed + 9) + 0.35 * max(up, 0.0) * gap, 0.0), 1.0)
            C[q, 1] = min(max(0.42 + 0.70 * (cell - 0.5) + 0.25 * N.n3(x / 0.05, y / 0.05, z / 0.12, seed + 8) + 0.30 * (1.0 - old) - 0.35 * crack, 0.0), 1.0)
            C[q, 2] = min(crack, 0.98); C[q, 3] = 1.0
    return V, C, W


def bark_near(st, a, b, d, ns, seed, wind, rime):
    """Returns the bark and, as a separate part, the crust of blown-on snow."""
    ss = np.arange(a, b + d, d)
    v, c, w = _bark_near(st.astype(np.float64), ss, ns, seed, wind[0], wind[1], rime)
    i = np.arange(len(ss) - 1)[:, None] * ns + np.arange(ns)[None]
    j = np.arange(len(ss) - 1)[:, None] * ns + (np.arange(ns) + 1)[None] % ns
    q = np.stack([i, j, j + ns, i, j + ns, i + ns], -1).reshape(-1, 3)
    white = w[q].mean(1) > 0.30
    vb, fb, cb = compact(v, q[~white], c); out = [part(vb, fb, cb, BARK)]
    if white.any():
        vs, fs = compact(v, q[white]); out.append(snow_part(vs, fs))
    return out


# ----------------------------------------------------------------------------------- loose bits of snow

@njit(**_F)
def _bits(P, U, size, seed, D, F):
    """Irregular grains. D: corner directions, F: faces of the basic solid, U: direction in which a grain is a little longer."""
    np.random.seed(seed)
    nd, nf = len(D), len(F)
    V = np.empty((len(P) * nd, 3), np.float32); T = np.empty((len(P) * nf, 3), np.int32)
    for q in range(len(P)):
        a = np.random.random() * 6.283; b = 0.5 * _rn()
        ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
        for e in range(nd):
            x, y, z = D[e, 0], D[e, 1], D[e, 2]
            r = size[q] * (0.78 + 0.44 * np.random.random())
            X = (ca * x - sa * cb * y + sa * sb * z, sa * x + ca * cb * y - ca * sb * z, sb * y + cb * z)
            k = 0.45 * r * (X[0] * U[q, 0] + X[1] * U[q, 1] + X[2] * U[q, 2])
            for m in range(3):
                V[nd * q + e, m] = P[q, m] + r * X[m] + k * U[q, m]
        for e in range(nf):
            for m in range(3):
                T[nf * q + e, m] = nd * q + F[e, m]
    return V, T


_g = (1 + 5 ** 0.5) / 2
ICO = (np.array([[-1, _g, 0], [1, _g, 0], [-1, -_g, 0], [1, -_g, 0], [0, -1, _g], [0, 1, _g], [0, -1, -_g], [0, 1, -_g],
                 [_g, 0, -1], [_g, 0, 1], [-_g, 0, -1], [-_g, 0, 1]], np.float64) / (1 + _g * _g) ** 0.5,
       np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                 [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]))


def crumbs(points, up, size, seed, solid=ICO):
    if not len(points):
        return None
    v, t = _bits(np.asarray(points, np.float64), np.asarray(up, np.float64), np.asarray(size, np.float64), seed, *solid)
    return snow_part(v, t)


@njit(**_F)
def _drips(P, D, ln, rad, seed, ns, nr):
    """Small blunt tongues of snow that hang from a rim; the first ring lies inside the pad."""
    np.random.seed(seed)
    V = np.empty((len(P) * (ns * nr + 1), 3), np.float32); T = np.empty((len(P) * (2 * ns * (nr - 1) + ns), 3), np.int32)
    nt = 0
    for q in range(len(P)):
        o = q * (ns * nr + 1)
        x, y, z = P[q, 0], P[q, 1], P[q, 2]
        dx, dy = D[q, 0], D[q, 1]
        bx, by = 0.35 * _rn(), 0.35 * _rn()
        for a in range(nr):
            t = a / (nr - 1)
            r = rad[q] * (1.30 - 0.35 * t - 0.35 * t * t * t) * (1.0 + 0.10 * _rn())
            for b in range(ns):
                ph = 6.2832 * (b + 0.5 * (a % 2)) / ns
                k = r * (1.0 + 0.10 * _rn())
                V[o + a * ns + b, 0] = x + k * math.cos(ph); V[o + a * ns + b, 1] = y + k * math.sin(ph); V[o + a * ns + b, 2] = z + 0.25 * r * _rn()
            st = ln[q] / (nr - 1)
            x += st * (0.35 * dx * (1 - t) + 0.25 * bx); y += st * (0.35 * dy * (1 - t) + 0.25 * by); z -= st
        V[o + ns * nr, 0] = x; V[o + ns * nr, 1] = y; V[o + ns * nr, 2] = z + ln[q] / (nr - 1) - 0.35 * rad[q]
        for a in range(nr - 1):
            for b in range(ns):
                i = o + a * ns + b; j = o + a * ns + (b + 1) % ns
                T[nt, 0], T[nt, 1], T[nt, 2] = i, j + ns, j
                T[nt + 1, 0], T[nt + 1, 1], T[nt + 1, 2] = i, i + ns, j + ns
                nt += 2
        for b in range(ns):
            i = o + (nr - 1) * ns + b; j = o + (nr - 1) * ns + (b + 1) % ns
            T[nt, 0], T[nt, 1], T[nt, 2] = i, o + ns * nr, j
            nt += 1
    return V, T


def drips(points, direction, length, radius, seed, ns=7, nr=5):
    if not len(points):
        return None
    v, t = _drips(np.asarray(points, np.float64), np.asarray(direction, np.float64), np.asarray(length, np.float64), np.asarray(radius, np.float64), seed, ns, nr)
    return snow_part(v, t)


# --------------------------------------------------------------------------------------------- lichen

@njit(**_F)
def _lichen(P, Lm, cnt, seed, width, segs, foot, splay):
    np.random.seed(seed)
    m = 0
    for q in range(len(P)):
        m += cnt[q]
    V = np.empty((m * (segs + 1) * 2, 3), np.float32); C = np.empty((m * (segs + 1) * 2, 4), np.float32)
    T = np.empty((m * segs * 2, 3), np.int32)
    nv = 0; nt = 0
    for q in range(len(P)):
        tint = np.random.random()
        gx, gy = 0.10 * _rn(), 0.10 * _rn()
        for e in range(cnt[q]):
            l = Lm[q] * (0.25 + 0.95 * np.random.random())
            x = P[q, 0] + foot * _rn(); y = P[q, 1] + foot * _rn(); z = P[q, 2]
            dx = splay * _rn(); dy = splay * _rn(); dz = -0.6
            a = np.random.random() * 6.283
            wx, wy = math.cos(a), math.sin(a)
            base = nv
            for k in range(segs + 1):
                w = width * (1.0 - 0.7 * k / segs) * 0.5
                V[nv, 0], V[nv, 1], V[nv, 2] = x - wx * w, y - wy * w, z
                V[nv + 1, 0], V[nv + 1, 1], V[nv + 1, 2] = x + wx * w, y + wy * w, z
                for c in range(2):
                    C[nv + c, 0] = 0.35 * np.random.random(); C[nv + c, 1] = tint; C[nv + c, 2] = k / segs; C[nv + c, 3] = 1.0
                nv += 2
                dx = 0.55 * dx + 0.30 * _rn() + gx; dy = 0.55 * dy + 0.30 * _rn() + gy; dz = -1.0
                nx, ny, nz = _nrm(dx, dy, dz)
                x += nx * l / segs; y += ny * l / segs; z += nz * l / segs
            for k in range(segs):
                i = base + 2 * k
                T[nt, 0], T[nt, 1], T[nt, 2] = i, i + 1, i + 3
                T[nt + 1, 0], T[nt + 1, 1], T[nt + 1, 2] = i, i + 3, i + 2
                nt += 2
    return V, C, T


def lichen(points, lengths, counts, seed, width=0.0026, segs=4, foot=0.012, splay=0.8):
    if len(points) == 0:
        return None
    v, c, t = _lichen(np.asarray(points, np.float64), np.asarray(lengths, np.float64), np.asarray(counts, np.int64), seed, width, segs, foot, splay)
    return part(v, t, c, LICHEN)


# ----------------------------------------------------------------------------------------- snow skins

def isosurface(f, h, org, iso=0.5, adaptivity=0.0):
    """Triangles of the iso surface of a dense field (openvdb)."""
    import openvdb
    g = openvdb.FloatGrid()
    g.copyFromArray(np.ascontiguousarray(f), tolerance=0.002)
    p, tri, quad = g.convertToPolygons(isovalue=iso, adaptivity=adaptivity)
    t = [np.asarray(tri, np.int64).reshape(-1, 3)]
    if len(quad):
        q = np.asarray(quad, np.int64)
        # split along the shorter diagonal
        d1 = ((p[q[:, 0]] - p[q[:, 2]]) ** 2).sum(1); d2 = ((p[q[:, 1]] - p[q[:, 3]]) ** 2).sum(1)
        a = d1 <= d2
        t += [q[a][:, [0, 1, 2]], q[a][:, [0, 2, 3]], q[~a][:, [0, 1, 3]], q[~a][:, [1, 2, 3]]]
    v = np.asarray(p, np.float64) * h + np.asarray(org) + 0.5 * h
    f = np.concatenate(t)[:, ::-1]
    return v.astype(np.float32), f.astype(np.int32)


@njit(**_F)
def _components(f, nv):
    par = np.arange(nv)
    for q in range(len(f)):
        for e in range(2):
            a = f[q, e]; b = f[q, e + 1]
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            while par[b] != b:
                par[b] = par[par[b]]; b = par[b]
            if a != b:
                par[max(a, b)] = min(a, b)
    for i in range(nv):
        a = i
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        par[i] = a
    return par


def drop_small(v, f, min_faces):
    par = _components(f, len(v))
    cnt = np.bincount(par[f[:, 0]], minlength=len(v))
    return compact(v, f[cnt[par[f[:, 0]]] >= min_faces])


def compact(v, f, *extra):
    used = np.zeros(len(v), bool); used[f.ravel()] = True
    idx = np.cumsum(used) - 1
    r = (v[used], idx[f].astype(np.int32)) + tuple(e[used] for e in extra)
    return r


def normals(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    out = np.zeros_like(v)
    for k in range(3):
        for i in range(3):
            out[:, k] += np.bincount(f[:, i], n[:, k], len(v)).astype(np.float32)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-20)


def area(v, f):
    return float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())


def refine(v, f, lim, budget, bend=0.75):
    """Split the edges that are longer than allowed (lim: metres per vertex, enlarged until the budget of triangles
    holds); new points follow the curved surface."""
    n = normals(v, f)
    e = np.sort(np.stack([f, f[:, [1, 2, 0]]], -1).reshape(-1, 2), axis=1)
    _, first, inv = np.unique(e[:, 0].astype(np.int64) * len(v) + e[:, 1], return_index=True, return_inverse=True)
    a, b = e[first, 0], e[first, 1]
    r = np.linalg.norm(v[a] - v[b], axis=1) / (0.5 * (lim[a] + lim[b])); uses = np.bincount(inv.ravel(), minlength=len(a))
    o = np.argsort(-r); more = np.cumsum(uses[o]); k = int(np.searchsorted(more, max(budget - len(f), 0)))
    s = max(1.0, float(r[o[min(k, len(o) - 1)]])); cut = r > s
    new = np.full(len(a), -1, np.int64); new[cut] = len(v) + np.arange(int(cut.sum()))
    a, b = a[cut], b[cut]
    p = 0.5 * (v[a] + v[b])
    q = p - 0.5 * (((p - v[a]) * n[a]).sum(1)[:, None] * n[a] + ((p - v[b]) * n[b]).sum(1)[:, None] * n[b])
    v = np.concatenate([v, (p + bend * (q - p)).astype(np.float32)])
    m = new[inv.ravel()].reshape(-1, 3); c = m >= 0; k = c.sum(1)
    f = f.astype(np.int64)

    def turn(w, r):
        i = np.nonzero(w)[0][:, None]; j = (r[w][:, None] + np.arange(3)) % 3
        return f[i, j].T, m[i, j].T
    (a, b, d), (x, y, z) = turn(k == 3, np.zeros(len(f), int))
    out = [f[k == 0]] + [np.stack(t, 1) for t in ((a, x, z), (x, b, y), (z, y, d), (x, y, z))]
    (a, b, d), (x, y, z) = turn(k == 1, c.argmax(1))
    out += [np.stack(t, 1) for t in ((a, x, d), (x, b, d))]
    (a, b, d), (x, y, z) = turn(k == 2, (c.argmin(1) + 1) % 3)
    out += [np.stack(t, 1) for t in ((x, b, y), (a, x, y), (a, y, d))]
    return v, np.concatenate(out).astype(np.int32), s


@njit(parallel=True, **_F)
def _rough(v, n, e, seed, amp):
    out = v.copy()
    for i in prange(len(v)):
        x, y, z = v[i, 0], v[i, 1], v[i, 2]
        w = max(0.030, 1.9 * e[i])              # shortest wave this mesh can carry here
        d = 0.62 * N.n3(x / w, y / w, z / w, seed) + 0.55 * N.n3(x / (2.3 * w), y / (2.3 * w), z / (2.3 * w), seed + 1)
        d += 0.30 * (N.rnd(i, 3, 1, seed) - 0.5)
        d *= amp * w / 0.030
        if e[i] < 0.0145:                       # fine mesh beside the camera path: single clumps, loosest on the underside
            u = min(max(0.35 - 0.8 * n[i, 2], 0.0), 1.0); w = max(0.0140, 1.6 * e[i])
            c = N.n3(x / w, y / w, z / w, seed + 2); g = N.n3(x / 0.05, y / 0.05, z / 0.05, seed + 3)
            d += (0.0011 + 0.0022 * u) * min(1.0, (0.0145 - e[i]) / 0.003) * (abs(c) * 2.2 - 0.6) * (1.0 + 0.9 * g)
        for k in range(3):
            out[i, k] = v[i, k] + n[i, k] * d
    return out


def roughen(v, f, seed, amp=0.0032):
    """Granular surface: displace along the normal with waves matched to the local edge length."""
    d = np.linalg.norm(v[f] - v[f[:, [1, 2, 0]]], axis=2).mean(1)
    c = np.bincount(f.ravel(), minlength=len(v)); e = np.bincount(f.ravel(), np.repeat(d, 3), len(v)) / np.maximum(c, 1)
    return _rough(v.astype(np.float64), normals(v, f).astype(np.float64), e, seed, amp).astype(np.float32)


# ------------------------------------------------------------------------------- lumps hanging in the air

@njit(**_F)
def _root(up, i):
    while up[i] != i:
        up[i] = up[up[i]]; i = up[i]
    return i


@njit(**_F)
def _cell_table(p, r, bits):
    mask = (1 << bits) - 1
    key = np.empty(len(p), np.int64); first = np.zeros((1 << bits) + 1, np.int64)
    for i in range(len(p)):
        key[i] = ((int(math.floor(p[i, 0] / r)) * 73856093) ^ (int(math.floor(p[i, 1] / r)) * 19349663) ^ (int(math.floor(p[i, 2] / r)) * 83492791)) & mask
        first[key[i] + 1] += 1
    for i in range(1 << bits):
        first[i + 1] += first[i]
    at = first.copy(); order = np.empty(len(p), np.int64)
    for i in range(len(p)):
        order[at[key[i]]] = i; at[key[i]] += 1
    return first, order


@njit(**_F)
def _touching(p, q, r, bits, first, order, lab, up, held):
    """Join the lumps (lab, up) whose points p lie within r of each other when held is empty, else mark in held the lumps
    that have a point p within r of a point q."""
    mask = (1 << bits) - 1; own = len(held) == 0
    for i in range(len(p)):
        if not own and held[lab[i]]:
            continue
        a, b, c = int(math.floor(p[i, 0] / r)), int(math.floor(p[i, 1] / r)), int(math.floor(p[i, 2] / r))
        for x in range(a - 1, a + 2):
            for y in range(b - 1, b + 2):
                for z in range(c - 1, c + 2):
                    k = ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) & mask
                    for m in range(first[k], first[k + 1]):
                        j = order[m]
                        if own and lab[j] == lab[i]:
                            continue
                        if (p[i, 0] - q[j, 0]) ** 2 + (p[i, 1] - q[j, 1]) ** 2 + (p[i, 2] - q[j, 2]) ** 2 < r * r:
                            if own:
                                u, w = _root(up, lab[i]), _root(up, lab[j])
                                if u != w:
                                    up[max(u, w)] = min(u, w)
                            else:
                                held[lab[i]] = True


@njit(**_F)
def _join_faces(f, up):
    for i in range(len(f)):
        for m in range(1, 3):
            a, b = _root(up, f[i, 0]), _root(up, f[i, m])
            if a != b:
                up[max(a, b)] = min(a, b)
    for i in range(len(up)):
        up[i] = _root(up, i)


def drop_unheld(d, zmax, reach=0.012, small=0.03):
    """Take away the lumps of snow (centre between the ground and zmax) that no drawn wood holds, directly or through
    another lump: tips of needles do not carry a lump. Crumbs may lie on needles. d: a joined mesh. Returns mesh, sizes."""
    v, f, m = d["v"], d["f"], d["m"]
    sn = np.nonzero(m == SNOW)[0]
    ids, inv = np.unique(f[sn], return_inverse=True); inv = inv.reshape(-1, 3).astype(np.int64)
    p = v[ids].astype(np.float64); up = np.arange(len(ids)); _join_faces(inv, up)
    _, lab = np.unique(up, return_inverse=True); lab = lab.reshape(-1).astype(np.int64); k = int(lab.max()) + 1
    lo = np.full((k, 3), 1e9); hi = np.full((k, 3), -1e9)
    for i in range(3):
        np.minimum.at(lo[:, i], lab, p[:, i]); np.maximum.at(hi[:, i], lab, p[:, i])
    size = (hi - lo).max(1); z = 0.5 * (lo[:, 2] + hi[:, 2]); big = size > small

    def points(mat):                            # corners and points along the edges
        t = f[m == mat]; a, b, c = (v[t[:, i]].astype(np.float64) for i in range(3))
        return np.concatenate([a, b, c] + [x * (1 - w) + y * w for x, y in ((a, b), (b, c), (c, a)) for w in (0.25, 0.5, 0.75)])

    wood = points(BARK); no = np.empty(0, np.bool_); ju = np.arange(k); held = np.zeros(k, np.bool_)
    first, order = _cell_table(wood, reach, 22); _touching(p, wood, reach, 22, first, order, lab, ju, held)
    b = big[lab]; pb, lb = p[b], lab[b]
    first, order = _cell_table(pb, 0.7 * reach, 22); _touching(pb, pb, 0.7 * reach, 22, first, order, lb, ju, no)
    root = np.array([_root(ju, i) for i in range(k)]); g = np.zeros(k, np.bool_); np.logical_or.at(g, root, held & big)
    keep = np.where(big, g[root], held)
    rest = np.concatenate((points(NEEDLES), p[keep[lab] & b])); q = ~b
    first, order = _cell_table(rest, reach, 22); _touching(p[q], rest, reach, 22, first, order, lab[q], ju, keep)
    keep |= (z < 0) | (z > zmax)
    gone = np.zeros(len(f), np.bool_); gone[sn] = ~keep[lab[inv[:, 0]]]
    x, t, col = compact(v, f[~gone], d["col"])
    return dict(v=x, f=t, col=col, m=m[~gone]), np.sort(size[~keep & big])[::-1], int((~keep & ~big).sum())
