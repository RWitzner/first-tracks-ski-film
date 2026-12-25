"""Skeletons of subalpine firs: stems, load-bent drooping branches, flat sprays of shoots, dead lower twigs.

Everything is returned as one table of short segments (about 3.5 cm), the common currency of the tree builder:
needles are planted on them, snow falls on them, and the coarser levels of detail merge them.
"""
import math
import numpy as np
from numba import njit
from shared import noise as N

_F = dict(fastmath=True, cache=True)
# columns of the segment table
X0, X1, UP = 0, 3, 6            # start point, end point, upward normal of the spray (3 floats each)
RAD, NEED, TIP, ORD, BID, S, NLEN, RND, SHOOT, RIM = 9, 10, 11, 12, 13, 14, 15, 16, 17, 18
NC = 19                         # twig radius, needle density 0-1, 1 at the end of a shoot, order, branch, s, needle length,
#                                 random, first segment of the shoot, how close to the edge of the spray (0-1)
SEG = 0.035


@njit(inline="always", **_F)
def _u(a, b):
    return a + (b - a) * np.random.random()


@njit(inline="always", **_F)
def _nrm(x, y, z):
    k = 1.0 / math.sqrt(x * x + y * y + z * z + 1e-20)
    return x * k, y * k, z * k


@njit(inline="always", **_F)
def _cross(a, b, c, d, e, f):
    return b * f - c * e, c * d - a * f, a * e - b * d


@njit(**_F)
def _seed(s):
    np.random.seed(s)


# ---------------------------------------------------------------------------------------------- stems

def stem(H, r0, lean=0.0, lean_az=0.0, wob=0.0, top_len=0.0, top_bend=0.0, top_az=0.0, x0=0.0, y0=0.0,
         zbot=-1.6, seed=0, ds=0.05, base_curve=0.0):
    """Centre line of a trunk from below the snow to the tip: (k, 5) x, y, z, radius, arc length (0 at the snow)."""
    rng = np.random.default_rng(seed)
    s = np.arange(zbot, H + ds * 0.5, ds)
    n = len(s)
    sp = np.clip(s, 0, None)
    # slow wander of the direction, a kink or two where a leader once broke
    ph = rng.uniform(0, 100, 4)
    tx = np.full(n, lean * math.cos(lean_az)); ty = np.full(n, lean * math.sin(lean_az))
    for i in range(n):
        tx[i] += wob * (N.n2(s[i] / 3.1, ph[0], 11) + 0.5 * N.n2(s[i] / 0.9, ph[1], 12))
        ty[i] += wob * (N.n2(s[i] / 3.1, ph[2], 13) + 0.5 * N.n2(s[i] / 0.9, ph[3], 14))
    for _ in range(rng.integers(0, 3)):
        sk = rng.uniform(0.35, 0.85) * H; a = rng.uniform(0, 2 * math.pi); k = wob * rng.uniform(0.6, 1.8)
        w = np.exp(-((s - sk) / 0.35) ** 2)
        tx += k * w * math.cos(a); ty += k * w * math.sin(a)
    # pistol butt: the snow pack pushes young trunks over, they straighten up again
    tx += base_curve * np.exp(-sp / 1.1) * math.cos(lean_az); ty += base_curve * np.exp(-sp / 1.1) * math.sin(lean_az)
    if top_len > 0:
        w = np.clip((s - (H - top_len)) / top_len, 0, 1) ** 1.4 * top_bend
        tx = tx * np.cos(w) + np.sin(w) * math.cos(top_az)
        ty = ty * np.cos(w) + np.sin(w) * math.sin(top_az)
        tz = np.cos(w)
    else:
        tz = np.ones(n)
    L = np.sqrt(tx ** 2 + ty ** 2 + tz ** 2)
    x = np.cumsum(tx / L) * ds; y = np.cumsum(ty / L) * ds; z = np.cumsum(tz / L) * ds
    i0 = int(np.argmin(np.abs(s)))
    x += x0 - x[i0]; y += y0 - y[i0]; z += -z[i0]
    u = np.clip(s / H, 0, 1)
    r = r0 * (1 - u) ** 0.85 + 0.0035 + 0.10 * r0 * np.exp(-sp / 0.5)
    return np.stack([x, y, z, r, s], 1)


def at(st, s):
    """Position, direction and radius of a stem at arc length s."""
    p = np.array([np.interp(s, st[:, 4], st[:, k]) for k in range(4)])
    a = np.array([np.interp(s + 0.06, st[:, 4], st[:, k]) for k in range(3)])
    b = np.array([np.interp(s - 0.06, st[:, 4], st[:, k]) for k in range(3)])
    d = a - b
    return p[:3], d / np.linalg.norm(d), p[3]


# ------------------------------------------------------------------------------------------- branches

@njit(**_F)
def _outline(s, live0):
    """Half width of a fir spray relative to its length-dependent maximum."""
    a = N.smoothstep(live0 * 0.4, live0 + 0.22, s)
    b = (s - 0.42) / 0.62
    e = 1.0 if s < 0.42 else math.sqrt(max(1.0 - b * b, 0.0))
    return a * (0.10 + 0.90 * e)


@njit(**_F)
def branch(out, n, p, az, e0, e1, tipup, L, roll, width, live0, bid, rad0, droop, dead, need, nlen, fine, seed):
    """Grow one primary branch with its flat spray. Returns the new segment count.

    e0, e1: elevation (rad) at the trunk and where the load has bent it to; tipup: the last part rises again.
    live0: fraction of the length next to the trunk that is bare; dead: a needle-less, broken twig.
    fine: spacing multiplier for the side shoots (1 = full detail)."""
    np.random.seed(seed)
    stack = np.empty((6000, 15), np.float64)
    m = max(2, int(round(L / SEG))); dl = L / m
    ph1 = _u(0, 50); ph2 = _u(0, 50)
    x, y, z = p[0], p[1], p[2]
    cr, sr = math.cos(roll), math.sin(roll)
    node = _u(0, 0.06); half = 0
    top = 0; shoot = n
    for i in range(m):
        if n >= len(out):
            return n
        s = (i + 0.5) / m
        w = s ** 0.75
        e = e0 + (e1 - e0) * (w * w * (3 - 2 * w)) + tipup * max(0.0, (s - 0.6) / 0.4) ** 2 + 0.10 * N.n2(s * L / 0.30, ph1, 5)
        a = az + 0.16 * N.n2(s * L / 0.55, ph2, 6) + (0.25 * N.n2(s * L / 0.16, ph2, 7) if dead else 0.0)
        ce = math.cos(e)
        dx, dy, dz = ce * math.cos(a), ce * math.sin(a), math.sin(e)
        # frame: b across the spray (horizontal), u up; rolled
        bx, by, bz = -math.sin(a), math.cos(a), 0.0
        ux, uy, uz = _cross(dx, dy, dz, bx, by, bz)
        if uz < 0:
            ux, uy, uz = -ux, -uy, -uz
        ux, uy, uz, bx, by, bz = (ux * cr + bx * sr, uy * cr + by * sr, uz * cr + bz * sr,
                                  bx * cr - ux * sr, by * cr - uy * sr, bz * cr - uz * sr)
        qx, qy, qz = x + dx * dl, y + dy * dl, z + dz * dl
        o = out[n]
        o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], o[8] = x, y, z, qx, qy, qz, ux, uy, uz
        o[RAD] = rad0 * (1.0 - 0.86 * s) + 0.0012
        o[NEED] = 0.0 if dead else need * N.smoothstep(0.45, 0.8, s) if L > 0.5 else need * N.smoothstep(0.05, 0.4, s)
        o[TIP] = 1.0 if i == m - 1 else 0.0
        o[ORD], o[BID], o[S], o[NLEN], o[RND], o[SHOOT], o[RIM] = 1, bid, s, nlen, np.random.random(), shoot, s
        n += 1
        # side shoots: a strong pair at every yearly node, weaker ones in between
        node += dl
        nsp = (0.082 + 0.028 * min(L, 1.8)) * fine if not dead else 0.15
        fire = 0
        if node >= nsp:
            node = _u(-0.12, 0.12) * nsp; fire = 1; half = 0
        elif node >= 0.5 * nsp and half == 0:
            half = 1; fire = 2
        if fire > 0:
            lv = N.smoothstep(live0 - 0.08, live0 + 0.10, s)
            for side in (-1, 1):
                l2 = width * L * _outline(s, live0) * (_u(0.70, 1.18) if fire == 1 else _u(0.18, 0.48))
                keep = (0.94 if fire == 1 else 0.6) if lv > 0.5 else 0.33
                if dead:
                    l2 = L * 0.32 * (1.05 - s) * _u(0.3, 1.3); keep = 0.7 if fire == 1 else 0.3
                elif lv < 0.5:
                    l2 = max(l2, L * 0.22 * _u(0.3, 1.0))
                if np.random.random() < keep and l2 > 0.018 and top < len(stack):
                    phi = (math.radians(64) - math.radians(26) * s) * _u(0.84, 1.16)
                    roof = _u(0.06, 0.42)
                    c, q = math.cos(phi), math.sin(phi) * side
                    cd, sd = math.cos(roof), math.sin(roof) * abs(q)
                    vx = c * dx + q * cd * bx - sd * ux
                    vy = c * dy + q * cd * by - sd * uy
                    vz = c * dz + q * cd * bz - sd * uz
                    vx, vy, vz = _nrm(vx, vy, vz)
                    k = stack[top]
                    k[0], k[1], k[2], k[3], k[4], k[5] = x, y, z, vx, vy, vz
                    k[6], k[7], k[8] = ux, uy, uz
                    k[9], k[10], k[11], k[12], k[13], k[14] = l2, 2, s, lv, min(rad0 * 0.45, 0.0012 + 0.006 * l2), N.smoothstep(0.80, 1.0, s)
                    top += 1
        x, y, z = qx, qy, qz

    while top > 0:
        top -= 1
        k = stack[top]
        x, y, z, dx, dy, dz, ux, uy, uz = k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8]
        l, order, s, lv, rd, rim0 = k[9], int(k[10]), k[11], k[12], k[13], k[14]
        m = max(1, int(round(l / SEG))); dl = l / m
        g = droop * (0.9 if order == 2 else 2.4) * (0.5 if dead else 1.0)
        node = _u(0.0, 0.04)
        shoot = n
        for i in range(m):
            if n >= len(out):
                return n
            t = (i + 0.5) / m
            j = 0.10 if not dead else 0.28
            dx, dy, dz = _nrm(dx + _u(-j, j), dy + _u(-j, j), dz + _u(-j, j) - g * dl)
            # keep the spray normal perpendicular
            c = ux * dx + uy * dy + uz * dz
            ux, uy, uz = _nrm(ux - c * dx, uy - c * dy, uz - c * dz)
            qx, qy, qz = x + dx * dl, y + dy * dl, z + dz * dl
            o = out[n]
            o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], o[8] = x, y, z, qx, qy, qz, ux, uy, uz
            o[RAD] = rd * (1.0 - 0.7 * t) + 0.0006
            o[NEED] = 0.0 if (dead or lv < 0.35) else need * (N.smoothstep(0.0, 0.3, t + 0.02 / l) if order == 2 else 1.0)
            o[TIP] = 1.0 if i == m - 1 else 0.0
            rim = max(rim0, t) if order == 2 else min(1.0, rim0 + 0.14 * t)
            o[ORD], o[BID], o[S], o[NLEN], o[RND], o[SHOOT], o[RIM] = order, bid, s, nlen * _u(0.85, 1.12), np.random.random(), shoot, rim
            n += 1
            if order < 4 and l > (0.055 if order == 2 else 0.098):
                node += dl
                nsp = (0.060 if not dead else 0.10) * fine
                if node >= nsp:
                    node = _u(-0.15, 0.15) * nsp
                    bx, by, bz = _cross(ux, uy, uz, dx, dy, dz)
                    for side in (-1, 1):
                        if order == 2:
                            l3 = min(0.46 * l, 0.115) * (1.0 - 0.62 * t) * _u(0.62, 1.22)
                        else:
                            l3 = min(0.5 * l, 0.05) * (1.0 - 0.5 * t) * _u(0.6, 1.2)
                        if dead:
                            l3 *= 0.8
                        if l3 > 0.016 and np.random.random() < (0.95 if not dead else 0.5) and top < len(stack):
                            phi = math.radians(52) * _u(0.80, 1.18)
                            c, q = math.cos(phi), math.sin(phi) * side
                            lift = _u(-0.28, 0.20)
                            vx, vy, vz = _nrm(c * dx + q * bx + lift * ux, c * dy + q * by + lift * uy, c * dz + q * bz + lift * uz)
                            k2 = stack[top]
                            k2[0], k2[1], k2[2], k2[3], k2[4], k2[5] = x, y, z, vx, vy, vz
                            k2[6], k2[7], k2[8] = ux, uy, uz
                            k2[9], k2[10], k2[11], k2[12], k2[13], k2[14] = l3, order + 1, s, lv, 0.0011, rim
                            top += 1
            x, y, z = qx, qy, qz
    return n


# ---------------------------------------------------------------------------------------------- crowns

def crown_profile(u, uw, p, foot):
    """Relative crown radius over relative height u; widest at uw, spire above, slightly drawn in below."""
    u = np.asarray(u, float)
    a = np.clip((1 - u) / (1 - uw), 0, 1) ** p
    b = foot + (1 - foot) * np.clip(u / max(uw, 1e-6), 0, 1)
    return np.where(u > uw, a, np.maximum(b, 0.0))


def grow_stem(st, H, bid0, seed, R, uw=0.18, p=0.72, foot=0.9, crown0=-1.1, dead_to=0.0, whorl=0.27, per=4,
              inter=2, fill=3, e_low=-24., e_top=24., bend_low=-62., bend_top=-14., tipup=18., width=0.40, asym=0.15, asym_az=0.0,
              gap=0.07, need=1.0, nlen=0.024, fine=1.0, load=1.0, dumped=0.10, ragged=0.22, shrink_top=1.0, live0=0.22, dead_step=0.125,
              cap=1500000):
    """All branches of one stem. Returns (segments, branch table).

    Branch table columns: arc length on the stem, azimuth, length, dumped flag, dead flag, relative height."""
    rng = np.random.default_rng(seed)
    out = np.empty((cap, NC), np.float32)
    n, bid, tab = 0, bid0, []

    def add(s, az, Lf, dead=False, small=False):
        nonlocal n, bid
        u = max(s, 0) / H
        Rl = R * float(crown_profile(u, uw, p, foot)) * shrink_top ** (u ** 3)
        rag = 1 + ragged * N.n2(s / 0.95 + 3.3 * math.cos(az), 2.2 * math.sin(az) + 0.37 * seed, 21) \
            + 0.5 * ragged * N.n2(s / 0.33 + 2.2 * math.cos(az), 2.2 * math.sin(az), 22)
        reach = max(Rl * rag * Lf * (1 + asym * math.cos(az - asym_az)), 0.035 + 0.03 * rng.random())
        k = u ** 1.4
        ld = load * rng.uniform(0.72, 1.25)
        dump = (rng.random() < dumped) and not dead and 0.04 < u < 0.93
        if dump:
            ld *= 0.55
        e0 = math.radians(e_low + (e_top - e_low) * k + rng.normal(0, 7))
        e1 = e0 + (math.radians(bend_low + (bend_top - bend_low) * k) - e0) * ld + math.radians(rng.normal(0, 5))
        e1 = max(e1, math.radians(-80))
        # length from the horizontal reach
        ss = np.linspace(0.02, 1, 24); w = ss ** 0.75; ee = e0 + (e1 - e0) * (w * w * (3 - 2 * w))
        tu = math.radians(tipup) * rng.uniform(0.3, 1.3)
        ee = ee + tu * np.clip((ss - 0.6) / 0.4, 0, None) ** 2
        L = min(reach / max(np.cos(ee).mean(), 0.42), reach * 2.2)
        pos, d, rs = at(st, s)
        pos = pos + 0.6 * rs * np.array([math.cos(az), math.sin(az), 0])
        lv = live0 * min(1.0, L / 0.9) * (0.4 + 0.6 * (1 - k)) * (0.3 if small else 1.0)
        if dead:
            L = min(R, 1.3) * rng.uniform(0.2, 0.95) * (0.4 + 0.6 * Lf); e1 = e0 + (e1 - e0) * 0.6
        rad0 = 0.0030 + 0.0062 * L if not dead else 0.002 + 0.0055 * L
        wd = width * (1.25 - 0.28 * min(L, 2.0)) * rng.uniform(0.82, 1.2)
        n = branch(out, n, pos, az, e0, e1, tu, L, rng.normal(0, 0.20), wd, lv, bid, rad0, 1.15 * ld, dead, need, nlen,
                   fine, int(rng.integers(1, 2 ** 31 - 1)))
        tab.append((s, az, L, dump, dead, u, bid))
        bid += 1

    # whorls: loosely clustered, never regular
    s = crown0 + rng.uniform(0, whorl)
    az = rng.uniform(0, 2 * math.pi)
    while s < H - 0.10 and crown0 < H:
        u = max(s, 0) / H
        sp = whorl * (1.0 - 0.45 * u ** 2) * rng.uniform(0.6, 1.45)
        m = per + rng.integers(-1, 2)
        az += rng.uniform(0.5, 1.2)
        for k in range(m):
            if rng.random() < gap:
                continue
            add(min(s + rng.normal(0, 0.05), H - 0.05), az + 2 * math.pi * k / m + rng.normal(0, 0.27), rng.lognormal(0, 0.16))
        for k in range(rng.integers(max(inter - 1, 0), inter + 2)):
            add(min(s + rng.uniform(0.15, 0.9) * sp, H - 0.05), rng.uniform(0, 2 * math.pi), rng.uniform(0.35, 0.88))
        for k in range(fill if u < 0.9 else 0):         # short inner sprays that hide the trunk
            add(min(s + rng.uniform(0.0, 1.0) * sp, H - 0.05), rng.uniform(0, 2 * math.pi), rng.uniform(0.16, 0.42), small=True)
        s += sp
    # dead twigs under the crown
    s = -0.2
    while s < dead_to:
        k = 1 - 0.5 * max(s, 0) / max(dead_to, 0.1)
        add(max(s, 0.1), rng.uniform(0, 2 * math.pi), rng.uniform(0.3, 1.0) * k, dead=True)
        s += dead_step * rng.uniform(0.25, 1.75)
    # the leader itself: a needle-covered shoot
    k0 = int(np.searchsorted(st[:, 4], H - min(0.6, 0.12 * H)))
    k1 = len(st) - 1
    for i in range(k0, k1 if crown0 < H else k0):
        o = out[n]
        o[:3], o[3:6] = st[i, :3], st[i + 1, :3]
        o[6:9] = (1, 0, 0)
        o[RAD], o[NEED], o[TIP], o[ORD], o[BID], o[S], o[NLEN], o[RND], o[SHOOT], o[RIM] = st[i, 3], need, i == k1 - 1, 1, bid, 1, nlen, rng.random(), n, 0
        n += 1
    tab.append((H, 0, 0.5, False, False, 1.0, bid))
    if n >= cap:
        print("WARNING: segment table full")
    return out[:n].copy(), np.array(tab, np.float64)
