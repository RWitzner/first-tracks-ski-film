"""Snow on a tree, simulated: flakes drift down on slanted paths into a fine voxel grid that holds the shoots,
stick where they land, slide to the best supported place nearby and slowly build the pillows, bridges, overhangs
and sheltered dark gaps that make a real snow-laden fir. Also visibility (what can never be seen is not built)."""
import math
import numpy as np
from numba import njit, prange
from shared import noise as N
from trees import grow as G

_F = dict(fastmath=True, cache=True)
EMPTY, NEEDLE, SNOW, WOOD, MOUND, TIPS, DEAD = 0, 1, 2, 3, 4, 5, 6


# ------------------------------------------------------------------------------------------ rasterising

@njit(**_F)
def raster_segments(grid, bid, seg, dead, ox, oy, oz, h, spread, fill, seed, rim_lo, rim_hi):
    """Mark the voxels touched by twigs. Needles widen a twig sideways by spread metres (porous: probability fill).
    The outer part of a spray (beyond a random limit rim_lo..rim_hi per branch) is springy and holds little snow."""
    np.random.seed(seed)
    nx, ny, nz = grid.shape
    for q in range(len(seg)):
        s = seg[q]
        dx, dy, dz = s[3] - s[0], s[4] - s[1], s[5] - s[2]
        l = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
        ux, uy, uz = s[6], s[7], s[8]
        bx = uy * dz / l - uz * dy / l; by = uz * dx / l - ux * dz / l; bz = ux * dy / l - uy * dx / l
        m = max(1, int(l / (0.6 * h) + 0.5))
        live = s[G.NEED] > 0.3
        k = 3 if live else 1
        lim = rim_lo + (rim_hi - rim_lo) * N.rnd(int(s[G.BID]), 7, 1, seed) + 0.10 * (s[G.RND] - 0.5)
        kind = DEAD if s[G.NEED] <= 0.0 and s[G.RAD] < 0.012 and s[G.ORD] > 0.5 and s[G.S] >= 0 and dead[int(s[G.BID])] else (TIPS if s[G.RIM] > lim else NEEDLE)
        for a in range(m):
            t = (a + 0.5) / m
            for c in range(k):
                o = 0.0 if c == 0 else (spread if c == 1 else -spread)
                if c > 0 and np.random.random() > fill:
                    continue
                i = int((s[0] + dx * t + bx * o - ox) / h)
                j = int((s[1] + dy * t + by * o - oy) / h)
                z = int((s[2] + dz * t + bz * o - oz) / h)
                if 0 <= i < nx and 0 <= j < ny and 0 <= z < nz and grid[i, j, z] == 0:
                    grid[i, j, z] = kind
                    bid[i, j, z] = int(s[G.BID])


@njit(**_F)
def raster_stem(grid, bid, st, ox, oy, oz, h, b):
    nx, ny, nz = grid.shape
    for q in range(len(st) - 1):
        for a in range(4):
            t = a / 4.0
            x = st[q, 0] + (st[q + 1, 0] - st[q, 0]) * t; y = st[q, 1] + (st[q + 1, 1] - st[q, 1]) * t
            z = st[q, 2] + (st[q + 1, 2] - st[q, 2]) * t; r = st[q, 3]
            k = int((z - oz) / h)
            if k < 0 or k >= nz:
                continue
            w = int(r / h) + 1
            ci = (x - ox) / h; cj = (y - oy) / h
            for i in range(int(ci) - w, int(ci) + w + 1):
                for j in range(int(cj) - w, int(cj) + w + 1):
                    if 0 <= i < nx and 0 <= j < ny:
                        d = (i + 0.5 - ci) ** 2 + (j + 0.5 - cj) ** 2
                        if d <= (r / h) ** 2 or (i == int(ci) and j == int(cj)):
                            grid[i, j, k] = WOOD
                            bid[i, j, k] = b


# -------------------------------------------------------------------------------------------- snowfall

@njit(inline="always", **_F)
def _coord(g, i, j, k):
    """Weighted number of occupied neighbours (max 18.4)."""
    s = 0.0
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                if g[i + a, j + b, k + c]:
                    m = abs(a) + abs(b) + abs(c)
                    if m == 1:
                        s += 1.0
                    elif m == 2:
                        s += 0.7
                    elif m == 3:
                        s += 0.5
    return s


@njit(**_F)
def snowfall(grid, bid, n, wx, wy, sig, p_wood, p_tip, p_side, gravity, compact, seed, k_floor):
    """Let n flakes fall. wx, wy: mean slope of the paths, sig: turbulence of the slope.
    p_side: chance to stick to a vertical face; gravity: preference for lower places; compact: how many steps a flake
    may search for a better seat (surface tension). Returns the number that stuck."""
    np.random.seed(seed)
    nx, ny, nz = grid.shape
    stuck = 0
    for _ in range(n):
        sx = wx + sig * np.random.standard_normal(); sy = wy + sig * np.random.standard_normal()
        m = max(1.0, max(abs(sx), abs(sy)))
        dx = sx / m; dy = sy / m; dz = -1.0 / m
        at = float(nx * ny); ax = ny * nz * abs(sx); ay = nx * nz * abs(sy)
        r = np.random.random() * (at + ax + ay)
        if r < at:
            x = 2 + np.random.random() * (nx - 4); y = 2 + np.random.random() * (ny - 4); z = nz - 2.5
        elif r < at + ax:
            x = 2.0 if sx > 0 else nx - 2.001
            y = 2 + np.random.random() * (ny - 4); z = 2 + np.random.random() * (nz - 4)
        else:
            y = 2.0 if sy > 0 else ny - 2.001
            x = 2 + np.random.random() * (nx - 4); z = 2 + np.random.random() * (nz - 4)
        i, j, k = int(x), int(y), int(z)
        if grid[i, j, k]:
            continue
        falls = 0
        while True:
            x += dx; y += dy; z += dz
            i2, j2, k2 = int(x), int(y), int(z)
            if i2 < 2 or j2 < 2 or k2 < 2 or i2 > nx - 3 or j2 > ny - 3 or k2 > nz - 3:
                break
            hit = grid[i2, j2, k2]
            if hit == 0:
                i, j, k = i2, j2, k2
                continue
            if i < 2 or j < 2 or k < 2 or i > nx - 3 or j > ny - 3 or k > nz - 3:
                break
            if hit == WOOD:                     # only a real ledge holds snow (the steps of the grid are not real)
                if np.random.random() > p_wood or k <= k2:
                    break
                flat = 0
                for a in range(-1, 2):
                    for q in range(-1, 2):
                        if grid[i2 + a, j2 + q, k2] == WOOD and grid[i2 + a, j2 + q, k2 + 1] != WOOD:
                            flat += 1
                if flat < 7:
                    break
            if hit == DEAD:                     # a line of snow along the top of a dead twig
                if k <= k2 or np.random.random() > 0.5:
                    break
                grid[i, j, k] = SNOW
                bid[i, j, k] = bid[i2, j2, k2]
                stuck += 1
                break
            if hit == TIPS and np.random.random() > p_tip:
                if np.random.random() < 0.4:
                    break
                i, j, k = i2, j2, k2        # slips through the springy shoots
                continue
            b = bid[i2, j2, k2]
            c0 = _coord(grid, i, j, k)
            for it in range(compact):
                best = c0 + 0.25 + 0.5 * np.random.random(); bi = 0; bj = 0; bk = 0; found = False
                for dk in range(-1, 1):
                    for a in range(-1, 2):
                        for q in range(-1, 2):
                            if dk == 0 and a == 0 and q == 0:
                                continue
                            if grid[i + a, j + q, k + dk]:
                                continue
                            c = _coord(grid, i + a, j + q, k + dk) - (gravity * dk)
                            if c > best:
                                best = c; bi, bj, bk = a, q, dk; found = True
                if not found:
                    break
                i += bi; j += bj; k += bk
                if i < 2 or j < 2 or k < 2 or i > nx - 3 or j > ny - 3:
                    break
                c0 = _coord(grid, i, j, k)
            if i < 2 or j < 2 or k < 2 or i > nx - 3 or j > ny - 3:
                break
            below = 0
            for a in range(-1, 2):
                for q in range(-1, 2):
                    if grid[i + a, j + q, k - 1]:
                        below += 1
            ok = below >= 2 or np.random.random() < p_side
            if ok and c0 < 2.2 and np.random.random() < 0.55:
                ok = False
            if ok:
                grid[i, j, k] = SNOW
                bid[i, j, k] = b
                stuck += 1
                break
            falls += 1
            if falls > 3:
                break
            dx = 0.0; dy = 0.0; dz = -1.0
            x, y, z = i + 0.5, j + 0.5, k + 0.5
            if k <= k_floor:
                break
    return stuck


@njit(**_F)
def branch_load(grid, bid, nb):
    out = np.zeros(nb, np.int64)
    g = grid.ravel(); b = bid.ravel()
    for i in range(g.size):
        if g[i] == SNOW and 0 <= b[i] < nb:
            out[b[i]] += 1
    return out


@njit(parallel=True, **_F)
def shed(grid, bid, dump, keep, h, seed):
    """Remove the snow from branches that have dropped their load. dump[b]: 0 none .. 1 everything; a ragged rest stays."""
    nx, ny, nz = grid.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if grid[i, j, k] == SNOW:
                    b = bid[i, j, k]
                    if b < 0 or b >= len(dump):
                        continue
                    d = dump[b]
                    if d > 0.0:
                        v = N.n3(i * h / 0.11, j * h / 0.11, k * h / 0.11, seed + 7 * b) + 0.4 * N.n3(i * h / 0.035, j * h / 0.035, k * h / 0.035, seed + 3)
                        if v > keep - 1.6 * (1.0 - d):
                            continue
                        grid[i, j, k] = EMPTY


# ----------------------------------------------------------------------------------------------- field

@njit(parallel=True, **_F)
def snow_field(grid, fill_need):
    """1 where there is snow. Twigs buried in snow count as snow, so pillows are solid."""
    nx, ny, nz = grid.shape
    out = np.zeros((nx, ny, nz), np.float32)
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                g = grid[i, j, k]
                if g == SNOW or g == MOUND:
                    out[i, j, k] = 1.0
                elif g == NEEDLE or g == TIPS or g == DEAD or g == EMPTY:
                    c = 0
                    for a in range(-1, 2):
                        for b in range(-1, 2):
                            for q in range(-1, 2):
                                if grid[i + a, j + b, k + q] == SNOW:
                                    c += 1
                    if c >= (fill_need if g != EMPTY else 17):
                        out[i, j, k] = 1.0
    return out


@njit(parallel=True, **_F)
def _blur_z(a, w):
    nx, ny, nz = a.shape
    r = len(w) // 2
    out = np.zeros_like(a)
    for i in prange(nx):
        for j in range(ny):
            src = a[i, j]; dst = out[i, j]
            for k in range(r, nz - r):
                s = 0.0
                for q in range(-r, r + 1):
                    s += src[k + q] * w[q + r]
                dst[k] = s
    return out


@njit(parallel=True, **_F)
def _blur_y(a, w):
    nx, ny, nz = a.shape
    r = len(w) // 2
    out = np.zeros_like(a)
    for i in prange(nx):
        for j in range(r, ny - r):
            dst = out[i, j]
            for q in range(-r, r + 1):
                src = a[i, j + q]; f = w[q + r]
                for k in range(nz):
                    dst[k] += f * src[k]
    return out


@njit(parallel=True, **_F)
def _blur_x(a, w):
    nx, ny, nz = a.shape
    r = len(w) // 2
    out = np.zeros_like(a)
    for i in prange(r, nx - r):
        for j in range(ny):
            dst = out[i, j]
            for q in range(-r, r + 1):
                src = a[i + q, j]; f = w[q + r]
                for k in range(nz):
                    dst[k] += f * src[k]
    return out


@njit(**_F)
def bare_tips(grid, seg, ox, oy, oz, h, seed, z0, z1, share):
    """Many outer shoots have shaken off the snow at their very ends, so dark needles stick out of the rim of a pad. Fades
    out between the heights z0 and z1. The shoots themselves stay, so the outline of the tree does not change."""
    nx, ny, nz = grid.shape
    for q in range(len(seg)):
        s = seg[q]
        if s[G.NEED] < 0.3 or s[G.ORD] < 1.5 or s[2] > z1 or s[2] < -0.4:
            continue
        x, y, z = 0.5 * (s[0] + s[3]), 0.5 * (s[1] + s[4]), 0.5 * (s[2] + s[5])
        p = share * (1.0 - N.smoothstep(z0, z1, z)) * min(max(0.55 + 1.5 * N.n3(x / 0.22, y / 0.22, z / 0.22, seed + 2), 0.0), 1.0)
        if N.rnd(int(s[G.SHOOT]), 11, 3, seed) > p:
            continue
        lim = 0.70 + 0.24 * N.rnd(int(s[G.SHOOT]), 12, 3, seed)
        if s[G.RIM] < lim:
            continue
        g = (s[G.RIM] - lim) / (1.0 - lim + 1e-3)
        r = 1.7 + 1.3 * g                       # voxels: a notch that gets wider towards the end
        up = 0.05 + 0.20 * min(1.0, 2.0 * g)    # metres of snow gone above the shoot
        ci, cj, ck = (x - ox) / h, (y - oy) / h, (z - oz) / h
        w = int(r) + 1
        for i in range(max(int(ci) - w, 1), min(int(ci) + w + 2, nx - 1)):
            for j in range(max(int(cj) - w, 1), min(int(cj) + w + 2, ny - 1)):
                d2 = (i + 0.5 - ci) ** 2 + (j + 0.5 - cj) ** 2
                if d2 > r * r:
                    continue
                e = math.sqrt(r * r - d2)
                for k in range(max(int(ck - e), 1), min(int(ck + e + up / h) + 1, nz - 1)):
                    if grid[i, j, k] == SNOW:
                        grid[i, j, k] = EMPTY


@njit(**_F)
def drop_floating(grid, kmax, hold=0.07):
    """Remove lumps of snow (below voxel layer kmax) that hang on no shoot or stem, or hardly touch one: lumps of which less
    than the share hold of the voxels lies against wood or needles."""
    nx, ny, nz = grid.shape
    kmax = min(kmax, nz - 2)
    seen = np.zeros((nx, ny, kmax + 1), np.bool_)
    st = np.empty((1 << 20, 3), np.int32); gone = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, kmax + 1):
                if grid[i, j, k] != SNOW or seen[i, j, k]:
                    continue
                seen[i, j, k] = True; st[0, 0], st[0, 1], st[0, 2] = i, j, k; n = 1; m = 0; touch = 0; more = False
                while m < n:
                    a, b, c = st[m, 0], st[m, 1], st[m, 2]; m += 1
                    if c == kmax:
                        more = True             # goes on above
                    t = False
                    for q in range(6):
                        x = a + (1 if q == 0 else -1 if q == 1 else 0); y = b + (1 if q == 2 else -1 if q == 3 else 0)
                        z = c + (1 if q == 4 else -1 if q == 5 else 0)
                        if not (0 < x < nx - 1 and 0 < y < ny - 1 and 0 < z <= kmax):
                            continue
                        g = grid[x, y, z]
                        if g == SNOW:
                            if not seen[x, y, z]:
                                seen[x, y, z] = True
                                if n + 1 >= len(st):
                                    st = np.concatenate((st, np.empty((len(st), 3), np.int32)))
                                st[n, 0], st[n, 1], st[n, 2] = x, y, z; n += 1
                        elif g != EMPTY:
                            t = True
                    if t:
                        touch += 1
                if not more and touch < hold * n and n < 40000:
                    for m in range(n):
                        grid[st[m, 0], st[m, 1], st[m, 2]] = EMPTY
                    gone += n
    return gone


@njit(parallel=True, **_F)
def crumble(f, ox, oy, oz, h, amp, seed, z0, z1):
    """Undersides and lower rims are broken up into crumbs, the top stays as the snow settled."""
    nx, ny, nz = f.shape
    out = f.copy()
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                v = f[i, j, k]
                if 0.03 < v < 0.97:
                    z = oz + k * h
                    if z > z1:
                        continue
                    gx = f[i + 1, j, k] - f[i - 1, j, k]; gy = f[i, j + 1, k] - f[i, j - 1, k]; gz = f[i, j, k + 1] - f[i, j, k - 1]
                    u = gz / (math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-6)        # 1: snow above, air below
                    near = 1.0 - N.smoothstep(z0, z1, z)
                    w = N.smoothstep(-0.45, 0.45, u) * near
                    x, y = ox + i * h, oy + j * h
                    c = 0.0
                    if w > 0.0:
                        c = w * (0.75 * N.n3(x / 0.034, y / 0.034, z / 0.034, seed) + 0.75 * N.n3(x / 0.019, y / 0.019, z / 0.019, seed + 1) - 0.10)
                    # clods on the upper side too: rounded, with narrow seams between them
                    t = N.n3(x / 0.062, y / 0.062, z / 0.055, seed + 2)
                    c += 0.48 * near * (math.sqrt(t * t + 0.012) * 2.4 - 0.62)
                    out[i, j, k] = v + 4.0 * v * (1.0 - v) * amp * c
    return out


def _kernel(sigma):
    r = max(1, int(math.ceil(2.6 * sigma)))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return (w / w.sum()).astype(np.float32)


def blur(a, sigma, sigma_z=None):
    w = _kernel(sigma)
    return _blur_x(_blur_y(_blur_z(a, _kernel(sigma_z or sigma)), w), w)


@njit(parallel=True, **_F)
def close_gaps(f, wide, lo, hi):
    """Cohesive snow spans small holes and notches: where the widely blurred field is dense, fill up."""
    nx, ny, nz = f.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                w = wide[i, j, k]
                if w > lo:
                    t = min((w - lo) / (hi - lo), 1.0)
                    if t > f[i, j, k]:
                        f[i, j, k] = t
    return f


@njit(parallel=True, **_F)
def grain(f, ox, oy, oz, h, a1, w1, a2, w2, seed):
    """Lumps: add noise to the field near its surface (moves the surface by roughly amplitude * blur width)."""
    nx, ny, nz = f.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                v = f[i, j, k]
                if 0.02 < v < 0.98:
                    x, y, z = ox + i * h, oy + j * h, oz + k * h
                    q = 4.0 * v * (1.0 - v)
                    # rounded clumps with creases between them, plus fine crumbs
                    c = 1.6 * abs(N.n3(x / w1, y / w1, z / w1, seed)) - 0.42
                    f[i, j, k] = v + q * (a1 * c + a2 * N.n3(x / w2, y / w2, z / w2, seed + 1))
    return f


@njit(parallel=True, **_F)
def halve(f):
    nx, ny, nz = f.shape[0] // 2, f.shape[1] // 2, f.shape[2] // 2
    o = np.empty((nx, ny, nz), np.float32)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                s = 0.0
                for a in range(2):
                    for b in range(2):
                        for c in range(2):
                            s += f[2 * i + a, 2 * j + b, 2 * k + c]
                o[i, j, k] = s * 0.125
    return o


# ------------------------------------------------------------------------------------------ visibility

@njit(parallel=True, **_F)
def sample(f, p, ox, oy, oz, h):
    """Field value at points (trilinear)."""
    out = np.zeros(len(p), np.float32)
    nx, ny, nz = f.shape
    for q in prange(len(p)):
        x, y, z = (p[q, 0] - ox) / h - 0.5, (p[q, 1] - oy) / h - 0.5, (p[q, 2] - oz) / h - 0.5
        i, j, k = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
        if 0 <= i < nx - 1 and 0 <= j < ny - 1 and 0 <= k < nz - 1:
            x -= i; y -= j; z -= k
            s = 0.0
            for a in range(2):
                for b in range(2):
                    for c in range(2):
                        s += f[i + a, j + b, k + c] * (x if a else 1 - x) * (y if b else 1 - y) * (z if c else 1 - z)
            out[q] = s
    return out


@njit(parallel=True, **_F)
def solid_grid(grid, f):
    """Optical depth grid at half resolution: snow and wood block everything."""
    nx, ny, nz = f.shape[0] // 2, f.shape[1] // 2, f.shape[2] // 2
    o = np.zeros((nx, ny, nz), np.float32)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                s = 0.0; w = False
                for a in range(2):
                    for b in range(2):
                        for c in range(2):
                            s += f[2 * i + a, 2 * j + b, 2 * k + c]
                            if grid[2 * i + a, 2 * j + b, 2 * k + c] == WOOD:
                                w = True
                o[i, j, k] = 30.0 if (s > 4.0 or w) else 0.0
    return o


@njit(**_F)
def add_foliage(o, seg, ox, oy, oz, h2, tau):
    nx, ny, nz = o.shape
    for q in range(len(seg)):
        s = seg[q]
        if s[G.NEED] < 0.3:
            continue
        l = math.sqrt((s[3] - s[0]) ** 2 + (s[4] - s[1]) ** 2 + (s[5] - s[2]) ** 2)
        for a in range(2):
            t = 0.25 + 0.5 * a
            i = int((s[0] + (s[3] - s[0]) * t - ox) / h2); j = int((s[1] + (s[4] - s[1]) * t - oy) / h2)
            k = int((s[2] + (s[5] - s[2]) * t - oz) / h2)
            if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz:
                o[i, j, k] += tau * 0.5 * l / 0.035


def directions(n, lo=-60.0, hi=75.0):
    """Evenly spread directions between two elevations."""
    a, b = math.sin(math.radians(lo)), math.sin(math.radians(hi))
    z = a + (b - a) * (np.arange(n) + 0.5) / n
    ph = np.arange(n) * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)


@njit(parallel=True, **_F)
def visibility(o, p, nrm, dirs, ox, oy, oz, h2, start):
    """Mean transmittance from points to the outside. nrm (0,0,0): all directions, else only the half space above it."""
    nx, ny, nz = o.shape
    out = np.zeros(len(p), np.float32); upv = np.zeros(len(p), np.float32)
    for q in prange(len(p)):
        s = 0.0; c = 0; up = 0.0; cu = 0
        for d in range(len(dirs)):
            dx, dy, dz = dirs[d, 0], dirs[d, 1], dirs[d, 2]
            if nrm[q, 0] * dx + nrm[q, 1] * dy + nrm[q, 2] * dz < 0.0:
                continue
            c += 1
            x = (p[q, 0] - ox) / h2 + dx * start; y = (p[q, 1] - oy) / h2 + dy * start; z = (p[q, 2] - oz) / h2 + dz * start
            tau = 0.0
            while True:
                i, j, k = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
                if i < 0 or j < 0 or k < 0 or i >= nx or j >= ny or k >= nz:
                    break
                tau += o[i, j, k]
                if tau > 5.0:
                    break
                x += dx; y += dy; z += dz
            t = math.exp(-tau) if tau <= 5.0 else 0.0
            s += t
            if dz > 0.25:
                up += t; cu += 1
        out[q] = s / max(c, 1); upv[q] = up / max(cu, 1)
    return out, upv


@njit(**_F)
def mound(grid, ox, oy, oz, h, height, width, reach, seed):
    """Solid snow around the foot: a soft heap that dives under the ground surface at its rim."""
    nx, ny, nz = grid.shape
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            x, y = ox + (i + 0.5) * h, oy + (j + 0.5) * h
            r = math.sqrt(x * x + y * y)
            a = math.atan2(y, x)
            k = 1.0 + 0.22 * N.n2(1.3 * math.cos(a) + 5.0, 1.3 * math.sin(a), seed)
            d = max(r / k - 0.40 * reach, 0.0)
            z = height * math.exp(-(r / (width * k)) ** 2) - 0.80 * d * d / (d + 0.25) \
                + 0.05 * N.n2(x / 0.35, y / 0.35, seed + 1) + 0.02 * N.n2(x / 0.12, y / 0.12, seed + 2)
            if r / k > reach:
                continue
            m = int((z - oz) / h)
            for q in range(0, min(m, nz - 1)):
                if grid[i, j, q] != WOOD:
                    grid[i, j, q] = MOUND


@njit(**_F)
def pillows(grid, bid, nb, ox, oy, oz, h):
    """Per branch: snow voxels, the centre of the outer part (where it would break off), and the moments of its shape.
    Columns: 0 count, 1-4 sums weighted to the outside (x, y, z, w), 5-7 sums x y z, 8-13 sums xx xy xz yy yz zz."""
    out = np.zeros((nb, 14))
    nx, ny, nz = grid.shape
    for i in range(nx):
        for j in range(ny):
            x, y = ox + (i + 0.5) * h, oy + (j + 0.5) * h
            r2 = x * x + y * y
            for k in range(nz):
                if grid[i, j, k] == SNOW:
                    b = bid[i, j, k]
                    if 0 <= b < nb:
                        z = oz + (k + 0.5) * h
                        o = out[b]
                        w = r2 * r2
                        o[0] += 1.0
                        o[1] += w * x; o[2] += w * y; o[3] += w * z; o[4] += w
                        o[5] += x; o[6] += y; o[7] += z
                        o[8] += x * x; o[9] += x * y; o[10] += x * z; o[11] += y * y; o[12] += y * z; o[13] += z * z
    return out
