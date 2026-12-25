"""Landscape evolution kernels (numba): implicit stream-power erosion on a warped lattice, glacial troughs and
cirques, talus and snow relaxation, shadow heights. Used by terrain.py only; nothing here runs at film time."""
import math
import numpy as np
from numba import njit, prange
from shared import noise as N

F = dict(fastmath=True, cache=True)


# --- sampling -----------------------------------------------------------------------------------------

@njit(inline="always", **F)
def _cr(a, b, c, d, f):
    return b + 0.5 * f * (c - a + f * (2.0 * a - 5.0 * b + 4.0 * c - d + f * (3.0 * (b - c) + d - a)))


@njit(**F)
def cubic(g, u, v):
    """Catmull-Rom sample of g[v, u] at float column u and row v (clamped to the grid)."""
    ny, nx = g.shape
    u = min(max(u, 0.0), nx - 1.000001); v = min(max(v, 0.0), ny - 1.000001)
    j = int(u); i = int(v)
    fu = u - j; fv = v - i
    j0 = max(j - 1, 0); j2 = min(j + 1, nx - 1); j3 = min(j + 2, nx - 1)
    i0 = max(i - 1, 0); i2 = min(i + 1, ny - 1); i3 = min(i + 2, ny - 1)
    a = _cr(g[i0, j0], g[i0, j], g[i0, j2], g[i0, j3], fu)
    b = _cr(g[i, j0], g[i, j], g[i, j2], g[i, j3], fu)
    c = _cr(g[i2, j0], g[i2, j], g[i2, j2], g[i2, j3], fu)
    d = _cr(g[i3, j0], g[i3, j], g[i3, j2], g[i3, j3], fu)
    return _cr(a, b, c, d, fv)


@njit(**F)
def linear(g, u, v):
    ny, nx = g.shape
    u = min(max(u, 0.0), nx - 1.000001); v = min(max(v, 0.0), ny - 1.000001)
    j = int(u); i = int(v)
    fu = u - j; fv = v - i
    return ((g[i, j] * (1 - fu) + g[i, j + 1] * fu) * (1 - fv) + (g[i + 1, j] * (1 - fu) + g[i + 1, j + 1] * fu) * fv)


@njit(parallel=True, **F)
def sample(g, x0, y0, dx, X, Y, mode):
    """mode 3 = cubic, 1 = linear."""
    out = np.empty(X.shape, np.float32)
    a = X.ravel(); b = Y.ravel(); o = out.ravel()
    for k in prange(a.size):
        u = (a[k] - x0) / dx; v = (b[k] - y0) / dx
        o[k] = cubic(g, u, v) if mode == 3 else linear(g, u, v)
    return out


# --- warped lattice: rotates the eight flow directions locally so no compass direction is preferred ------

@njit(inline="always", **F)
def _wx(u, v, seed):
    return 3.1 * N.n2(u / 23.0, v / 23.0, seed) + 0.75 * N.n2(u / 7.1, v / 7.1, seed + 1)


@njit(inline="always", **F)
def _wy(u, v, seed):
    return 3.1 * N.n2(u / 23.0 + 7.7, v / 23.0 - 3.1, seed + 2) + 0.75 * N.n2(u / 7.1 - 1.3, v / 7.1 + 9.4, seed + 3)


@njit(parallel=True, **F)
def lattice(x0, y0, dx, nx, ny, seed):
    px = np.empty(nx * ny, np.float32); py = np.empty(nx * ny, np.float32)
    for i in prange(ny):
        for j in range(nx):
            e = min(min(i, ny - 1 - i), min(j, nx - 1 - j))
            w = min(e / 12.0, 1.0)
            px[i * nx + j] = x0 + dx * (j + w * _wx(j, i, seed))
            py[i * nx + j] = y0 + dx * (i + w * _wy(j, i, seed))
    return px, py


@njit(parallel=True, **F)
def unwarp(h, x0, y0, dx, nx, ny, seed):
    """Resample a field living on the warped lattice to the regular grid."""
    g = h.reshape(ny, nx)
    out = np.empty((ny, nx), np.float32)
    for i in prange(ny):
        for j in range(nx):
            u = float(j); v = float(i)
            for it in range(14):
                e = min(min(v, ny - 1 - v), min(u, nx - 1 - u))
                w = min(max(e, 0.0) / 12.0, 1.0)
                u1 = j - w * _wx(u, v, seed); v1 = i - w * _wy(u, v, seed)
                u = 0.35 * u + 0.65 * u1; v = 0.35 * v + 0.65 * v1
            out[i, j] = cubic(g, u, v)
    return out


# --- flow routing --------------------------------------------------------------------------------------

@njit(**F)
def flood(h, fix, ny, nx, eps):
    """Priority flood: raise pits so every cell drains to a fixed cell or to the border."""
    n = ny * nx
    done = np.zeros(n, np.uint8)
    hk = np.empty(n + 1, np.float32); hi = np.empty(n + 1, np.int32); m = 0
    q = np.empty(n + 1, np.int32); qs = 0; qe = 0
    for k in range(n):
        i = k // nx; j = k - i * nx
        if fix[k] or i == 0 or j == 0 or i == ny - 1 or j == nx - 1:
            done[k] = 1
            # sift up
            p = m; m += 1
            v = h[k]
            while p > 0:
                a = (p - 1) >> 1
                if hk[a] <= v:
                    break
                hk[p] = hk[a]; hi[p] = hi[a]; p = a
            hk[p] = v; hi[p] = k
    while m > 0 or qs < qe:
        if qs < qe and (m == 0 or h[q[qs]] <= hk[0]):
            k = q[qs]; qs += 1
            if qs == qe:
                qs = 0; qe = 0
        else:
            k = hi[0]
            m -= 1
            v = hk[m]; c = hi[m]; p = 0
            while True:
                a = 2 * p + 1
                if a >= m:
                    break
                if a + 1 < m and hk[a + 1] < hk[a]:
                    a += 1
                if hk[a] >= v:
                    break
                hk[p] = hk[a]; hi[p] = hi[a]; p = a
            hk[p] = v; hi[p] = c
        i = k // nx; j = k - i * nx
        lim = h[k] + eps
        for di in range(-1, 2):
            ii = i + di
            if ii < 0 or ii >= ny:
                continue
            for dj in range(-1, 2):
                jj = j + dj
                if jj < 0 or jj >= nx:
                    continue
                c = ii * nx + jj
                if done[c]:
                    continue
                done[c] = 1
                if h[c] <= lim:
                    h[c] = lim
                    q[qe] = c; qe += 1
                else:
                    v = h[c]; p = m; m += 1
                    while p > 0:
                        a = (p - 1) >> 1
                        if hk[a] <= v:
                            break
                        hk[p] = hk[a]; hi[p] = hi[a]; p = a
                    hk[p] = v; hi[p] = c


@njit(parallel=True, **F)
def receivers(h, px, py, fix, ny, nx, rec, rd):
    for i in prange(ny):
        for j in range(nx):
            k = i * nx + j
            r = k; dist = 1.0; best = 0.0
            if not (fix[k] or i == 0 or j == 0 or i == ny - 1 or j == nx - 1):
                hk = h[k]; x = px[k]; y = py[k]
                for di in range(-1, 2):
                    for dj in range(-1, 2):
                        if di == 0 and dj == 0:
                            continue
                        q = (i + di) * nx + j + dj
                        dh = hk - h[q]
                        if dh <= 0.0:
                            continue
                        d = math.sqrt((px[q] - x) ** 2 + (py[q] - y) ** 2)
                        s = dh / d
                        if s > best:
                            best = s; r = q; dist = d
            rec[k] = r; rd[k] = dist


@njit(**F)
def order_levels(rec, start, donors, order):
    """Breadth-first order from the outlets upstream. Returns level offsets (cells in one level are independent)."""
    n = rec.size
    start[:] = 0
    for k in range(n):
        r = rec[k]
        if r != k:
            start[r + 1] += 1
    for k in range(n):
        start[k + 1] += start[k]
    pos = start[:-1].copy()
    m = 0
    for k in range(n):
        r = rec[k]
        if r != k:
            donors[pos[r]] = k; pos[r] += 1
        else:
            order[m] = k; m += 1
    lev = np.empty(n + 2, np.int32)
    nl = 0; lev[0] = 0; s = 0
    while s < m:
        e = m
        nl += 1; lev[nl] = e
        for q in range(s, e):
            k = order[q]
            for d in range(start[k], start[k + 1]):
                order[m] = donors[d]; m += 1
        s = e
    return lev[:nl + 1].copy()


@njit(parallel=True, **F)
def _acc_par(order, s, e, start, donors, A, a0):
    for q in prange(s, e):
        k = order[q]; a = a0[k]
        for d in range(start[k], start[k + 1]):
            a += A[donors[d]]
        A[k] = a


@njit(**F)
def accumulate(order, lev, start, donors, A, a0):
    """Drainage area (or any other flux with local source a0)."""
    for l in range(len(lev) - 2, -1, -1):
        s = lev[l]; e = lev[l + 1]
        if e - s > 6000:
            _acc_par(order, s, e, start, donors, A, a0)
        else:
            for q in range(s, e):
                k = order[q]; a = a0[k]
                for d in range(start[k], start[k + 1]):
                    a += A[donors[d]]
                A[k] = a


@njit(inline="always", **F)
def _spl(k, h, rec, rd, A, Udt, Kdt, Sc, m):
    r = rec[k]
    if r == k:
        return
    f = Kdt[k] * A[k] ** m / rd[k]
    v = (h[k] + Udt[k] + f * h[r]) / (1.0 + f)
    lim = h[r] + Sc[k] * rd[k]
    h[k] = lim if v > lim else v


@njit(parallel=True, **F)
def _spl_par(order, s, e, h, rec, rd, A, Udt, Kdt, Sc, m):
    for q in prange(s, e):
        _spl(order[q], h, rec, rd, A, Udt, Kdt, Sc, m)


@njit(**F)
def spl(order, lev, h, rec, rd, A, Udt, Kdt, Sc, m):
    """One implicit stream-power step (slope exponent 1) with a slope limit on the hillsides."""
    for l in range(1, len(lev) - 1):
        s = lev[l]; e = lev[l + 1]
        if e - s > 6000:
            _spl_par(order, s, e, h, rec, rd, A, Udt, Kdt, Sc, m)
        else:
            for q in range(s, e):
                _spl(order[q], h, rec, rd, A, Udt, Kdt, Sc, m)


# --- rock structure ---------------------------------------------------------------------------------------

@njit(**F)
def strata(x, y, z, seed):
    """Hardness 0..1 of a folded, dipping sequence of beds, broken up sideways. Beds from ~120 m down to ~10 m."""
    fold = 170.0 * N.n2(x / 3100.0, y / 3100.0, seed) + 38.0 * N.n2(x / 830.0, y / 830.0, seed + 1)
    s = z * 0.955 + 0.24 * x - 0.17 * y + fold
    lat = 0.55 + 0.45 * N.n2(x / 260.0, y / 260.0, seed + 2)
    v = 0.95 * N.n2(s / 118.0, 3.1 + x / 5200.0, seed + 3)
    v += 0.62 * lat * N.n2(s / 43.0, 9.4 + y / 2600.0, seed + 4)
    v += 0.42 * lat * N.n2(s / 16.0, 1.7 + x / 1500.0, seed + 5)
    v += 0.35 * N.n3(x / 145.0, y / 145.0, z / 145.0, seed + 6)
    v = 0.5 + 0.85 * v
    return min(max(v, 0.0), 1.0)


@njit(**F)
def joints(x, y, seed):
    """Lines of weakness (two joint sets) that couloirs like to follow, 0..1. Their spacing and strength wander, so ribs are
    never evenly spaced, and here and there a broad shattered zone makes one wide couloir."""
    bx = 26.0 * N.n2(x / 240.0, y / 240.0, seed + 9); by = 26.0 * N.n2(x / 240.0 + 5.5, y / 240.0, seed + 10)
    x += bx; y += by
    a = 0.87 * x + 0.5 * y; b = -0.5 * x + 0.87 * y
    c = 0.34 * x - 0.94 * y; d = 0.94 * x + 0.34 * y
    m = 0.5 + 0.5 * N.n2(x / 560.0, y / 560.0, seed + 13)
    u = 1.0 - abs(N.n2((a + 190.0 * N.n2(a / 760.0, b / 1500.0, seed + 11)) / 95.0, b / 520.0, seed))
    v = 1.0 - abs(N.n2((c + 230.0 * N.n2(c / 900.0, d / 1700.0, seed + 12)) / 140.0, d / 610.0, seed + 1))
    u = u * u * u * N.smoothstep(0.24, 0.62, m); v = v * v * v * N.smoothstep(0.24, 0.62, 1.0 - m)
    w = 1.0 - abs(N.n2(a / 640.0 + 0.4 * N.n2(x / 900.0, y / 900.0, seed + 15), b / 2600.0, seed + 14))
    w = w * w; w = w * w; w = w * w
    return min(max(max(u, 0.8 * v), 1.15 * w), 1.15)


@njit(parallel=True, **F)
def rock_fields(px, py, h, K0, soft, lo, hi, seed, useb, Kdt, Sc):
    """Erodibility and critical slope from the structure at the current surface."""
    for k in prange(h.size):
        x = px[k]; y = py[k]
        broad = N.n2(x / 1900.0, y / 1900.0, seed + 40)
        if useb:
            q = strata(x, y, h[k], seed)
            w = joints(x, y, seed + 20)
        else:
            q = 0.5 + 0.5 * N.fbm2(x, y, 1500.0, 3, 0.6, 2.2, seed + 50, 0.0); q = min(max(q, 0.0), 1.0); w = 0.3
        Kdt[k] = K0 * math.exp(-soft * (q - 0.5) + 1.3 * (w - 0.45) + 0.45 * broad)
        a = lo + (hi - lo) * (q * 0.75 + 0.25 * (0.5 + 0.5 * broad)) - 5.0 * max(w - 0.72, 0.0)
        Sc[k] = math.tan(math.radians(a))


# --- glaciers --------------------------------------------------------------------------------------------

@njit(**F)
def ice_floor(order, rec, rd, h, A, fix, Amin, zf, seed, px, py):
    """Long profile of the glacier beds, from the trunk up: gentle treads, hanging tributaries."""
    for q in range(order.size):
        k = order[q]; r = rec[k]
        a = A[k] * 1e-6
        if r == k:
            zf[k] = h[k]
            continue
        low = min(max((-430.0 - h[k]) / 350.0, 0.0), 1.0)      # small glaciers only live high up
        if a < Amin + 2.2 * low:
            zf[k] = 1e9
            continue
        depth = min(24.0 * a ** 0.32, 190.0)
        n = N.n2(px[k] / 900.0, py[k] / 900.0, seed)
        ang = 1.2 + 7.5 / (0.35 + a) ** 0.55 * (1.0 + 0.55 * n)
        ang = min(ang, 15.0)
        z = h[k] - depth
        if fix[r]:
            z = max(min(z, zf[r] + 200.0), zf[r] + 14.0 + 0.05 * rd[k])
        elif zf[r] < 1e8 and A[r] < 4.0 * A[k]:
            z = min(z, zf[r] + math.tan(math.radians(ang)) * rd[k])
            z = max(z, zf[r] + 0.012 * rd[k])
        elif zf[r] < 1e8:
            z = max(min(z, zf[r] + 0.55 * rd[k] + 260.0), zf[r] + 6.0)
        zf[k] = z


@njit(parallel=True, **F)
def carve(h, px, py, ny, nx, dx, src, sz, sw, st, sg, reach, soft):
    """Lower envelope of glacial cross-sections: flat floor of half-width sw, walls curving up to slope st.
    src: lattice cells of the glacier beds, sz their floor heights, sg the cross slope of the floor."""
    R = int(reach / dx) + 2
    out = h.copy()
    nb = 160
    for b in prange(nb):
        i0 = b * ny // nb; i1 = (b + 1) * ny // nb
        for c in range(src.size):
            k = src[c]; ci = k // nx; cj = k - ci * nx
            if ci + R < i0 or ci - R >= i1:
                continue
            x = px[k]; y = py[k]; z0 = sz[c]; wf = sw[c]; T = st[c]; gs = sg[c]
            wc = 0.75 * wf + 70.0
            for i in range(max(i0, ci - R), min(i1, ci + R + 1)):
                for j in range(max(0, cj - R), min(nx, cj + R + 1)):
                    q = i * nx + j
                    if out[q] <= z0:
                        continue
                    d2 = (px[q] - x) ** 2 + (py[q] - y) ** 2
                    if d2 > reach * reach:
                        continue
                    d = math.sqrt(d2)
                    g = gs * d
                    e = d - wf
                    if e > 0.0:
                        g += T * (e * e / (2.0 * wc) if e < wc else e - 0.5 * wc)
                    z = z0 + g
                    if z < out[q]:
                        out[q] = z
    # soften the shoulder where trough walls meet the old surface
    for k in prange(h.size):
        d = h[k] - out[k]
        if d < soft:
            out[k] = h[k] - d * d / (2.0 * soft) if d > 0 else h[k]
        else:
            out[k] = out[k] + 0.5 * soft * math.exp(-(d - soft) / soft)
    return out


# --- loose material and snow -------------------------------------------------------------------------------

@njit(parallel=True, **F)
def relax(rock, loose, tanr, dx, its, rate):
    """Move loose cover downhill wherever the surface is steeper than its angle of repose (tanr may vary)."""
    ny, nx = rock.shape
    f = np.zeros((ny, nx), np.float32)
    h = rock + loose
    for it in range(its):
        # outflow of every cell towards its lower neighbours, limited by what lies there
        for i in prange(ny):
            for j in range(nx):
                l = loose[i, j]
                f[i, j] = 0.0
                if l <= 0.0 or i == 0 or j == 0 or i == ny - 1 or j == nx - 1:
                    continue
                t = tanr[i, j] * dx; hh = h[i, j]; s = 0.0
                for di in range(-1, 2):
                    for dj in range(-1, 2):
                        if di == 0 and dj == 0:
                            continue
                        e = hh - h[i + di, j + dj] - (t if di * dj == 0 else 1.41421356 * t)
                        if e > 0.0:
                            s += e
                if s > 0.0:
                    f[i, j] = min(rate * s, l) / s
        for i in prange(1, ny - 1):
            for j in range(1, nx - 1):
                hh = h[i, j]; t = tanr[i, j] * dx; g = f[i, j]; d = 0.0
                for di in range(-1, 2):
                    for dj in range(-1, 2):
                        if di == 0 and dj == 0:
                            continue
                        k = 1.0 if di * dj == 0 else 1.41421356
                        hn = h[i + di, j + dj]
                        if g > 0.0:
                            e = hh - hn - k * t
                            if e > 0.0:
                                d -= e * g
                        gn = f[i + di, j + dj]
                        if gn > 0.0:
                            e = hn - hh - k * tanr[i + di, j + dj] * dx
                            if e > 0.0:
                                d += e * gn
                loose[i, j] = max(loose[i, j] + d, 0.0)
        for i in prange(ny):
            for j in range(nx):
                h[i, j] = rock[i, j] + loose[i, j]
    return loose


@njit(parallel=True, **F)
def blur(a, r):
    """Separable binomial-ish blur with standard deviation r cells."""
    ny, nx = a.shape
    n = max(int(r * 3.0 + 0.5), 1)
    w = np.empty(2 * n + 1, np.float64)
    s = 0.0
    for i in range(-n, n + 1):
        w[i + n] = math.exp(-0.5 * (i / r) ** 2); s += w[i + n]
    w /= s
    t = np.empty((ny, nx), np.float32); o = np.empty((ny, nx), np.float32)
    for i in prange(ny):
        for j in range(nx):
            v = 0.0
            for k in range(-n, n + 1):
                v += w[k + n] * a[i, min(max(j + k, 0), nx - 1)]
            t[i, j] = v
    for i in prange(ny):
        for j in range(nx):
            v = 0.0
            for k in range(-n, n + 1):
                v += w[k + n] * t[min(max(i + k, 0), ny - 1), j]
            o[i, j] = v
    return o


@njit(parallel=True, **F)
def slope(h, dx):
    ny, nx = h.shape
    gx = np.empty((ny, nx), np.float32); gy = np.empty((ny, nx), np.float32)
    for i in prange(ny):
        i0 = max(i - 1, 0); i1 = min(i + 1, ny - 1)
        for j in range(nx):
            j0 = max(j - 1, 0); j1 = min(j + 1, nx - 1)
            gx[i, j] = (h[i, j1] - h[i, j0]) / ((j1 - j0) * dx)
            gy[i, j] = (h[i1, j] - h[i0, j]) / ((i1 - i0) * dx)
    return gx, gy


# --- sun -------------------------------------------------------------------------------------------------

@njit(parallel=True, **F)
def shadow_height(h, dx, sx, sy, tan_el, reach):
    """Height above which each column is sunlit (terrain shadow surface). (sx, sy): horizontal unit vector to the sun."""
    ny, nx = h.shape
    out = np.empty((ny, nx), np.float32)
    n = int(reach / dx)
    for i in prange(ny):
        for j in range(nx):
            best = -1e9; t = 1.0; stp = 1.0
            while t < n:
                u = j + sx * t; v = i + sy * t
                if u < 0 or v < 0 or u >= nx - 1 or v >= ny - 1:
                    break
                z = linear(h, u, v) - t * dx * tan_el
                if z > best:
                    best = z
                stp = 1.0 + 0.012 * t
                t += stp
            out[i, j] = best
    return out


# --- avalanches and stamps -----------------------------------------------------------------------------------

@njit(**F)
def runout(order, rec, rd, h, start_zone, mu, energy):
    """Energy line of avalanches: grows where the ground is steeper than mu, dies out on flats."""
    n = order.size
    for k in range(n):
        energy[k] = 1.0 if start_zone[k] > 0 else 0.0
    for q in range(n - 1, -1, -1):
        k = order[q]; r = rec[k]
        if r == k or energy[k] <= 0.0:
            continue
        e = energy[k] + (h[k] - h[r]) - mu * rd[k]
        g = (h[k] - h[r]) / max(rd[k], 0.1)
        e = min(e, 95.0 * min(max(g / 0.36, 0.10), 1.0))
        if e > energy[r]:
            energy[r] = e


@njit(**F)
def claim(taken, dx, px, py, r):
    """Mark every cell within r metres of a path."""
    ny, nx = taken.shape; m = int(r / dx) + 1
    for k in range(0, px.size, 3):
        a = int(py[k] / dx); b = int(px[k] / dx)
        for i in range(max(a - m, 0), min(a + m + 1, ny)):
            for j in range(max(b - m, 0), min(b + m + 1, nx)):
                if (i * dx - py[k]) ** 2 + (j * dx - px[k]) ** 2 < r * r:
                    taken[i, j] = 1


@njit(parallel=True, **F)
def stamp_max(ny, nx, dx, ci, cj, rad, val, edge):
    """Discs of radius rad (m) and height val, combined with max; soft rim of relative width edge."""
    out = np.zeros((ny, nx), np.float32)
    nb = 160
    for b in prange(nb):
        i0 = b * ny // nb; i1 = (b + 1) * ny // nb
        for c in range(ci.size):
            R = int(rad[c] * (1 + edge) / dx) + 2
            a = int(ci[c]); g = int(cj[c])
            if a + R < i0 or a - R >= i1:
                continue
            for i in range(max(i0, a - R), min(i1, a + R + 1)):
                for j in range(max(0, g - R), min(nx, g + R + 1)):
                    d = math.sqrt((i - ci[c]) ** 2 + (j - cj[c]) ** 2) * dx / rad[c]
                    v = val[c] * (1.0 - N.smoothstep(1.0 - edge, 1.0 + edge, d))
                    if v > out[i, j]:
                        out[i, j] = v
    return out


@njit(parallel=True, **F)
def line_field(px, py, X, Y, reach, cell, x0, y0, nbx, nby, head, nxt):
    """Distance to the nearest point of a dense curve, with that point's index (binned search)."""
    d = np.empty(px.shape, np.float32); m = np.empty(px.shape, np.int32)
    a = px.ravel(); b = py.ravel(); o = d.ravel(); w = m.ravel()
    R = int(reach / cell) + 1
    for k in prange(a.size):
        bi = int((b[k] - y0) / cell); bj = int((a[k] - x0) / cell)
        best = reach * reach; mi = -1
        for i in range(max(bi - R, 0), min(bi + R + 1, nby)):
            for j in range(max(bj - R, 0), min(bj + R + 1, nbx)):
                p = head[i * nbx + j]
                while p >= 0:
                    q = (a[k] - X[p]) ** 2 + (b[k] - Y[p]) ** 2
                    if q < best:
                        best = q; mi = p
                    p = nxt[p]
        o[k] = math.sqrt(best); w[k] = mi
    return d, m


def curve_distance(px, py, X, Y, reach):
    """See line_field. Points with no curve within reach get distance = reach and index -1."""
    cell = max(reach / 6.0, 20.0)
    x0, y0 = float(X.min()) - cell, float(Y.min()) - cell
    nbx, nby = int((X.max() - x0) / cell) + 2, int((Y.max() - y0) / cell) + 2
    head = np.full(nbx * nby, -1, np.int32); nxt = np.full(len(X), -1, np.int32)
    b = ((Y - y0) / cell).astype(int) * nbx + ((X - x0) / cell).astype(int)
    for p in range(len(X)):
        nxt[p] = head[b[p]]; head[b[p]] = p
    return line_field(np.asarray(px, np.float64), np.asarray(py, np.float64), X, Y, float(reach), cell, x0, y0, nbx, nby, head, nxt)


@njit(parallel=True, **F)
def ledges(h, px, py, st, spacing, out):
    """Steps along the beds on steep rock: flat treads that hold snow, steep risers that do not. Adds to h."""
    for k in prange(h.size):
        g = N.smoothstep(0.75, 1.25, st[k])
        out[k] = h[k]
        if g <= 0.0:
            continue
        x = float(px[k]); y = float(py[k]); z = float(h[k])
        fold = 38.0 * N.n2(x / 830.0, y / 830.0, 301)
        s = z * 0.955 + 0.24 * x - 0.17 * y + fold + 5.0 * N.n2(x / 75.0, y / 75.0, 741)
        d = 0.0
        for wl, sd in ((43.0, 742), (19.0, 743)):
            if wl < 3.2 * spacing:
                continue
            u = s / wl + 0.35 * N.n2(x / 210.0, y / 210.0, sd)
            # uneven bed thickness
            u += 0.30 * math.sin(6.2832 * u * 0.31 + 1.7)
            f = u - math.floor(u)
            a = 0.115 * wl * N.smoothstep(-0.55, 0.45, N.n2(x / (2.6 * wl), y / (2.6 * wl), sd + 5) + 0.35 * N.n2(s / (3.0 * wl), 0.5, sd + 6))
            # rises fast, falls back slowly: a riser and a tread
            r = f / 0.34 if f < 0.34 else (1.0 - f) / 0.66
            d += a * (r - 0.5)
        out[k] = z + g * d


@njit(parallel=True, **F)
def descend(h, x0, y0, dx, sx, sy, step, n, px, py, pg):
    """Follow the fall line of a smooth surface from each start with some inertia. Writes points and local slope."""
    for q in prange(sx.size):
        x = sx[q]; y = sy[q]; vx = 0.0; vy = 0.0
        flat = 0.0
        for k in range(n):
            u = (x - x0) / dx; v = (y - y0) / dx
            if u < 3 or v < 3 or u > h.shape[1] - 4 or v > h.shape[0] - 4 or flat > 55.0:
                px[q, k] = 1e9; py[q, k] = 0.0; pg[q, k] = 0.0
                continue
            gx = (cubic(h, u + 1.0, v) - cubic(h, u - 1.0, v)) / (2 * dx); gy = (cubic(h, u, v + 1.0) - cubic(h, u, v - 1.0)) / (2 * dx)
            g = math.sqrt(gx * gx + gy * gy)
            px[q, k] = x; py[q, k] = y; pg[q, k] = g
            if g < 0.27:
                flat += step * (0.27 - g) / 0.12
            i = 0.86
            vx = i * vx - (1 - i) * gx / max(g, 1e-4); vy = i * vy - (1 - i) * gy / max(g, 1e-4)
            m = max(math.sqrt(vx * vx + vy * vy), 1e-4)
            x += step * vx / m; y += step * vy / m
