"""The shape of the snow on the boughs, one bough at a time.

The voxel snowfall (snowfall.py) decides how much snow every bough catches. On its own it piles that up as wide smooth
sheets. Real loads look different: each bough carries tongues or hands of snow, narrow at the trunk and broad towards
the outer end, whose lobes follow the side shoots; the rim is scalloped where the snow thins out and the ends of the
shoots stick out of it; dark gaps lie between the tongues. That is what is built here:

  1. the flat spray of a bough is unrolled into a map (x along its axis, y across, height above the spray),
  2. the bough is cut into stations of 15-45 cm, most of them with a pad on either side; every loaded shoot paints its
     width of snow into the distance map of its pad, narrow gaps inside a pad are closed (a mitten, not a fork), gaps
     between two pads stay open, one pad in five has dropped its load,
  3. the outline is inflated (screened Poisson equation): a rounded rim, a convex top, creases that run in between the
     fingers and fade out, as thick as the snowfall allows but never more than about 14 cm, less where the bough is steep,
  4. small caps of snow sit along the shoots between the pads,
  5. the result is evaluated as a signed distance in the voxel grid of the tree, so pads of different boughs overlap
     like shingles and everything after it (visibility, meshing) works as before.

The trees are planted a hand's breadth from the skier's line, so nothing may reach further out than the plain snowfall did:
limit() maps how far that was, pads end round before it, and hold() draws in the last points of the finished mesh.
"""
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit, prange
from shared import noise as N
from trees import grow as G
from trees.snowfall import EMPTY, SNOW

_F = dict(fastmath=True, cache=True, nogil=True)
FAR = -0.12                 # distance map: this far outside of any snow
ROW, DIRS, LOW = 0.04, 256, 1.6             # map of how far the tree may reach: rows of 4 cm in height from -1.6 m, 256 directions

# what a style is made of (metres); see the comments where they are used
KEYS = ("axis", "finger0", "finger1", "scallop", "group0", "group1", "cross", "gap", "through", "split", "bridge", "crease", "hole", "wave", "steep0", "steep1", "bare0", "bare1", "lam", "thick", "e0", "e1",
        "lump", "dab", "dabr", "drop", "edge", "creep", "under", "power", "dome", "most")
STYLE = dict(axis=0.060, finger0=0.070, finger1=0.046,      # half width of the snow on the axis, on a side shoot at its root and at its tip
             scallop=0.0135,                                # the same on the fine shoots: they make the scallops of the rim
             group0=0.20, group1=0.39,                      # length of a station: two or three strong side shoots
             cross=0.60,                                    # share of the long side pads that are broken in two across
             gap=0.088, through=0.80, split=0.85,           # gap between pads; share of the gaps that also cut the axis; share of stations with a pad per side
             bridge=0.052,                                  # snow bridges gaps inside a pad up to twice this wide: a mitten, not a fork
             crease=0.60, hole=0.04, wave=0.55,             # depth of the creases between the lobes; how far holes eat into thin places; slow swell
             steep0=0.80, steep1=0.97,                      # a shoot this steep (sine) begins to lose its snow / has lost most of it
             bare0=0.06, bare1=0.200,                       # this much of the end of a shoot stays free
             lam=0.130, thick=0.160, power=0.62, dome=2.30, # a pad is a dome, not a plate: how far in it still rises, its height, roundness of the rim
             most=0.135,                                    # thickest pad on a flat bough; about half of that where the bough hangs steeply
             e0=0.008, e1=0.050,                            # snow height of the simulation where a pad begins / is complete
             lump=1.60, dab=0.40, dabr=0.0135, drop=0.20, edge=0.008, creep=0.30, under=0.004)


@njit(parallel=True, fastmath=True, cache=True)
def snow_above(grid, seg, ox, oy, oz, h, top=28):
    """Height of the snow (metres, vertical) that the simulation has left on every segment."""
    nx, ny, nz = grid.shape
    out = np.zeros(len(seg), np.float32)
    for q in prange(len(seg)):
        s = seg[q]
        i = int((0.5 * (s[0] + s[3]) - ox) / h); j = int((0.5 * (s[1] + s[4]) - oy) / h); k = int((0.5 * (s[2] + s[5]) - oz) / h)
        if i < 1 or j < 1 or k < 1 or i > nx - 2 or j > ny - 2 or k > nz - 2:
            continue
        t = 0
        for m in range(5):
            a = i + (1 if m == 1 else -1 if m == 2 else 0); b = j + (1 if m == 3 else -1 if m == 4 else 0)
            gap = 0
            for c in range(k - 1, min(k + top, nz)):
                g = grid[a, b, c]
                if g == SNOW:
                    t += 1; gap = 0
                elif g == EMPTY:
                    gap += 1
                    if gap > 2 and c > k + 1:
                        break
        out[q] = t * h / 5.0
    return out


@njit(inline="always", **_F)
def _at(T, x, dl, n):
    """Position and frame of the axis at arc length x. T: (n, 12) position, along, across, up."""
    q = min(max(x / dl, 0.0), n - 1.001); i = int(q); f = q - i
    return i, f


@njit(**_F)
def _unroll(T, n, dl, px, py, pz, x, it):
    """Place of a point in the map of the bough: x along the axis, y across, w above the axis plane."""
    top = (n - 1) * dl
    for _ in range(it):
        i, f = _at(T, x, dl, n); g = 1.0 - f
        ax = g * T[i, 0] + f * T[i + 1, 0]; ay = g * T[i, 1] + f * T[i + 1, 1]; az = g * T[i, 2] + f * T[i + 1, 2]
        dx = g * T[i, 3] + f * T[i + 1, 3]; dy = g * T[i, 4] + f * T[i + 1, 4]; dz = g * T[i, 5] + f * T[i + 1, 5]
        x += (px - ax) * dx + (py - ay) * dy + (pz - az) * dz
        x = min(max(x, 0.0), top)
    i, f = _at(T, x, dl, n); g = 1.0 - f
    qx = px - (g * T[i, 0] + f * T[i + 1, 0]); qy = py - (g * T[i, 1] + f * T[i + 1, 1]); qz = pz - (g * T[i, 2] + f * T[i + 1, 2])
    y = qx * (g * T[i, 6] + f * T[i + 1, 6]) + qy * (g * T[i, 7] + f * T[i + 1, 7]) + qz * (g * T[i, 8] + f * T[i + 1, 8])
    w = qx * (g * T[i, 9] + f * T[i + 1, 9]) + qy * (g * T[i, 10] + f * T[i + 1, 10]) + qz * (g * T[i, 11] + f * T[i + 1, 11])
    return x, y, w


@njit(inline="always", **_F)
def _bil(M, u, v):
    nx, ny = M.shape
    u = min(max(u, 0.0), nx - 1.001); v = min(max(v, 0.0), ny - 1.001)
    i = int(u); j = int(v); u -= i; v -= j
    return (M[i, j] * (1 - v) + M[i, j + 1] * v) * (1 - u) + (M[i + 1, j] * (1 - v) + M[i + 1, j + 1] * v) * u


@njit(inline="always", **_F)
def _room(M, x, y, z):
    """How much further out the snow may go at this point."""
    q = min(max(int((z + LOW) / ROW), 0), M.shape[0] - 1)
    return M[q, int((math.atan2(y, x) / (2 * math.pi) + 1.0) * DIRS) % DIRS] - math.sqrt(x * x + y * y)


@njit(**_F)
def _smooth(M, n):
    a, b = M.shape
    for _ in range(n):
        t = M.copy()
        for i in range(a):
            for j in range(b):
                M[i, j] = 0.25 * t[max(i - 1, 0), j] + 0.5 * t[i, j] + 0.25 * t[min(i + 1, a - 1), j]
        t = M.copy()
        for i in range(a):
            for j in range(b):
                M[i, j] = 0.25 * t[i, max(j - 1, 0)] + 0.5 * t[i, j] + 0.25 * t[i, min(j + 1, b - 1)]


@njit(**_F)
def _spread(x, y, v, wt, nx, ny, cc, x0, y0, fine, wide):
    """Smooth map through scattered values (normalised blur, wide where there are few)."""
    A = np.zeros((nx, ny)); W = np.zeros((nx, ny))
    for q in range(len(x)):
        u = min(max((x[q] - x0) / cc, 0.0), nx - 1.001); w = min(max((y[q] - y0) / cc, 0.0), ny - 1.001)
        i = int(u); j = int(w); u -= i; w -= j
        for a in range(2):
            for b in range(2):
                k = (u if a else 1 - u) * (w if b else 1 - w) * wt[q]
                A[i + a, j + b] += k * v[q]; W[i + a, j + b] += k
    _smooth(A, fine); _smooth(W, fine)
    A2 = A.copy(); W2 = W.copy(); _smooth(A2, wide); _smooth(W2, wide)
    return (A + 0.05 * A2) / (W + 0.05 * W2 + 1e-9), W


@njit(**_F)
def _capsule(D, ax, ay, bx, by, r, c, x0, y0, k):
    """Paint the distance to a stroke of half width r into D with a smooth maximum of size k."""
    nx, ny = D.shape
    m = r + 0.045
    i0 = max(int((min(ax, bx) - m - x0) / c), 0); i1 = min(int((max(ax, bx) + m - x0) / c) + 2, nx)
    j0 = max(int((min(ay, by) - m - y0) / c), 0); j1 = min(int((max(ay, by) + m - y0) / c) + 2, ny)
    dx = bx - ax; dy = by - ay; l2 = dx * dx + dy * dy + 1e-12
    for i in range(i0, i1):
        x = x0 + i * c - ax
        for j in range(j0, j1):
            y = y0 + j * c - ay
            t = min(max((x * dx + y * dy) / l2, 0.0), 1.0)
            v = r - math.sqrt((x - t * dx) ** 2 + (y - t * dy) ** 2)
            o = D[i, j]
            if v > o - k:
                q = max(k - abs(v - o), 0.0) / k
                D[i, j] = max(v, o) + 0.25 * k * q * q


@njit(**_F)
def _bridge(D, r, c, i0, i1, j0, j1):
    """Close gaps narrower than 2 r in the part of D that is given (grow by r, shrink by r; chamfer distance)."""
    n = i1 - i0; m = j1 - j0; a = c; b = 1.4142 * c
    T = np.zeros((n + 2, m + 2))
    for i in range(n):
        for j in range(m):
            if D[i0 + i, j0 + j] > -r:
                T[i + 1, j + 1] = 1.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if T[i, j] > 0.0:
                T[i, j] = min(T[i - 1, j] + a, T[i, j - 1] + a, T[i - 1, j - 1] + b, T[i - 1, j + 1] + b)
    for i in range(n, 0, -1):
        for j in range(m, 0, -1):
            if T[i, j] > 0.0:
                T[i, j] = min(T[i, j], T[i + 1, j] + a, T[i, j + 1] + a, T[i + 1, j + 1] + b, T[i + 1, j - 1] + b)
    for i in range(n):
        for j in range(m):
            v = T[i + 1, j + 1] - r
            if v > D[i0 + i, j0 + j] and T[i + 1, j + 1] > 0.0:
                D[i0 + i, j0 + j] = v


@njit(**_F)
def _finger(V1, I1, V2, k, ax, ay, bx, by, r, c, x0, y0):
    """Paint the distance to a stroke of finger k: the best finger of every cell and the value of the second best."""
    nx, ny = V1.shape
    m = r + 0.05
    i0 = max(int((min(ax, bx) - m - x0) / c), 0); i1 = min(int((max(ax, bx) + m - x0) / c) + 2, nx)
    j0 = max(int((min(ay, by) - m - y0) / c), 0); j1 = min(int((max(ay, by) + m - y0) / c) + 2, ny)
    dx = bx - ax; dy = by - ay; l2 = dx * dx + dy * dy + 1e-12
    for i in range(i0, i1):
        x = x0 + i * c - ax
        for j in range(j0, j1):
            y = y0 + j * c - ay
            t = min(max((x * dx + y * dy) / l2, 0.0), 1.0)
            v = r - math.sqrt((x - t * dx) ** 2 + (y - t * dy) ** 2)
            if I1[i, j] == k:
                V1[i, j] = max(V1[i, j], v)
            elif v > V1[i, j]:
                V2[i, j] = V1[i, j]; V1[i, j] = v; I1[i, j] = k
            elif v > V2[i, j]:
                V2[i, j] = v


@njit(**_F)
def _inflate(D, lam, c, n):
    """Screened Poisson equation inside D > 0: 0 at the rim, towards 1 further in than lam."""
    nx, ny = D.shape
    P = np.zeros((nx, ny)); k = (c / lam) ** 2
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            if D[i, j] > 0.0:
                P[i, j] = 1.0 - math.exp(-D[i, j] / lam)
    om = 1.72
    for it in range(n):
        for i in range(1, nx - 1):
            for j in range(1 + (i + it) % 2, ny - 1, 2):
                if D[i, j] > 0.0:
                    P[i, j] += om * ((P[i - 1, j] + P[i + 1, j] + P[i, j - 1] + P[i, j + 1] + k) / (4.0 + k) - P[i, j])
        for i in range(1, nx - 1):
            for j in range(1 + (i + it + 1) % 2, ny - 1, 2):
                if D[i, j] > 0.0:
                    P[i, j] += om * ((P[i - 1, j] + P[i + 1, j] + P[i, j - 1] + P[i, j + 1] + k) / (4.0 + k) - P[i, j])
    return P


@njit(**_F)
def bough(seg, E, S, h, ox, oy, oz, dims, seed, K, M):
    """Snow of one live bough. seg: its segments (axis first), E: snow height the simulation left on them, S: how much open
    sky they see (0-1), K: the style, M: how far the tree may reach (limit()).
    Returns the density block (0-1, 0.5 at the surface) and where it starts in the grid."""
    np.random.seed(seed)
    none = np.zeros((0, 0, 0), np.float32)
    AX, F0, F1, SCAL, GR0, GR1, CROSS, GAP, THRU, SPLIT, BRIDGE, CREASE, HOLE, WAVE, ST0, ST1, BARE0, BARE1, LAM, THICK, E0, E1, LUMP, DAB, DABR, DROP, EDGE, CREEP, UNDER, POW, DOME, MOST = K
    m = 0
    while m < len(seg) and seg[m, G.ORD] < 1.5:
        m += 1
    if m < 2:
        return none, 0, 0, 0
    # ------ the axis with its frames, a straight tail beyond the tip
    dl = 0.0
    for q in range(m):
        dl += math.sqrt((seg[q, 3] - seg[q, 0]) ** 2 + (seg[q, 4] - seg[q, 1]) ** 2 + (seg[q, 5] - seg[q, 2]) ** 2)
    L = dl; dl /= m
    tail = int(0.16 / dl) + 1; n = m + 1 + tail
    T = np.zeros((n, 12))
    for q in range(m):
        s = seg[q]
        T[q, 0], T[q, 1], T[q, 2] = s[0], s[1], s[2]
        dx, dy, dz = (s[3] - s[0]) / dl, (s[4] - s[1]) / dl, (s[5] - s[2]) / dl
        T[q, 3], T[q, 4], T[q, 5] = dx, dy, dz; T[q, 9], T[q, 10], T[q, 11] = s[6], s[7], s[8]
    for q in range(m, n):
        for a in range(3):
            T[q, a] = seg[m - 1, 3 + a] + (q - m) * dl * T[m - 1, 3 + a]
        for a in range(3, 12):
            T[q, a] = T[m - 1, a]
    for _ in range(3):                                  # calm frames: the axis wobbles, the snow does not
        t = T.copy()
        for q in range(n):
            for a in range(3, 12):
                T[q, a] = 0.25 * t[max(q - 1, 0), a] + 0.5 * t[q, a] + 0.25 * t[min(q + 1, n - 1), a]
    for q in range(n):
        dx, dy, dz = T[q, 3], T[q, 4], T[q, 5]; k = 1 / math.sqrt(dx * dx + dy * dy + dz * dz); dx *= k; dy *= k; dz *= k
        ux, uy, uz = T[q, 9], T[q, 10], T[q, 11]; k = ux * dx + uy * dy + uz * dz; ux -= k * dx; uy -= k * dy; uz -= k * dz
        k = 1 / math.sqrt(ux * ux + uy * uy + uz * uz); ux *= k; uy *= k; uz *= k
        T[q, 3], T[q, 4], T[q, 5], T[q, 9], T[q, 10], T[q, 11] = dx, dy, dz, ux, uy, uz
        T[q, 6], T[q, 7], T[q, 8] = uy * dz - uz * dy, uz * dx - ux * dz, ux * dy - uy * dx
    # ------ all shoots in the map
    ns = len(seg)
    A = np.zeros((ns, 2)); B = np.zeros((ns, 2)); mx = np.zeros(ns); my = np.zeros(ns); mw = np.zeros(ns); wt = np.zeros(ns); ev = np.zeros(ns)
    ym = 0.05
    for q in range(ns):
        s = seg[q]; x0 = s[G.S] * L
        xa, ya, wa = _unroll(T, n, dl, s[0], s[1], s[2], x0, 4)
        xb, yb, wb = _unroll(T, n, dl, s[3], s[4], s[5], xa, 4)
        A[q, 0], A[q, 1], B[q, 0], B[q, 1] = xa, ya, xb, yb
        mx[q] = 0.5 * (xa + xb); my[q] = 0.5 * (ya + yb); mw[q] = 0.5 * (wa + wb); wt[q] = 1.0 if s[G.ORD] < 2.5 else 0.6
        ln = math.sqrt((s[3] - s[0]) ** 2 + (s[4] - s[1]) ** 2 + (s[5] - s[2]) ** 2) + 1e-9
        ev[q] = E[q] * (1.0 - (0.78 if s[G.ORD] > 1.5 else 0.35) * N.smoothstep(ST0, ST1, (s[2] - s[5]) / ln))
        ym = max(ym, abs(ya), abs(yb))
    c = 0.0058 if L > 0.7 else 0.0048
    X0 = -0.05; Y0 = -(ym + 0.06); nx = int((L + 0.16 - X0) / c) + 1; ny = int(2 * (ym + 0.06) / c) + 1
    cc = 0.022; cx = int((L + 0.16 - X0) / cc) + 2; cy = int(2 * (ym + 0.06) / cc) + 2
    W, _ = _spread(mx, my, mw, wt, cx, cy, cc, X0, Y0, 2, 12)
    H, _ = _spread(mx, my, ev, wt, cx, cy, cc, X0, Y0, 2, 5)
    # ------ stations along the axis; pad 3k is the middle (or all) of station k, 3k+1 and 3k+2 are its sides when it is split
    size = min(max(L / 1.3, 0.72), 1.15)
    edge = np.zeros(42); load = np.ones(126); cutw = np.zeros(42); two = np.zeros(42); brk = np.full(126, 9.0); ks = 0
    x = -0.10 * np.random.random()
    while x < L - 0.13 and ks < 40:
        edge[ks] = x; x += (GR0 + (GR1 - GR0) * np.random.random()) * size; ks += 1
    if ks > 1 and L - edge[ks - 1] < 0.17:
        ks -= 1
    edge[0] = -0.2; edge[ks] = L + 0.05
    for a in range(ks):
        cutw[a] = (0.55 + 1.0 * np.random.random()) * (1.0 if np.random.random() < THRU else -1.0)      # < 0: closed over the axis
        two[a] = 1.0 if np.random.random() < SPLIT and L > 0.42 else 0.0
        for q in range(3):
            load[3 * a + q] = 0.72 + 0.48 * np.random.random()
            if np.random.random() < (DROP if q == 0 or two[a] > 0.5 else 0.0):
                load[3 * a + q] *= 0.22
            if q > 0 and np.random.random() < CROSS:
                brk[3 * a + q] = 0.16 + 0.11 * np.random.random()
    ng = 3 * ks
    grp = np.zeros(ns, np.int64); par = np.zeros(ns, np.int64); own = np.zeros(ns); lim = np.ones(ns); fat = np.ones(ns); pr = np.zeros(ns)
    q = m; cur = -1; cr = 0.0
    while q < ns:                                       # shoot by shoot; children follow their parent
        e = q
        while e < ns and seg[e, G.SHOOT] == seg[q, G.SHOOT]:
            e += 1
        o = seg[q, G.ORD]; ln = (e - q) * 0.035
        if o < 2.5:
            cur = q; x = seg[q, G.S] * L; a = 0
            while a < ks - 1 and x > edge[a + 1]:
                a += 1
            g = 3 * a
            if two[a] > 0.5 and x < L - 0.16:
                g += 1 if my[e - 1] < 0 else 2
            lm = 1.0 - min((BARE0 + (BARE1 - BARE0) * np.random.random() ** 1.5) / max(ln, 0.03), 0.8) - 0.10 * np.random.random()
            ft = 0.74 + 0.50 * np.random.random()
        else:
            g = grp[cur] if cur >= 0 else 0; lm = lim[cur] if cur >= 0 else 1.0; ft = 0.75 + 0.5 * np.random.random()
        for a in range(q, e):
            grp[a] = g; par[a] = cur; own[a] = (a - q + 0.5) / (e - q); lim[a] = lm; fat[a] = ft; pr[a] = seg[q, G.RIM]
        q = e
    # ------ distance maps: the best tongue, the second best
    D1 = np.full((nx, ny), FAR); D2 = np.full((nx, ny), FAR); Id = np.zeros((nx, ny), np.int32); Db = np.full((nx, ny), FAR)
    I2 = np.zeros((nx, ny), np.int32)
    for q in range(m):                                  # the axis belongs to the middle of its station
        a = 0
        while a < ks - 1 and mx[q] > edge[a + 1]:
            a += 1
        grp[q] = 3 * a
    any_ = False
    D = np.full((nx, ny), FAR); R1 = np.full((nx, ny), FAR); R2 = np.full((nx, ny), FAR); RI = np.full((nx, ny), -1, np.int32)
    for g in range(ng):
        used = False; bi0 = nx; bi1 = 0; bj0 = ny; bj1 = 0
        for q in range(ns):                             # the part of the map this pad can touch
            if grp[q] == g:
                bi0 = min(bi0, int((min(A[q, 0], B[q, 0]) - 0.17 - X0) / c)); bi1 = max(bi1, int((max(A[q, 0], B[q, 0]) + 0.17 - X0) / c) + 2)
                bj0 = min(bj0, int((min(A[q, 1], B[q, 1]) - 0.17 - Y0) / c)); bj1 = max(bj1, int((max(A[q, 1], B[q, 1]) + 0.17 - Y0) / c) + 2)
        bi0 = max(bi0, 0); bj0 = max(bj0, 0); bi1 = min(bi1, nx); bj1 = min(bj1, ny)
        if bi1 <= bi0 or bj1 <= bj0:
            continue
        D[bi0:bi1, bj0:bj1] = FAR
        for q in range(ns):
            if grp[q] != g:
                continue
            s = seg[q]; o = s[G.ORD]
            if o > 3.5 or (s[G.NEED] < 0.2 and o > 1.5):
                continue
            ea = _bil(H, (mx[q] - X0) / cc, (my[q] - Y0) / cc)
            la = N.smoothstep(E0, E1, ea) * load[g]
            if DAB > 0.0 and o > 1.5:                   # small caps along every shoot; a pad swallows those that lie under it
                v = 0.5 + 0.8 * N.n2(q * 0.55, seg[q, G.SHOOT] % 977 * 1.37, seed + 31) + 0.40 * N.n2(mx[q] / 0.17, my[q] / 0.17, seed + 23) + 0.25 * (min(1.6 * S[q], 1.0) - 0.6) + 0.10 * min(ea / 0.02, 1.0)
                if v > 1.0 - DAB and own[q] < 0.93:
                    r = DABR * (0.72 + 0.9 * min(v - 1.0 + DAB, 0.7)) * (1.0 if o < 2.5 else 0.82)
                    _capsule(Db, A[q, 0], A[q, 1], B[q, 0], B[q, 1], r, c, X0, Y0, 0.005); any_ = True
            if la < 0.22:
                continue
            a = g // 3                                  # narrow at the trunk side of the station, broad at its outer end
            k = (0.42 + 0.58 * min(la, 1.0)) * (0.66 + 0.40 * N.smoothstep(0.0, 0.62, (mx[q] - max(edge[a], 0.0)) / (min(edge[a + 1], L) - max(edge[a], 0.0))))
            if o < 1.5:
                sx = mx[q] / L
                r = AX * N.smoothstep(0.06, 0.62, sx) * k * min(1.0, L / 0.45 + 0.25)
                if sx > 1.0 - (BARE0 + 0.4 * BARE1) / L:
                    continue
            elif o < 2.5:
                t = own[q]
                if t > lim[q]:
                    continue
                r = F0 * (0.60 + 0.40 * N.smoothstep(0.0, 0.45, t))
                r = (r + (F1 - r) * N.smoothstep(0.45, 1.0, t)) * k * fat[q]
            else:
                p = pr[q]
                if p > lim[q] + 0.02 or own[q] > 1.05 - 0.75 * p:
                    continue
                r = SCAL * (1.15 - 0.45 * own[q]) * k * fat[q]
            if r < 0.006:
                continue
            _capsule(D, A[q, 0], A[q, 1], B[q, 0], B[q, 1], r, c, X0, Y0, 0.010); used = True
            if o > 1.5:
                _finger(R1, RI, R2, par[q], A[q, 0], A[q, 1], B[q, 0], B[q, 1], r, c, X0, Y0)
        if not used:
            continue
        any_ = True
        if BRIDGE > 0.0:
            _bridge(D, BRIDGE, c, bi0, bi1, bj0, bj1)
        for i in range(bi0, bi1):
            for j in range(bj0, bj1):
                v = D[i, j]
                if v > D1[i, j]:
                    D2[i, j] = D1[i, j]; I2[i, j] = Id[i, j]; D1[i, j] = v; Id[i, j] = g
                elif v > D2[i, j]:
                    D2[i, j] = v; I2[i, j] = g
    if not any_:
        return none, 0, 0, 0
    # ------ outline with gaps between the tongues, frayed on the scale of single clumps
    D = D2
    for i in range(nx):
        x = X0 + i * c; i_, f = _at(T, max(x, 0.0), dl, n)
        for j in range(ny):
            if D1[i, j] < -0.06:
                D[i, j] = D1[i, j]; continue
            y = Y0 + j * c
            a = Id[i, j] // 3; b = I2[i, j] // 3
            open_ = N.smoothstep(0.015, 0.11, abs(y) + 0.02 * N.n2(x / 0.08, y / 0.08, seed + 5)); wide = 0.8
            if a != b:
                wide = abs(cutw[max(a, b)])
                if cutw[max(a, b)] > 0.0:
                    open_ = 1.0
            gap = GAP * wide * (1.0 + 0.9 * N.n2(x / 0.11, y / 0.11, seed + 6)) * open_ - 0.09 * (1.0 - open_)
            v = min(D1[i, j], 0.5 * (D1[i, j] - D2[i, j]) - 0.5 * gap)
            t = abs(y) - brk[Id[i, j]] + 0.030 * N.n2(x / 0.08, y / 0.08, seed + 22)
            if abs(t) < 0.12:
                v -= 0.10 * math.exp(-(t / 0.044) ** 2)
            v -= HOLE * N.smoothstep(0.42, 0.75, N.n2(x / 0.075, y / 0.075, seed + 18))
            v += EDGE * (1.0 * N.n2(x / 0.030, y / 0.030, seed + 7) + 0.6 * N.n2(x / 0.013, y / 0.013, seed + 8) + 0.9 * N.n2(x / 0.07, y / 0.07, seed + 9))
            w = _bil(W, (x - X0) / cc, (y - Y0) / cc) + 0.02
            px = (1 - f) * T[i_, 0] + f * T[i_ + 1, 0] + y * T[i_, 6] + w * T[i_, 9]
            py = (1 - f) * T[i_, 1] + f * T[i_ + 1, 1] + y * T[i_, 7] + w * T[i_, 10]
            pz = (1 - f) * T[i_, 2] + f * T[i_ + 1, 2] + y * T[i_, 8] + w * T[i_, 11]
            D[i, j] = min(v, _room(M, px, py, pz) - 0.012)          # the pad ends round before the edge of the tree, it is not cut off there
    P = _inflate(D, LAM, c, 46)
    for i in range(nx):
        for j in range(ny):
            if Db[i, j] > -0.02:
                Db[i, j] += 0.0030 * N.n2((X0 + i * c) / 0.021, (Y0 + j * c) / 0.021, seed + 17)
    # ------ thickness
    bx0 = 1e9; by0 = 1e9; bz0 = 1e9; bx1 = -1e9; by1 = -1e9; bz1 = -1e9
    Th = D1
    for i in range(nx):
        x = X0 + i * c; a, f = _at(T, max(x, 0.0), dl, n)
        up = max(T[a, 11], 0.30)
        for j in range(ny):
            db = Db[i, j]; dd = D[i, j]
            D[i, j] = max(dd, db)
            if D[i, j] <= 0.0:
                Th[i, j] = 0.0
                if D[i, j] < -0.022:
                    continue
            y = Y0 + j * c
            e = _bil(H, (x - X0) / cc, (y - Y0) / cc) * up
            g = Id[i, j]; b = g // 3; u = (x - 0.45 * abs(y) - max(edge[b], 0.0)) / (min(edge[b + 1], L) - max(edge[b], 0.0))
            if g % 3 > 0:                               # a side pad: from the axis outwards
                u = abs(y) / 0.20
            t0 = THICK * (1.0 - math.exp(-(1.25 * e + 0.016) / THICK)) * (0.75 + 0.25 * load[g]) * (0.58 + 0.52 * N.smoothstep(0.0, 0.75, u))
            t0 *= 1.0 + WAVE * (0.75 * N.n2(x / 0.19, y / 0.19, seed + 11) + 0.75 * N.n2(x / 0.105, y / 0.105, seed + 21))
            cl = N.n2(x / 0.062, y / 0.055, seed + 12)
            lu = 1.0 + LUMP * (0.20 * (math.sqrt(cl * cl + 0.01) * 2.2 - 0.62) + 0.10 * N.n2(x / 0.034, y / 0.034, seed + 13))
            cr = max(R1[i, j] - R2[i, j], 0.0) / (0.016 + 0.010 * N.n2(x / 0.05, y / 0.05, seed + 19))
            lu *= 1.0 - CREASE * math.exp(-cr) * N.smoothstep(0.01, 0.07, abs(y)) * (0.75 + 0.6 * N.n2(x / 0.10, y / 0.10, seed + 20))
            po = POW + 0.55 * (1.0 - N.smoothstep(0.05, 0.60, u))            # thins out at the trunk side, where needles come through; full rim at the outer end
            Th[i, j] = max(DOME * t0 * lu * max(P[i, j], 0.0) ** po, 0.0) if dd > 0.0 else 0.0
            tm = MOST * (0.55 + 0.45 * load[g]) * (0.42 + 0.58 * min(max(T[a, 11], 0.0) / 0.80, 1.0)) * (0.85 + 0.15 * lu)
            Th[i, j] = Th[i, j] / (1.0 + (Th[i, j] / tm) ** 3) ** (1.0 / 3.0)
            if db > 0.0:                                # a small cap is about as high as it is wide
                db = min(db, DABR)
                Th[i, j] = max(Th[i, j], 1.25 * math.sqrt(db * (2.0 * DABR - db)))
            i_, f_ = a, f; w = _bil(W, (x - X0) / cc, (y - Y0) / cc)
            if Th[i, j] > 0.0:                          # as high as there is room for
                px = (1 - f_) * T[i_, 0] + f_ * T[i_ + 1, 0] + y * T[i_, 6] + w * T[i_, 9]
                py = (1 - f_) * T[i_, 1] + f_ * T[i_ + 1, 1] + y * T[i_, 7] + w * T[i_, 10]
                pz = (1 - f_) * T[i_, 2] + f_ * T[i_ + 1, 2] + y * T[i_, 8] + w * T[i_, 11]
                rr = math.sqrt(px * px + py * py) + 1e-6; q_ = max((px * T[i_, 9] + py * T[i_, 10]) / rr, 0.0)
                rm = max(_room(M, px, py, pz + 0.5 * Th[i, j] * T[i_, 11]), 0.004) / (q_ + 0.12)
                Th[i, j] = Th[i, j] / (1.0 + (Th[i, j] / rm) ** 4) ** 0.25
            for t in (-0.02, Th[i, j] + 0.02):
                px = (1 - f_) * T[i_, 0] + f_ * T[i_ + 1, 0] + y * T[i_, 6] + (w + t) * T[i_, 9]
                py = (1 - f_) * T[i_, 1] + f_ * T[i_ + 1, 1] + y * T[i_, 7] + (w + t) * T[i_, 10]
                pz = (1 - f_) * T[i_, 2] + f_ * T[i_ + 1, 2] + y * T[i_, 8] + (w + t) * T[i_, 11]
                bx0 = min(bx0, px); by0 = min(by0, py); bz0 = min(bz0, pz); bx1 = max(bx1, px); by1 = max(by1, py); bz1 = max(bz1, pz)
    if bx1 < bx0:
        return none, 0, 0, 0
    i0 = max(int((bx0 - ox) / h) - 2, 0); j0 = max(int((by0 - oy) / h) - 2, 0); k0 = max(int((bz0 - oz) / h) - 2, 0)
    i1 = min(int((bx1 - ox) / h) + 3, dims[0]); j1 = min(int((by1 - oy) / h) + 3, dims[1]); k1 = min(int((bz1 - oz) / h) + 3, dims[2])
    if i1 <= i0 or j1 <= j0 or k1 <= k0:
        return none, 0, 0, 0
    # ------ which voxels lie near the pad, with a first guess of their place in the map
    V = np.full((i1 - i0, j1 - j0, k1 - k0), -1.0, np.float32)
    for i in range(nx):
        x = X0 + i * c; a, f = _at(T, max(x, 0.0), dl, n); g = 1 - f
        for j in range(ny):
            if D[i, j] < -0.020:
                continue
            y = Y0 + j * c; w = _bil(W, (x - X0) / cc, (y - Y0) / cc)
            t = -1.8 * h; e = Th[i, j] * 1.05 + 2.2 * h
            while t < e:
                sh = CREEP * max(-T[a, 5], 0.0) * max(t, 0.0)
                px = g * T[a, 0] + f * T[a + 1, 0] + y * T[a, 6] + (w + t) * T[a, 9] + sh * T[a, 3]
                py = g * T[a, 1] + f * T[a + 1, 1] + y * T[a, 7] + (w + t) * T[a, 10] + sh * T[a, 4]
                pz = g * T[a, 2] + f * T[a + 1, 2] + y * T[a, 8] + (w + t) * T[a, 11] + sh * T[a, 5]
                u = int((px - ox) / h) - i0; v = int((py - oy) / h) - j0; r = int((pz - oz) / h) - k0
                if 0 <= u < V.shape[0] and 0 <= v < V.shape[1] and 0 <= r < V.shape[2]:
                    V[u, v, r] = max(x, 0.0)
                t += 0.5 * h
    # ------ signed distance there
    for u in range(V.shape[0]):
        px = ox + (i0 + u + 0.5) * h
        for v in range(V.shape[1]):
            py = oy + (j0 + v + 0.5) * h
            for r in range(V.shape[2]):
                if V[u, v, r] < 0.0:
                    V[u, v, r] = 0.0; continue
                pz = oz + (k0 + r + 0.5) * h
                x, y, w = _unroll(T, n, dl, px, py, pz, V[u, v, r], 3)
                a, f = _at(T, x, dl, n)
                t = w - _bil(W, (x - X0) / cc, (y - Y0) / cc)
                x -= CREEP * max(-T[a, 5], 0.0) * max(t, 0.0)       # snow creeps downhill: the lower rim hangs over
                gu = (x - X0) / c; gv = (y - Y0) / c
                th = _bil(Th, gu, gv); d = _bil(D, gu, gv)
                tx = (_bil(Th, gu + 1.5, gv) - _bil(Th, gu - 1.5, gv)) / (3 * c); ty = (_bil(Th, gu, gv + 1.5) - _bil(Th, gu, gv - 1.5)) / (3 * c)
                sl = math.sqrt(1.0 + min(tx * tx + ty * ty, 9.0))
                b = UNDER + 0.005 * N.n2(x / 0.045, y / 0.045, seed + 14)
                q_ = min((th - t) / sl, t + b, d + 0.35 * h)
                if t > 0.25 * th:
                    q_ += LUMP * (0.0030 * (1.6 * abs(N.n3(px / 0.034, py / 0.034, pz / 0.034, seed + 15)) - 0.42) + 0.0016 * N.n3(px / 0.017, py / 0.017, pz / 0.017, seed + 16))
                V[u, v, r] = min(max(0.5 + q_ / (1.7 * h), 0.0), 1.0)
    return V, i0, j0, k0


@njit(parallel=True, fastmath=True, cache=True)
def resample(f, h, dims, h2):
    """The field f (voxels of size h) on a grid with the same corner and voxels of size h2 (trilinear)."""
    nx, ny, nz = f.shape
    o = np.zeros((dims[0], dims[1], dims[2]), np.float32); r = h2 / h
    for i in prange(dims[0]):
        x = (i + 0.5) * r - 0.5; a = int(x)
        if x < 0 or a > nx - 2:
            continue
        x -= a
        for j in range(dims[1]):
            y = (j + 0.5) * r - 0.5; b = int(y)
            if y < 0 or b > ny - 2:
                continue
            y -= b
            for k in range(dims[2]):
                z = (k + 0.5) * r - 0.5; c = int(z)
                if z < 0 or c > nz - 2:
                    continue
                z -= c
                o[i, j, k] = (((f[a, b, c] * (1 - z) + f[a, b, c + 1] * z) * (1 - y) + (f[a, b + 1, c] * (1 - z) + f[a, b + 1, c + 1] * z) * y) * (1 - x)
                              + ((f[a + 1, b, c] * (1 - z) + f[a + 1, b, c + 1] * z) * (1 - y) + (f[a + 1, b + 1, c] * (1 - z) + f[a + 1, b + 1, c + 1] * z) * y) * x)
    return o


@njit(cache=True)
def _reach(M, f, h, ox, oy, oz, seg, vis):
    nx, ny, nz = f.shape
    for i in range(nx):
        x = ox + (i + 0.5) * h
        for j in range(ny):
            y = oy + (j + 0.5) * h; r = math.sqrt(x * x + y * y); a = int((math.atan2(y, x) / (2 * math.pi) + 1.0) * DIRS) % DIRS
            for k in range(nz):
                if f[i, j, k] > 0.45:
                    q = int((oz + (k + 0.5) * h + LOW) / ROW)
                    if 0 <= q < M.shape[0] and r > M[q, a]:
                        M[q, a] = r
    for n in range(len(seg)):
        if vis[n] > 0.03:
            for e in (0, 3):
                x = seg[n, e]; y = seg[n, e + 1]; r = math.sqrt(x * x + y * y) + 0.012; q = int((seg[n, e + 2] + LOW) / ROW)
                a = int((math.atan2(y, x) / (2 * math.pi) + 1.0) * DIRS) % DIRS
                if 0 <= q < M.shape[0] and r > M[q, a]:
                    M[q, a] = r


def limit(f, h, org, seg, vis, extra=0.015):
    """Largest distance from the axis that new snow and newly bare shoots may reach, per height and direction: what the plain
    snowfall f and its visible shoots reach within 12 cm, and never beyond the widest place of the height bands of trees.json."""
    H = org[2] + f.shape[2] * h; M = np.zeros((int((H + LOW) / ROW) + 2, DIRS)); _reach(M, f, h, *(float(x) for x in org), seg.astype(np.float64), vis)
    z = (np.arange(len(M)) + 0.5) * ROW - LOW; top = z[M.max(1) > 0].max(); R = np.full(len(M), 99.0)
    for q in np.linspace(0, top, 21):
        d = np.abs(z - q) - 0.03 * top - 0.05; R[d < ROW] = np.minimum(R[d < ROW], M[d < -ROW].max())
    for ax in (0, 1):
        W = M.copy()
        for d in range(-3, 4):
            W = np.maximum(W, np.roll(M, d, ax))
        M = W
    M = np.maximum(np.minimum(M, R[:, None]) + extra, 0.35)
    for _ in range(3):                                          # no steps, but never above the limit itself
        S = 0.25 * (np.roll(M, 1, 0) + np.roll(M, -1, 0)) + 0.5 * M; S = 0.25 * (np.roll(S, 1, 1) + np.roll(S, -1, 1)) + 0.5 * S; M = np.minimum(M, S)
    return M


@njit(parallel=True, cache=True)
def clip(F, h, ox, oy, oz, M):
    """Take away the snow beyond the limit M."""
    nx, ny, nz = F.shape
    for i in prange(nx):
        x = ox + (i + 0.5) * h
        for j in range(ny):
            y = oy + (j + 0.5) * h; r = math.sqrt(x * x + y * y); a = int((math.atan2(y, x) / (2 * math.pi) + 1.0) * DIRS) % DIRS
            for k in range(nz):
                if F[i, j, k] > 0.0:
                    q = min(max(int((oz + (k + 0.5) * h + LOW) / ROW), 0), M.shape[0] - 1); d = (M[q, a] - r) / h
                    if d < 0.5:
                        F[i, j, k] *= max(d + 0.5, 0.0)


def hold(part, M):
    """The same limit for a finished mesh: the few points beyond it (ends of needles, single corners) are drawn in to it."""
    v = part["v"]; r = np.hypot(v[:, 0], v[:, 1]) + 1e-9
    q = np.clip(((v[:, 2] + LOW) / ROW).astype(int), 0, len(M) - 1); a = ((np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi) + 1) * DIRS).astype(int) % DIRS
    k = np.minimum(M[q, a] / r, 1.0).astype(v.dtype); v[:, :2] *= k[:, None]
    return int((k < 0.9999).sum()), float(((1 / k - 1) * r * k).max())


def beyond(seg, M, needle=0.012):
    """Shoots that end beyond the limit; needle: how far their needles stick out."""
    r = np.hypot(seg[:, 3], seg[:, 4]) + needle
    q = np.clip(((seg[:, 5] + LOW) / ROW).astype(int), 0, len(M) - 1); a = ((np.arctan2(seg[:, 4], seg[:, 3]) / (2 * np.pi) + 1) * DIRS).astype(int) % DIRS
    return r > M[q, a]


def field(F, h, seg, E, sky, live, org, M, seed, style=None, threads=6):
    """Add the snow of all live boughs to the density field F (0-1, voxels of size h, corner org). E: snow height per segment
    from snow_above, sky: share of open sky per segment, live: ids of the boughs that carry pads, M: how far they may reach."""
    ox, oy, oz = (float(x) for x in org)
    P = dict(STYLE); P.update(style or {})
    K = tuple(float(P[k]) for k in KEYS)
    b = seg[:, G.BID].astype(np.int64)
    cut = np.nonzero(np.diff(b))[0] + 1; a0 = np.concatenate([[0], cut]); a1 = np.concatenate([cut, [len(b)]])
    jobs = [(x, y) for x, y in zip(a0, a1) if live[b[x]] and y - x > 3]
    dims = F.shape

    def one(j):
        w = slice(*j)
        return bough(seg[w].astype(np.float64), E[w].astype(np.float64), sky[w].astype(np.float64), h, ox, oy, oz, dims, int(seed + 101 * b[j[0]]) % (2 ** 31), K, M)
    with ThreadPoolExecutor(threads) as ex:
        for i in range(0, len(jobs), 64):
            for V, x, y, z in ex.map(one, jobs[i:i + 64]):
                if V.size:
                    w = F[x:x + V.shape[0], y:y + V.shape[1], z:z + V.shape[2]]
                    np.maximum(w, V, out=w)
    return F
