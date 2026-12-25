"""Builds the mountains: tectonic layout -> stream-power rivers -> glacial troughs and cirques -> couloirs, ribs and
talus -> snow cover -> forest and avalanche paths, at four nested resolutions. Writes assets/vista_height.npz.

Run:  python src/vista/terrain.py [far|mid|near|fine|all]
World frame: +Y downhill, +X the skier's right, z = 0 at the ridge lip (2250 m above sea level)."""
import math
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                                  # noqa: E402
from numba import njit, prange                      # noqa: E402
from shared import noise as N, slope as SL, config as C     # noqa: E402
from vista import sim as S                          # noqa: E402

F = dict(fastmath=True, cache=True)
WORK = os.path.join(C.ASSETS, "vista_work")
M = 0.45                    # drainage-area exponent
UK = 150.0                  # uplift / erodibility: sets how steep the rivers run
HILL = (33.0, 47.0)         # critical hillside angles before the glaciers
T0 = time.time()


def log(*a):
    print("[%6.1f]" % (time.time() - T0), *a, flush=True)


# --- layout ------------------------------------------------------------------------------------------------------
# Trunk valleys in km: (x, y), floor height in m at the first and last point, half width of the flat floor (m), wall angle.

MAIN = [(-95, -8), (-62, 1), (-42, -3), (-27, 2.2), (-17.5, 5.6), (-11, 5.1), (-7, 3.7), (-4.2, 2.85), (-1.8, 2.62),
        (0.3, 2.85), (2.4, 3.35), (4.8, 4.9), (7.6, 7.1), (11, 9.4), (15.5, 11.3), (22, 12.6), (31, 15.8), (42, 18),
        (58, 24), (95, 28)]
TRUNKS = [
    dict(p=MAIN, z=(-1190, -1206), w=520, t=34, main=True),
    dict(p=[(-95, 33), (-60, 27), (-36, 21), (-20, 18.0), (-9, 16.2), (2, 17.6), (10, 19.6), (19, 18.6), (26, 16.0), (31, 15.8)], z=(-1080, -1205), w=430, t=38),
    dict(p=[(-95, 58), (-52, 46), (-26, 37), (-6, 34), (14, 39), (38, 41), (95, 52)], z=(-1100, -1230), w=520, t=38),
    dict(p=[(-95, 82), (-42, 66), (2, 58), (34, 63), (95, 77)], z=(-1100, -1230), w=520, t=38),
    dict(p=[(-95, -33), (-46, -25), (-21, -14.5), (-7, -8.4), (4, -7.4), (15, -10.5), (29, -9), (44, -1), (56, 9), (58, 24)], z=(-1060, -1204), w=420, t=38),
    dict(p=[(12, 104), (8, 80), (2, 58)], z=(-900, -1150), w=350, t=38),
    dict(p=[(-20, 104), (-28, 84), (-42, 66)], z=(-900, -1130), w=350, t=38),
    dict(p=[(-6, 34), (-12, 27), (-9, 16.2)], z=(-1150, -1190), w=360, t=38),
    dict(p=[(14, 39), (24, 29), (22, 21), (19, 18.6)], z=(-1160, -1200), w=360, t=38),
    # side valleys that shape the view
    dict(p=[(1.9, 11.2), (2.1, 9.4), (1.75, 7.6), (1.2, 5.9), (0.75, 4.4), (0.35, 2.9)], z=(-330, -1195), w=170, t=46, side=True),
    dict(p=[(-5.4, 9.8), (-4.9, 8.0), (-4.7, 6.2), (-4.5, 4.5), (-4.2, 2.9)], z=(-300, -1195), w=150, t=46, side=True),
    # looks straight at the skier: a long valley with a cirque at its head. The ridge between it and the main valley runs
    # lengthwise and hides the row of spurs that would otherwise stand side by side
    dict(p=[(11.2, 17.0), (12.1, 15.4), (11.8, 13.8), (10.7, 12.2), (9.5, 10.6), (8.6, 9.0), (7.7, 7.2)], z=(-330, -1198), w=215, t=42, side=True),
    dict(p=[(6.3, 13.4), (7.1, 12.3), (7.5, 11.2), (8.3, 10.1), (8.75, 9.3)], z=(-380, -985), w=110, t=46, side=True),
    # breaks up the range right of the valley: one short crooked valley, one long oblique one
    dict(p=[(5.6, 9.7), (4.95, 9.0), (4.9, 7.9), (4.2, 6.9), (3.9, 5.7), (4.2, 4.5)], z=(-400, -1192), w=130, t=46, side=True),
    dict(p=[(13.9, 17.4), (15.2, 16.2), (15.9, 14.8), (15.5, 13.4), (14.6, 12.4), (14.9, 11.05)], z=(-430, -1201), w=170, t=43, side=True),
    dict(p=[(17.2, 20.6), (18.4, 18.6), (20.4, 17.4), (21.0, 15.4), (20.3, 13.6), (20.5, 12.4)], z=(-520, -1202), w=230, t=40, side=True),
    dict(p=[(2.2, -1.7), (0.2, -2.0), (-1.6, -3.0), (-3.6, -5.0), (-5.6, -8.5)], z=(-560, -1120), w=140, t=36, side=True),
]
HORN = np.array([-1720.0, 5650.0])                  # signature peak: 5.9 km away at azimuth -17 degrees


def spline(p, z, step):
    """Dense Catmull-Rom curve through the points, with a little meander. Returns x, y (m), height."""
    p = np.asarray(p, float) * 1000.0
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(len(p) - 1):
        a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
        n = max(int(np.hypot(*(c - b)) / step), 2)
        t = (np.arange(n) / n)[:, None]
        out.append(b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))))
    c = np.vstack(out + [p[-1:]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))]); u = s / s[-1]
    return c[:, 0], c[:, 1], z[0] + (z[1] - z[0]) * u, s


def trunk_points(step=40.0):
    X, Y, Z, W, T, K = [], [], [], [], [], []
    for n, t in enumerate(TRUNKS):
        x, y, z, s = spline(t["p"], t["z"], step)
        w = t["w"] * (1.0 + 0.28 * N.fbm2_grid(s, s * 0 + 50.0 * n, 3300.0, 2, 0.5, 2.0, 71 + n))
        if t.get("side"):           # side valleys narrow towards their heads
            w = w * (0.55 + 0.45 * s / s[-1])
        X.append(x); Y.append(y); Z.append(z); W.append(w)
        T.append(np.full(len(x), math.tan(math.radians(t["t"])))); K.append(np.full(len(x), n))
    return [np.concatenate(a) for a in (X, Y, Z, W, T, K)]


@njit(parallel=True, **F)
def uplift(px, py):
    """Relative uplift: 1 = a normal range (summits about 600-900 m above the skier)."""
    out = np.empty(px.size, np.float32)
    for k in prange(px.size):
        x = px[k] * 1e-3; y = py[k] * 1e-3
        r = 1.0 + 0.24 * N.n2(x / 17.0 + 3.3, y / 17.0, 811) + 0.16 * N.n2(x / 7.3, y / 7.3 + 1.7, 812)
        d = math.hypot(x, y)
        r *= 1.0 + 0.10 * N.smoothstep(14.0, 45.0, d)
        # the signature horn and its neighbours
        r += 1.9 * math.exp(-(((x + 1.72) / 1.25) ** 2 + ((y - 5.75) / 1.25) ** 2))
        r += 0.75 * math.exp(-(((x - 3.9) / 1.4) ** 2 + ((y - 8.3) / 1.5) ** 2))
        r += 0.55 * math.exp(-(((x + 7.4) / 1.6) ** 2 + ((y - 8.2) / 1.7) ** 2))
        r += 0.65 * math.exp(-(((x - 0.9) / 1.8) ** 2 + ((y - 13.4) / 1.5) ** 2))
        # right of the valley: no two mountains alike. A broad massif with its crest along the valley, a high summit
        # behind it, a low wooded shoulder, one big peak further out
        w = N.smoothstep(2.9, 4.6, x) * N.smoothstep(4.0, 6.0, y + 0.15 * x) * (1.0 - N.smoothstep(24.0, 34.0, d))
        r += w * ((0.40 + 0.30 * N.smoothstep(12.0, 17.0, d)) * N.n2(x / 3.4 + 0.4, y / 2.6, 813) + 0.20 * N.n2(x / 1.6, y / 1.9, 814))
        r += 1.25 * math.exp(-(((x - 6.25) / 0.95) ** 2 + ((y - 7.85) / 0.85) ** 2))
        u = (x - 6.0) * 0.72 + (y - 7.5) * 0.69; v = -(x - 6.0) * 0.69 + (y - 7.5) * 0.72
        r += 0.55 * math.exp(-((u / 1.7) ** 4 + (v / 0.55) ** 2))
        r -= 0.42 * math.exp(-(((x - 10.4) / 1.2) ** 2 + ((y - 10.0) / 0.8) ** 2))
        r += 0.95 * math.exp(-(((x - 9.0) / 0.85) ** 2 + ((y - 12.7) / 1.1) ** 2))
        r += 1.15 * math.exp(-(((x - 13.7) / 1.1) ** 2 + ((y - 14.5) / 1.2) ** 2))
        r += 0.80 * math.exp(-(((x - 17.6) / 1.5) ** 2 + ((y - 15.4) / 1.4) ** 2))
        r -= 0.35 * math.exp(-(((x - 16.6) / 0.9) ** 2 + ((y - 12.6) / 0.8) ** 2))
        r -= 0.50 * math.exp(-(((x - 18.6) / 1.3) ** 2 + ((y - 14.2) / 0.9) ** 2))
        r += 0.90 * math.exp(-(((x - 23.6) / 1.8) ** 2 + ((y - 15.9) / 1.3) ** 2))
        # the skier's own mountain is lower
        q = math.exp(-(((x + 0.2) / 5.5) ** 4)) * N.smoothstep(-5.5, -2.0, y) * (1.0 - N.smoothstep(2.4, 3.6, y))
        r += q * (0.62 - r)
        r += 0.20 * math.exp(-(((x + 1.75) / 0.75) ** 2 + ((y + 0.35) / 0.8) ** 2))
        r += 0.24 * math.exp(-(((x - 2.0) / 0.85) ** 2 + ((y + 0.15) / 0.8) ** 2))
        out[k] = max(r, 0.25)
    return out


@njit(**F)
def pin_lines(px, py, nx, ny, x0, y0, dx, X, Y, Z, fix, h):
    for p in range(X.size):
        j0 = int((X[p] - x0) / dx + 0.5); i0 = int((Y[p] - y0) / dx + 0.5)
        best = 1e30; bk = -1
        for i in range(max(i0 - 5, 0), min(i0 + 6, ny)):
            for j in range(max(j0 - 5, 0), min(j0 + 6, nx)):
                k = i * nx + j
                d = (px[k] - X[p]) ** 2 + (py[k] - Y[p]) ** 2
                if d < best:
                    best = d; bk = k
        if bk >= 0 and best < (1.5 * dx) ** 2:
            fix[bk] = 1; h[bk] = Z[p]


@njit(parallel=True, **F)
def line_distance(px, py, X, Y, Z):
    """Distance to the nearest trunk point (coarse grids only) and its height."""
    d = np.empty(px.size, np.float32); z = np.empty(px.size, np.float32)
    for k in prange(px.size):
        b = 1e30; m = 0
        for p in range(0, X.size, 6):
            q = (px[k] - X[p]) ** 2 + (py[k] - Y[p]) ** 2
            if q < b:
                b = q; m = p
        d[k] = math.sqrt(b); z[k] = Z[m]
    return d, z


def pin_run(h, px, py):
    """Keep the ski run exactly as slope.py says where it rules."""
    m = (np.abs(px) < 430) & (py > -170) & (py < 770)
    if m.any():
        w = SL.local_weight(px[m], py[m])
        h[m] = (w * SL.base(px[m], py[m]) + (1 - w) * h[m]).astype(np.float32)
    return h


def home(h, px, py):
    """The skier's mountain: the run's own profile carried sideways along a curving crest with summits left and right,
    with spurs and gullies that grow below the crest. Everything else stays as the rivers left it."""
    m = (np.abs(px) < 3000) & (py > -1500) & (py < 2700)
    if not m.any():
        return h
    x, y = px[m].astype(np.float64), py[m].astype(np.float64)
    ax = np.abs(x)
    kx = np.array([-3000, -2350, -1850, -1380, -900, -430, 0, 420, 820, 1250, 1720, 2250, 3000.])
    crest = np.interp(x, kx, [-420, -330, -120, -210, -40, 5, 0, 0, 60, 45, 190, 120, 260.])
    top = np.interp(x, kx, [-40, 40, 70, 168, 74, 14, 0, 10, 62, 96, 205, 120, 60.])
    # smooth the two interpolants by sampling them on three neighbours
    for d in (-110.0, 110.0):
        crest += np.interp(x + d, kx, [-420, -330, -120, -210, -40, 5, 0, 0, 60, 45, 190, 120, 260.])
        top += np.interp(x + d, kx, [-40, 40, 70, 168, 74, 14, 0, 10, 62, 96, 205, 120, 60.])
    crest /= 3; top /= 3
    far = np.clip((ax - 200) / 500, 0, 1); far = far * far * (3 - 2 * far)
    crest += far * (45 * N.fbm2_grid(x / 1.0, y * 0 + 11.0, 520.0, 3, 0.5, 2.0, 700))
    top += far * (26 * N.fbm2_grid(x / 1.0, y * 0 + 5.0, 380.0, 3, 0.55, 2.0, 701))
    v = y - crest
    g = SL.base(x * 0 + 3.0, v)                                             # profile without its sideways undulations
    g += top * np.where(v > 0, np.exp(-v / 1100.0), np.exp(v / 900.0))
    dn = np.clip(v / 420.0, 0, 1)
    ribs = 62 * N.fbm2_grid(x + 0.10 * y, y * 0.24, 560.0, 2, 0.5, 2.0, 702) + 24 * N.fbm2_grid(x, y * 0.2, 190.0, 2, 0.5, 2.0, 703)
    g += far * dn * ribs
    w = np.clip((3000 - ax) / 1100, 0, 1) * np.clip((y + 1500) / 900, 0, 1) * np.clip((2700 - y) / 700, 0, 1)
    w = w * w * (3 - 2 * w)
    out = h.copy()
    out[m] = (h[m] * (1 - w) + g * w).astype(np.float32)
    return out


class Lattice:
    """One simulation level."""

    def __init__(s, x0, y0, dx, nx, ny, seed):
        s.x0, s.y0, s.dx, s.nx, s.ny, s.seed = float(x0), float(y0), float(dx), nx, ny, seed
        s.n = nx * ny
        s.px, s.py = S.lattice(s.x0, s.y0, s.dx, nx, ny, seed)
        s.fix = np.zeros(s.n, np.uint8)
        s.h = np.zeros(s.n, np.float32)
        s.rec = np.empty(s.n, np.int32); s.rd = np.empty(s.n, np.float32)
        s.start = np.empty(s.n + 1, np.int32); s.donors = np.empty(s.n, np.int32); s.order = np.empty(s.n, np.int32)
        s.A = np.empty(s.n, np.float32); s.a0 = np.full(s.n, dx * dx, np.float32)
        s.K = np.empty(s.n, np.float32); s.Sc = np.empty(s.n, np.float32)
        s.lev = None

    def route(s, flood=False, eps=None):
        if flood:
            S.flood(s.h, s.fix, s.ny, s.nx, np.float32(eps if eps is not None else s.dx * 0.004))
        S.receivers(s.h, s.px, s.py, s.fix, s.ny, s.nx, s.rec, s.rd)
        s.lev = S.order_levels(s.rec, s.start, s.donors, s.order)
        S.accumulate(s.order, s.lev, s.start, s.donors, s.A, s.a0)

    def erode(s, steps, Udt, K0, soft, lo, hi, beds, flood_every=8, keep=None):
        hard = s.strong()
        for it in range(steps):
            s.route(flood=it % flood_every == 0)
            if it % 4 == 0:
                S.rock_fields(s.px, s.py, s.h, K0, soft, lo, hi, 300, beds, s.K, s.Sc)
                s.Sc *= hard
                if keep is not None:
                    s.K *= keep
            S.spl(s.order, s.lev, s.h, s.rec, s.rd, s.A, Udt, s.K, s.Sc, M)
            pin_run(s.h, s.px, s.py)

    def strong(s):
        """Sounder rock holds the tall summits up at steeper angles."""
        g = np.zeros(s.n, np.float32)
        for x, y, r, k in TALL:
            g += min(k * 0.36, 0.55) * np.exp(-((s.px - x * 1e3) ** 2 + (s.py - y * 1e3) ** 2) / (r * 1.35e3) ** 2)
        return 1.0 + g

    def grid(s, f=None):
        return S.unwarp(s.h if f is None else f, s.x0, s.y0, s.dx, s.nx, s.ny, s.seed)


def glaciate(L, pts, Amin, reach, soft, head=1.0):
    """Carve troughs and cirques along the drainage network."""
    L.route(flood=True)
    zf = np.empty(L.n, np.float32)
    S.ice_floor(L.order, L.rec, L.rd, L.h, L.A, L.fix, Amin, zf, 77, L.px, L.py)
    a = L.A * 1e-6
    ch = (zf < 1e8) & (L.fix == 0) & (a >= Amin)
    # right of the valley only the larger basins held ice, by patches: some slopes stay whole, one cirque gets big
    x, y = L.px * 1e-3, L.py * 1e-3
    w = np.clip((x - 2.9) / 1.5, 0, 1) * np.clip((y - 4.0) / 2.0, 0, 1)
    n = N.fbm2_grid(L.px.astype(np.float64), L.py.astype(np.float64), 5200.0, 2, 0.5, 2.0, 502)
    ch &= a >= Amin * (1 + w * 9.0 * np.clip(0.45 + 1.5 * n, 0, 1))
    # leave the skier's face and the lower forest slopes of his mountain alone
    near = (np.abs(L.px) < 2600) & (L.py > -900) & (L.py < 2500)
    ch &= ~near
    src = np.nonzero(ch)[0].astype(np.int32)
    ax = a[src]
    rnd = N.fbm2_grid(L.px[src].astype(float), L.py[src].astype(float), 1300.0, 2, 0.5, 2.0, 501)
    # half width: small high basins get wide armchair floors, big valleys grow with drainage
    high = np.clip((zf[src] + 750.0) / 500.0, 0, 1)
    tall = L.strong()[src] - 1.0                        # 0..0.3 near the big summits
    wf = (95.0 * ax ** 0.40 + head * high * np.exp(-ax / 2.5) * 155.0 * (1 + 0.6 * rnd)) * (1.0 - 0.8 * tall)
    ang = 60.0 - 9.0 * np.log10(np.maximum(ax, 0.1) * 10.0) + 6.0 * rnd + 22.0 * tall
    ang = np.clip(ang, 40.0, 67.0)
    st = np.tan(np.radians(ang))
    X, Y, Z, W, T, K = pts
    # trunk lines: lattice cells already pinned
    tf = np.nonzero(L.fix)[0].astype(np.int32)
    tw = np.empty(len(tf)); tt = np.empty(len(tf)); tk = np.empty(len(tf))
    nearest(L.px[tf], L.py[tf], X, Y, W, T, tw, tt)
    nearest(L.px[tf], L.py[tf], X, Y, K, T, tk, tt)
    s_all = np.concatenate([src, tf]).astype(np.int32)
    z_all = np.concatenate([zf[src], L.h[tf]]).astype(np.float32)
    w_all = np.concatenate([wf, tw]).astype(np.float32); t_all = np.concatenate([st, tt]).astype(np.float32)
    g_all = np.concatenate([np.full(len(src), 0.035), np.where(tk == 0, 0.0, 0.02)]).astype(np.float32)
    log("  glacier beds", len(src), "trunk cells", len(tf))
    L.h = S.carve(L.h, L.px, L.py, L.ny, L.nx, L.dx, s_all, z_all, w_all, t_all, g_all, float(reach), float(soft))
    pin_run(L.h, L.px, L.py)


@njit(parallel=True, **F)
def nearest(px, py, X, Y, W, T, tw, tt):
    for k in prange(px.size):
        b = 1e30; m = 0
        for p in range(X.size):
            q = (px[k] - X[p]) ** 2 + (py[k] - Y[p]) ** 2
            if q < b:
                b = q; m = p
        tw[k] = W[m]; tt[k] = T[m]


def far():
    """64 m cells, 164 km square: everything out to the horizon."""
    pts = trunk_points()
    X, Y, Z = pts[0], pts[1], pts[2]
    x0, y0, size = -81920.0, -58000.0, 163840.0
    parent = None
    for dx, steps in ((512.0, 70), (256.0, 45), (128.0, 30), (64.0, 22)):
        n = int(size / dx)
        L = Lattice(x0, y0, dx, n, n, int(dx))
        if parent is None:
            d, z = line_distance(L.px, L.py, X, Y, Z)
            L.h = (z + 0.05 * d + 60.0 * N.fbm2_grid(L.px.astype(float), L.py.astype(float), 9000.0, 4, 0.55, 2.0, 21)).astype(np.float32)
        else:
            L.h = S.sample(parent, x0, y0, 2 * dx, L.px, L.py, 3)
            L.h += (dx * 0.12 * N.fbm2_grid(L.px.astype(float), L.py.astype(float), dx * 5.0, 2, 0.6, 2.0, 22)).astype(np.float32)
        L.fix[:] = 0
        pin_lines(L.px, L.py, n, n, x0, y0, dx, X, Y, Z, L.fix, L.h)
        U = (UK * uplift(L.px, L.py)).astype(np.float32)
        L.erode(steps, U, 1.0, 0.9, *HILL, False)
        parent = L.grid()
        log("far", dx, "max", parent.max(), "min", parent.min())
    np.savez(os.path.join(WORK, "far_river.npz"), h=parent, x0=x0, y0=y0, dx=64.0)
    L.h = home(L.h, L.px, L.py)
    glaciate(L, pts, 0.30, 2600.0, 60.0)
    L.h = stretch(L.h, L.px, L.py, TALL)
    shape(L)
    pin_run(L.h, L.px, L.py)
    before = L.h.copy()
    dissect(L, 8, 0.35, 38.0, 60.0)
    g = L.grid()
    log("far glaciated", g.max())
    np.savez(os.path.join(WORK, "far.npz"), h=g, x0=x0, y0=y0, dx=64.0)


# Summit regions stretched upwards after the glaciers: x, y (km), radius (km), extra stretch
TALL = np.array([(-1.92, 5.45, 1.55, 1.45), (3.75, 8.8, 1.9, 0.16), (6.25, 7.95, 1.35, 0.80), (9.0, 12.7, 1.3, 0.70), (13.7, 14.6, 1.7, 0.75), (17.6, 15.5, 1.8, 0.45), (0.9, 13.4, 2.0, 0.55), (-7.2, 8.9, 1.8, 0.50)])


@njit(parallel=True, **F)
def stretch(h, px, py, tall):
    """Raise and steepen what stands above the cirque floors; the natural ridge pattern stays."""
    for k in prange(h.size):
        x = px[k] * 1e-3; y = py[k] * 1e-3
        g = 0.42 + 0.16 * N.n2(x / 9.0, y / 9.0, 640)
        g *= 1.0 - 0.9 * math.exp(-((x / 3.4) ** 4)) * N.smoothstep(-5.0, -2.0, y) * (1.0 - N.smoothstep(2.4, 3.4, y))
        for t in range(len(tall)):
            q = ((x - tall[t, 0]) ** 2 + (y - tall[t, 1]) ** 2) / tall[t, 2] ** 2
            g += tall[t, 3] * math.exp(-q)
        e = (h[k] + 260.0) / 90.0
        s = 90.0 * (math.log1p(math.exp(e)) if e < 30.0 else e)     # smooth max(h + 260, 0)
        h[k] += g * s
    return h


@njit(parallel=True, **F)
def steepness(h, px, py, ny, nx):
    """Largest slope to any neighbour on the warped lattice."""
    out = np.zeros(h.size, np.float32)
    for i in prange(1, ny - 1):
        for j in range(1, nx - 1):
            k = i * nx + j; b = 0.0
            for di in range(-1, 2):
                for dj in range(-1, 2):
                    if di == 0 and dj == 0:
                        continue
                    q = k + di * nx + dj
                    b = max(b, abs(h[k] - h[q]) / math.sqrt((px[q] - px[k]) ** 2 + (py[q] - py[k]) ** 2))
            out[k] = b
    return out


# Right of the valley every mountain has its own profile: x, y, radius (km), exponent (below 1 rounded and convex, above 1
# hollow with a sharp crest), height factor
FORMS = [(6.3, 8.6, 1.5, 0.80, 1.00), (9.0, 12.4, 1.2, 1.35, 1.08), (10.9, 11.0, 1.2, 0.74, 0.86), (13.8, 14.2, 1.5, 1.30, 1.08),
         (17.0, 13.0, 1.3, 0.82, 0.70), (19.8, 15.5, 2.0, 1.22, 1.05), (4.2, 9.2, 1.3, 1.12, 1.00)]


def shape(L):
    """Convex and hollow flanks, shoulders, saddles and lesser tops, so the spurs do not repeat each other."""
    x, y = L.px * 1e-3, L.py * 1e-3
    w = np.clip((x - 3.0) / 1.4, 0, 1) * np.clip((y - 4.2) / 1.6, 0, 1) * np.clip((34.0 - np.hypot(x, y)) / 8.0, 0, 1)
    X, Y = L.px.astype(np.float64), L.py.astype(np.float64)
    e = 1.0 + 0.20 * w * N.fbm2_grid(X, Y, 2600.0, 2, 0.5, 2.0, 76); f = np.ones_like(e)
    for cx, cy, r, ex, hf in FORMS:
        g = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / r ** 2)
        e += (ex - 1.0) * g; f += (hf - 1.0) * g
    lo, H = -1195.0, 2050.0
    u = np.clip((L.h - lo) / H, 0, 1.3)
    # valley axes follow the same profile but no bumps, so their streams still run downhill
    axis = np.clip(S.blur(L.fix.reshape(L.ny, L.nx).astype(np.float32), 10.0) * 25.0, 0, 1).ravel()
    h = lo + H * f * u ** e + w * (1.0 - axis) * 165.0 * np.clip((u - 0.22) / 0.30, 0, 1) * N.fbm2_grid(X, Y, 1700.0, 2, 0.55, 2.0, 77)
    L.h = np.where(u > 0, h, L.h).astype(np.float32)


def blunt(g, x0, y0, dx, x, y, amount=0.42, r=160.0):
    """A summit that came out as a needle gets a wider top: the ground near it is stretched sideways, heights stay."""
    j, i = int((x - x0) / dx), int((y - y0) / dx); m = int(500 / dx)
    w = g[i - m:i + m, j - m:j + m]; q = np.unravel_index(np.argmax(w), w.shape); cy, cx = y0 + (i - m + q[0]) * dx, x0 + (j - m + q[1]) * dx
    a, b = int((cy - y0) / dx), int((cx - x0) / dx); m = int(720 / dx)
    X, Y = np.meshgrid(x0 + dx * np.arange(b - m, b + m), y0 + dx * np.arange(a - m, a + m))
    f = 1.0 - amount * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / r ** 2)
    g[a - m:a + m, b - m:b + m] = S.sample(g.copy(), x0, y0, dx, cx + (X - cx) * f, cy + (Y - cy) * f, 3)
    return g


def roll(L):
    """Ribs and hollows a few hundred metres across on the long forested slopes: no valley side is a plane."""
    st = S.blur(steepness(L.h, L.px, L.py, L.ny, L.nx).reshape(L.ny, L.nx), 4.0).ravel()
    x, y = L.px.astype(np.float64), L.py.astype(np.float64)
    m = np.clip((np.maximum(np.abs(x), np.abs(y - 300.0)) - 1500.0) / 900.0, 0, 1) * np.clip((st - 0.30) / 0.25, 0, 1)
    m *= np.clip((L.h + 1165.0) / 160.0, 0, 1) * np.clip((150.0 - L.h) / 350.0, 0, 1)
    L.h += (m * (46.0 * N.fbm2_grid(x, y, 980.0, 2, 0.5, 2.0, 74) + 20.0 * N.fbm2_grid(x, y, 360.0, 2, 0.5, 2.0, 75))).astype(np.float32)


def dissect(L, steps, Ktot, lo, hi, soft=1.5, smin=0.30):
    """Couloirs and ribs: a short, beds-controlled erosion that only bites on steep ground."""
    st = steepness(L.h, L.px, L.py, L.ny, L.nx)
    g = S.blur(st.reshape(L.ny, L.nx), 2.0).ravel()
    keep = np.clip((g - smin) / 0.35, 0.02, 1.0).astype(np.float32)
    # the run stays smooth, gullies fade in away from it
    q = np.maximum(np.abs(L.px) / 1000.0, np.abs(L.py - 300.0) / 1300.0)
    q = np.clip((q - 0.38) / 0.75, 0, 1)
    keep *= 0.10 + 0.90 * q * q * (3 - 2 * q)
    low = np.clip((-120.0 - L.h) / 260.0, 0, 1)
    n = N.fbm2_grid(L.px.astype(np.float64), L.py.astype(np.float64), 1300.0, 3, 0.6, 2.0, 24)
    keep *= (1 - low * (0.42 - 0.60 * np.clip(n, -0.7, 0.9))).astype(np.float32)
    before = L.h.copy()
    L.erode(steps, np.zeros(L.n, np.float32), Ktot / steps, soft, lo, hi, True, flood_every=6, keep=keep)
    np.minimum(L.h, before, out=L.h)                    # filling pits is only for routing the water


def dress(rock, removed, x0, y0, dx, talus_its, snow=3.2, snow_its=60):
    """Talus aprons, then the winter snow cover. Returns bedrock with talus, and snow depth."""
    ny, nx = rock.shape
    X, Y = np.meshgrid(x0 + dx * np.arange(nx), y0 + dx * np.arange(ny))
    if talus_its:
        loose = np.clip(removed, 0, 40).astype(np.float32) * 0.45
        t = np.tan(np.radians(36.0 + 2.5 * N.fbm2_grid(X, Y, 700.0, 2, 0.5, 2.0, 91))).astype(np.float32)
        loose = S.relax(rock, loose, t, dx, talus_its, 0.14)
        loose[loose < 0.3] = 0
        rock = rock + loose
    n = N.fbm2_grid(X, Y, 420.0, 3, 0.55, 2.0, 92)
    c = S.blur(rock, 1.5) - rock                        # hollows gather, ridges are blown thin
    s = np.clip(snow * (1.0 + 0.45 * n) + 0.8 * np.clip(c, -2.5, 6), 0.15, None).astype(np.float32)
    t = np.tan(np.radians(50.0 + 4.0 * n)).astype(np.float32)
    s = S.relax(rock, s, t, dx, snow_its, 0.14)
    return rock, s


def save(name, L_or_g, **k):
    np.savez(os.path.join(WORK, name + ".npz"), h=L_or_g, **k)


def load(name):
    z = np.load(os.path.join(WORK, name + ".npz"))
    return {k: (z[k] if z[k].ndim else float(z[k])) for k in z.files}


def river(step=8.0):
    """The meandering channel on the flats of the main valley: x, y, half width."""
    x, y, z, s = spline(MAIN, (0, 0), step)
    tx, ty = np.gradient(x, s), np.gradient(y, s)
    zero = np.zeros_like(s)
    ph = 2 * np.pi * (s / 2350.0 + 0.55 * N.fbm2_grid(s, zero, 5200.0, 2, 0.5, 2.0, 31))
    off = 235.0 * np.sin(ph) + 60.0 * N.fbm2_grid(s, zero + 9.0, 800.0, 3, 0.55, 2.0, 32)
    along = -90.0 * np.sin(2 * ph)                      # fat, leaning bends
    X, Y = x - ty * off + tx * along, y + tx * off + ty * along
    w = 34.0 * (1 + 0.45 * N.fbm2_grid(s, zero + 3.0, 900.0, 2, 0.5, 2.0, 33))
    return X, Y, w, s


def flats(X, Y, h):
    """River channel, bars and low terraces on the valley floor. Returns height, water mask, and how flat-valley a cell is."""
    x, y, z, s = spline(MAIN, (TRUNKS[0]["z"]), 25.0)
    d, m = S.curve_distance(X, Y, x, y, 1500.0)
    m = np.maximum(m, 0)
    w0 = TRUNKS[0]["w"] * (1.0 + 0.28 * N.fbm2_grid(s, s * 0, 3300.0, 2, 0.5, 2.0, 71))
    floor = (z[m] - 2.0).astype(np.float32)
    inside = 1 - np.clip((d - w0[m] + 140.0) / 200.0, 0, 1)
    X = X.astype(np.float64); Y = Y.astype(np.float64)
    ter = N.fbm2_grid(X, Y, 620.0, 4, 0.55, 2.1, 35) + 0.9 * np.clip((d - 0.45 * w0[m]) / (0.7 * w0[m]), 0, 1)
    ter = np.clip((ter - 0.30) / 0.10, 0, 1)             # 1 on wooded terraces, 0 on the open flats
    g = floor + ter * (5.0 + 2.0 * N.fbm2_grid(X, Y, 180.0, 2, 0.5, 2.0, 36)) + 0.35 * N.fbm2_grid(X, Y, 90.0, 3, 0.5, 2.0, 37)
    rx, ry, rw, rs = river()
    rd, rm = S.curve_distance(X, Y, rx, ry, 260.0)
    rw2 = rw[np.maximum(rm, 0)] * (1 + 0.25 * N.fbm2_grid(X, Y, 70.0, 2, 0.5, 2.0, 38))
    chan = np.where(rm >= 0, 1 - np.clip((rd - rw2 + 4.0) / 10.0, 0, 1), 0)
    ter *= 1 - np.clip((rw2 + 45.0 - rd) / 25.0, 0, 1) * (rm >= 0)
    # sloughs and old channels: thin contour lines of a warped noise
    n = N.fbm2_grid(X + 120 * N.fbm2_grid(X, Y, 500.0, 2, 0.5, 2.0, 39), Y, 780.0, 2, 0.45, 2.0, 40)
    sl = (1 - np.clip((np.abs(n - 0.12) * 780.0 - 9.0) / 8.0, 0, 1)) * (1 - ter) * np.clip((420.0 - rd) / 100.0, 0, 1)
    ice = np.clip((N.fbm2_grid(X, Y, 260.0, 3, 0.6, 2.0, 41) + 0.62) / 0.2, 0, 1)        # some reaches are frozen over
    water = np.maximum(chan * ice, 0.55 * sl * (ice > 0.7)) * inside
    g = g - 2.2 * np.maximum(chan, sl)
    out = h * (1 - inside) + np.minimum(h, g + 400.0 * (1 - inside)) * inside
    return out.astype(np.float32), water.astype(np.float32), (inside * (1 - ter)).astype(np.float32), (inside * ter).astype(np.float32)


def tracks(h, x0, y0, dx):
    """Big avalanche tracks: from the alpine bowls straight down through the forest, every few hundred metres along the
    valley sides, of very different widths. Saved as points with radii."""
    hs = S.blur(h, 30.0 / dx)
    ny, nx = h.shape
    rng = np.random.default_rng(77)
    cell = 270.0
    gx, gy = np.meshgrid(np.arange(x0 + 500, x0 + nx * dx - 500, cell), np.arange(y0 + 500, y0 + ny * dx - 500, cell))
    gx = (gx + rng.uniform(-0.5, 0.5, gx.shape) * cell).ravel(); gy = (gy + rng.uniform(-0.5, 0.5, gy.shape) * cell).ravel()
    z = S.sample(hs, x0, y0, dx, gx, gy, 3)
    ok = (z > -235) & (z < 60) & (np.abs(gx) + np.abs(gy - 200) > 900) & (rng.random(gx.size) < 0.15 + 0.80 * np.clip(0.5 + 1.1 * N.fbm2_grid(gx, gy, 1900.0, 2, 0.5, 2.0, 71), 0, 1))
    gx, gy = gx[ok], gy[ok]
    n = 330; step = 9.0
    px, py, pg = np.empty((gx.size, n)), np.empty((gx.size, n)), np.empty((gx.size, n))
    S.descend(hs, x0, y0, dx, gx, gy, step, n, px, py, pg)
    # every track keeps the others at its own distance, big ones first: a few wide ones, narrow ones in some of the gaps,
    # and whole stretches of unbroken forest. They may still run together far down.
    room = np.clip(np.exp(rng.normal(0.0, 0.62, gx.size)) * 430.0, 170.0, 1500.0)
    size = np.clip(np.exp(rng.normal(0.0, 0.50, gx.size)) * 14.0 * (room / 430.0) ** 0.75, 5.0, 58.0)
    taken = np.zeros((int(ny * dx / 40) + 1, int(nx * dx / 40) + 1), np.uint8)
    X, Y, R = [], [], []
    for q in np.argsort(-room * rng.uniform(0.7, 1.4, gx.size)):
        m = px[q] < 1e8
        if m.sum() < 45 or pg[q, 5:40].mean() < 0.50:
            continue
        a, b, g = px[q, m], py[q, m], pg[q, m]
        k = int(0.6 * len(a))
        if taken[((b[:k] - y0) / 40).astype(int), ((a[:k] - x0) / 40).astype(int)].mean() > 0.12:
            continue
        S.claim(taken, 40.0, a - x0, b - y0, room[q])
        if rng.random() < 0.40:                                            # many never reach the valley floor
            k = int(rng.uniform(0.35, 0.85) * len(a)); a, b, g = a[:k], b[:k], g[:k]
        s = np.arange(len(a)) * step
        zero = np.zeros_like(s) + 37.0 * q
        w = size[q] * (1 + 0.55 * N.fbm2_grid(s, zero, 240.0, 3, 0.6, 2.0, 66))
        w *= 1.0 + 1.5 * np.exp(-(s / 230.0) ** 2)                          # gathers from a wide bowl
        w *= 1 + 0.7 * np.clip((0.40 - g) / 0.14, 0, 1) * np.clip((-700.0 - S.sample(hs, x0, y0, dx, a, b, 1)) / 150.0, 0, 1)      # spreads out on the fan
        w *= 0.35 + 0.65 * np.clip((len(a) - np.arange(len(a))) / 9.0, 0, 1)
        off = 0.45 * w * N.fbm2_grid(s, zero + 5.0, 130.0, 3, 0.6, 2.0, 67)
        tx, ty = np.gradient(a), np.gradient(b); l = np.hypot(tx, ty) + 1e-9
        X.append(a - ty / l * off); Y.append(b + tx / l * off); R.append(w)
        if size[q] > 26 and rng.random() < 0.6:                              # a second finger beside the main one
            i = int(rng.uniform(0.2, 0.5) * len(a)); f = np.clip((np.arange(len(a)) - i) / 45.0, 0, 1); sg = rng.choice([-1, 1])
            o2 = sg * f * rng.uniform(55, 120)
            X.append((a - ty / l * o2)[i:]); Y.append((b + tx / l * o2)[i:]); R.append(w[i:] * rng.uniform(0.35, 0.65))
    np.savez(os.path.join(WORK, "tracks.npz"), x=np.concatenate(X), y=np.concatenate(Y), r=np.concatenate(R))
    log("tracks", len(X))


def vegetation(L, h, snow, x0, y0, dx, floor=None, terrace=None):
    """Avalanche paths and forest density (0..1, 1 = closed forest of about 550 trees per hectare)."""
    ny, nx = h.shape
    X, Y = np.meshgrid(x0 + dx * np.arange(nx), y0 + dx * np.arange(ny))
    hb = S.blur(h, max(12.0 / dx, 0.6)) if dx < 12 else h
    gx, gy = S.slope(hb, dx)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    line = -165.0 + 55.0 * N.fbm2_grid(X, Y, 1500.0, 2, 0.5, 2.0, 61) + 42.0 * N.fbm2_grid(X, Y, 330.0, 3, 0.55, 2.0, 62)
    # avalanche tracks: start above the trees, follow the fall line, open the forest. Only real gullies gather enough snow
    # for one; on an even slope a lower limit would rule parallel lines
    L.h[:] = S.sample(hb, x0, y0, dx, L.px, L.py, 1)
    L.route(flood=True)
    sls = S.sample(sl.astype(np.float32), x0, y0, dx, L.px, L.py, 1)
    lns = S.sample(line.astype(np.float32), x0, y0, dx, L.px, L.py, 1)
    start = ((L.h > lns - 90.0) & (sls > 31) & (sls < 56)).astype(np.float32)
    start *= (N.fbm2_grid(L.px.astype(float), L.py.astype(float), 900.0, 2, 0.5, 2.0, 63) > -0.35)
    en = np.empty(L.n, np.float32)
    S.runout(L.order, L.rec, L.rd, L.h, start, 0.44, en)
    flux = np.empty(L.n, np.float32)
    S.accumulate(L.order, L.lev, L.start, L.donors, flux, start * dx * dx)
    pick = (en > 4.0) & (flux > 6.5e4) & (L.h < lns + 40.0) & (np.abs(L.px) + np.abs(L.py - 100.0) > 420.0)
    k = np.nonzero(pick)[0]
    if len(k) > 400000:
        k = k[::2]
    r = np.clip(17.0 * (flux[k] / 3.0e4) ** 0.36, 16.0, 95.0) * (0.75 + 0.35 * np.clip(en[k] / 60.0, 0, 1))
    path = S.stamp_max(ny, nx, dx, ((L.py[k] - y0) / dx).astype(np.float32), ((L.px[k] - x0) / dx).astype(np.float32),
                       r.astype(np.float32), np.ones(len(k), np.float32), 0.16)
    t = load("tracks")
    k = (t["x"] > x0 - 200) & (t["x"] < x0 + nx * dx + 200) & (t["y"] > y0 - 200) & (t["y"] < y0 + ny * dx + 200)
    k &= np.abs(t["x"]) + np.abs(t["y"] - 100.0) > 700.0
    big = S.stamp_max(ny, nx, dx, ((t["y"][k] - y0) / dx).astype(np.float32), ((t["x"][k] - x0) / dx).astype(np.float32),
                      t["r"][k].astype(np.float32), np.ones(int(k.sum()), np.float32), 0.20)
    # nothing in the forest is ruled with a ruler: the same warp at every level
    path = np.maximum(path, S.sample(big, x0, y0, dx, X + 36.0 * N.fbm2_grid(X, Y, 520.0, 3, 0.55, 2.0, 72), Y + 36.0 * N.fbm2_grid(X, Y, 520.0, 3, 0.55, 2.0, 73), 1))
    # ragged edges, islands of survivors
    path = np.clip(path * 1.25 + 0.55 * N.fbm2_grid(X, Y, 46.0, 3, 0.6, 2.0, 68) * (path > 0.02) - 0.12, 0, 1).astype(np.float32)
    # forest
    c = S.blur(h, 28.0 / dx) - S.blur(h, 7.0 / dx) if dx < 20 else h * 0
    top = line + 95.0 + np.clip(-c, -6, 6) * 7.0         # trees climb the ribs, gullies stay open
    d = np.clip((top - h) / 330.0, 0, 1)
    d = d ** 0.8 * (1 - np.clip((sl - 39.0) / 11.0, 0, 1)) * (1 - path)
    d *= np.clip((snow - 0.2) / 0.8, 0, 1)
    # stands of different age, thin strips and small openings that run down the slope, rock steps
    n1 = N.fbm2_grid(X, Y, 420.0, 4, 0.62, 2.0, 64)
    q = max(60.0 / dx, 1.0); ux, uy = S.blur(gx, q), S.blur(gy, q); l = np.hypot(ux, uy) + 1e-3; ux, uy = ux / l, uy / l
    n2 = 0.0                                             # noise smeared along the fall line: strips, not dots
    for a in (-190, -140, -95, -55, -20, 20, 55, 95, 140, 190):
        n2 = n2 + 0.27 * N.fbm2_grid(X + a * ux + 60.0 * n1, Y + a * uy, 74.0, 3, 0.62, 2.0, 69)
    fine = N.fbm2_grid(X, Y, 48.0, 2, 0.6, 2.0, 70)
    hole = np.clip((n2 + 0.42 * n1 + 0.14 * fine - 0.40) / 0.20, 0, 1) * np.clip((sl - 14.0) / 12.0, 0, 1)
    d *= (0.84 + 0.24 * n1 + 0.20 * n2 + 0.06 * fine) * (1 - 0.86 * hole)
    if floor is not None:
        d = d * (1 - floor) + 0.0
        d = np.maximum(d, terrace * (0.75 + 0.3 * N.fbm2_grid(X, Y, 150.0, 2, 0.5, 2.0, 65)))
    return np.clip(d, 0, 1).astype(np.float32), path


def mid():
    """16 m cells, 48 x 34 km: the ranges that make the view."""
    pts = trunk_points(20.0)
    X, Y, Z = pts[0], pts[1], pts[2]
    x0, y0, sx, sy = -20480.0, -7168.0, 47104.0, 34816.0
    q = load("far_river"); parent, px0, py0, pdx = q["h"], q["x0"], q["y0"], q["dx"]
    for dx, steps in ((32.0, 16), (16.0, 10)):
        nx, ny = int(sx / dx), int(sy / dx)
        L = Lattice(x0, y0, dx, nx, ny, int(dx))
        L.h = S.sample(parent, px0, py0, pdx, L.px, L.py, 3)
        L.h += (dx * 0.12 * N.fbm2_grid(L.px.astype(float), L.py.astype(float), dx * 5.0, 2, 0.6, 2.0, 22)).astype(np.float32)
        pin_lines(L.px, L.py, nx, ny, x0, y0, dx, X, Y, Z, L.fix, L.h)
        U = (UK * uplift(L.px, L.py)).astype(np.float32)
        L.erode(steps, U, 1.0, 0.9, *HILL, False)
        parent, px0, py0, pdx = L.grid(), x0, y0, dx
        log("mid", dx, parent.max())
    peaks(parent, x0, y0, 16.0, "before the glaciers", n=8)
    L.h = home(L.h, L.px, L.py)
    glaciate(L, pts, 0.16, 2300.0, 22.0)
    peaks(L.grid(), x0, y0, 16.0, "after the glaciers", n=8)
    L.h = stretch(L.h, L.px, L.py, TALL)
    shape(L)
    roll(L)
    pin_run(L.h, L.px, L.py)
    before = L.h.copy()
    dissect(L, 12, 0.42, 41.0, 67.0)
    rem = np.maximum(before - L.h, 0)
    rock = blunt(L.grid(), x0, y0, 16.0, -1945.0, 5410.0); rem = L.grid(rem)
    log("mid dissected", rock.max())
    peaks(rock, x0, y0, 16.0, "mid")
    rock, s = dress(rock, rem, x0, y0, 16.0, 120)
    log("mid dressed")
    X, Y = grid_xy(x0, y0, 16.0, nx, ny)
    h, water, floor, ter = flats(X, Y, rock + s)
    tracks(h, x0, y0, 16.0)
    forest, path = vegetation(L, h, s, x0, y0, 16.0, floor, ter)
    log("mid vegetation")
    save("mid", h, rock=rock, snow=s, forest=forest, path=path, water=water, x0=x0, y0=y0, dx=16.0)


def peaks(g, x0, y0, dx, label, r=700.0, n=22):
    """The summits as the skier sees them: azimuth, distance, height, elevation angle."""
    k = max(int(48 / dx), 1); q = g[::k, ::k]; d = dx * k; m = int(r / d)
    out = []
    for i in range(m, q.shape[0] - m, 1):
        row = q[i]
        for j in np.nonzero(row > 250)[0]:
            if j < m or j >= q.shape[1] - m:
                continue
            if row[j] >= q[i - m:i + m + 1, j - m:j + m + 1].max():
                x, y = x0 + j * d, y0 + i * d
                R = math.hypot(x, y); az = math.degrees(math.atan2(x, y))
                if abs(az) < 100 and R < 32000:
                    out.append((math.degrees(math.atan2(row[j] - R * R / 1.48e7, R)), az, R / 1000, float(row[j]), x / 1000, y / 1000))
    out.sort(reverse=True)
    log("peaks", label)
    for e in out[:n]:
        print("   el %5.1f  az %6.1f  %5.1f km  z %5.0f   (%.2f, %.2f)" % e, flush=True)


def grid_xy(x0, y0, dx, nx, ny):
    return np.meshgrid(x0 + dx * np.arange(nx), y0 + dx * np.arange(ny))


def blend_edge(h, parent, x0, y0, dx, margin):
    """Fade to the coarser level along the border so nested levels meet without a step."""
    ny, nx = h.shape
    X, Y = grid_xy(x0, y0, dx, nx, ny)
    e = np.minimum(np.minimum(np.arange(nx)[None, :], np.arange(nx)[::-1][None, :]),
                   np.minimum(np.arange(ny)[:, None], np.arange(ny)[::-1][:, None])) * dx / margin
    w = np.clip(e, 0, 1); w = (w * w * (3 - 2 * w)).astype(np.float32)
    return h * w + parent * (1 - w), w


def level(name, parent, x0, y0, sx, sy, dx, steps, K, lo, hi, talus, snow_its, seed_amp):
    """A finer nested level: the parent's bedrock, new small couloirs and ledges, fresh snow, trees."""
    P = load(parent)
    nx, ny = int(sx / dx), int(sy / dx)
    L = Lattice(x0, y0, dx, nx, ny, int(dx * 10) + 3)
    L.h = S.sample(P["rock"], P["x0"], P["y0"], P["dx"], L.px, L.py, 3)
    ax, ay = L.px.astype(np.float64), L.py.astype(np.float64)
    st = steepness(L.h, L.px, L.py, ny, nx)
    amp = seed_amp * np.clip((st - 0.35) / 0.5, 0.05, 1)
    L.h += (amp * P["dx"] * N.fbm2_grid(ax, ay, P["dx"] * 3.2, 3, 0.6, 2.0, 22)).astype(np.float32)
    L.h += (0.5 * amp / seed_amp * P["dx"] * N.fbm2_grid(ax, ay, P["dx"] * 17.0, 2, 0.5, 2.0, 23)).astype(np.float32)
    pin_run(L.h, L.px, L.py)
    before = L.h.copy()
    dissect(L, steps, K, lo, hi)
    rem = np.maximum(before - L.h, 0)
    st = S.blur(steepness(L.h, L.px, L.py, ny, nx).reshape(ny, nx), 12.0 / dx).ravel()
    S.ledges(L.h.copy(), L.px, L.py, st, dx, L.h)
    pin_run(L.h, L.px, L.py)
    rock = L.grid(); rem = L.grid(rem)
    log(name, "dissected")
    rock, s = dress(rock, rem, x0, y0, dx, talus, snow_its=snow_its)
    log(name, "dressed")
    X, Y = grid_xy(x0, y0, dx, nx, ny)
    h, water, floor, ter = flats(X, Y, rock + s)
    pw = S.sample(P["h"], P["x0"], P["y0"], P["dx"], X, Y, 3)
    h, w = blend_edge(h, pw, x0, y0, dx, 60 * dx)
    q = h.ravel().copy(); pin_run(q, X.ravel(), Y.ravel()); h = q.reshape(h.shape)
    lw = SL.local_weight(X, Y).astype(np.float32)
    s = s * (1 - lw) + np.maximum(s, 2.0) * lw
    forest, path = vegetation(L, h, s, x0, y0, dx, floor, ter)
    log(name, "vegetation")
    save(name, h, rock=rock, snow=s, forest=forest, path=path, water=water, x0=x0, y0=y0, dx=dx)


PACK = os.path.join(C.ASSETS, "vista_height.npz")


def pack():
    """Everything the film needs, finest level first: heights as float32, masks as bytes."""
    out = {}
    lev = []
    for i, n in enumerate(("fine", "near", "mid", "far")):
        q = load(n)
        h = q["h"].astype(np.float32)
        lev.append((q["x0"], q["y0"], q["dx"]))
        gx, gy = S.slope(h, q["dx"])
        sl = np.degrees(np.arctan(np.hypot(gx, gy)))
        if n == "far":
            ny, nx = h.shape
            X, Y = grid_xy(q["x0"], q["y0"], q["dx"], nx, ny)
            line = -90.0 + 60.0 * N.fbm2_grid(X, Y, 1500.0, 3, 0.5, 2.0, 61)
            snow = 2.2 - 2.6 * np.clip((sl - 43) / 10.0, 0, 1)
            forest = np.clip((line - h) / 260.0, 0, 1) ** 0.8 * (1 - np.clip((sl - 39) / 11.0, 0, 1)) * (0.86 + 0.2 * N.fbm2_grid(X, Y, 400.0, 3, 0.6, 2.0, 64))
            x, y, z, s = spline(MAIN, TRUNKS[0]["z"], 60.0)
            d, m = S.curve_distance(X, Y, x, y, 900.0)
            forest *= np.clip((d - 380.0) / 60.0, 0, 1)
            path = h * 0; water = h * 0
        else:
            snow, forest, path, water = q["snow"], q["forest"], q["path"], q["water"]
        out["h%d" % i] = h
        out["snow%d" % i] = np.clip(snow * 40.0, 0, 255).astype(np.uint8)          # 0..6.4 m
        out["forest%d" % i] = np.clip(forest * 255.0, 0, 255).astype(np.uint8)
        out["path%d" % i] = np.clip(path * 255.0, 0, 255).astype(np.uint8)
        out["water%d" % i] = np.clip(water * 255.0, 0, 255).astype(np.uint8)
    out["levels"] = np.array(lev)
    np.savez(PACK, **out)
    log("packed", PACK, os.path.getsize(PACK) // 2 ** 20, "MB")


def near():
    """5 m cells over the main valley, the horn and the skier's mountain."""
    level("near", "mid", -7200.0, -2200.0, 15200.0, 12400.0, 5.0, 10, 0.26, 43.0, 70.0, 150, 60, 0.05)


def fine():
    """2 m cells around the run."""
    level("fine", "near", -1600.0, -760.0, 3200.0, 2800.0, 2.0, 8, 0.12, 44.0, 74.0, 120, 60, 0.05)


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    what = sys.argv[1:] or ["far", "mid", "near", "fine", "pack"]
    for w in what:
        {"far": far, "mid": mid, "near": near, "fine": fine, "pack": pack}[w]()


