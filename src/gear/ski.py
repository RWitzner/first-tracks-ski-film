"""Freeride ski, 186 cm, 139-115-129 mm. Metres, ski frame (origin on the base under the boot centre, Y = tip, Z = up).
Material slots: 0 topsheet, 1 sidewall, 2 steel edge, 3 base.
`z` of a vertex is its height above the local base line; soft.ski_bend() adds rocker, camber and load."""
import numpy as np
from gear.geo import grid, join, Mesh
from gear.body import nrm

TIP, TAIL = 1.01, -0.85
TOP, SIDE, EDGE, BASE = range(4)


def _smooth(y, f, w):
    k = np.linspace(-1, 1, 9); g = np.exp(-3 * k * k); g /= g.sum()
    return sum(f(y + w * a) * b for a, b in zip(k, g))


def width(y):
    """Full width in m."""
    def f(y):
        y0 = -0.06
        w = np.where(y > y0, 115 + 24 * ((y - y0) / (0.835 - y0)) ** 2, 115 + 14 * ((y0 - y) / (y0 + 0.725)) ** 2)
        a = np.clip((y - 0.835) / (TIP - 0.835), 0, 1); b = np.clip((-0.725 - y) / (-0.725 - TAIL), 0, 1)
        w = np.where(y > 0.835, 139 * np.maximum(1 - a ** 2.15, 0) ** (1 / 1.75), w)
        return np.where(y < -0.725, 129 * np.maximum(1 - b ** 2.8, 0) ** (1 / 2.3), w)
    return np.where((y > 0.95) | (y < -0.80), f(y), _smooth(y, f, 0.02)) / 1000


def thick(y):
    f = lambda y: np.interp(y, [-.85, -.62, -.32, -.12, .16, .36, .62, .86, 1.01], [3.2, 6.0, 10.6, 12.6, 12.6, 10.4, 6.2, 3.4, 2.6])
    return _smooth(y, f, 0.06) / 1000


def outline(n=460):
    """Right-hand outline from tail to tip, evenly spaced along the edge (closer at the ends), and its outward normal."""
    y = np.concatenate([TAIL + 0.02 * np.linspace(0, 1, 200, endpoint=False) ** 2.2, np.linspace(TAIL + 0.02, TIP - 0.02, 4000), TIP - 0.02 * np.linspace(1, 0, 201)[1:] ** 2.2])
    x = width(y) / 2; x[0] = x[-1] = 0.0
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    d = 1 + 2.2 * np.exp(-((s - 0) / .07) ** 2) + 2.2 * np.exp(-((s - s[-1]) / .09) ** 2)
    q = np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(s))])
    t = np.interp(np.linspace(0, q[-1], n), q, s)
    P = np.stack([np.interp(t, s, x), np.interp(t, s, y)], 1)
    T = nrm(np.gradient(P, axis=0)); N = np.stack([T[:, 1], -T[:, 0]], 1)
    N[0], N[-1] = (0, -1), (0, 1)
    return P, N


def _inset(P, N, d):
    """Outline moved inwards by d (m); never across the middle."""
    Q = P - N * np.minimum(d, 0.45 * np.maximum(P[:, 0], 0.0))[:, None] * np.array([1, 0]) - N * d * np.array([0, 1])
    Q[:, 0] = np.maximum(Q[:, 0], 0.0)
    return Q


def build(n=460, nx=29):
    P, N = outline(n)
    T = thick(P[:, 1])
    parts = []

    def strip(prof, mat):
        """Side strip on both sides from (inset mm, height above base or below top) pairs."""
        cols = []
        for d, z, top in prof:
            Q = _inset(P, N, d / 1000); cols.append(np.stack([Q[:, 0], Q[:, 1], (T if top else 0 * T) + z / 1000], 1))
        G = np.stack(cols, 1); m = len(prof)
        F = grid(n, m)
        for sg in (1, -1):
            V = G.reshape(-1, 3) * np.array([sg, 1, 1])
            parts.append(Mesh(V, F[:, ::-1] if sg > 0 else F, mat, rim=np.tile(np.linspace(0, 1, m), n)))
    strip([(2.3, 0, 0), (0.25, 0, 0), (0.0, 0.25, 0), (0.0, 2.0, 0), (0.25, 2.2, 0)], EDGE)
    strip([(0.35, 2.2, 0), (0.55, 2.5, 0), (1.9, -1.9, 1), (2.2, -1.5, 1)], SIDE)
    # topsheet: rolled edge, flat rail, a soft step up to the middle
    Q = _inset(P, N, 0.0045)
    t = np.linspace(-1, 1, nx); t = np.sign(t) * (1 - (1 - np.abs(t)) ** 1.15)
    X = Q[:, :1] * t[None]; Y = np.repeat(Q[:, 1:2], nx, 1)
    w = np.maximum(P[:, :1], 1e-4); r = np.abs(X) / w
    crown = 0.0011 * np.clip((0.80 - r) / 0.10, 0, 1) ** 2 * (3 - 2 * np.clip((0.80 - r) / 0.10, 0, 1)) * np.clip((0.93 - Y) / .12, 0, 1) * np.clip((Y + .78) / .12, 0, 1)
    inner = np.stack([X, Y, T[:, None] + crown], 2)
    rolls = []
    for d, z in ((2.3, -1.5), (2.7, -0.75), (3.5, -0.18)):
        q = _inset(P, N, d / 1000); rolls.append(np.stack([q[:, 0], q[:, 1], T + z / 1000], 1))
    R = np.stack(rolls, 1); Lf = R * np.array([-1, 1, 1])
    G = np.concatenate([Lf, inner, R[:, ::-1]], 1); m = G.shape[1]
    V = G.reshape(-1, 3)
    parts.append(Mesh(V, grid(n, m)[:, ::-1], TOP))
    q = _inset(P, N, 0.0023); t = np.linspace(-1, 1, 7)
    V = np.stack([q[:, :1] * t[None], np.repeat(q[:, 1:2], 7, 1), np.zeros((n, 7))], 2).reshape(-1, 3)
    parts.append(Mesh(V, grid(n, 7), BASE))
    out = join(parts)
    # faces must look outwards: check each strip against the body's middle
    c = out.V[out.F].mean(1); nn = np.cross(out.V[out.F[:, 1]] - out.V[out.F[:, 0]], out.V[out.F[:, 2]] - out.V[out.F[:, 0]])
    o = c - np.stack([0 * c[:, 0], np.clip(c[:, 1], TAIL + .05, TIP - .05), 0.5 * thick(c[:, 1])], 1)
    bad = (nn * o).sum(1) < 0
    out.F[bad] = out.F[bad][:, ::-1]
    return out


def terrain(x, y, seed):
    """The mountain on the topsheet: height in contour steps and its slope (steps per mm), for lines of even thickness.
    x, y in m on the ski."""
    from shared import noise as N
    def h(x, y):
        p = np.stack([x * 1000 + seed * 311.0, y * 1000 + seed * 97.0, 0 * x], 1)
        a = N.fbm3_points(p, 210.0, 3, 0.42, 2.1, 90 + seed)
        ridge = 1.0 - np.abs(N.fbm3_points(p + 1000, 420.0, 2, 0.45, 2.0, 95 + seed)) * 2.0
        return 5.2 * a + 3.8 * ridge + 2.6 * np.exp(-((y - .62) / .26) ** 2) + 1.8 * np.exp(-((y + .55) / .2) ** 2)
    e = 0.0015
    g = np.hypot(h(x + e, y) - h(x - e, y), h(x, y + e) - h(x, y - e)) / (2 * e * 1000)
    return h(x, y), g
