"""Geometry tools for the gear: signed-distance modelling, meshing, lofts. Plain numpy + numba, no Blender."""
import math
import numpy as np
from numba import njit, prange

_F = dict(fastmath=True, cache=True)


# --- Signed distance primitives ---------------------------------------------------------------------

@njit(inline="always", **_F)
def smin(a, b, k):
    """Smooth minimum; k is the size of the blend."""
    h = k - abs(a - b)
    if h <= 0.0:
        return a if a < b else b
    return (a if a < b else b) - h * h * 0.25 / k


@njit(inline="always", **_F)
def smax(a, b, k):
    return -smin(-a, -b, k)


@njit(inline="always", **_F)
def sstep(a, b, x):
    t = (x - a) / (b - a)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


@njit(inline="always", **_F)
def capsule(px, py, pz, ax, ay, az, bx, by, bz, ra, rb):
    """Capsule with a linear change of radius. Returns distance and the position 0..1 along it."""
    ux, uy, uz = bx - ax, by - ay, bz - az
    qx, qy, qz = px - ax, py - ay, pz - az
    t = (qx * ux + qy * uy + qz * uz) / (ux * ux + uy * uy + uz * uz)
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    dx, dy, dz = qx - t * ux, qy - t * uy, qz - t * uz
    return math.sqrt(dx * dx + dy * dy + dz * dz) - (ra + (rb - ra) * t), t


@njit(inline="always", **_F)
def ellipsoid(px, py, pz, cx, cy, cz, rx, ry, rz):
    x, y, z = (px - cx) / rx, (py - cy) / ry, (pz - cz) / rz
    k0 = math.sqrt(x * x + y * y + z * z)
    x /= rx; y /= ry; z /= rz
    k1 = math.sqrt(x * x + y * y + z * z)
    if k1 < 1e-9:
        return -min(rx, ry, rz)
    return k0 * (k0 - 1.0) / k1


@njit(inline="always", **_F)
def rbox(x, y, z, hx, hy, hz, r):
    """Box with half sizes h and rounded edges r, centred on the origin."""
    qx, qy, qz = abs(x) - hx + r, abs(y) - hy + r, abs(z) - hz + r
    ox, oy, oz = max(qx, 0.0), max(qy, 0.0), max(qz, 0.0)
    return math.sqrt(ox * ox + oy * oy + oz * oz) + min(max(qx, qy, qz), 0.0) - r


@njit(inline="always", **_F)
def cyl(x, y, z, rad, h, r):
    """Upright cylinder (axis z), half height h, rounded edge r."""
    qx, qz = math.sqrt(x * x + y * y) - rad + r, abs(z) - h + r
    ox, oz = max(qx, 0.0), max(qz, 0.0)
    return math.sqrt(ox * ox + oz * oz) + min(max(qx, qz), 0.0) - r


# --- Surface nets -----------------------------------------------------------------------------------

@njit(cache=True)
def _nets(D, idx, V, F):
    nx, ny, nz = D.shape
    nv = 0
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                s = 0
                for a in range(2):
                    for b in range(2):
                        for c in range(2):
                            if D[i + a, j + b, k + c] < 0.0:
                                s += 1
                if s == 0 or s == 8:
                    continue
                x = y = z = 0.0; n = 0
                for a in range(2):
                    for b in range(2):
                        p, q = D[i, j + a, k + b], D[i + 1, j + a, k + b]
                        if (p < 0) != (q < 0):
                            t = p / (p - q); x += t; y += a; z += b; n += 1
                        p, q = D[i + a, j, k + b], D[i + a, j + 1, k + b]
                        if (p < 0) != (q < 0):
                            t = p / (p - q); x += a; y += t; z += b; n += 1
                        p, q = D[i + a, j + b, k], D[i + a, j + b, k + 1]
                        if (p < 0) != (q < 0):
                            t = p / (p - q); x += a; y += b; z += t; n += 1
                V[nv, 0] = i + x / n; V[nv, 1] = j + y / n; V[nv, 2] = k + z / n
                idx[i, j, k] = nv
                nv += 1
    nf = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                a = D[i, j, k] < 0
                if a != (D[i + 1, j, k] < 0):
                    q = (idx[i, j - 1, k - 1], idx[i, j, k - 1], idx[i, j, k], idx[i, j - 1, k])
                    for m in range(4):
                        F[nf, m] = q[m] if a else q[3 - m]
                    nf += 1
                if a != (D[i, j + 1, k] < 0):
                    q = (idx[i - 1, j, k - 1], idx[i - 1, j, k], idx[i, j, k], idx[i, j, k - 1])
                    for m in range(4):
                        F[nf, m] = q[m] if a else q[3 - m]
                    nf += 1
                if a != (D[i, j, k + 1] < 0):
                    q = (idx[i - 1, j - 1, k], idx[i, j - 1, k], idx[i, j, k], idx[i - 1, j, k])
                    for m in range(4):
                        F[nf, m] = q[m] if a else q[3 - m]
                    nf += 1
    return nv, nf


def nets(fun, lo, hi, h, project=3):
    """Mesh the zero set of fun(points (n, 3)) -> (n,) inside the box. Quads, projected onto the true surface."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    g = [lo[a] + h * np.arange(n[a]) for a in range(3)]
    P = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    D = fun(P).reshape(tuple(n))
    s = D < 0
    m = 0
    for ax in range(3):
        m += np.count_nonzero(np.diff(s, axis=ax))
    idx = np.full(tuple(n - 1), -1, np.int32)
    V = np.empty((m * 2 + 16, 3)); F = np.empty((m + 16, 4), np.int32)
    nv, nf = _nets(D, idx, V, F)
    V = V[:nv] * h + lo; F = F[:nf].copy()
    for _ in range(project):
        d = fun(V); g = grad(fun, V, 0.35 * h)
        l2 = np.maximum((g * g).sum(1), 0.2)
        st = np.clip(-d / l2, -0.5 * h, 0.5 * h)
        V = V + g * st[:, None]
    return V, F


def grad(fun, V, e):
    g = np.empty_like(V)
    for a in range(3):
        q = np.zeros(3); q[a] = e
        g[:, a] = (fun(V + q) - fun(V - q)) / (2 * e)
    return g


def nrm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


# --- Mesh helpers -----------------------------------------------------------------------------------

def tris(F, mat=None):
    """Quads to triangles without the empty ones; with `mat` (one value per quad) returns the values per triangle instead."""
    F = np.asarray(F, np.int32)
    if F.shape[1] == 3:
        return F if mat is None else np.asarray(mat, np.int32)
    t = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    return t[ok] if mat is None else np.concatenate([mat, mat]).astype(np.int32)[ok]


def vnormals(V, F):
    F = tris(F)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    N = np.zeros_like(V)
    for k in range(3):
        for ax in range(3):
            N[:, ax] += np.bincount(F[:, k], n[:, ax], len(V))
    return nrm(N)


def grid(nu, nv, close_v=False):
    """Quads of a grid stored as [u * nv + v], optionally closed in v."""
    v = np.arange(nv if close_v else nv - 1)
    i = np.arange(nu - 1)[:, None] * nv
    a, b = i + v, i + (v + 1) % nv
    return np.stack([a, a + nv, b + nv, b], -1).reshape(-1, 4).astype(np.int32)


def smooth(V, F, it=1, lam=0.5):
    """Plain Laplacian smoothing."""
    F = np.asarray(F)
    k = F.shape[1]
    e = np.concatenate([F[:, [i, (i + 1) % k]] for i in range(k)])
    e = np.unique(np.sort(e, 1), axis=0)
    cnt = np.bincount(e.ravel(), minlength=len(V)).astype(float)
    for _ in range(it):
        S = np.zeros_like(V)
        for ax in range(3):
            S[:, ax] = np.bincount(e[:, 0], V[e[:, 1], ax], len(V)) + np.bincount(e[:, 1], V[e[:, 0], ax], len(V))
        V = V + lam * (S / np.maximum(cnt, 1)[:, None] - V)
    return V


class Mesh:
    """Triangles with per-vertex attributes and a material slot per face."""

    def __init__(self, V, F, mat=0, **attr):
        self.V = np.asarray(V, float)
        self.F = tris(F)
        self.mat = np.full(len(self.F), mat, np.int32) if np.isscalar(mat) else tris(F, mat)      # one per face of F
        assert len(self.mat) == len(self.F)
        self.attr = {k: (np.full(len(self.V), float(v)) if np.isscalar(v) else np.asarray(v, float)) for k, v in attr.items()}

    def move(self, R=None, t=(0, 0, 0)):
        if R is not None:
            self.V = self.V @ np.asarray(R, float).T
        self.V = self.V + np.asarray(t, float)
        return self

    def mirror(self):
        """Mirror in X (the other hand or foot)."""
        return Mesh(self.V * np.array([-1.0, 1, 1]), self.F[:, ::-1], self.mat.copy(), **{k: v.copy() for k, v in self.attr.items()})


def join(parts):
    keys = sorted({k for p in parts for k in p.attr})
    off = np.cumsum([0] + [len(p.V) for p in parts[:-1]])
    out = Mesh(np.concatenate([p.V for p in parts]), np.concatenate([p.F + o for p, o in zip(parts, off)]),
               np.concatenate([p.mat for p in parts]))
    for k in keys:
        dim = next(p.attr[k].shape[1:] for p in parts if k in p.attr)
        out.attr[k] = np.concatenate([p.attr.get(k, np.zeros((len(p.V),) + dim)) for p in parts])
    return out


def catmull(P, n, closed=False):
    """Smooth curve through the points P, resampled to n points evenly by arc length."""
    P = np.asarray(P, float)
    m = len(P)
    if closed:
        Q = np.concatenate([P[-1:], P, P[:2]])
        seg = m
    else:
        Q = np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
        seg = m - 1
    u = np.linspace(0, seg, seg * 40 + 1)
    i = np.minimum(u.astype(int), seg - 1); f = (u - i)[:, None]
    a, b, c, d = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
    C = b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C[:, :3], axis=0), axis=1))])
    t = np.linspace(0, s[-1], n + 1)[:-1] if closed else np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, C[:, k]) for k in range(C.shape[1])], 1)


def frames(P, up=(0, 0, 1), closed=False):
    """Tangent, side and normal along a path, normal kept close to `up` (a vector or one per point)."""
    T = np.gradient(P, axis=0)
    if closed:
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    T = nrm(T)
    U = np.broadcast_to(np.asarray(up, float), P.shape)
    N = nrm(U - (U * T).sum(1, keepdims=True) * T)
    return T, np.cross(T, N), N


def sweep(P, section, up=(0, 0, 1), closed=False, scale=None, cap=True, mat=0, **attr):
    """Sweep a closed cross-section (m, 2) (side, normal) along a path."""
    P = np.asarray(P, float); S = np.asarray(section, float)
    T, B, N = frames(P, up, closed)
    sc = np.ones(len(P)) if scale is None else np.asarray(scale, float)
    V = P[:, None] + (B[:, None] * S[None, :, :1] + N[:, None] * S[None, :, 1:]) * sc[:, None, None]
    n, m = len(P), len(S)
    F = grid(n, m, True)
    if closed:
        a = (n - 1) * m + np.arange(m); b = (n - 1) * m + (np.arange(m) + 1) % m
        F = np.concatenate([F, np.stack([a, np.arange(m), (np.arange(m) + 1) % m, b], 1)])
    V = V.reshape(-1, 3)
    if cap and not closed:
        c0, c1 = len(V), len(V) + 1
        V = np.concatenate([V, P[:1], P[-1:]])
        r = np.arange(m); q = (r + 1) % m
        F = np.concatenate([tris(F), np.stack([np.full(m, c0), r, q], 1), np.stack([np.full(m, c1), (n - 1) * m + q, (n - 1) * m + r], 1)])
    out = Mesh(V, F, mat, **attr)
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    k = np.repeat(along, m)
    out.attr["along"] = np.concatenate([k, [0, along[-1]]]) if (cap and not closed) else k
    return out


def circle(r, n=16):
    a = np.arange(n) * 2 * np.pi / n
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def rrect(w, h, r, n=4):
    """Rounded rectangle section, width w (side) and height h (normal)."""
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for k in range(n):
            a = math.radians(a0 + 90 * k / (n - 1))
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts)


def lathe(prof, n=64, mat=0, shape=None, **attr):
    """Turn a profile [(radius, z), ...] round the Z axis. shape(theta, z) -> factor on the radius."""
    prof = np.asarray(prof, float)
    a = np.arange(n) * 2 * np.pi / n
    R = np.repeat(prof[:, :1], n, 1)
    if shape is not None:
        R = R * shape(a[None], prof[:, 1:2])
    V = np.stack([R * np.cos(a), R * np.sin(a), np.repeat(prof[:, 1:2], n, 1)], -1).reshape(-1, 3)
    F = grid(len(prof), n, True)[:, ::-1]       # profile runs upwards: faces point out
    return Mesh(V, F, mat, **attr)


def bspline_up(n, k, closed=False):
    """Matrix that turns n uniform cubic B-spline control values into (n - 1) * k + 1 (open) or n * k (closed) samples."""
    m = n * k if closed else (n - 1) * k + 1
    A = np.zeros((m, n))
    for r in range(m):
        i, f = divmod(r, k); f /= k
        w = ((1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f * f + 4) / 6, (-3 * f ** 3 + 3 * f * f + 3 * f + 1) / 6, f ** 3 / 6)
        for q, j in zip(w, (i - 1, i, i + 1, i + 2)):
            if closed:
                A[r, j % n] += q
            elif j < 0:                         # reflect: keeps the end points in place
                A[r, 0] += 2 * q; A[r, 1] -= q
            elif j > n - 1:
                e = j - (n - 1)
                A[r, n - 1] += 2 * q; A[r, n - 1 - e] -= q
            else:
                A[r, j] += q
    return A
