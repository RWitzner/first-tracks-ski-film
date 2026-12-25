"""Snow dust in air: an incompressible gas on a staggered grid that moves with the skier, coupled both ways with
Lagrangian particles (mist, grains, chunks) through drag. Dense powder drags the air along, the air makes it billow.

Grid coordinates: cell (i, j, k) covers [i, i+1] x [j, j+1] x [k, k+1] in units of h, relative to the window's corner.
U lives on x faces, V on y faces, W on z faces. All kernels are deterministic for any number of threads.
"""
import math
import numpy as np
from numba import njit, prange
from shared import noise as N

_F = dict(fastmath=True, cache=True)
_P = dict(parallel=True, fastmath=True, cache=True)
RHO_A = 1.03            # kg/m3 at 2250 m and -12 C
NU = 1.6e-5

# particle columns
X, Y, Z, VX, VY, VZ, MASS, RAD, TAU, AGE, SIZE, DX, DY, DZ, GND, AUX = range(16)
NCOL = 16
MIST, GRAIN, CRUMB, CHUNK = 0, 1, 2, 3


@njit(inline="always", **_F)
def tri(a, x, y, z):
    nx, ny, nz = a.shape
    x = min(max(x, 0.0), nx - 1.001); y = min(max(y, 0.0), ny - 1.001); z = min(max(z, 0.0), nz - 1.001)
    i = int(x); j = int(y); k = int(z)
    fx = x - i; fy = y - j; fz = z - k
    a00 = a[i, j, k] + fz * (a[i, j, k + 1] - a[i, j, k])
    a01 = a[i, j + 1, k] + fz * (a[i, j + 1, k + 1] - a[i, j + 1, k])
    a10 = a[i + 1, j, k] + fz * (a[i + 1, j, k + 1] - a[i + 1, j, k])
    a11 = a[i + 1, j + 1, k] + fz * (a[i + 1, j + 1, k + 1] - a[i + 1, j + 1, k])
    b0 = a00 + fy * (a01 - a00); b1 = a10 + fy * (a11 - a10)
    return b0 + fx * (b1 - b0)


@njit(inline="always", **_F)
def vel(U, V, W, x, y, z):
    return tri(U, x, y - 0.5, z - 0.5), tri(V, x - 0.5, y, z - 0.5), tri(W, x - 0.5, y - 0.5, z)


@njit(**_P)
def shift(a, di, dj, dk, fill):
    """The window moves by (di, dj, dk) cells: old index = new index + d."""
    nx, ny, nz = a.shape
    o = np.empty_like(a)
    for i in prange(nx):
        ii = i + di
        for j in range(ny):
            jj = j + dj
            if ii < 0 or ii >= nx or jj < 0 or jj >= ny:
                for k in range(nz):
                    o[i, j, k] = fill
                continue
            for k in range(nz):
                kk = k + dk
                o[i, j, k] = a[ii, jj, kk] if 0 <= kk < nz else fill
    return o


@njit(**_P)
def _adv1(A, U, V, W, ox, oy, oz, c, out, lo, hi, D):
    nx, ny, nz = A.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                x = i + ox; y = j + oy; z = k + oz
                u, v, w = vel(U, V, W, x, y, z)
                if abs(u) + abs(v) + abs(w) < 1e-3:
                    q = A[i, j, k]
                    out[i, j, k] = q; lo[i, j, k] = q; hi[i, j, k] = q
                    D[i, j, k, 0] = 0.0; D[i, j, k, 1] = 0.0; D[i, j, k, 2] = 0.0
                    continue
                u, v, w = vel(U, V, W, x - 0.5 * c * u, y - 0.5 * c * v, z - 0.5 * c * w)
                dx = c * u; dy = c * v; dz = c * w
                D[i, j, k, 0] = dx; D[i, j, k, 1] = dy; D[i, j, k, 2] = dz
                x = min(max(x - dx - ox, 0.0), nx - 1.001); y = min(max(y - dy - oy, 0.0), ny - 1.001); z = min(max(z - dz - oz, 0.0), nz - 1.001)
                a = int(x); b = int(y); e = int(z)
                fx = x - a; fy = y - b; fz = z - e
                q0 = A[a, b, e]; q1 = A[a, b, e + 1]; q2 = A[a, b + 1, e]; q3 = A[a, b + 1, e + 1]
                q4 = A[a + 1, b, e]; q5 = A[a + 1, b, e + 1]; q6 = A[a + 1, b + 1, e]; q7 = A[a + 1, b + 1, e + 1]
                r0 = q0 + fz * (q1 - q0); r1 = q2 + fz * (q3 - q2); r2 = q4 + fz * (q5 - q4); r3 = q6 + fz * (q7 - q6)
                s0 = r0 + fy * (r1 - r0); s1 = r2 + fy * (r3 - r2)
                out[i, j, k] = s0 + fx * (s1 - s0)
                lo[i, j, k] = min(q0, q1, q2, q3, q4, q5, q6, q7); hi[i, j, k] = max(q0, q1, q2, q3, q4, q5, q6, q7)


@njit(**_P)
def _adv2(A, F1, lo, hi, D, out):
    """MacCormack correction, clamped to the source stencil."""
    nx, ny, nz = A.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                f = F1[i, j, k]
                dx = D[i, j, k, 0]; dy = D[i, j, k, 1]; dz = D[i, j, k, 2]
                if dx == 0.0 and dy == 0.0 and dz == 0.0:
                    out[i, j, k] = f
                    continue
                b = tri(F1, i + dx, j + dy, k + dz)
                r = f + 0.5 * (A[i, j, k] - b)
                out[i, j, k] = min(max(r, lo[i, j, k]), hi[i, j, k])


# --- pressure -------------------------------------------------------------------------------------------

@njit(**_P)
def _diag(wx, wy, wz, solid, d):
    nx, ny, nz = solid.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                s = wx[i, j, k] + wx[i + 1, j, k] + wy[i, j, k] + wy[i, j + 1, k] + wz[i, j, k] + wz[i, j, k + 1]
                d[i, j, k] = 1.0 / s if (solid[i, j, k] == 0 and s > 1e-6) else 0.0


@njit(**_P)
def _smooth(p, b, wx, wy, wz, d, sweeps):
    """Red-black Gauss-Seidel; p has one ghost layer (zero = open air)."""
    nx, ny, nz = d.shape
    for s in range(2 * sweeps):
        c = s & 1
        for i in prange(nx):
            for j in range(ny):
                for k in range((i + j + c) & 1, nz, 2):
                    q = d[i, j, k]
                    if q != 0.0:
                        p[i + 1, j + 1, k + 1] = q * (wx[i, j, k] * p[i, j + 1, k + 1] + wx[i + 1, j, k] * p[i + 2, j + 1, k + 1]
                                                      + wy[i, j, k] * p[i + 1, j, k + 1] + wy[i, j + 1, k] * p[i + 1, j + 2, k + 1]
                                                      + wz[i, j, k] * p[i + 1, j + 1, k] + wz[i, j, k + 1] * p[i + 1, j + 1, k + 2] - b[i, j, k])


@njit(**_P)
def _restrict(p, b, wx, wy, wz, d, bc):
    """Coarse right-hand side = 4 x mean residual."""
    nx, ny, nz = bc.shape
    for I in prange(nx):
        for J in range(ny):
            for K in range(nz):
                s = 0.0
                for i in (2 * I, 2 * I + 1):
                    for j in (2 * J, 2 * J + 1):
                        for k in (2 * K, 2 * K + 1):
                            if d[i, j, k] != 0.0:
                                c = p[i + 1, j + 1, k + 1]
                                s += b[i, j, k] - (wx[i, j, k] * (p[i, j + 1, k + 1] - c) + wx[i + 1, j, k] * (p[i + 2, j + 1, k + 1] - c)
                                                   + wy[i, j, k] * (p[i + 1, j, k + 1] - c) + wy[i, j + 1, k] * (p[i + 1, j + 2, k + 1] - c)
                                                   + wz[i, j, k] * (p[i + 1, j + 1, k] - c) + wz[i, j, k + 1] * (p[i + 1, j + 1, k + 2] - c))
                bc[I, J, K] = 0.5 * s


@njit(**_P)
def _prolong(pc, p, d):
    nx, ny, nz = d.shape
    for i in prange(nx):
        I = (i >> 1) + 1; I2 = I + (1 if (i & 1) else -1)
        for j in range(ny):
            J = (j >> 1) + 1; J2 = J + (1 if (j & 1) else -1)
            for k in range(nz):
                if d[i, j, k] != 0.0:
                    K = (k >> 1) + 1; K2 = K + (1 if (k & 1) else -1)
                    p[i + 1, j + 1, k + 1] += (27.0 * pc[I, J, K] + 9.0 * (pc[I2, J, K] + pc[I, J2, K] + pc[I, J, K2])
                                               + 3.0 * (pc[I2, J2, K] + pc[I2, J, K2] + pc[I, J2, K2]) + pc[I2, J2, K2]) / 64.0


@njit(**_P)
def _coarsen(wx, wy, wz, solid, cx, cy, cz, cs):
    nx, ny, nz = cs.shape
    for I in prange(nx + 1):
        for J in range(ny + 1):
            for K in range(nz + 1):
                i = 2 * I; j = 2 * J; k = 2 * K
                if J < ny and K < nz:
                    cx[I, J, K] = 0.25 * (wx[i, j, k] + wx[i, j + 1, k] + wx[i, j, k + 1] + wx[i, j + 1, k + 1])
                if I < nx and K < nz:
                    cy[I, J, K] = 0.25 * (wy[i, j, k] + wy[i + 1, j, k] + wy[i, j, k + 1] + wy[i + 1, j, k + 1])
                if I < nx and J < ny:
                    cz[I, J, K] = 0.25 * (wz[i, j, k] + wz[i + 1, j, k] + wz[i, j + 1, k] + wz[i + 1, j + 1, k])
                if I < nx and J < ny and K < nz:
                    n = 0
                    for a in (0, 1):
                        for b in (0, 1):
                            for c in (0, 1):
                                n += 1 if solid[i + a, j + b, k + c] else 0
                    cs[I, J, K] = 1 if n == 8 else 0


class Pressure:
    def __init__(self, shape):
        self.lv = []
        n = tuple(shape)
        while True:
            nx, ny, nz = n
            f = np.float32
            self.lv.append(dict(n=n, p=np.zeros((nx + 2, ny + 2, nz + 2), f), b=np.zeros(n, f), wx=np.ones((nx + 1, ny, nz), f), wy=np.ones((nx, ny + 1, nz), f),
                                wz=np.ones((nx, ny, nz + 1), f), d=np.zeros(n, f), s=np.zeros(n, np.uint8)))
            if min(n) <= 4 or any(q % 2 for q in n):
                break
            n = tuple(q // 2 for q in n)

    def setup(self):
        L = self.lv
        for a, b in zip(L[:-1], L[1:]):
            _coarsen(a["wx"], a["wy"], a["wz"], a["s"], b["wx"], b["wy"], b["wz"], b["s"])
        for a in L:
            _diag(a["wx"], a["wy"], a["wz"], a["s"], a["d"])

    def cycle(self, l=0, pre=2, post=2):
        a = self.lv[l]
        w = (a["wx"], a["wy"], a["wz"], a["d"])
        if l == len(self.lv) - 1:
            _smooth(a["p"], a["b"], *w, 24)
            return
        _smooth(a["p"], a["b"], *w, pre)
        c = self.lv[l + 1]
        _restrict(a["p"], a["b"], *w, c["b"])
        c["p"][:] = 0
        self.cycle(l + 1, pre, post)
        _prolong(c["p"], a["p"], a["d"])
        _smooth(a["p"], a["b"], *w, post)


@njit(**_P)
def _faces(solid, Ax, Ay, Az, wx, wy, wz):
    """Face openness for the pressure solve: closed against solids, stiffer where the air is loaded with snow."""
    nx, ny, nz = solid.shape
    for i in prange(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                if j < ny and k < nz:
                    s = (i > 0 and solid[i - 1, j, k]) or (i < nx and solid[i, j, k])
                    wx[i, j, k] = 0.0 if s else RHO_A / (RHO_A + Ax[i, j, k])
                if i < nx and k < nz:
                    s = (j > 0 and solid[i, j - 1, k]) or (j < ny and solid[i, j, k])
                    wy[i, j, k] = 0.0 if s else RHO_A / (RHO_A + Ay[i, j, k])
                if i < nx and j < ny:
                    s = (k > 0 and solid[i, j, k - 1]) or (k < nz and solid[i, j, k])
                    wz[i, j, k] = 0.0 if s else RHO_A / (RHO_A + Az[i, j, k])


@njit(**_P)
def _div(U, V, W, solid, b):
    nx, ny, nz = solid.shape
    m = np.zeros(nx)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if solid[i, j, k]:
                    b[i, j, k] = 0.0
                else:
                    q = U[i + 1, j, k] - U[i, j, k] + V[i, j + 1, k] - V[i, j, k] + W[i, j, k + 1] - W[i, j, k]
                    b[i, j, k] = q; m[i] += abs(q)
    return m.sum()


@njit(**_P)
def _grad(U, V, W, p, wx, wy, wz):
    nx, ny, nz = p.shape[0] - 2, p.shape[1] - 2, p.shape[2] - 2
    for i in prange(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                if j < ny and k < nz:
                    U[i, j, k] -= wx[i, j, k] * (p[i + 1, j + 1, k + 1] - p[i, j + 1, k + 1])
                if i < nx and k < nz:
                    V[i, j, k] -= wy[i, j, k] * (p[i + 1, j + 1, k + 1] - p[i + 1, j, k + 1])
                if i < nx and j < ny:
                    W[i, j, k] -= wz[i, j, k] * (p[i + 1, j + 1, k + 1] - p[i + 1, j + 1, k])


# --- solids ---------------------------------------------------------------------------------------------

@njit(**_P)
def solids(solid, hm, hx0, hy0, hres, gx, gy, gz, h, caps, wind):
    """Mark cells below the snow surface (1) and inside the skier (2). hm: surface height in the tilted frame."""
    nx, ny, nz = solid.shape
    nc = len(caps)
    for i in prange(nx):
        x = gx + (i + 0.5) * h
        for j in range(ny):
            y = gy + (j + 0.5) * h
            g = _hm(hm, hx0, hy0, hres, x, y)
            for k in range(nz):
                z = gz + (k + 0.5) * h
                s = 1 if z < g else 0
                if s == 0:
                    for c in range(nc):
                        d, _ = _cap(caps, c, x, y, z)
                        if d < 0.0:
                            s = 2
                            break
                solid[i, j, k] = s


@njit(inline="always", **_F)
def _hm(hm, x0, y0, res, x, y):
    u = (x - x0) / res; v = (y - y0) / res
    u = min(max(u, 0.0), hm.shape[0] - 1.001); v = min(max(v, 0.0), hm.shape[1] - 1.001)
    i = int(u); j = int(v); fu = u - i; fv = v - j
    return (hm[i, j] * (1 - fu) + hm[i + 1, j] * fu) * (1 - fv) + (hm[i, j + 1] * (1 - fu) + hm[i + 1, j + 1] * fu) * fv


@njit(inline="always", **_F)
def _cap(caps, c, x, y, z):
    """Signed distance to capsule c and the parameter along its axis. Row: a(3) b(3) r va(3) vb(3)."""
    ax, ay, az, bx, by, bz, r = caps[c, 0], caps[c, 1], caps[c, 2], caps[c, 3], caps[c, 4], caps[c, 5], caps[c, 6]
    ux, uy, uz = bx - ax, by - ay, bz - az
    q = ux * ux + uy * uy + uz * uz + 1e-9
    s = ((x - ax) * ux + (y - ay) * uy + (z - az) * uz) / q
    s = min(max(s, 0.0), 1.0)
    dx = x - ax - s * ux; dy = y - ay - s * uy; dz = z - az - s * uz
    return math.sqrt(dx * dx + dy * dy + dz * dz) - r, s


@njit(**_P)
def bodies(U, V, W, solid, gx, gy, gz, h, caps, drag):
    """Faces that touch the skier take his velocity; faces at the snow lose their normal velocity and some slip."""
    nx, ny, nz = solid.shape
    for i in prange(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                for ax in range(3):
                    if ax == 0:
                        if j >= ny or k >= nz:
                            continue
                        a = solid[i - 1, j, k] if i > 0 else 0; b = solid[i, j, k] if i < nx else 0
                    elif ax == 1:
                        if i >= nx or k >= nz:
                            continue
                        a = solid[i, j - 1, k] if j > 0 else 0; b = solid[i, j, k] if j < ny else 0
                    else:
                        if i >= nx or j >= ny:
                            continue
                        a = solid[i, j, k - 1] if k > 0 else 0; b = solid[i, j, k] if k < nz else 0
                    if a == 2 or b == 2:
                        x = gx + (i + (0.0 if ax == 0 else 0.5)) * h; y = gy + (j + (0.0 if ax == 1 else 0.5)) * h; z = gz + (k + (0.0 if ax == 2 else 0.5)) * h
                        best = 1e9; q = 0.0
                        for c in range(len(caps)):
                            d, s = _cap(caps, c, x, y, z)
                            if d < best:
                                best = d; q = caps[c, 7 + ax] * (1 - s) + caps[c, 10 + ax] * s
                        if ax == 0:
                            U[i, j, k] = q
                        elif ax == 1:
                            V[i, j, k] = q
                        else:
                            W[i, j, k] = q
                    elif a == 1 or b == 1:
                        if ax == 0:
                            U[i, j, k] = 0.0
                        elif ax == 1:
                            V[i, j, k] = 0.0
                        else:
                            W[i, j, k] = 0.0
                    elif ax < 2 and k > 0:
                        # first air cell above the snow: rough surface
                        if ax == 0 and ((i < nx and solid[i, j, k - 1] == 1) or (i > 0 and solid[i - 1, j, k - 1] == 1)):
                            U[i, j, k] *= drag
                        elif ax == 1 and ((j < ny and solid[i, j, k - 1] == 1) or (j > 0 and solid[i, j - 1, k - 1] == 1)):
                            V[i, j, k] *= drag


@njit(**_P)
def sponge(U, V, W, wx, wy, wz, n):
    """Relax towards the ambient wind near the open edges of the window."""
    nx, ny, nz = U.shape[0] - 1, U.shape[1], U.shape[2]
    for i in prange(nx + 1):
        for j in range(ny + 1):
            e = min(i, nx - i, j, ny - j)
            for k in range(nz + 1):
                m = min(e, nz - k)
                if m < n:
                    a = 0.25 * (1.0 - m / n)
                    if j < ny and k < nz:
                        U[i, j, k] += a * (wx - U[i, j, k])
                    if i < nx and k < nz:
                        V[i, j, k] += a * (wy - V[i, j, k])
                    if i < nx and j < ny:
                        W[i, j, k] += a * (wz - W[i, j, k])


@njit(**_P)
def coarse(U, V, W, C):
    """Cell-averaged velocity on blocks of 4 cells."""
    nx, ny, nz, _ = C.shape
    for I in prange(nx):
        for J in range(ny):
            for K in range(nz):
                a = b = c = 0.0
                for i in range(4 * I, 4 * I + 4):
                    for j in range(4 * J, 4 * J + 4):
                        for k in range(4 * K, 4 * K + 4):
                            a += U[i, j, k] + U[i + 1, j, k]; b += V[i, j, k] + V[i, j + 1, k]; c += W[i, j, k] + W[i, j, k + 1]
                C[I, J, K, 0] = a / 128.0; C[I, J, K, 1] = b / 128.0; C[I, J, K, 2] = c / 128.0


@njit(inline="always", **_F)
def _tri3(C, x, y, z):
    nx, ny, nz, _ = C.shape
    x = min(max(x, 0.0), nx - 1.001); y = min(max(y, 0.0), ny - 1.001); z = min(max(z, 0.0), nz - 1.001)
    i = int(x); j = int(y); k = int(z)
    fx = x - i; fy = y - j; fz = z - k
    a = b = c = 0.0
    for p in range(2):
        wp = fx if p else 1 - fx
        for q in range(2):
            wq = wp * (fy if q else 1 - fy)
            for r in range(2):
                w = wq * (fz if r else 1 - fz)
                a += w * C[i + p, j + q, k + r, 0]; b += w * C[i + p, j + q, k + r, 1]; c += w * C[i + p, j + q, k + r, 2]
    return a, b, c


# --- particles ------------------------------------------------------------------------------------------

@njit(**_F)
def bins(P, gx, h, nx, width):
    """Counting sort of particles into slabs of `width` cells along x (stable, so results do not depend on threads)."""
    ns = nx // width + 1
    n = len(P)
    cnt = np.zeros(ns + 1, np.int64); s = np.empty(n, np.int32)
    for a in range(n):
        i = int((P[a, X] - gx) / h) // width
        i = min(max(i, 0), ns - 1); s[a] = i; cnt[i + 1] += 1
    for i in range(ns):
        cnt[i + 1] += cnt[i]
    pos = cnt[:-1].copy(); o = np.empty(n, np.int64)
    for a in range(n):
        o[pos[s[a]]] = a; pos[s[a]] += 1
    return o, cnt


@njit(inline="always", **_F)
def _put(A, B, x, y, z, w, q):
    i = int(x); j = int(y); k = int(z)
    fx = x - i; fy = y - j; fz = z - k
    for p in range(2):
        wp = w * (fx if p else 1 - fx)
        for r in range(2):
            wq = wp * (fy if r else 1 - fy)
            a = wq * (1 - fz); b = wq * fz
            A[i + p, j + r, k] += a; A[i + p, j + r, k + 1] += b
            B[i + p, j + r, k] += a * q; B[i + p, j + r, k + 1] += b * q


@njit(inline="always", **_F)
def _tau_solid(r, rho, w):
    """Drag response time of a snow crumb moving at w m/s through the air."""
    re = 2.0 * r * w / NU + 1e-6
    cd = 24.0 / re + 4.0 / math.sqrt(re) + 0.42
    return rho * r / (0.375 * RHO_A * cd * w + 1e-9)


@njit(**_P)
def deposit(P, K, o, cnt, U, V, W, Ax, Bx, Ay, By, Az, Bz, gx, gy, gz, h, dt, beta, coup):
    """Drag of the snow on the air: A = sum m b / vol, B = sum m b v / vol with b = dt / (tau + dt)."""
    nx, ny, nz = U.shape[0] - 1, U.shape[1], U.shape[2]
    Ax[:] = 0; Bx[:] = 0; Ay[:] = 0; By[:] = 0; Az[:] = 0; Bz[:] = 0
    iv = coup / (h * h * h)
    ns = len(cnt) - 1
    for c in range(2):
        for s in prange((ns + 1) // 2):
            q = 2 * s + c
            if q >= ns:
                continue
            for e in range(cnt[q], cnt[q + 1]):
                a = o[e]
                x = (P[a, X] - gx) / h; y = (P[a, Y] - gy) / h; z = (P[a, Z] - gz) / h
                beta[a] = 0.0
                if not (1.0 < x < nx - 1.0 and 1.0 < y < ny - 1.0 and 1.0 < z < nz - 1.0):
                    continue
                vx, vy, vz = P[a, VX], P[a, VY], P[a, VZ]
                if K[a] == 0:
                    tau = P[a, TAU]
                else:
                    u, v, w = vel(U, V, W, x, y, z)
                    tau = _tau_solid(P[a, RAD], P[a, TAU], math.sqrt((u - vx) ** 2 + (v - vy) ** 2 + (w - vz) ** 2))
                b = dt / (tau + dt); beta[a] = b
                m = P[a, MASS] * b * iv
                _put(Ax, Bx, x, y - 0.5, z - 0.5, m, vx)
                _put(Ay, By, x - 0.5, y, z - 0.5, m, vy)
                _put(Az, Bz, x - 0.5, y - 0.5, z, m, vz)


@njit(**_P)
def drag_air(U, A, B):
    nx = U.shape[0]
    for i in prange(nx):
        for j in range(U.shape[1]):
            for k in range(U.shape[2]):
                a = A[i, j, k]
                if a > 0.0:
                    U[i, j, k] = (RHO_A * U[i, j, k] + B[i, j, k]) / (RHO_A + a)


@njit(**_P)
def density(P, K, o, cnt, rho, gx, gy, gz, h):
    """Mist mass (kg/m3) in cells, for the puff sizes."""
    nx, ny, nz = rho.shape
    rho[:] = 0
    iv = 1.0 / (h * h * h); ns = len(cnt) - 1
    for c in range(2):
        for s in prange((ns + 1) // 2):
            q = 2 * s + c
            if q >= ns:
                continue
            for e in range(cnt[q], cnt[q + 1]):
                a = o[e]
                if K[a] != 0:
                    continue
                x = (P[a, X] - gx) / h - 0.5; y = (P[a, Y] - gy) / h - 0.5; z = (P[a, Z] - gz) / h - 0.5
                if not (0.0 < x < nx - 1.0 and 0.0 < y < ny - 1.0 and 0.0 < z < nz - 1.0):
                    continue
                i = int(x); j = int(y); k = int(z); fx = x - i; fy = y - j; fz = z - k
                for p in range(2):
                    for r in range(2):
                        w = iv * (fx if p else 1 - fx) * (fy if r else 1 - fy)
                        rho[i + p, j + r, k] += w * (1 - fz); rho[i + p, j + r, k + 1] += w * fz


@njit(**_P)
def move(P, K, ids, U, V, W, C, gx, gy, gz, h, dt, t, beta, g, hm, hx0, hy0, hres, caps, wind, turb, fall, life, life_fine, seed):
    """Advance all particles one step. `fall` = share of its weight that mist feels: the finest dust, which is what one sees
    hanging, is far lighter than the parents that stand for it. `life` = seconds in which the coarse dust of a cloud thins out,
    `life_fine` = how much longer the finest hangs. Dead particles get MASS = 0."""
    nx, ny, nz = U.shape[0] - 1, U.shape[1], U.shape[2]
    for a in prange(len(P)):
        k = K[a]
        x, y, z = P[a, X], P[a, Y], P[a, Z]
        vx, vy, vz = P[a, VX], P[a, VY], P[a, VZ]
        px = (x - gx) / h; py = (y - gy) / h; pz = (z - gz) / h
        inside = 1.0 < px < nx - 1.0 and 1.0 < py < ny - 1.0 and pz < nz - 1.0
        if inside:
            pz = max(pz, 0.5)
            u, v, w = vel(U, V, W, px, py, pz)
        else:
            u, v, w = wind[0], wind[1], wind[2]
        # unresolved eddies: curl noise frozen into the large-scale motion, as strong as the smallest resolved ones
        if k == 0 and inside:
            cu, cv, cw = _tri3(C, px * 0.25 - 0.5, py * 0.25 - 0.5, pz * 0.25 - 0.5)
            s = math.sqrt((u - cu) ** 2 + (v - cv) ** 2 + (w - cw) ** 2)
            P[a, DX] += cu * dt; P[a, DY] += cv * dt; P[a, DZ] += cw * dt
            s = max(min(turb * s, 2.5), 0.12)          # air is never quite still
            if s > 0.02:
                qx = x - P[a, DX]; qy = y - P[a, DY]; qz = z - P[a, DZ]
                L1 = 2.6 * h; L2 = 1.2 * h
                e1, e2, e3 = N.curl3(qx, qy, qz + 0.9 * t, L1, 7101)
                f1, f2, f3 = N.curl3(qx, qy, qz + 1.3 * t, L2, 7201)
                u += s * (0.55 * e1 + 0.38 * f1); v += s * (0.55 * e2 + 0.38 * f2); w += s * (0.55 * e3 + 0.38 * f3)
        if k == 0:
            b = dt / (P[a, TAU] + dt)
        elif beta[a] > 0.0:
            b = beta[a]
        else:
            tau = _tau_solid(P[a, RAD], P[a, TAU], math.sqrt((u - vx) ** 2 + (v - vy) ** 2 + (w - vz) ** 2))
            b = dt / (tau + dt)
        gf = dt
        if k == 0:
            gf *= fall + (1.0 - fall) * min(max((P[a, TAU] - 0.035) / 0.07, 0.0), 1.0)
            # the coarse part of a puff falls out of it first, so a cloud thins out and what is left hangs
            if P[a, AGE] > 0.30:
                P[a, MASS] *= 1.0 - dt / (life + life_fine * max(0.0, 1.0 - P[a, TAU] / 0.045))
        vx = (1 - b) * (vx + gf * g[0]) + b * u
        vy = (1 - b) * (vy + gf * g[1]) + b * v
        vz = (1 - b) * (vz + gf * g[2]) + b * w
        x += dt * vx; y += dt * vy; z += dt * vz
        # the skier: snow slides off him; the face stays clear of the thickest mist
        for c in range(len(caps)):
            d, s = _cap(caps, c, x, y, z)
            m = 0.012 if k == 0 else 0.004
            if d < m:
                ax = caps[c, 0] + s * (caps[c, 3] - caps[c, 0]); ay = caps[c, 1] + s * (caps[c, 4] - caps[c, 1]); az = caps[c, 2] + s * (caps[c, 5] - caps[c, 2])
                qx, qy, qz = x - ax, y - ay, z - az
                q = math.sqrt(qx * qx + qy * qy + qz * qz) + 1e-6
                qx /= q; qy /= q; qz /= q
                bx = caps[c, 7] * (1 - s) + caps[c, 10] * s; by = caps[c, 8] * (1 - s) + caps[c, 11] * s; bz = caps[c, 9] * (1 - s) + caps[c, 12] * s
                rn = (vx - bx) * qx + (vy - by) * qy + (vz - bz) * qz
                x += (m - d) * qx; y += (m - d) * qy; z += (m - d) * qz
                if rn < 0.0:
                    e = 1.0 if k == 0 else 1.15
                    vx -= e * rn * qx; vy -= e * rn * qy; vz -= e * rn * qz
        # the snow surface
        gh = _hm(hm, hx0, hy0, hres, x, y)
        if k == 0 and z < gh + 0.8 * h and vz < 0.25 and P[a, AGE] > 0.03:
            # mist that drifts along the surface settles into it within a few tenths of a second
            q = dt * (0.16 + max(-vz, 0.0) + 0.05 * math.sqrt(vx * vx + vy * vy)) / (0.8 * h)
            P[a, MASS] *= max(1.0 - q, 0.0); P[a, GND] += q
            if P[a, GND] > 2.6:
                P[a, MASS] = 0.0
        if z < gh + 0.004:
            if k == 0:
                z = gh + 0.004; vz = max(vz, 0.0)
            elif k < 3:
                P[a, MASS] = 0.0
            else:
                # a chunk ploughs in, then slides or rolls on while the slope can feed it
                vt = math.sqrt(vx * vx + vy * vy)
                if vz < -0.4 and P[a, GND] == 0.0:
                    vz = -0.12 * vz; vx *= 0.62; vy *= 0.62; z = gh + 0.004
                else:
                    f = max(0.0, 1.0 - dt * (5.2 + 2.0 * N.rnd(int(ids[a]), 5, 1, seed)) / max(vt, 0.05))
                    vx *= f; vy *= f; vz = 0.0; z = gh + 0.004
                P[a, GND] += dt
                P[a, AUX] += dt * vt / max(P[a, RAD], 0.004)      # rolling angle
        elif k == 3:
            P[a, AUX] += dt * 9.0 * (0.3 + N.rnd(int(ids[a]), 7, 2, seed))
        P[a, X] = x; P[a, Y] = y; P[a, Z] = z; P[a, VX] = vx; P[a, VY] = vy; P[a, VZ] = vz
        P[a, AGE] += dt


@njit(parallel=True, fastmath=True, cache=True)
def shedding(P, K, ids, U, V, W, gx, gy, gz, h, rate, step, seed, hit):
    """Which grains and crumbs lose a pinch of dust in this step: the faster they fly through the air, the more."""
    nx, ny, nz = U.shape[0] - 1, U.shape[1], U.shape[2]
    for a in prange(len(P)):
        hit[a] = 0
        if (K[a] != 1 and K[a] != 2) or P[a, MASS] <= 0.0:
            continue
        px = (P[a, X] - gx) / h; py = (P[a, Y] - gy) / h; pz = (P[a, Z] - gz) / h
        if not (1.0 < px < nx - 1.0 and 1.0 < py < ny - 1.0 and 0.5 < pz < nz - 1.0):
            continue
        u, v, w = vel(U, V, W, px, py, pz)
        s = math.sqrt((u - P[a, VX]) ** 2 + (v - P[a, VY]) ** 2 + (w - P[a, VZ]) ** 2)
        if N.rnd(int(ids[a]), step, 21, seed) < rate * min(s / 4.0, 2.0):
            hit[a] = 1


class Window:
    """One moving box of air."""

    def __init__(self, shape, h, wind=(0.0, 0.0, 0.0)):
        nx, ny, nz = shape
        f = np.float32
        self.n, self.h, self.wind = shape, h, np.array(wind, np.float64)
        self.U = np.full((nx + 1, ny, nz), wind[0], f); self.V = np.full((nx, ny + 1, nz), wind[1], f); self.W = np.full((nx, ny, nz + 1), wind[2], f)
        self.A = [np.zeros(a.shape, f) for a in (self.U, self.V, self.W)]; self.B = [np.zeros(a.shape, f) for a in (self.U, self.V, self.W)]
        self.solid = np.zeros(shape, np.uint8); self.C = np.zeros((nx // 4, ny // 4, nz // 4, 3), f)
        self.pr = Pressure(shape)
        self.g0 = None              # integer corner of the window in cells

    def place(self, corner):
        """Move the window so that its corner sits at integer cell index `corner`."""
        c = np.asarray(corner, np.int64)
        if self.g0 is None:
            self.g0 = c
            return
        d = c - self.g0
        if np.any(d):
            w = self.wind
            self.U = shift(self.U, *d, np.float32(w[0])); self.V = shift(self.V, *d, np.float32(w[1])); self.W = shift(self.W, *d, np.float32(w[2]))
            p = self.pr.lv[0]["p"]; p[:] = shift(p, *d, np.float32(0))
            self.g0 = c

    @property
    def corner(self):
        return self.g0 * self.h

    def advect(self, dt):
        c = dt / self.h
        out = []
        for A, o in ((self.U, (0.0, 0.5, 0.5)), (self.V, (0.5, 0.0, 0.5)), (self.W, (0.5, 0.5, 0.0))):
            F1 = np.empty_like(A); lo = np.empty_like(A); hi = np.empty_like(A); D = np.empty(A.shape + (3,), np.float32); R = np.empty_like(A)
            _adv1(A, self.U, self.V, self.W, *o, c, F1, lo, hi, D)
            _adv2(A, F1, lo, hi, D, R)
            out.append(R)
        self.U, self.V, self.W = out

    def project(self, cycles=2):
        L = self.pr.lv[0]
        L["s"][:] = self.solid
        _faces(self.solid, *self.A, L["wx"], L["wy"], L["wz"])
        self.pr.setup()
        _div(self.U, self.V, self.W, self.solid, L["b"])
        for _ in range(cycles):
            self.pr.cycle()
        _grad(self.U, self.V, self.W, L["p"], L["wx"], L["wy"], L["wz"])
