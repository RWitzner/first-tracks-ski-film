"""From distance fields to triangles: dual contouring (keeps the sharp edges of broken rock), then edge collapse with
quadric errors that spends the triangles where the camera comes close."""
import math
import numpy as np
from numba import njit, prange
from rocks.geo import rock_at, _union, env_at

_F = dict(fastmath=True, cache=True)
_S = dict(fastmath=False, cache=True)
B = 10                          # lattice cells per block edge


@njit(inline="always", **_F)
def hf_at(H, o, x, y):
    """Bilinear height field, o = (x0, y0, cell)."""
    u = min(max((x - o[0]) / o[2], 0.0), H.shape[0] - 1.001); v = min(max((y - o[1]) / o[2], 0.0), H.shape[1] - 1.001)
    i = int(u); j = int(v); a = u - i; b = v - j
    return (H[i, j] * (1 - a) + H[i + 1, j] * a) * (1 - b) + (H[i, j + 1] * (1 - a) + H[i + 1, j + 1] * a) * b


@njit(inline="always", **_F)
def _tri(V, x, y, z):
    """Trilinear value of a voxel field at lattice coordinates."""
    n0, n1, n2 = V.shape
    x = min(max(x, 0.0), n0 - 1.001); y = min(max(y, 0.0), n1 - 1.001); z = min(max(z, 0.0), n2 - 1.001)
    i = int(x); j = int(y); k = int(z); a = x - i; b = y - j; c = z - k
    return (((V[i, j, k] * (1 - a) + V[i + 1, j, k] * a) * (1 - b) + (V[i, j + 1, k] * (1 - a) + V[i + 1, j + 1, k] * a) * b) * (1 - c)
            + ((V[i, j, k + 1] * (1 - a) + V[i + 1, j, k + 1] * a) * (1 - b) + (V[i, j + 1, k + 1] * (1 - a) + V[i + 1, j + 1, k + 1] * a) * b) * c)


@njit(inline="always", **_F)
def _val(x, y, z, R, X, xo):
    """The rock itself, or a voxel field X with origin and cell xo when there is one."""
    if X.shape[0] < 2:
        return rock_at(x, y, z, R)[0]
    return _tri(X, (x - xo[0]) / xo[3], (y - xo[1]) / xo[3], (z - xo[2]) / xo[3])


@njit(parallel=True, **_F)
def _candidates(org, nb, h, R, X, xo, H, ho, below):
    out = np.zeros((nb[0], nb[1], nb[2]), np.bool_); bs = B * h; rad = 0.87 * bs + 0.055
    for i in prange(nb[0]):
        for j in range(nb[1]):
            x = org[0] + (i + .5) * bs; y = org[1] + (j + .5) * bs; fl = hf_at(H, ho, x, y) - below
            for k in range(nb[2]):
                z = org[2] + (k + .5) * bs
                if z + 0.9 * bs < fl:
                    continue
                if X.shape[0] < 2:
                    e = env_at(x, y, z, R[9], R[8][4])
                    if e > rad + 1.2 or e < -(rad + 2.2):
                        continue
                    d = _union(x, y, z, R, e, 0.25)[0]
                    out[i, j, k] = -(rad + 0.05 + 0.13e-3 * R[8][5]) < d < rad + 0.05 or (d >= 0.25 and rad + 0.05 > 0.25)
                else:
                    out[i, j, k] = True
    return out


@njit(parallel=True, **_F)
def _lattice(blk, org, h, R, X, xo):
    n1 = B + 1; o = np.empty((len(blk), n1, n1, n1), np.float32); live = np.zeros(len(blk), np.bool_)
    for q in prange(len(blk)):
        lo = 1e9; hi = -1e9
        for i in range(n1):
            x = org[0] + (blk[q, 0] * B + i) * h
            for j in range(n1):
                y = org[1] + (blk[q, 1] * B + j) * h
                for k in range(n1):
                    d = _val(x, y, org[2] + (blk[q, 2] * B + k) * h, R, X, xo)
                    if d == 0.0:
                        d = 1e-7
                    o[q, i, j, k] = d; lo = min(lo, d); hi = max(hi, d)
        live[q] = lo < 0.0 and hi > 0.0
    return o, live


@njit(**_F)
def _cross(x0, y0, z0, ax, h, d0, d1, R, X, xo, o):
    """Where the surface cuts a lattice edge, and its normal there."""
    a = 0.0; b = 1.0; fa = d0; fb = d1; t = 0.5
    for it in range(5):
        t = a + (b - a) * min(max(fa / (fa - fb), 0.08), 0.92) if it % 2 == 0 else 0.5 * (a + b)
        d = _val(x0 + (t * h if ax == 0 else 0.0), y0 + (t * h if ax == 1 else 0.0), z0 + (t * h if ax == 2 else 0.0), R, X, xo)
        if (d < 0) == (fa < 0):
            a = t; fa = d
        else:
            b = t; fb = d
    t = 0.5 * (a + b)
    x = x0 + (t * h if ax == 0 else 0.0); y = y0 + (t * h if ax == 1 else 0.0); z = z0 + (t * h if ax == 2 else 0.0)
    e = 0.22 * h if X.shape[0] < 2 else 0.5 * h
    gx = _val(x + e, y, z, R, X, xo) - _val(x - e, y, z, R, X, xo)
    gy = _val(x, y + e, z, R, X, xo) - _val(x, y - e, z, R, X, xo)
    gz = _val(x, y, z + e, R, X, xo) - _val(x, y, z - e, R, X, xo)
    l = math.sqrt(gx * gx + gy * gy + gz * gz)
    if l < 1e-9:
        gx = gy = gz = 0.0; l = 1.0
    o[0] = x; o[1] = y; o[2] = z; o[3] = gx / l; o[4] = gy / l; o[5] = gz / l


_E = np.array([[0, j, k, 0] for j in (0, 1) for k in (0, 1)] + [[i, 0, k, 1] for i in (0, 1) for k in (0, 1)] + [[i, j, 0, 2] for i in (0, 1) for j in (0, 1)], np.int64)


@njit(parallel=True, **_F)
def _points(blk, L, org, h, R, X, xo, start, idx):
    """One vertex per lattice cell the surface passes through, placed where the planes cut there meet."""
    nq = len(blk); n1 = B + 1
    V = np.empty((start[-1], 3), np.float32)
    for q in prange(nq):
        C = np.empty((3, n1, n1, n1, 6)); have = np.zeros((3, n1, n1, n1), np.bool_)
        D = L[q]; c = start[q]; p = np.empty((12, 6))
        for i in range(B):
            for j in range(B):
                for k in range(B):
                    if idx[q, i, j, k] < 0:
                        continue
                    m = 0
                    for e in range(12):
                        a = i + _E[e, 0]; b = j + _E[e, 1]; g = k + _E[e, 2]; ax = _E[e, 3]
                        d0 = D[a, b, g]; d1 = D[a + (ax == 0), b + (ax == 1), g + (ax == 2)]
                        if (d0 < 0) == (d1 < 0):
                            continue
                        if not have[ax, a, b, g]:
                            _cross(org[0] + (blk[q, 0] * B + a) * h, org[1] + (blk[q, 1] * B + b) * h, org[2] + (blk[q, 2] * B + g) * h, ax, h, d0, d1, R, X, xo, C[ax, a, b, g])
                            have[ax, a, b, g] = True
                        p[m] = C[ax, a, b, g]; m += 1
                    mx = my = mz = 0.0
                    for e in range(m):
                        mx += p[e, 0]; my += p[e, 1]; mz += p[e, 2]
                    mx /= m; my /= m; mz /= m
                    lam = 0.045 * m
                    a00 = a11 = a22 = lam; a01 = a02 = a12 = b0 = b1 = b2 = 0.0
                    for e in range(m):
                        nx, ny, nz = p[e, 3], p[e, 4], p[e, 5]
                        r = nx * (p[e, 0] - mx) + ny * (p[e, 1] - my) + nz * (p[e, 2] - mz)
                        a00 += nx * nx; a01 += nx * ny; a02 += nx * nz; a11 += ny * ny; a12 += ny * nz; a22 += nz * nz
                        b0 += nx * r; b1 += ny * r; b2 += nz * r
                    c00 = a11 * a22 - a12 * a12; c01 = a02 * a12 - a01 * a22; c02 = a01 * a12 - a02 * a11
                    det = a00 * c00 + a01 * c01 + a02 * c02
                    x = (c00 * b0 + c01 * b1 + c02 * b2) / det
                    y = (c01 * b0 + (a00 * a22 - a02 * a02) * b1 + (a01 * a02 - a00 * a12) * b2) / det
                    z = (c02 * b0 + (a01 * a02 - a00 * a12) * b1 + (a00 * a11 - a01 * a01) * b2) / det
                    lx = org[0] + (blk[q, 0] * B + i) * h; ly = org[1] + (blk[q, 1] * B + j) * h; lz = org[2] + (blk[q, 2] * B + k) * h
                    V[c, 0] = min(max(mx + x, lx), lx + h); V[c, 1] = min(max(my + y, ly), ly + h); V[c, 2] = min(max(mz + z, lz), lz + h)
                    c += 1
    return V


@njit(**_S)
def _index(L):
    nq = len(L); idx = np.full((nq, B, B, B), -1, np.int32); start = np.zeros(nq + 1, np.int64); c = 0
    for q in range(nq):
        start[q] = c
        for i in range(B):
            for j in range(B):
                for k in range(B):
                    s = 0
                    for a in range(2):
                        for b in range(2):
                            for g in range(2):
                                s += L[q, i + a, j + b, k + g] < 0
                    if 0 < s < 8:
                        idx[q, i, j, k] = c; c += 1
    start[nq] = c
    return idx, start


@njit(**_S)
def _cell(tab, idx, bi, bj, bk, i, j, k):
    if i < 0:
        bi -= 1; i += B
    if j < 0:
        bj -= 1; j += B
    if k < 0:
        bk -= 1; k += B
    if bi < 0 or bj < 0 or bk < 0:
        return -1
    q = tab[bi, bj, bk]
    return -1 if q < 0 else idx[q, i, j, k]


@njit(**_S)
def _quads(blk, tab, L, idx):
    Q = np.empty((3 * idx.size // 40 + 1000, 4), np.int32); n = 0
    for q in range(len(blk)):
        a, b, c = blk[q]
        for i in range(B):
            for j in range(B):
                for k in range(B):
                    s = L[q, i, j, k] < 0
                    for ax in range(3):
                        if (L[q, i + (ax == 0), j + (ax == 1), k + (ax == 2)] < 0) == s:
                            continue
                        if ax == 0:
                            v = (_cell(tab, idx, a, b, c, i, j - 1, k - 1), _cell(tab, idx, a, b, c, i, j, k - 1), _cell(tab, idx, a, b, c, i, j, k), _cell(tab, idx, a, b, c, i, j - 1, k))
                        elif ax == 1:
                            v = (_cell(tab, idx, a, b, c, i - 1, j, k - 1), _cell(tab, idx, a, b, c, i - 1, j, k), _cell(tab, idx, a, b, c, i, j, k), _cell(tab, idx, a, b, c, i, j, k - 1))
                        else:
                            v = (_cell(tab, idx, a, b, c, i - 1, j - 1, k), _cell(tab, idx, a, b, c, i, j - 1, k), _cell(tab, idx, a, b, c, i, j, k), _cell(tab, idx, a, b, c, i - 1, j, k))
                        if v[0] < 0 or v[1] < 0 or v[2] < 0 or v[3] < 0:
                            continue
                        if n >= len(Q):
                            Q = np.concatenate((Q, np.empty_like(Q)))
                        if s:
                            Q[n, 0], Q[n, 1], Q[n, 2], Q[n, 3] = v[0], v[1], v[2], v[3]
                        else:
                            Q[n, 0], Q[n, 1], Q[n, 2], Q[n, 3] = v[3], v[2], v[1], v[0]
                        n += 1
    return Q[:n].copy()


@njit(inline="always", **_F)
def _nrm(V, i, j, k):
    ux = V[j, 0] - V[i, 0]; uy = V[j, 1] - V[i, 1]; uz = V[j, 2] - V[i, 2]; vx = V[k, 0] - V[i, 0]; vy = V[k, 1] - V[i, 1]; vz = V[k, 2] - V[i, 2]
    x = uy * vz - uz * vy; y = uz * vx - ux * vz; z = ux * vy - uy * vx; l = math.sqrt(x * x + y * y + z * z) + 1e-12
    return x / l, y / l, z / l


@njit(parallel=True, **_F)
def _split(V, Q):
    """Two triangles per quad, along the diagonal that bends less."""
    T = np.empty((2 * len(Q), 3), np.int32)
    for q in prange(len(Q)):
        a = Q[q, 0]; b = Q[q, 1]; c = Q[q, 2]; d = Q[q, 3]
        n1 = _nrm(V, a, b, c); n2 = _nrm(V, a, c, d); n3 = _nrm(V, a, b, d); n4 = _nrm(V, b, c, d)
        if n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2] >= n3[0] * n4[0] + n3[1] * n4[1] + n3[2] * n4[2]:
            T[2 * q, 0] = a; T[2 * q, 1] = b; T[2 * q, 2] = c; T[2 * q + 1, 0] = a; T[2 * q + 1, 1] = c; T[2 * q + 1, 2] = d
        else:
            T[2 * q, 0] = a; T[2 * q, 1] = b; T[2 * q, 2] = d; T[2 * q + 1, 0] = b; T[2 * q + 1, 1] = c; T[2 * q + 1, 2] = d
    return T


NOX, NOO = np.zeros((1, 1, 1), np.float32), np.zeros(4)


def contour(args, lo, hi, h, H, ho, below=0.4, X=None, xo=None):
    """Triangles of the surface inside the box lo..hi at spacing h, down to `below` metres under the snow H."""
    X = NOX if X is None else X; xo = NOO if xo is None else np.asarray(xo, np.float64)
    lo = np.asarray(lo, np.float64); nb = np.ceil((np.asarray(hi) - lo) / (B * h)).astype(np.int64)
    H = np.ascontiguousarray(H, np.float64); ho = np.asarray(ho, np.float64)
    act = _candidates(lo, nb, h, args, X, xo, H, ho, below)
    blk = np.argwhere(act).astype(np.int64)
    L, live = _lattice(blk, lo, h, args, X, xo)
    blk, L = blk[live], L[live]
    tab = np.full(nb, -1, np.int32); tab[blk[:, 0], blk[:, 1], blk[:, 2]] = np.arange(len(blk))
    idx, start = _index(L)
    V = _points(blk, L, lo, h, args, X, xo, start, idx)
    return V, _split(V, _quads(blk, tab, L, idx))


def compact(V, T, *extra):
    """Drop unused vertices. Extra per-vertex arrays follow along."""
    used = np.zeros(len(V), bool); used[T.ravel()] = True
    m = np.cumsum(used) - 1
    return (V[used], m[T].astype(np.int32), *[e[used] for e in extra])


# --- edge collapse ------------------------------------------------------------------------------------------------------
@njit(inline="always", **_S)
def _verr(q, x, y, z):
    return (q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9])


@njit(**_S)
def _edge(vp, vq, vb, vw, i0, i1, lt, p):
    """Cost of joining two vertices and where the new one goes (p)."""
    q = np.empty(10)
    for k in range(10):
        q[k] = vq[i0, k] + vq[i1, k]
    w = max(vw[i0], vw[i1])
    l2 = (vp[i1, 0] - vp[i0, 0]) ** 2 + (vp[i1, 1] - vp[i0, 1]) ** 2 + (vp[i1, 2] - vp[i0, 2]) ** 2
    mx, my, mz = 0.5 * (vp[i0, 0] + vp[i1, 0]), 0.5 * (vp[i0, 1] + vp[i1, 1]), 0.5 * (vp[i0, 2] + vp[i1, 2])
    if not (vb[i0] or vb[i1]):
        # pulled a little to the middle, so flat areas stay well shaped
        g = 1e-3 * (q[0] + q[4] + q[7]); a, b, c, d, e, f = q[0] + g, q[1], q[2], q[4] + g, q[5], q[7] + g
        r0, r1, r2 = g * mx - q[3], g * my - q[6], g * mz - q[8]
        c0 = d * f - e * e; c1 = c * e - b * f; c2 = b * e - c * d; det = a * c0 + b * c1 + c * c2
        if abs(det) > 1e-18:
            x = (c0 * r0 + c1 * r1 + c2 * r2) / det; y = (c1 * r0 + (a * f - c * c) * r1 + (b * c - a * e) * r2) / det; z = (c2 * r0 + (b * c - a * e) * r1 + (a * d - b * b) * r2) / det
            if (x - mx) ** 2 + (y - my) ** 2 + (z - mz) ** 2 < l2:
                p[0], p[1], p[2] = x, y, z
                return w * (max(_verr(q, x, y, z), 0.0) + lt * l2 * l2)
    if vb[i0] and not vb[i1]:
        mx, my, mz = vp[i0, 0], vp[i0, 1], vp[i0, 2]
    elif vb[i1] and not vb[i0]:
        mx, my, mz = vp[i1, 0], vp[i1, 1], vp[i1, 2]
    p[0], p[1], p[2] = mx, my, mz
    return w * (max(_verr(q, mx, my, mz), 0.0) + lt * l2 * l2)


@njit(**_S)
def _flips(p, i1, s, n, refs, tv, tn, tdel, vp, dele):
    for k in range(n):
        t = refs[s + k, 0]
        if tdel[t]:
            continue
        m = refs[s + k, 1]; a = tv[t, (m + 1) % 3]; b = tv[t, (m + 2) % 3]
        if a == i1 or b == i1:
            dele[k] = True
            continue
        dele[k] = False
        ax, ay, az = vp[a, 0] - p[0], vp[a, 1] - p[1], vp[a, 2] - p[2]; bx, by, bz = vp[b, 0] - p[0], vp[b, 1] - p[1], vp[b, 2] - p[2]
        la = math.sqrt(ax * ax + ay * ay + az * az) + 1e-30; lb = math.sqrt(bx * bx + by * by + bz * bz) + 1e-30
        if abs(ax * bx + ay * by + az * bz) > 0.997 * la * lb:
            return True
        nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx; l = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-30
        if (nx * tn[t, 0] + ny * tn[t, 1] + nz * tn[t, 2]) < 0.35 * l:
            return True
    return False


@njit(**_S)
def _refs(tv, tdel, nv):
    ts = np.zeros(nv, np.int64); tc = np.zeros(nv, np.int32); nt = len(tv)
    for t in range(nt):
        if not tdel[t]:
            for k in range(3):
                tc[tv[t, k]] += 1
    s = 0
    for i in range(nv):
        ts[i] = s; s += tc[i]; tc[i] = 0
    refs = np.empty((int(s * 2.0) + 1000, 2), np.int32)
    for t in range(nt):
        if not tdel[t]:
            for k in range(3):
                v = tv[t, k]; refs[ts[v] + tc[v], 0] = t; refs[ts[v] + tc[v], 1] = k; tc[v] += 1
    return ts, tc, refs, s


@njit(**_S)
def _terr(t, tv, te, vp, vq, vb, vw, lt, p):
    a = _edge(vp, vq, vb, vw, tv[t, 0], tv[t, 1], lt, p); b = _edge(vp, vq, vb, vw, tv[t, 1], tv[t, 2], lt, p); c = _edge(vp, vq, vb, vw, tv[t, 2], tv[t, 0], lt, p)
    te[t, 0] = a; te[t, 1] = b; te[t, 2] = c; te[t, 3] = min(a, min(b, c))


@njit(nogil=True, **_S)
def _collapse(v, f, vw, target, thr0, power, emax, lt):
    nv, nt = len(v), len(f); vp = v.copy(); tv = f.copy(); vq = np.zeros((nv, 10)); vb = np.zeros(nv, np.bool_)
    tn = np.empty((nt, 3)); tdel = np.zeros(nt, np.bool_); dirty = np.zeros(nt, np.bool_); te = np.empty((nt, 4)); p = np.empty(3)
    for t in range(nt):
        a, b, c = tv[t]
        ax, ay, az = vp[b, 0] - vp[a, 0], vp[b, 1] - vp[a, 1], vp[b, 2] - vp[a, 2]; bx, by, bz = vp[c, 0] - vp[a, 0], vp[c, 1] - vp[a, 1], vp[c, 2] - vp[a, 2]
        nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx; l = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-30
        nx /= l; ny /= l; nz /= l; tn[t, 0], tn[t, 1], tn[t, 2] = nx, ny, nz
        d = -(nx * vp[a, 0] + ny * vp[a, 1] + nz * vp[a, 2]); q = (nx * nx, nx * ny, nx * nz, nx * d, ny * ny, ny * nz, ny * d, nz * nz, nz * d, d * d)
        for k in range(3):
            for m in range(10):
                vq[tv[t, k], m] += q[m] / 3.0
    ts, tc, refs, nr = _refs(tv, tdel, nv)
    for i in range(nv):                                 # open borders stay where they are
        for k in range(tc[i]):
            t = refs[ts[i] + k, 0]; s = refs[ts[i] + k, 1]
            for e in (1, 2):
                o = tv[t, (s + e) % 3]; c = 0
                for m in range(tc[i]):
                    q2 = refs[ts[i] + m, 0]; c += tv[q2, 0] == o or tv[q2, 1] == o or tv[q2, 2] == o
                if c == 1:
                    vb[i] = True; vb[o] = True
    for t in range(nt):
        _terr(t, tv, te, vp, vq, vb, vw, lt, p)
    gone = 0; d0 = np.zeros(8192, np.bool_); d1 = np.zeros(8192, np.bool_)
    for it in range(120):
        if nt - gone <= target:
            break
        if it % 3 == 0:
            ts, tc, refs, nr = _refs(tv, tdel, nv)
        dirty[:] = False; thr = thr0 * power ** it
        if thr > emax:
            break
        for t in range(nt):
            if tdel[t] or dirty[t] or te[t, 3] > thr:
                continue
            for j in range(3):
                if te[t, j] > thr:
                    continue
                i0 = tv[t, j]; i1 = tv[t, (j + 1) % 3]
                if i0 == i1 or (vb[i0] and vb[i1]) or tc[i0] > 8000 or tc[i1] > 8000:
                    continue
                _edge(vp, vq, vb, vw, i0, i1, lt, p)
                if _flips(p, i1, ts[i0], tc[i0], refs, tv, tn, tdel, vp, d0) or _flips(p, i0, ts[i1], tc[i1], refs, tv, tn, tdel, vp, d1):
                    continue
                if nr + tc[i0] + tc[i1] >= len(refs):
                    break
                vp[i0, 0], vp[i0, 1], vp[i0, 2] = p[0], p[1], p[2]
                for m in range(10):
                    vq[i0, m] += vq[i1, m]
                vb[i0] = vb[i0] or vb[i1]; vw[i0] = max(vw[i0], vw[i1]); st = nr
                for w in range(2):
                    q = i0 if w == 0 else i1; dd = d0 if w == 0 else d1
                    for k in range(tc[q]):
                        r0 = refs[ts[q] + k, 0]; r1 = refs[ts[q] + k, 1]
                        if tdel[r0]:
                            continue
                        if dd[k]:
                            tdel[r0] = True; gone += 1
                            continue
                        tv[r0, r1] = i0; dirty[r0] = True; refs[nr, 0] = r0; refs[nr, 1] = r1; nr += 1
                ts[i0] = st; tc[i0] = nr - st
                for k in range(nr - st):
                    _terr(refs[st + k, 0], tv, te, vp, vq, vb, vw, lt, p)
                break
            if nt - gone <= target:
                break
    return vp, tv[~tdel]


def simplify(V, T, weight, target=0, tol=0.0015, edge=0.05):
    """Collapse edges while the error stays under about tol metres where weight is 1 (error allowed ~ 1 / weight).
    edge: length at which the size of a triangle alone starts to count."""
    w = np.asarray(weight, np.float64) ** 2
    lt = tol * tol / edge ** 4
    vp, tv = _collapse(np.asarray(V, np.float64), np.asarray(T, np.int64).copy(), w.copy(), int(target), tol * tol * 1e-3, 1.5, tol * tol, lt)
    return compact(vp.astype(np.float32), tv.astype(np.int32))
