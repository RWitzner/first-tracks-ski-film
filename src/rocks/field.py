"""The voxel side of an outcrop: what is hidden, what the sky and the wind can reach, and the snow that ends up there.

Snow is not painted on by slope. It falls from the sky and out of the wind, stays on ledges that can carry it, thins out
towards their edges, packs into corners and cracks on the windward side and drifts up where rock meets the slope. All of
it, with the slope around the rock, is one solid whose surface is contoured like the rock's."""
import math
import numpy as np
from numba import njit, prange
from shared import noise as N
from rocks.geo import rock_at, _union, env_at

_F = dict(fastmath=True, cache=True)
WIND = np.array([0.22, 0.95, -0.22]); WIND /= np.linalg.norm(WIND)        # blows over the ridge, down the slope


@njit(parallel=True, **_F)
def voxelize(o, n, h, R):
    """Rock distance on a grid (cell h, corner o), exact near the surface, +-0.3 far from it."""
    V = np.empty((n[0], n[1], n[2]), np.float32); q = 8
    for bi in prange((n[0] + q - 1) // q):
        for bj in range((n[1] + q - 1) // q):
            for bk in range((n[2] + q - 1) // q):
                i1 = min((bi + 1) * q, n[0]); j1 = min((bj + 1) * q, n[1]); k1 = min((bk + 1) * q, n[2])
                x = o[0] + (bi * q + 0.5 * q) * h; y = o[1] + (bj * q + 0.5 * q) * h; z = o[2] + (bk * q + 0.5 * q) * h
                rad = 0.87 * q * h; e = env_at(x, y, z, R[9], R[8][4]); v = 9.0
                if e > rad + 1.4:
                    v = 0.3
                elif e < -(rad + 2.2):
                    v = -0.3
                else:
                    d = _union(x, y, z, R, e, 0.25)[0]
                    if d < -(rad + 0.11 + 0.13e-3 * R[8][5]):
                        v = -0.3
                    elif d >= 0.25 and rad + 0.10 < 0.25:
                        v = 0.3
                for i in range(bi * q, i1):
                    for j in range(bj * q, j1):
                        for k in range(bk * q, k1):
                            V[i, j, k] = v if v < 9.0 else rock_at(o[0] + i * h, o[1] + j * h, o[2] + k * h, R)[0]
    return V


@njit(parallel=True, **_F)
def blur(V, s):
    """Gaussian, s in cells."""
    r = int(math.ceil(2.6 * s)); w = np.empty(2 * r + 1, np.float32); t = 0.0
    for i in range(-r, r + 1):
        w[i + r] = math.exp(-0.5 * (i / s) ** 2); t += w[i + r]
    w /= t
    n0, n1, n2 = V.shape; A = np.empty_like(V); C = np.empty_like(V)
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                q = 0.0
                for a in range(-r, r + 1):
                    q += w[a + r] * V[i, j, min(max(k + a, 0), n2 - 1)]
                A[i, j, k] = q
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                C[i, j, k] = 0.0
            for a in range(-r, r + 1):
                jj = min(max(j + a, 0), n1 - 1); ww = w[a + r]
                for k in range(n2):
                    C[i, j, k] += ww * A[i, jj, k]
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                A[i, j, k] = 0.0
            for a in range(-r, r + 1):
                ii = min(max(i + a, 0), n0 - 1); ww = w[a + r]
                for k in range(n2):
                    A[i, j, k] += ww * C[ii, j, k]
    return A


def sphere(n):
    """Evenly spread unit vectors."""
    i = np.arange(n) + 0.5; z = 1 - 2 * i / n; a = np.pi * (1 + 5 ** 0.5) * i; r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


@njit(inline="always", **_F)
def _free(V, G, o, h, x, y, z, dx, dy, dz, s0, s1, st):
    """Does a ray leave the neighbourhood without hitting rock or the slope?"""
    n0, n1, n2 = V.shape; s = s0
    while s < s1:
        i = int((x + dx * s - o[0]) / h + 0.5); j = int((y + dy * s - o[1]) / h + 0.5); k = int((z + dz * s - o[2]) / h + 0.5)
        if i < 0 or j < 0 or i >= n0 or j >= n1 or k >= n2:
            return True
        if k < 0 or V[i, j, k] < 0.0 or z + dz * s < G[i, j]:
            return False
        s += st
    return True


@njit(parallel=True, **_F)
def openness(P, Nn, V, G, o, h, D, reach):
    """Per point: share of free directions on the outer side (cavity), share of free sky, and whether anything can see it."""
    n = len(P); A = np.empty((n, 3), np.float32)
    for i in prange(n):
        x = P[i, 0] + 1.2 * h * Nn[i, 0]; y = P[i, 1] + 1.2 * h * Nn[i, 1]; z = P[i, 2] + 1.2 * h * Nn[i, 2]
        a = 6.2831853 * N.rnd(i, 1, 1, 77); c = math.cos(a); s = math.sin(a); f = 0; m = 0; u = 0; w = 0; g = 0
        for q in range(len(D)):
            dx = c * D[q, 0] - s * D[q, 1]; dy = s * D[q, 0] + c * D[q, 1]; dz = D[q, 2]
            k = dx * Nn[i, 0] + dy * Nn[i, 1] + dz * Nn[i, 2]
            if k < 0.0 and dz < 0.2:
                continue
            v = _free(V, G, o, h, x, y, z, dx, dy, dz, 0.7 * h, reach, 1.1 * h)
            g += v
            if k >= 0.0:
                m += 1; f += v
            if dz >= 0.2:
                w += 1; u += v
        A[i, 0] = f / max(m, 1); A[i, 1] = u / max(w, 1); A[i, 2] = g > 0
    return A


@njit(parallel=True, **_F)
def normals(V, T):
    """Area-weighted vertex normals."""
    n = np.zeros((len(V), 3))
    for t in range(len(T)):
        a, b, c = T[t, 0], T[t, 1], T[t, 2]
        ux = V[b, 0] - V[a, 0]; uy = V[b, 1] - V[a, 1]; uz = V[b, 2] - V[a, 2]; vx = V[c, 0] - V[a, 0]; vy = V[c, 1] - V[a, 1]; vz = V[c, 2] - V[a, 2]
        x = uy * vz - uz * vy; y = uz * vx - ux * vz; z = ux * vy - uy * vx
        for q in (a, b, c):
            n[q, 0] += x; n[q, 1] += y; n[q, 2] += z
    for i in prange(len(V)):
        l = math.sqrt(n[i, 0] ** 2 + n[i, 1] ** 2 + n[i, 2] ** 2) + 1e-20
        n[i, 0] /= l; n[i, 1] /= l; n[i, 2] /= l
    return n


# --- snow on ledges ---------------------------------------------------------------------------------------------------
@njit(parallel=True, **_F)
def ledges(V, G, o, h, L):
    """Rock surfaces that look up, per column from the top down: height, and free height above."""
    n0, n1, n2 = V.shape
    Z = np.full((n0, n1, L), -1e9, np.float32); C = np.zeros((n0, n1, L), np.float32)
    for i in prange(n0):
        for j in range(n1):
            q = 0; roof = 1e9
            for k in range(n2 - 2, -1, -1):
                a = V[i, j, k + 1]; b = V[i, j, k]
                if a >= 0.0 and b < 0.0:
                    z = o[2] + (k - b / (a - b)) * h
                    if z < G[i, j] - 0.10 or q >= L:
                        break
                    Z[i, j, q] = z; C[i, j, q] = min(roof - z, 9.0); q += 1
                elif a < 0.0 and b >= 0.0:
                    roof = o[2] + (k + b / (b - a)) * h
    return Z, C


_N8 = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)], np.int64)


@njit(parallel=True, **_F)
def rims(Z, V, G, o, h, it):
    """Per ledge cell: distance to where the ledge breaks off, and to the wall behind it."""
    n0, n1, L = Z.shape; n2 = V.shape[2]
    r = np.full((n0, n1, L), 3.0, np.float32); w = np.full((n0, n1, L), 3.0, np.float32); M = np.full((n0, n1, L, 8), -1, np.int8)
    for i in prange(n0):
        for j in range(n1):
            for q in range(L):
                z = Z[i, j, q]
                if z < -1e8:
                    break
                for a in range(8):
                    ii = i + _N8[a, 0]; jj = j + _N8[a, 1]
                    if ii < 0 or jj < 0 or ii >= n0 or jj >= n1:
                        continue
                    d = h * (1.0 if a < 4 else 1.4142)
                    k = int((z + 0.14 - o[2]) / h + 0.5)
                    if k < n2 and V[ii, jj, k] < 0.0:
                        w[i, j, q] = min(w[i, j, q], 0.5 * d)
                        continue
                    for p in range(L):
                        if Z[ii, jj, p] < -1e8:
                            break
                        if abs(Z[ii, jj, p] - z) < 1.45 * d + 0.03:
                            M[i, j, q, a] = p
                            break
                    if M[i, j, q, a] < 0 and G[ii, jj] < z - 1.45 * d - 0.03:
                        r[i, j, q] = min(r[i, j, q], 0.5 * d)
    for s in range(it):
        r2 = r.copy(); w2 = w.copy()
        for i in prange(n0):
            for j in range(n1):
                for q in range(L):
                    if Z[i, j, q] < -1e8:
                        break
                    for a in range(8):
                        p = M[i, j, q, a]
                        if p >= 0:
                            d = h * (1.0 if a < 4 else 1.4142); ii = i + _N8[a, 0]; jj = j + _N8[a, 1]
                            r2[i, j, q] = min(r2[i, j, q], r[ii, jj, p] + d); w2[i, j, q] = min(w2[i, j, q], w[ii, jj, p] + d)
        r = r2; w = w2
    return r, w


@njit(inline="always", **_F)
def _grad(V, i, j, k):
    n0, n1, n2 = V.shape
    a = V[min(i + 1, n0 - 1), j, k] - V[max(i - 1, 0), j, k]; b = V[i, min(j + 1, n1 - 1), k] - V[i, max(j - 1, 0), k]; c = V[i, j, min(k + 1, n2 - 1)] - V[i, j, max(k - 1, 0)]
    l = math.sqrt(a * a + b * b + c * c) + 1e-9
    return a / l, b / l, c / l


@njit(parallel=True, **_F)
def deposit(Z, C, r, w, V, Vb, G, o, h, D, seed, amount):
    """Thickness of the snow on every ledge cell."""
    n0, n1, L = Z.shape; T = np.zeros((n0, n1, L), np.float32); n2 = V.shape[2]
    for i in prange(n0):
        for j in range(n1):
            for q in range(L):
                z = Z[i, j, q]
                if z < -1e8:
                    break
                x = o[0] + i * h; y = o[1] + j * h
                k = min(max(int((z - o[2]) / h + 0.5), 0), n2 - 1); nx, ny, nz = _grad(Vb, i, j, k)
                sl = N.smoothstep(0.62, 0.86, nz)                                    # 52 degrees: slides off, 30: stays
                if sl <= 0.0:
                    continue
                f = 0; m = 0
                for a in range(len(D)):
                    if D[a, 2] > 0.25:
                        m += 1; f += _free(V, G, o, h, x, y, z + 0.10, D[a, 0], D[a, 1], D[a, 2], 0.0, 2.2, 1.2 * h)
                sky = (f / m) ** 1.25
                t0 = amount * max(0.13 + 0.33 * N.n3(x / 1.5, y / 1.5, z / 1.5, seed + 5) + 0.09 * N.n3(x / 0.45, y / 0.45, z / 0.45, seed + 6), 0.0)      # the wind leaves some ledges bare
                R = 0.10 + 0.75 * t0
                a = 1.0 - min(r[i, j, q] / R, 1.0); prof = math.sqrt(max(1.0 - a * a, 0.0))
                t = t0 * prof * sky * sl + 0.16 * amount * sky * math.exp(-w[i, j, q] / 0.16) * min(r[i, j, q] / 0.12, 1.0)
                T[i, j, q] = min(t, 0.85 * C[i, j, q])
    return T


@njit(parallel=True, **_F)
def cram(T, Z, C, r, V, G, o, h, seed, fill):
    """Snow the wind packs into the gaps between the layers: a wedge that rises from the lip of the gap to its back wall and
    closes thin gaps up to the roof. fill: about the share of the gaps that got some."""
    n0, n1, L = Z.shape; O = T.copy()
    for i in prange(n0):
        for j in range(n1):
            for q in range(L):
                z = Z[i, j, q]; c = C[i, j, q]
                if z < -1e8:
                    break
                if c > 1.0 or c < 0.6 * h:
                    continue
                x = o[0] + i * h; y = o[1] + j * h
                p = 0.5 + 0.80 * N.n3(x / 0.95, y / 0.95, z / 0.55, seed + 9) + 0.22 * N.n3(x / 0.24, y / 0.24, z / 0.24, seed + 10)
                f = N.smoothstep(0.80 - fill, 1.20 - fill, p)
                if f <= 0.0:
                    continue
                a = 0
                for d in range(10):                      # a way out for the wind, else it is a hole inside the rock
                    a += _free(V, G, o, h, x, y, z + min(0.6 * c, 0.09), math.cos(0.628318 * d), math.sin(0.628318 * d), 0.08, 0.0, 1.1, 1.1 * h)
                if a > 0:
                    O[i, j, q] = max(O[i, j, q], f * min(min(0.94 * c, 0.02 + 0.70 * r[i, j, q]), 0.12 + 0.20 * f))
    return O


# --- drift around the foot --------------------------------------------------------------------------------------------
@njit(**_F)
def footprint(V, G, o, h):
    """2D distance from the rock where it leaves the slope, nearest rock cell, and how high it stands there."""
    n0, n1, n2 = V.shape; d = np.full((n0, n1), 1e6); ni = np.full((n0, n1), -1, np.int64); nj = np.full((n0, n1), -1, np.int64); top = np.zeros((n0, n1))
    for i in range(n0):
        for j in range(n1):
            k = int((G[i, j] + 0.06 - o[2]) / h + 0.5)
            if 0 <= k < n2 and V[i, j, k] < 0.0:
                d[i, j] = 0.0; ni[i, j] = i; nj[i, j] = j
            c = 0.0
            for k in range(n2 - 1, -1, -1):
                if V[i, j, k] < 0.0:
                    c = o[2] + k * h - G[i, j]
                    break
            top[i, j] = max(c, 0.0)
    for ps in range(2):
        for a in range(n0):
            i = a if ps == 0 else n0 - 1 - a
            for b in range(n1):
                j = b if ps == 0 else n1 - 1 - b
                for q in range(8):
                    ii = i + _N8[q, 0]; jj = j + _N8[q, 1]
                    if 0 <= ii < n0 and 0 <= jj < n1 and ni[ii, jj] >= 0:
                        e = math.hypot(i - ni[ii, jj], j - nj[ii, jj]) * h
                        if e < d[i, j]:
                            d[i, j] = e; ni[i, j] = ni[ii, jj]; nj[i, j] = nj[ii, jj]
            for b in range(n1 - 1, -1, -1):
                j = b if ps == 0 else n1 - 1 - b
                for q in range(8):
                    ii = i + _N8[q, 0]; jj = j + _N8[q, 1]
                    if 0 <= ii < n0 and 0 <= jj < n1 and ni[ii, jj] >= 0:
                        e = math.hypot(i - ni[ii, jj], j - nj[ii, jj]) * h
                        if e < d[i, j]:
                            d[i, j] = e; ni[i, j] = ni[ii, jj]; nj[i, j] = nj[ii, jj]
    return d, ni, nj, top


@njit(parallel=True, **_F)
def drift(d, ni, nj, top, o, h, seed, W, line):
    """Height to add to the slope. Windward: a scoop at the rock and a crest in front of it; lee: a tail; fades before the ski line."""
    n0, n1 = d.shape; O = np.zeros((n0, n1)); m = int(0.5 / h); wl = math.hypot(W[0], W[1])
    for i in prange(n0):
        for j in range(n1):
            e = d[i, j]
            if ni[i, j] < 0 or e > 2.7:
                continue
            x = o[0] + i * h; y = o[1] + j * h; H = 0.0
            for a in range(-m, m + 1, 3):
                for b in range(-m, m + 1, 3):
                    ii = min(max(ni[i, j] + a, 0), n0 - 1); jj = min(max(nj[i, j] + b, 0), n1 - 1); H = max(H, top[ii, jj])
            s = min(max(H / 1.5, 0.12), 1.25) * (0.8 + 0.45 * N.n2(x / 1.4, y / 1.4, seed + 21)); c = 0.0
            if e > 0.0:
                c = ((i - ni[i, j]) * W[0] + (j - nj[i, j]) * W[1]) * h / (e * wl)
            lee = N.smoothstep(0.1, 0.85, c); luv = N.smoothstep(0.1, 0.85, -c); side = 1.0 - lee - luv
            e2 = max(e + 0.12 * N.n2(x / 0.5, y / 0.5, seed + 22), 0.0)
            q = e2 / 0.95; hl = 0.30 * q * q * math.exp(1.0 - q * q) - 0.30 * math.exp(-(e2 / 0.34) ** 2)
            q = e2 / 0.62; hs = 0.16 * q * math.exp(1.0 - q) - 0.13 * math.exp(-(e2 / 0.22) ** 2)
            q = e2 / 1.5; ht = 0.34 * math.exp(-q * q) * (0.8 + 0.2 * math.cos(3.0 * q)) + 0.08 * math.exp(-e / 0.15)
            f = 1e9
            for q in range(len(line)):
                f = min(f, (x - line[q, 0]) ** 2 + (y - line[q, 1]) ** 2)
            O[i, j] = s * (luv * hl + side * hs + lee * ht) * (1.0 - N.smoothstep(1.0, 2.6, e)) * N.smoothstep(1.15, 2.1, math.sqrt(f))
    return O


@njit(parallel=True, **_F)
def scour(d, ni, nj, top, o, h, seed, W, line):
    """Hollows the wind has scoured beside the larger blocks, to add to drift: shallow and wide, in front of the rock and along one
    of its flanks, with a low firm rim. Fades before the ski line."""
    n0, n1 = d.shape; O = np.zeros((n0, n1)); m = int(0.5 / h); wl = math.hypot(W[0], W[1])
    for i in prange(n0):
        for j in range(n1):
            e = d[i, j]
            if ni[i, j] < 0 or e > 2.7:
                continue
            x = o[0] + i * h; y = o[1] + j * h; H = 0.0
            for a in range(-m, m + 1, 3):
                for b in range(-m, m + 1, 3):
                    ii = min(max(ni[i, j] + a, 0), n0 - 1); jj = min(max(nj[i, j] + b, 0), n1 - 1); H = max(H, top[ii, jj])
            s = min(H / 1.3, 1.15) * N.smoothstep(0.25, 0.60, H)
            if s <= 0.0:
                continue
            c = 0.0; f = 0.0
            if e > 0.0:
                c = ((i - ni[i, j]) * W[0] + (j - nj[i, j]) * W[1]) * h / (e * wl); f = ((i - ni[i, j]) * W[1] - (j - nj[i, j]) * W[0]) * h / (e * wl)
            f *= 1.0 if N.n2(x / 3.7, y / 3.7, seed + 24) > 0.0 else -1.0
            k = max(N.smoothstep(0.0, 0.8, -c), 0.85 * N.smoothstep(0.1, 0.9, f) * N.smoothstep(0.75, 0.2, c)) * min(max(0.75 + 0.7 * N.n2(x / 1.2, y / 1.2, seed + 25), 0.0), 1.2)
            e2 = max(e + 0.16 * N.n2(x / 0.6, y / 0.6, seed + 26), 0.0)
            g = 1e9
            for q in range(len(line)):
                g = min(g, (x - line[q, 0]) ** 2 + (y - line[q, 1]) ** 2)
            O[i, j] = s * k * (0.075 * math.exp(-((e2 - 1.05) / 0.24) ** 2) - 0.21 * math.exp(-(e2 / 0.66) ** 2)) * (1.0 - N.smoothstep(1.2, 2.6, e)) * N.smoothstep(1.15, 2.1, math.sqrt(g))
    return O


@njit(parallel=True, **_F)
def near(x, y, line):
    """Distance from every cell of a raster to the nearest point of the line."""
    O = np.empty((len(x), len(y)))
    for i in prange(len(x)):
        for j in range(len(y)):
            f = 1e18
            for q in range(len(line)):
                f = min(f, (x[i] - line[q, 0]) ** 2 + (y[j] - line[q, 1]) ** 2)
            O[i, j] = math.sqrt(f)
    return O


# --- all snow as one solid --------------------------------------------------------------------------------------------
@njit(parallel=True, **_F)
def occupy(V, Z, T, S, o, h):
    """Rock, deposits and slope together, as soft occupancy 0..1. S: height of the slope with its drifts."""
    n0, n1, n2 = V.shape; O = np.empty_like(V); L = Z.shape[2]
    for i in prange(n0):
        for j in range(n1):
            s = (S[i, j] - 0.07 - o[2]) / h              # the slope is the film's own ground, here it only closes the solid
            for k in range(n2):
                O[i, j, k] = max(min(max(0.5 - V[i, j, k] / (1.5 * h), 0.0), 1.0), min(max(s - k + 0.5, 0.0), 1.0))
            for q in range(L):
                if Z[i, j, q] < -1e8:
                    break
                if T[i, j, q] < 0.01:
                    continue
                a = (Z[i, j, q] - o[2]) / h; b = a + T[i, j, q] / h
                for k in range(max(int(a) - 1, 0), min(int(b) + 2, n2)):
                    O[i, j, k] = max(O[i, j, k], min(max(b - k + 0.5, 0.0), 1.0))
    return O


@njit(parallel=True, **_F)
def skin(O, V, Vb, G, S, o, h, sg, D, W, seed, plaster):
    """The snow surface as a distance field: smoothed occupancy O, moved out where snow sticks and in where it does not."""
    n0, n1, n2 = O.shape; X = np.empty_like(O); C = np.empty((8, 3)); wl = math.sqrt(W[0] ** 2 + W[1] ** 2 + W[2] ** 2)
    for a in range(8):                                   # a cone of directions into the wind
        t = 6.2831853 * a / 8; p = 0.18 if a % 2 else 0.40
        C[a, 0] = -W[0] / wl + p * math.cos(t); C[a, 1] = -W[1] / wl; C[a, 2] = -W[2] / wl + p * math.sin(t)
        l = math.sqrt(C[a, 0] ** 2 + C[a, 1] ** 2 + C[a, 2] ** 2); C[a, 0] /= l; C[a, 1] /= l; C[a, 2] /= l
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                q = O[i, j, k]
                if q < 0.03 or q > 0.97:
                    X[i, j, k] = 0.2 if q < 0.5 else -0.2
                    continue
                d = (0.5 - q) * sg * 2.5066
                x = o[0] + i * h; y = o[1] + j * h; z = o[2] + k * h
                on = 1.0 - min(max(abs(V[i, j, k]) / 0.10, 0.0), 1.0)     # 1 at bare rock, 0 inside caps and drifts
                if z < S[i, j] - 0.06 or on <= 0.0:
                    X[i, j, k] = d
                    continue
                nx, ny, nz = _grad(Vb, i, j, k)
                f = 0; m = 0
                for a in range(len(D)):
                    if D[a, 2] > 0.25:
                        m += 1; f += _free(V, G, o, h, x + 1.5 * h * nx, y + 1.5 * h * ny, z + 1.5 * h * nz, D[a, 0], D[a, 1], D[a, 2], 0.8 * h, 1.6, 1.3 * h)
                sky = f / m; f = 0
                for a in range(8):
                    f += _free(V, G, o, h, x + 1.5 * h * nx, y + 1.5 * h * ny, z + 1.5 * h * nz, C[a, 0], C[a, 1], C[a, 2], 0.8 * h, 1.4, 1.3 * h)
                wind = f / 8.0
                ww = -(nx * W[0] + ny * W[1] + nz * W[2]) / wl
                p = 0.65 * N.n3(x / 0.42, y / 0.42, z / 0.30, seed + 7) + 0.45 * N.n3(x / 0.13, y / 0.13, z / 0.11, seed + 8)
                e = plaster * wind * N.smoothstep(0.0, 0.8, ww) * (0.30 + 0.70 * N.smoothstep(-0.10, 0.55, nz)) + 0.75 * sky * N.smoothstep(0.30, 0.78, nz) - 0.62
                t = 0.042 * (e + 0.75 * p)
                t = min(max(t, -0.030), 0.028) - 0.030 * N.smoothstep(0.05, -0.25, nz)
                X[i, j, k] = d - t * on
    return X


@njit(inline="always", **_F)
def _at(V, o, h, x, y, z):
    n0, n1, n2 = V.shape; a = min(max((x - o[0]) / h, 0.0), n0 - 1.001); b = min(max((y - o[1]) / h, 0.0), n1 - 1.001); c = min(max((z - o[2]) / h, 0.0), n2 - 1.001)
    i = int(a); j = int(b); k = int(c); a -= i; b -= j; c -= k
    return (((V[i, j, k] * (1 - a) + V[i + 1, j, k] * a) * (1 - b) + (V[i, j + 1, k] * (1 - a) + V[i + 1, j + 1, k] * a) * b) * (1 - c)
            + ((V[i, j, k + 1] * (1 - a) + V[i + 1, j, k + 1] * a) * (1 - b) + (V[i, j + 1, k + 1] * (1 - a) + V[i + 1, j + 1, k + 1] * a) * b) * c)


@njit(parallel=True, **_F)
def paint(P, Nn, A, X, o, h, R, W, sun):
    """The two attributes of mats.material per vertex, as bytes."""
    n = len(P); K = np.empty((n, 4), np.uint8); Q = np.empty((n, 4), np.uint8); BI = R[4]; F = R[10]; seed = R[8][4]; wl = math.sqrt(W[0] ** 2 + W[1] ** 2 + W[2] ** 2)
    for i in prange(n):
        x = P[i, 0]; y = P[i, 1]; z = P[i, 2]; nx = Nn[i, 0]; ny = Nn[i, 1]; nz = Nn[i, 2]
        d, b, p = rock_at(x, y, z, R); r0 = r1 = 0.5
        if b >= 0:
            r0 = BI[b, 8]; r1 = BI[b, 9]
        w = F[2, 0] * x + F[2, 1] * y + F[2, 2] * z; u = F[0, 0] * x + F[0, 1] * y + F[0, 2] * z; v = F[1, 0] * x + F[1, 1] * y + F[1, 2] * z
        big = N.n3(x / 1.5, y / 1.5, z / 1.5, seed + 91); mid = N.n3(x / 0.5, y / 0.5, z / 0.5, seed + 92); lay = N.n3(w / 0.45, u / 4.0, v / 4.0, seed + 93)
        cav = N.smoothstep(0.04, 0.55, A[i, 0]); sky = A[i, 1]
        tone = 0.5 + 0.42 * (r0 - 0.5) + 0.30 * big + 0.16 * lay
        warm = 0.52 + 0.45 * (r1 - 0.5) + 0.45 * N.n3(x / 1.9, y / 1.9, z / 1.9, seed + 94) + 0.25 * mid
        wet = 0.0
        for s in range(1, 13):                                  # snow higher up on the same face
            if _at(X, o, h, x + 0.05 * nx, y + 0.05 * ny, z + 0.055 * s) < 0.0:
                wet = 1.0 - s / 13.0
                break
        lit = nx * sun[0] + ny * sun[1] + nz * sun[2]
        wet = min(1.0, wet * (0.75 + 0.4 * N.smoothstep(0.0, 0.5, lit)) * N.smoothstep(-0.35, 0.25, big + 0.5 * mid) + 0.55 * (1.0 - cav))
        rust = 0.45 * N.smoothstep(0.34, 0.62, lay + 0.45 * mid) + 0.60 * (1.0 - cav) * N.smoothstep(0.0, 0.45, mid)
        blk = 0.46 * N.smoothstep(-0.12, 0.50, N.n3(x / 1.2, y / 1.2, z / 1.2, seed + 95) + 0.3 * mid) * (0.35 + 0.65 * sky) * (0.5 + 0.5 * cav)
        mp = 0.24 * N.smoothstep(0.0, 0.5, N.n3(x / 0.9, y / 0.9, z / 0.9, seed + 96)) * (0.3 + 0.7 * sky) * cav
        ds = _at(X, o, h, x, y, z); ww = -(nx * W[0] + ny * W[1] + nz * W[2]) / wl
        du = 0.80 * math.exp(-max(ds - 0.003, 0.0) / 0.009) + 0.55 * sky * N.smoothstep(0.25, 0.75, nz) + 0.19 * N.smoothstep(0.1, 0.9, ww) * N.smoothstep(-0.2, 0.4, mid + big)
        for q, a in enumerate((tone, warm, cav, wet)):
            K[i, q] = int(min(max(a, 0.0), 1.0) * 255.0 + 0.5)
        for q, a in enumerate((blk, mp, rust, du * N.smoothstep(-0.3, 0.1, nz))):
            Q[i, q] = int(min(max(a, 0.0), 1.0) * 255.0 + 0.5)
    return K, Q


@njit(parallel=True, **_F)
def seen_from(P, Nn, E, G, cosmax):
    """Per vertex the smallest distance to an eye position that can see it (facing it, inside the lens), else 1e3."""
    o = np.empty(len(P), np.float32)
    for i in prange(len(P)):
        m = 1e3
        for e in range(len(E)):
            x = E[e, 0] - P[i, 0]; y = E[e, 1] - P[i, 1]; z = E[e, 2] - P[i, 2]; d = math.sqrt(x * x + y * y + z * z)
            if d >= m or x * Nn[i, 0] + y * Nn[i, 1] + z * Nn[i, 2] < -0.15 * d or -(x * G[e, 0] + y * G[e, 1] + z * G[e, 2]) < cosmax * d:
                continue
            m = d
        o[i] = m
    return o


@njit(parallel=True, **_F)
def sample(V, o, h, P):
    r = np.empty(len(P), np.float32)
    for i in prange(len(P)):
        r[i] = _at(V, o, h, P[i, 0], P[i, 1], P[i, 2])
    return r


def sample2(H, o, P):
    """Bilinear height field at the points' x, y."""
    a = np.clip((P[:, 0] - o[0]) / o[2], 0, H.shape[0] - 1.001); b = np.clip((P[:, 1] - o[1]) / o[2], 0, H.shape[1] - 1.001); i = a.astype(int); j = b.astype(int); a = a - i; b = b - j
    return (H[i, j] * (1 - a) + H[i + 1, j] * a) * (1 - b) + (H[i, j + 1] * (1 - a) + H[i + 1, j + 1] * a) * b


@njit(cache=True)
def grounded(V, G, o, h):
    """1 where rock is joined to the rock under the snow, 0 for air and for pieces that would hang loose."""
    n0, n1, n2 = V.shape; M = np.zeros((n0, n1, n2), np.uint8); st = np.empty((4000000, 3), np.int16); t = 0
    for i in range(n0):
        for j in range(n1):
            k = min(max(int((G[i, j] - 0.25 - o[2]) / h), 0), n2 - 1)
            for q in range(k + 1):
                if V[i, j, q] < 0.0:
                    M[i, j, q] = 1
            if V[i, j, k] < 0.0:
                st[t, 0] = i; st[t, 1] = j; st[t, 2] = k; t += 1
    while t > 0:
        t -= 1; i = st[t, 0]; j = st[t, 1]; k = st[t, 2]
        for q in range(6):
            a = i + (q == 0) - (q == 1); b = j + (q == 2) - (q == 3); c = k + (q == 4) - (q == 5)
            if 0 <= a < n0 and 0 <= b < n1 and 0 <= c < n2 and M[a, b, c] == 0 and V[a, b, c] < 0.0:
                M[a, b, c] = 1
                if t < len(st):
                    st[t, 0] = a; st[t, 1] = b; st[t, 2] = c; t += 1
    return M


@njit(parallel=True, **_F)
def loose(V, M, o, h, P):
    """Points on pieces that are not grounded; the voxels of those pieces become air."""
    r = np.zeros(len(P), np.bool_); n0, n1, n2 = V.shape
    for i in prange(len(P)):
        a = int((P[i, 0] - o[0]) / h + 0.5); b = int((P[i, 1] - o[1]) / h + 0.5); c = int((P[i, 2] - o[2]) / h + 0.5); g = 0; s = 0
        for x in range(max(a - 2, 0), min(a + 3, n0)):
            for y in range(max(b - 2, 0), min(b + 3, n1)):
                for z in range(max(c - 2, 0), min(c + 3, n2)):
                    g += M[x, y, z]; s += V[x, y, z] < 0.0
        r[i] = g == 0 or g < 0.25 * s
    return r


@njit(parallel=True, **_F)
def clear(V, M):
    for i in prange(V.shape[0]):
        for j in range(V.shape[1]):
            for k in range(V.shape[2]):
                if V[i, j, k] < 0.0 and M[i, j, k] == 0:
                    V[i, j, k] = 0.3


@njit(parallel=True, **_F)
def blur2(A, s):
    """Gaussian blur of a raster, s in cells."""
    m = int(3.0 * s) + 1; w = np.empty(2 * m + 1)
    for q in range(-m, m + 1):
        w[q + m] = math.exp(-0.5 * (q / s) ** 2)
    w /= w.sum(); n0, n1 = A.shape; B = np.zeros((n0, n1)); C_ = np.zeros((n0, n1))
    for i in prange(n0):
        for j in range(n1):
            v = 0.0
            for q in range(-m, m + 1):
                v += w[q + m] * A[min(max(i + q, 0), n0 - 1), j]
            B[i, j] = v
    for i in prange(n0):
        for j in range(n1):
            v = 0.0
            for q in range(-m, m + 1):
                v += w[q + m] * B[i, min(max(j + q, 0), n1 - 1)]
            C_[i, j] = v
    return C_


@njit(parallel=True, **_F)
def soften(D, B0, B1, B2, E, o, line):
    """Drift with a blur that grows with the distance E to the rock: the nearest rock jumps from piece to piece, wind does not.
    Exactly 0 within 1.15 m of the ski line."""
    O = np.zeros(D.shape)
    for i in prange(D.shape[0]):
        for j in range(D.shape[1]):
            e = max(E[i, j], 0.0)
            if e > 4.0:
                continue
            a = N.smoothstep(0.0, 0.14, e); b = N.smoothstep(0.10, 0.45, e); c = N.smoothstep(0.35, 1.0, e)
            v = D[i, j] + (B0[i, j] - D[i, j]) * a; v += (B1[i, j] - v) * b; v += (B2[i, j] - v) * c
            if abs(v) < 1e-5:
                continue
            x = o[0] + i * o[2]; y = o[1] + j * o[2]; f = 1e9
            for q in range(len(line)):
                f = min(f, (x - line[q, 0]) ** 2 + (y - line[q, 1]) ** 2)
            O[i, j] = v * N.smoothstep(1.15, 1.45, math.sqrt(f))
    return O


# --- one finished rock on another -------------------------------------------------------------------------------------------
@njit(parallel=True, **_F)
def dist(P, R):
    o = np.empty(len(P))
    for i in prange(len(P)):
        o[i] = rock_at(P[i, 0], P[i, 1], P[i, 2], R)[0]
    return o


@njit(**_F)
def stamp(V, T, lo, c, n0, n1, n2):
    """Cells (size c) that a surface runs through, and their neighbours."""
    B = np.zeros((n0, n1, n2), np.uint8)
    for t in range(len(T)):
        a = V[T[t, 0]]; u = V[T[t, 1]] - a; v = V[T[t, 2]] - a; m = int(max(math.sqrt((u * u).sum()), math.sqrt((v * v).sum()), math.sqrt(((u - v) ** 2).sum())) / (0.8 * c)) + 1
        for p in range(m + 1):
            for q in range(m + 1 - p):
                i = int((a[0] + (p * u[0] + q * v[0]) / m - lo[0]) / c); j = int((a[1] + (p * u[1] + q * v[1]) / m - lo[1]) / c); k = int((a[2] + (p * u[2] + q * v[2]) / m - lo[2]) / c)
                if 0 < i < n0 - 1 and 0 < j < n1 - 1 and 0 < k < n2 - 1:
                    B[i - 1:i + 2, j - 1:j + 2, k - 1:k + 2] = 1
    return B


@njit(**_F)
def hit(V, B, lo, c):
    o = np.zeros(len(V), np.bool_); n0, n1, n2 = B.shape
    for t in range(len(V)):
        i = int((V[t, 0] - lo[0]) / c); j = int((V[t, 1] - lo[1]) / c); k = int((V[t, 2] - lo[2]) / c)
        if 0 <= i < n0 and 0 <= j < n1 and 0 <= k < n2:
            o[t] = B[i, j, k] > 0
    return o
