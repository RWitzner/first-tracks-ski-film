"""Fractured alpine rock as a distance field, and its surface as a mesh (numba).

Gneiss and quartzite break along planes: the foliation and two steep joint sets, now and then an oblique one. A big
block is split again and again along these sets, into slabs of a few centimetres where the rock is shattered and into
metre blocks where it is massive. The pieces whose middle lies inside the wanted outline stay, the others have fallen
out. That gives stepped silhouettes, ledges along the foliation and cracks that end at older cracks, with detail that
is unevenly spread, none of which displacement noise can do.

World coordinates in metres. Everything is a pure function of the seeds."""
import math
import numpy as np
from numba import njit, prange
from shared import noise as N

_F = dict(fastmath=True, cache=True)
_S = dict(fastmath=False, cache=True)
MAXP = 26                       # planes per block


def frame(dip=24.0, azimuth=35.0):
    """Rows: a, b (strike and dip direction in the foliation plane), f (its upward normal). Azimuth from +Y towards +X."""
    d, p = math.radians(dip), math.radians(azimuth)
    f = np.array([math.sin(d) * math.sin(p), math.sin(d) * math.cos(p), math.cos(d)])
    a = np.array([1.0, 0, 0]) - f[0] * f; a /= np.linalg.norm(a)
    return np.stack([a, np.cross(f, a), f])


# --- the wanted outline ----------------------------------------------------------------------------------------
# rows: 0 cx, 1 cy, 2 hx, 3 hy, 4 cos, 5 sin, 6 top z at the centre, 7 slope of the top along u, 8 along v, 9 power, 10 flare, 11 bottom z
@njit(**_F)
def env_at(x, y, z, E, seed):
    """About the distance to the outline, negative inside."""
    e = 1e9
    for i in range(E.shape[0]):
        dx = x - E[i, 0]; dy = y - E[i, 1]
        if abs(dx) + abs(dy) > 2.0 * (E[i, 2] + E[i, 3]) + 6.0:
            continue
        u = dx * E[i, 4] + dy * E[i, 5]; v = -dx * E[i, 5] + dy * E[i, 4]
        dz = z - (E[i, 6] + E[i, 7] * u + E[i, 8] * v)
        g = E[i, 10] * min(max(-dz, 0.0), 8.0)
        hx = E[i, 2] + g; hy = E[i, 3] + g; p = E[i, 9]
        q = ((abs(u) / hx) ** p + (abs(v) / hy) ** p) ** (1.0 / p)
        d = max((q - 1.0) * min(hx, hy), dz)
        if d < e:
            e = d
    if e > 3.0:
        return e
    return e + 0.26 * N.n3(x / 1.9, y / 1.9, z / 1.9, seed) + 0.12 * N.n3(x / 0.7, y / 0.7, z / 0.7, seed + 1)


# --- splitting --------------------------------------------------------------------------------------------------
@njit(**_S)
def _corners(P, n, V, T):
    """Corners of the convex body n.x <= d. T: number of corners on every plane."""
    c = 0
    for i in range(n):
        T[i] = 0
    for i in range(n):
        for j in range(i + 1, n):
            ux = P[i, 1] * P[j, 2] - P[i, 2] * P[j, 1]; uy = P[i, 2] * P[j, 0] - P[i, 0] * P[j, 2]; uz = P[i, 0] * P[j, 1] - P[i, 1] * P[j, 0]
            if ux * ux + uy * uy + uz * uz < 1e-5:
                continue
            for k in range(j + 1, n):
                det = ux * P[k, 0] + uy * P[k, 1] + uz * P[k, 2]
                if abs(det) < 1e-4:
                    continue
                vx = P[j, 1] * P[k, 2] - P[j, 2] * P[k, 1]; vy = P[j, 2] * P[k, 0] - P[j, 0] * P[k, 2]; vz = P[j, 0] * P[k, 1] - P[j, 1] * P[k, 0]
                wx = P[k, 1] * P[i, 2] - P[k, 2] * P[i, 1]; wy = P[k, 2] * P[i, 0] - P[k, 0] * P[i, 2]; wz = P[k, 0] * P[i, 1] - P[k, 1] * P[i, 0]
                x = (P[i, 3] * vx + P[j, 3] * wx + P[k, 3] * ux) / det
                y = (P[i, 3] * vy + P[j, 3] * wy + P[k, 3] * uy) / det
                z = (P[i, 3] * vz + P[j, 3] * wz + P[k, 3] * uz) / det
                ok = True
                for m in range(n):
                    if m != i and m != j and m != k and P[m, 0] * x + P[m, 1] * y + P[m, 2] * z > P[m, 3] + 1e-7:
                        ok = False
                        break
                if ok and c < len(V):
                    V[c, 0] = x; V[c, 1] = y; V[c, 2] = z; c += 1
                    T[i] += 1; T[j] += 1; T[k] += 1
    return c


@njit(**_S)
def _tilt(n, s1, s2, u, v, o):
    """Turn the unit normal n a little towards the two directions u, v."""
    x = n[0] + s1 * u[0] + s2 * v[0]; y = n[1] + s1 * u[1] + s2 * v[1]; z = n[2] + s1 * u[2] + s2 * v[2]
    l = 1.0 / math.sqrt(x * x + y * y + z * z)
    o[0] = x * l; o[1] = y * l; o[2] = z * l


@njit(**_S)
def _shatter(x, y, z, i0, amp, seed):
    """0: massive, 1: shattered."""
    a = N.n3(x / 2.4, y / 2.4, z / 2.4, seed + 11); b = N.n3(x / 0.9, y / 0.9, z / 0.9, seed + 12)
    return min(max(i0 + amp * (a + 0.45 * b), 0.0), 1.0)


@njit(**_S)
def fracture(R0, E, F, seed, i0, amp, tmax, tmin, pluck, rng, smin):
    """Split the start body R0 (planes) down to blocks. Whether rock is there is decided once, on master blocks of about a
    metre, so the outcrop ends in large clean faces; the finer cracks run across those faces, and only some small pieces
    along the edges are gone. Returns planes (P, 4), their kind and gap, start index per block, and per block: centre,
    radius, size, massive 0..1, random numbers. Kinds: 0 foliation, 1 and 2 joints, 3 oblique, 4 chipped edge."""
    cap = 400000
    OP = np.empty((cap, 4)); OK_ = np.empty(cap, np.int8); OG = np.empty(cap)
    BS = np.empty(60000, np.int64); BI = np.empty((60000, 10))
    np_, nb = 0, 0
    S = np.empty((600, MAXP, 4)); SK = np.empty((600, MAXP), np.int8); SG = np.empty((600, MAXP)); SN = np.empty(600, np.int64); SS = np.zeros(600, np.int8)
    k = len(R0)
    S[0, :k] = R0; SK[0, :k] = 5; SG[0, :k] = 0.0; SN[0] = k; top = 1
    V = np.empty((400, 3)); T = np.empty(MAXP, np.int64); nn = np.empty(3)
    # joint normals, a little off the right angle
    j1 = np.empty(3); j2 = np.empty(3); f = F[2]
    _tilt(F[0], 0.26, 0.08, F[1], f, j1); _tilt(F[1], 0.13, -0.10, F[0], f, j2)
    P = np.empty((MAXP, 4)); K = np.empty(MAXP, np.int8); G = np.empty(MAXP)
    while top > 0:
        top -= 1
        n = SN[top]; P[:n] = S[top, :n]; K[:n] = SK[top, :n]; G[:n] = SG[top, :n]; kept = SS[top]
        nv = _corners(P, n, V, T)
        if nv < 4:
            continue
        # planes that no longer touch the body go
        m = 0
        for i in range(n):
            if T[i] >= 3:
                P[m] = P[i]; K[m] = K[i]; G[m] = G[i]; m += 1
        n = m
        cx = cy = cz = 0.0
        for i in range(nv):
            cx += V[i, 0]; cy += V[i, 1]; cz += V[i, 2]
        cx /= nv; cy /= nv; cz /= nv
        R = 0.0; e0 = 1e9; e1 = -1e9; a0 = 1e9; a1 = -1e9; b0 = 1e9; b1 = -1e9
        for i in range(nv):
            R = max(R, (V[i, 0] - cx) ** 2 + (V[i, 1] - cy) ** 2 + (V[i, 2] - cz) ** 2)
            q = V[i, 0] * f[0] + V[i, 1] * f[1] + V[i, 2] * f[2]; e0 = min(e0, q); e1 = max(e1, q)
            q = V[i, 0] * j1[0] + V[i, 1] * j1[1] + V[i, 2] * j1[2]; a0 = min(a0, q); a1 = max(a1, q)
            q = V[i, 0] * j2[0] + V[i, 1] * j2[1] + V[i, 2] * j2[2]; b0 = min(b0, q); b1 = max(b1, q)
        R = math.sqrt(R)
        e = env_at(cx, cy, cz, E, seed)
        if e > R + 0.45:
            continue                                    # all of it outside the outline
        hf, ha, hb = e1 - e0, a1 - a0, b1 - b0
        I = _shatter(cx, cy, cz, i0, amp, seed)
        if kept == 0 and max(hf, max(ha, hb)) < (0.65 + 1.55 * (1.0 - I)) * (0.75 + 0.5 * rng.random()):
            c = 0
            for i in range(nv):
                c += env_at(V[i, 0], V[i, 1], V[i, 2], E, seed) < 0.10
            if e > 0.10 or c < (0.42 + 0.22 * rng.random()) * nv:
                continue
            kept = 1
        split = -1
        if e > -(R + 0.35) or R > 3.0:                  # near the surface: down to its natural size
            tt = math.exp(math.log(tmax) + (math.log(tmin) - math.log(tmax)) * I) * math.exp(0.38 * rng.standard_normal())
            ll = min(tt * (0.85 + 2.1 * rng.random()), 1.9)
            r0 = hf / tt; r1 = ha / ll; r2 = hb / (ll * (0.7 + 0.8 * rng.random()))
            rm = max(r0, max(r1, r2))
            if rm > 1.25 and max(hf, max(ha, hb)) > smin:
                split = 0 if r0 == rm else (1 if r1 == rm else 2)
        if split < 0 or n >= MAXP - 5 or top > 590:
            if kept == 0 and e > 0.0:
                continue
            if e > 0.18 + 0.75 * rng.random() or (e > -0.6 * R - 0.05 and rng.random() < pluck):
                continue
            if nb >= len(BS) - 1 or np_ + MAXP >= cap:
                break
            # knocked-off corners and edges on the outside
            size = min(hf, min(ha, hb))
            nc = 0
            if e > -(R + 0.05):
                nc = int(1.0 + 3.4 * rng.random())
            for c in range(nc):
                if n >= MAXP - 1:
                    break
                i = rng.integers(0, nv)
                if env_at(V[i, 0], V[i, 1], V[i, 2], E, seed) < -0.25:
                    continue
                nn[0] = nn[1] = nn[2] = 0.0
                for q in range(n):
                    if K[q] != 4 and P[q, 0] * V[i, 0] + P[q, 1] * V[i, 1] + P[q, 2] * V[i, 2] > P[q, 3] - 1e-5:
                        w = 0.06 + rng.random() ** 1.6
                        nn[0] += w * P[q, 0]; nn[1] += w * P[q, 1]; nn[2] += w * P[q, 2]
                l = math.sqrt(nn[0] ** 2 + nn[1] ** 2 + nn[2] ** 2)
                if l < 0.2:
                    continue
                nn /= l
                P[n, 0] = nn[0]; P[n, 1] = nn[1]; P[n, 2] = nn[2]
                P[n, 3] = nn[0] * V[i, 0] + nn[1] * V[i, 1] + nn[2] * V[i, 2] - min(0.07 + 0.35 * size, 0.24) * (0.12 + 0.88 * rng.random() ** 2)
                K[n] = 4; G[n] = 0.0; n += 1
            BS[nb] = np_
            for i in range(n):
                OP[np_] = P[i]; OK_[np_] = K[i]; OG[np_] = G[i]; np_ += 1
            BI[nb, 0] = cx; BI[nb, 1] = cy; BI[nb, 2] = cz; BI[nb, 3] = R; BI[nb, 4] = size; BI[nb, 5] = 1.0 - I
            for q in range(6, 10):
                BI[nb, q] = rng.random()
            nb += 1
            continue
        # cut it
        lo, hi, ext = (e0, e1, hf) if split == 0 else ((a0, a1, ha) if split == 1 else (b0, b1, hb))
        s = min(max(0.5 + 0.21 * rng.standard_normal(), 0.16), 0.84)
        big = min(max(ha, hb), 6.0)
        kind = split
        if split == 0:
            t = 0.020 + 0.030 / (1.0 + big)
            _tilt(f, t * rng.standard_normal(), t * rng.standard_normal(), F[0], F[1], nn)
        else:
            u = j2 if split == 1 else j1; c = j1 if split == 1 else j2
            q = rng.random()
            if q < 0.20:
                kind = 3; t = 0.75 * (1.0 if rng.random() < 0.5 else -1.0) * (0.6 + 0.6 * rng.random())
                _tilt(c, t, 0.10 * rng.standard_normal(), u, f, nn)
            elif q < 0.34:
                kind = 3; t = 0.55 * (1.0 if rng.random() < 0.5 else -1.0) * (0.7 + 0.7 * rng.random())
                _tilt(c, 0.1 * rng.standard_normal(), t, u, f, nn)
            else:
                _tilt(c, 0.13 * rng.standard_normal(), 0.10 * rng.standard_normal(), u, f, nn)
        d0 = 1e9; d1 = -1e9
        for i in range(nv):
            q = V[i, 0] * nn[0] + V[i, 1] * nn[1] + V[i, 2] * nn[2]; d0 = min(d0, q); d1 = max(d1, q)
        d = d0 + s * (d1 - d0)
        gap = 0.075 * rng.random() ** 5 * min(big, 3.0) ** 0.5        # most joints are tight, a few stand open
        if gap < 0.016:
            gap = 0.0
        for side in range(2):
            sg = 1.0 if side == 0 else -1.0
            S[top, :n] = P[:n]; SK[top, :n] = K[:n]; SG[top, :n] = G[:n]
            S[top, n, 0] = sg * nn[0]; S[top, n, 1] = sg * nn[1]; S[top, n, 2] = sg * nn[2]; S[top, n, 3] = sg * d
            SK[top, n] = kind; SG[top, n] = 0.5 * gap; SN[top] = n + 1; SS[top] = kept; top += 1
    BS[nb] = np_
    return OP[:np_].copy(), OK_[:np_].copy(), OG[:np_].copy(), BS[:nb + 1].copy(), BI[:nb].copy()


# --- beds of very different thickness -----------------------------------------------------------------------------------
def strata(rng, lo, hi, thick, thin, start=0.0, beds=()):
    """Limits between the beds along the foliation normal: one or two massive beds, a pack of thin sheets, and so on.
    beds: thicknesses that are set by hand, from start upwards. Second result: the bed above each limit, 0 massive, 1 thin (below 0.2 m)."""
    if len(beds):
        a, ka = strata(rng, lo, start - 0.5 * thick, thick, thin); b, kb = strata(rng, start + sum(beds), hi, thick, thin); m = start + np.concatenate([[0.0], np.cumsum(beds)[:-1]])
        a, ka = a[a < start - 0.05], ka[:int((a < start - 0.05).sum())]; return np.concatenate([a, m, b]), np.concatenate([ka, np.array(beds) < 0.2, kb]).astype(np.int64)
    w = [lo]; k = []
    while w[-1] < hi:
        for _ in range(1 + int(rng.random() < 0.35)):
            w.append(w[-1] + thick * math.exp(0.50 * rng.standard_normal())); k.append(0)
        for _ in range(int(rng.integers(0, 6))):
            w.append(w[-1] + thin * math.exp(0.55 * rng.standard_normal())); k.append(1)
    return np.array(w), np.array(k + [0], np.int64)


@njit(**_S)
def _where(x, y, z, slack, E, seed):
    """Which part a point belongs to, how far it is from that part's sides (negative inside) and from its top."""
    b = 0; eb = 1e9; db = 1e9; tb = 1e9
    for i in range(E.shape[0]):
        dx = x - E[i, 0]; dy = y - E[i, 1]; u = dx * E[i, 4] + dy * E[i, 5]; v = -dx * E[i, 5] + dy * E[i, 4]
        dz = z - (E[i, 6] + E[i, 7] * u + E[i, 8] * v); g = E[i, 10] * min(max(-dz, 0.0), 8.0)
        hx = E[i, 2] + g; hy = E[i, 3] + g; p = E[i, 9]
        d = (((abs(u) / hx) ** p + (abs(v) / hy) ** p) ** (1.0 / p) - 1.0) * min(hx, hy); e = max(d, dz - slack)
        if e < eb:
            eb = e; b = i; db = d; tb = dz
    return b, db + 0.26 * N.n3(x / 1.9, y / 1.9, z / 1.9, seed) + 0.12 * N.n3(x / 0.7, y / 0.7, z / 0.7, seed + 1), tb


@njit(**_S)
def quarry(R0, E, F, seed, W, WK, mas, i0, amp, pluck, rec, weld, step, rng):
    """Like fracture, for rock whose beds run through the whole outcrop. Limits W between massive beds and packs of thin
    sheets (WK), joints as far apart as the bed is thick, so blocks of a hand and of two metres lie side by side. Whether
    a block is there is decided bed by bed. The thin packs weather back by about rec metres. The top is no staircase of beds:
    it breaks along large sheets that follow the slope. mas: size of the largest blocks, weld: share of packs that never opened, step: how
    far the top sheets lie apart in height."""
    cap = 400000
    OP = np.empty((cap, 4)); OK_ = np.empty(cap, np.int8); OG = np.empty(cap)
    BS = np.empty(60000, np.int64); BI = np.empty((60000, 10)); np_, nb = 0, 0
    S = np.empty((900, MAXP, 4)); SK = np.empty((900, MAXP), np.int8); SG = np.empty((900, MAXP)); SN = np.empty(900, np.int64); SS = np.zeros(900, np.int8)
    k = len(R0); S[0, :k] = R0; SK[0, :k] = 5; SG[0, :k] = 0.0; SN[0] = k; top = 1
    V = np.empty((400, 3)); T = np.empty(MAXP, np.int64); nn = np.empty(3); j1 = np.empty(3); j2 = np.empty(3); f = F[2]
    _tilt(F[0], 0.26, 0.08, F[1], f, j1); _tilt(F[1], 0.13, -0.10, F[0], f, j2)
    P = np.empty((MAXP, 4)); K = np.empty(MAXP, np.int8); G = np.empty(MAXP)
    while top > 0:
        top -= 1
        n = SN[top]; P[:n] = S[top, :n]; K[:n] = SK[top, :n]; G[:n] = SG[top, :n]; stage = SS[top]      # 0 undecided, 1 there, 2 there and its sheets welded
        nv = _corners(P, n, V, T)
        if nv < 4:
            continue
        m = 0
        for i in range(n):
            if T[i] >= 3:
                P[m] = P[i]; K[m] = K[i]; G[m] = G[i]; m += 1
        n = m; cx = cy = cz = 0.0
        for i in range(nv):
            cx += V[i, 0]; cy += V[i, 1]; cz += V[i, 2]
        cx /= nv; cy /= nv; cz /= nv
        R = 0.0; e0 = 1e9; e1 = -1e9; a0 = 1e9; a1 = -1e9; b0 = 1e9; b1 = -1e9
        for i in range(nv):
            R = max(R, (V[i, 0] - cx) ** 2 + (V[i, 1] - cy) ** 2 + (V[i, 2] - cz) ** 2)
            q = V[i, 0] * f[0] + V[i, 1] * f[1] + V[i, 2] * f[2]; e0 = min(e0, q); e1 = max(e1, q)
            q = V[i, 0] * j1[0] + V[i, 1] * j1[1] + V[i, 2] * j1[2]; a0 = min(a0, q); a1 = max(a1, q)
            q = V[i, 0] * j2[0] + V[i, 1] * j2[1] + V[i, 2] * j2[2]; b0 = min(b0, q); b1 = max(b1, q)
        R = math.sqrt(R); hf, ha, hb = e1 - e0, a1 - a0, b1 - b0
        if env_at(cx, cy, cz, E, seed) > R + 0.45:
            continue
        # the limit of beds nearest to the middle of the body
        lim = -1; q = 1e9; mid = 0.5 * (e0 + e1); wk = 0
        for i in range(1, len(W) - 1):
            if W[i] <= mid:
                wk = WK[i]
            if e0 + 0.012 < W[i] < e1 - 0.012 and (stage == 1 or WK[i] == 0 or WK[i - 1] == 0) and abs(W[i] - mid) < q:
                q = abs(W[i] - mid); lim = i
        I = N.smoothstep(0.30, 0.75, _shatter(cx, cy, cz, i0, amp, seed)); split = -1; ip, es, et = _where(cx, cy, cz, 0.5 * hf, E, seed)
        if stage == 0:
            M = mas * (0.70 + 0.60 * rng.random()); r0 = hf / (1.6 * M) if lim >= 0 else 0.0; r1 = ha / M; r2 = hb / (0.85 * M); rm = max(r0, max(r1, r2))
            if rm > 1.0:
                split = 0 if r0 == rm else (1 if r1 == rm else 2)
            elif lim >= 0:
                split = 0
            else:
                c = 0; low = 1e9; far = -1e9
                for i in range(nv):
                    _, q, t = _where(V[i, 0], V[i, 1], V[i, 2], 9.0, E[ip:ip + 1], seed); c += q < 0.12; low = min(low, t); far = max(far, q)
                if es > 0.12 or c < 0.45 * nv or far > 1.25 or low > -0.08:
                    continue
                stage = 2 if wk == 1 and rng.random() < weld else 1
                S[top, :n] = P[:n]; SK[top, :n] = K[:n]; SG[top, :n] = G[:n]; SN[top] = n; SS[top] = stage; top += 1
                continue
        elif max(es, et) > -(R + 0.35) or R > 3.0:
            if lim >= 0:
                split = 0
            else:
                sheet = wk == 1 and hf < 0.20
                if sheet:
                    ll = min(0.08 + hf * (2.0 + 6.0 * rng.random()), 1.0)
                else:
                    ll = min(max(hf * (0.9 + 1.9 * rng.random()) * (1.0 - 0.75 * I), 0.16), 2.6)
                r1 = ha / ll; r2 = hb / (ll * (0.7 + 0.8 * rng.random())); r0 = 0.0
                if not sheet and I > 0.45:                  # shattered zones: cracks along the layers inside a bed too
                    r0 = hf / ((0.08 + 0.55 * (1.0 - I)) * math.exp(0.40 * rng.standard_normal()))
                rm = max(r0, max(r1, r2))
                if rm > 1.25 and max(hf, max(ha, hb)) > 0.13:
                    split = 0 if r0 == rm else (1 if r1 == rm else 2)
        if split < 0 or n >= MAXP - 7 or top > 890:
            if stage == 0:
                continue
            size = min(hf, min(ha, hb))
            if wk == 1 and hf < 0.20 and es > -rec * (0.3 + 1.3 * rng.random()):
                continue
            if es > -0.6 * R - 0.05 and rng.random() < pluck * (1.0 if size < 0.35 else 0.4):
                continue
            # large sheets along the slope end the outcrop upwards, each at its own depth
            co, si = E[ip, 4], E[ip, 5]; _, _, w = N.cell2(cx / 1.7 + 0.4 * N.n2(cx / 1.1, cy / 1.1, seed + 18), cy / 1.7, seed + 17)
            i = int(w * 1e6); gx = E[ip, 7] * co - E[ip, 8] * si + 0.55 * step * (N.rnd(i, 1, 1, seed) - 0.5); gy = E[ip, 7] * si + E[ip, 8] * co + 0.55 * step * (N.rnd(i, 2, 1, seed) - 0.5)
            l = 1.0 / math.sqrt(gx * gx + gy * gy + 1.0); nn[0] = -gx * l; nn[1] = -gy * l; nn[2] = l
            d = nn[0] * E[ip, 0] + nn[1] * E[ip, 1] + nn[2] * (E[ip, 6] - step * N.rnd(i, 3, 1, seed) ** 2); d0 = 1e9; d1 = -1e9
            for i in range(nv):
                q = V[i, 0] * nn[0] + V[i, 1] * nn[1] + V[i, 2] * nn[2]; d0 = min(d0, q); d1 = max(d1, q)
            if d0 > d - 0.04:
                continue
            if d1 > d + 0.003:
                P[n, 0] = nn[0]; P[n, 1] = nn[1]; P[n, 2] = nn[2]; P[n, 3] = d; K[n] = 3; G[n] = 0.0; n += 1
            if nb >= len(BS) - 1 or np_ + MAXP >= cap:
                break
            nc = int(1.0 + 3.6 * rng.random()) if max(es, et) > -(R + 0.05) else 0
            for c in range(nc):
                if n >= MAXP - 1:
                    break
                i = rng.integers(0, nv); nn[0] = nn[1] = nn[2] = 0.0
                for q in range(n):
                    if K[q] != 4 and P[q, 0] * V[i, 0] + P[q, 1] * V[i, 1] + P[q, 2] * V[i, 2] > P[q, 3] - 1e-5:
                        w = 0.06 + rng.random() ** 1.6; nn[0] += w * P[q, 0]; nn[1] += w * P[q, 1]; nn[2] += w * P[q, 2]
                l = math.sqrt(nn[0] ** 2 + nn[1] ** 2 + nn[2] ** 2)
                if l < 0.2:
                    continue
                nn /= l; P[n, 0] = nn[0]; P[n, 1] = nn[1]; P[n, 2] = nn[2]
                P[n, 3] = nn[0] * V[i, 0] + nn[1] * V[i, 1] + nn[2] * V[i, 2] - min(0.05 + 0.33 * size, 0.42) * (0.10 + 0.90 * rng.random() ** 2.2)
                K[n] = 4; G[n] = 0.0; n += 1
            BS[nb] = np_
            for i in range(n):
                OP[np_] = P[i]; OK_[np_] = K[i]; OG[np_] = G[i]; np_ += 1
            BI[nb, 0] = cx; BI[nb, 1] = cy; BI[nb, 2] = cz; BI[nb, 3] = R; BI[nb, 4] = size; BI[nb, 5] = 1.0 - I
            for q in range(6, 10):
                BI[nb, q] = rng.random()
            nb += 1
            continue
        kind = split; big = min(max(ha, hb), 6.0)
        if split == 0 and lim >= 0:
            nn[0] = f[0]; nn[1] = f[1]; nn[2] = f[2]; d = W[lim]
        else:
            s = min(max(0.5 + 0.22 * rng.standard_normal(), 0.14), 0.86)
            if split == 0:
                t = 0.020 + 0.030 / (1.0 + big); _tilt(f, t * rng.standard_normal(), t * rng.standard_normal(), F[0], F[1], nn)
            else:
                u = j2 if split == 1 else j1; c_ = j1 if split == 1 else j2; q = rng.random()
                if q < 0.18:
                    kind = 3; t = 0.75 * (1.0 if rng.random() < 0.5 else -1.0) * (0.6 + 0.6 * rng.random()); _tilt(c_, t, 0.10 * rng.standard_normal(), u, f, nn)
                elif q < 0.34:
                    kind = 3; t = 0.55 * (1.0 if rng.random() < 0.5 else -1.0) * (0.7 + 0.7 * rng.random()); _tilt(c_, 0.1 * rng.standard_normal(), t, u, f, nn)
                else:
                    _tilt(c_, 0.14 * rng.standard_normal(), 0.11 * rng.standard_normal(), u, f, nn)
            d0 = 1e9; d1 = -1e9
            for i in range(nv):
                q = V[i, 0] * nn[0] + V[i, 1] * nn[1] + V[i, 2] * nn[2]; d0 = min(d0, q); d1 = max(d1, q)
            d = d0 + s * (d1 - d0)
        gap = 0.13 * rng.random() ** 3.5 if stage == 0 and split > 0 else 0.070 * rng.random() ** 5 * min(big, 3.0) ** 0.5     # the long joints stand open more often
        if gap < 0.016:
            gap = 0.0
        for side in range(2):
            sg = 1.0 if side == 0 else -1.0
            S[top, :n] = P[:n]; SK[top, :n] = K[:n]; SG[top, :n] = G[:n]
            S[top, n, 0] = sg * nn[0]; S[top, n, 1] = sg * nn[1]; S[top, n, 2] = sg * nn[2]; S[top, n, 3] = sg * d
            SK[top, n] = kind; SG[top, n] = 0.5 * gap; SN[top] = n + 1; SS[top] = stage; top += 1
    BS[nb] = np_
    return OP[:np_].copy(), OK_[:np_].copy(), OG[:np_].copy(), BS[:nb + 1].copy(), BI[:nb].copy()


def boulder(rng, c, size, tilt, flat=(0.42, 0.80)):
    """A fallen block: a box of about `size` metres, turned any way round and tilted, corners knocked off. Planes, their kinds, radius."""
    h = 0.5 * size * np.array([1.0, rng.uniform(0.60, 0.95), rng.uniform(*flat)]); a, b = rng.uniform(0, 2 * math.pi, 2)
    k = np.array([math.cos(b), math.sin(b), 0.0]); q = math.radians(tilt); z = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    A = np.eye(3) + math.sin(q) * z + (1 - math.cos(q)) * z @ z; A = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1.0]]) @ A.T
    A = A + 0.10 * rng.standard_normal((3, 3)); A /= np.linalg.norm(A, axis=1, keepdims=True); c = np.asarray(c, np.float64)
    P = [[*(s * A[i]), s * A[i] @ c + h[i]] for i in range(3) for s in (1.0, -1.0)]; K = [2, 2, 1, 1, 0, 0]
    for s in rng.permutation(8)[:rng.integers(4, 8)]:
        g = np.array([1.0 if s >> i & 1 else -1.0 for i in range(3)]); w = 0.08 + rng.random(3) ** 1.4; n = (g * w) @ A; n /= np.linalg.norm(n); v = c + (g * h) @ A
        P.append([*n, n @ v - size * rng.uniform(0.05, 0.24)]); K.append(4)
    return np.array(P), np.array(K, np.int8), float(np.linalg.norm(h))


def solid(P):
    """Corners and triangles of the convex body n.x <= d, for pieces too small for the contouring grid."""
    V = np.empty((400, 3)); T = np.empty(max(len(P), MAXP), np.int64); V = V[:_corners(np.ascontiguousarray(P), len(P), V, T)].copy(); t = []
    if len(V):
        V = V[np.unique(np.round(V, 6), axis=0, return_index=True)[1]]
    for p in P:
        i = np.flatnonzero(np.abs(V @ p[:3] - p[3]) < 1e-5)
        if len(i) >= 3:
            q = V[i] - V[i].mean(0); u = q[0] / np.linalg.norm(q[0]); w = np.cross(p[:3], u); i = i[np.argsort(np.arctan2(q @ w, q @ u))]
            t += [(i[0], i[j], i[j + 1]) for j in range(1, len(i) - 1)]
    return V, np.array(t, np.int32).reshape(-1, 3)


@njit(**_S)
def _bins(BI, org, cell, dim, pad):
    n = len(BI); cnt = np.zeros(dim[0] * dim[1] * dim[2] + 1, np.int64)
    for ps in range(2):
        if ps == 1:
            s = 0
            for i in range(len(cnt)):
                c = cnt[i]; cnt[i] = s; s += c
            L = np.empty(s, np.int32); fill = cnt.copy()
        for b in range(n):
            r = BI[b, 3] + pad
            i0 = max(int((BI[b, 0] - r - org[0]) / cell), 0); i1 = min(int((BI[b, 0] + r - org[0]) / cell), dim[0] - 1)
            j0 = max(int((BI[b, 1] - r - org[1]) / cell), 0); j1 = min(int((BI[b, 1] + r - org[1]) / cell), dim[1] - 1)
            k0 = max(int((BI[b, 2] - r - org[2]) / cell), 0); k1 = min(int((BI[b, 2] + r - org[2]) / cell), dim[2] - 1)
            rr = (r + 0.87 * cell) ** 2
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    for k in range(k0, k1 + 1):
                        dx = org[0] + (i + .5) * cell - BI[b, 0]; dy = org[1] + (j + .5) * cell - BI[b, 1]; dz = org[2] + (k + .5) * cell - BI[b, 2]
                        if dx * dx + dy * dy + dz * dz > rr:
                            continue
                        c = (i * dim[1] + j) * dim[2] + k
                        if ps == 0:
                            cnt[c] += 1
                        else:
                            L[fill[c]] = b; fill[c] += 1
    return cnt, L


# --- the field ----------------------------------------------------------------------------------------------------
@njit(inline="always", **_F)
def _part(x, j, seed):
    """Unevenly spaced steps along a line: which one holds x, and how far x is from its nearer end."""
    i = int(math.floor(x)); b = i + 0.70 * (N.rnd(i, j, 7, seed) - 0.5)
    if x < b:
        c = i - 1 + 0.70 * (N.rnd(i - 1, j, 7, seed) - 0.5)
        return i - 1, min(x - c, b - x)
    c = i + 1 + 0.70 * (N.rnd(i + 1, j, 7, seed) - 0.5)
    if x < c:
        return i, min(x - b, c - x)
    d = i + 2 + 0.70 * (N.rnd(i + 2, j, 7, seed) - 0.5)
    return i + 1, min(x - c, d - x)


@njit(**_F)
def _union(x, y, z, R, env, lim):
    """Distance to the nearest block, which block, which of its planes. Tight joints overlap by a hair, so the inside is closed."""
    P, K, G, BS, BI, gs, gl, org, gi, E, F = R
    cell = gi[3] * 1e-4
    i = int((x - org[0]) / cell); j = int((y - org[1]) / cell); k = int((z - org[2]) / cell)
    if x < org[0] or y < org[1] or z < org[2] or i >= gi[0] or j >= gi[1] or k >= gi[2]:
        return lim, -1, -1
    c = (i * gi[1] + j) * gi[2] + k
    best = lim; bb = -1; bp = -1
    op = N.smoothstep(-0.55, -0.22, env)                # joints stand open near the outside only
    rk = 0.004 + 0.020 * N.smoothstep(-0.1, 0.7, N.n3(x / 0.6, y / 0.6, z / 0.6, gi[4] + 41)); lev = gi[5] * 1e-3
    if lev > 0.0:                                       # chipped edges, worn in one place and sharp in the next
        rk += lev * op * 0.13 * N.smoothstep(0.02, 0.50, N.n3(x / 0.21, y / 0.21, z / 0.21, gi[4] + 42))
    for q in range(gs[c], gs[c + 1]):
        b = gl[q]
        dx = x - BI[b, 0]; dy = y - BI[b, 1]; dz = z - BI[b, 2]; r = BI[b, 3] + best
        if dx * dx + dy * dy + dz * dz > r * r:
            continue
        d1 = -1e9; d2 = -1e9; i1 = -1
        for m in range(BS[b], BS[b + 1]):
            d = P[m, 0] * x + P[m, 1] * y + P[m, 2] * z - P[m, 3] + G[m] * op - 0.0008
            if d > d1:
                d2 = d1; d1 = d; i1 = m
                if d1 > best + 0.03:
                    break
            elif d > d2:
                d2 = d
        if d1 > best + 0.03:
            continue
        kk = rk * (0.4 + 1.2 * BI[b, 8])
        if lev > 0.0:
            kk = min(kk, 0.55 * BI[b, 4])
        if d1 - d2 < kk:
            d1 += (kk - d1 + d2) ** 2 / (4.0 * kk)
        if d1 < best:
            best = d1; bb = b; bp = i1
    return best, bb, bp


@njit(**_F)
def rock_at(x, y, z, R):
    """Signed distance (metres, reliable within ~10 cm of the surface), block, plane."""
    P, K, G, BS, BI, gs, gl, org, gi, E, F = R
    seed = gi[4]; lev = gi[5] * 1e-3                    # lev: 0 clean breaks, 1 battered
    # the foliation is never quite flat
    wx = 0.045 * N.n3(x / 1.7, y / 1.7, z / 1.7, seed + 31); wy = 0.045 * N.n3(x / 1.7, y / 1.7, z / 1.7, seed + 32); wz = 0.055 * N.n3(x / 2.1, y / 2.1, z / 2.1, seed + 33)
    wx += 0.014 * N.n3(x / 0.42, y / 0.42, z / 0.42, seed + 34); wy += 0.014 * N.n3(x / 0.42, y / 0.42, z / 0.42, seed + 35); wz += 0.010 * N.n3(x / 0.42, y / 0.42, z / 0.42, seed + 36)
    X, Y, Z = x + wx, y + wy, z + wz
    e = env_at(x, y, z, E, seed)
    if e > 1.5:
        return min(e - 0.9, 0.5), -1, -1
    d, b, p = _union(X, Y, Z, R, e, 0.12)
    if b < 0 or d > 0.085 or d < -0.085 - 0.13 * lev:
        return d, b, p
    nx, ny, nz = P[p, 0], P[p, 1], P[p, 2]
    h = 0.034 - (min(d, 0.0) if lev > 0.0 else 0.0)      # always looked at from just in front of the face, however deep the step
    o, _, _ = _union(X + h * nx, Y + h * ny, Z + h * nz, R, e, 0.12)
    s = N.smoothstep(0.004, 0.028, o)                   # 1 on faces that look out into the open, 0 in joints
    if s <= 0.0:
        return d, b, p
    f = F[2]
    w = f[0] * X + f[1] * Y + f[2] * Z
    c = nx * f[0] + ny * f[1] + nz * f[2]
    q = math.sqrt(max(1.0 - c * c, 1e-6))
    tx = (ny * f[2] - nz * f[1]) / q; ty = (nz * f[0] - nx * f[2]) / q; tz = (nx * f[1] - ny * f[0]) / q
    l = tx * X + ty * Y + tz * Z
    ms = BI[b, 5]                                        # massive blocks have clean faces, schistose ones break in flags
    r = 0.022 * BI[b, 6] ** 2; sz = N.smoothstep(0.06, 0.34, BI[b, 4])      # small blocks lose less
    rough = 0.35 + 0.65 * N.smoothstep(-0.35, 0.4, N.n3(X / 1.1, Y / 1.1, Z / 1.1, seed + 51))
    if K[p] != 0 and q > 0.45:
        w2 = w + (0.010 + 0.022 * lev) * N.n3(X / 0.35, Y / 0.35, Z / 0.35, seed + 52)
        a1 = (0.010 + 0.034 * (1.0 - ms)) * rough * (1.0 + 0.8 * lev)
        if lev > 0.0:                                    # whole pieces off the face, a hand to half a metre long
            w3 = w + 0.050 * N.n3(X / 0.55, Y / 0.55, Z / 0.55, seed + 55); l3 = l + 0.10 * N.n3(X / 0.30, Y / 0.30, Z / 0.30, seed + 56)
            i, _ = _part(w3 / 0.19, 0, seed + 67); k, _ = _part(l3 / 0.46 + 3.3 * N.rnd(i, 7, 1, seed), i, seed + 68)
            r += lev * 0.115 * sz * N.rnd(i, k, 4, seed + 69) ** 2
        i, _ = _part(w2 / 0.074, 0, seed + 61); k, _ = _part(l / 0.36 + 7.3 * N.rnd(i, 5, 1, seed), i, seed + 62)
        r += a1 * N.rnd(i, k, 2, seed + 63) ** 2
        i, _ = _part(w2 / 0.026, 0, seed + 64); k, _ = _part(l / 0.15 + 5.1 * N.rnd(i, 6, 1, seed), i, seed + 65)
        r += 0.42 * a1 * N.rnd(i, k, 3, seed + 66) ** 2
    else:
        # split surfaces: thin sheets that end in low, ragged steps
        u = F[0, 0] * X + F[0, 1] * Y + F[0, 2] * Z; v = F[1, 0] * X + F[1, 1] * Y + F[1, 2] * Z
        t = 1.9 * N.n2(u / 0.55, v / 0.42, seed + 71) + 0.7 * N.n2(u / 0.17, v / 0.15, seed + 72) + 3.0 * BI[b, 7]
        r += 0.008 * rough * (t - math.floor(t) > 0.5) + 0.006 * rough * abs(math.floor(t) % 3)
        if lev > 0.0:
            t = 3.1 * N.n2(u / 0.70, v / 0.55, seed + 73) + 0.9 * N.n2(u / 0.18, v / 0.18, seed + 74) + 5.0 * BI[b, 7]
            r += lev * 0.024 * (math.floor(t) % 3)
    r += 0.0042 * rough * N.n3(X / 0.13, Y / 0.13, Z / 0.13, seed + 81) + 0.0022 * N.n3(X / 0.05, Y / 0.05, Z / 0.05, seed + 82)
    if lev > 0.0:                                        # knocks and hollows
        r += lev * (0.013 * N.n3(X / 0.28, Y / 0.28, Z / 0.28, seed + 83) + 0.008 * N.n3(X / 0.11, Y / 0.11, Z / 0.11, seed + 84) + 0.13 * sz * max(N.n3(X / 0.25, Y / 0.25, Z / 0.25, seed + 85) - 0.26, 0.0))
    return d + s * r, b, p


class Rock:
    """One outcrop: its blocks and the lookup grid. `args` goes into the numba functions."""

    def __init__(self, E, F, seed, shatter=0.45, amp=0.5, tmax=0.95, tmin=0.11, pluck=0.10, smin=0.12, gaps=1.0, rough=0.0, beds=None, stones=()):
        """beds: use quarry with these settings (thick, thin, master, recess, weld). stones: fallen blocks, rows x, y, z, size, tilt."""
        E = np.asarray(E, np.float64)
        rng = np.random.default_rng(seed)
        r = np.maximum(E[:, 2], E[:, 3]) + E[:, 10] * 4.0 + 2.3
        lo = np.array([(E[:, 0] - r).min(), (E[:, 1] - r).min(), E[:, 11].min()]); hi = np.array([(E[:, 0] + r).max(), (E[:, 1] + r).max(), E[:, 6].max() + 1.8])
        c = 0.5 * (lo + hi); q = np.linalg.norm(hi - lo) / 2
        R0 = np.array([[*(s * F[i]), s * F[i] @ c + q] for i in range(3) for s in (1.0, -1.0)])
        if beds is None:
            P, K, G, BS, BI = fracture(R0, E, F, seed, shatter, amp, tmax, tmin, pluck, rng, smin)
        else:
            W, WK = strata(rng, F[2] @ c - q, F[2] @ c + q, beds["thick"], beds["thin"], beds.get("start", 0.0), beds.get("set", ()))
            P, K, G, BS, BI = quarry(R0, E, F, seed, W, WK, beds["master"], shatter, amp, pluck, beds["recess"], beds["weld"], beds.get("step", 0.36), rng)
        G = G * gaps                                                             # gaps < 1 closes open joints
        self.parts = len(E)
        for x, y, z, size, tilt in stones:
            p, k, rad = boulder(rng, (x, y, z), size, tilt); P = np.vstack([P, p]); K = np.append(K, k); G = np.append(G, np.zeros(len(p))); BS = np.append(BS, len(P))
            BI = np.vstack([BI, [x, y, z, rad, 0.6 * size, 0.7, *rng.random(4)]])
            g = 0.75 * size; E = np.vstack([E, [x, y, g, g, 1.0, 0.0, z + g, 0.0, 0.0, 2.0, 0.0, z - g]])          # the outline knows them too, joints and noise need it
        self.F, self.seed, self.rough = F, seed, rough; self._fill(E, lo, hi, P, K, G, BS, BI)

    def _fill(self, E, lo, hi, P, K, G, BS, BI):
        org = lo - 0.5; cell = 0.32; dim = np.ceil((hi - lo + 1.0) / cell).astype(np.int64)
        gs, gl = _bins(BI, org, cell, dim, 0.26)
        gi = np.array([*dim, int(round(cell * 1e4)), self.seed, int(round(1000 * self.rough))], np.int64)
        self.args = (P, K, G, BS, BI, gs, gl, org, gi, E, self.F)
        self.lo, self.hi, self.E = lo, hi, E
        self.blocks = len(BI)

    def first(self, n, trim=None):
        """The same rock with only the blocks that belong to its first n parts, on the same grid: what stays is the same to the last bit.
        trim (x, y, z): blocks further left, further down the slope and lower than this are gone too."""
        P, K, G, BS, BI = self.args[:5]; E = self.E; r = object.__new__(Rock); r.F, r.seed, r.rough, r.parts = self.F, self.seed, self.rough, n
        i = np.flatnonzero([env_at(*b[:3], E[:n], self.seed) <= env_at(*b[:3], E[n:], self.seed) and not (trim and b[0] < trim[0] and b[1] > trim[1] and b[2] < trim[2]) for b in BI]); s = np.concatenate([np.arange(BS[b], BS[b + 1]) for b in i])
        r._fill(E[:n].copy(), self.lo, self.hi, P[s], K[s], G[s], np.concatenate([[0], np.cumsum((BS[1:] - BS[:-1])[i])]), BI[i]); return r
