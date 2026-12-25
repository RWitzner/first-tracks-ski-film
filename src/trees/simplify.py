"""Mesh simplification with quadric error metrics (edge collapse in rising error thresholds), in numba.
An importance weight per vertex keeps more triangles where the camera can come close."""
import math
import numpy as np
from numba import njit

_F = dict(fastmath=False, cache=True)
LEN = 6e-3          # the small length term keeps triangles even in flat places


@njit(inline="always", **_F)
def _verr(q, x, y, z):
    return (q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y + 2 * q[5] * y * z
            + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9])


@njit(inline="always", **_F)
def _det(q, a, b, c, d, e, f, g, h, i):
    return (q[a] * q[e] * q[i] + q[c] * q[d] * q[h] + q[b] * q[f] * q[g] - q[c] * q[e] * q[g] - q[a] * q[f] * q[h] - q[b] * q[d] * q[i])


@njit(**_F)
def _edge(vp, vq, vb, vw, vl, i0, i1, p):
    q = np.empty(10)
    for k in range(10):
        q[k] = vq[i0, k] + vq[i1, k]
    w = min(vw[i0], vw[i1])
    dx, dy, dz = vp[i1, 0] - vp[i0, 0], vp[i1, 1] - vp[i0, 1], vp[i1, 2] - vp[i0, 2]
    l2 = dx * dx + dy * dy + dz * dz
    if l2 > min(vl[i0], vl[i1]):
        p[0], p[1], p[2] = vp[i0, 0], vp[i0, 1], vp[i0, 2]
        return 1e9
    mx, my, mz = 0.5 * (vp[i0, 0] + vp[i1, 0]), 0.5 * (vp[i0, 1] + vp[i1, 1]), 0.5 * (vp[i0, 2] + vp[i1, 2])
    if not (vb[i0] and vb[i1]):
        det = _det(q, 0, 1, 2, 1, 4, 5, 2, 5, 7)
        if abs(det) > 1e-7:
            x = -1.0 / det * _det(q, 1, 2, 3, 4, 5, 6, 5, 7, 8)
            y = 1.0 / det * _det(q, 0, 2, 3, 1, 5, 6, 2, 7, 8)
            z = -1.0 / det * _det(q, 0, 1, 3, 1, 4, 6, 2, 5, 8)
            if (x - mx) ** 2 + (y - my) ** 2 + (z - mz) ** 2 < 1.0 * l2:
                p[0], p[1], p[2] = x, y, z
                return w * (max(_verr(q, x, y, z), 0.0) + LEN * l2)
    e0 = _verr(q, vp[i0, 0], vp[i0, 1], vp[i0, 2]); e1 = _verr(q, vp[i1, 0], vp[i1, 1], vp[i1, 2]); e2 = _verr(q, mx, my, mz)
    if e2 <= e0 and e2 <= e1:
        p[0], p[1], p[2] = mx, my, mz; e = e2
    elif e0 <= e1:
        p[0], p[1], p[2] = vp[i0, 0], vp[i0, 1], vp[i0, 2]; e = e0
    else:
        p[0], p[1], p[2] = vp[i1, 0], vp[i1, 1], vp[i1, 2]; e = e1
    return w * (max(e, 0.0) + LEN * l2)


@njit(**_F)
def _flipped(p, i1, ts, tc, refs, tv, tn, tdel, vp, dele):
    for k in range(tc):
        t = refs[ts + k, 0]
        if tdel[t]:
            continue
        s = refs[ts + k, 1]
        a = tv[t, (s + 1) % 3]; b = tv[t, (s + 2) % 3]
        if a == i1 or b == i1:
            dele[k] = True
            continue
        ax, ay, az = vp[a, 0] - p[0], vp[a, 1] - p[1], vp[a, 2] - p[2]
        bx, by, bz = vp[b, 0] - p[0], vp[b, 1] - p[1], vp[b, 2] - p[2]
        la = math.sqrt(ax * ax + ay * ay + az * az) + 1e-30; lb = math.sqrt(bx * bx + by * by + bz * bz) + 1e-30
        ax /= la; ay /= la; az /= la; bx /= lb; by /= lb; bz /= lb
        if abs(ax * bx + ay * by + az * bz) > 0.996:
            return True
        nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        l = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-30
        dele[k] = False
        if (nx * tn[t, 0] + ny * tn[t, 1] + nz * tn[t, 2]) / l < 0.25:
            return True
    return False


@njit(**_F)
def _tri_err(t, tv, terr, vp, vq, vb, vw, vl, p):
    a = _edge(vp, vq, vb, vw, vl, tv[t, 0], tv[t, 1], p); b = _edge(vp, vq, vb, vw, vl, tv[t, 1], tv[t, 2], p)
    c = _edge(vp, vq, vb, vw, vl, tv[t, 2], tv[t, 0], p)
    terr[t, 0], terr[t, 1], terr[t, 2], terr[t, 3] = a, b, c, min(a, min(b, c))


@njit(**_F)
def _refs(tv, tdel, nv):
    ts = np.zeros(nv, np.int64); tc = np.zeros(nv, np.int32)
    nt = len(tv)
    for t in range(nt):
        if not tdel[t]:
            for k in range(3):
                tc[tv[t, k]] += 1
    s = 0
    for i in range(nv):
        ts[i] = s; s += tc[i]; tc[i] = 0
    refs = np.empty((int(s * 2.2) + 1000, 2), np.int32)
    for t in range(nt):
        if not tdel[t]:
            for k in range(3):
                v = tv[t, k]
                refs[ts[v] + tc[v], 0] = t; refs[ts[v] + tc[v], 1] = k
                tc[v] += 1
    return ts, tc, refs, s


@njit(**_F)
def _simplify(v, f, vw, vl, target, start, power, emax):
    nv, nt = len(v), len(f)
    vp = v.copy(); tv = f.copy()
    vq = np.zeros((nv, 10)); vb = np.zeros(nv, np.bool_)
    tn = np.empty((nt, 3)); tdel = np.zeros(nt, np.bool_); tdirty = np.zeros(nt, np.bool_)
    terr = np.empty((nt, 4)); p = np.empty(3)
    for t in range(nt):
        a, b, c = tv[t, 0], tv[t, 1], tv[t, 2]
        ax, ay, az = vp[b, 0] - vp[a, 0], vp[b, 1] - vp[a, 1], vp[b, 2] - vp[a, 2]
        bx, by, bz = vp[c, 0] - vp[a, 0], vp[c, 1] - vp[a, 1], vp[c, 2] - vp[a, 2]
        nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        l = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-30
        nx /= l; ny /= l; nz /= l
        tn[t, 0], tn[t, 1], tn[t, 2] = nx, ny, nz
        d = -(nx * vp[a, 0] + ny * vp[a, 1] + nz * vp[a, 2])
        q = (nx * nx, nx * ny, nx * nz, nx * d, ny * ny, ny * nz, ny * d, nz * nz, nz * d, d * d)
        for k in range(3):
            for m in range(10):
                vq[tv[t, k], m] += q[m]
    ts, tc, refs, nr = _refs(tv, tdel, nv)
    # border vertices: an edge used by one triangle only
    for i in range(nv):
        for k in range(tc[i]):
            t = refs[ts[i] + k, 0]; s = refs[ts[i] + k, 1]
            for e in (1, 2):
                o = tv[t, (s + e) % 3]; c = 0
                for m in range(tc[i]):
                    t2 = refs[ts[i] + m, 0]
                    if tv[t2, 0] == o or tv[t2, 1] == o or tv[t2, 2] == o:
                        c += 1
                if c == 1:
                    vb[i] = True; vb[o] = True
    for t in range(nt):
        _tri_err(t, tv, terr, vp, vq, vb, vw, vl, p)
    gone = 0
    d0 = np.zeros(4096, np.bool_); d1 = np.zeros(4096, np.bool_)
    for it in range(200):
        if nt - gone <= target:
            break
        if it > 0 and it % 4 == 0:
            ts, tc, refs, nr = _refs(tv, tdel, nv)
        tdirty[:] = False
        thr = start * power ** it         # grows slowly: every part of the mesh gives up detail at the same pace
        if thr > emax:
            break
        for t in range(nt):
            if tdel[t] or tdirty[t] or terr[t, 3] > thr:
                continue
            for j in range(3):
                if terr[t, j] > thr:
                    continue
                i0 = tv[t, j]; i1 = tv[t, (j + 1) % 3]
                if vb[i0] != vb[i1] or tc[i0] > 4000 or tc[i1] > 4000 or i0 == i1:
                    continue
                if _edge(vp, vq, vb, vw, vl, i0, i1, p) > thr:
                    continue
                if _flipped(p, i1, ts[i0], tc[i0], refs, tv, tn, tdel, vp, d0):
                    continue
                if _flipped(p, i0, ts[i1], tc[i1], refs, tv, tn, tdel, vp, d1):
                    continue
                if nr + tc[i0] + tc[i1] >= len(refs):
                    break
                px, py, pz = p[0], p[1], p[2]
                vp[i0, 0], vp[i0, 1], vp[i0, 2] = px, py, pz
                for m in range(10):
                    vq[i0, m] += vq[i1, m]
                vw[i0] = max(vw[i0], vw[i1])
                st = nr
                for w in range(2):
                    v_ = i0 if w == 0 else i1
                    dd = d0 if w == 0 else d1
                    for k in range(tc[v_]):
                        r0 = refs[ts[v_] + k, 0]; r1 = refs[ts[v_] + k, 1]
                        if tdel[r0]:
                            continue
                        if dd[k]:
                            tdel[r0] = True; gone += 1
                            continue
                        tv[r0, r1] = i0; tdirty[r0] = True
                        refs[nr, 0] = r0; refs[nr, 1] = r1; nr += 1
                n = nr - st
                ts[i0] = st; tc[i0] = n
                for k in range(n):
                    _tri_err(refs[st + k, 0], tv, terr, vp, vq, vb, vw, vl, p)
                break
            if nt - gone <= target:
                break
    return vp, tv[~tdel]


def simplify(v, f, target, weight=None, keep=None, start=2e-8, power=1.32, emax=10.0):
    """Reduce a triangle mesh to about target faces. weight: importance per vertex (default 1).
    keep: per vertex, edges longer than this are never collapsed (metres, default no limit)."""
    from trees.geom import compact
    if len(f) <= target:
        return v, f
    w = np.ones(len(v)) if weight is None else np.asarray(weight, np.float64).copy()
    vl = np.full(len(v), np.inf) if keep is None else np.asarray(keep, np.float64) ** 2
    vp, tv = _simplify(np.asarray(v, np.float64), np.asarray(f, np.int64).copy(), w, vl, int(target), start, power, emax)
    return compact(vp.astype(np.float32), tv.astype(np.int32))
