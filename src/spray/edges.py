"""Which surfaces share a pixel, how far away each one is and how much of the pixel it covers.

The renderer gives two distances: `depth`, one random sample of the exposure, and `dist`, the average over all of them. Behind a
branch that smears over 30 pixels the first is noise and the second a mixture. For two surfaces the covered share is a straight
line in `dist`, so a guided filter learns that line from all the random samples in a neighbourhood and applies it to the clean
`dist`: no noise is left, and a sharp silhouette stays as sharp as the renderer drew it. This is done for three fixed distances,
which gives up to four layers per pixel: himself, what he brushes, what is near, the rest. A pixel that shows one surface only
keeps its exact distance.
"""
import math
import numpy as np
from numba import njit, prange

_P = dict(parallel=True, fastmath=True, cache=True)
CUT = (1.0, 2.2, 5.0)
FARCLIP = 1.0e5


@njit(**_P)
def _box(a, r):
    """Mean over a (2 r + 1)^2 window of every channel, in place."""
    H, W, C = a.shape
    for y in prange(H):
        b = a[y].copy(); s = np.zeros(C); n = 0
        for x in range(min(r, W)):
            for c in range(C):
                s[c] += b[x, c]
            n += 1
        for x in range(W):
            if x + r < W:
                for c in range(C):
                    s[c] += b[x + r, c]
                n += 1
            if x - r - 1 >= 0:
                for c in range(C):
                    s[c] -= b[x - r - 1, c]
                n -= 1
            for c in range(C):
                a[y, x, c] = s[c] / n
    nb = (W + 63) // 64
    for k_ in prange(nb):
        k = np.int64(k_); x0 = k * 64; x1 = min(x0 + 64, W); b = a[:, x0:x1].copy(); s = np.zeros((x1 - x0, C)); n = 0
        for y in range(min(r, H)):
            for x in range(x1 - x0):
                for c in range(C):
                    s[x, c] += b[y, x, c]
            n += 1
        for y in range(H):
            if y + r < H:
                for x in range(x1 - x0):
                    for c in range(C):
                        s[x, c] += b[y + r, x, c]
                n += 1
            if y - r - 1 >= 0:
                for x in range(x1 - x0):
                    for c in range(C):
                        s[x, c] -= b[y - r - 1, x, c]
                n -= 1
            for x in range(x1 - x0):
                for c in range(C):
                    a[y, x0 + x, c] = s[x, c] / n


@njit(**_P)
def _moments(z, m, tau, q):
    H, W = z.shape; M = 4.0 * tau
    for y in prange(H):
        for x in range(W):
            p = 1.0 if z[y, x] < tau else 0.0; g = min(m[y, x], M) / M; h = m[y, x] / FARCLIP
            q[y, x, 0] = p; q[y, x, 1] = g; q[y, x, 2] = h; q[y, x, 3] = p * g; q[y, x, 4] = p * h; q[y, x, 5] = g * g; q[y, x, 6] = g * h; q[y, x, 7] = h * h


@njit(**_P)
def _solve(q, o):
    H, W, _ = q.shape
    for y in prange(H):
        for x in range(W):
            p, g, h = q[y, x, 0], q[y, x, 1], q[y, x, 2]
            a = q[y, x, 5] - g * g + 2e-4; b = q[y, x, 6] - g * h; c = q[y, x, 7] - h * h + 1e-6; e = q[y, x, 3] - p * g; f = q[y, x, 4] - p * h
            t = 1.0 / (a * c - b * b); u = (c * e - b * f) * t; v = (a * f - b * e) * t
            o[y, x, 0] = u; o[y, x, 1] = v; o[y, x, 2] = p - u * g - v * h


@njit(**_P)
def _apply(o, m, tau, F, k):
    H, W = m.shape; M = 4.0 * tau
    for y in prange(H):
        for x in range(W):
            F[y, x, k] = min(max(o[y, x, 0] * min(m[y, x], M) / M + o[y, x, 1] * m[y, x] / FARCLIP + o[y, x, 2], 0.0), 1.0)


@njit(**_P)
def _calm(F, B):
    """Average out the renderer's noise in long smears, but leave sharp silhouettes alone."""
    H, W, C = F.shape
    for y in prange(H):
        for x in range(W):
            for c in range(C):
                t = min(max((abs(F[y, x, c] - B[y, x, c]) - 0.10) / 0.12, 0.0), 1.0); F[y, x, c] = B[y, x, c] + t * (F[y, x, c] - B[y, x, c])


@njit(**_P)
def _sides(z, tau, n):
    """How many samples nearer than tau lie within 1 pixel and within 3 pixels, and how many samples there are."""
    H, W = z.shape
    for y in prange(H):
        for x in range(W):
            a = b = c = 0
            for j in range(max(y - 3, 0), min(y + 4, H)):
                for i in range(max(x - 3, 0), min(x + 4, W)):
                    c += 1
                    if z[j, i] < tau:
                        b += 1
                        if abs(j - y) < 2 and abs(i - x) < 2:
                            a += 1
            n[y, x, 0] = a; n[y, x, 1] = b; n[y, x, 2] = c


@njit(**_P)
def _matte(z, m, A, tau, n, F, k, step):
    """The share of the near surface at a silhouette, solved instead of smoothed. Every channel of the picture is the same mixture
    c * near + (1 - c) * far, so the clean pixels on both sides tell c; each channel counts by how sharply it tells the two
    sides apart (distance before snow or sky, colour before a forest). Away from silhouettes nothing leaks across."""
    H, W = z.shape; C = A.shape[2]; R = 5
    for y in prange(H):
        cn = np.empty(C); vn = np.empty(C); cf = np.empty(C); vf = np.empty(C)
        for x in range(W):
            f = min(max((F[y, x, k] - 0.08) / 0.84, 0.0), 1.0)
            if n[y, x, 1] == 0 or n[y, x, 1] == n[y, x, 2]:
                F[y, x, k] = f
                continue
            wn = dn = wf = df = d2 = wm = dm = kn = kf = sn = sf = g = gs = 0.0; cn[:] = 0; vn[:] = 0; cf[:] = 0; vf[:] = 0
            for j in range(max(y - R, 0), min(y + R + 1, H)):
                for i in range(max(x - R, 0), min(x + R + 1, W)):
                    r2 = float((j - y) ** 2 + (i - x) ** 2); w = 1.0 / (0.3 + r2) ** 2; near = z[j, i] < tau
                    if r2 < 9:
                        e = math.exp(-0.9 * r2); gs += e
                        if near:
                            g += e
                    if near:
                        wn += w; dn += w * z[j, i]
                    else:
                        wf += w; df += w * z[j, i]; d2 += w * z[j, i] * z[j, i]
                    # clean = the samples say so and the average agrees: in a long smear 9 samples in a row often hit the same side
                    e = abs(z[j, i] - m[j, i]); full = n[j, i, 0] >= 9 and e < 0.15 * m[j, i] + 0.10; none = n[j, i, 0] == 0 and e < 0.05 * m[j, i] + 0.10
                    w = 1.0 / (1.0 + r2)
                    if full:
                        kn += w; sn += 1; wm += w; dm += w * m[j, i]
                        for c in range(C):
                            cn[c] += w * A[j, i, c]; vn[c] += w * A[j, i, c] ** 2
                    elif none:
                        kf += w; sf += 1
                        for c in range(C):
                            cf[c] += w * A[j, i, c]; vf[c] += w * A[j, i, c] ** 2
            dn = dm / wm if wm > 0 else dn / max(wn, 1e-9) + 0.05
            df /= max(wf, 1e-9); d2 = max(d2 / max(wf, 1e-9) - df * df, 0.0); s = g / gs * 25.0; q = 25.0; p = 0.0
            if df > dn * 1.05:                                      # the distance
                u = df - dn; v = min(max((df - m[y, x]) / u, 0.0), 1.0); t = math.sqrt(d2 + (0.02 * df) ** 2) * (1.02 - v) / u + 0.03 / u + 0.02
                w = 1.0 / (t * t); s += w * v; q += w; p += w
            if kn > 0 and kf > 0:                                   # the colours
                for c in range(C):
                    a = cn[c] / kn; b = cf[c] / kf; u = a - b
                    t = 0.5 * (max(vn[c] / kn - a * a, 0.0) + max(vf[c] / kf - b * b, 0.0)) + (0.04 * max(abs(a), abs(b)) + 0.02) ** 2
                    if u * u > 0.5 * t:
                        w = min(u * u / t, 900.0); s += w * min(max((A[y, x, c] - b) / u, 0.0), 1.0); q += w; p += w
            t = min(max((math.sqrt(p) - 5.0) / 7.0, 0.0), 1.0); w = min(max((min(sn, sf) - 2.0) / 6.0, 0.0), 1.0); t = max(t, w)
            F[y, x, k] = t * s / q + (1.0 - t) * f
            if t > 0.5 and df > 1.35 * dn:
                step[y, x] = 1


@njit(**_P)
def _despeckle(F, G):
    """No pixel may stand out from its surroundings: every share is kept between the second smallest and the second largest of its
    8 neighbours. Slopes, edges and lines one pixel wide stay as they are."""
    H, W, K = F.shape
    for y in prange(H):
        for x in range(W):
            for k in range(K):
                a0 = a1 = 9.0; b0 = b1 = -9.0
                for j in range(max(y - 1, 0), min(y + 2, H)):
                    for i in range(max(x - 1, 0), min(x + 2, W)):
                        if j != y or i != x:
                            v = F[j, i, k]
                            if v < a0:
                                a1 = a0; a0 = v
                            elif v < a1:
                                a1 = v
                            if v > b0:
                                b1 = b0; b0 = v
                            elif v > b1:
                                b1 = v
                G[y, x, k] = min(max(F[y, x, k], a1), b1)


@njit(**_P)
def _erode(a, r):
    """Smallest value in a (2 r + 1)^2 window, in place."""
    H, W = a.shape
    for y in prange(H):
        b = a[y].copy()
        for x in range(W):
            v = b[x]
            for i in range(max(x - r, 0), min(x + r + 1, W)):
                v = min(v, b[i])
            a[y, x] = v
    nb = (W + 63) // 64
    for k_ in prange(nb):
        k = np.int64(k_); x0 = k * 64; x1 = min(x0 + 64, W); b = a[:, x0:x1].copy()
        for y in range(H):
            for j in range(max(y - r, 0), min(y + r + 1, H)):
                for x in range(x1 - x0):
                    a[y, x0 + x] = min(a[y, x0 + x], b[j, x])


@njit(**_P)
def _tests(z, m, cut, one, lay, neg):
    """one = 1 where the sample agrees with the average (a single surface, maybe smeared or slanted); layer of the sample."""
    H, W = z.shape; n = len(cut)
    for y in prange(H):
        for x in range(W):
            one[y, x] = 1.0 if abs(z[y, x] - m[y, x]) < 0.22 * m[y, x] + 0.10 else 0.0      # the average is only good to 0.1 m
            k = 0
            while k < n and z[y, x] >= cut[k]:
                k += 1
            lay[y, x] = k; neg[y, x] = -k


@njit(**_P)
def _same(lay, neg, one, o):
    """After the erosion: smallest and largest layer around are the same -> nothing else shares the pixel."""
    H, W = lay.shape
    for y in prange(H):
        for x in range(W):
            o[y, x, 0] = one[y, x]; o[y, x, 1] = 1.0 if lay[y, x] == -neg[y, x] else 0.0


@njit(**_P)
def _means(z, cut, q):
    """Share and mean log distance of the samples in every layer."""
    H, W = z.shape; n = len(cut) + 1
    for y in prange(H):
        for x in range(W):
            k = 0
            while k < n - 1 and z[y, x] >= cut[k]:
                k += 1
            for i in range(n):
                q[y, x, 2 * i] = 1.0 if i == k else 0.0; q[y, x, 2 * i + 1] = math.log(z[y, x]) if i == k else 0.0


@njit(**_P)
def _join(z, m, cut, F, pure, q, out):
    H, W = m.shape; n = len(cut) + 1
    for y in prange(H):
        c = np.empty(n); d = np.empty(n)
        for x in range(W):
            pu = pure[y, x, 0]; al = pure[y, x, 1]; ps = max(pu, al); lo = 0.0; s = 0.0; own = 0
            r = z[y, x] if al > 0 else m[y, x]               # with al > 0 every sample around lies in one layer
            while own < n - 1 and r >= cut[own]:
                own += 1
            for i in range(n):
                hi = max(F[y, x, i], lo) if i < n - 1 else 1.0
                v = (1.0 - ps) * (hi - lo) + (ps if i == own else 0.0); lo = hi
                if q[y, x, 2 * i] < 1e-4 and i != own:       # nothing of this layer around here
                    v = 0.0
                if v < 0.012:
                    v = 0.0
                d[i] = math.exp(q[y, x, 2 * i + 1] / max(q[y, x, 2 * i], 1e-6)) if q[y, x, 2 * i] >= 1e-4 else m[y, x]
                c[i] = v; s += v
            if s < 1e-6:
                c[own] = 1.0; d[own] = m[y, x]; s = 1.0
            # one of the fixed distances may run right through a surface: then the two halves are one
            for i in range(n - 1):
                if q[y, x, 2 * i] >= 1e-4 and q[y, x, 2 * i + 2] >= 1e-4:
                    t = min(max((0.55 - math.log(d[i + 1] / d[i])) / 0.25, 0.0), 1.0)
                    if t > 0:
                        a, b_ = q[y, x, 2 * i], q[y, x, 2 * i + 2]; p = (a * math.log(d[i]) + b_ * math.log(d[i + 1])) / (a + b_)
                        d[i] = math.exp(math.log(d[i]) * (1 - t) + p * t); d[i + 1] = math.exp(math.log(d[i + 1]) * (1 - t) + p * t)
            # the main surface: where nothing else is mixed in, the average is its exact distance (one percent of the far
            # mountains is enough to spoil it)
            b = 0; r = m[y, x]
            for i in range(n):
                c[i] /= s
                if c[i] > c[b]:
                    b = i
            for i in range(n):
                if i != b:
                    r -= c[i] * d[i]
            r /= c[b]; w = pu
            if w > 0:                                         # close by the samples themselves are better than their average
                t = min(max((m[y, x] - 2.5) / 2.0, 0.0), 1.0)
                if t < 1:
                    s = 0.0; k = 0
                    for j in range(max(y - 1, 0), min(y + 2, H)):
                        for i in range(max(x - 1, 0), min(x + 2, W)):
                            s += z[j, i]; k += 1
                    r = t * r + (1 - t) * s / k
            if w > 0 and r > 0:
                g = math.log(r / d[b])
                if abs(g) < 0.35:
                    d[b] *= math.exp(w * g)
            for i in range(n):
                out[y, x, 2 * i] = c[i]; out[y, x, 2 * i + 1] = d[i]


@njit(**_P)
def _far(z, m, cut, out, r):
    """The distance of the last layer. It holds everything from a rock at 6 m to a mountain at 6 km, so the mean of a neighbourhood
    says nothing there: snow blowing behind the rock would be drawn over the rock's rim. A pixel whose sample agrees with its average
    shows one surface, and the average is its distance. In a mixed pixel the average tells how much of the near and the far side is in it."""
    H, W = m.shape; l = 2 * len(cut); c0 = cut[-1]
    for y in prange(H):
        for x in range(W):
            w = out[y, x, l]
            if w < 0.3:
                continue
            a = m[y, x]
            for i in range(0, l, 2):
                a -= out[y, x, i] * out[y, x, i + 1]
            a = max(a / w, c0); v = z[y, x]
            if v >= c0 and abs(v - a) < 0.22 * a + 0.10:
                out[y, x, l + 1] = a
                continue
            y0 = max(y - r, 0); y1 = min(y + r + 1, H); x0 = max(x - r, 0); x1 = min(x + r + 1, W); lo = 1e9; hi = 0.0
            for j in range(y0, y1):
                for i in range(x0, x1):
                    v = z[j, i]
                    if v >= c0:
                        lo = min(lo, v); hi = max(hi, v)
            if hi < 1.6 * lo:
                continue
            g = math.sqrt(lo * hi); n0 = n1 = s0 = s1 = 0.0
            for j in range(y0, y1):
                for i in range(x0, x1):
                    v = z[j, i]
                    if v >= g:
                        n1 += 1; s1 += v
                    elif v >= c0:
                        n0 += 1; s0 += v
            s0 /= n0; s1 /= n1; t = min(max((s1 - a) / (s1 - s0), 0.0), 1.0)
            out[y, x, l + 1] = math.exp(t * math.log(s0) + (1.0 - t) * math.log(s1))


def split(depth, dist=None, light=None):
    """(H, W, 8): share and distance of up to four surfaces per pixel, nearest first. light = (picture, its sunlight part), which
    helps to tell the surfaces apart at silhouettes."""
    z = np.ascontiguousarray(np.clip(depth, 0.02, FARCLIP), np.float32); H, W = z.shape; r = max(int(round(9 * W / 1920)), 4)
    m = z if dist is None else np.ascontiguousarray(np.clip(dist, 0.02, FARCLIP), np.float32)
    if dist is None:                                          # no average: make one from the neighbours
        m = m[..., None].copy(); _box(m, 1); m = m[..., 0].copy()
    cut = np.array(CUT); F = np.empty((H, W, len(CUT)), np.float32); q = np.empty((H, W, 8), np.float32); o = np.empty((H, W, 3), np.float32)
    for k, tau in enumerate(CUT):
        _moments(z, m, tau, q); _box(q, r); _solve(q, o); _box(o, r); _apply(o, m, tau, F, k)
    _box(F, 1); B = F.copy(); _box(B, 3 if W > 1200 else 2); _calm(F, B)
    A = np.zeros((H, W, 0), np.float32); n = np.empty((H, W, 3), np.uint8); step = np.zeros((H, W), np.uint8)
    if light is not None:
        lum = np.array([.26, .60, .14], np.float32); A = np.stack([light[0] @ lum, light[0][..., 2] - light[0][..., 0], light[1] @ lum], -1).astype(np.float32)
    for k, tau in enumerate(CUT):
        _sides(z, tau, n); _matte(z, m, A, tau, n, F, k, step)
    _despeckle(F, B); _despeckle(B, F)
    one, lay, neg = (np.empty((H, W), np.float32) for _ in range(3)); _tests(z, m, cut, one, lay, neg); e = 3 if W > 1200 else 2
    for a in (one, lay, neg):
        _erode(a, e)
    pu = np.empty((H, W, 2), np.float32); _same(lay, neg, one, pu); _box(pu, e - 1); pu[step > 0] = 0
    _means(z, cut, q); _box(q, r)
    out = np.empty((H, W, 8), np.float32); _join(z, m, cut, F, pu, q, out)
    _far(z, m, cut, out, max(r // 2, 3))
    return out


@njit(inline="always", fastmath=True, cache=True)
def vis(Q, y, x, d):
    """Share of the pixel in which something at distance d is in front."""
    v = 0.0
    for i in range(4):
        if Q[y, x, 2 * i + 1] > d:
            v += Q[y, x, 2 * i]
    return v
