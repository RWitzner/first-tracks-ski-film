"""Specks of snow and melting drops on the glass after the landings and the slash.

They sit a centimetre in front of the lens, far too close to be in focus: whatever their shape, the picture shows a soft smudge.
Snow blocks light (a little darker than a bright sky, a little lighter than something dark); once it has melted the water only
bends the light, so the smudge takes on the blurred scene around it and almost disappears.
"""
import math
import numpy as np
from numba import njit, prange
from shared import config as C, noise as N

# time of the hit, how many specks, how long the longest last (s) before the wind takes them: landings, face shot, big sprays
HITS = [(5.78, 6, 1.4), (11.35, 2, 0.9), (20.60, 2, 0.9), (22.10, 2, 0.8), (25.24, 7, 1.5), (29.75, 3, 0.9), (33.55, 6, 1.5),
        (5.80, 3, 3.8), (25.26, 4, 4.4), (33.60, 3, 3.6)]          # a few stick, melt and are blown off only seconds later


def specks(frame, without=()):
    """x, y (0..1), radius (px at 1920), opacity, seed, share that is already water, for everything on the glass."""
    t = frame / C.FPS; out = []
    for k, (t0, n, life) in enumerate(HITS):
        if k in without:
            continue
        rng = np.random.default_rng(700 + k)
        for i in range(n):
            u = rng.random(8); th = t0 + 0.10 * u[0]; L = max(life * (0.25 + 0.75 * u[1]), 0.3); a = (t - th) / L
            if a < 0 or a > 1:
                continue
            x, y = 0.03 + 0.94 * u[2], 0.05 + 0.90 * u[3]
            c = np.hypot((x - 0.5) / 0.30, (y - 0.45) / 0.32)          # the middle of the picture stays clean
            if c < 1:
                x = 0.5 + (x - 0.5) / max(c, 0.2); y = 0.45 + (y - 0.45) / max(c, 0.2)
            r = (13 + 34 * u[4] ** 2.0) * (1.0 + 0.25 * a); op = (0.20 + 0.34 * u[5]) * min(1.0, (t - th) / 0.034 + 0.5) * (1 - a) ** 1.2
            melt = float(np.clip((a - 0.2) / 0.4, 0, 1)); y += 0.018 * melt * u[6] * a
            out.append((np.clip(x, 0.0, 1.0), np.clip(y, 0.0, 1.0), r, op, 6.28 * u[7], melt))
    return np.array(out, np.float64).reshape(-1, 6)


@njit(parallel=True, fastmath=True, cache=True)
def _small(im, k):
    H, W, _ = im.shape; h, w = H // k, W // k; o = np.zeros((h, w, 3), np.float32)
    for y in prange(h):
        for x in range(w):
            for q in range(3):
                s = 0.0
                for j in range(y * k, (y + 1) * k):
                    for i in range(x * k, (x + 1) * k):
                        s += min(im[j, i, q], 60.0)
                o[y, x, q] = s / (k * k)
    return o


@njit(fastmath=True, cache=True)
def _soften(a, n):
    h, w, _ = a.shape
    for it in range(n):
        b = a.copy()
        for y in range(h):
            for x in range(w):
                for q in range(3):
                    a[y, x, q] = 0.2 * (b[y, x, q] + b[max(y - 1, 0), x, q] + b[min(y + 1, h - 1), x, q] + b[y, max(x - 1, 0), q] + b[y, min(x + 1, w - 1), q])


@njit(parallel=True, fastmath=True, cache=True)
def _apply(im, L, S, k, mean, out, alpha):
    H, W, _ = im.shape; s = W / 1920.0; h, w, _ = S.shape
    for y in prange(H):
        for x in range(W):
            for i in range(len(L)):
                cx, cy, r, op, seed, melt = L[i, 0] * W, L[i, 1] * H, L[i, 2] * s, L[i, 3], L[i, 4], L[i, 5]
                dx, dy = x + 0.5 - cx, y + 0.5 - cy
                if abs(dx) > 2.6 * r or abs(dy) > 2.6 * r:
                    continue
                # three overlapping soft blobs, more regular once melted
                m = 0.0; e0 = 0.42 * (1.0 - 0.6 * melt)
                for j in range(3):
                    an = seed * (1 + j) + 2.1 * j; ex = dx - e0 * r * math.cos(an); ey = dy - e0 * r * math.sin(an); w0 = r * (0.62 - 0.10 * j)
                    m += (0.62 - 0.12 * j) * math.exp(-0.5 * (ex * ex + ey * ey) / (w0 * w0))
                if m < 0.01:
                    continue
                u = min(max((cx - 1.5 * dx) / k - 0.5, 0.0), w - 1.001); v = min(max((cy - 1.5 * dy) / k - 0.5, 0.0), h - 1.001)
                a = int(u); b = int(v); fu = u - a; fv = v - b
                wt = min(op * m, 0.75)
                for c in range(3):
                    z = (S[b, a, c] * (1 - fu) + S[b, a + 1, c] * fu) * (1 - fv) + (S[b + 1, a, c] * (1 - fu) + S[b + 1, a + 1, c] * fu) * fv
                    g = (1 - melt) * (0.55 * mean[c] + 0.25 * z) + melt * (0.80 * z + 0.12 * mean[c])
                    out[y, x, c] = out[y, x, c] * (1 - wt) + g * wt
                alpha[y, x] += (1 - alpha[y, x]) * wt


# --- the two landings: snow that sticks to the lens, shrinks, and leaves water -------------------------------------------------

def _ramp(a, b, x):
    u = min(max((x - a) / (b - a), 0.0), 1.0)
    return u * u * (3 - 2 * u)


def stuck(frame):
    """The patches of snow and the drops of water in this picture (tables in events.py), at 1920."""
    from spray import events as EV
    A, B = [], []
    for x, y, r, f0, f1, op, seed in EV.STUCK:
        a = (frame - f0) / (f1 - f0)
        if 0 < a < 1:
            A.append((x, y + 0.012 * a * a, r, op * _ramp(0.0, 0.16, a) * (1 - _ramp(0.55, 1.0, a) * 0.75), a, seed))
    for x, y, r, f0, f1, op, seed, way in EV.WET:
        a = (frame - f0) / (f1 - f0)
        if 0 < a < 1:
            g = a ** 1.7; B.append((x + way[0] * g / 1920, y + way[1] * g / 1080, r * (1 - 0.45 * a), op * _ramp(0.0, 0.18, a) * (1 - _ramp(0.35, 1.0, a)), math.atan2(way[1], way[0]) if any(way) else 1.5708, 1.0 + (0.9 * a if any(way) else 0.15), seed))
    return np.array(A, np.float64).reshape(-1, 6), np.array(B, np.float64).reshape(-1, 7)


@njit(inline="always", fastmath=True, cache=True)
def _at(S, u, v, c):
    h, w, _ = S.shape; u = min(max(u - 0.5, 0.0), w - 1.001); v = min(max(v - 0.5, 0.0), h - 1.001); a = int(u); b = int(v); u -= a; v -= b
    return (S[b, a, c] * (1 - u) + S[b, a + 1, c] * u) * (1 - v) + (S[b + 1, a, c] * (1 - u) + S[b + 1, a + 1, c] * u) * v


@njit(parallel=True, fastmath=True, cache=True)
def _patches(A, S, k, mean, out):
    """Snow on the glass, far too close to be in focus: soft, uneven, milky, never much darker than what lies behind it. It thaws from the rim inwards."""
    H, W, _ = out.shape; s = W / 1920.0
    for y in prange(H):
        for i in range(len(A)):
            cx, cy, r, op, a, seed = A[i, 0] * W, A[i, 1] * H, A[i, 2] * s, A[i, 3], A[i, 4], int(A[i, 5]); dy = (y + 0.5 - cy) / r
            if abs(dy) > 2.2:
                continue
            for x in range(max(int(cx - 2.2 * r), 0), min(int(cx + 2.2 * r) + 1, W)):
                dx = (x + 0.5 - cx) / r; q = math.sqrt(dx * dx + dy * dy)
                q += 0.75 * N.fbm3(dx + 0.31 * seed, dy - 0.17 * seed, 0.25 * a, 1.15, 2, 0.5, 2.1, 900 + seed) + 0.75 * a * a
                m = min(max((1.12 - q) / 0.62, 0.0), 1.0); m = m * m * (3 - 2 * m)
                if m < 0.004:
                    continue
                m *= op * (0.95 + 0.40 * N.fbm3(dx, dy, 0.4 * a, 0.62, 3, 0.55, 2.1, 950 + seed)); m = min(max(m, 0.0), 0.88)
                for c in range(3):
                    z = _at(S, (x + 0.5) / k, (y + 0.5) / k, c); g = max(0.92 * mean[c] + 0.18 * z, 0.86 * z); out[y, x, c] += m * (g - out[y, x, c])


@njit(parallel=True, fastmath=True, cache=True)
def _drops(B, im, S, k, mean, out):
    """Water on the glass bends the picture: inside a drop stands the whole scene, small, soft and upside down, with a darker rim and a spot of light."""
    H, W, _ = out.shape; s = W / 1920.0
    for y in prange(H):
        for i in range(len(B)):
            cx, cy, r, op, an, lg, seed = B[i, 0] * W, B[i, 1] * H, B[i, 2] * s, B[i, 3], B[i, 4], B[i, 5], int(B[i, 6]); R = 1.5 * r * lg; zoom = 520.0 * s / r
            if abs(y + 0.5 - cy) > R:
                continue
            ca = math.cos(an); sa = math.sin(an)
            for x in range(max(int(cx - R), 0), min(int(cx + R) + 1, W)):
                dx = x + 0.5 - cx; dy = y + 0.5 - cy; u = (dx * ca + dy * sa) / (r * lg); v = (dy * ca - dx * sa) / r; q = math.sqrt(u * u + v * v)
                q *= 1.0 + 0.22 * N.n3(1.3 * u + seed, 1.3 * v, 0.5, 990 + seed); m = min(max((1.18 - q) / 0.55, 0.0), 1.0); m = m * m * (3 - 2 * m) * op
                if m < 0.004:
                    continue
                e = ((u - 0.30) ** 2 + (v + 0.38) ** 2) / 0.07; e = 0.55 * math.exp(-e) if e < 12.0 else 0.0; f = 1.0 - 0.55 * min(q, 1.0); a = min(max(int(cx + dx * f), 0), W - 1); b = min(max(int(cy + dy * f), 0), H - 1)
                for c in range(3):
                    z = 0.78 * _at(S, (cx - zoom * dx) / k, (cy - zoom * dy) / k, c) + 0.22 * min(im[b, a, c], 60.0); out[y, x, c] += m * (z * (1.10 - 0.38 * min(q * q, 1.3)) + e * mean[c] - out[y, x, c])


FIRST = (172, 260)          # pictures in which these take the place of the two hits of the first landing in HITS


def apply(frame, im):
    """Linear picture (H, W, 3) in, the same picture seen through the specks out."""
    one = FIRST[0] <= frame <= FIRST[1]; L = specks(frame, (0, 7) if one else ()); im = np.ascontiguousarray(im, np.float32); A, B = stuck(frame)
    if not len(L) and not len(A) and not len(B):
        return im
    k = max(im.shape[1] // 120, 1); S = _small(im, k); mean = S.reshape(-1, 3).mean(0).astype(np.float64); _soften(S, 3)
    out = im.copy(); al = np.zeros(im.shape[:2], np.float32); _apply(im, L, S, k, mean, out, al)
    if len(A):
        _patches(A, S, float(k), mean, out)
    if len(B):
        _drops(B, out.copy(), S, float(k), mean, out)
    return out


def lens(frame, W=C.W, H=C.H):
    L = specks(frame); o = np.zeros((H, W, 4), np.float32)
    if len(L):
        im = np.zeros((H, W, 3), np.float32); al = np.zeros((H, W), np.float32); S = np.ones((9, 16, 3), np.float32)
        _apply(im, L, S, W // 16, np.ones(3), im, al); o[..., :3] = im; o[..., 3] = al
    return o
