"""The gloved fist as it gives: the pole rocks in the grip, the fingers wrap round it again, the thumb stays pressed on it, palm and
cuff bend with the wrist both ways. Every vertex follows the nearest bones of the hand skeleton (the same one the glove is built on).
Right hand in the hand frame (= the pole's frame), the left hand is mirrored on the way in and out. Numpy only."""
import math
import numpy as np
from gear import hand
from gear.hand import smoothstep

GRIP_R = 15.0
WRIST = np.array([0.0, -85.0, 0.0])

# metacarpal length, phalanges, radii (knuckle, middle joint, end joint, tip), z at (wrist, knuckle, joints, tip), all in mm
_FING = [
    (96.0, (44.0, 27.0, 22.0), (14.6, 13.4, 12.7, 11.4), (15.0, 28.5, 25.5, 23.5, 22.0)),
    (97.0, (47.5, 30.0, 23.0), (14.6, 13.7, 12.9, 11.7), (5.0, 2.5, 0.0, -0.5, -0.5)),
    (91.0, (43.0, 28.0, 23.0), (14.2, 13.3, 12.5, 11.3), (-5.0, -23.0, -25.0, -23.8, -22.0)),
    (82.0, (35.0, 22.0, 20.0), (13.2, 12.3, 11.5, 10.4), (-14.0, -46.5, -48.5, -46.0, -43.0)),
]
# thumb: base, knuckle, joint, tip with radii
_THUMB = np.array([[6.0, -64.0, 21.0, 17.5], [-21.0, -30.0, 39.5, 15.6], [-31.0, 3.0, 48.8, 14.4], [-18.0, 30.0, 50.2, 12.6]])


def _away(p, rc, loose=0.0):
    """Unit direction from p that is tangent to the circle of radius rc round the grip, wrapping towards the palm, `loose` radians outside it."""
    d = math.hypot(p[0], p[1]); a = math.asin(min(rc / d, 1.0)); c = math.atan2(-p[1], -p[0]) - a - loose
    return np.array([math.cos(c), math.sin(c)])


def skeleton():
    """Finger segments: rows of [ax ay az bx by bz ra rb s0 length]. s = 0 at the knuckle."""
    seg, meta = [], []
    for f, (lm, L, r, z) in enumerate(_FING):
        w = np.array([WRIST[0] + 1.0, WRIST[1]])
        rp = GRIP_R + 14.5
        th = math.asin(rp / math.hypot(*w))
        d = np.array([math.sin(th), math.cos(th)])
        k = w + d * lm
        meta.append([w[0] + 1.0, w[1] + 8.0, z[0], k[0], k[1], z[1], 14.5, r[0], -lm + 8.0, lm - 8.0])
        p, s = k, 0.0
        for j in range(3):
            u = _away(p, GRIP_R + 0.5 * (r[j] + r[j + 1]) - 1.2)
            q = p + u * L[j]
            seg.append([p[0], p[1], z[j + 1], q[0], q[1], z[j + 2], r[j], r[j + 1], s, L[j]])
            p, s = q, s + L[j]
    th, s = [], 0.0
    for j in range(3):
        a, b = _THUMB[j], _THUMB[j + 1]
        L = float(np.linalg.norm(b[:3] - a[:3]))
        th.append([*a[:3], *b[:3], a[3], b[3], s, L]); s += L
    return np.array(seg), np.array(meta), np.array(th)


SEG, META, TH = skeleton()

# --- the pose, in mm ------------------------------------------------------------------------------------------------------

PIV = np.array([0.0, 0.0, hand.PIVOT * 1000])
LOOSE = np.radians([[0.0, 1.5, 7.0, 13.0], [5.0, 2.0, 0.0, 0.0]])       # how far each finger opens when the basket is far back / swung forward
STAY = np.array([1.0, 0.85, 0.55, 0.38])                                # how much of the rock each thumb joint takes part in
_Y = np.linspace(-160.0, 80.0, 961)


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _axes(a, b, side):
    """Bone axes as columns: along, towards `side`, across."""
    u = b - a; u = u / np.linalg.norm(u); v = side - (side @ u) * u; v = v / np.linalg.norm(v)
    return np.stack([u, v, np.cross(u, v)], 1)


def bones(g):
    """Rock g (radians, + = basket back) -> one transform per bone (R, t): the pole, the palm, 4 x 3 finger bones, 3 thumb bones."""
    G = _rx(g); turn = lambda p, a: _rx(a) @ (p - PIV) + PIV; Z, X = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    T = [(np.eye(3), np.zeros(3)), (G, PIV - G @ PIV)]
    d = math.degrees(g); let = LOOSE[0] * smoothstep(4, 17, d) + LOOSE[1] * smoothstep(2, 11, -d)
    for f in range(4):
        S = SEG[3 * f:3 * f + 3]; p = turn(S[0, :3], g)
        for j in range(3):                                              # wrap round the pole again, in the leaning plane of the fist
            a, b = S[j, :3], S[j, 3:6]; L = np.linalg.norm(b - a); e = p[:2] + _away(p, GRIP_R + 0.5 * (S[j, 6] + S[j, 7]) - 1.2, let[f] / (1 + j)) * S[j, 9]
            z = PIV[2] + (b[2] - PIV[2]) / math.cos(g) + 0.85 * e[1] * math.tan(g)
            q = np.array([e[0], e[1], z]) - p; q = p + q * (L / np.linalg.norm(q))
            R = _axes(p, q, G @ Z) @ _axes(a, b, Z).T; T.append((R, p - R @ a)); p = q
    P0 = np.concatenate([TH[:, :3], TH[2:, 3:6]]); P = np.stack([turn(p, g * w) for p, w in zip(P0, STAY)])
    for _ in range(4):                                                  # keep the bones' lengths and stay outside the grip
        for j in (2, 3):
            k = np.hypot(*P0[j, :2]) / np.hypot(*P[j, :2]); P[j, :2] *= max(k, 1.0)
        for j in range(3):
            v = P[j + 1] - P[j]; P[j + 1] = P[j] + v * (TH[j, 9] / np.linalg.norm(v))
    for j in range(3):
        R = _axes(P[j], P[j + 1], X) @ _axes(P0[j], P0[j + 1], X).T; T.append((R, P[j] - R @ P0[j]))
    return T


def _dist(P, S):
    """Distance to a capsule with a linear change of radius."""
    a, u = S[:3], S[3:6] - S[:3]; k = np.clip((P - a) @ u / (u @ u), 0, 1)
    return np.linalg.norm(P - a - k[:, None] * u, axis=1) - (S[6] + (S[7] - S[6]) * k)


class Skin:
    """Follows the skeleton with the rest vertices V (n, 3), metres. strap: the wrist strap, whose ends hang on the pole."""

    def __init__(self, V, side, strap=False):
        self.m = np.array([1.0 if side == "R" else -1.0, 1, 1]); P = self.P = np.asarray(V, np.float64) * self.m * 1000
        if not strap:                                       # inside the sleeve the gauntlet is squeezed, so that it stays under the cloth
            P[:, ::2] *= (1 - 0.22 * np.clip((-95 - P[:, 1:2]) / 42, 0, 1))
        ell = lambda c, r: (lambda k: (k - 1) * min(r))(np.linalg.norm((P - c) / r, axis=1))
        palm = np.min([_dist(P, S) for S in META] + [ell(np.array([-4.0, -47, 20]), np.array([17.5, 27, 19.5])), ell(np.array([-1.0, -47, -28]), np.array([16.5, 29, 17]))], 0)
        D = np.stack([palm] + [_dist(P, S) for S in SEG] + [_dist(P, S) for S in TH], 1)
        W = np.exp(-(D - D.min(1, keepdims=True)) / 2.2)
        W[:, 13:] *= smoothstep(-82, -60, P[:, 1])[:, None]                             # the cuff belongs to the palm alone
        r = np.hypot(P[:, 0], P[:, 1]); w = smoothstep(31, 17, r)                       # flesh and leather that touch the grip stay with it
        if strap:
            W[:, 1:13] = 0; w = np.maximum(w, smoothstep(48, 68, P[:, 2]))
        W /= W.sum(1, keepdims=True); self.W = np.concatenate([W[:, :1] * w[:, None], W[:, :1] * (1 - w[:, None]), W[:, 1:]], 1)
        if strap:
            self.W = np.concatenate([w[:, None], self.W[:, 1:] / np.maximum(self.W[:, 1:].sum(1, keepdims=True), 1e-9) * (1 - w[:, None])], 1)

    def __call__(self, f, lift=None):
        """f = forearm (elbow to wrist) as a unit vector in the hand frame. lift = offsets added first (n, 3), metres. -> vertices, metres"""
        f = np.asarray(f, float) * self.m; g = float(hand.tilt(f)); q = hand.turn_x(f, -g)
        P = self.P if lift is None else self.P + lift * self.m * 1000
        s = math.hypot(q[0], q[2]) + 1e-9; ph = math.atan2(s, q[1]) * smoothstep(-28.0, -76.0, _Y); k = np.argmin(np.abs(_Y)); h = _Y[1] - _Y[0]
        c, r = (lambda A: A - A[k])(np.concatenate([[0], np.cumsum(0.5 * (np.cos(ph[1:]) + np.cos(ph[:-1]))) * h])), (lambda A: A - A[k])(np.concatenate([[0], np.cumsum(0.5 * (np.sin(ph[1:]) + np.sin(ph[:-1]))) * h]))
        i = P[:, 1] < -27.0; y, d = P[i, 1], np.array([q[0], q[2]]) / s                 # bend behind the palm, towards the forearm
        a = np.interp(y, _Y, ph); n = P[i][:, [0, 2]] @ d; o = P[i][:, [0, 2]] - n[:, None] * d
        B = P.copy(); e = np.interp(y, _Y, r) + n * np.cos(a)
        B[i, 1] = np.interp(y, _Y, c) - n * np.sin(a); B[i, 0], B[i, 2] = o[:, 0] + e * d[0], o[:, 1] + e * d[1]
        M = (self.W @ np.stack([np.concatenate([R, t[:, None]], 1).ravel() for R, t in bones(g)])).reshape(-1, 3, 4)        # blended transform of each vertex
        return ((M[:, :, :3] @ B[:, :, None])[:, :, 0] + M[:, :, 3]) * self.m * (hand.SIZE * 1e-3)
