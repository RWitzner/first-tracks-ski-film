"""The skier's hand as a skeleton: bones round the grip, and how grip, fingers and wrist share the angle between pole and forearm.

Right hand in the rig's hand frame (= the pole's frame): X = back of the hand, Y = knuckles, Z = up the pole. The left hand is its mirror
image in X. Numpy only: used by the rig (where is the wrist?), by the glove mesh and by its skinning (gear.soft)."""
import math
import numpy as np

HAND = 0.085                    # fist centre to wrist, metres (before SIZE)
SIZE = 1.10                     # a well padded freeride glove round that hand: everything in the fist's frame is this much larger (helmet films, 24/12)
PIVOT = -0.012                  # the pole rocks in the fist about this height (m, along the pole)
NEUTRAL, SHARE, BACK, FORTH = math.radians(8.0), 0.46, math.radians(21.0), math.radians(13.0)
_Q = np.linspace(-HAND, 0.0, 41)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def tilt(f):
    """How far the pole rocks in the grip (radians, + = basket back towards the elbow) when the forearm points along the unit
    vectors f (n, 3) in the hand frame. The wrist does the rest."""
    a = np.arcsin(np.clip(f[..., 2], -1, 1)) - NEUTRAL
    m = np.where(a > 0, BACK, FORTH)
    return m * np.tanh(SHARE * a / m)


def turn_x(v, a):
    """Rotate vectors about X by a (radians): Y towards Z."""
    c, s = np.cos(a), np.sin(a)
    return np.stack([v[..., 0], c * v[..., 1] - s * v[..., 2], s * v[..., 1] + c * v[..., 2]], -1)


def wrist(f):
    """Forearm directions f (n, 3; elbow to wrist, hand frame, right hand) -> the wrist in the hand frame (m)."""
    f = np.atleast_2d(f); g = tilt(f); q = turn_x(f, -g)                    # as the fist sees it
    s = np.hypot(q[:, 0], q[:, 2]) + 1e-9; a = np.arctan2(s, q[:, 1])[:, None]
    ph = a * smoothstep(-0.028, -0.076, _Q); w = np.full(len(_Q), _Q[1] - _Q[0]); w[0] = w[-1] = 0.5 * w[0]
    y, r = -(np.cos(ph) * w).sum(1), -(np.sin(ph) * w).sum(1)
    c = np.stack([r * q[:, 0] / s, y, r * q[:, 2] / s], 1); o = np.array([0, 0, PIVOT])
    return SIZE * (turn_x(c - o, g) + o)
