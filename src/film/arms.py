"""The skier's arms: out of the picture most of the time, one at a time in it, then physics.

Measured on skiers' own helmet films: the hands ride beside the hips, elbows bent about square, just below the picture. Before a turn changes, one
arm comes up out of the lower corner in a quarter of a second, stays 0.5-1 s with a slow drift, sometimes sets the pole, and drops out again; then the
other one, or none (VISITS, PLANTS, DOES). Landings, the jump and the stop have key poses (choreograph). Where a hand is seen its place is given in the
picture (how many frame widths from its own side, how many frame heights from the top, how far from the eye), elsewhere in the torso's axes.
The fist then hangs on the shoulder like a mass on a spring, so take-offs, landings, bumps and the change of lean throw it about a little
late. The pole is a stick in a loose grip: pulled by wrist and fingers, thrown by the hand, held by the snow at a plant, which also stops
the hand for a moment, and kept out of the snow otherwise.
"""
import math
import numpy as np
from numba import njit
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from shared import config as C, noise as N
from shared.slope import PROFILE
from film import drop, surface
from film.surface import surf_at
from film.ride import HZ
from gear import hand

UP = np.array([0.0, 0.0, 1.0])
UPPER, FORE = 0.30, 0.27    # upper arm, forearm
TIP = 1.11                  # fist to the pole's tip
SHOULDER = 0.185            # half the shoulder width

# When and where a pole tip meets the snow: time, side, metres ahead of and beside the feet. The sound and the thrown snow are made for
# these moments: a new time needs both of them again. A plant may be left out: most turns in deep snow have none.
PLANTS = ((10.242, -1, .15, .56), (15.050, -1, .30, .56), (19.620, 1, .60, .68), (23.400, -1, .62, .52), (26.400, -1, .50, .70), (28.020, 1, .48, .70))
# How: the fist in the picture when the tip meets the snow (widths from its side, heights from the top); how long before that the wrist sets out (s);
# how far it swings past it (degrees); how far the snow pushes the hand back (m); how long the hand still stays (s)
DOES = {10.242: (.33, .80, .62, 9, .054, .10), 15.050: (.35, .81, .50, 6, .050, .05), 19.620: (.35, .71, .38, 5, .085, .04), 23.400: (.34, .72, .48, 7, .050, .06), 26.400: (.35, .79, .34, 10, .070, .10), 28.020: (.36, .75, .60, 8, .055, .12)}


def sm(a, s):
    return gaussian_filter1d(a, s * HZ, axis=0, mode="nearest")


def nrm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def dot(a, b):
    return np.sum(a * b, axis=-1, keepdims=True)


def step(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def pulse(t, t0, rise, fall):
    return step(t0 - rise, t0, t) * (1 - step(t0, t0 + fall, t))


def frame(x, y, z, o):
    M = np.zeros((len(o), 4, 4)); M[:, 3, 3] = 1
    M[:, :3, 0], M[:, :3, 1], M[:, :3, 2], M[:, :3, 3] = x, y, z, o
    return M


def noise1(t, freq, seed):
    return np.array([N.n2(float(a) * freq, seed * 1.37, 700 + seed) for a in t])


def noise3(t, freq, seed):
    return np.stack([noise1(t, freq * k, seed + j) for j, k in enumerate((1.0, 1.2, 1.4))], -1)


def ik(a, c, la, lc, hint):
    """Middle joint between a and c with bone lengths la, lc, bending towards hint."""
    d = c - a; L = np.linalg.norm(d, axis=1, keepdims=True)
    L2 = np.clip(L, abs(la - lc) + 1e-3, (la + lc) * 0.999)
    u = d / L; h = nrm(hint - dot(hint, u) * u); x = (la * la - lc * lc + L2 * L2) / (2 * L2)
    return a + u * x + h * np.sqrt(np.maximum(la * la - x * x, 0))


# --- key poses --------------------------------------------------------------------------------------------------
# where a pole points in the torso's axes (out, forward, up)
TRAIL, HANG, FLAT = (.30, -.84, -.45), (.24, -.44, -.86), (.42, -.88, -.10)


class Track:
    """The key poses of one arm: time, fist (out, forward, up), elbow lift 0..1, pole direction, all in the torso's axes."""

    def __init__(self, sg, body, seed):
        self.sg, self.B, self.rng, self.k = sg, body, np.random.default_rng(seed), []

    def eye(self, t, w, v, d):
        B = self.B; i = min(int(round(t * HZ)), len(B["S"]) - 1); x, y = self.sg * (0.5 - w) * C.W, (0.5 - v) * C.H
        r = math.hypot(x, y) + 1e-9; th = float(C.lens_theta(r)); H = B["head"][i]
        ray = math.cos(th) * H[:3, 1] + math.sin(th) * (x / r * H[:3, 0] + y / r * H[:3, 2])
        return H[:3, 3] + np.multiply.outer(d, ray), i

    def local(self, v, i):
        B = self.B; return np.array([self.sg * (v @ B["rt"][i]), v @ B["ft"][i], v @ B["tu"][i]])

    def body(self, t, q, lift=.3, pole=TRAIL):
        self.k.append((t, *q, lift, *nrm(np.array(pole, float)))); return self

    def see(self, t, w, v, d=.62, lift=.5, pole=HANG):
        """The fist seen w frame widths from its own side of the picture, v frame heights from the top, d metres from the eye."""
        P, i = self.eye(t, w, v, d); return self.body(t, self.local(P - self.B["S"][i], i), lift, pole)

    def low(self, t, dq=(0, 0, 0), lift=.25, pole=TRAIL):
        """Out of the picture beside the hip, never twice the same."""
        B = self.B; i = int(round(t * HZ)); q = np.array((.42, .10, -.40)) + dq + self.rng.normal(0, 1, 3) * (.02, .025, .02); H = B["head"][i]
        for _ in range(12):
            r = H[:3, :3].T @ (B["S"][i] + self.sg * q[0] * B["rt"][i] + q[1] * B["ft"][i] + q[2] * B["tu"][i] - H[:3, 3]); s = math.hypot(r[0], r[2])
            if -float(C.lens_radius(math.atan2(s, r[1]))) * r[2] / s > 0.60 * C.H:         # a good way below the lower edge
                break
            q += (.004, -.025, -.008)
        return self.body(t, q, lift, pole)

    def seen(self, i, w, v, d):
        """The same for a whole path (arrays) at the samples i: the fist in the torso's axes."""
        B = self.B; H = B["head"][i]; x, y = self.sg * (0.5 - w) * C.W, (0.5 - v) * C.H; r = np.hypot(x, y) + 1e-9; th = np.asarray(C.lens_theta(r))[:, None]
        P = H[:, :3, 3] - B["S"][i] + d[:, None] * (np.cos(th) * H[:, :3, 1] + np.sin(th) * ((x / r)[:, None] * H[:, :3, 0] + (y / r)[:, None] * H[:, :3, 2]))
        return np.concatenate([self.sg * dot(P, B["rt"][i]), dot(P, B["ft"][i]), dot(P, B["tu"][i])], 1)

    def contact(self, tc, w, v):
        """The fist seen at w, v when the tip meets the snow: its place in the torso's axes and where the pole points."""
        d = np.arange(.30, .95, .002); P, i = self.eye(tc, w, v, d); tip = self.B["tips"][tc]
        j = np.flatnonzero(np.diff(np.sign(np.linalg.norm(P - tip, axis=1) - TIP)) != 0)
        assert len(j), "plant %.3f: the pole is too short for w %.2f v %.2f" % (tc, w, v)
        P = P[j[0]]; return self.local(P - self.B["S"][i], i), self.local((tip - P) / TIP, i)

    def curves(self, t):
        """Smooth curves through the keys. Sideways follows a little late, the elbow leads: the fist moves in arcs."""
        K = np.array(sorted(self.k)); lag = (.022, -.008, 0, -.03, -.04, -.04, -.04)
        return np.stack([PchipInterpolator(K[:, 0], K[:, 1 + j])(np.clip(t - lag[j], K[0, 0], K[-1, 0])) for j in range(7)], -1), K


def choreograph(K, s):
    """Key poses of the first landing, the jump off the pillow and the stop. Between them the arms come and go on their own (KEEP)."""
    see, low, body = K.see, K.low, K.body
    if s == "R":
        body(4.90, (.38, .46, -.28), .3, (.22, -.50, -.80))
        see(5.40, .15, .42, .66, .55, (.36, -.40, -.84)); see(5.70, .09, .31, .64, .8, (.46, -.45, -.74))
        body(5.92, (.36, .40, -.33), .35, (.30, -.71, -.64)); body(6.15, (.31, .36, -.25), .32, (.31, -.77, -.56)); low(6.60); low(24.12)
        low(24.46, (.02, .02, .02)); see(24.74, .24, .92, .50, .3); see(24.96, .29, .78, .52, .3, (.34, -.60, -.72)); see(25.16, .27, .84, .52, .3); body(25.40, (.44, .22, -.46), .2, (.42, -.70, -.58)); body(25.66, (.46, .14, -.44), .25, (.40, -.76, -.52))
        low(32.50); see(32.88, .11, .73, .54, .8, FLAT); see(33.18, .14, .56, .55, .95, FLAT); see(33.50, .12, .85, .53, .6); low(33.76, (.06, -.03, .02), .3, (.5, -.6, -.6))
        body(34.8, (.42, .20, -.44), .2, (.3, -.35, -.88)); body(35.8, (.36, .24, -.44), .15, (.25, -.10, -.96)); body(41., (.36, .24, -.44), .15, (.25, -.10, -.96))
    else:
        body(4.90, (.38, .46, -.28), .3, (.22, -.50, -.80))
        see(5.26, .22, .50, .66, .45, (.33, -.44, -.84)); see(5.56, .20, .60, .64, .5, (.36, -.42, -.82))
        body(5.92, (.35, .39, -.35), .32, (.30, -.73, -.62)); body(6.18, (.31, .36, -.26), .30, (.30, -.77, -.57)); low(6.60); low(24.18, (0, .03, .03))
        see(24.44, .10, .82, .52, .5); see(24.70, .06, .56, .55, .8, (.55, -.42, -.72)); see(25.00, .12, .60, .54, .7, (.50, -.50, -.70)); see(25.20, .15, .78, .52, .6, (.50, -.52, -.70)); see(25.48, .05, .47, .56, .95, (.62, -.40, -.68)); see(25.78, .08, .52, .54, .85, (.55, -.42, -.72)); see(26.06, .15, .60, .52, .6)
        low(31.80); see(32.18, .15, .83, .52, .6, TRAIL); see(32.58, .22, .71, .54, .5, HANG); see(32.94, .25, .62, .55, .6, HANG); see(33.25, .16, .38, .58, .9, (.5, -.3, -.8)); see(33.62, .21, .48, .57, .8, (.45, -.4, -.8))
        see(34.10, .24, .74, .54, .5, (.35, -.35, -.87)); body(34.9, (.42, .30, -.40), .2, (.2, -.15, -.96)); body(35.9, (.36, .24, -.44), .15, (.22, -.08, -.97)); body(41., (.36, .24, -.44), .15, (.22, -.08, -.97))


# Share of the key poses above (time, share), per arm; the rest of the time the arms come and go on their own.
KEEP = dict(R=((5.9, 1.), (6.18, 1.), (6.50, 0.), (24.16, 0.), (24.60, 1.), (25.34, 1.), (25.74, 0.), (32.20, 0.), (32.8, 1.)), L=((5.9, 1.), (6.20, 1.), (6.50, 0.), (24.00, 0.), (24.40, 1.), (25.78, 1.), (26.10, 0.), (31.75, 0.), (32.15, 1.)))
# Where a hand rides when it has nothing to do, in the torso's axes (out, ahead, up), where its pole points (degrees ahead of straight down, degrees out), and
# what sort of arm it is: how fast (Hz) and how damped it sinks when a turn presses, how level it is carried when he leans, how far it follows his eyes.
REST = dict(R=(.455, .092, -.396), L=(.412, .100, -.422)); REST_POLE = dict(R=(-62., 46.), L=(-65., 43.))
ARM = dict(R=(1.75, .36, .62, .44), L=(2.15, .46, .55, .50))
# When an arm is seen: seconds up, seconds down, metres from the eye, elbow, where the pole points (degrees ahead of straight down, out) and its way through the
# picture: time, w, v. Measured on a rider with bright sleeves: a hand comes in from the side, swings up and inwards in one arc of a
# quarter to a third of the picture and drops out under the lower edge a second later, never still. The other hand often looks in at the edge meanwhile.
VISITS = dict(R=(
    (.24, .22, .50, .50, -64, 46, ((7.15, .06, .84), (7.26, .16, .68), (7.58, .27, .63), (7.88, .36, .70), (8.02, .41, .95))),                                 # no plant, only the swing
    (.22, .30, .49, .30, -60, 50, ((9.24, .03, .92), (9.57, .11, .79), (9.72, .08, .97))),                                                                     # balance, at the edge
    (.22, .24, .48, .30, -46, 44, ((10.84, .20, .98), (11.07, .30, .86), (11.22, .36, 1.00))),
    (.26, .24, .50, .55, -36, 30, ((11.62, .05, .78), (11.73, .16, .58), (12.16, .28, .53), (12.46, .36, .64), (12.65, .39, .86), (12.80, .41, 1.02))),         # half a flick that never reaches the snow
    (.20, .20, .53, .75, -58, 58, ((16.30, .00, .78), (16.42, .07, .57), (16.70, .11, .60), (16.88, .08, .78), (17.00, .03, .98))),                             # he brakes: the arm flies out to the side
    (.24, .20, .48, .45, -50, 46, ((19.02, .16, 1.00), (19.20, .25, .80), (19.44, .33, .66), (19.62, .35, .71), (19.68, .35, .73))),                            # plant, hard, in the middle of the brake
    (.15, .34, .50, .35, -70, 50, ((20.62, .02, .92), (20.74, .10, .80), (20.90, .07, .97))),
    (.22, .22, .43, .70, -40, 34, ((21.72, .12, .86), (21.86, .30, .62), (22.10, .42, .53), (22.30, .44, .66), (22.44, .43, .98))),                             # the snow from the tree: the forearm up in front of him
    (.30, .36, .50, .30, -66, 48, ((23.62, .05, 1.00), (23.92, .10, .86), (24.10, .08, .98))),
    (.30, .26, .48, .50, -62, 42, ((27.30, .04, .92), (27.48, .16, .73), (27.80, .31, .65), (28.02, .36, .75), (28.12, .36, .79))),                             # plant
    (.10, .26, .58, .55, -30, 30, ((30.52, .17, .88), (30.61, .25, .60), (30.74, .29, .53), (30.92, .25, .70), (31.06, .20, 1.00))),                            # the ski that is caught: both hands forward, this one first
    (.20, .30, .48, .35, -60, 48, ((31.52, .06, .98), (31.74, .14, .83), (31.92, .11, 1.00)))), L=(
    (.20, .30, .52, .35, -64, 40, ((6.12, .26, .82), (6.68, .31, .77))),                                                                                        # still up after the landing
    (.22, .28, .49, .35, -62, 50, ((8.06, .03, .95), (8.39, .13, .79), (8.54, .10, .99))),
    (.26, .28, .49, .55, -66, 41, ((9.22, .04, .80), (9.33, .15, .62), (9.76, .28, .58), (10.02, .33, .68), (10.24, .33, .80), (10.34, .33, .82))),            # plant
    (.22, .26, .49, .35, -60, 48, ((11.38, .05, .92), (11.71, .15, .78), (11.86, .11, 1.00))),
    (.22, .24, .47, .35, -56, 44, ((13.06, .08, .95), (13.17, .20, .77), (13.61, .28, .80), (13.76, .32, 1.02))),
    (.24, .30, .47, .30, -54, 46, ((14.44, .22, 1.02), (14.60, .28, .88), (14.86, .34, .80), (15.05, .35, .82), (15.12, .35, .84))),                            # plant, low: only the glove shows
    (.18, .22, .46, .55, -44, 40, ((16.52, .30, 1.02), (16.62, .34, .84), (16.80, .37, .80), (16.96, .36, 1.00))),                                              # he brakes: drawn in, close to him
    (.16, .26, .50, .95, -80, 60, ((17.50, .00, .74), (17.62, .08, .50), (17.84, .11, .44), (18.02, .07, .60), (18.18, .00, .86))),                             # the trunk he heads for: elbow and forearm up on that side
    (.14, .20, .52, .60, -90, 50, ((20.06, .02, .84), (20.16, .10, .62), (20.30, .09, .70), (20.42, .04, .96))),                                                # flung out for balance, short
    (.26, .28, .48, .50, -60, 44, ((22.84, .06, .92), (23.00, .19, .72), (23.24, .30, .63), (23.40, .34, .72), (23.47, .34, .75))),                             # plant
    (.20, .28, .52, .65, -82, 46, ((25.96, .11, .60), (26.12, .20, .58), (26.30, .30, .68), (26.40, .35, .79), (26.48, .35, .82))),                             # still high after the landing, and from there straight down into the plant
    (.26, .24, .43, .85, -36, 58, ((29.62, .14, .94), (29.76, .28, .64), (29.98, .38, .46), (30.14, .40, .58), (30.26, .40, .96))),                             # up against the snow that falls from the branch
    (.09, .30, .55, .45, -48, 40, ((30.60, .10, .96), (30.70, .19, .70), (30.86, .20, .66), (31.04, .13, .84), (31.16, .10, 1.02)))))
# Corrections: something under the skis or a trunk too close, and a hand jumps: when, which way (out, ahead, up; m). Quickly there, slower back, each arm its own.
SAVES = dict(R=((8.62, .03, .02, .05), (9.52, .05, .00, .03), (13.30, .04, .03, .05), (14.42, .05, -.02, .04), (15.70, .02, .04, .05), (17.62, .07, .02, .06), (18.46, .02, .02, .03), (20.20, .08, .02, .08), (22.70, .05, .03, .04),
                (25.44, .02, -.03, .04), (26.28, .03, .02, .05), (28.62, .05, .03, .04), (29.94, -.03, -.03, .05), (30.98, .06, .02, .06), (32.02, .03, .02, .05)),
             L=((7.40, .04, .02, .04), (8.34, .05, .01, .04), (9.60, .02, .03, .04), (11.62, .05, .01, .05), (12.44, .03, .03, .04), (14.40, .02, .03, .05), (16.42, .02, .03, .03), (18.66, .05, .02, .05), (19.60, .06, .02, .07),
                (22.04, -.03, .02, .05), (24.02, .03, .02, .03), (27.12, .04, .02, .04), (28.40, .06, .03, .06), (30.52, .02, .06, .05), (31.60, .05, .00, .05)))


def rise(a, b, x):
    """0 to 1 between a and b, starting and ending softly."""
    u = np.clip((x - a) / (b - a), 0, 1); return u * u * u * (10 - 15 * u + 6 * u * u)


def sag(x, f, z):
    """x felt by an arm: a damped spring of f Hz."""
    w = 2 * math.pi * f; o = np.zeros(len(x)); p, v = x[0], 0.0
    for i in range(len(x)):
        v += (w * w * (x[i] - p) - 2 * z * w * v) / HZ; p += v / HZ; o[i] = p
    return o


def loose(t, s, K, tc, B):
    """The run between the key poses: fist (out, ahead, up), elbow lift and pole direction in the torso's axes. Resting place, slow drift and what the
    turn does to the arm, then VISITS: elbow first, hand, wrist last; the plants inside them; after the touch the body passes."""
    k = 81 if s == "R" else 91; sg = 1.0 if s == "R" else -1.0; hz, z, level, follow = ARM[s]; ft, rt, f = B["ft"], B["rt"], B["head"][:, :3, 1]
    press = sag(np.clip(sm(B["load"], .03), 0, 2.4) - 1.0, hz, z); sink = press[:, None] * np.array((.016, -.014, -.042))
    q = np.array(REST[s]) + np.stack([.024 * noise1(t, .43, k) + .010 * noise1(t, 1.15, k + 6), .026 * noise1(t, .57, k + 1) + .012 * noise1(t, 1.3, k + 7), .026 * noise1(t, .50, k + 2) + .012 * noise1(t, 1.05, k + 8)], -1)
    q = q + sink; lift = .30 + .15 * noise1(t, .62, k + 3) - .15 * press
    fi, ps = REST_POLE[s][0] + 9 * noise1(t, .48, k + 4) - 7 * press, REST_POLE[s][1] + 5 * noise1(t, .7, k + 5)
    level, follow = level * (1 + .50 * noise1(t, .27, k + 10)), follow * (1 + .60 * noise1(t, .31, k + 11))                    # never the same share twice
    a = level * sm(np.arcsin(np.clip(-rt[:, 2], -.8, .8)), .06); y = follow * sm(np.arctan2(f[:, 0] * ft[:, 1] - f[:, 1] * ft[:, 0], f[:, 0] * ft[:, 0] + f[:, 1] * ft[:, 1]), .08)

    def held(w):                                                                # nearly level when he leans, and turned a little to where he looks
        X, Y, Z = sg * w[:, 0], w[:, 1], w[:, 2]; X, Y = X * np.cos(y) + Y * np.sin(y), Y * np.cos(y) - X * np.sin(y)
        return np.stack([sg * (X * np.cos(a) - Z * np.sin(a)), Y, X * np.sin(a) + Z * np.cos(a)], -1)

    def stick(fi, ps):
        fi, ps = np.radians(fi), np.radians(ps); return np.stack([np.sin(ps), np.cos(ps) * np.sin(fi), -np.cos(ps) * np.cos(fi)], -1)
    q = held(q); p = held(stick(fi, ps)); fi, ps = np.degrees(np.arctan2(p[:, 1], -p[:, 2])), np.degrees(np.arcsin(np.clip(p[:, 0], -1, 1)))
    for n, (up, down, d, e, a_, b_, way) in enumerate(VISITS[s]):
        T_, w_, v_ = np.array(way).T; at, to = T_[0], T_[-1]; i = np.arange(int((at - up - .5) * HZ), int((to + down + .5) * HZ)); x = t[i]; u = np.clip(x, at, to); m = k + 20 + 5 * n
        go = sm(K.seen(i, PchipInterpolator(T_, w_)(u) + .016 * noise1(x, 1.4, m), PchipInterpolator(T_, v_)(u) + .024 * noise1(x, 1.3, m + 1), d + .045 * np.sin(np.pi * (u - at) / (to - at)) + .02 * noise1(x, .9, m + 2)), .050) + .8 * sink[i]
        g = lambda d: rise(at - up, at, x + d) * (1 - rise(to, to + down, x + d))
        q[i] += (go - q[i]) * g(0)[:, None]; lift[i] += (e + .10 * noise1(x, .8, m + 3) - lift[i]) * g(.03); fi[i] += (a_ + 6 * noise1(x, .9, m + 4) - fi[i]) * g(-.05); ps[i] += (b_ - ps[i]) * g(-.05)
    for j, (c, *by) in enumerate(SAVES[s]):
        q = q + (pulse(t, c, .09, .28) - .30 * pulse(t, c + .32, .20, .24))[:, None] * np.array(by) * (1.35 + .4 * N.n2(j * 1.7, 3.1, 900 + k)); lift = lift + .25 * pulse(t, c, .10, .30)
    for c in tc:
        w, v, wrist_, over, _, stay = DOES[c]; at, pc = K.contact(c, w, v); f1, p1 = math.degrees(math.atan2(pc[1], -pc[2])), math.degrees(math.asin(pc[0]))
        go = at + pulse(t, c - .19, .26, .18)[:, None] * np.array((.008, -.010, .030)) - (rise(c - .12, c + .15, t) - .42)[:, None] * np.array((0, 0, .085))        # a little up, then down on it
        q = q + (go - q) * (rise(c - .36, c - .03, t) * (1 - rise(c + stay, c + stay + .27, t)))[:, None]
        g = step(c - wrist_, c - .06, t) * (1 - rise(c + .03, c + .36, t)); fi = fi + (f1 + over * pulse(t, c - .06, .20, .06) - fi) * g - 10 * pulse(t, c + .28, .24, .5); ps = ps + (p1 + 8 * pulse(t, c - .20, .24, .16) - ps) * g + 24 * pulse(t, c + .17, .13, .34)
    return np.concatenate([q, lift[:, None], stick(fi, ps)], 1)


def calm(t, q, s, tc, K, B):
    """Loose hands, and the key poses where they count."""
    x, g = np.array(KEEP[s]).T; g = PchipInterpolator(x, g)(np.clip(t, x[0], x[-1]))[:, None]; o = loose(t, s, K, tc, B) * (1 - g) + q * g; o[:, 4:7] = nrm(o[:, 4:7]); return o


# --- physics ----------------------------------------------------------------------------------------------------
TURN = 7.8                  # rad/s


@njit(cache=True, fastmath=True)
def _spring(a, w, z, dt):
    """Displacement of a mass on a spring whose support is accelerated by a (n, 3)."""
    n = len(a); o = np.zeros((n, 3)); x = np.zeros(3); v = np.zeros(3)
    for i in range(1, n):
        for j in range(3):
            v[j] += dt * (-w[i] * w[i] * x[j] - 2 * z[i] * w[i] * v[j] - a[i, j]); x[j] += dt * v[j]; o[i, j] = x[j]
    return o


@njit(cache=True, fastmath=True)
def _pole(H, vH, aH, D, fa, w, z, t, tc, px, py, tab, clear, out, hgt):
    """The pole as a stick in a loose grip: pulled towards the direction D, thrown about by the hand's acceleration, held by the
    snow when it is planted (from the times tc on) and kept clear of it otherwise. hgt = the tip's height over the snow.
    Powder does not stop a tip at once, and at speed it ploughs a little: the pole never turns faster than about TURN."""
    n = len(t); dt = t[1] - t[0]; L = TIP
    p = D[0].copy(); o = np.zeros(3); m = 0
    for i in range(n):
        d = D[i]; dot_ = p[0] * d[0] + p[1] * d[1] + p[2] * d[2]
        ex, ey, ez = p[1] * d[2] - p[2] * d[1], p[2] * d[0] - p[0] * d[2], p[0] * d[1] - p[1] * d[0]
        s = math.sqrt(ex * ex + ey * ey + ez * ez) + 1e-9; an = math.atan2(s, dot_) / s
        W = w[i]; k = W * W * an
        ax, ay, az = -aH[i, 0] / 0.65, -aH[i, 1] / 0.65, -aH[i, 2] / 0.65
        tx = k * ex + p[1] * az - p[2] * ay - 2 * z[i] * W * o[0]
        ty = k * ey + p[2] * ax - p[0] * az - 2 * z[i] * W * o[1]
        tz = k * ez + p[0] * ay - p[1] * ax - 2 * z[i] * W * o[2]
        x, y, zz = H[i, 0] + L * p[0], H[i, 1] + L * p[1], H[i, 2] + L * p[2]
        h = zz - surf_at(x, y, px, py, tab)
        while m < len(tc) - 1 and t[i] > tc[m] + 0.6:
            m += 1
        c = t[i] - tc[m]
        if c > -1e-6 and c < 0.20:                                   # planted: the snow holds the tip while the body passes
            if h < 0.0:
                vx = vH[i, 0] + L * (o[1] * p[2] - o[2] * p[1]); vy = vH[i, 1] + L * (o[2] * p[0] - o[0] * p[2]); vz = vH[i, 2] + L * (o[0] * p[1] - o[1] * p[0])
                g = min(-h / 0.025, 1.0) / (0.022 * L) * min(max((TURN - math.sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2])) / 1.5, 0.0), 1.0)
                tx -= g * (p[1] * vz - p[2] * vy); ty -= g * (p[2] * vx - p[0] * vz); tz -= g * (p[0] * vy - p[1] * vx)
        elif not (c > -0.12 and c < 0.28) and h < clear[i]:          # otherwise it stays clear of the snow
            g = 900.0 * (clear[i] - h)
            tx += g * p[1] - 25.0 * o[0]; ty -= g * p[0] + 25.0 * o[1]; tz -= 25.0 * o[2]
        q = p[0] * fa[i, 0] + p[1] * fa[i, 1] + p[2] * fa[i, 2]       # wrist and grip only give so far
        if q < -0.87 or q > 0.42:
            e = q + 0.87 if q < 0 else q - 0.42
            cx, cy, cz = p[1] * fa[i, 2] - p[2] * fa[i, 1], p[2] * fa[i, 0] - p[0] * fa[i, 2], p[0] * fa[i, 1] - p[1] * fa[i, 0]
            g = -2500.0 * e / (math.sqrt(cx * cx + cy * cy + cz * cz) + 1e-6)
            tx += g * cx - 30.0 * o[0]; ty += g * cy - 30.0 * o[1]; tz += g * cz - 30.0 * o[2]
        r = math.sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2])       # a loose hand lets a fast pole slip: nothing whips
        if r > TURN and t[i] > 5.9:
            g = 90.0 * (r - TURN) / r; tx -= g * o[0]; ty -= g * o[1]; tz -= g * o[2]
        o[0] += dt * tx; o[1] += dt * ty; o[2] += dt * tz
        r = o[0] * p[0] + o[1] * p[1] + o[2] * p[2]                  # no spin about its own axis
        o[0] -= r * p[0]; o[1] -= r * p[1]; o[2] -= r * p[2]
        nx = p[0] + dt * (o[1] * p[2] - o[2] * p[1]); ny = p[1] + dt * (o[2] * p[0] - o[0] * p[2]); nz = p[2] + dt * (o[0] * p[1] - o[1] * p[0])
        r = math.sqrt(nx * nx + ny * ny + nz * nz); p[0] = nx / r; p[1] = ny / r; p[2] = nz / r
        out[i, 0] = p[0]; out[i, 1] = p[1]; out[i, 2] = p[2]
        hgt[i] = H[i, 2] + L * p[2] - surf_at(H[i, 0] + L * p[0], H[i, 1] + L * p[1], px, py, tab)


@njit(cache=True, fastmath=True)
def _slow(p, w, dt):
    """Directions p (n, 3) that never turn faster than w (n, rad/s): what is asked for quicker comes a few hundredths of a second later."""
    o = p.copy(); q = p[0].copy()
    for i in range(1, len(p)):
        c = q[0] * p[i, 0] + q[1] * p[i, 1] + q[2] * p[i, 2]; a = math.acos(min(max(c, -1.0), 1.0)); k = w[i] * dt
        if a > k:
            f, g = math.sin(a - k) / math.sin(a), math.sin(k) / math.sin(a); q = f * q + g * p[i]
        else:
            q = p[i].copy()
        o[i] = q
    return o


def lifted(H, D, m, pillow, keep):
    """Raise pole directions D until the tips are m above the untouched snow (weight keep 0..1)."""
    for _ in range(8):
        q = H + TIP * D; h = q[:, 2] - surface.surf(q[:, 0], q[:, 1], pillow)
        D = nrm(D + UP * (np.clip(m - h, 0, None) * keep / TIP * 1.15)[:, None])
    return D


def within(D, fa, side, lim=0.84, soft=0.10):
    """Wrist and grip only let the pole swing back to about 30 degrees from the forearm: turn D away from it, rather sideways."""
    c = dot(D, -fa); g = D + fa * c + 0.35 * (side - dot(side, fa) * fa) * step(lim - 2 * soft, lim, c); x = (c - lim + soft) / soft
    c2 = np.where(c > lim - soft, lim - soft + soft * np.tanh(x), c)
    return -fa * c2 + nrm(g) * np.sqrt(np.maximum(1 - c2 * c2, 0))


def solve(t, B, info=None):
    """B: S, spine, rt, ft, tu (torso centre and axes), head (camera), F, heading (feet), v (speed), load, pillow.
    Returns per side: hand (n, 4, 4), elbow, wrist, shoulder."""
    n = len(t); dt = 1 / HZ; out = {}; S, spine, rt, ft, tu, pillow, load = (B[k] for k in ("S", "spine", "rt", "ft", "tu", "pillow", "load"))
    dd = lambda a, s: np.gradient(np.gradient(sm(a, s), dt, axis=0), dt, axis=0)
    wb = step(*drop.TAKE_OVER, t)[:, None]; fast = step(2, 9, B["v"]); rest = step(34.6, 35.8, t)
    acc = [dd(a, 0.02) for a in (S, rt, ft, tu)]; ahead = np.stack([np.sin(B["heading"]), np.cos(B["heading"])], -1); B["tips"] = {}
    run = step(5.95, 6.25, t)[:, None]; slip = np.where((t > 6.0) & (t < 33.0), 7.5, 99.0); fold = 0.42 - 0.075 * run[:, 0]                              # elbows down, and hands closer to him than at the start
    for tc, sg, a, b in PLANTS:
        i = int(round(tc * HZ)); f = ahead[i]; xy = B["F"][i, :2] + a * f + sg * b * np.array([f[1], -f[0]])
        B["tips"][tc] = np.array([*xy, surface.surf(xy[None, 0], xy[None, 1], pillow)[0] - 0.003])
    # lumps under the skis: the legs take most of them, the rest arrives in the arms, in one a little later and harder than in the other
    air = sm(maximum_filter1d((load < 0.02).astype(float), int(0.7 * HZ)), 0.06); lump = surface.surf(B["F"][:, 0], B["F"][:, 1], pillow); lump = (sm(lump, 0.050) - sm(lump, 0.24)) * fast * (1 - air)
    anew = step(13.3, 14.1, t)[:, None]
    for s, sg in (("L", -1), ("R", 1)):
        up = np.max([rise(v_[6][0][0] - v_[0], v_[6][0][0], t) * (1 - rise(v_[6][-1][0], v_[6][-1][0] + v_[1], t)) for v_ in VISITS[s]], 0); K = Track(sg, B, 400 + sg); choreograph(K, s); q, keys = K.curves(t); q = calm(t, q, s, [a_[0] for a_ in PLANTS if a_[1] == sg], K, B); q = drop.hands(t, s) * (1 - wb) + q * wb; q[:, :3] = sm(q[:, :3], 0.022); lift = sm(q[:, 3], 0.05)
        hz, z, late, felt = (2.15, .36, .095, .62) if sg > 0 else (2.60, .43, .070, .85)
        axes = lambda q: rt * (sg * q[:, 0])[:, None] + ft * q[:, 1:2] + tu * q[:, 2:3]
        # the arm is a mass on a spring: what throws the shoulders about throws the hands a little later and further
        a = acc[0] + acc[1] * (sg * q[:, 0])[:, None] + acc[2] * q[:, 1:2] + acc[3] * q[:, 2:3]
        a = sm(a, 0.012); a = a - 0.75 * sm(a, 0.30)
        a = a + (fast * (0.5 + 0.5 * np.clip(load, 0, 2)))[:, None] * (axes(noise3(t, 2.6, 50 + 3 * sg)) * 4.0 + UP * noise1(t, 5.6, 60 + sg)[:, None] * 3.0)
        a = a + UP * (felt * np.interp(t - late, t, dd(lump, 0.012)))[:, None]
        d = _spring(a, 2 * np.pi * (hz + 0.40 * noise1(t, 0.35, 62 + sg)), z + 0.08 * noise1(t, 0.5, 65 + sg), dt)
        L = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; d = d / L * 0.17 * np.tanh(L / 0.17)
        tremor = (0.0016 + 0.0016 * np.clip(load, 0, 2.5))[:, None] * fast[:, None] * noise3(t, 7.5, 71 + 3 * sg)
        T = S + axes(q[:, :3] + 0.017 * noise3(t, 0.8, 31 + 3 * sg)) + d + tremor; D1 = nrm(axes(q[:, 4:7]))
        tc = np.array([a_[0] for a_ in PLANTS if a_[1] == sg]); i = np.searchsorted(t, tc); near = np.max([pulse(t, c, 0.16, 0.24) for c in tc], 0)
        tip = np.array([B["tips"][c] for c in tc])
        for j, c in enumerate(tc):                      # at a plant the fist is where the key says
            e = S[i[j]] + (sg * q[i[j], 0]) * rt[i[j]] + q[i[j], 1] * ft[i[j]] + q[i[j], 2] * tu[i[j]] - T[i[j]]
            T = T + 0.8 * e * pulse(t, c, 0.22, 0.20)[:, None]
        for c in tc:                                    # the snow pushes back: the hand is stopped for a moment and trembles, the wrist opens, the body goes on
            u = np.maximum(t - c, 0); push = sm(2.30 * np.exp(-u / 0.10) * np.sin(2 * np.pi * 2.4 * u), 0.010); T = T + axes(push[:, None] * (np.array([.15, -1.0, .40]) * DOES[c][4]))
            T = T + (0.0045 * np.exp(-u / 0.09) * step(0, 0.02, u))[:, None] * noise3(t, 11.0, 81 + 3 * sg)
        hint = rt * (sg * (0.45 + 0.90 * lift))[:, None] - ft * (0.80 - 0.20 * lift)[:, None] + tu * (-0.35 + 0.75 * lift)[:, None]
        hint = hint * (1 - run) + run * (rt * (sg * (0.60 + 0.75 * lift))[:, None] - ft * (0.55 - 0.15 * lift)[:, None] + tu * (-0.80 + 1.15 * lift)[:, None])
        Sh0 = S + rt * (sg * SHOULDER) - spine * 0.02; side0 = nrm(nrm(rt * [1, 1, 0]) * sg - 0.35 * nrm(ft * [1, 1, 0]))
        A = np.zeros(len(tc)); Q = np.zeros((len(tc), 3)); fa = nrm(ft - 0.3 * tu); W = None
        m = (0.632 - 0.052 * step(6.0, 6.6, t) * (1 - step(32.2, 32.9, t)))[:, None]
        firm = np.max([pulse(t, c, 0.16, 0.03) for c in tc], 0); free = np.max([step(c, c + 0.03, t) * (1 - step(c + 0.12, c + 0.26, t)) for c in tc], 0)
        zw = 2 * np.pi * (3.0 + 1.4 * firm - 1.7 * free); zz = np.full(n, 0.55); margin = 0.10 - 0.14 * rest - 0.075 * np.max([step(c - 0.60, c - 0.40, t) * (1 - step(c + 0.3, c + 0.5, t)) for c in tc], 0)
        for it in range(10):
            X = T + UP * sum(a_ * pulse(t, c, 0.25, 0.20) for a_, c in zip(A, tc))[:, None]
            for _ in range(3):                                          # out of the snow, and not folded up against the shoulder
                low = X[:, 2] - surface.surf(X[:, 0], X[:, 1], pillow); X = X + UP * sm(np.clip(0.24 - low, 0, None), 0.05)[:, None]
                X = X + side0 * sm(np.clip(fold - np.linalg.norm(X - Sh0, axis=1), 0, None), 0.05)[:, None]
            u, f = dot(X - S, tu)[:, 0], dot(X - S, ft)[:, 0]           # the shoulder blade follows the arm
            Sh = Sh0 + (tu * (0.040 * step(-0.35, 0.12, u))[:, None] + ft * (0.030 * step(0.15, 0.50, f) - 0.020 * step(0.10, -0.20, f))[:, None])
            r = X - Sh; L = np.linalg.norm(r, axis=1, keepdims=True)                         # an arm that rides is never straight
            X = np.where(L > m - 0.07, Sh + r / L * (m - 0.07 + 0.07 * np.tanh((L - m + 0.07) / 0.07)), X)
            aH = dd(X, 0.012); aH = aH - sm(aH, 0.25); vH = np.gradient(X, dt, axis=0)
            D = nrm(D1 + sum(q_ * pulse(t, c, 0.16, 0.10)[:, None] for q_, c in zip(Q, tc)))
            low = X[:, 2] - surface.surf(X[:, 0], X[:, 1], pillow); side = rt * (0.8 * sg) - tu * (0.7 * step(0.5, 0.9, low))[:, None]
            side = side + (1.6 * nrm(X - B["head"][:, :3, 3]) - side) * up[:, None]                    # a hand that is held up has its pole under the forearm, away from his eyes
            for _ in range(5):
                D = lifted(X, within(D, fa, side), margin, pillow, 1 - near)
            D = nrm(sm(D, 0.015)); p, h = np.empty((n, 3)), np.empty(n)
            _pole(X, vH, aH, D, fa, zw, zz, t, tc, float(pillow[0]), float(pillow[1]), PROFILE, margin - 0.05, p, h)
            W = X - fa * hand.HAND if W is None else W
            for _ in range(5):
                El = ik(Sh, W, UPPER, FORE, hint); fa = nrm(W - El); Z = -_slow(within(p, fa, side, 0.88, 0.08), slip, dt); y = nrm(fa - dot(fa, Z) * Z); x = np.cross(y, Z)
                w = nrm(ft + 0.15 * sg * rt); w = nrm(w - dot(w, Z) * Z)                    # the fist rather looks ahead than along the forearm
                e = np.arctan2(sg * dot(w, x)[:, 0], dot(w, y)[:, 0]); e = sm(0.42 * np.tanh(0.55 * e / 0.42), 0.03)[:, None]
                Y = y * np.cos(e) + x * sg * np.sin(e); Xh = np.cross(Y, Z)
                f_ = np.stack([sg * dot(fa, Xh)[:, 0], dot(fa, Y)[:, 0], dot(fa, Z)[:, 0]], -1); c = hand.wrist(f_)
                W = W + (X + Xh * (sg * c[:, :1]) + Y * c[:, 1:2] + Z * c[:, 2:3] - W) * (1 - 0.6 * anew)          # wrist and elbow lead each other: a folded arm must not leap between two answers
            p = -Z; Q = Q + 0.7 * ((tip - X[i]) / TIP - p[i]); A = A - 0.6 * np.clip(h[i], -0.1, 0.1)
        out[s] = dict(hand=frame(Xh, Y, Z, X), elbow=El, wrist=W, shoulder=Sh)
        if info is not None:
            info[s] = dict(keys=keys, A=A, Q=Q, h=h, f=f_, p=p, d=d, lift=lift, q=np.stack([sg * dot(X - S, rt)[:, 0], f, u], -1), tc=tc, htc=h[i], tip=X[i] + TIP * p[i] - tip, near=near)
    return out
