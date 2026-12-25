"""From the simulated run to a body: camera (eyes), skis, legs, torso, arms and poles as joint frames at 240 Hz.
Writes assets/telemetry.npz (for sound and spray) and assets/rig.npz (for the camera and the gear).

  python -m film.rig        (from src/)

Matrices are 4x4 with columns X, Y, Z, origin in world metres.
  ski_L/R    origin on the ski's base under the boot centre; Y = towards the tip, Z = up out of the top sheet, X = right
  hand_L/R   origin in the middle of the fist; Z = along the pole towards the top of the grip (thumb side),
             Y = where the knuckles point (away from the forearm), X = Y x Z. The pole runs along -Z.
  torso      origin between the shoulder joints; Y = facing, Z = up along the neck, X = right
  pelvis     origin between the hip joints; same axes
  head       origin = the eye/camera; Y = gaze, Z = up, X = right
Points (N, 3): shoulder_*, elbow_*, wrist_*, hip_*, knee_*, ankle_*.
"""
import math
import os
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from shared import config as C, noise as N
from film import arms, drop, ride, surface

HZ = ride.HZ
UP = np.array([0.0, 0.0, 1.0])
POLE = 1.20                 # full length; the fist sits 0.09 below the top
UPPER, FORE, THIGH, SHANK = 0.30, 0.27, 0.44, 0.43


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
    """0 -> 1 at t0 -> 0, smooth."""
    return step(t0 - rise, t0, t) * (1 - step(t0, t0 + fall, t))


def hdir(yaw):
    return np.stack([np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], -1)


def frame(x, y, z, o):
    M = np.zeros((len(o), 4, 4)); M[:, 3, 3] = 1
    M[:, :3, 0], M[:, :3, 1], M[:, :3, 2], M[:, :3, 3] = x, y, z, o
    return M


def noise1(t, freq, seed):
    return np.array([N.n2(float(a) * freq, seed * 1.37, 700 + seed) for a in t])


def ik(a, c, la, lc, hint):
    """Middle joint between a and c with bone lengths la, lc, bending towards hint."""
    d = c - a; L = np.linalg.norm(d, axis=1, keepdims=True)
    L2 = np.clip(L, abs(la - lc) + 1e-3, (la + lc) * 0.999)
    u = d / L
    h = hint - dot(hint, u) * u
    h = nrm(h)
    x = (la * la - lc * lc + L2 * L2) / (2 * L2)
    return a + u * x + h * np.sqrt(np.maximum(la * la - x * x, 0))


def feet(t, x, y, zf, b, Lc, ground, pillow, an, air, depth, ch):
    """Where the skis are and how they point, for a given body axis b."""
    n = len(t)
    fxy = np.stack([x, y], -1) - b[:, :2] * Lc[:, None]
    fz = zf + (surface.surf(fxy[:, 0], fxy[:, 1], pillow) - surface.surf(x, y, pillow)) * ground
    F = np.concatenate([fxy, fz[:, None]], 1)
    dF = np.gradient(sm(F, 0.04), 1 / HZ, axis=0)
    spd_f = np.hypot(dF[:, 0], dF[:, 1])
    tang = np.arctan2(dF[:, 0], np.maximum(dF[:, 1], 1e-3))
    move = step(1.0, 3.0, spd_f) * (1 - step(33.2, 33.6, t))
    skid = np.radians(9.0) * np.tanh(an / 9.0) * step(6.2, 7.2, t) + ride.skid(t)[0]
    ski_yaw = tang * move + skid
    slash = step(ride.T_SLASH + 0.02, ride.T_SLASH + 0.80, t)
    ski_yaw = sm(ski_yaw, 0.05) * (1 - slash) + math.radians(84.0) * slash
    ski_yaw = ski_yaw + np.radians(0.8) * noise1(t, 1.7, 1) * step(6.0, 7.0, t) * (1 - slash)
    h = hdir(ski_yaw)
    e = 0.7
    sf = surface.surf(F[:, 0] + h[:, 0] * e, F[:, 1] + h[:, 1] * e, pillow)
    sb = surface.surf(F[:, 0] - h[:, 0] * e, F[:, 1] - h[:, 1] * e, pillow)
    s0 = surface.surf(F[:, 0], F[:, 1], pillow)
    ga, gb = (sf - s0) / e, (s0 - sb) / e
    sl = np.where(ga < gb - 0.45, gb, 0.5 * (ga + gb))
    tipd = 0.55 * np.clip(depth - 0.20, 0, None)               # the tips plane near the surface and only dive when loaded
    pitch = np.arctan(sl) + np.arcsin(np.clip((depth - tipd - 0.05) / 1.0, 0, 0.30)) * (1 - 0.6 * slash) * (t > 5.6)
    # in the air the tips drop towards the landing
    for i0, i1 in zip(ch[::2], ch[1::2]):
        i1 = min(i1 + int(0.05 * HZ), n - 1); i0 = max(i0 - int(0.02 * HZ), 0)
        u = np.linspace(0, 1, i1 - i0); u = np.clip(u * 1.5, 0, 1)
        pitch[i0:i1] = pitch[i0] + (pitch[i1] - pitch[i0]) * (u * u * (3 - 2 * u))
    pitch = sm(pitch, 0.035)
    s3 = h * np.cos(pitch)[:, None] + UP * np.sin(pitch)[:, None]
    gx = (surface.surf(F[:, 0] + .4, F[:, 1], pillow) - surface.surf(F[:, 0] - .4, F[:, 1], pillow)) / .8
    gy = (surface.surf(F[:, 0], F[:, 1] + .4, pillow) - surface.surf(F[:, 0], F[:, 1] - .4, pillow)) / .8
    nrmS = sm(nrm(np.stack([-gx, -gy, np.ones(n)], -1)), 0.05)
    us = 0.86 * b + 0.14 * nrmS
    us = nrm(us - dot(us, s3) * s3)
    return F, h, s3, us, nrmS, ski_yaw, slash, tang, move


ROLL_OF_TURN = ((.60, .44, .26, .58, .22, .50, .18, .44, .16, .40, .60, 1.0, .38, .20, .52, .16, .42, .24, 1.0, 1.0),       # how far the head tilts along, turn by turn: in the even turns of ride.TURNS
                (.60, .44, .26, .58, .30, 1.10, .60, .12, 1.05, .15, .80, .25, 1.0, .85, .15, .80, .20, .70, .50, 1.0))      # .. and on the line he really takes: now the head stays level, now it goes along      # .. and on the line he really takes: now the head stays level, now it goes along
LANDING_NODS = ((25.172, 4.4, -1.4, 0.120),)          # time, nod (deg), tilt (deg), sink (m)
T_WILD = (13.4, 14.2)           # up to here everything is as it was drawn; from here on the run between the trees
GLANCES = ((8.3, 2.2), (9.2, -1.65), (10.7, -2.75), (11.6, 1.1), (13.0, 2.2), (14.2, -1.65), (15.9, 0), (16.18, -10), (16.72, 6), (18.10, -3), (19.32, 9), (20.42, -8), (21.05, 0), (22.55, 7), (23.2, 0),
           (25.62, 6), (26.72, -8), (28.25, 5), (29.55, -5.5), (30.05, 0), (31.12, -9), (31.9, 3), (32.4, 0))      # s, degrees: he looks at a tree, a gap, the next turn
LEVELS = ((12.9, 0), (14.6, 2.0), (16.75, 3.5), (17.7, -2.0), (19.75, -4), (20.75, 4.0), (22.7, -1.5), (24.3, 0), (26.1, 3), (28.2, -2), (29.3, 1.5), (31.2, 2), (31.8, -3.5), (32.4, 0))    # s, degrees: far down the hill, then right in front of the skis
# What throws the upper body about: time of the peak, tilt to the right, forward (degrees), sinking (m), seconds up, seconds down.
UPPER = ((16.56, -3, -7, .02, .22, .44), (17.60, 9, 2, .02, .26, .46), (19.56, 4, -6, .02, .18, .32), (19.97, -11, 4, .04, .20, .36), (20.60, 7, 1, .01, .17, .40), (22.16, 3, 15, .09, .30, .46),
         (25.60, 11, 5, .03, .27, .46), (26.30, -5, -4, .00, .28, .50), (29.98, 6, 9, .05, .30, .40), (30.54, -7, 17, .06, .10, .36), (30.98, 4, -6, -.01, .22, .44), (31.96, -9, 4, .04, .30, .46))
# How restless it is: a level that is seldom the same for long, and peaks: time, how much, seconds up, seconds down
STIR = ((14.34, 1.1, .12, .35), (16.55, 2.0, .10, .45), (17.44, 1.5, .08, .40), (18.60, 1.3, .07, .30), (19.55, 1.7, .08, .40), (20.70, 1.0, .10, .35), (22.20, 1.6, .10, .40), (23.60, .9, .10, .35), (25.40, 1.6, .06, .60), (27.20, .8, .15, .50),
        (28.35, 1.2, .10, .40), (30.44, 2.6, .05, .50), (31.62, 1.8, .10, .45), (32.20, .8, .10, .40))


def eyes(t, want, first, last, hold, most, seed, lead=0.30, slide=0.22, pace=(0.25, 0.0145)):
    """Where a head really points: it rests while the world slides by, and moves on when what he wants to see has come too far away.
    want: the wished angle (rad) at 240 Hz; hold: how far off it may get before he moves (deg, varied); most: the longest rest (s).
    Between the moves the head only drifts with a share (slide) of the wish. Outside first..last the wish itself is used."""
    rng = np.random.default_rng(seed); n = len(t); W = np.degrees(want); ld = int(lead * HZ); o = W.copy(); i = int(first * HZ); i1 = int(last * HZ)
    y = W[i]; lim = hold * rng.uniform(0.75, 1.3); rest = 0
    while i < i1:
        aim = W[min(i + ld, n - 1)]; rest += 1
        if abs(aim - y) > lim or rest > most * HZ:
            to = W[min(i + ld + int(0.16 * HZ), n - 1)] + rng.normal(0, 0.7); d = to - y; T = float(np.clip(pace[0] + pace[1] * abs(d), 0.24, 0.62)) * rng.uniform(0.90, 1.14); k = int(T * HZ)
            u = (np.arange(k) + 1) / k; u = u ** 0.88; m = u ** 3 * (10 - 15 * u + 6 * u * u); e = min(k, n - i); o[i:i + e] = y + d * m[:e]; y += d; i += e; rest = 0; lim = hold * rng.uniform(0.65, 1.35)
        else:
            y += slide * (W[min(i + 1, n - 1)] - W[i]); o[i] = y; i += 1
    mix = step(first, first + 0.35, t) * (1 - step(last - 0.35, last, t))
    return np.radians(W + (sm(o, 0.030) - W) * mix)


def give(t, load):
    """How much the upper body sinks when a turn presses and rises when it lets go (m): legs like a damped spring, a little late."""
    a = -0.048 * (np.clip(load, 0, 2.4) - 1.0) * step(5.9, 6.7, t) * (1 - step(32.2, 33.0, t)); w = 2 * np.pi * 1.75; z = 0.45; o = np.zeros(len(t)); x_ = v_ = 0.0
    for i in range(len(t)):
        v_ += (w * w * (a[i] - x_) - 2 * z * w * v_) / HZ; x_ += v_ / HZ; o[i] = x_
    return o + 0.010 * noise1(t, 1.6, 45) * step(6.0, 7.0, t) * (1 - step(32.2, 33.0, t))


def turns(t, before, now, mid=False):
    """A value for every turn, or for every edge change: up to T_WILD on the clock of the even turns, afterwards on that of the line he really takes."""
    o = []
    for E, v in ((ride.TURNS, before), (ride.EDGES, now)):
        T = np.array([a for a, _ in E]); T = np.append(0.5 * (T[1:] + T[:-1]), T[-1]) if mid else T; o.append(PchipInterpolator(T, v, extrapolate=False)(np.clip(t, T[0], T[-1])))
    w = step(*T_WILD, t); return o[0] * (1 - w) + o[1] * w


def WIDE_OF_TURN(t):
    """How much of the way towards the next turn he turns his head: the rest he does with his eyes. Never alike in two turns."""
    return turns(t, (.62, .60, .66, .52, .64, .50, .60, .52, .62, .54, .66, .80, .62, .54, .66, .52, .62, .56, .80, .86), (.62, .60, .66, .52, .64, .75, .60, .85, .70, .60, .66, .80, .80, .62, .74, .58, .70, .72, .80, .86))


def thrown(t):
    """The upper body in what happens to him (UPPER): tilt to the right (rad), forward (rad), sinking (m)."""
    h = [ride.hump(t, c, up, down) for c, _, _, _, up, down in UPPER]; return tuple(k * sum(u[j] * a for u, a in zip(UPPER, h)) for j, k in ((1, math.radians(1.0)), (2, math.radians(1.0)), (3, 1.0)))


def stir(t):
    """1 up to T_WILD, then now a third of that, now three times as much."""
    w = step(*T_WILD, t) * (1 - step(32.4, 33.0, t)); q = 0.50 * np.exp(0.75 * noise1(t, 0.55, 51) + 0.45 * noise1(t, 1.3, 52)) + sum(a * ride.hump(t, c, up, down) for c, a, up, down in STIR); return 1 - w + w * q


def lookout(t, x, y, pillow, yaw, pit, roll, lean, shake, E, air):
    """The camera on his helmet: the calm head that the arms were choreographed against, plus what makes a head alive. He keeps it more upright
    than the body and not alike in any two turns, his eyes go ahead of the turn and jump from thing to thing, bumps that one can see are felt,
    and when he looks back the head goes first and the body after it."""
    ride_ = step(5.9, 6.9, t) * (1 - step(32.4, 33.3, t)); hz = HZ
    # tilt: less than before, and early, because the body topples into the turn before the neck has made up for it
    tilt = sm(0.25 * lean, 0.07); rate = np.gradient(sm(lean, 0.06), 1 / hz)
    d_roll = eyes(t, tilt * turns(t, *ROLL_OF_TURN, mid=True) + 0.011 * rate, 6.2, 32.6, 2.1, 0.9, 73, lead=0.06, slide=0.20, pace=(0.24, 0.03)) - tilt          # the neck too rests and then gives way
    # eyes: ahead of the turn, and in small jumps
    d_yaw = np.zeros(len(t)); last = 0.0
    for a, v in GLANCES:
        d_yaw = d_yaw + math.radians(v - last) * step(a - 0.13, a + 0.13, t); last = v
    d_yaw = sm(d_yaw, 0.035); far = 0.0; last = 0.0
    for a, v in LEVELS:
        far = far + math.radians(v - last) * step(a - 0.17, a + 0.17, t); last = v
    # the neck keeps the head about upright when the body is thrown to one side, and gives a little late when it is thrown forward
    side, fwd, _ = thrown(t); late = lambda a, d: np.interp(t - d, t, a)          # noqa: E731
    # bumps under the skis: legs take most of it, the rest reaches the head a moment later
    from scipy.ndimage import maximum_filter1d
    h = surface.surf(x, y, pillow); b = sm(h, 0.055) - sm(h, 0.26); b = b * (1 - sm(maximum_filter1d(air, int(0.62 * hz)), 0.06)); b = np.interp(t - 0.06, t, b)
    lift = 0.050 * np.tanh(1.35 * b / 0.050) * step(3, 9, np.hypot(np.gradient(x, 1 / hz), np.gradient(y, 1 / hz)))
    rough = sm(np.abs(np.gradient(b, 1 / hz)), 0.12); rough = np.clip(rough / 0.10, 0.25, 2.2); d_pit = -sm(np.gradient(lift, 1 / hz), 0.03) * 0.055 + np.radians(0.30) * shake * rough * noise1(t, 2.6, 41)
    d_roll = d_roll + np.radians(0.40) * shake * rough * noise1(t, 2.9, 42)
    d_pit = d_pit + sm(far, 0.04) - 0.42 * late(fwd, 0.05); d_roll = d_roll + 0.55 * late(side, 0.04)
    yaw = yaw + d_yaw * ride_; pit = pit + d_pit * ride_; roll = roll + d_roll * ride_; E = E + UP * (lift * ride_)[:, None]
    # the landings: the head nods as the legs take the blow, sinks a little into the shoulders, and swings back once
    for t0, nod, side, sink in LANDING_NODS:
        u = np.maximum(t - t0, 0.0); n = 2.01 * np.exp(-u / 0.24) * np.sin(2 * np.pi * 1.25 * u); q = u / 0.17 * np.exp(1 - u / 0.17) * (u < 2.5)
        pit = pit - math.radians(nod) * sm(n, 0.012); roll = roll + math.radians(side) * sm(n, 0.012); E = E - UP * (sink * sm(q, 0.012))[:, None]
    # the first landing has a course of its own; and on the way to the edge and in the air the head is never quite still
    k = drop.BLOW; q = [sm(PchipInterpolator(k[:, 0], k[:, j])(np.clip(t, k[0, 0], k[-1, 0])), 0.014) for j in (1, 2, 3)]
    pit = pit - np.radians(q[0]); roll = roll + np.radians(q[1]); E = E - UP * q[2][:, None]
    glide = step(2.50, 2.95, t) * (1 - step(4.42, 4.60, t)); fall = step(4.58, 4.86, t) * (1 - step(5.52, 5.67, t)); after = step(5.72, 5.95, t) * (1 - step(6.35, 7.05, t))
    pit = pit + np.radians(glide * (0.95 * noise1(t, 1.5, 101) + 0.60 * noise1(t, 3.3, 102)) + fall * 0.9 * noise1(t, 1.9, 103) + after * (1.1 * noise1(t, 2.7, 104) + 0.8 * noise1(t, 5.2, 105)))
    yaw = yaw + np.radians(glide * (1.00 * noise1(t, 1.2, 111) + 0.50 * noise1(t, 2.9, 112)) + fall * 1.5 * noise1(t, 1.6, 113) + after * (1.2 * noise1(t, 2.4, 114) + 0.6 * noise1(t, 4.9, 115)))
    roll = roll + np.radians(glide * (1.30 * noise1(t, 1.1, 121) + 0.55 * noise1(t, 2.6, 122)) + fall * 2.6 * np.sin(2 * np.pi * 0.95 * (t - 4.62)) + after * (1.4 * noise1(t, 2.2, 124) + 0.7 * noise1(t, 4.6, 125)))
    E = E + UP * ((glide * 0.012 * noise1(t, 2.2, 131) + after * 0.022 * noise1(t, 3.0, 132)))[:, None]
    # the look back at his track: two moves and a small correction instead of one even pan
    A = np.array([35.0, 35.7, 35.90, 36.12, 36.34, 36.54, 36.70, 36.92, 37.16, 37.45, 37.76, 38.0, 38.2, 38.5, 39.2, 41.0])
    B = np.array([54.0, 56.8, 62.0, 86.0, 115.0, 130.5, 134.0, 131.6, 132.4, 142.0, 161.5, 169.6, 170.8, 167.4, 166.6, 168.0])
    Et = np.array([32.6, 33.3, 34.0, 34.8, 35.7, 36.7, 37.5, 38.3, 41.0]); Ey = np.array([15, 24, 44, 52, 57, 112, 156, 166, 168.0])
    u = np.clip(t, 35.0, 41.0); d = np.radians(PchipInterpolator(A, B)(u) - PchipInterpolator(Et, Ey)(u)) * step(35.2, 35.7, t) * (1 - step(38.6, 39.05, t))
    d = sm(d, 0.05); v = np.gradient(sm(yaw + d, 0.04), 1 / hz) * step(35.4, 35.9, t) * (1 - step(38.6, 39.05, t))
    yaw = yaw + d; roll = roll + 0.028 * v; pit = pit - 0.022 * np.abs(v)
    gz = np.stack([np.sin(yaw) * np.cos(pit), np.cos(yaw) * np.cos(pit), np.sin(pit)], -1)
    rh = np.stack([np.cos(yaw), -np.sin(yaw), np.zeros(len(t))], -1); uh = np.cross(rh, gz); c, s_ = np.cos(roll)[:, None], np.sin(roll)[:, None]
    return frame(rh * c - uh * s_, gz, rh * s_ + uh * c, E)


def solve():
    pillow = surface.PILLOW.copy()
    for _ in range(8):
        t, psi, dpsi, o = ride.simulate(pillow, even=True)
        i = np.searchsorted(t, ride.T_LIP2)
        pillow = np.array([o[i, 0], o[i, 1]])
    t, psi, dpsi, o = ride.simulate(pillow); n = len(t)
    x, y, zf, zc, speed, depth, air, grade, an, load, zs, v = o.T
    Lc = zc - zf
    cxy = np.stack([x, y], -1)

    # --- balance -------------------------------------------------------------------------------------
    com = np.stack([sm(x, 0.05), sm(y, 0.05), sm(zc, 0.05)], -1)
    acc = np.gradient(np.gradient(com, 1 / HZ, axis=0), 1 / HZ, axis=0)
    w = 1.0 - (sm(air, 0.03) > 0.02)
    acc = acc + sm(ride.caught(t), 0.07)[:, None] * hdir(psi)            # nobody is prepared for a ski that is caught: the body goes on
    sup = acc + np.array([0, 0, 9.81])
    k = np.flatnonzero(w > 0)
    for j in range(3):                  # airborne there is nothing to balance against: carry the lean across
        sup[:, j] = np.interp(np.arange(n), k, sup[k, j])
    sup[:, 2] = np.clip(sup[:, 2], 6.0, 22.0)
    b = nrm(sm(nrm(sup), 0.075))

    # --- feet and skis -------------------------------------------------------------------------------
    from scipy.ndimage import maximum_filter1d
    near = maximum_filter1d(air, int(0.5 * HZ), origin=0)      # a quarter second before take-off the line is already free
    ground = 1.0 - sm(near, 0.05)
    ch = np.flatnonzero(np.diff(air) != 0) + 1
    for it in range(3):
        F, h, s3, us, nrmS, ski_yaw, slash, tang, move = feet(t, x, y, zf, b, Lc, ground, pillow, an, air, depth, ch)
        # the boot limits how far the body can hang behind (or over) the skis
        fwd = dot(b, s3); upc = dot(b, us); lat = b - fwd * s3 - upc * us
        ang = np.arctan2(fwd, upc)
        lim = np.clip(ang, math.radians(-23.0), math.radians(20.0))
        ang = sm(ang * 0 + lim, 0.05)
        rr = np.sqrt(fwd ** 2 + upc ** 2)
        b = nrm(lat + s3 * np.sin(ang) * rr + us * np.cos(ang) * rr)
    rs = np.cross(s3, us)
    side_lean = dot(b, rs)[:, 0]
    st = 0.235 + 0.02 * noise1(t, 0.8, 2) + 0.05 * step(33.0, 33.8, t)
    lead = 0.07 * np.tanh(side_lean / 0.3)      # the inside ski runs ahead
    wob = 0.010 * noise1(t, 2.3, 3) * step(6, 7, t)
    skis, ank = {}, {}
    for s, sg in (("L", -1.0), ("R", 1.0)):
        yw = np.radians(0.9) * noise1(t, 1.9, 4 + int(sg)) * step(6, 7, t); hook = sum(ride.hump(t, c + .03, .07, .30) for c, *_ in ride.CATCH) * (sg > 0); yw = yw + np.radians(11.0) * hook
        c_, s_ = np.cos(yw)[:, None], np.sin(yw)[:, None]
        s3b = s3 * c_ + rs * s_; rsb = rs * c_ - s3 * s_; usb = us
        hang = [np.sin(np.pi * np.clip((t - a_) / (b_ - a_), 0, 1)) ** 2 for a_, b_ in zip(t[ch[0::2]], t[ch[1::2]])]; fl = sum(hang); u_ = 2 * np.pi * (t - t[ch[0]])
        tw = np.radians(-2.9 if sg < 0 else 1.6) * fl + np.radians(3.0) * hang[0] * np.sin(1.25 * u_ + (0.6 if sg < 0 else 2.9))          # free in the air, no two skis hang alike,
        tp = np.radians(3.6 if sg < 0 else -1.6) * fl + np.radians(4.2) * hang[0] * np.sin(1.10 * u_ + (2.2 if sg < 0 else 0.3))         # and in the long drop the feet keep searching for balance
        s3b, rsb = s3b * np.cos(tw)[:, None] + rsb * np.sin(tw)[:, None], rsb * np.cos(tw)[:, None] - s3b * np.sin(tw)[:, None]
        s3b, usb = s3b * np.cos(tp)[:, None] + usb * np.sin(tp)[:, None], usb * np.cos(tp)[:, None] - s3b * np.sin(tp)[:, None]
        org = F + rs * (sg * 0.5 * st)[:, None] + s3 * (sg * lead)[:, None] + us * (sg * (wob - 0.017 * fl) + 0.024 * hang[0] * np.sin(1.15 * u_ + (1.0 if sg < 0 else 3.4)))[:, None] + s3 * (sg * (0.030 * fl + 0.028 * hang[0] * np.sin(0.80 * u_ - 0.4)))[:, None] + (rs * 0.055 - s3 * 0.10) * hook[:, None]
        skis[s] = frame(rsb, s3b, usb, org)
        ank[s] = org + usb * 0.155 - s3b * 0.02

    # --- gaze ------------------------------------------------------------------------------------------
    gx_, gy_ = ride.RUN["o"][:, 0], ride.RUN["o"][:, 1]        # planned on the run itself, so that nothing in the drop can change what he does later
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(gx_), np.diff(gy_)))])
    ahead = 15.0 + (10.0 - 15.0) * step(100, 130, gy_)
    q = np.interp(arc + ahead, arc + np.arange(n) * 1e-7, np.arange(n))
    qx, qy = np.interp(q, np.arange(n), gx_), np.interp(q, np.arange(n), gy_)
    yaw_r = sm(np.arctan2(qx - gx_, np.maximum(qy - gy_, 2.0)), 0.17) * WIDE_OF_TURN(t)
    yaw_r = eyes(t, yaw_r, 6.2, 32.6, 8.5, 1.1, 71, lead=0.38, slide=0.10, pace=(0.32, 0.016))
    slope_deg = np.degrees(np.arctan(-sm((surface.plain(gx_, gy_ + 4, pillow) - surface.plain(gx_, gy_ - 1, pillow)) / 5.0, 0.35)))
    pitch_r = -(0.60 * slope_deg + 19.5)          # low enough to keep the ski tips in the picture, as on a real helmet camera
    land = np.array([t[i] for i in ch[1::2]]); seen = np.array([5.70, land[-1]])
    for tl, amp in zip(seen, (9.0, 4.5)):
        pitch_r -= amp * pulse(t, tl + 0.14, 0.18, 0.50)
    far = (2.6 * noise1(t, 0.62, 11) + 1.9 * noise1(t, 1.05, 14)) * step(6.4, 7.2, t) * (1 - step(31.8, 32.6, t))          # he looks further down the hill, then closer again
    pitch_r = np.degrees(eyes(t, np.radians(pitch_r + far), 6.4, 32.6, 3.4, 1.4, 72, lead=0.12, slide=0.15, pace=(0.26, 0.02))) - 0.7 * (sm(np.where(t < 6.3, ride.RUN["o"][:, 9], load), 0.05) - 1.0)
    Kt, Ky, Kp = drop.GAZE
    Et = np.array([32.6, 33.3, 34.0, 34.8, 35.7, 36.7, 37.5, 38.3, 41.0])
    Ey = np.array([15, 24, 44, 52, 57, 112, 156, 166, 168.0])
    Ep = np.array([-34, -33, -26, -14, -10, -1, 5, 7, 8.0])
    wr = step(5.7, 6.7, t) * (1 - step(32.7, 33.5, t))
    first = t < 20
    ys = np.where(first, PchipInterpolator(Kt, Ky)(np.clip(t, -1, 6.5)), PchipInterpolator(Et, Ey)(np.clip(t, 32.6, 41)))
    ps = np.where(first, PchipInterpolator(Kt, Kp)(np.clip(t, -1, 6.5)), PchipInterpolator(Et, Ep)(np.clip(t, 32.6, 41)))
    slow = 1 - step(3.0, 4.2, t) + step(34, 35, t)
    ys = ys + slow * 0.9 * noise1(t, 0.35, 12); ps = ps + slow * 0.6 * noise1(t, 0.45, 13)
    yaw = sm(np.radians(ys), 0.10) * (1 - wr) + sm(yaw_r, 0.035) * wr
    pit = sm(np.radians(ps), 0.09) * (1 - wr) + sm(np.radians(pitch_r), 0.045) * wr

    # --- pelvis and torso ------------------------------------------------------------------------------
    stand = 1 - step(ride.T_GO - 0.1, ride.T_GO + 1.1, t) + 0.75 * step(34.3, 35.2, t)
    dyaw = np.clip(yaw - ski_yaw, -math.radians(95), math.radians(95))
    pel_yaw = ski_yaw + 0.30 * dyaw
    tor_yaw = ski_yaw + 0.62 * dyaw
    fp = hdir(pel_yaw); ft0 = hdir(tor_yaw)
    L = Lc + 0.02 * stand
    P = F + b * (L - 0.02)[:, None] - fp * (0.07 + 0.22 * np.clip(0.97 - L, 0, 0.4))[:, None]
    lat = np.cross(fp, UP) * 0.095
    P = P + UP * (give(t, load) - thrown(t)[2])[:, None]
    ex = np.maximum(np.linalg.norm(P - lat - ank["L"], axis=1), np.linalg.norm(P + lat - ank["R"], axis=1)) - 0.855
    P = P - b * sm(np.clip(ex, 0, None) * 1.25, 0.03)[:, None]     # legs cannot stretch
    tu = nrm(0.60 * b + 0.40 * UP)
    phi = np.radians(36.0 + 55.0 * (0.90 - L) - 17.0 * stand)
    side, fwd, sink = thrown(t); phi = sm(phi, 0.05) + fwd
    ft = nrm(ft0 - dot(ft0, tu) * tu)
    spine = nrm(tu * np.cos(phi)[:, None] + ft * np.sin(phi)[:, None]); spine = nrm(spine * np.cos(side)[:, None] + np.cross(ft, tu) * np.sin(side)[:, None])
    fsp = nrm(ft - dot(ft, spine) * spine)
    rt = np.cross(ft, tu)
    S = P + spine * 0.50
    gz = np.stack([np.sin(yaw) * np.cos(pit), np.cos(yaw) * np.cos(pit), np.sin(pit)], -1)
    E = S + nrm(spine + tu) * 0.13 + UP * 0.10 + hdir(yaw) * 0.09
    breath_f = 0.36                                     # breaths per second when standing
    br = np.sin(2 * np.pi * breath_f * t) * (0.8 * (1 - step(ride.T_GO - 0.4, ride.T_GO + 0.4, t)) + 1.5 * step(34.5, 35.5, t))
    E = np.stack([sm(E[:, 0], 0.035), sm(E[:, 1], 0.035), sm(E[:, 2], 0.045)], -1)
    E[:, 2] += 0.0035 * br

    # --- head roll and shake -----------------------------------------------------------------------------
    rg = np.stack([np.cos(yaw), -np.sin(yaw), np.zeros(n)], -1)
    lean = np.arcsin(np.clip(np.sum(b * rg, 1), -0.95, 0.95))
    roll = sm(0.25 * lean, 0.07)
    q_ = step(2, 9, v) * (1 - air)
    wild = stir(t); amp = np.radians(0.13) * q_ * (0.6 + 0.5 * np.clip(load, 0, 2.5)) * wild + np.radians(0.02)
    pit = pit + amp * (noise1(t, 9.0, 21) + 0.6 * noise1(t, 17.0, 22)) + np.radians(0.10) * br
    yaw = yaw + 0.7 * amp * (noise1(t, 7.0, 23) + 0.5 * noise1(t, 15.0, 24))
    roll = roll + 0.8 * amp * noise1(t, 8.0, 25)
    for tl, am in zip(land, (0.8, 0.5)):                # a landing rattles the head for a moment
        d = np.clip(t - tl, 0, None)
        ring = np.exp(-d * 9.0) * np.sin(2 * np.pi * 7.5 * d) * (t >= tl)
        pit = pit - np.radians(am) * ring; roll = roll + np.radians(0.6 * am) * ring
        E[:, 2] -= 0.012 * ring
    from numpy import cos, sin
    gz = np.stack([sin(yaw) * cos(pit), cos(yaw) * cos(pit), sin(pit)], -1)
    rh = np.stack([cos(yaw), -sin(yaw), np.zeros(n)], -1); uh = np.cross(rh, gz)
    r2 = rh * cos(roll)[:, None] - uh * sin(roll)[:, None]; u2 = rh * sin(roll)[:, None] + uh * cos(roll)[:, None]
    head = frame(r2, gz, u2, E)

    # Nods and sways of one to five a second: the neck gives a little with every lump under the skis. Measured on real helmet films
    #, missing in a camera that only follows the line. The arms are choreographed against the calm view above.
    a2 = q_ * (0.55 + 0.45 * np.clip(load, 0, 2.2)) * wild
    pit = pit + np.radians(a2 * (0.46 * noise1(t, 1.9, 31) + 0.36 * noise1(t, 3.9, 32)))
    yaw = yaw + np.radians(a2 * (0.54 * noise1(t, 1.7, 33) + 0.38 * noise1(t, 3.5, 34)))
    roll = roll + np.radians(a2 * (0.42 * noise1(t, 2.0, 35) + 0.30 * noise1(t, 4.1, 36)))
    gz = np.stack([sin(yaw) * cos(pit), cos(yaw) * cos(pit), sin(pit)], -1)
    rh = np.stack([cos(yaw), -sin(yaw), np.zeros(n)], -1); uh = np.cross(rh, gz)
    cam = lookout(t, x, y, pillow, yaw, pit, roll, lean, a2, E, air)

    # --- arms and poles ----------------------------------------------------------------------------------
    plants = [(tc - 0.05, sg) for tc, sg, _, _ in arms.PLANTS]         # when a tip meets the snow: for the sound and the puff of snow
    out = arms.solve(t, dict(S=S, spine=spine, rt=rt, ft=ft, tu=tu, head=head, F=F, heading=psi, v=speed, load=load, pillow=pillow))
    for s, sg in (("L", -1.0), ("R", 1.0)):
        hipj = P + np.cross(fp, UP) * (sg * 0.095)
        khint = nrm(skis[s][:, :3, 1] * 0.9 + fp * 0.4)
        out[s]["hip"] = hipj; out[s]["ankle"] = ank[s]
        out[s]["knee"] = ik(hipj, ank[s], THIGH, SHANK, khint)

    rig = dict(t=t, head=cam, torso=frame(nrm(np.cross(fsp, spine)), fsp, spine, S),
               pelvis=frame(np.cross(nrm(fp - dot(fp, tu) * tu), tu), nrm(fp - dot(fp, tu) * tu), tu, P),
               ski_L=skis["L"], ski_R=skis["R"])
    for s in "LR":
        rig["hand_" + s] = out[s].pop("hand")
        for k_, a_ in out[s].items():
            rig[k_ + "_" + s] = a_
    trv = hdir(np.where(move > 0.5, tang, 0.0) * move); rtv = np.stack([trv[:, 1], -trv[:, 0], np.zeros(n)], -1)
    lean_t = np.arcsin(np.clip(np.sum(b * rtv, 1), -1, 1))
    rig["flex"] = sm(np.clip(load, 0, 3.0), 0.04) * (1 - air)       # how hard the skis are bent
    rig["leg"] = L
    lands = [(float(t[i]), float(np.hypot(o[i - 3, 4], 0))) for i in ch[1::2]]
    tele = dict(t=t, com=np.stack([x, y, zc], -1), feet=F, vel=np.gradient(com, 1 / HZ, axis=0), speed=np.where(t < ride.T_GO, 0, speed),
                heading=psi, ski_yaw=ski_yaw, slope_deg=slope_deg, a_lat=an, load=load, depth=depth, air=air,
                lean=lean_t, body_axis=b, gaze_yaw=yaw, gaze_pitch=pit, gaze_roll=roll, slash=slash * (v > 0.2),
                pillow=pillow, plants=np.array(plants), landings=np.array(lands), takeoffs=np.array([t[i] for i in ch[0::2]]),
                edge_changes=np.array(ride.EDGES), throws=np.array(ride.THROWS), brake=np.sign(ride.skid(t)[0]) * ride.skid(t)[1], caught=ride.caught(t), t_push=ride.T_GO, t_slash=ride.T_SLASH, breath_hz=breath_f)
    return rig, tele


if __name__ == "__main__":
    rig, tele = solve()
    os.makedirs(C.ASSETS, exist_ok=True)
    np.savez_compressed(os.path.join(C.ASSETS, "rig.npz"), **{k: np.asarray(v, np.float64 if k == "t" else np.float32) for k, v in rig.items()})
    np.savez_compressed(os.path.join(C.ASSETS, "telemetry.npz"), **{k: np.asarray(v) for k, v in tele.items()})
    t = rig["t"]
    E = rig["head"][:, :3, 3]; F = tele["feet"]
    np.set_printoptions(precision=2, suppress=True, linewidth=170)
    print("pillow", tele["pillow"], "plants", len(tele["plants"]), "landings", tele["landings"].tolist())
    v = np.linalg.norm(np.gradient(E, 1 / HZ, axis=0), axis=1); a = np.linalg.norm(np.gradient(np.gradient(E, 1 / HZ, axis=0), 1 / HZ, axis=0), axis=1)
    print("eye above ski: min %.2f max %.2f; head accel max %.1f" % ((E - F)[:, 2].min(), (E - F)[:, 2].max(), a.max()))
    for s in np.arange(0, 40.01, 1.0):
        i = min(np.searchsorted(t, s), len(t) - 1)
        g = lambda k: np.degrees(tele[k][i])
        print("%5.1f eye %7.2f %7.2f %7.2f  yaw %6.1f pit %6.1f roll %5.1f | skiyaw %6.1f lean %5.1f load %4.2f depth %5.2f" % (t[i], *E[i], g("gaze_yaw"), g("gaze_pitch"), g("gaze_roll"), g("ski_yaw"), g("lean"), tele["load"][i], tele["depth"][i]))
