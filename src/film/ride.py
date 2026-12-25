"""The run itself: a skier as a physical body. A turn plan (when to change edge, how far across the hill) steers a
point mass that is accelerated by gravity and slowed by snow and air; a two-mass leg/snow model gives immersion,
flex, airtime and landings; balance gives the lean. Output: assets/telemetry.npz at 240 Hz.

  python -m film.ride        (from src/)
"""
import math
import os
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
from shared import config as C, noise as N
from shared.slope import PROFILE
from film.surface import surf_at, face_at, _lumps, crest_x, surf, EDGE, STAND

HZ = 240
DUR = 40.0
G = 9.81
M_C, M_F = 78.0, 12.0

T_PUSH = 3.45                   # the run after the landing was simulated from a flat ridge with two pole pushes; that part is no longer seen
T_GO = 2.50                     # he lets go of the poles on the nose and begins to slide
T_JOIN = (5.92, 6.55)           # after the landing the drop goes over into the run
# Edge changes: (time, heading in degrees at that moment; + = to the skier's right). Between two edge changes the
# skis swing through the fall line.
TURNS = [
    (6.30, 0.0), (7.70, -27.0), (10.10, 34.0), (12.60, -35.0), (14.95, 32.0), (16.90, -27.0),
    (18.35, 25.0), (19.70, -26.0), (21.00, 25.0), (22.15, -21.0), (23.25, 17.0), (24.20, -3.0),
    (25.25, 0.0), (26.45, -25.0), (27.75, 27.0), (29.00, -25.0), (30.20, 25.0), (31.45, -27.0), (32.70, 22.0),
    (34.20, -8.0),
]
T_SLASH = 32.85                 # skis start to swing across the hill for the final slash
T_LIP2 = 24.60                  # the moment the pillow's lip is reached

# The even turns above are what he had in mind. Among the trees it goes otherwise: from T_NEW on he follows LINE, metres down the hill (y) and across (x);
# None = on the line of the even turns, and so is everything between the two stretches (the gate, the drop) and after them (the stop).
# 112-130: he starts to the left, sees the trunk he is heading for, breaks off and goes past it on the other side. 143-157: braked down, then quickly left and
# right between four trees. 158-175: straight down through the gate. 196-222: out into the open and hard back across the hill. 240-250: late round the last trunk.
T_NEW = 14.0
LINE = (((111.8, None), (113.5, None), (120.0, 1.15), (124.5, .50), (130.0, .72), (135.5, 1.35), (143.0, .45), (149.6, -.80), (155.6, .98), (160.0, .42), (169.1, -1.27), (174.8, -2.10), (178.5, -1.35), (182.0, None), (184.0, None)),
        ((194.8, None), (196.6, None), (201.0, .40), (205.0, 2.00), (208.6, 2.80), (211.8, 2.25), (214.8, .20), (217.0, -1.95), (219.2, -3.75), (221.8, -4.85), (224.8, -4.95), (228.0, -4.48), (231.5, -3.70), (234.8, -2.75), (239.3, -1.55), (243.2, -1.80), (246.3, -3.70), (248.7, -4.70), (251.4, -4.12), (253.8, None), (255.0, None)))
NUDGES = ((118.6, .035, 1.3), (127.2, -.040, 1.5), (134.0, .030, 1.1), (140.4, -.035, 1.5), (161.4, .035, 1.2), (164.9, -.030, 1.0), (172.0, .025, 1.1), (203.0, -.035, 1.3), (219.4, .030, 1.2), (226.6, -.040, 1.4), (232.9, .035, 1.1), (236.9, -.030, 1.2))
# small deflections of the skis: y, metres across, over how many metres
# He brakes: time of the peak, how far the skis are turned across his way (degrees, + = to the right), seconds up, seconds down, how hard (m/s2)
SKIDS = ((16.52, -33.0, .20, .46, 6.5), (17.42, 21.0, .18, .40, 3.6), (19.52, -27.0, .17, .40, 5.0), (28.30, -17.0, .22, .46, 1.8), (31.72, -31.0, .15, .40, 1.6))
CATCH = ((30.42, 8.0, .05, .09),)                # a ski is caught by the snow: time, how hard (m/s2), seconds up, seconds down
# Where one turn really goes over into the next, on the line above: time, heading. One for each of TURNS
EDGES = ((6.30, 0.0), (7.70, -27.0), (10.10, 34.0), (12.60, -35.0), (14.95, 32.0), (16.48, -15.0), (17.90, 7.5), (19.25, -14.0), (20.25, 19.0), (21.30, -11.0), (22.40, -12.0), (23.40, 18.0), (24.20, -2.5),
         (25.30, 0.0), (26.25, 22.0), (27.85, -45.0), (30.45, 17.0), (31.75, -34.0), (32.70, 24.0), (34.20, -8.0))
# Between these moments the skis throw snow, each time in its own way (spray/sim.py, TURNS): the turns, and the brakes and the caught ski by themselves
THROWS = (6.30, 7.70, 10.10, 12.60, 14.95, 16.28, 17.20, 17.88, 19.25, 20.25, 21.15, 22.40, 23.40, 24.20, 25.25, 26.25, 27.88, 29.55, 30.36, 30.62, 31.63, 32.70, 34.20)
EASE = ((17.6, 20.6),), ((20.6, 23.9),), ((25.8, 29.2), (28.4, 32.6)), ((32.9, 34.4),)      # here the snow is a little faster or slower, just so much that he is at the drop and at the stop on time


def heading(t):
    """Travel direction (radians from +Y towards +X) and its rate."""
    T = np.array([a for a, _ in TURNS]); A = np.radians([b for _, b in TURNS])
    psi = np.full_like(t, 0.0)
    for i in range(len(T) - 1):
        m = (t >= T[i]) & (t < T[i + 1])
        u = (t[m] - T[i]) / (T[i + 1] - T[i])
        u = u + 0.055 * np.sin(2 * np.pi * u) * -1.0        # the turn tightens a little after the fall line
        psi[m] = A[i] + (A[i + 1] - A[i]) * 0.5 * (1 - np.cos(np.pi * u))
    psi[t >= T[-1]] = A[-1]
    psi[t < T[0]] = A[0]
    return gaussian_filter1d(psi, 0.05 * HZ * 4, mode="nearest")


def hump(t, c, up, down):
    """0 -> 1 at c -> 0, starting and ending softly."""
    a = np.clip((t - c + up) / up, 0, 1); b = np.clip((t - c) / down, 0, 1); return a * a * a * (10 - 15 * a + 6 * a * a) * (1 - b * b * b * (10 - 15 * b + 6 * b * b))


def skid(t):
    """How far the skis are turned across his way when he brakes (rad), and what it costs (m/s2)."""
    a, b = np.zeros(len(t)), np.zeros(len(t))
    for c, deg, up, down, hard in SKIDS:
        h = hump(t, c, up, down); a += np.radians(deg) * h; b += hard * hump(t, c + .03, up, down)
    return a, b


def caught(t):
    return sum((hard * hump(t, c, up, down) for c, hard, up, down in CATCH), np.zeros(len(t)))


@njit(cache=True, fastmath=True)
def plain(x, y, px, py, tab):
    return face_at(x, y, y, px, py, tab) + _lumps(x, y)


@njit(cache=True, fastmath=True)
def _sim(n, dt, psi, dpsi, px, py, tab, t_push, t_slash, out, push, t_new, way):
    """way: heading and its change per metre, every 2 cm down the hill from y = 40; used from t_new on (psi and dpsi are filled in)."""
    x, y = 0.0, -2.35
    e = 0.05
    z_s = face_at(x, y, y, px, py, tab) + _lumps(x, y)
    v = 0.0
    d0 = 0.10
    zf = z_s - d0; vf = 0.0
    zc = zf + 0.86; vc = 0.0
    air = False
    vx = 0.0; vy = 0.0
    zs_prev = z_s
    for i in range(n):
        t = i * dt
        if t >= t_new:
            q = (y - 40.0) / 0.02; j = min(max(int(q), 0), len(way) - 2); q -= j
            psi[i] = way[j, 0] * (1 - q) + way[j + 1, 0] * q; dpsi[i] = (way[j, 1] * (1 - q) + way[j + 1, 1] * q) * vy
        s, c = math.sin(psi[i]), math.cos(psi[i])
        # terrain along the direction of travel, averaged over the ski length
        hA = plain(x + 0.75 * s, y + 0.75 * c, px, py, tab)
        hB = plain(x - 0.75 * s, y - 0.75 * c, px, py, tab)
        h0 = plain(x, y, px, py, tab)
        gf = (hA - h0) / 0.75; gb = (h0 - hB) / 0.75
        grade = gb if gf < gb - 0.45 else 0.5 * (gf + gb)       # skis bridge a lip instead of tipping over it
        z_s = h0
        cb = 1.0 / math.sqrt(1.0 + grade * grade)
        an = v * dpsi[i]
        slash = N.smoothstep(t_slash + 0.15, t_slash + 0.9, t)
        on_ridge = y < 0.45
        if not air:
            g_eff = math.sqrt(G * G + an * an) / G
            depth = z_s - zf
            tree = N.smoothstep(105.0, 135.0, y)
            mu = 0.045 if on_ridge else 0.075
            a = -G * grade * cb
            a -= mu * G * cb * g_eff + 0.0036 * v * v
            if not on_ridge:
                a -= (0.0125 + 0.0135 * tree) * v * v * (0.55 + 0.45 * min(max(depth, 0.0) / 0.25, 2.0))
                a -= (0.115 + 0.05 * tree) * abs(an)
            a -= slash * 8.2
            a += push[i]
            # double pole push and a hip shove towards the lip
            if t_push < t < t_push + 0.42:
                a += 5.2 * math.sin((t - t_push) / 0.42 * math.pi)
            if t_push + 0.62 < t < t_push + 1.05:
                a += 4.6 * math.sin((t - t_push - 0.62) / 0.43 * math.pi)
            if t < t_push:
                a = 0.0; v = 0.0
            v += a * dt
            if v < 0.0:
                v = 0.0
            vx = v * cb * s; vy = v * cb * c
        x += vx * dt; y += vy * dt
        dzs = (z_s - zs_prev) / dt
        if abs(dzs) > 60.0:
            dzs = 0.0
        zs_prev = z_s
        # snow under the skis: deeper when slow, stiffer with depth, hardly any rebound
        depth = z_s - zf
        ddep = dzs - vf
        deq = 0.11 if on_ridge else (0.36 - 0.0105 * min(v, 14.0))
        Fs = 0.0
        if depth > 0.0:
            r = depth / deq
            Fs = (M_C + M_F) * G * (0.35 * r + 0.65 * r * r)
            if Fs > 6.5 * (M_C + M_F) * G:
                Fs = 6.5 * (M_C + M_F) * G
            cd = (M_C + M_F) * (7.0 + 7.0 * r)
            Fs += cd * ddep if ddep > 0 else 0.55 * cd * ddep
            if Fs < 0.0:
                Fs = 0.0
        # legs: spring-damper towards a chosen length, longer at the edge change, folded in the belly of the turn
        L = zc - zf
        L0 = 1.00 + 0.035 * math.cos(min(abs(an) / 9.0, 1.0) * math.pi)
        if air:
            L0 = 0.93
        w2 = 78.0
        Fl = M_C * (w2 * (L0 - L) + 13.0 * (vf - vc))
        if L < 0.62:
            Fl += M_C * 900.0 * (0.62 - L)
        if L > 0.97:
            Fl -= M_C * 900.0 * (L - 0.97)
        extra = 0.0 if air else (math.sqrt(G * G + an * an) - G)
        ac = Fl / M_C - G - extra
        af = (Fs - Fl) / M_F - G + (extra * M_C / M_F if False else 0.0)
        # turning load presses the skis into the snow
        af -= extra * M_C / M_F * 0.0
        vc += ac * dt; vf += af * dt
        zc += vc * dt; zf += vf * dt
        was = air
        air = depth < -0.03 or (air and depth < 0.0)
        if was and not air:
            # landing: keep the part of the speed that points along the slope
            vh = math.sqrt(vx * vx + vy * vy)
            va = vh * cb + (-vf) * (-grade) * cb if grade < 0 else vh
            v = 0.86 * max(va, 0.0)
        out[i, 0] = x; out[i, 1] = y; out[i, 2] = zf; out[i, 3] = zc
        out[i, 4] = math.sqrt(vx * vx + vy * vy + (vf * vf if air else (v * v - vx * vx - vy * vy if v * v > vx * vx + vy * vy else 0.0)))
        out[i, 5] = depth; out[i, 6] = 1.0 if air else 0.0; out[i, 7] = grade; out[i, 8] = an
        out[i, 9] = Fs / ((M_C + M_F) * G); out[i, 10] = h0; out[i, 11] = v
    return


@njit(cache=True, fastmath=True)
def _drop(n, dt, px, py, tab, t_go, shove, out):
    """From the stand on the nose to a second after the landing: he slides along the crest, falls freely and is stopped by deep snow and his legs."""
    M = M_C + M_F; y = STAND; x = crest_x(y); h = surf_at(x, y, px, py, tab)
    zf = h - 0.055; vf = 0.0; zc = zf + 0.95; vc = 0.0; v = 0.0; air = False; landed = False; vx = vy = 0.0; ta = 0.0; tl = 0.0; hp = h; wet = 0.0
    for i in range(n):
        t = i * dt; e = 0.55
        dxdy = (crest_x(y + 0.3) - crest_x(y - 0.3)) / 0.6 if y < EDGE else 0.0
        h = surf_at(x, y, px, py, tab); hb = surf_at(x - e * dxdy, y - e, px, py, tab); ha = surf_at(x + e * dxdy, y + e, px, py, tab)
        gb = (h - hb) / e; ga = (ha - h) / e; grade = gb if ga < gb - 0.45 else 0.5 * (ga + gb)
        cb = 1.0 / math.sqrt(1.0 + grade * grade)
        if not air:
            a = -G * grade * cb - G * cb * (0.060 if not landed else 0.075) - 0.0036 * v * v
            if landed:
                a -= 0.0125 * v * v * (0.55 + 0.45 * min(max(h - zf, 0.0) / 0.25, 2.0))
            if t < t_go:
                a = 0.0; v = 0.0
            elif t < t_go + 0.55:
                a += shove * math.sin((t - t_go) / 0.55 * math.pi)       # hips and a last push with the poles
            v = max(v + a * dt, 0.0); vy = v * cb / math.sqrt(1.0 + dxdy * dxdy); vx = vy * dxdy
        x += vx * dt; y += vy * dt
        dh = (h - hp) / dt; hp = h
        if abs(dh) > 60.0:
            dh = 0.0
        depth = h - zf; Fs = 0.0; r = 0.0
        if depth > 0.0:
            deq = 0.36 if landed else 0.055
            r = depth / deq; rel = dh - vf; cd = M * ((4.0 + 5.6 * r) if landed else 14.0 * (1 + r))
            Fs = max(M * G * (0.35 * r + 0.65 * r * r) + (cd * rel if rel > 0 else 0.55 * cd * rel), 0.0)
        # legs: stand tall, sink a little while he slides, spring at the edge, pull the skis up in the air, reach for the snow, then fold
        L = zc - zf; w2 = 78.0; c = 13.0
        if air:
            u = t - ta; L0 = 0.93 - 0.15 * N.smoothstep(0.05, 0.45, u) + 0.17 * N.smoothstep(0.62, 1.05, u); w2 = 90.0; c = 15.0
        elif landed:
            u = t - tl; L0 = 0.93; w2 = 50.0 + 28.0 * N.smoothstep(0.20, 0.60, u); c = 7.4 + 5.6 * N.smoothstep(0.15, 0.50, u)
        else:
            s_ = N.smoothstep(EDGE - 2.6, EDGE - 0.9, y); L0 = 0.985 - 0.10 * N.smoothstep(t_go - 0.25, t_go + 0.5, t) - 0.05 * s_ + 0.13 * N.smoothstep(EDGE - 0.75, EDGE - 0.05, y)
        Fl = M_C * (w2 * (L0 - L) + c * (vf - vc))
        if not air:
            Fl += M_C * G
        if L < 0.56:
            Fl += M_C * 700.0 * (0.56 - L)
        if L > 0.985:
            Fl -= M_C * 700.0 * (L - 0.985)
        vc += (Fl / M_C - G) * dt; vf += ((Fs - Fl) / M_F - G) * dt; zc += vc * dt; zf += vf * dt
        was = air
        air = (not landed) and (depth < -0.03 or (air and depth < 0.0))
        if air and not was:
            ta = t; vc = vf = 0.5 * (vf + vc) if vf < 0 else vf
        if was and not air:
            landed = True; tl = t; va = vy * cb + (-vf) * (-grade) * cb; v = 0.53 * max(va, 0.0)
        out[i, 0] = x; out[i, 1] = y; out[i, 2] = zf; out[i, 3] = zc
        out[i, 4] = math.sqrt(vx * vx + vy * vy + vf * vf) if air else v
        out[i, 5] = depth; out[i, 6] = 1.0 if air else 0.0; out[i, 7] = grade; out[i, 8] = 0.0; out[i, 9] = Fs / (M * G); out[i, 10] = h; out[i, 11] = v


SHOVE = 1.3


RUN = {}                        # the run as first simulated, before the drop was put in front of it: the gaze is planned on it


def way_of(o):
    """The line as heading and its change per metre for every 2 cm down the hill; o: the run in even turns."""
    from scipy.interpolate import CubicSpline
    k = np.flatnonzero(np.arange(len(o)) / HZ > 7.0); k = k[np.concatenate([[True], np.diff(np.maximum.accumulate(o[k, 1])) > 1e-6])]; y = 40.0 + 0.02 * np.arange(11500)
    even = CubicSpline(o[k[::6], 1], o[k[::6], 0]); end = o[k[-1], 1]; x1 = even(np.minimum(y, end - .05), 1); x1 = np.where(y > end - .05, x1[np.searchsorted(y, end - .05) - 1], x1)
    for P in LINE:
        q = np.array([a for a, _ in P]); x = np.array([even(a) if b is None else b for a, b in P]); m = (y >= q[0]) & (y <= q[-1]); x1[m] = CubicSpline(q, x, bc_type=((1, float(even(q[0], 1))), (1, float(even(q[-1], 1)))))(y[m], 1)
    for c, dx, w in NUDGES:
        u = (y - c) / w; x1 -= dx * 2 * u / w * np.exp(-u * u)
    psi = gaussian_filter1d(np.arctan(x1), 12.0); return np.stack([psi, np.gradient(psi, 0.02)], -1)


def simulate(pillow, raw=False, even=False):
    """The run after the landing (o) and the drop before it (d), joined. even: only the run in even turns, for which the pillow was laid."""
    sub = 4; n = int(DUR * HZ) * sub + sub; dt = 1.0 / (HZ * sub)
    t = np.arange(n) * dt; psi = heading(t); dpsi = np.gradient(psi, t); out = np.zeros((n, 12)); k = slice(0, int(DUR * HZ) * sub + 1, sub)
    go = lambda out, psi, dpsi, push, way: _sim(n, dt, psi, dpsi, pillow[0], pillow[1], PROFILE, T_PUSH, T_SLASH, out, push, T_NEW if len(way) > 2 else 99.0, way)      # noqa: E731
    go(out, psi, dpsi, np.zeros(n), np.zeros((2, 2)))
    if not even:
        old = out.copy(); way = way_of(old[k]); brake = -skid(t)[1] - caught(t); help_ = [sum(hump(t, .5 * (a + b), .5 * (b - a), .5 * (b - a)) for a, b in q) for q in EASE]; c = np.zeros(4); q0, q1 = psi.copy(), dpsi.copy()

        def run(c):
            p, d, o = q0.copy(), q1.copy(), np.zeros((n, 12)); go(o, p, d, brake + sum(a * b for a, b in zip(c, help_)), way); return p, d, o
        for i, (at, what) in ((0, ((24.45, 24.45), (1, 11))), (2, ((32.80, 36.0), (1, 1)))):       # at the drop he is where he would have been and as fast; at the end he begins to stop and stands in the same places
            m = [int(a / dt) for a in at]; goal = old[m, what]
            for _ in range(8):
                e = run(c)[2][m, what] - goal
                if np.abs(e).max() < 2e-4: break
                J = np.zeros((2, 2))
                for j in (0, 1):
                    g = c.copy(); g[i + j] += .05; J[:, j] = (run(g)[2][m, what] - goal - e) / .05
                c[i:i + 2] -= np.linalg.solve(J, e)
        RUN["ease"] = c; psi, dpsi, out = run(c)
    m = int(7.0 / dt); d = np.zeros((m, 12)); _drop(m, dt, pillow[0], pillow[1], PROFILE, T_GO, SHOVE, d)
    RUN["o"] = out[k].copy()
    if raw:
        return t[k], out[k], d[::sub]
    u = np.clip((t[:m] - T_JOIN[0]) / (T_JOIN[1] - T_JOIN[0]), 0, 1); w = (u * u * u * (10 - 15 * u + 6 * u * u))[:, None]
    j = out[:m] * w + d * (1 - w); j[:, 6] = d[:, 6]; out[:m] = j
    return t[k], psi[k], dpsi[k], out[k]


if __name__ == "__main__":
    from film import surface
    p = surface.PILLOW.copy()
    for it in range(6):     # put the pillow's lip where the line crosses it at the planned moment
        t, psi, dpsi, o = simulate(p, even=True)
        i = np.searchsorted(t, T_LIP2)
        p = np.array([o[i, 0], o[i, 1]])
    t, psi, dpsi, o = simulate(p); print("pillow lip", p, "snow slower or faster by", RUN["ease"].round(2).tolist())
    np.set_printoptions(precision=2, suppress=True, linewidth=160)
    print("  t      x      y     speed  depth  air  head  a_n  load  leg")
    for s in np.arange(3.0, 40.01, 0.5):
        i = min(np.searchsorted(t, s), len(t) - 1)
        print("%5.2f %7.2f %7.2f %6.2f %6.2f  %d %6.1f %6.1f %5.2f %5.2f" % (t[i], o[i, 0], o[i, 1], o[i, 4], o[i, 5], o[i, 6], np.degrees(psi[i]), o[i, 8], o[i, 9], o[i, 3] - o[i, 2]))
    a = o[:, 6]
    ch = np.flatnonzero(np.diff(a) != 0)
    print("air changes", [(round(t[i], 2), int(a[i + 1])) for i in ch])
