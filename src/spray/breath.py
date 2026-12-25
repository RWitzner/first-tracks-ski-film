"""Breath in the cold: faint puffs that leave below the lens while he stands (until he pushes off, and from 34.5 s).
Times come from assets/breath.json (written by the sound: list of [t0, t1, strength] or dicts t0, t1, strength)."""
import json
import math
import os
import numpy as np
from numba import njit, prange
from shared import config as C, noise as N
from spray import air as A, data as D

STAND = [(0.0, 3.4), (34.5, 40.0)]
START = (0.08, -0.12)                # metres ahead of and above the head origin
SPEED, LIFE, KG = 1.0, 1.25, 1.5e-3   # exit speed (m/s), seconds until it is gone, "mist" in one breath (sets how faint it is)


def times(go=None):
    """go = when he sets off (s)."""
    p = os.path.join(C.ASSETS, "breath.json"); out = []; stand = [(STAND[0][0], STAND[0][1] if go is None else go), STAND[1]]
    if os.path.exists(p):
        for b in json.load(open(p, encoding="utf-8")):
            if isinstance(b, dict):
                b = (b.get("t0"), b.get("t1"), b.get("strength", 1.0))
            out.append((float(b[0]), float(b[1]), float(b[2]) if len(b) > 2 else 1.0))
    else:
        for a, b in stand:
            t = a + 0.35
            while t < b - 0.3:
                out.append((t, t + 0.95, 1.0)); t += 2.6
    return [b for b in out if any(a - 0.2 <= b[0] < e for a, e in stand)]


@njit(parallel=True, fastmath=True, cache=True)
def _step(P, t, dt, wx, wy):
    for a in prange(len(P)):
        x, y, z, age = P[a, 0], P[a, 1], P[a, 2], P[a, A.AGE]
        g = 0.05 + 0.30 * min(age / 0.7, 1.0)
        e1, e2, e3 = N.curl3(x, y, z - 0.25 * t, 0.16, 951); f1, f2, f3 = N.curl3(x, y, z - 0.2 * t, 0.055, 955)
        b = dt / (0.30 + dt)                                  # the jet mixes with still air
        P[a, 3] += b * (wx - P[a, 3]); P[a, 4] += b * (wy - P[a, 4]); P[a, 5] += b * (0.16 - P[a, 5])
        P[a, 0] += dt * (P[a, 3] + g * (0.7 * e1 + 0.4 * f1)); P[a, 1] += dt * (P[a, 4] + g * (0.7 * e2 + 0.4 * f2)); P[a, 2] += dt * (P[a, 5] + g * (0.7 * e3 + 0.4 * f3))
        P[a, A.AGE] = age + dt; P[a, A.SIZE] = 0.010 + 0.045 * age


def bake(ride, hz=120, wid=61):
    rng = np.random.default_rng(4501); path = os.path.join(D.PARTS, "breath"); os.makedirs(path, exist_ok=True)
    for f in os.listdir(path):
        os.remove(os.path.join(path, f))
    dt = 1 / hz; made = 0; go = float(ride.te["t_push"])
    for t0, t1, s in times(go):
        P = np.zeros((0, A.NCOL), np.float32); I = np.zeros(0, np.uint32); m0 = KG * s / 700.0; k0 = int(math.ceil(t0 * hz)); t_end = min(t1 + LIFE + 0.1, 40.0)
        for k in range(k0, int(t_end * hz)):
            t = k * dt
            if t < t1:
                u = (t - t0) / (t1 - t0); r = math.sin(math.pi * min(u * 1.25, 1.0) ** 0.7) if u < 0.8 else 0.25 * (1 - u) / 0.2
                n = int(rng.poisson(700 * dt / (t1 - t0) * 1.5 * max(r, 0.0)))
                H = ride.at(ride.head, t); fw, up, rt = H[:3, 1], H[:3, 2], H[:3, 0]; q = np.zeros((n, A.NCOL), np.float32)
                d = fw * math.cos(0.30) - up * math.sin(0.30)
                q[:, :3] = H[:3, 3] + fw * START[0] + up * START[1] + rng.normal(0, 0.010, (n, 3)) + d * rng.random((n, 1)) * SPEED * dt
                q[:, 3:6] = (d + rng.normal(0, 0.16, (n, 3))) * SPEED * rng.uniform(0.6, 1.25, (n, 1)) + ride.at(ride.veye, t)
                q[:, A.MASS] = m0; q[:, A.AUX] = rng.uniform(0.55, 1.0, n) * LIFE; P = np.concatenate([P, q]); I = np.concatenate([I, np.arange(made, made + n, dtype=np.uint32)]); made += n
            if len(P):
                w = (0.10, 0.45) if t < 20 else (0.22, 0.10)
                _step(P, t, dt, *w); a = P[:, A.AGE] < P[:, A.AUX]; P, I = P[a], I[a]
            if (k + 1) % (hz // C.FPS) == 0 and len(P) and (k + 1) // (hz // C.FPS) < 1200:
                f = (k + 1) // (hz // C.FPS); H = ride.at(ride.head, f / C.FPS); Q = P.copy(); v = Q[:, A.AGE] / Q[:, A.AUX]
                Q[:, A.MASS] *= np.minimum(1.0, Q[:, A.AGE] / 0.10) * (1 - v) ** 1.4          # evaporates
                o = D.pack(H[:3, 3], H[:3, 1], Q[:, :3].astype(np.float64), Q[:, 3:6].astype(np.float64), Q, np.zeros(len(Q), np.int8), I, wid)
                p = os.path.join(path, "%04d.npz" % f)
                if os.path.exists(p):              # the tail of the previous breath
                    with np.load(p) as z:
                        o = {k_: (np.concatenate([z[k_], o[k_]]) if np.ndim(o[k_]) else o[k_]) for k_ in o}
                np.savez(p, **o)
    print("[breath] %d breaths, %d parents" % (len(times(go)), made), flush=True)
