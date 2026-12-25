"""Ski pole in the hand frame, millimetres: +Z = up the pole, fist centre at the origin, top of the grip at +90, tip at -1110.
Material slots: 0 grip rubber, 1 shaft, 2 webbing, 3 metal, 4 hard plastic."""
import math
import numpy as np
from numba import njit, prange
from gear.geo import smin, smax, cyl, nets, nrm, grad, lathe, join, Mesh, catmull, sweep, rrect, circle
from gear import glove

RUB, SHAFT, WEB, METAL, PLA = range(5)


def grip():
    z = np.concatenate([np.linspace(-80, 62, 214), np.linspace(62.5, 88.5, 40)])
    r = np.interp(z, [-80, -77, -74, -69, -64, -59, -54, 48, 56, 62, 68, 73, 77, 82, 85.5, 87.5, 88.5],
                     [10.2, 12.0, 14.2, 17.2, 17.8, 16.4, 14.5, 14.5, 14.7, 15.4, 18.8, 23.2, 24.8, 25.0, 24.2, 22.8, 21.6])
    k = np.hanning(7); k /= k.sum(); r = np.convolve(np.pad(r, 3, mode="edge"), k, "valid")
    rib = np.clip((z + 53) / 4, 0, 1) * np.clip((54 - z) / 4, 0, 1)
    r = r + rib * (1.05 * np.abs(np.sin(np.pi * z / 5.4)) ** 0.7 - 0.4)

    def shape(a, zz):
        head = np.clip((zz - 60) / 14, 0, 1)
        slot = np.exp(-((np.abs(np.angle(np.exp(1j * (a + np.pi / 2))))) / 0.42) ** 4) * np.clip((zz - 63) / 3, 0, 1) * np.clip((79 - zz) / 3, 0, 1)
        return (1 + 0.045 * np.sin(a) ** 2 * (1 - head)) * (1 + head * (0.09 * np.sin(a) - 0.05 * np.cos(a) ** 2)) * (1 - 0.13 * slot)
    body = lathe(np.stack([r, z], 1), 80, RUB, shape)
    # top: rim and a matt, slightly domed medallion; ring and mountain mark are drawn by its material (mats.hard_plastic)
    rr = np.array([21.6, 20.6, 19.4, 18.9, 18.4, 17.8, 17.4, 15.0, 8.0, 0.02])
    zz = np.array([88.5, 89.6, 89.7, 89.2, 88.6, 88.6, 88.9, 89.2, 89.7, 89.9])
    q = np.linspace(0, 1, 48); t = np.linspace(0, 1, len(rr))
    top = lathe(np.stack([np.interp(q, t, rr), np.interp(q, t, zz)], 1), 80, RUB, lambda a, z_: 1 + 0.09 * np.sin(a) - 0.05 * np.cos(a) ** 2)
    rad = np.hypot(top.V[:, 0], top.V[:, 1])
    fr = rad[top.F].mean(1)
    top.mat = np.where(fr < 18.6, PLA, RUB).astype(np.int32)
    return join([body, top])


def shaft():
    z = np.concatenate([[-1046.5, -1046], np.linspace(-1044, -76, 90)])
    r = np.interp(z, [-1046.5, -1046, -1000, -640, -76], [0.1, 5.6, 5.8, 8.6, 9.0])
    m = lathe(np.stack([r, z], 1), 32, SHAFT)
    return m


@njit(parallel=True, cache=True, fastmath=True)
def _basket(P):
    o = np.empty(len(P))
    for i in prange(len(P)):
        x, y, z = P[i]
        r = math.sqrt(x * x + y * y); a = math.atan2(y, x)
        zz = z - 0.0035 * r * r * 0.9                      # shallow cone, opens upwards
        ring = math.sqrt(max(abs(r - 43.5) - 3.2, 0.0) ** 2 + max(abs(zz) - 1.0, 0.0) ** 2) - 1.1
        s = 2 * math.pi / 6
        b = (a + s * 0.5) % s - s * 0.5
        w = 2.0 + 2.6 * math.exp(-((r - 43.0) / 9.0) ** 2) + 2.2 * math.exp(-((r - 9.0) / 7.0) ** 2)
        sp = math.sqrt(max(abs(r * math.sin(b)) - w, 0.0) ** 2 + max(abs(zz) - 0.9, 0.0) ** 2) - 0.9
        sp = max(sp, r - 44.0)
        inner = math.sqrt(max(abs(r - 24.0) - 1.6, 0.0) ** 2 + max(abs(zz) - 0.7, 0.0) ** 2) - 0.9
        d = smin(smin(ring, sp, 3.0), inner, 2.5)
        hub = cyl(x, y, z + 2.0, 11.0 - 0.10 * z, 11.0, 2.0)
        d = smin(d, hub, 5.0)
        d = smax(d, 5.4 - r, 0.6)
        o[i] = d
    return o


def basket(h=1.7):
    V, F = nets(_basket, (-50, -50, -17), (50, 50, 16), h)
    return Mesh(V, F, PLA).move(t=(0, 0, -1040))


def tip():
    p = np.array([[6.2, -1052], [6.4, -1056], [6.3, -1070], [5.4, -1080], [4.6, -1088], [4.3, -1096]])
    q = np.linspace(0, 1, 40); t = np.linspace(0, 1, len(p))
    a = lathe(np.stack([np.interp(q, t, p[:, k]) for k in (0, 1)], 1)[::-1], 28, PLA)
    p = np.array([[3.4, -1095], [3.3, -1101], [2.9, -1107], [1.3, -1110], [0.05, -1109.2]])
    t = np.linspace(0, 1, len(p))
    b = lathe(np.stack([np.interp(q, t, p[:, k]) for k in (0, 1)], 1)[::-1], 24, METAL)
    return join([a, b])


# the strap: out of the slot in the head, over the web, round the back of the wrist, back up through the palm
_LOOP = np.array([[1, -20, 71], [6, -30, 62], [17, -45, 50], [27, -58, 32], [32, -67, 8], [27, -73, -18], [8, -76, -34],
                  [-14, -72, -30], [-24, -62, -10], [-22, -50, 6], [-13, -34, 22], [-6, -21, 45], [-1, -19, 70]], float)


def strap(clear=1.4, w=17.0, th=1.7):
    P = catmull(_LOOP, 170)
    f = glove.field
    N0 = None
    for _ in range(14):                                    # drape on the glove: push out where inside, let it sink a little where free
        d = f(P); n = nrm(grad(f, P, 1.0))
        s = np.clip(clear - d, -0.6, 4.0)
        k = np.linspace(0, 1, len(P)); hold = np.clip(np.minimum(k, 1 - k) / 0.10, 0, 1)
        inside = (np.hypot(P[:, 0], P[:, 1]) > 17.0)
        P = P + n * (s * hold * inside)[:, None]
        Q = P.copy(); Q[1:-1] = 0.5 * P[1:-1] + 0.25 * (P[:-2] + P[2:]); P = Q
    n = nrm(grad(f, P, 2.5))
    rad = nrm(np.stack([P[:, 0], P[:, 1], np.zeros(len(P))], 1))
    k = np.linspace(0, 1, len(P)); e = np.clip(np.minimum(k, 1 - k) / 0.14, 0, 1)[:, None]
    n = nrm(n * e + rad * (1 - e) + 1e-6)
    for _ in range(12):
        n[1:-1] = nrm(0.5 * n[1:-1] + 0.25 * (n[:-2] + n[2:]))
    m = sweep(P, rrect(w, th, 0.8, 3), n, mat=WEB)
    # slider that adjusts the length, lying on the back of the hand
    i = 26
    T = nrm((P[i + 2] - P[i - 2])[None])[0]; N = nrm((n[i] - (n[i] @ T) * T)[None])[0]; B = np.cross(T, N)
    R = np.stack([B, T, N], 1)
    parts = [m]
    sec = rrect(3.2, 3.0, 1.0, 3)
    for y in (-7.0, 0.0, 7.0):
        parts.append(sweep(np.array([[-11.5, y, 0.7], [-4, y, 1.1], [4, y, 1.1], [11.5, y, 0.7]]), sec, mat=PLA).move(R, P[i]))
    for x in (-11.5, 11.5):
        parts.append(sweep(np.array([[x, -7.5, .7], [x, 0, .7], [x, 7.5, .7]]), sec, mat=PLA).move(R, P[i]))
    # loose tail
    tl = catmull(np.array([P[i] + N * 2.6, P[i + 4] + n[i + 4] * 2.4, P[i + 8] + n[i + 8] * 2.5 + B * 1, P[i + 12] + n[i + 12] * 3.4 + B * 2]), 30)
    parts.append(sweep(tl, rrect(w - 1, th, 0.8, 3), n[i:i + 13][np.linspace(0, 12, 30).astype(int)], mat=WEB))
    return join(parts)


def build():
    return join([grip(), shaft(), basket(), tip()]), strap()
