"""Boots, bindings and helmet: distance fields, millimetres.
Boot and binding frame: X right, Y towards the tip, Z up, origin on the ski's top sheet under the boot centre.
Slots: 0 shell, 1 dark plastic, 2 metal, 3 accent, 4 rubber."""
import math
import numpy as np
from numba import njit, prange
from gear.geo import smin, smax, capsule as _cap, ellipsoid, rbox, cyl, nets, grad, nrm, Mesh, join, sweep, rrect, catmull, circle

SHELL, DARK, METAL, ACCENT, RUBBER = range(5)

@njit(inline="always", cache=True, fastmath=True)
def capsule(px, py, pz, ax, ay, az, bx, by, bz, ra, rb):
    return _cap(px, py, pz, ax, ay, az, bx, by, bz, ra, rb)[0]


SOLE = 21.0                     # the sole stands this high over the top sheet


@njit(cache=True, fastmath=True)
def _shell(x, y, z):
    """Boot shell without details; z from the sole's underside."""
    fore = ellipsoid(x, y, z, 3.0, 78.0, 40.0, 55.0, 92.0, 46.0)
    mid = ellipsoid(x, y, z, 0.0, 0.0, 55.0, 47.0, 100.0, 62.0)
    heel = ellipsoid(x, y, z, 0.0, -92.0, 58.0, 41.0, 58.0, 66.0)
    d = smin(smin(fore, mid, 34.0), heel, 34.0)
    d = smin(d, capsule(x, y, z, 0.0, 48.0, 62.0, 0.0, -18.0, 118.0, 40.0, 50.0), 30.0)
    c, s = 0.9744, 0.2250                                    # cuff, 13 degrees forward
    yy = (y + 38.0) * c - (z - 118.0) * s; zz = (y + 38.0) * s + (z - 118.0) * c
    r = 58.0 + 0.055 * zz
    e = math.sqrt((x / 0.92) ** 2 + (yy / 1.16) ** 2)
    cuff = smax((e - r) * 0.92, abs(zz - 82.0) - 100.0, 8.0)
    return d, cuff, zz, yy


@njit(parallel=True, cache=True, fastmath=True)
def boot_f(P):
    o = np.empty(len(P))
    for i in prange(len(P)):
        x, y, z = P[i, 0], P[i, 1], P[i, 2] - SOLE
        d, cuff, zz, yy = _shell(x, y, z)
        d = smax(d, 9.0 - z, 3.0)
        seam = math.exp(-((x - 4.0 - 0.10 * y) / 1.7) ** 2) * (1.0 if (y > -10.0 and z > 60.0) else 0.0)     # overlap of the lower shell
        d += 1.6 * seam
        sole = rbox(x, y, z - 11.0, 34.0 + 10.0 * math.exp(-((y - 60.0) / 70.0) ** 2) + 3.0 * math.exp(-((y + 95.0) / 50.0) ** 2), 152.0, 11.0, 6.0)
        sole = smax(sole, math.sqrt((x * 1.55) ** 2 + (max(abs(y) - 95.0, 0.0)) ** 2) - 59.0, 4.0)
        d = smin(d, sole, 5.0)
        k = smin(d, cuff, 6.0)
        lip = abs(zz + 14.0) - 1.4                            # the cuff's lower rim
        k = smax(k, -(max(lip, abs(cuff) - 1.6)), 1.2)
        liner = math.sqrt((x / 0.92) ** 2 + (yy / 1.16) ** 2) - 53.0
        k = smin(k, smax(liner, abs(zz - 110.0) - 96.0, 5.0), 2.0)
        o[i] = k
    return o


def _on(f, p, d):
    """First point on the surface from p along -d, with its normal."""
    p = np.array(p, float); d = np.array(d, float); d /= np.linalg.norm(d)
    q = p.copy()[None]
    for _ in range(60):
        q = q - d * f(q)[:, None] * 0.9
    n = nrm(grad(f, q, 1.0))[0]
    return q[0], n


def boot(h=2.6, side=1):
    """side = 1: right boot (buckles on the outside, +X)."""
    V, F = nets(boot_f, (-66, -168, SOLE - 3), (66, 176, 322), h)
    t = V[F].mean(1)
    zz = t[:, 2] - SOLE
    parts = [Mesh(V, F, np.where(zz < 14, RUBBER, SHELL))]
    lad = rrect(18, 2.6, 1.0, 3)
    for z0, y0, w, acc in ((62, 72, 0, 1), (92, 22, 0, 0), (178, 8, 0, 1), (228, 22, 0, 0)):
        pts = []
        for a in np.linspace(-1.25, 1.35, 26):               # strap over the front, from inside to outside
            dirv = (math.sin(a), math.cos(a) * 0.9, 0.55 if z0 < 120 else 0.12)
            pts.append(_on(boot_f, (dirv[0] * 170, y0 - 40 + dirv[1] * 170, z0 + SOLE + dirv[2] * 120), (dirv[0], dirv[1], dirv[2])))
        C = np.array([p[0] + p[1] * 2.2 for p in pts]); Nn = np.array([p[1] for p in pts])
        parts.append(sweep(C, lad, Nn, mat=DARK))
        for i in range(4, 22, 1):                            # ladder teeth
            pass
        c, n = C[-4], Nn[-4]; T = nrm((C[-2] - C[-6])[None])[0]; B = np.cross(n, T); R = np.stack([B, T, n], 1)
        lev = sweep(np.array([[0, -30, 3.5], [0, -12, 5.5], [0, 8, 6.5], [0, 26, 8.5], [0, 31, 9.0]]), rrect(15, 4.2, 1.5, 3), mat=METAL if not acc else ACCENT).move(R, c)
        hook = sweep(np.array([[0, -34, 2.5], [0, -26, 6.5]]), rrect(17, 6, 1.8, 3), mat=METAL).move(R, c)
        parts += [lev, hook]
    out = join(parts)
    return out if side == 1 else out.mirror()


@njit(parallel=True, cache=True, fastmath=True)
def _toe_f(P):
    o = np.empty(len(P))
    for i in prange(len(P)):
        x, y, z = P[i]
        base = rbox(x, y - 188.0, z - 5.0, 36.0, 66.0, 5.0, 2.5)
        afd = rbox(x, y - 118.0, z - 9.0, 32.0, 26.0, 9.0, 2.0)
        body = rbox(x * (1.0 + 0.0022 * (y - 170.0)), y - 198.0, z - 24.0, 31.0, 38.0, 17.0, 9.0)
        body = smax(body, (z - 45.0) * 0.94 + (y - 200.0) * 0.34, 5.0)
        ax = abs(x)
        wing = capsule(ax, y, z, 14.0, 182.0, 35.0, 38.0, 148.0, 32.0, 11.0, 8.0)
        nose = cyl(x, z - 25.0, y - 226.0, 12.0, 17.0, 3.0)
        d = smin(smin(body, wing, 6.0), nose, 4.0)
        d = smax(d, -(math.sqrt((x) ** 2 + (z - 45.0) ** 2) - 7.0 + 0.02 * abs(y - 196.0)), 2.0)
        o[i] = min(min(d, base), afd)
    return o


@njit(parallel=True, cache=True, fastmath=True)
def _heel_f(P):
    o = np.empty(len(P))
    for i in prange(len(P)):
        x, y, z = P[i]
        base = rbox(x, y + 200.0, z - 5.0, 33.0, 92.0, 5.0, 2.5)
        body = rbox(x, y + 208.0, z - 34.0, 28.0 - 0.05 * (z - 20.0), 36.0, 28.0, 10.0)
        arm = capsule(abs(x), y, z, 21.0, -205.0, 36.0, 15.0, -160.0, 60.0, 9.0, 8.0)
        jaw = rbox(x, y + 158.0, z - 57.0, 27.0, 9.0, 8.0, 4.0)
        lever = capsule(x * 0.45, y, z, 0.0, -222.0, 62.0, 0.0, -262.0, 86.0, 9.0, 7.0)
        cup = math.sqrt((x * 0.8) ** 2 + (y + 254.0) ** 2 + (z - 92.0) ** 2) - 12.0
        d = smin(smin(smin(body, arm, 8.0), jaw, 6.0), smax(lever, -cup, 3.0), 5.0)
        spring = cyl(x, z - 30.0, y + 246.0, 13.0, 14.0, 3.0)
        d = smin(d, spring, 3.0)
        o[i] = min(d, base)
    return o


def binding(h=1.9):
    V, F = nets(_toe_f, (-54, 86, -2), (54, 252, 56), h); c = V[F].mean(1)
    m = np.where((np.abs(c[:, 0]) < 13) & (c[:, 1] > 236), ACCENT, np.where(c[:, 2] < 8.5, DARK, np.where((c[:, 1] < 146) & (c[:, 2] > 16.5), METAL, DARK)))
    toe = Mesh(V, F, m)
    V, F = nets(_heel_f, (-46, -300, -2), (46, -102, 104), h); c = V[F].mean(1)
    m = np.where((c[:, 1] < -256) & (c[:, 2] < 46), ACCENT, np.where((c[:, 1] > -170) & (c[:, 2] > 44), METAL, DARK))
    heel = Mesh(V, F, m)
    parts = [toe, heel]
    for sg in (1, -1):                                       # brake arm, swung up beside the ski
        w = catmull(np.array([[sg * 24, -128, 10], [sg * 50, -134, 12], [sg * 63, -160, 14], [sg * 65, -215, 17], [sg * 65, -262, 18]]), 40)
        parts.append(sweep(w, circle(2.4, 10), mat=METAL))
        parts.append(sweep(np.array([[sg * 65, -236, 17], [sg * 65.5, -262, 18.5], [sg * 66, -292, 21]]), rrect(9, 15, 3, 4), mat=DARK))
    for x, y in ((17, 128), (-17, 128), (19, 248), (-19, 248), (20, -284), (-20, -284), (20, -118), (-20, -118)):
        a = np.linspace(0, 1, 7)[:, None]
        parts.append(sweep(np.array([[x, y, 9.5], [x, y, 11.6]]), circle(4.2, 14), up=(0, 1, 0), mat=METAL))
    return join(parts)


@njit(parallel=True, cache=True, fastmath=True)
def _helmet_f(P):
    """Head frame, mm: origin between the eyes, Y = gaze."""
    o = np.empty(len(P))
    for i in prange(len(P)):
        x, y, z = P[i]
        skull = ellipsoid(x, y, z, 0.0, -92.0, 34.0, 112.0, 138.0, 118.0)
        skull = smax(skull, -(z + 48.0 + 0.10 * y), 12.0)
        face = ellipsoid(x, y, z, 0.0, -62.0, -48.0, 68.0, 82.0, 92.0)
        gog = rbox(x, y + 2.0 + 0.004 * x * x, z + 2.0, 84.0, 26.0, 46.0, 22.0)
        brim = smax(ellipsoid(x, y, z, 0.0, -88.0, 40.0, 113.0, 146.0, 70.0), -(z - 34.0), 10.0)
        o[i] = smin(smin(smin(skull, brim, 8.0), face, 10.0), gog, 6.0)
    return o


def helmet(h=6.0):
    V, F = nets(_helmet_f, (-135, -250, -270), (135, 90, 170), h)
    return Mesh(V, F, 0)
