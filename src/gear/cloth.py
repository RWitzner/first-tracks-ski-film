"""Shell-fabric garments as cloth tubes simulated over the moving body for the whole film.
A tube is a grid [ring u][round v]; both ends are held (armhole and cuff, hip and hem).

Plain explicit mechanics with very small steps: membrane springs, quadratic bending (u, v and twist), internal
friction, wind pressure, body capsules with friction, cloth against cloth. All internal forces are symmetric, so
nothing pumps energy into the folds. Units: metres, seconds, kilograms. The frame follows the torso, unrotated."""
import math
import numpy as np
from numba import njit
from shared import noise as N
from gear.body import nrm

_F = dict(fastmath=True, cache=True)


@njit(**_F)
def _pairs(X, nu, nv, r, skip, head, nxt, pa, pb):
    """Vertex pairs closer than r that are not neighbours in the cloth."""
    n = nu * nv; M = len(head); inv = 1.0 / r
    head[:] = -1
    k = 0
    for i in range(n):
        ui, vi = i // nv, i % nv
        x, y, z = X[0, ui, vi + 1], X[1, ui, vi + 1], X[2, ui, vi + 1]
        ix = int(math.floor(x * inv)); iy = int(math.floor(y * inv)); iz = int(math.floor(z * inv))
        for ax in range(ix - 1, ix + 2):
            for ay in range(iy - 1, iy + 2):
                for az in range(iz - 1, iz + 2):
                    j = head[((ax * 92837111) ^ (ay * 689287499) ^ (az * 283923481)) % M]
                    while j >= 0:
                        uj, vj = j // nv, j % nv
                        dv = abs(vi - vj); dv = min(dv, nv - dv)
                        if abs(ui - uj) > skip or dv > skip:
                            dx, dy, dz = x - X[0, uj, vj + 1], y - X[1, uj, vj + 1], z - X[2, uj, vj + 1]
                            if dx * dx + dy * dy + dz * dz < r * r and k < len(pa):
                                pa[k] = i; pb[k] = j; k += 1
                        j = nxt[j]
        h = ((ix * 92837111) ^ (iy * 689287499) ^ (iz * 283923481)) % M
        nxt[i] = head[h]; head[h] = i
    return k


@njit(**_F)
def _ghost(A, nu, nv):
    for c in range(3):
        for i in range(nu):
            A[c, i, 0] = A[c, i, nv]; A[c, i, nv + 1] = A[c, i, 1]


@njit(**_F)
def _forces(X, V, F, C, nu, nv, du, dv, dg, ku, kv, kd, kb, cr, Nr, c, iq, left):
    """Membrane, internal friction and bending. Columns 1..nv are the cloth, 0 and nv+1 its wrap-around copies.
    A laminate gives way when it is bent sharply: beyond the curvature behind `iq` only the share `left` of its stiffness is
    felt, so folds gather in narrow creases and leave the cloth between them flat."""
    F[:] = 0.0
    tx, ty, tz = np.empty(nv + 2), np.empty(nv + 2), np.empty(nv + 2)
    for i in range(nu):
        for j in range(nv + 1):
            dx, dy, dz = X[0, i, j + 1] - X[0, i, j], X[1, i, j + 1] - X[1, i, j], X[2, i, j + 1] - X[2, i, j]
            s = kv[i] * (1.0 - dv[i] / math.sqrt(dx * dx + dy * dy + dz * dz))
            tx[j] = s * dx + c * (V[0, i, j + 1] - V[0, i, j]); ty[j] = s * dy + c * (V[1, i, j + 1] - V[1, i, j]); tz[j] = s * dz + c * (V[2, i, j + 1] - V[2, i, j])
        for j in range(1, nv + 1):
            F[0, i, j] += tx[j] - tx[j - 1]; F[1, i, j] += ty[j] - ty[j - 1]; F[2, i, j] += tz[j] - tz[j - 1]
    for i in range(nu - 1):
        for j in range(1, nv + 1):
            dx, dy, dz = X[0, i + 1, j] - X[0, i, j], X[1, i + 1, j] - X[1, i, j], X[2, i + 1, j] - X[2, i, j]
            s = ku[i, j] * (1.0 - du[i, j] / math.sqrt(dx * dx + dy * dy + dz * dz))
            x = s * dx + c * (V[0, i + 1, j] - V[0, i, j]); y = s * dy + c * (V[1, i + 1, j] - V[1, i, j]); z = s * dz + c * (V[2, i + 1, j] - V[2, i, j])
            F[0, i, j] += x; F[1, i, j] += y; F[2, i, j] += z
            F[0, i + 1, j] -= x; F[1, i + 1, j] -= y; F[2, i + 1, j] -= z
        for j in range(nv + 1):                            # diagonal (i, j) - (i+1, j+1)
            dx, dy, dz = X[0, i + 1, j + 1] - X[0, i, j], X[1, i + 1, j + 1] - X[1, i, j], X[2, i + 1, j + 1] - X[2, i, j]
            s = kd * (1.0 - dg[i, j] / math.sqrt(dx * dx + dy * dy + dz * dz))
            tx[j] = s * dx; ty[j] = s * dy; tz[j] = s * dz
        for j in range(1, nv + 1):
            F[0, i, j] += tx[j]; F[1, i, j] += ty[j]; F[2, i, j] += tz[j]
            F[0, i + 1, j] -= tx[j - 1]; F[1, i + 1, j] -= ty[j - 1]; F[2, i + 1, j] -= tz[j - 1]
        for j in range(nv + 1):                            # diagonal (i, j+1) - (i+1, j)
            dx, dy, dz = X[0, i + 1, j] - X[0, i, j + 1], X[1, i + 1, j] - X[1, i, j + 1], X[2, i + 1, j] - X[2, i, j + 1]
            s = kd * (1.0 - dg[i, j] / math.sqrt(dx * dx + dy * dy + dz * dz))
            tx[j] = s * dx; ty[j] = s * dy; tz[j] = s * dz
        for j in range(1, nv + 1):
            F[0, i, j] += tx[j - 1]; F[1, i, j] += ty[j - 1]; F[2, i, j] += tz[j - 1]
            F[0, i + 1, j] -= tx[j]; F[1, i + 1, j] -= ty[j]; F[2, i + 1, j] -= tz[j]
    for i in range(nu):                                    # curvature round the tube
        for j in range(1, nv + 1):
            x = X[0, i, j - 1] + X[0, i, j + 1] - 2.0 * X[0, i, j] - cr[i, j] * Nr[0, i, j]
            y = X[1, i, j - 1] + X[1, i, j + 1] - 2.0 * X[1, i, j] - cr[i, j] * Nr[1, i, j]
            z = X[2, i, j - 1] + X[2, i, j + 1] - 2.0 * X[2, i, j] - cr[i, j] * Nr[2, i, j]
            s = kb[i, j] * (left + (1.0 - left) / math.sqrt(1.0 + (x * x + y * y + z * z) * iq))
            tx[j] = s * x; ty[j] = s * y; tz[j] = s * z
        for q in (tx, ty, tz):
            q[0] = q[nv]; q[nv + 1] = q[1]
        for j in range(1, nv + 1):
            F[0, i, j] -= tx[j - 1] + tx[j + 1] - 2.0 * tx[j]; F[1, i, j] -= ty[j - 1] + ty[j + 1] - 2.0 * ty[j]; F[2, i, j] -= tz[j - 1] + tz[j + 1] - 2.0 * tz[j]
    for a in range(3):                                     # along the tube
        for j in range(1, nv + 1):
            C[a, 0, j] = 0.0; C[a, nu - 1, j] = 0.0
    for i in range(1, nu - 1):
        for j in range(1, nv + 1):
            x = X[0, i - 1, j] + X[0, i + 1, j] - 2.0 * X[0, i, j] - cr[i, j] * Nr[0, i, j]
            y = X[1, i - 1, j] + X[1, i + 1, j] - 2.0 * X[1, i, j] - cr[i, j] * Nr[1, i, j]
            z = X[2, i - 1, j] + X[2, i + 1, j] - 2.0 * X[2, i, j] - cr[i, j] * Nr[2, i, j]
            s = kb[i, j] * (left + (1.0 - left) / math.sqrt(1.0 + (x * x + y * y + z * z) * iq))
            C[0, i, j] = s * x; C[1, i, j] = s * y; C[2, i, j] = s * z
    for a in range(3):
        XA, FA, CA = X[a], F[a], C[a]
        for i in range(nu):
            im, ip = max(i - 1, 0), min(i + 1, nu - 1)
            for j in range(1, nv + 1):
                FA[i, j] += 2.0 * CA[i, j]
            if i > 0:
                for j in range(1, nv + 1):
                    FA[i, j] -= CA[im, j]
            if i < nu - 1:
                for j in range(1, nv + 1):
                    FA[i, j] -= CA[ip, j]
        for i in range(nu - 1):                            # twist
            for j in range(nv + 1):
                tx[j] = 2.0 * kb[i, j] * (XA[i + 1, j + 1] - XA[i + 1, j] - XA[i, j + 1] + XA[i, j])
            for j in range(1, nv + 1):
                FA[i, j] += tx[j - 1] - tx[j]
                FA[i + 1, j] += tx[j] - tx[j - 1]


@njit(**_F)
def run(nu, nv, X, V, du, dv, dg, ku, kv, kd, kb, cr, m, capA, capB, capR, pin0, pin1, pinF, acc, air, par, sub, f0, nf, out, seed):
    """Step nf frames from frame f0. Tracks have one entry per frame-substep block of the coarse clock (`sub` per frame),
    each divided in `fine` integration steps. X, V: (3, nu, nv+2)."""
    dt, damp, visc, mu, thick, ds, aero, fine_, kc, adrag, iq, left = par
    fine = int(fine_)
    n = nu * nv; nc = capA.shape[1]
    F = np.zeros_like(X); C = np.zeros_like(X); W = np.zeros_like(X); Nr = np.zeros_like(X)
    head = np.empty(1 << 15, np.int64); nxt = np.empty(n, np.int64); pa = np.empty(n * 40, np.int64); pb = np.empty(n * 40, np.int64)
    near = np.empty((nc, n), np.int64); nn = np.zeros(nc, np.int64)
    A, B, UA, UB = np.empty((nc, 3)), np.empty((nc, 3)), np.empty((nc, 3)), np.empty((nc, 3))
    worst = 0.0; npair = 0; T = dt * fine
    for f in range(nf):
        for s in range(sub):
            t = (f0 + f) * sub + s + 1
            _ghost(X, nu, nv)
            if s % 2 == 0:
                npair = _pairs(X, nu, nv, ds + 0.005, 4, head, nxt, pa, pb)
            ax, ay, az = acc[t, 0], acc[t, 1], acc[t, 2]
            wx, wy, wz = air[t, 0], air[t, 1], air[t, 2]
            ws2 = wx * wx + wy * wy + wz * wz
            tm = t * T
            gust = 1.0 + 0.35 * N.n2(tm * 6.0, 0.3, seed) + 0.18 * N.n2(tm * 17.0, 4.3, seed)
            drag = adrag * math.sqrt(ws2)                   # air resists the flapping itself: rho U v per area
            for i in range(nu):                            # normals, wind pressure like round a cylinder: pressed in front, sucked out behind
                i0 = max(i - 1, 0); i1 = min(i + 1, nu - 1)
                for j in range(1, nv + 1):
                    ex, ey, ez = X[0, i1, j] - X[0, i0, j], X[1, i1, j] - X[1, i0, j], X[2, i1, j] - X[2, i0, j]
                    gx, gy, gz = X[0, i, j + 1] - X[0, i, j - 1], X[1, i, j + 1] - X[1, i, j - 1], X[2, i, j + 1] - X[2, i, j - 1]
                    nx, ny, nz = gy * ez - gz * ey, gz * ex - gx * ez, gx * ey - gy * ex
                    L = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
                    nx /= L; ny /= L; nz /= L
                    Nr[0, i, j] = nx; Nr[1, i, j] = ny; Nr[2, i, j] = nz
                    L = math.sqrt(ex * ex + ey * ey + ez * ez) + 1e-12
                    al = (wx * ex + wy * ey + wz * ez) / L
                    qd = max(ws2 - al * al, 0.0)
                    c_ = -(nx * wx + ny * wy + nz * wz) / math.sqrt(qd + 1e-6)
                    cp = (1.0 - 2.4 * (1.0 - c_ * c_) if c_ > 0.36 else -1.09) + 0.75      # the air inside sits at about -0.75
                    loc = gust * (1.0 + 0.5 * N.n3(X[0, i, j] / 0.09, X[1, i, j] / 0.09 + tm * 6.0, X[2, i, j] / 0.09, seed + 5))
                    q = -cp * aero * qd * loc - drag * (V[0, i, j] * nx + V[1, i, j] * ny + V[2, i, j] * nz)
                    W[0, i, j] = q * nx; W[1, i, j] = q * ny; W[2, i, j] = q * nz
            for c in range(nc):                            # body: positions at the start of the block and their velocity
                for a in range(3):
                    UA[c, a] = (capA[t, c, a] - capA[t - 1, c, a]) / T; UB[c, a] = (capB[t, c, a] - capB[t - 1, c, a]) / T
                    A[c, a] = capA[t - 1, c, a]; B[c, a] = capB[t - 1, c, a]
                a0, a1, a2 = A[c, 0], A[c, 1], A[c, 2]
                ux, uy, uz = B[c, 0] - a0, B[c, 1] - a1, B[c, 2] - a2
                iu = 1.0 / (ux * ux + uy * uy + uz * uz); q = 0
                for i in range(1, nu - 1):
                    for j in range(1, nv + 1):
                        qx, qy, qz = X[0, i, j] - a0, X[1, i, j] - a1, X[2, i, j] - a2
                        k = min(max((qx * ux + qy * uy + qz * uz) * iu, 0.0), 1.0)
                        qx -= k * ux; qy -= k * uy; qz -= k * uz
                        R = capR[c, 0] + (capR[c, 1] - capR[c, 0]) * k + thick + 0.004
                        if qx * qx + qy * qy + qz * qz < R * R:
                            near[c, q] = i * (nv + 2) + j; q += 1
                nn[c] = q
            for q in range(fine):
                k1 = (q + 1.0) / fine
                _ghost(X, nu, nv); _ghost(V, nu, nv)
                _forces(X, V, F, C, nu, nv, du, dv, dg, ku, kv, kd, kb, cr, Nr, visc, iq, left)
                for p in range(npair):                     # cloth against cloth: stiff only when closer than ds, and it loses energy
                    i, j = pa[p], pb[p]
                    ui, vi, uj, vj = i // nv, i % nv + 1, j // nv, j % nv + 1
                    dx, dy, dz = X[0, ui, vi] - X[0, uj, vj], X[1, ui, vi] - X[1, uj, vj], X[2, ui, vi] - X[2, uj, vj]
                    L2 = dx * dx + dy * dy + dz * dz
                    if L2 < ds * ds:
                        L = math.sqrt(L2) + 1e-9
                        w = kc * (ds / L - 1.0)
                        for a, d in ((0, dx), (1, dy), (2, dz)):
                            g = w * d - 4.0 * visc * (V[a, ui, vi] - V[a, uj, vj])
                            F[a, ui, vi] += g; F[a, uj, vj] -= g
                g = 1.0 - damp * dt
                for a, a0 in ((0, ax), (1, ay), (2, az)):
                    XA, VA, FA, WA = X[a], V[a], F[a], W[a]
                    for i in range(1, nu - 1):
                        im = dt / m[i]
                        for j in range(1, nv + 1):
                            VA[i, j] = (VA[i, j] + FA[i, j] * im + (WA[i, j] + a0) * dt) * g
                            XA[i, j] += VA[i, j] * dt
                for e in range(2):                         # the held rings
                    i = 0 if e == 0 else nu - 1
                    P = pin0 if e == 0 else pin1
                    for j in range(nv):
                        for a in range(3):
                            y0 = pinF[t - 1, e, a, 3] + pinF[t - 1, e, a, 0] * P[j, 0] + pinF[t - 1, e, a, 1] * P[j, 1] + pinF[t - 1, e, a, 2] * P[j, 2]
                            y1 = pinF[t, e, a, 3] + pinF[t, e, a, 0] * P[j, 0] + pinF[t, e, a, 1] * P[j, 1] + pinF[t, e, a, 2] * P[j, 2]
                            X[a, i, j + 1] = y0 + (y1 - y0) * k1; V[a, i, j + 1] = (y1 - y0) / T
                for c in range(nc):                        # the body: no way in, Coulomb friction along it
                    a0, a1, a2 = A[c, 0] + UA[c, 0] * k1 * T, A[c, 1] + UA[c, 1] * k1 * T, A[c, 2] + UA[c, 2] * k1 * T
                    ux, uy, uz = B[c, 0] + UB[c, 0] * k1 * T - a0, B[c, 1] + UB[c, 1] * k1 * T - a1, B[c, 2] + UB[c, 2] * k1 * T - a2
                    iu = 1.0 / (ux * ux + uy * uy + uz * uz)
                    for p in range(nn[c]):
                        i, j = near[c, p] // (nv + 2), near[c, p] % (nv + 2)
                        qx, qy, qz = X[0, i, j] - a0, X[1, i, j] - a1, X[2, i, j] - a2
                        k = min(max((qx * ux + qy * uy + qz * uz) * iu, 0.0), 1.0)
                        qx -= k * ux; qy -= k * uy; qz -= k * uz
                        R = capR[c, 0] + (capR[c, 1] - capR[c, 0]) * k + thick
                        L2 = qx * qx + qy * qy + qz * qz
                        if L2 < R * R and L2 > 1e-12:
                            L = math.sqrt(L2); pen = R - L
                            qx /= L; qy /= L; qz /= L
                            X[0, i, j] += pen * qx; X[1, i, j] += pen * qy; X[2, i, j] += pen * qz
                            rx = V[0, i, j] - UA[c, 0] * (1 - k) - UB[c, 0] * k
                            ry = V[1, i, j] - UA[c, 1] * (1 - k) - UB[c, 1] * k
                            rz = V[2, i, j] - UA[c, 2] * (1 - k) - UB[c, 2] * k
                            vn = rx * qx + ry * qy + rz * qz
                            if vn < 0.0:
                                tx, ty, tz = rx - vn * qx, ry - vn * qy, rz - vn * qz
                                vt = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
                                g2 = min(mu * -vn / vt, 1.0)
                                V[0, i, j] -= vn * qx + g2 * tx; V[1, i, j] -= vn * qy + g2 * ty; V[2, i, j] -= vn * qz + g2 * tz
        if out.shape[0] > f:
            for i in range(nu):
                for j in range(nv):
                    for a in range(3):
                        out[f, i * nv + j, a] = X[a, i, j + 1]
        w = 0.0
        for i in range(nu - 1):
            for j in range(1, nv + 1):
                w = max(w, math.sqrt((X[0, i, j] - X[0, i + 1, j]) ** 2 + (X[1, i, j] - X[1, i + 1, j]) ** 2 + (X[2, i, j] - X[2, i + 1, j]) ** 2) / du[i, j])
        worst = max(worst, w)
    return worst


class Tube:
    """Rest shape of a garment tube. s: ring positions along the rest length, c: circumference there,
    bend(s): how much longer the outside (v = 0) is than the middle; stiff(s, th): bending relative to plain fabric;
    crease(s, th): curvature the fabric remembers (1/m)."""

    def __init__(self, length, circ, h, bend=None, stiff=None, crease=None):
        self.nu = int(round(length / h)) + 1
        self.s = np.linspace(0, length, self.nu)
        self.c = circ(self.s)
        self.nv = int(round(self.c.mean() / h / 4)) * 4
        self.th = np.arange(self.nv) * 2 * np.pi / self.nv
        self.h = h
        ds = np.diff(self.s)[:, None]
        k = bend(0.5 * (self.s[1:] + self.s[:-1]))[:, None] if bend else 0.0
        self.du = np.ones((self.nu, self.nv)) * h; self.du[:-1] = ds * (1 + k * np.cos(self.th)[None])
        self.dv = self.c / self.nv
        S, Q = np.meshgrid(self.s, self.th, indexing="ij")
        self.kb = np.ones((self.nu, self.nv)) if stiff is None else stiff(S, Q)
        self.cr = np.zeros((self.nu, self.nv)) if crease is None else crease(S, Q)


def ghosted(a):
    return np.concatenate([a[:, -1:], a, a[:, :1]], 1)


def setup(T, dt, mass=0.18, B=2.5e-5, Y=300.0, shear=80.0, damp=1.0, zig=1100.0, mu=0.35, thick=0.0015, ds=0.80, aero=0.25, fine=8, give=1e4, left=1.0):
    """Fabric numbers to solver arrays. mass kg/m2, B bending stiffness N m, Y membrane stiffness N/m,
    zig = decay rate of grid-scale motion (1/s), aero = share of the full wind pressure, give = curvature (1/m) where the
    fabric gives way, left = share of the bending stiffness that remains in a crease. Returns the arguments of run
    that come from the fabric, plus the stability ratio dt * w_max / 2 (must stay below ~0.8)."""
    h = T.h
    du, dv = ghosted(T.du), T.dv
    dg = np.zeros((T.nu, T.nv + 2)); dc = 0.5 * (dv[1:] + dv[:-1])[:, None]
    dg[:-1, :-1] = np.sqrt((0.5 * (du[:-1, :-1] + du[:-1, 1:])) ** 2 + dc ** 2)
    ku = np.minimum(Y * dv[:, None] / du, Y * 1.1); kv = np.minimum(Y * h / dv, Y * 1.1)      # narrow cells: no stiffer and no lighter than square ones
    kb = B * ghosted(T.kb) / h ** 2
    cr = ghosted(T.cr) * h ** 2
    m = mass * h * np.maximum(dv, 0.95 * h)
    c = zig * mass * h * h / 8
    w2 = (4 * max(ku.max(), kv.max()) + 4 * shear + 64 * B * T.kb.max() / h ** 2) / m.min()
    par = np.array([dt / fine, damp, c, mu, thick, ds * h, aero * 0.5 * 1.05 / mass, float(fine), 0.5 * Y, 1.05 / mass, 1.0 / (give * h * h) ** 2, left])
    return (du, dv, dg, ku, kv, shear, kb, cr, m), par, 0.5 * dt / fine * np.sqrt(w2)
