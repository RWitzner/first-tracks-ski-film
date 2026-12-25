"""Light inside a cloud of snow dust, in the same linear units as the Cycles render.

Snow crystals hardly absorb light, so a dense cloud is white because photons bounce around in it. Three parts:
  1. the sun beam, attenuated through a deep shadow map; photons that were only deflected a little (up to NB small-angle
     scatterings) still count as beam, which gives the glow around the sun and the bright rims;
  2. sky light and light from the snow below, swept through the cloud along a set of directions;
  3. everything else as flux-limited diffusion on a coarse grid (white cores, soft blue shadow sides, translucent walls).
Phase function: W * HG(GF) + (1 - W) isotropic, the diffraction peak is left out (it does not change the direction).
"""
import math
import os
import numpy as np
from numba import njit, prange
from shared import config as C

_F = dict(fastmath=True, cache=True)
_P = dict(parallel=True, fastmath=True, cache=True)

W_F, G_F = 0.88, 0.85               # forward lobe
G_EFF = W_F * G_F                   # mean cosine
NB = 6                              # beam orders
ALB = 0.93                          # snow on the ground
K_SOFT = 0.75 * (1 - 0.85) * (1 - 0.8 * ALB)      # diffuse transmission 1 / (1 + K tau) over snow, which returns most of what the cloud sends back down
GAIN = 1.12                         # diffusion loses about a tenth against a path tracer
SUN_E = 149.93 * np.array([1.0, 0.8293, 0.6094])        # irradiance of the sun lamp (bl.SUN_STRENGTH x SUN_COLOR)
SUN_M = SUN_E * np.array([0.97, 1.03, 1.13])             # the same for fine mist: a thin veil before dark trees must read white, not beige
SUN_GAIN = 0.64                     # the sun's strength inside the cloud: in real helmet films a cloud is never brighter than the sunlit snow round it (a full one here was 1.7 times)
SHADE = np.array([0.91, 1.0, 1.10], np.float32)         # diffuse light where the sun does not reach: a little cooler than the numbers say, so that it reads as shaded snow and never as dust
SUN = C.SUN_DIR / np.linalg.norm(C.SUN_DIR)


class Sky:
    """Radiance of the clear sky per direction (assets/spray_sky.npz, measured from Blender's sky)."""

    def __init__(self):
        z = np.load(os.path.join(C.ASSETS, "spray_sky.npz")); self.rad = z["rad"].astype(np.float64); self.E_up = z["E_up"]

    def __call__(self, d):
        el = np.degrees(np.arcsin(np.clip(d[2], -1, 1))); az = np.degrees(np.arctan2(d[0], d[1]))
        i = np.clip(el / 5 - 0.5, 0, 16.999); j = ((az + 180) / 5 - 0.5) % 72
        i0, j0 = int(i), int(j); fi, fj = i - i0, j - j0; j1 = (j0 + 1) % 72; j0 %= 72; R = self.rad
        return (R[i0, j0] * (1 - fj) + R[i0, j1] * fj) * (1 - fi) + (R[i0 + 1, j0] * (1 - fj) + R[i0 + 1, j1] * fj) * fi


def directions():
    """Directions light arrives from, with solid angles: rings above and below the horizon."""
    out = []
    edges = [-90, -50, -18, 0, 14, 32, 55, 90]; nums = [3, 6, 8, 10, 8, 6, 4]
    for a, b, n in zip(edges[:-1], edges[1:], nums):
        sa, sb = math.sin(math.radians(a)), math.sin(math.radians(b)); s = 0.5 * (sa + sb); c = math.sqrt(max(0.0, 1 - s * s))
        for k in range(n):
            az = 2 * math.pi * (k + 0.37 * (a / 37.0 % 1.0) + 0.21) / n
            out.append((c * math.sin(az), c * math.cos(az), s, 2 * math.pi * (sb - sa) / n))
    return np.array(out)


DIRS = directions()


# --- sun: deep shadow map -------------------------------------------------------------------------------------

def sun_axes():
    w = SUN; u = np.cross([0.0, 0.0, 1.0], w); u /= np.linalg.norm(u); v = np.cross(w, u)
    return u, v, w


SU, SV, SW = sun_axes()


@njit(**_P)
def _sun_deposit(p, a, s, box, res, resw, out):
    """Quadratic B-spline deposit of cross-sections (m2) into optical depth per layer. Points must be sorted into slabs
    along u by the caller through `box` (u0, v0, w1) with w measured from the sun side."""
    nu, nv, nw = out.shape
    ns = nu // 8 + 1
    n = len(p)
    cnt = np.zeros(ns + 1, np.int64); sl = np.empty(n, np.int32)
    for i in range(n):
        q = min(max(int((p[i, 0] - box[0]) / res) // 8, 0), ns - 1); sl[i] = q; cnt[q + 1] += 1
    for i in range(ns):
        cnt[i + 1] += cnt[i]
    pos = cnt[:-1].copy(); o = np.empty(n, np.int64)
    for i in range(n):
        o[pos[sl[i]]] = i; pos[sl[i]] += 1
    k0 = 1.0 / (res * res)
    for c in range(2):
        for h in prange((ns + 1) // 2):
            b = 2 * np.int64(h) + c
            if b >= ns:
                continue
            for e in range(cnt[b], cnt[b + 1]):
                i = o[e]
                x = (p[i, 0] - box[0]) / res; y = (p[i, 1] - box[1]) / res; z = (box[2] - p[i, 2]) / resw - 0.5
                iu = int(x); iv = int(y); iw = int(math.floor(z)); fw = z - iw
                if iu < 1 or iu >= nu - 1 or iv < 1 or iv >= nv - 1 or iw < 0 or iw >= nw - 1:
                    continue
                fx = x - iu - 0.5; fy = y - iv - 0.5
                wx = (0.5 * (0.5 - fx) ** 2, 0.75 - fx * fx, 0.5 * (0.5 + fx) ** 2)
                wy = (0.5 * (0.5 - fy) ** 2, 0.75 - fy * fy, 0.5 * (0.5 + fy) ** 2)
                w = a[i] * k0
                for q in range(3):
                    for r in range(3):
                        t = w * wx[q] * wy[r]
                        out[iu - 1 + q, iv - 1 + r, iw] += t * (1 - fw); out[iu - 1 + q, iv - 1 + r, iw + 1] += t * fw


@njit(**_P)
def _cumw(a):
    for i in prange(a.shape[0]):
        for j in range(a.shape[1]):
            s = 0.0
            for k in range(a.shape[2]):
                q = a[i, j, k]
                a[i, j, k] = s + 0.5 * q        # optical depth at the middle of the layer
                s += q


@njit(inline="always", **_F)
def sun_tau(T, box, res, resw, u, v, w):
    x = (u - box[0]) / res - 0.5; y = (v - box[1]) / res - 0.5; z = (box[2] - w) / resw - 0.5
    nu, nv, nw = T.shape
    if x < 0 or y < 0 or x >= nu - 1 or y >= nv - 1 or z < 0:
        return 0.0
    if z > nw - 1.001:
        z = nw - 1.001
    i = int(x); j = int(y); k = int(z); fx = x - i; fy = y - j; fz = z - k
    a = (T[i, j, k] * (1 - fx) + T[i + 1, j, k] * fx) * (1 - fy) + (T[i, j + 1, k] * (1 - fx) + T[i + 1, j + 1, k] * fx) * fy
    b = (T[i, j, k + 1] * (1 - fx) + T[i + 1, j, k + 1] * fx) * (1 - fy) + (T[i, j + 1, k + 1] * (1 - fx) + T[i + 1, j + 1, k + 1] * fx) * fy
    return a + fz * (b - a)


@njit(inline="always", **_F)
def hg(g, c):
    d = 1.0 + g * g - 2.0 * g * c
    return (1.0 - g * g) / (12.566370614 * d * math.sqrt(d))


@njit(inline="always", **_F)
def beam_source(tau, c):
    """In-scattered radiance per unit sun irradiance for scattering angle cosine c at optical depth tau."""
    p = math.exp(-tau); s = 0.0; g = G_F; x = W_F * tau
    for n in range(NB):
        s += p * (W_F * hg(g, c) + (1 - W_F) * 0.0795774715)
        p *= x / (n + 1); g *= G_F
    return s


@njit(inline="always", **_F)
def beam_loss(tau):
    """Energy that leaves the beam orders per unit optical depth, and what is left of the beam."""
    p = math.exp(-tau); b = 0.0; x = W_F * tau; last = 0.0
    for n in range(NB):
        b += p; last = p
        p *= x / (n + 1)
    return (1 - W_F) * b + W_F * last, b


# --- the coarse grid ---------------------------------------------------------------------------------------------

@njit(**_P)
def _grid_deposit(p, a, org, h, out):
    """Trilinear deposit of cross-sections into extinction (1/m)."""
    nx, ny, nz = out.shape
    ns = nx // 4 + 1; n = len(p)
    cnt = np.zeros(ns + 1, np.int64); sl = np.empty(n, np.int32)
    for i in range(n):
        q = min(max(int((p[i, 0] - org[0]) / h - 0.5) // 4, 0), ns - 1); sl[i] = q; cnt[q + 1] += 1
    for i in range(ns):
        cnt[i + 1] += cnt[i]
    pos = cnt[:-1].copy(); o = np.empty(n, np.int64)
    for i in range(n):
        o[pos[sl[i]]] = i; pos[sl[i]] += 1
    iv = 1.0 / (h * h * h)
    for c in range(2):
        for s in prange((ns + 1) // 2):
            b = 2 * np.int64(s) + c
            if b >= ns:
                continue
            for e in range(cnt[b], cnt[b + 1]):
                i = o[e]
                x = (p[i, 0] - org[0]) / h - 0.5; y = (p[i, 1] - org[1]) / h - 0.5; z = (p[i, 2] - org[2]) / h - 0.5
                ix = int(math.floor(x)); iy = int(math.floor(y)); iz = int(math.floor(z))
                if ix < 0 or iy < 0 or iz < 0 or ix >= nx - 1 or iy >= ny - 1 or iz >= nz - 1:
                    continue
                fx = x - ix; fy = y - iy; fz = z - iz; w = a[i] * iv
                for q in range(2):
                    for r in range(2):
                        t = w * (fx if q else 1 - fx) * (fy if r else 1 - fy)
                        out[ix + q, iy + r, iz] += t * (1 - fz); out[ix + q, iy + r, iz + 1] += t * fz


@njit(**_P)
def _sweep(sr, gnd, Lg, d, Lsky, Lterr, dom, h, J, Gf):
    """Carry radiance arriving from direction d (pointing at the source) through the grid; accumulate mean radiance and
    flux. sr = reduced extinction, gnd = 1 below the snow, Lg (nx, ny, 3) = radiance of the snow."""
    nx, ny, nz = sr.shape
    n = (nx, ny, nz)
    # march along the dominant axis, starting at the side the light comes from
    A = dom; B = (A + 1) % 3; Cc = (A + 2) % 3
    na, nb, nc = n[A], n[B], n[Cc]
    sgn = 1 if d[A] > 0 else -1
    ob = d[B] / abs(d[A]); oc = d[Cc] / abs(d[A]); dl = h / abs(d[A])
    prev = np.empty((nb, nc, 3), np.float32); cur = np.empty((nb, nc, 3), np.float32)
    ps = np.zeros((nb, nc), np.float32)
    for b in range(nb):
        for c in range(nc):
            for q in range(3):
                prev[b, c, q] = Lsky[q]
    wq = d[3]
    for m in range(na):
        a = na - 1 - m if sgn > 0 else m
        for b_ in prange(nb):
            b = np.int64(b_)
            for c in range(nc):
                i = a if A == 0 else (b if B == 0 else c); j = a if A == 1 else (b if B == 1 else c); k = a if A == 2 else (b if B == 2 else c)
                if gnd[i, j, k]:
                    for q in range(3):
                        cur[b, c, q] = Lg[i, j, q]
                    continue
                s = sr[i, j, k]
                y = b + ob; z = c + oc
                r0 = r1 = r2 = 0.0; s2 = 0.0
                if m == 0 or y < 0 or z < 0 or y > nb - 1 or z > nc - 1:
                    r0, r1, r2 = Lterr[0], Lterr[1], Lterr[2]
                    s2 = 0.0
                else:
                    b0 = min(int(y), nb - 2); c0 = min(int(z), nc - 2); fy = y - b0; fz = z - c0
                    w00 = (1 - fy) * (1 - fz); w01 = (1 - fy) * fz; w10 = fy * (1 - fz); w11 = fy * fz
                    r0 = w00 * prev[b0, c0, 0] + w01 * prev[b0, c0 + 1, 0] + w10 * prev[b0 + 1, c0, 0] + w11 * prev[b0 + 1, c0 + 1, 0]
                    r1 = w00 * prev[b0, c0, 1] + w01 * prev[b0, c0 + 1, 1] + w10 * prev[b0 + 1, c0, 1] + w11 * prev[b0 + 1, c0 + 1, 1]
                    r2 = w00 * prev[b0, c0, 2] + w01 * prev[b0, c0 + 1, 2] + w10 * prev[b0 + 1, c0, 2] + w11 * prev[b0 + 1, c0 + 1, 2]
                    s2 = w00 * ps[b0, c0] + w01 * ps[b0, c0 + 1] + w10 * ps[b0 + 1, c0] + w11 * ps[b0 + 1, c0 + 1]
                e = math.exp(-0.5 * dl * (s + s2))
                r0 *= e; r1 *= e; r2 *= e
                cur[b, c, 0] = r0; cur[b, c, 1] = r1; cur[b, c, 2] = r2
                J[i, j, k, 0] += wq * r0; J[i, j, k, 1] += wq * r1; J[i, j, k, 2] += wq * r2
                # flux points away from the source
                for ax in range(3):
                    Gf[i, j, k, ax, 0] -= wq * r0 * d[ax]; Gf[i, j, k, ax, 1] -= wq * r1 * d[ax]; Gf[i, j, k, ax, 2] -= wq * r2 * d[ax]
        for b_ in prange(nb):
            b = np.int64(b_)
            for c in range(nc):
                i = a if A == 0 else (b if B == 0 else c); j = a if A == 1 else (b if B == 1 else c); k = a if A == 2 else (b if B == 2 else c)
                ps[b, c] = sr[i, j, k] if not gnd[i, j, k] else 0.0
                for q in range(3):
                    prev[b, c, q] = cur[b, c, q]


@njit(inline="always", **_F)
def _cond(pa, pb, sa, sb, h):
    """Conductance between two cells: flux-limited diffusion (Levermore-Pomraning)."""
    s = 0.5 * (sa + sb) + 1e-4
    m = 0.5 * (pa + pb) + 1e-9
    R = abs(pa - pb) / (h * s * m)
    lam = (2.0 + R) / (6.0 + 3.0 * R + R * R)
    return min(lam / (s * h), 4.0)


@njit(**_P)
def _solve(phi, Q, sr, gnd, h, outer, inner, om):
    """Red-black SOR for div F = Q, F = -D grad phi, light escapes at the open sides, snow reflects it."""
    nx, ny, nz, _ = phi.shape
    kx = np.zeros((nx + 1, ny, nz), np.float32); ky = np.zeros((nx, ny + 1, nz), np.float32); kz = np.zeros((nx, ny, nz + 1), np.float32)
    for it in range(outer):
        for i_ in prange(nx + 1):
            i = np.int64(i_)
            for j in range(ny + 1):
                for k in range(nz + 1):
                    if j < ny and k < nz:
                        if i == 0 or i == nx:
                            kx[i, j, k] = 0.5
                        elif gnd[i - 1, j, k] or gnd[i, j, k]:
                            kx[i, j, k] = 0.0
                        else:
                            kx[i, j, k] = _cond(phi[i - 1, j, k, 1], phi[i, j, k, 1], sr[i - 1, j, k], sr[i, j, k], h)
                    if i < nx and k < nz:
                        if j == 0 or j == ny:
                            ky[i, j, k] = 0.5
                        elif gnd[i, j - 1, k] or gnd[i, j, k]:
                            ky[i, j, k] = 0.0
                        else:
                            ky[i, j, k] = _cond(phi[i, j - 1, k, 1], phi[i, j, k, 1], sr[i, j - 1, k], sr[i, j, k], h)
                    if i < nx and j < ny:
                        if k == 0 or k == nz:
                            kz[i, j, k] = 0.5
                        elif gnd[i, j, k - 1] or gnd[i, j, k]:
                            kz[i, j, k] = 0.0
                        else:
                            kz[i, j, k] = _cond(phi[i, j, k - 1, 1], phi[i, j, k, 1], sr[i, j, k - 1], sr[i, j, k], h)
        for s in range(2 * inner):
            c = s & 1
            for i_ in prange(nx):
                i = np.int64(i_)
                for j in range(ny):
                    for k in range((i + j + c) & 1, nz, 2):
                        if gnd[i, j, k]:
                            continue
                        a0, a1, b0, b1, c0, c1 = kx[i, j, k], kx[i + 1, j, k], ky[i, j, k], ky[i, j + 1, k], kz[i, j, k], kz[i, j, k + 1]
                        d = 1.0 / (a0 + a1 + b0 + b1 + c0 + c1 + 1e-6)
                        for q in range(3):
                            v = Q[i, j, k, q] * h
                            if i > 0:
                                v += a0 * phi[i - 1, j, k, q]
                            if i < nx - 1:
                                v += a1 * phi[i + 1, j, k, q]
                            if j > 0:
                                v += b0 * phi[i, j - 1, k, q]
                            if j < ny - 1:
                                v += b1 * phi[i, j + 1, k, q]
                            if k > 0:
                                v += c0 * phi[i, j, k - 1, q]
                            if k < nz - 1:
                                v += c1 * phi[i, j, k + 1, q]
                            phi[i, j, k, q] += om * (v * d - phi[i, j, k, q])
    return kx, ky, kz


@njit(**_P)
def _flux(phi, kx, ky, kz, F):
    nx, ny, nz, _ = phi.shape
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz):
                for q in range(3):
                    p = phi[i, j, k, q]
                    l = kx[i, j, k] * ((phi[i - 1, j, k, q] if i > 0 else 0.0) - p); r = kx[i + 1, j, k] * (p - (phi[i + 1, j, k, q] if i < nx - 1 else 0.0))
                    F[i, j, k, 0, q] = 0.5 * (l + r)
                    l = ky[i, j, k] * ((phi[i, j - 1, k, q] if j > 0 else 0.0) - p); r = ky[i, j + 1, k] * (p - (phi[i, j + 1, k, q] if j < ny - 1 else 0.0))
                    F[i, j, k, 1, q] = 0.5 * (l + r)
                    l = kz[i, j, k] * ((phi[i, j, k - 1, q] if k > 0 else 0.0) - p); r = kz[i, j, k + 1] * (p - (phi[i, j, k + 1, q] if k < nz - 1 else 0.0))
                    F[i, j, k, 2, q] = 0.5 * (l + r)


@njit(**_P)
def _down(a, o):
    nx, ny, nz = o.shape[:3]
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                for q in range(o.shape[3]):
                    s = 0.0
                    for x in (2 * i, 2 * i + 1):
                        for y in (2 * j, 2 * j + 1):
                            for z in (2 * k, 2 * k + 1):
                                s += a[x, y, z, q]
                    o[i, j, k, q] = 0.125 * s


@njit(**_P)
def _up(a, o):
    nx, ny, nz = o.shape[:3]; mx, my, mz = a.shape[:3]
    for i in prange(nx):
        x = min(max(np.int64(i) * 0.5 - 0.25, 0.0), mx - 1.001); i0 = int(x); fx = x - i0
        for j in range(ny):
            y = min(max(j * 0.5 - 0.25, 0.0), my - 1.001); j0 = int(y); fy = y - j0
            for k in range(nz):
                z = min(max(k * 0.5 - 0.25, 0.0), mz - 1.001); k0 = int(z); fz = z - k0
                for q in range(3):
                    s = 0.0
                    for a_ in range(2):
                        for b in range(2):
                            for c in range(2):
                                s += (fx if a_ else 1 - fx) * (fy if b else 1 - fy) * (fz if c else 1 - fz) * a[i0 + a_, j0 + b, k0 + c, q]
                    o[i, j, k, q] = s


@njit(**_P)
def _beam_on_grid(T, box, res, resw, org, h, vis, sr, gnd, su, sv, sw, E, Q, kmf):
    """Source of the diffuse light from the sun beam (geometric extinction = sr * kmf)."""
    nx, ny, nz = sr.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if sr[i, j, k] <= 1e-6 or gnd[i, j, k]:
                    continue
                x = org[0] + (i + 0.5) * h; y = org[1] + (j + 0.5) * h; z = org[2] + (k + 0.5) * h
                t = sun_tau(T, box, res, resw, x * su[0] + y * su[1] + z * su[2], x * sv[0] + y * sv[1] + z * sv[2], x * sw[0] + y * sw[1] + z * sw[2])
                l, _ = beam_loss(t)
                for q in range(3):
                    Q[i, j, k, q] += sr[i, j, k] * kmf * l * E[q] * vis[i, j, k]


class Cloud:
    """All light quantities of one frame. Positions are world coordinates relative to `eye` in metres."""

    def __init__(self, pos, area, eye, ground, sunvis=None, sky=None, sky_scale=1.0, cell=0.10, sun_res=0.025, sun_layer=0.15, max_cells=2.6e6, soft=0.8, bounce=0.8):
        """pos (n, 3), area (n,) = scattering cross-section in m2 of every sample point; ground(x, y) -> snow height."""
        self.eye = np.asarray(eye, float); self.sky = sky or Sky(); self.vis_fn = sunvis
        self.empty = len(pos) == 0; self.soft = soft; self.bounce = bounce      # soft light in the shadow: for surfaces / for the snow that lights the cloud from below
        # --- sun map, snapped to absolute cells so nothing shimmers between frames
        eu, ev, ew = float(self.eye @ SU), float(self.eye @ SV), float(self.eye @ SW)
        if self.empty:
            pos = np.zeros((1, 3)); area = np.zeros(1)
        q = np.stack([pos @ SU, pos @ SV, pos @ SW], -1)
        res, resw = sun_res, sun_layer
        ext = q.max(0) - q.min(0)
        res *= max(1.0, math.ceil(max(ext[0], ext[1]) / res / 1100.0)); resw *= max(1.0, math.ceil(ext[2] / resw / 200.0))
        u0 = math.floor((q[:, 0].min() + eu) / res - 3) * res - eu; v0 = math.floor((q[:, 1].min() + ev) / res - 3) * res - ev
        w1 = math.ceil((q[:, 2].max() + ew) / resw + 1) * resw - ew
        nu = int((q[:, 0].max() - u0) / res) + 4; nv = int((q[:, 1].max() - v0) / res) + 4; nw = int((w1 - q[:, 2].min()) / resw) + 3
        self.T = np.zeros((nu, nv, nw), np.float32); self.box = np.array([u0, v0, w1]); self.res, self.resw = res, resw
        _sun_deposit(q, np.asarray(area, np.float64), 0.0, self.box, res, resw, self.T)
        _cumw(self.T)
        q = max(int(round(0.10 / res)), 1); g = max(0.36 / (q * res), 0.5); a = int(math.ceil(3 * g)); D = np.zeros((nu // q + 1 + 2 * a, nv // q + 1 + 2 * a, nw), np.float32)
        _soft_map(self.T, q, a, K_SOFT, D); self.D = _blur2(D, g); self.boxD = np.array([u0 - a * q * res, v0 - a * q * res, w1]); self.resD = q * res
        # --- coarse grid
        lo, hi = pos.min(0) - 0.35, pos.max(0) + 0.35
        h = cell
        while np.prod((hi - lo) / h + 2) > max_cells:
            h *= 1.25
        org = np.floor((lo + self.eye) / h) * h - self.eye; n = np.ceil((hi - org) / h).astype(int) + 1
        n = np.maximum((n + 3) // 4 * 4, 8); self.h, self.org, self.n = h, org, n
        sg = np.zeros(tuple(n), np.float32); _grid_deposit(pos, np.asarray(area, np.float64), org, h, sg)
        self.sg = sg; sr = (1.0 - G_EFF) * sg
        x = org[0] + (np.arange(n[0]) + 0.5) * h; y = org[1] + (np.arange(n[1]) + 0.5) * h; z = org[2] + (np.arange(n[2]) + 0.5) * h
        XX, YY = np.meshgrid(x, y, indexing="ij")
        gz = np.asarray(ground(XX + self.eye[0], YY + self.eye[1])) - self.eye[2]
        gnd = (z[None, None, :] < gz[:, :, None]).astype(np.uint8)
        gx = np.gradient(gz, h, axis=0); gy = np.gradient(gz, h, axis=1); nn = np.stack([-gx, -gy, np.ones_like(gz)], -1); nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
        self.normal = nn.reshape(-1, 3).mean(0); self.normal /= np.linalg.norm(self.normal)
        # sunlight on the snow below, shaded by trees and by the cloud itself
        gp = np.stack([XX, YY, gz + 0.02], -1).reshape(-1, 3)
        vg = self._vis(gp).reshape(gz.shape)
        tg = self.sun_T(gp + self.eye, soft=self.bounce).reshape(gz.shape)
        skyd = self.sky.E_up * sky_scale
        Lg = ALB / math.pi * (np.clip(nn @ SUN, 0, None) * vg * tg)[:, :, None] * SUN_E + ALB / math.pi * skyd
        self.Lg_mean = Lg.reshape(-1, 3).mean(0)
        # in the shade of trees the snow under the cloud only has the skylight that gets through it unscattered: the rest is in the cloud already
        Lg = Lg - (ALB / math.pi * (1.0 - vg) * (1.0 - np.exp(-1.5 * h * sr.sum(2))))[:, :, None] * skyd
        # what the open sides see: sky above the slope, snow below it
        J = np.zeros(tuple(n) + (3,), np.float32); Gf = np.zeros(tuple(n) + (3, 3), np.float32)
        if not self.empty:
            for d in DIRS:
                up = float(d[:3] @ self.normal)
                far = 0.55 * self.Lg_mean
                Ls = (self.sky(d[:3]) if d[2] > 0 else far) * sky_scale
                if d[2] > 0:
                    k = np.clip((np.degrees(math.asin(d[2])) - 2.0) / 9.0, 0, 1); Ls = Ls * k + far * (1 - k)
                Lt = Ls if up > 0.05 else self.Lg_mean
                _sweep(sr, gnd, Lg.astype(np.float32), d, np.asarray(Lt, np.float64), np.asarray(Lt, np.float64), int(np.argmax(np.abs(d[:3]))), h, J, Gf)
        # --- diffusion: sources are the sun beam and the swept light
        vis = np.ones(tuple(n), np.float32)
        if sunvis is not None and not self.empty:
            m = sg > 1e-5
            pts = np.argwhere(m) * h + org + 0.5 * h
            vis[m] = self._vis(pts); vis = _spread(vis, m.astype(np.uint8))
        self.vis = vis
        Q = J * sr[..., None]
        _beam_on_grid(self.T, self.box, res, resw, org, h, vis, sr, gnd, SU, SV, SW, SUN_M * SUN_GAIN, Q, 1.0 / (1.0 - G_EFF))
        phi = np.zeros_like(J)
        if not self.empty:
            c = tuple(k // 2 for k in n); q2 = np.zeros(c + (3,), np.float32); s2 = np.zeros(c + (1,), np.float32); g2 = np.zeros(c + (1,), np.float32); p2 = np.zeros_like(q2)
            _down(Q, q2); _down(sr[..., None], s2); _down(gnd[..., None].astype(np.float32), g2)
            p2[:] = 0.5 * q2.max()
            _solve(p2, q2, s2[..., 0], (g2[..., 0] > 0.6).astype(np.uint8), 2 * h, 6, 14, 1.6)
            _up(p2, phi)
            k = _solve(phi, Q, sr, gnd, h, 4, 7, 1.45)
            F = np.zeros_like(Gf); _flux(phi, *k, F)
            Gf += F
        k = np.zeros(tuple(n), np.float32)
        if not self.empty:
            m = sg > 1e-5; k[m] = 1.0 - vis[m] * self.sun_T(np.argwhere(m) * h + org + 0.5 * h + self.eye, soft=0.0); k = _spread(k, m.astype(np.uint8))
        k = 1.0 + np.clip(k, 0, 1)[..., None] * (SHADE - 1.0)
        self.J = (phi + J) * GAIN * k    # fluence (integral of radiance over all directions)
        self.G = Gf * GAIN * k[..., None, :]                 # flux
        self.gnd = gnd

    def face_shot(self, share, lift, lean):
        """The lens is in dense dust: the diffuse light round it (1.6 m) is raised by `lift` and leans towards the sun by `lean`."""
        x = [self.org[a] + (np.arange(self.n[a]) + 0.5) * self.h for a in range(3)]
        w = share * np.exp(-(x[0][:, None, None] ** 2 + x[1][None, :, None] ** 2 + x[2][None, None, :] ** 2) / 2.6)[..., None].astype(np.float32)
        self.J = self.J * (1.0 + lift * w); self.G = self.G * (1.0 + lift * w[..., None])
        for a in range(3):
            self.G[..., a, :] -= (lean * SUN[a] * w * self.J).astype(self.G.dtype)

    def _vis(self, p):
        if self.vis_fn is None:
            return np.ones(len(p), np.float32)
        return np.clip(np.asarray(self.vis_fn(p + self.eye), np.float32), 0, 1)

    def sun_T(self, points, spread=0.10, soft=None, parts=False):
        """Share of the sun's light that still reaches world points behind the cloud. Light that was deflected only a
        little still arrives (ragged, close to the outline of the cloud); of the rest, ice absorbs nothing: it comes out
        below as soft light, T = 1 / (1 + 0.75 (1 - g) tau) for a slab, more over snow, which sends what comes back up
        down again. soft = the share of that which does not spread out of the way (0 = the beam alone).
        parts=True returns the two apart: the beam casts sharp shadows, the soft light does not."""
        p = np.asarray(points, np.float64).reshape(-1, 3) - self.eye
        b, q = _sunT(p, self.T, self.box, self.res, self.resw, SU, SV, SW, spread, self.D, self.boxD, self.resD, float(self.soft if soft is None else soft)); sh = np.shape(points)[:-1]
        return (b.reshape(sh), q.reshape(sh)) if parts else (b + q).reshape(sh)


@njit(**_P)
def _spread(v, m):
    """Give empty cells next to the cloud the visibility of their neighbours."""
    nx, ny, nz = v.shape; o = v.copy()
    for i_ in prange(nx):
        i = np.int64(i_)
        for j in range(ny):
            for k in range(nz):
                if m[i, j, k]:
                    continue
                s = 0.0; c = 0
                for a in range(max(i - 1, 0), min(i + 2, nx)):
                    for b in range(max(j - 1, 0), min(j + 2, ny)):
                        for e in range(max(k - 1, 0), min(k + 2, nz)):
                            if m[a, b, e]:
                                s += v[a, b, e]; c += 1
                if c:
                    o[i, j, k] = s / c
    return o


@njit(**_P)
def _soft_map(T, q, a, k, D):
    """1 - the diffuse transmission, averaged over q x q cells, with a empty cells all round."""
    nu, nv, nw = T.shape
    for i_ in prange(D.shape[0]):
        i = np.int64(i_) - a
        for j in range(-a, D.shape[1] - a):
            for w in range(nw):
                s = 0.0
                for x in range(max(i * q, 0), min((i + 1) * q, nu)):
                    for y in range(max(j * q, 0), min((j + 1) * q, nv)):
                        s += 1.0 - 1.0 / (1.0 + k * T[x, y, w])
                D[i + a, j + a, w] = s / (q * q)


@njit(**_P)
def _blur1(D, g, O):
    r = int(3 * g) + 1; n = D.shape[0]; w = np.exp(-0.5 * (np.arange(-r, r + 1) / g) ** 2); w /= w.sum()
    for i_ in prange(n):
        i = np.int64(i_)
        for a in range(max(i - r, 0), min(i + r + 1, n)):
            O[i] += w[a - i + r] * D[a]


def _blur2(D, g):
    for _ in range(2):
        O = np.zeros_like(D); _blur1(D, g, O); D = np.ascontiguousarray(O.transpose(1, 0, 2))
    return D


@njit(**_P)
def _sunT(p, T, box, res, resw, su, sv, sw, spread, D, boxD, resD, soft):
    n = len(p); o = np.ones(n, np.float32); q = np.zeros(n, np.float32)
    # 12 taps on a disc that widens with the distance behind the cloud
    ang = 2.399963
    for i in prange(n):
        u = p[i, 0] * su[0] + p[i, 1] * su[1] + p[i, 2] * su[2]; v = p[i, 0] * sv[0] + p[i, 1] * sv[1] + p[i, 2] * sv[2]; w = p[i, 0] * sw[0] + p[i, 1] * sw[1] + p[i, 2] * sw[2]
        if u < boxD[0] or v < boxD[1] or u > boxD[0] + D.shape[0] * resD or v > boxD[1] + D.shape[1] * resD or w > box[2]:
            continue
        s = 0.0
        for k in range(12):
            r = spread * math.sqrt((k + 0.5) / 12.0) * 2.0; a = k * ang
            t = sun_tau(T, box, res, resw, u + r * math.cos(a), v + r * math.sin(a), w)
            _, b = beam_loss(t)
            s += b
        s /= 12.0
        if soft > 0:
            q[i] = soft * max(1.0 - sun_tau(D, boxD, resD, resw, u, v, w) - s, 0.0)
        o[i] = s
    return o, q
