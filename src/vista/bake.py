"""Turns the height grids into what the renderer needs, seen from the ski run:
  assets/vista_color.png, vista_normal.png   log-polar surface maps (about half a pixel per texel in the film)
  assets/vista_mesh.npz                      adaptive right-triangulated mesh, error measured in film pixels
Runs in plain Python:  python src/vista/bake.py [maps] [mesh]"""
import math
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                                  # noqa: E402
from numba import njit, prange                      # noqa: E402
import vista                                        # noqa: E402
from vista import sim as S                          # noqa: E402
from shared import noise as N, slope as SL, config as C     # noqa: E402

F = dict(fastmath=True, cache=True)
CX, CY = 0.0, 130.0                 # pole of the map: the middle of the run
R0, R1 = 300.0, 82000.0
NU, NV = 8192, 6144                 # texels: azimuth, distance
NM = 8192                           # cells per side of the triangulation lattice
R_TREES = 7600.0                    # real trees inside, painted forest outside (fades over the last 1200 m)
REFF = 7.4e6                        # earth radius with refraction
F_PX = 640.0
A = C.ASSETS
T0 = time.time()

# eye points along the film, for deciding what can be seen (x, y, height above the snow)
EYES = np.array([(0.0, -0.6, 1.8), (0.0, 20.0, 1.8), (-8.0, 60.0, 1.8), (6.0, 90.0, 1.8), (-6.0, 130.0, 1.8), (5.0, 170.0, 1.8),
                 (0.0, 215.0, 1.8), (0.0, 262.0, 1.8)])


def log(*a):
    print("[%6.1f]" % (time.time() - T0), *a, flush=True)


# --- map projection ---------------------------------------------------------------------------------------------------

def tables(n=20001):
    """Azimuth (radians from +Y towards +X) and distance as functions of the map coordinates u, v in 0..1."""
    a = np.linspace(-math.pi, math.pi, n)
    d = np.degrees(a)
    w = 0.22 + 0.78 * np.clip((d + 124) / 14, 0, 1) * np.clip((136 - d) / 14, 0, 1)
    cu = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]))]); cu /= cu[-1]
    l = np.linspace(math.log(R0), math.log(R1), n)
    r = np.exp(l)
    k = np.interp(np.log(r), np.log([300, 900, 2200, 3200, 7500, 14000, 30000, 82000]), [1.9, 1.5, 1.15, 1.0, 1.0, 1.5, 2.2, 3.0])
    cv = np.concatenate([[0], np.cumsum(0.5 * (1 / k[1:] + 1 / k[:-1]))]); cv /= cv[-1]
    m = 4097
    t = np.linspace(0, 1, m)
    return np.interp(t, cu, a), np.exp(np.interp(t, cv, l))


def uv_of(x, y):
    """Map coordinates of world points (for attributes on trees etc.)."""
    ta, tr = tables()
    t = np.linspace(0, 1, len(ta))
    dx, dy = np.asarray(x) - CX, np.asarray(y) - CY
    return np.interp(np.arctan2(dx, dy), ta, t), np.interp(np.hypot(dx, dy), tr, t)


@njit(inline="always", **F)
def _lut(tab, t):
    p = t * (tab.size - 1)
    i = min(max(int(p), 0), tab.size - 2)
    return tab[i] + (p - i) * (tab[i + 1] - tab[i])


# --- the surface at one point ---------------------------------------------------------------------------------------------

@njit(**F)
def level_size(lev, shapes, x, y):
    """Cell size of the grid that rules at this point."""
    s = 0.0; left = 1.0
    for k in range(4):
        if k == 3:
            w = 1.0
        else:
            u = (x - lev[k, 0]) / lev[k, 2]; v = (y - lev[k, 1]) / lev[k, 2]
            e = min(min(u, shapes[k, 1] - 1.0 - u), min(v, shapes[k, 0] - 1.0 - v)) - 3.0
            w = N.smoothstep(0.0, vista.MARGIN, e)
        s += left * w * lev[k, 2]; left *= 1.0 - w
        if left <= 0.0:
            break
    return s


@njit(**F)
def snap2(x, y, w, octaves, gain, seed):
    """Noise whose finest wavelength follows w in octave steps, blended, so it never streaks along the map's rays."""
    k = math.log2(max(w, 0.5)); i = math.floor(k); f = k - i
    a = 2.0 ** (i + 1); s = 0.0; g = 1.0
    for o in range(octaves):
        s += g * ((1 - f) * N.n2(x / a, y / a, seed + int(i) + 1 - 0 + o) + f * N.n2(x / (2 * a), y / (2 * a), seed + int(i) + 2 + o))
        a *= 2.0; g *= gain
    return s


@njit(**F)
def snap3(x, y, z, w, seed):
    k = math.log2(max(w, 0.5)); i = math.floor(k); f = k - i
    a = 2.0 ** (i + 1)
    return (1 - f) * N.n3(x / a, y / a, z / a, seed + int(i) + 1) + f * N.n3(x / (2 * a), y / (2 * a), z / (2 * a), seed + int(i) + 2)


@njit(**F)
def detail(x, y, z, sl, conv, snow, dx, sp, out):
    """Everything finer than the grids. sl: slope in degrees, conv: hollow (+) or rib (-) in metres, dx: grid cell, sp: sample
    spacing. out[0] height offset, out[1] bare rock 0..1, out[2] rock shade noise."""
    steep = N.smoothstep(27.0, 44.0, sl)
    # rock relief: beds stepping across the face, joints splitting it down the fall line, rough blocks
    hard = S.strata(x, y, z, 300)
    jn = S.joints(x, y, 320)
    blk = N.fbm2(x, y, dx * 5.0, 5, 0.62, 2.03, 701, sp)
    w = max(dx * 1.2, 2.2 * sp)
    fine = snap3(x, y, z, w, 705) + 0.6 * snap3(x + 31.0, y, z, 0.5 * w, 725) * N.lod(w, 2.0 * sp)
    bed = 0.0
    fold = 38.0 * N.n2(x / 830.0, y / 830.0, 301)
    s = z * 0.955 + 0.24 * x - 0.17 * y + fold
    for wl, a, sd in ((21.0, 0.55, 711), (8.5, 0.40, 712), (3.6, 0.28, 713)):
        k = N.lod(wl * 1.3, sp)
        if k > 0.0:
            bed += a * k * N.n2(s / wl, 2.0 + (x + y) / 190.0, sd)
    dn = 0.70 * (hard - 0.5) + 0.50 * blk + 0.62 * bed + 0.55 * fine - 0.55 * (jn - 0.45)
    amp = 0.62 * dx ** 0.78
    # snow lies on the ledges between the beds, in broken lines
    lg = N.smoothstep(0.22, 0.60, N.n2(s / 17.0, 5.0 + (x + y) / 150.0, 715) + 0.30 * blk) * N.lod(22.0, sp)
    t = 0.30 - 1.12 * (1.0 - math.exp(-snow / 1.15)) + 1.15 * dn + 0.017 * min(sl - 47.0, 13.0) - 0.80 * lg * (1.0 - N.smoothstep(64.0, 80.0, sl)) - 0.05 * min(max(conv, -4.0), 4.0) * (5.0 / dx)
    e = N.smoothstep(-0.10, 0.12, t) * N.smoothstep(24.0, 36.0, sl)
    # single boulders and small outcrops on gentler alpine ground
    rel = amp * dn * steep * (0.35 + 0.65 * e)
    # wind-worked snow: long low dunes, finer ripples
    wx = x * 0.82 + y * 0.57; wy = -x * 0.57 + y * 0.82
    sn = 0.42 * N.fbm2(wx * 0.55, wy, 46.0, 3, 0.5, 2.0, 721, sp) + 0.10 * N.fbm2(wx * 0.35, wy, 7.0, 3, 0.55, 2.0, 725, sp)
    sn *= (1.0 - e) * (0.5 + 0.5 * N.smoothstep(12.0, 25.0, sl))
    out[0] = rel + sn
    out[1] = e
    out[2] = 0.55 * (hard - 0.5) + 0.45 * fine + 0.35 * bed


SUN = tuple(float(v) for v in C.SUN_DIR)
FS = (0.019, 0.030, 0.008)          # albedo a closed stand shows the camera in direct sun: valley, + height, + height^2
FH = (0.096, 0.030, 0.390)         # the same under the open sky alone


@njit(parallel=True, **F)
def bake_maps(ta, tr, nu, nv, h0, h1, h2, h3, s0, s1, s2, s3, f0, f1, f2, f3, p0, p1, p2, p3, w0, w1, w2, w3, lev, shapes, prof, r_trees):
    Z = np.empty((nv, nu), np.float32)
    col = np.empty((nv, nu, 4), np.float32)
    for i in prange(nv):
        r = _lut(tr, (i + 0.5) / nv)
        dr = _lut(tr, min((i + 1.0) / nv, 1.0)) - _lut(tr, i / nv)
        o = np.empty(3)
        for j in range(nu):
            a = _lut(ta, (j + 0.5) / nu)
            da = _lut(ta, (j + 1.0) / nu) - _lut(ta, j / nu)
            x = CX + r * math.sin(a); y = CY + r * math.cos(a)
            sp = max(r * da, 0.6 * dr)
            dx = level_size(lev, shapes, x, y)
            e = max(dx, sp)
            z = vista.multi_at(h0, h1, h2, h3, lev, x, y, True)
            zl = vista.multi_at(h0, h1, h2, h3, lev, x - e, y, True); zr = vista.multi_at(h0, h1, h2, h3, lev, x + e, y, True)
            zd = vista.multi_at(h0, h1, h2, h3, lev, x, y - e, True); zu = vista.multi_at(h0, h1, h2, h3, lev, x, y + e, True)
            gx = (zr - zl) / (2 * e); gy = (zu - zd) / (2 * e)
            sl = math.degrees(math.atan(math.sqrt(gx * gx + gy * gy)))
            conv = 0.25 * (zl + zr + zd + zu) - z
            sn = vista.multi_at(s0, s1, s2, s3, lev, x, y, False) / 40.0
            fo = vista.multi_at(f0, f1, f2, f3, lev, x, y, False) / 255.0
            pa = vista.multi_at(p0, p1, p2, p3, lev, x, y, False) / 255.0
            wa = vista.multi_at(w0, w1, w2, w3, lev, x, y, False) / 255.0
            lw = vista.run_weight_at(x, y)
            if lw > 0.0:
                z = z * (1 - lw) + SL.base_at(x, y, prof) * lw; sn = max(sn, 3.0 * lw)
            detail(x, y, z, sl, conv, sn, dx, sp, o)
            flat = 1.0 - N.smoothstep(-1190.0, -1182.0, z)
            rk = o[1] * (1.0 - lw) * (1.0 - flat)
            z += o[0] * (1.0 - lw) * (1.0 - 0.8 * flat)
            # colours
            v = o[2]
            tn = 0.5 + 0.5 * N.n2(x / 700.0, y / 700.0, 731)
            lit = 0.030 * N.n2((z * 0.955 + 0.24 * x - 0.17 * y) / 210.0, x / 2600.0, 734)              # pale and dark rock in thick bands
            rr = 0.080 + 0.064 * v + 0.022 * tn + lit; rg = 0.083 + 0.065 * v + 0.019 * tn + 0.95 * lit; rb = 0.091 + 0.066 * v + 0.014 * tn + 0.85 * lit
            rust = N.smoothstep(0.25, 0.8, N.n2(x / 60.0, z / 25.0, 733) + 0.3 * v)
            rr += 0.022 * rust; rg += 0.006 * rust; rb -= 0.012 * rust
            # storm snow stuck in every crack
            dust = 0.10 + 0.28 * N.smoothstep(-0.2, 0.7, snap3(x, y, z, max(3.0, 2.2 * sp), 735) + 0.4 * snap3(x, y, z + 40.0, max(12.0, 6.0 * sp), 745)) * (1.0 - N.smoothstep(52.0, 72.0, sl))
            q = 0.985 + 0.018 * N.fbm2(x, y, 130.0, 3, 0.5, 2.0, 737, sp)
            sr = 0.905 * q; sg = 0.925 * q; sb = 0.945 * q
            k = rk * (1.0 - dust)
            cr = sr * (1 - k) + rr * k; cg = sg * (1 - k) + rg * k; cb = sb * (1 - k) + rb * k
            # brush and boulders in the avalanche tracks, litter under the trees
            br = pa * (1 - N.smoothstep(-330.0, -150.0, z)) * N.smoothstep(0.35, 0.75, snap2(x, y, max(7.0, 2.4 * sp), 2, 0.7, 739) + 0.25 * N.n2(x / 70.0, y / 70.0, 740))
            br = max(br * 0.75, 0.0)
            cr += (0.10 - cr) * br; cg += (0.095 - cg) * br; cb += (0.085 - cb) * br
            u = 0.22 * min(fo * 1.3, 1.0)
            cr += (0.10 - cr) * u; cg += (0.11 - cg) * u; cb += (0.11 - cb) * u
            # painted forest where real trees would be smaller than a pixel or two
            far = N.smoothstep(r_trees - 1300.0, r_trees + 100.0, r)
            if far > 0.0 and fo > 0.01:
                # a stand of trees from afar under this sun, fitted to the instanced ones. At this low
                # angle even open forest hides most of the snow, and the crowns shade each other and the gaps.
                wt = max(5.0, 1.6 * sp)
                n = 0.85 * snap2(x, y, wt, 2, 0.6, 741) + 0.35 * N.n2(x / 90.0, y / 90.0, 743)
                c = N.smoothstep(0.03, 0.27, fo * max(1.0 + 0.9 * n, 0.35)) * far
                g = 0.55 + 0.9 * (0.5 + 0.5 * snap2(x + 77.0, y, wt, 1, 0.6, 751))
                hi = N.smoothstep(-1000.0, -140.0, z + 70.0 * N.n2(x / 300.0, y / 300.0, 821))
                hi = min(max(hi + 0.30 * N.n2(x / 170.0, y / 170.0, 823), 0.0), 1.0)
                cs = max((SUN[2] - gx * SUN[0] - gy * SUN[1]) / math.sqrt(1.0 + gx * gx + gy * gy), 0.0)
                fs = 39.5 * cs / (39.5 * cs + 5.75)        # share of the light that is direct sun
                op = math.exp(-(fo / 0.37) ** 2)           # open stands show more snow
                al = FS[0] + FS[1] * hi + FS[2] * hi * hi; al *= 1.0 + 2.2 * op
                ah = FH[0] + FH[1] * hi + FH[2] * hi * hi; ah *= 1.0 + 1.5 * op
                al = min((al * fs + ah * (1.0 - fs)) * g, 0.6)
                u = 1.0 - 0.85 * min(fo * 5.0, 1.0) * fs * far
                cr *= u; cg *= u; cb *= u
                cr += (al * 0.86 - cr) * c; cg += (al - cg) * c; cb += (al * 1.06 - cb) * c
                z += c * (5.0 + 5.0 * n) * N.smoothstep(4.0, 40.0, 400.0 / sp)
            # valley flats: wind-scoured ice and old crust between drifts, willow brush along the channels, frost by the water
            if flat > 0.01:
                pt = N.fbm2(x + 0.5 * y, y * 1.6, 420.0, 4, 0.6, 2.1, 761, sp)
                tone = 1.0 - 0.13 * N.smoothstep(-0.15, 0.75, pt) * flat
                cr *= tone; cg *= 1.0 - 0.75 * (1.0 - tone); cb *= 1.0 - 0.5 * (1.0 - tone)      # a little bluer where the ice shows
                edge = N.smoothstep(0.02, 0.30, vista.multi_at(w0, w1, w2, w3, lev, x + 45.0 * N.n2(x / 90.0, y / 90.0, 765), y + 45.0 * N.n2(x / 90.0, y / 90.0, 766), False) / 255.0)
                bu = N.smoothstep(0.10, 0.62, N.fbm2(x, y, 190.0, 3, 0.6, 2.1, 762, sp) + 0.30 * edge)
                sk = N.smoothstep(-0.35, 0.85, snap2(x, y, max(5.0, 1.7 * sp), 2, 0.7, 763) + 0.25 * bu)
                q = 0.44 * flat * bu * sk * (1.0 - wa) * (1.0 - min(fo * 1.5, 1.0))
                cr += (0.150 - cr) * q; cg += (0.128 - cg) * q; cb += (0.112 - cb) * q
            # open water and thin ice
            cr += (0.016 - cr) * wa; cg += (0.024 - cg) * wa; cb += (0.030 - cb) * wa
            Z[i, j] = z
            col[i, j, 0] = min(max(cr, 0.004), 0.96); col[i, j, 1] = min(max(cg, 0.004), 0.96); col[i, j, 2] = min(max(cb, 0.004), 0.96)
            col[i, j, 3] = wa
    return Z, col


@njit(parallel=True, **F)
def normals(Z, ta, tr, soft):
    """World-space normals from the baked heights."""
    nv, nu = Z.shape
    out = np.empty((nv, nu, 3), np.float32)
    for i in prange(nv):
        i0 = max(i - 1, 0); i1 = min(i + 1, nv - 1)
        r = _lut(tr, (i + 0.5) / nv); dr = _lut(tr, (i1 + 0.5) / nv) - _lut(tr, (i0 + 0.5) / nv)
        for j in range(nu):
            j0 = j - 1 if j > 0 else nu - 1; j1 = j + 1 if j < nu - 1 else 0
            a = _lut(ta, (j + 0.5) / nu)
            da = _lut(ta, min(j + 1.5, nu) / nu) - _lut(ta, max(j - 0.5, 0.0) / nu)
            zr = (Z[i1, j] - Z[i0, j]) / dr * soft; zt = (Z[i, j1] - Z[i, j0]) / (r * da) * soft
            sa = math.sin(a); ca = math.cos(a)
            gx = zr * sa + zt * ca; gy = zr * ca - zt * sa
            q = 1.0 / math.sqrt(1.0 + gx * gx + gy * gy)
            out[i, j, 0] = -gx * q; out[i, j, 1] = -gy * q; out[i, j, 2] = q
    return out


@njit(parallel=True, **F)
def to_bytes(a, srgb, seed):
    """8 bit with a little dither so smooth slopes do not band."""
    nv, nu, nc = a.shape
    out = np.empty((nv, nu, nc), np.uint8)
    for i in prange(nv):
        for j in range(nu):
            for c in range(nc):
                v = a[i, j, c]
                if srgb and c < 3:
                    v = 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
                elif not srgb:
                    v = 0.5 + 0.5 * v
                v = v * 255.0 + N.rnd(i, j, c, seed)
                out[i, j, c] = int(min(max(v, 0.0), 255.0))
    return out


def png(path, a):
    import OpenImageIO as oiio
    sp = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], oiio.UINT8)
    sp.attribute("compression", "zip:2"); sp.attribute("oiio:ColorSpace", "raw"); sp.attribute("oiio:UnassociatedAlpha", 1)
    o = oiio.ImageOutput.create(path)
    o.open(path, sp); o.write_image(a); o.close()


def grids():
    g = []
    for n in ("h", "snow", "forest", "path", "water"):
        g += list(vista.grids(n))
    lev = vista.data("levels")
    shapes = np.array([vista.data("h%d" % k).shape for k in range(4)], np.float64)
    return g, lev, shapes


def maps(r_trees=R_TREES, tag=""):
    ta, tr = tables()
    g, lev, shapes = grids()
    Z, col = bake_maps(ta, tr, NU, NV, *g, lev, shapes, SL.PROFILE, r_trees)
    log("maps baked")
    # v = 0 is the inner edge: image rows run from the top, so flip
    png(os.path.join(A, "vista_color%s.png" % tag), np.ascontiguousarray(to_bytes(col, True, 1)[::-1]))
    n = normals(Z, ta, tr, 1.0)
    png(os.path.join(A, "vista_normal%s.png" % tag), np.ascontiguousarray(to_bytes(n, False, 2)[::-1]))
    log("maps written", *["%d MB" % (os.path.getsize(os.path.join(A, f)) >> 20) for f in ("vista_color.png", "vista_normal.png")])
    return Z, col, n


# --- mesh -----------------------------------------------------------------------------------------------------------------------

@njit(parallel=True, **F)
def lattice_heights(ta, tr, n, h0, h1, h2, h3, s0, s1, s2, s3, lev, shapes, prof):
    Z = np.empty((n + 1, n + 1), np.float32)
    for i in prange(n + 1):
        r = _lut(tr, i / n); dr = _lut(tr, min((i + 1.0) / n, 1.0)) - _lut(tr, max(i - 1.0, 0.0) / n)
        o = np.empty(3)
        for j in range(n + 1):
            a = _lut(ta, j / n); da = _lut(ta, min((j + 1.0) / n, 1.0)) - _lut(ta, max(j - 1.0, 0.0) / n)
            x = CX + r * math.sin(a); y = CY + r * math.cos(a)
            sp = max(r * da * 0.5, 0.3 * dr)
            z = vista.multi_at(h0, h1, h2, h3, lev, x, y, True)
            dx = level_size(lev, shapes, x, y); e = max(dx, sp)
            lw = vista.run_weight_at(x, y)
            if lw < 1.0 and r < 45000.0:
                zl = vista.multi_at(h0, h1, h2, h3, lev, x - e, y, True); zr = vista.multi_at(h0, h1, h2, h3, lev, x + e, y, True)
                zd = vista.multi_at(h0, h1, h2, h3, lev, x, y - e, True); zu = vista.multi_at(h0, h1, h2, h3, lev, x, y + e, True)
                gx = (zr - zl) / (2 * e); gy = (zu - zd) / (2 * e)
                sl = math.degrees(math.atan(math.sqrt(gx * gx + gy * gy)))
                sn = vista.multi_at(s0, s1, s2, s3, lev, x, y, False) / 40.0
                detail(x, y, z, sl, 0.25 * (zl + zr + zd + zu) - z, sn, dx, sp, o)
                flat = 1.0 - N.smoothstep(-1190.0, -1182.0, z)
                z += o[0] * (1.0 - lw) * (1.0 - 0.8 * flat)
            if lw > 0.0:
                z = z * (1 - lw) + SL.base_at(x, y, prof) * lw
            z -= (r * r) / (2.0 * REFF)
            # sink under the detailed ground of the run
            z -= 30.0 * (1.0 - N.smoothstep(322.0, 432.0, r)) ** 2
            Z[i, j] = z
    return Z


@njit(parallel=True, **F)
def hidden(ta, tr, m, Z, step, eyes):
    """How far below the line of sight each lattice block lies, in film pixels (0 = can be seen), least over the eyes."""
    n = Z.shape[0] - 1
    out = np.empty((m + 1, m + 1), np.float32)
    for i in prange(m + 1):
        r = _lut(tr, i / m)
        for j in range(m + 1):
            a = _lut(ta, j / m)
            x = CX + r * math.sin(a); y = CY + r * math.cos(a)
            # highest point of the block
            z = -1e9
            for p in range(max(0, i * step - step // 2), min(n, i * step + step // 2) + 1, 2):
                for q in range(max(0, j * step - step // 2), min(n, j * step + step // 2) + 1, 2):
                    z = max(z, Z[p, q])
            best = 1e9
            for e in range(len(eyes)):
                ex, ey, ez = eyes[e]
                d = math.hypot(x - ex, y - ey); t0 = (z - ez) / d
                ux = (x - ex) / d; uy = (y - ey) / d
                top = -1e9; s = 60.0
                while s < d * 0.985:
                    X = ex + ux * s - CX; Y = ey + uy * s - CY
                    rr = math.hypot(X, Y)
                    if rr > 440.0:
                        v = inv(tr, rr); w = inv(ta, math.atan2(X, Y))
                        g = Z[int(v * n), int(w * n)]
                        top = max(top, (g - ez) / s)
                        if (top - t0) * F_PX > best:
                            break
                    s += max(12.0, s * 0.012)
                best = min(best, max((top - t0) * F_PX, 0.0))
                if best <= 0.0:
                    break
            out[i, j] = best
    return out


@njit(**F)
def inv(tab, x):
    lo = 0; hi = tab.size - 1
    if x <= tab[0]:
        return 0.0
    if x >= tab[hi]:
        return 1.0
    while hi - lo > 1:
        m = (lo + hi) >> 1
        if tab[m] <= x:
            lo = m
        else:
            hi = m
    return (lo + (x - tab[lo]) / (tab[hi] - tab[lo])) / (tab.size - 1)


@njit(parallel=True, **F)
def errors(Z, tr, hid, smax):
    """Screen-space error of leaving out each lattice point, propagated so that any threshold gives a crack-free mesh."""
    n = Z.shape[0] - 1
    m = hid.shape[0] - 1; k = n // m
    E = np.zeros((n + 1, n + 1), np.float32)
    W = np.empty((m + 1, m + 1), np.float32)
    for i in prange(m + 1):
        for j in range(m + 1):
            b = 1e9
            for p in range(max(i - 1, 0), min(i + 2, m + 1)):
                for q in range(max(j - 1, 0), min(j + 2, m + 1)):
                    b = min(b, hid[p, q])
            W[i, j] = 0.07 + 0.93 * math.exp(-b / 9.0)
    ir = np.empty(n + 1, np.float64)
    for i in range(n + 1):
        ir[i] = F_PX / max(_lut(tr, i / n), 380.0)
    s = 1
    while s < n:
        big = 1e6 if s >= smax else 0.0
        # midpoints of axis-aligned edges of length 2s
        for i in prange(0, n // s + 1):
            y = i * s
            for x in range(s if i % 2 == 0 else 0, n + 1, 2 * s):
                if i % 2 == 0:
                    e = abs(0.5 * (Z[y, x - s] + Z[y, x + s]) - Z[y, x])
                else:
                    e = abs(0.5 * (Z[y - s, x] + Z[y + s, x]) - Z[y, x])
                e = e * ir[y] * W[min((y + k // 2) // k, m), min((x + k // 2) // k, m)] + big
                if s > 1:
                    q = s // 2
                    for a in (-q, q):
                        for b in (-q, q):
                            if 0 <= y + a <= n and 0 <= x + b <= n:
                                e = max(e, E[y + a, x + b])
                E[y, x] = e
        # centres of squares of side 2s, split along alternating diagonals
        for i in prange(0, n // (2 * s)):
            y = (2 * i + 1) * s
            for j in range(0, n // (2 * s)):
                x = (2 * j + 1) * s
                if (i + j) % 2 == 0:
                    e = abs(0.5 * (Z[y - s, x - s] + Z[y + s, x + s]) - Z[y, x])
                else:
                    e = abs(0.5 * (Z[y - s, x + s] + Z[y + s, x - s]) - Z[y, x])
                e = e * ir[y] * W[min((y + k // 2) // k, m), min((x + k // 2) // k, m)] + big
                e = max(e, max(max(E[y - s, x], E[y + s, x]), max(E[y, x - s], E[y, x + s])))
                E[y, x] = e
        s *= 2
    return E


@njit(**F)
def triangulate(E, thr, count_only, tri):
    n = E.shape[0] - 1
    st = np.empty((4096, 6), np.int32)
    m = 0; sp = 0
    st[0] = np.array([0, 0, n, n, n, 0], np.int32); st[1] = np.array([n, n, 0, 0, 0, n], np.int32); sp = 2
    while sp > 0:
        sp -= 1
        ay, ax, by, bx, cy, cx = st[sp, 0], st[sp, 1], st[sp, 2], st[sp, 3], st[sp, 4], st[sp, 5]
        my = (ay + by) >> 1; mx = (ax + bx) >> 1
        if abs(ay - cy) + abs(ax - cx) > 1 and E[my, mx] > thr:
            st[sp, 0] = cy; st[sp, 1] = cx; st[sp, 2] = ay; st[sp, 3] = ax; st[sp, 4] = my; st[sp, 5] = mx; sp += 1
            st[sp, 0] = by; st[sp, 1] = bx; st[sp, 2] = cy; st[sp, 3] = cx; st[sp, 4] = my; st[sp, 5] = mx; sp += 1
        else:
            if not count_only:
                tri[m, 0] = ay * (n + 1) + ax; tri[m, 1] = by * (n + 1) + bx; tri[m, 2] = cy * (n + 1) + cx
            m += 1
    return m


def mesh(target=3_600_000):
    ta, tr = tables()
    g, lev, shapes = grids()
    Z = lattice_heights(ta, tr, NM, *g[:8], lev, shapes, SL.PROFILE)
    log("lattice")
    eyes = EYES.copy(); eyes[:, 2] += SL.base(EYES[:, 0], EYES[:, 1])
    hid = hidden(ta, tr, 1024, Z, NM // 1024, eyes)
    log("visible share", float((hid <= 0).mean()))
    np.savez(os.path.join(A, "vista_work", "hidden.npz"), hid=hid)
    E = errors(Z, tr, hid, 64)
    log("errors")
    e0 = np.empty((1, 3), np.int64)
    lo, hi = 0.02, 8.0
    for it in range(12):
        mid = math.sqrt(lo * hi)
        c = triangulate(E, mid, True, e0)
        if c > target:
            lo = mid
        else:
            hi = mid
    c = triangulate(E, hi, True, e0)
    tri = np.empty((c, 3), np.int64)
    triangulate(E, hi, False, tri)
    log("triangles", c, "error threshold %.3f px" % hi)
    used, idx = np.unique(tri, return_inverse=True)
    f = idx.reshape(-1, 3).astype(np.int32)
    i, j = used // (NM + 1), used % (NM + 1)
    t = np.linspace(0, 1, len(ta))
    az, r = np.interp(j / NM, t, ta), np.interp(i / NM, t, tr)
    v = np.stack([CX + r * np.sin(az), CY + r * np.cos(az), Z[i, j]], 1).astype(np.float32)
    uv = np.stack([j / NM, i / NM], 1).astype(np.float32)
    # drop triangles that lie under the run's own ground, make all face up
    keep = r[f].max(1) > 326.0
    f = f[keep]
    a, b, c3 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    up = (b[:, 0] - a[:, 0]) * (c3[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c3[:, 0] - a[:, 0])
    f[up < 0] = f[up < 0][:, ::-1]
    np.savez(os.path.join(A, "vista_mesh.npz"), v=v, f=f, uv=uv)
    log("mesh written", v.shape, f.shape)


def air():
    """Mountain shadow surface for the valley fog: height above which the sun shines, 64 m cells."""
    x0, y0, dx, nx, ny = -30000.0, -8000.0, 64.0, 950, 620
    X, Y = np.meshgrid(x0 + np.arange(nx) * dx, y0 + np.arange(ny) * dx)
    h = vista.height(X, Y).astype(np.float32)
    s = C.SUN_DIR; q = math.hypot(s[0], s[1])
    shade = S.shadow_height(h, dx, s[0] / q, s[1] / q, s[2] / q, 16000.0)
    np.savez(os.path.join(A, "vista_air.npz"), shade=shade.astype(np.float32), grid=np.array([x0, y0, dx]), ground=h)
    log("air")


if __name__ == "__main__":
    what = sys.argv[1:] or ["maps", "mesh", "air"]
    if "air" in what:
        air()
    if "maps" in what:
        maps()
    if "painted" in what:                               # test only: painted forest everywhere, to match its colour to the trees
        maps(2000.0, "_painted")
    if "mesh" in what:
        mesh()
