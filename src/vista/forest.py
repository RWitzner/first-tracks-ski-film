"""Distant forest: low-poly snowy conifers, 18 m forest tiles made of them, and where they stand.
Plain numpy/numba. `python src/vista/forest.py` writes assets/vista_forest.npz (placements); the tree
meshes themselves are generated in a few milliseconds whenever they are needed (tree_set, tile_set)."""
import math
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                                  # noqa: E402
from numba import njit, prange                      # noqa: E402
import vista                                        # noqa: E402
from vista import bake as B                         # noqa: E402
from shared import noise as N, slope as SL, config as C     # noqa: E402

F = dict(fastmath=True, cache=True)
TILE = 18.0                         # metres
R_IN, R_MID, R_OUT = 366.0, 1750.0, B.R_TREES
SPACING = 4.25                      # metres between trees in closed forest
N_SINGLE, N_TILE = 10, 6            # variants
HEIGHTS = (27.0, 19.0, 12.0)        # mean tree height of the three tile classes
COUNTS = (4, 8, 13, 18)             # trees per tile of the four density classes


# --- meshes ------------------------------------------------------------------------------------------------------------------

def conifer(rng, tiers, arms, width, top=0.55):
    """Unit-height narrow fir. Each branch is a drooping paddle: snow along its back, dark gaps between.
    Returns vertices, triangles, snow (0..1 per vertex)."""
    V, T, S = [], [], []
    ph = rng.uniform(0, 6.28)
    lean = rng.normal(0, 0.012, 2)
    zs = 0.045 + 0.93 * (np.arange(tiers) / tiers) ** 0.93
    for i, z in enumerate(zs):
        R = width * (1.0 - z) ** 0.80 * (0.55 + 0.45 * min((z + 0.03) / 0.16, 1.0)) + 0.012
        k = max(3, int(round(arms * (0.55 + 0.45 * (1 - z)))))
        ph += 2.4 + rng.uniform(-0.3, 0.3)
        step = 0.93 / tiers
        for a in range(k):
            f = ph + (a + rng.uniform(-0.22, 0.22)) * 2 * math.pi / k
            r = R * rng.uniform(0.70, 1.22)
            dz = step * rng.uniform(-0.35, 0.35)
            hw = math.pi / k * rng.uniform(0.62, 0.95)
            zc = z + dz
            c = np.array([lean[0] * zc, lean[1] * zc, 0])
            ap = c + [0, 0, zc + step * 1.25 + 0.25 * r]
            tip = c + [r * math.cos(f), r * math.sin(f), zc - 0.42 * r]
            rn = 0.50 * r
            nl = c + [rn * math.cos(f - hw), rn * math.sin(f - hw), zc - 0.10 * r - 0.012]
            nr = c + [rn * math.cos(f + hw), rn * math.sin(f + hw), zc - 0.10 * r - 0.012]
            load = np.clip(rng.normal(0.62, 0.24), 0.05, 1.0)
            b = len(V)
            V += [ap, nl, tip, nr]
            S += [0.30 * load, 0.06, 0.55 + 0.45 * load, 0.10]
            T += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    b = len(V)
    V += [np.array([0.012, 0, 0.90]), np.array([-0.006, 0.010, 0.90]), np.array([-0.006, -0.010, 0.90]), np.array([lean[0], lean[1], 1.0])]
    S += [0.3, 0.3, 0.3, 0.9]
    T += [(b, b + 1, b + 3), (b + 1, b + 2, b + 3), (b + 2, b, b + 3)]
    return np.array(V, np.float32), np.array(T, np.int32), np.array(S, np.float32)


def tree_set():
    """Single trees for the nearer slopes, unit height."""
    out = []
    for i in range(N_SINGLE):
        rng = np.random.default_rng(4100 + i)
        out.append(conifer(rng, int(rng.integers(11, 15)), 6, rng.uniform(0.115, 0.170)))
    return out


def tile_set():
    """Forest tiles in metres, indexed [height class][density class][variant] flattened."""
    out = []
    for hc, hm in enumerate(HEIGHTS):
        for dc, cnt in enumerate(COUNTS):
            for v in range(N_TILE):
                rng = np.random.default_rng(5200 + 100 * hc + 10 * dc + v)
                # best-candidate points that wrap around the tile edge, so neighbours never leave a visible grid
                P = []
                for i in range(cnt):
                    c = rng.uniform(-TILE / 2, TILE / 2, (14, 2))
                    if P:
                        d = np.abs(c[:, None] - np.array(P)[None]); d = np.minimum(d, TILE - d)
                        c = c[np.argmax(np.min((d ** 2).sum(2), 1))]
                    else:
                        c = c[0]
                    P.append(c)
                V, T, S = [], [], []; n = 0
                for p in P:
                    h = hm * np.clip(rng.normal(1.0, 0.21), 0.45, 1.45)
                    a, t, s = conifer(rng, 7, 5, rng.uniform(0.115, 0.165))
                    V.append(a * h + [p[0], p[1], -0.02 * h]); T.append(t + n); S.append(s * rng.uniform(0.75, 1.1)); n += len(a)
                out.append((np.concatenate(V).astype(np.float32), np.concatenate(T), np.concatenate(S).astype(np.float32)))
    return out


# --- placement -------------------------------------------------------------------------------------------------------------------

@njit(**F)
def clump(x, y, d):
    """Local thinning: closed forest stays closed, sparse forest breaks up into groups."""
    n = 0.5 + 0.5 * (0.62 * N.n2(x / 26.0, y / 26.0, 811) + 0.5 * N.n2(x / 9.5, y / 9.5, 812))
    if d < 0.75:                                          # open parkland: tight groups with wide clearings, never an even row
        g = 0.5 + 0.5 * (0.75 * N.n2(x / 74.0, y / 74.0, 813) + 0.55 * N.n2(x / 27.0, y / 27.0, 814))
        k = 1.0 - N.smoothstep(0.45, 0.75, d)
        d *= 1.0 + k * (2.1 * N.smoothstep(0.42, 0.72, g) - 0.92)
    return d * (1.0 + 1.5 * (n - 0.5) * (1.6 - d))


@njit(**F)
def patch(x, y):
    """Forest that has burnt, slid and grown up again at different times: factor on the height of the trees (stands of 40-120 m)
    and the share that stands (0 in old slide paths and clearings)."""
    a = 0.75 * N.n2(x / 58.0 + 0.4 * N.n2(x / 31.0, y / 31.0, 834), y / 66.0, 831) + 0.40 * N.n2(x / 21.0, y / 21.0, 832)
    b = N.n2(x / 47.0 + 0.5 * N.n2(x / 26.0, y / 40.0, 835), y / 105.0, 833) + 0.30 * N.n2(x / 15.0, y / 15.0, 836)
    return 0.96 + 0.52 * min(max(a, -0.75), 0.75), N.smoothstep(-0.62, -0.34, b)


@njit(parallel=True, **F)
def place(x0, y0, nx, ny, cell, r_in, r_out, tiles, g, lev, h, prof, hid, ta, tr, seed, out, keep):
    """Candidates on a jittered grid. out: x, y, z, gx, gy, scale, turn, type, frost."""
    g0, g1, g2, g3 = g; h0, h1, h2, h3 = h
    m = hid.shape[0] - 1
    for i in prange(ny):
        for j in range(nx):
            k = i * nx + j
            keep[k] = 0
            jx = N.rnd(i, j, 1, seed); jy = N.rnd(i, j, 2, seed)
            f = 0.0 if tiles else 0.92
            x = x0 + (j + 0.5 + f * (jx - 0.5)) * cell; y = y0 + (i + 0.5 + f * (jy - 0.5)) * cell
            r = math.hypot(x - B.CX, y - B.CY)
            if r < r_in or r >= r_out:
                continue
            if r > r_out - 900.0 and N.rnd(i, j, 3, seed) < N.smoothstep(r_out - 900.0, r_out, r) and tiles:
                continue
            d = vista.multi_at(g0, g1, g2, g3, lev, x, y, False) / 255.0
            if d < 0.03:
                continue
            c = clump(x, y, d)
            u = N.rnd(i, j, 4, seed)
            pt, stand = patch(x, y)
            if not tiles and (c < 0.12 + 0.88 * u or stand < N.rnd(i, j, 11, seed)):
                continue
            if tiles and c < 0.10 + 0.12 * u:
                continue
            z = _h(h0, h1, h2, h3, lev, prof, x, y)
            # hidden behind the terrain from everywhere on the run?
            v = B.inv(tr, r); w = B.inv(ta, math.atan2(x - B.CX, y - B.CY))
            q = hid[int(v * m + 0.5), int(w * m + 0.5)]
            if q > 34.0 / r * 640.0 + 2.0:
                continue
            hi = N.smoothstep(-1000.0, -140.0, z + 70.0 * N.n2(x / 300.0, y / 300.0, 821))      # 0 valley, 1 tree line
            o = out[k]
            o[0] = x; o[1] = y
            if tiles:
                e = 0.5 * cell
                zl = _h(h0, h1, h2, h3, lev, prof, x - e, y); zr = _h(h0, h1, h2, h3, lev, prof, x + e, y)
                zd = _h(h0, h1, h2, h3, lev, prof, x, y - e); zu = _h(h0, h1, h2, h3, lev, prof, x, y + e)
                o[3] = (zr - zl) / cell; o[4] = (zu - zd) / cell
                z = 0.5 * z + 0.125 * (zl + zr + zd + zu)
                hc = min(int(hi * 2.4 + 0.9 * (N.rnd(i, j, 5, seed) - 0.5) + 0.35), 2)
                dc = min(max(int(c * 4.0 + 0.8 * (N.rnd(i, j, 6, seed) - 0.5)), 0), 3)
                o[5] = 0.9 + 0.2 * N.rnd(i, j, 7, seed)
                o[6] = 0.5 * math.pi * int(4 * N.rnd(i, j, 8, seed))
                o[7] = (max(hc, 0) * 4 + dc) * N_TILE + int(N_TILE * N.rnd(i, j, 9, seed))
            else:
                a = N.rnd(i, j, 5, seed); b = N.rnd(i, j, 7, seed)
                hm = 27.0 - 17.0 * hi
                o[5] = hm * (0.55 + 0.75 * math.sqrt(a)) * (0.82 + 0.3 * d) * pt
                o[6] = 6.2832 * b
                o[7] = int(N_SINGLE * N.rnd(i, j, 9, seed))
                z -= 0.02 * o[5]
            o[2] = z - r * r / (2.0 * B.REFF)
            o[8] = min(max(0.38 + 0.62 * hi + 0.35 * N.n2(x / 170.0, y / 170.0, 823) + 0.25 * (N.rnd(i, j, 10, seed) - 0.5), 0.0), 1.0)
            keep[k] = 1


@njit(inline="always", **F)
def _h(h0, h1, h2, h3, lev, prof, x, y):
    w = vista.run_weight_at(x, y)
    z = vista.multi_at(h0, h1, h2, h3, lev, x, y, True) if w < 1.0 else 0.0
    return z * (1 - w) + SL.base_at(x, y, prof) * w if w > 0.0 else z


def matrices(o, tiles):
    """4x4 row-major transforms. Tiles are sheared, so trunks stay upright while their feet follow the slope."""
    c, s, k = np.cos(o[:, 6]), np.sin(o[:, 6]), o[:, 5]
    M = np.zeros((len(o), 4, 4), np.float32)
    kx = np.ones_like(k) if tiles else k
    M[:, 0, 0] = c * kx; M[:, 0, 1] = -s * kx; M[:, 1, 0] = s * kx; M[:, 1, 1] = c * kx
    M[:, 2, 2] = k
    if tiles:
        M[:, 2, 0] = o[:, 3] * c + o[:, 4] * s; M[:, 2, 1] = -o[:, 3] * s + o[:, 4] * c
    M[:, 0, 3], M[:, 1, 3], M[:, 2, 3], M[:, 3, 3] = o[:, 0], o[:, 1], o[:, 2], 1
    return M


def build():
    t0 = time.time()
    ta, tr = B.tables()
    hid = np.load(os.path.join(B.A, "vista_work", "hidden.npz"))["hid"]
    lev = vista.data("levels")
    out = {}
    for name, cell, r0, r1, tiles in (("single", SPACING, R_IN, R_MID, False), ("tile", TILE, R_MID, R_OUT, True)):
        n = int(2 * r1 / cell) + 2
        x0, y0 = B.CX - r1, B.CY - r1
        o = np.zeros((n * n, 9), np.float32); keep = np.zeros(n * n, np.uint8)
        place(x0, y0, n, n, cell, r0, r1, tiles, vista.grids("forest"), lev, vista.grids("h"), SL.PROFILE, hid, ta, tr, 77 if tiles else 78, o, keep)
        o = o[keep > 0]
        out[name] = o
        print(name, len(o), "of", n * n, round(time.time() - t0, 1), flush=True)
    np.savez(os.path.join(B.A, "vista_forest.npz"), **out)


if __name__ == "__main__":
    build()
