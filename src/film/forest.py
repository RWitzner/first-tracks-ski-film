"""Where every tree near the run stands. The skier's line is fixed by the simulation; the forest is planted around it:
trees on the inside of each turn, trees he turns away from, one tight gate, islands of trees and open lanes that let
the low sun in. Writes assets/forest.npz (everything within ~370 m of the run; further out src/vista takes over).

  python -m film.forest        (from src/, after film.rig)
"""
import json
import math
import os
import numpy as np
from numba import njit
from shared import config as C, noise as N
from film import surface

# Fallback sizes until assets/trees.json exists: height, crown radius
SIZES = {**{f"hero_{i}": (h, r) for i, (h, r) in enumerate([(17, 1.25), (20, 1.4), (14, 1.15), (18, 1.2), (13, 1.05), (21, 1.5)])},
         **{f"mid_{i}": (h, r) for i, (h, r) in enumerate([(9, .95), (7, .85), (11, 1.0), (8, .9)])},
         **{f"small_{i}": (h, r) for i, (h, r) in enumerate([(3.2, .75), (2.0, .6), (4.6, .85), (1.6, .55)])},
         **{f"ghost_{i}": (h, r) for i, (h, r) in enumerate([(6, 1.0), (4, .9), (8, 1.2)])},
         **{f"snag_{i}": (h, r) for i, (h, r) in enumerate([(9, .5), (6, .4)])}}


def clear_of_rocks(x, y, margin=0.3):
    """False for trees that would stand with their crown in a rock (src/rocks is built after the forest)."""
    p = os.path.join(C.ASSETS, "rocks.npz")
    if not os.path.exists(p):
        return np.ones(len(x), bool)
    r = np.load(p)["positions"]; return (np.hypot(x[:, None] - r[None, :, 0], y[:, None] - r[None, :, 1]) - r[None, :, 3]).min(1) > margin


def meta():
    p = os.path.join(C.ASSETS, "trees.json")
    m = {}
    if os.path.exists(p):
        for k, v in json.load(open(p)).items():
            if isinstance(v, dict) and "height" in v:
                m[k] = (float(v["height"]), float(v.get("crown_radius", v.get("radius", 1.0))), v.get("radius_profile"))
    for k, (h, r) in SIZES.items():
        m.setdefault(k, (h, r, None))
    return m


def crown(h_rel, H, R):
    """Crown radius at height h_rel above the snow for a narrow fir."""
    u = np.clip(h_rel / H, 0, 1)
    return R * np.where(h_rel < 0, 1.0, (1 - u) ** 0.72 * (0.82 + 0.18 * np.minimum(1, u * 6)))


def profile(var, M, h, s, col=2):
    """Real crown radius (col 2 = longest branch, 1 = mean) of a variant scaled by s, at height h above the snow."""
    H, R, P = M[var]
    if P is None:
        return crown(h, H * s, R * s)
    P = np.asarray(P, float); q = np.asarray(h, float) / s
    return np.interp(q, P[:, 0], P[:, col], left=P[0, col], right=0.0) * s


# stretches of the run (seconds) where direct sun should reach the skier
SUN = [(5.0, 17.4), (18.1, 18.9), (19.9, 20.7), (21.5, 22.0), (23.0, 25.9), (27.0, 27.9), (28.7, 30.5), (31.3, 40.0)]


def build(seed=11):
    te = np.load(os.path.join(C.ASSETS, "telemetry.npz")); rig = np.load(os.path.join(C.ASSETS, "rig.npz"))
    t = te["t"]; E = rig["head"][:, :3, 3].astype(float); Ft = te["feet"].astype(float)
    pil = te["pillow"]; M = meta(); rng = np.random.default_rng(seed)
    surf = lambda x, y: float(surface.surf(x, y, pil))
    at = lambda tt: min(np.searchsorted(t, tt), len(t) - 1)
    k = slice(0, len(t), 6)
    pt, pE, pF = t[k], E[k], Ft[k]
    sun = C.SUN_DIR; sh = np.hypot(sun[0], sun[1]); su = sun[:2] / sh; tan_el = sun[2] / sh
    lit = np.zeros(len(pt), bool)
    for a, b in SUN:
        lit |= (pt >= a) & (pt <= b)
    # points that must stay sunlit: the skier's chest and the snow 2-9 m ahead of him
    Q = []
    for i in np.flatnonzero(lit)[::2]:
        Q.append(pE[i] - [0, 0, 0.5])
        j = at(min(pt[i] + 0.55, 40.0)); Q.append(np.array([*Ft[j, :2], surf(*Ft[j, :2]) + 0.05]))
    Q = np.array(Q)
    trees = []

    def clear(x, y, z, var, sc, extra=0.30):
        d = np.hypot(pE[:, 0] - x, pE[:, 1] - y)
        need = np.maximum(profile(var, M, pE[:, 2] - z, sc), profile(var, M, pE[:, 2] - z - 0.5, sc)) + extra
        df = np.hypot(pF[:, 0] - x, pF[:, 1] - y)
        need_f = profile(var, M, np.maximum(pF[:, 2] - z, 0.3), sc) * 0.9 + extra + 0.05
        return (d - need).min() > 0 and (df - need_f).min() > 0

    def shades(x, y, z, H, var, sc):
        dx, dy = x - Q[:, 0], y - Q[:, 1]
        al = dx * su[0] + dy * su[1]
        ac = np.abs(dx * su[1] - dy * su[0])
        h = Q[:, 2] + al * tan_el - z
        return bool(np.any((al > 0) & (h < H) & (ac < profile(var, M, h, sc, 1) + 0.25)))

    def free(x, y, gap):
        return all((x - q[0]) ** 2 + (y - q[1]) ** 2 > max(gap, 0.75 * (q[6] + 0.6)) ** 2 for q in near(x, y))

    grid = {}

    def near(x, y, r=1):
        gx, gy = int(x // 8), int(y // 8)
        return [q for i in range(gx - r, gx + r + 1) for j in range(gy - r, gy + r + 1) for q in grid.get((i, j), ())]

    def add(x, y, var, s=1.0, extra=0.30, sunok=False, gap=1.8):
        H, R = M[var][0] * s, M[var][1] * s
        z = surf(x, y) - 0.06
        if not clear(x, y, z, var, s, extra) or not free(x, y, gap) or (not sunok and shades(x, y, z, H, var, s)):
            return False
        q = (x, y, z, var, s, H, R)
        trees.append(q); grid.setdefault((int(x // 8), int(y // 8)), []).append(q)
        return True

    fam = lambda f: [v for v in M if v.startswith(f)]
    pick = lambda f: str(rng.choice(fam(f)))
    log = []
    # 1) composed trees along the line
    T = te["edge_changes"]
    for i in range(len(T) - 1):
        ta, tb = T[i, 0], T[i + 1, 0]
        if ta < 15.5 or tb > 33 or 24.0 < ta < 25.5:
            continue
        right = T[i + 1, 1] > T[i, 1]
        ti = at(0.5 * (ta + tb) + 0.12)
        v = te["vel"][ti, :2]; v = v / np.hypot(*v); r_ = np.array([v[1], -v[0]]) * (1 if right else -1)
        for tries in range(60):         # inside of the turn
            d = 1.7 + 0.05 * tries + 0.25 * rng.random(); f = rng.uniform(-0.6, 1.8)
            p = E[ti, :2] + r_ * d + v * f
            if add(*p, pick("hero") if rng.random() < 0.75 else pick("mid"), rng.uniform(0.85, 1.08), 0.28, sunok=tries < 30):
                log.append(("inside", round(0.5 * (ta + tb), 1), round(d, 2))); break
        tc = at(ta); hd = T[i, 1] * math.pi / 180
        for tries in range(40):         # the tree he turns away from
            p = E[tc, :2] + np.array([math.sin(hd), math.cos(hd)]) * rng.uniform(6.0, 9.0) + rng.normal(0, 0.5, 2)
            if add(*p, pick("hero") if rng.random() < 0.6 else pick("small"), rng.uniform(0.85, 1.05), 0.35, sunok=tries < 20):
                break
    tg = at(22.12); v = te["vel"][tg, :2]; v /= np.hypot(*v); r_ = np.array([v[1], -v[0]])
    for sg, f0 in ((1, 0.15), (-1, 0.9)):       # the tight gate
        for d in np.arange(1.2, 3.4, 0.03):
            p = E[tg, :2] + r_ * sg * d + v * f0
            for q in [q for q in near(*p) if (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < 2.4 ** 2]:
                trees.remove(q); grid[(int(q[0] // 8), int(q[1] // 8))].remove(q)
            if add(*p, "hero_1" if sg > 0 else "hero_3", 0.95, 0.05 if sg > 0 else 0.22, sunok=True, gap=1.0):
                log.append(("gate", sg, round(d, 2))); break
    # a few features on the open face
    for tt, side, d, fmly in ((8.8, -1, 5.5, "small"), (9.3, 1, 9.0, "ghost"), (11.2, 1, 4.6, "ghost"), (11.6, 1, 6.8, "small"), (12.4, -1, 9.5, "ghost"),
                              (13.9, -1, 4.2, "ghost"), (14.3, -1, 6.0, "small"), (15.0, 1, 7.0, "mid"), (15.9, 1, 3.4, "small")):
        i = at(tt); v = te["vel"][i, :2]; v /= np.hypot(*v); r_ = np.array([v[1], -v[0]])
        for tries in range(20):
            p = E[i, :2] + r_ * side * (d + 0.1 * tries) + v * rng.uniform(-1, 3)
            if add(*p, pick(fmly), rng.uniform(0.8, 1.1), 0.6):
                break
    # ridge: a few plastered ghosts left and right of the drop-in, well clear of the view into the valley
    for x, y, s in ((-9.5, -1.2, .7), (-11.3, -2.4, .55), (-16, -3.5, .95), (13.5, -2.6, .62), (21, -1.0, .9), (23.4, -2.2, .6), (-27, 2.0, 1.0), (34, 3.0, 1.0)):
        add(x, y, pick("ghost"), s, 0.6, sunok=True)
    # 2) the natural forest, clumped, denser away from the run
    R0 = 372.0
    n_try = 300000
    X = rng.uniform(-R0, R0, n_try); Y = rng.uniform(-60, 130 + R0, n_try); U = rng.random((n_try, 4))
    isl = N.fbm2_grid(X, Y, 27.0, 3, 0.55, 2.1, 601); fine = N.fbm2_grid(X, Y, 8.5, 2, 0.5, 2.0, 611); lane = N.fbm2_grid(X / 2.6, Y / 9.0, 13.0, 2, 0.5, 2.0, 621)
    for x, y, u, a, b, c in zip(X, Y, U, isl, fine, lane):
        if x * x + (y - 130) ** 2 > R0 * R0:
            continue
        ax = abs(x)
        line = 118.0 + 26.0 * a - 0.10 * min(ax, 120.0)            # ragged tree line
        f = N.smoothstep(line - 45.0, line + 18.0, y)
        away = N.smoothstep(12.0, 70.0, ax)
        rho = f * (0.021 + 0.026 * away) * (0.15 + 1.5 * N.smoothstep(-0.35, 0.45, a + 0.45 * b)) * (0.35 + 0.65 * N.smoothstep(-0.55, 0.0, lane_v := c))
        rho += (1 - f) * N.smoothstep(18.0, 60.0, y) * 0.012 * N.smoothstep(0.25, 0.75, a + 0.5 * b)
        cl = math.sqrt(((x - 9.0) / 34.0) ** 2 + ((y - 263.0) / 22.0) ** 2)
        rho *= N.smoothstep(0.80, 1.12, cl)
        rho *= 1.0 + 0.5 * N.smoothstep(285, 330, y)
        if u[0] * 0.075 > rho:
            continue
        if f < 0.35:
            var = "ghost" if u[1] < 0.6 else "small"
        else:
            var = "hero" if u[1] < 0.46 else "mid" if u[1] < 0.74 else "small" if u[1] < 0.965 else "snag"
        s = 0.78 + 0.38 * u[2]
        add(x, y, pick(var), s, 0.35, gap=1.35 + 1.4 * u[3])
    q = np.array([(a[0], a[1], a[2], a[4], a[5], a[6]) for a in trees]); names = np.array([a[3] for a in trees])
    # distance to the skier's line decides the level of detail once and for all, so nothing ever pops
    dist = np.full(len(q), 1e9)
    for e in pE[::3]:
        dist = np.minimum(dist, np.sqrt((q[:, 0] - e[0]) ** 2 + (q[:, 1] - e[1]) ** 2 + (q[:, 2] - e[2]) ** 2))
    lod = np.digitize(dist, [22.0, 45.0, 150.0])
    yaw = rng.uniform(0, 2 * np.pi, len(q)); lean = np.abs(rng.normal(0, 0.028, len(q))); leandir = rng.normal(math.pi / 2, 1.2, len(q))
    # twigs, lichen and cone scales on the snow under and just downhill of the trees he passes
    tw = []
    for i in np.flatnonzero((dist < 16.0) & (q[:, 4] > 3.0)):
        for _ in range(rng.poisson(5.0 if dist[i] < 9 else 2.5)):
            a = rng.uniform(0, 2 * np.pi); r = q[i, 5] * (0.6 + 0.9 * rng.random()) + 0.35 * rng.random()
            x, y = q[i, 0] + r * math.cos(a), q[i, 1] + r * math.sin(a) + 0.5 * rng.random()
            if np.hypot(pF[:, 0] - x, pF[:, 1] - y).min() > 0.35:
                tw.append((x, y, rng.uniform(0, 2 * np.pi), rng.uniform(0.7, 1.35), rng.integers(0, 6)))
    tw = np.array(tw)
    ok = clear_of_rocks(q[:, 0], q[:, 1]); q, names, lod, dist, yaw, lean, leandir = (v[ok] for v in (q, names, lod, dist, yaw, lean, leandir))
    np.savez_compressed(os.path.join(C.ASSETS, "forest.npz"), twigs=tw, x=q[:, 0], y=q[:, 1], z=q[:, 2], scale=q[:, 3], height=q[:, 4], radius=q[:, 5],
                        variant=names, yaw=yaw, lean=lean, lean_dir=leandir, lod=lod, dist=dist)
    # sun on the chest over time
    s_t = []
    for e in pE:
        p = e - [0, 0, 0.5]; dx, dy = q[:, 0] - p[0], q[:, 1] - p[1]; al = dx * su[0] + dy * su[1]; ac = np.abs(dx * su[1] - dy * su[0]); h = p[2] + al * tan_el - q[:, 2]
        s_t.append(not np.any((al > 0) & (h < q[:, 4]) & (ac < crown(h, q[:, 4], q[:, 5]) * 0.9)))
    s_t = np.array(s_t)
    print(len(q), "trees; per lod", np.bincount(lod, minlength=4), "closest", np.sort(dist)[:8].round(2))
    print("composed", log)
    print("sun:", "".join("#" if v else "." for v in s_t[::4][: 400]))
    return q, names, lod


if __name__ == "__main__":
    build()
