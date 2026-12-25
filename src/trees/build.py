"""Builds every tree of the film from seeds.

  python  src/trees/build.py gen <variant|all> [...]      grow, let it snow, mesh all LODs -> assets/trees_cache/<variant>.npz
  blender -b --python src/trees/build.py -- pack [name]   collect the cache into assets/<name>.blend and .json (default trees)

Levels 1-3 come from the snow as it fell, level 0 from the same snow with close-up details added (bare shoot ends, crumbs,
bark plates, lichen), so details can be changed without moving a branch. In level 0 of hero_* and mid_* the load of every
bough gets a shape of its own (pads.py), inside the outline of the plain snowfall. Levels 2 and 3 are matched to the finer
level with assets/trees_calib.json (tools/trees_test.py calib). The film is planted against heights, radii and outlines of
this version: after any change compare them with the old file,
and run tools/trees_test.py match for the steps between the levels.

The final ghost_* and small_* are made by ghosts.py and tools/ghosts_far.py; "gen" would write their first shapes back.

The first step needs numpy, numba and openvdb only (Blender's own Python will do, without Blender).
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
_lib = os.path.join(os.path.dirname(os.path.dirname(HERE)), "pylib")
if os.path.isdir(_lib) and _lib not in sys.path:
    sys.path.append(_lib)

import numpy as np                              # noqa: E402
from trees import geom, grow, pads, simplify   # noqa: E402
from trees import snowfall as SF               # noqa: E402

ASSETS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "assets")
CACHE = os.environ.get("TREES_CACHE") or os.path.join(ASSETS, "trees_cache")      # TREES_CACHE: a folder for tries
SLOTS = ("bark", "needles", "snow", "lichen")
_t0 = time.time()


def log(*a):
    print(f"[{time.time() - _t0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------ variants
# flakes: depth of the snowfall (m, before sheltering); sig: how slanted and turbulent the flakes come down;
# rim: where on a spray (random between the two, per branch) the springy tips begin that shed their snow.

HERO = dict(h=0.0125, flakes=0.20, wind=(0.12, 0.05), sig=0.42, p_wood=0.8, p_tip=0.12, p_side=0.30, gravity=0.5,
            compact=5, rim=(0.45, 0.85), dust=0.05, blur=0.95, close=(0.34, 0.56, 2.6, 2.6), lump=(0.42, 0.060, 0.42, 0.028),
            rime=0.7, n_snow=460000, n_needles=670000, n1=(58000, 60000), n2=(5200, 5200), tiers=13, lichen=60, mound=None,
            frost=(0.03, 0.42),
            # close-up details of level 0, full strength below the first height, gone above the second
            near=(3.6, 6.0), tips=0.72, crumble=0.60, crumbs=(1300, 2100, 220), drips=150, beard=80,
            pads=dict())                        # level 0: the snow of each bough gets its shape from pads.py (settings: pads.STYLE)
MID = dict(HERO, crumbs=(800, 1200, 140), drips=90, beard=25, n_snow=225000, n_needles=285000, n1=(42000, 44000), n2=(4000, 4000), tiers=10, lichen=10, flakes=0.22)
SMALL = dict(HERO, pads=None, tips=0.35, crumbs=(900, 500, 120), drips=40, beard=0, h=0.010, n_snow=110000, n_needles=80000, twig=(0.0024, 0.06), n1=(24000, 18000), n2=(2600, 1800), tiers=6, lichen=0,
             flakes=0.34, sig=0.5, p_tip=0.35, rim=(0.6, 1.1), compact=6, p_side=0.45, close=(0.29, 0.49, 3.6, 7.0), dust=0.03)
GHOST = dict(HERO, pads=None, tips=0.0, crumbs=(1000, 300, 120), drips=50, beard=0, h=0.0125, twig=(0.0024, 0.05), n_snow=205000, n_needles=90000, n1=(44000, 14000), n2=(5000, 1600), tiers=8, lichen=0,
             flakes=0.36, sig=0.70, wind=(0.35, 0.1), p_wood=0.9, p_tip=0.75, rim=(0.9, 1.3), p_side=0.75, compact=4,
             close=(0.29, 0.47, 3.4, 8.0), dust=0.0, blur=1.15, lump=(0.75, 0.075, 0.5, 0.030), rime=1.0, frost=(0.55, 0.5), white3=0.9)
SNAG = dict(HERO, pads=None, tips=0.0, crumbs=(500, 0, 60), drips=20, beard=60, n_snow=60000, n_needles=0, n1=(12000, 0), n2=(1500, 0), tiers=0, lichen=130, flakes=0.18, sig=0.30, p_wood=0.8, p_side=0.03,
            rime=0.9, compact=3, close=(0.40, 0.62, 2.0, 2.0))


def S(H, r0, **k):
    return dict(dict(H=H, r0=r0, lean=0.02, lean_az=1.0, wob=0.022, top_len=1.0, top_bend=0.4, top_az=2.0), **k)


VARIANTS = {
    # full skirts, medium load
    "hero_0": dict(HERO, seed=100, stems=[S(16.0, 0.155)], crown=dict(R=1.25, uw=0.16, p=0.70, foot=0.92, crown0=-1.0, dead_to=0.6)),
    # tall, bare lower trunk with dead twigs
    "hero_1": dict(HERO, seed=210, lichen=110, stems=[S(20.0, 0.185, lean=0.015, wob=0.018, top_len=1.4, top_bend=0.7)],
                   crown=dict(R=1.40, uw=0.30, p=0.74, foot=0.55, crown0=2.1, dead_to=3.6, asym=0.2)),
    # stocky and heavily loaded
    "hero_2": dict(HERO, seed=320, flakes=0.27, stems=[S(12.8, 0.150, lean=0.03, lean_az=4.0, top_bend=0.9)],
                   crown=dict(R=1.30, uw=0.14, p=0.78, foot=0.95, crown0=-1.0, load=1.12, dumped=0.06)),
    # leader broke long ago: two tops
    "hero_3": dict(HERO, n_snow=410000, seed=430, flakes=0.22,
                   stems=[S(17.6, 0.170, lean=0.035, lean_az=2.4, wob=0.028),
                          S(6.4, 0.062, fork=(0, 9.6), lean=0.20, lean_az=5.2, wob=0.03, top_bend=0.3,
                            crown=dict(R=0.72, uw=0.10, p=0.72, foot=0.6, crown0=0.35, dead_to=0.0))],
                   crown=dict(R=1.30, uw=0.20, p=0.72, foot=0.85, crown0=0.2, dead_to=1.6, asym=0.25)),
    # very tall thin spire, light load, much of it already fallen off
    "hero_4": dict(HERO, seed=540, flakes=0.15, lichen=140, stems=[S(21.5, 0.180, lean=0.012, wob=0.016, top_len=0.8, top_bend=0.3)],
                   crown=dict(R=1.12, uw=0.34, p=0.66, foot=0.5, crown0=2.9, dead_to=4.8, dumped=0.24, gap=0.12)),
    # leaning, ragged and one-sided
    "hero_5": dict(HERO, seed=650, flakes=0.21, stems=[S(14.4, 0.150, lean=0.075, lean_az=0.6, wob=0.035, base_curve=0.12, top_bend=0.8)],
                   crown=dict(R=1.25, uw=0.18, p=0.74, foot=0.8, crown0=-0.6, dumped=0.16, gap=0.14, asym=0.38, asym_az=3.6, ragged=0.34)),
    "mid_0": dict(MID, seed=700, stems=[S(11.0, 0.115)], crown=dict(R=1.00, uw=0.14, p=0.74, foot=0.95, crown0=-0.9)),
    "mid_1": dict(MID, seed=710, flakes=0.29, stems=[S(8.4, 0.095, lean=0.04, lean_az=3.0, top_bend=1.0)],
                  crown=dict(R=0.98, uw=0.12, p=0.82, foot=1.0, crown0=-0.9, load=1.15, dumped=0.05)),
    "mid_2": dict(MID, seed=720, stems=[S(6.8, 0.080, lean=0.06, lean_az=5.0, wob=0.03, top_bend=0.7)],
                  crown=dict(R=0.82, uw=0.12, p=0.80, foot=1.0, crown0=-0.9)),
    # two trees from one root
    "mid_3": dict(MID, seed=735, n_snow=220000, n_needles=290000, flakes=0.24,
                  stems=[S(9.8, 0.100, lean=0.03, lean_az=2.0), S(6.9, 0.075, x0=0.52, y0=0.30, lean=0.05, lean_az=0.5, crown=dict(R=0.72))],
                  crown=dict(R=0.88, uw=0.14, p=0.76, foot=0.95, crown0=-0.9)),
    "small_0": dict(SMALL, seed=800, stems=[S(4.6, 0.055, lean=0.05, top_len=0.6, top_bend=1.0)], mound=None,
                    crown=dict(R=0.88, uw=0.05, p=0.95, foot=1.25, crown0=-1.3, whorl=0.20, per=5, bend_low=-68., bend_top=-30., e_top=5., width=0.48, load=1.2, dumped=0.0)),
    "small_1": dict(SMALL, seed=810, stems=[S(3.1, 0.042, lean=0.08, lean_az=2.2, top_len=0.6, top_bend=1.3)], mound=None,
                    crown=dict(R=0.80, uw=0.04, p=1.0, foot=1.3, crown0=-1.2, whorl=0.18, per=5, bend_low=-68., bend_top=-30., e_top=5., width=0.50, load=1.2, dumped=0.0)),
    "small_2": dict(SMALL, seed=820, flakes=0.42, stems=[S(2.1, 0.030, lean=0.10, lean_az=4.0, top_len=0.5, top_bend=1.6)], mound=None,
                    crown=dict(R=0.72, uw=0.03, p=1.0, foot=1.35, crown0=-1.1, whorl=0.16, per=5, bend_low=-68., bend_top=-30., e_top=5., width=0.52, load=1.3, dumped=0.0)),
    "small_3": dict(SMALL, seed=830, flakes=0.36, stems=[S(1.35, 0.022, lean=0.05, top_len=0.35, top_bend=1.2),
                                                          S(0.9, 0.016, x0=0.42, y0=-0.2, lean=0.1, lean_az=5.5, top_len=0.3, crown=dict(R=0.32))],
                    mound=None, crown=dict(R=0.56, uw=0.03, p=1.0, foot=1.4, crown0=-1.0, whorl=0.14, per=5, bend_low=-66., bend_top=-30., e_top=5., width=0.52, load=1.2, dumped=0.0)),
    # rime plastered clumps of the ridge
    "ghost_0": dict(GHOST, seed=900, n_snow=265000, stems=[S(8.6, 0.12, lean=0.03, top_len=1.2, top_bend=1.2, wob=0.04),
                                                            S(6.6, 0.09, x0=-0.55, y0=0.25, lean=0.05, lean_az=3.0, top_len=1.0, top_bend=0.9, crown=dict(R=0.70))],
                    crown=dict(bend_low=-72., bend_top=-45., e_top=-5., whorl=0.20, per=5, width=0.50, R=0.95, uw=0.16, p=0.62, foot=0.9, crown0=-0.8, dumped=0.0, load=1.25, ragged=0.40, gap=0.15)),
    "ghost_1": dict(GHOST, seed=910, stems=[S(5.4, 0.085, lean=0.06, lean_az=0.3, top_len=1.1, top_bend=1.7, top_az=0.4, wob=0.05)],
                    crown=dict(bend_low=-72., bend_top=-45., e_top=-5., whorl=0.20, per=5, width=0.50, R=0.80, uw=0.14, p=0.60, foot=0.95, crown0=-0.8, dumped=0.0, load=1.25, ragged=0.42, gap=0.15)),
    "ghost_2": dict(GHOST, seed=920, n_snow=180000, flakes=0.5, mound=None,
                    stems=[S(3.3, 0.06, lean=0.10, lean_az=0.2, top_len=0.9, top_bend=1.5, top_az=0.2, wob=0.06),
                           S(2.3, 0.045, x0=0.6, y0=0.35, lean=0.1, lean_az=0.8, top_len=0.7, top_bend=1.4, top_az=0.3, crown=dict(R=0.5))],
                    crown=dict(bend_low=-72., bend_top=-45., e_top=-5., whorl=0.20, per=5, width=0.50, R=0.68, uw=0.12, p=0.62, foot=1.0, crown0=-0.7, dumped=0.0, load=1.3, ragged=0.40)),
    "snag_0": dict(SNAG, seed=950, stems=[S(9.5, 0.150, lean=0.03, wob=0.03, top_len=0.0, cut=8.1)], crown=dict(R=0.75, crown0=99, dead_to=7.8), dead_per_m=9),
    "snag_1": dict(SNAG, seed=960, stems=[S(6.2, 0.120, lean=0.11, lean_az=2.0, wob=0.04, top_len=0.0, cut=3.4)], crown=dict(R=0.6, crown0=99, dead_to=3.2), dead_per_m=8),
}


# ------------------------------------------------------------------------------------------------ gen

def pixel(z):
    """Smallest footprint of a pixel (metres) on a tree at height z when the camera skis past on a 31 degree slope."""
    z = np.asarray(z, np.float64)
    d = np.maximum(1.3, 0.857 * (z - 1.7)) + np.clip(-z - 0.1, 0, 1.5) * 4.0
    return 0.0016 * d


def skeleton(P):
    stems, segs, tabs, bid = [], [], [], 0
    for i, sp in enumerate(P["stems"]):
        sp = dict(sp); over = sp.pop("crown", {}); fork = sp.pop("fork", None); cut = sp.pop("cut", None)
        if fork:
            q, _, _ = grow.at(stems[fork[0]], fork[1])
            st = grow.stem(seed=P["seed"] + 17 * i, zbot=0.0, **sp)
            st[:, :3] += q
        else:
            st = grow.stem(seed=P["seed"] + 17 * i, **sp)
        cr = dict(P["crown"]); cr.update(over)
        sg, tb = grow.grow_stem(st, sp["H"], bid, P["seed"] + 31 * i + 1, dead_step=1.0 / P.get("dead_per_m", 8.0), **cr)
        if cut:                                     # a snapped trunk
            st = st[st[:, 4] <= cut]
            tb = tb[tb[:, 0] < cut - 0.1]; sg = sg[np.isin(sg[:, grow.BID], tb[:, 6])]
        bid = int(tb[:, 6].max()) + 1
        stems.append(st); segs.append(sg); tabs.append(tb)
    return stems, np.concatenate(segs), np.concatenate(tabs), bid


def volume_iso(f, lo=0.2, hi=0.7):
    """Threshold that keeps the snow volume when a field has been made coarser."""
    v = f[f > 0.02]
    n = int(v.sum())
    if n >= len(v) or n < 1:
        return 0.5
    return float(np.clip(np.partition(v, len(v) - n)[len(v) - n], lo, hi))


def count(p):
    return {q: int((p["m"] == i).sum()) for i, q in enumerate(SLOTS)}


def save(name, **d):
    """Write a new file and put it in place of the old one: a linked or half read copy of the old file stays as it was."""
    t = os.path.join(CACHE, f".{name}.{os.getpid()}.npz")
    np.savez(t, **d); os.replace(t, os.path.join(CACHE, name + ".npz"))


def gen(name, stats=False):
    P = VARIANTS[name]
    rng = np.random.default_rng(P["seed"])
    if os.environ.get("TREES_PADS") == "0":     # the plain snowfall as before, for comparisons
        P = dict(P, pads=None)
    h, sd = P["h"], P["seed"]
    stems, seg, tab, bid = skeleton(P)
    log(name, "segments", len(seg), "branches", len(tab))

    # voxel grid with the shoots and stems in it
    m = 0.32
    pts = np.concatenate([seg[:, :3]] + [s[:, :3] for s in stems])
    lo, hi = pts.min(0) - m, pts.max(0) + m
    if P["mound"]:
        lo[:2] = np.minimum(lo[:2], -P["mound"][2] * 1.25); hi[:2] = np.maximum(hi[:2], P["mound"][2] * 1.25)
    lo[2] = -1.5; hi[2] += 0.15
    dims = (np.ceil((hi - lo) / h).astype(int) // 4 + 1) * 4
    grid = np.zeros(dims, np.uint8); bg = np.full(dims, -1, np.int16)
    ox, oy, oz = lo
    dead = np.zeros(bid + 1, bool); dead[tab[:, 6].astype(int)] = tab[:, 4] > 0.5
    SF.raster_segments(grid, bg, seg, dead, ox, oy, oz, h, 0.011, 0.55, sd, *P["rim"])
    for st in stems:
        SF.raster_stem(grid, bg, st, ox, oy, oz, h, -1)
    if P["mound"]:
        SF.mound(grid, ox, oy, oz, h, *P["mound"], sd + 4)

    # snowfall, then some branches drop their load, then a last dusting
    wx, wy = P["wind"]
    A = dims[0] * dims[1] + dims[2] * (dims[0] + dims[1]) * P["sig"] * 0.8
    n = int(A * P["flakes"] / h)

    def fall(n, s):
        return SF.snowfall(grid, bg, n, wx, wy, P["sig"], P["p_wood"], P["p_tip"], P["p_side"], P["gravity"], P["compact"], s, 2)

    dump = np.zeros(bid + 1); dump[tab[:, 6].astype(int)] = tab[:, 3] * rng.uniform(0.7, 1.0, len(tab))
    store = os.path.join(os.environ["TREES_SIM"], name + ".npz") if os.environ.get("TREES_SIM") else None      # for quick tries: keep the snowfall
    if store and os.path.exists(store):
        z = np.load(store); grid[:] = z["grid"]; bg[:] = z["bg"]
    else:
        k = fall(n, sd + 5)
        log("grid", dims, "flakes", n, "stuck", k, "snow m3", round(k * h ** 3, 2))
        SF.shed(grid, bg, dump, 0.55, h, sd)
        if P["dust"] > 0:
            fall(int(n * P["dust"]), sd + 6)
        if store:
            os.makedirs(os.path.dirname(store), exist_ok=True); np.savez(store, grid=grid, bg=bg)
    pil = SF.pillows(grid, bg, bid, ox, oy, oz, h)

    # skin
    def skin(grid):
        f = SF.snow_field(grid, 8)
        c0, c1, cw, cz = P["close"]
        wide = SF.blur(f, cw, cz)
        f = SF.close_gaps(SF.blur(f, P["blur"]), wide, c0, c1)
        del wide
        a1, w1, a2, w2 = P["lump"]
        return SF.grain(f, ox, oy, oz, h, a1, w1, a2, w2, sd)

    # what can be seen
    dirs = SF.directions(72)
    mid = 0.5 * (seg[:, :3] + seg[:, 3:6]).astype(np.float64)
    zz = mid[:, 2]

    def sight(grid, f, h=h):
        vg = SF.solid_grid(grid, f)
        SF.add_foliage(vg, seg, ox, oy, oz, 2 * h, 0.9 * (P["h"] / h))
        vis, upv = SF.visibility(vg, mid, np.zeros_like(mid), dirs, ox, oy, oz, 2 * h, 1.6)

        def seen(v, t, off):
            n = geom.normals(v, t).astype(np.float64)
            return SF.visibility(vg, v.astype(np.float64) + n * off, n, dirs, ox, oy, oz, 2 * h, 1.0)[0]
        return vis, upv, seen

    # levels 1-3 are made from the snow as it fell; level 0 gets close-up details on top of the same snow:
    # shoots that poke out and crumbling undersides (the outline stays the same)
    f = skin(grid)
    vis1, upv1, seen1 = sight(grid, f)
    g0 = grid.copy(); hh = h                    # hh: voxels of the close-up snow
    if P["pads"] is not None:                   # the load of every live bough in its real shape; the rest stays as it fell
        # short boughs and the spire keep the round lumps of the plain snowfall: they are plastered in the photos too
        live = np.zeros(bid + 2, bool); live[tab[:, 6].astype(int)] = (tab[:, 4] < 0.5) & (tab[:, 5] < 0.90) & (tab[:, 2] > 0.40)
        E = pads.snow_above(grid, seg, ox, oy, oz, h); hh = P["pads"].get("h", 0.010)
        g0[(g0 == SF.SNOW) & live[bg]] = SF.EMPTY
        d2 = tuple(int(x) for x in (np.ceil((hi - lo) / hh).astype(int) // 4 + 1) * 4)
        fp = pads.resample(skin(g0), h, d2, hh)
        lim = pads.limit(f, h, lo, seg, vis1); far = pads.beyond(seg, lim)                  # never wider than the plain snowfall
        pads.field(fp, hh, seg, E, upv1, live, lo, lim, sd + 30, P["pads"], threads=int(os.environ.get("NUMBA_NUM_THREADS", 6)))
        pads.clip(fp, hh, ox, oy, oz, lim)
        g0 = np.zeros(d2, np.uint8); b2 = np.zeros(d2, np.int16)
        for st in stems:
            SF.raster_stem(g0, b2, st, ox, oy, oz, hh, -1)
        del b2
        f0 = SF.crumble(fp, ox, oy, oz, hh, P["pads"].get("crumble", 0.25), sd + 21, *P["near"])
        log("pads", int(live.sum()), "snow m3", round(float(fp.sum()) * hh ** 3, 2), "was", round(float(f.sum()) * h ** 3, 2))
    elif P["tips"] > 0:
        SF.bare_tips(g0, seg, ox, oy, oz, h, sd + 20, *P["near"], P["tips"])
        log("snow without hold", SF.drop_floating(g0, int((P["near"][1] + 0.3 - oz) / h)))
    if P["pads"] is None:
        f0 = SF.crumble(skin(g0) if P["tips"] > 0 else f, ox, oy, oz, h, P["crumble"], sd + 21, *P["near"])
    vis, upv, seen = sight(g0, f0, hh)
    if P["pads"] is not None:
        vis[far] = 0.0
    del g0
    buried = SF.sample(f0, mid, ox, oy, oz, hh)
    sv, sf = geom.isosurface(f0, hh, lo, 0.48)
    sv, sf = geom.drop_small(sv, sf, 260 if P["pads"] is None else 40)
    del f0
    q = seen(sv, sf, hh)
    a0 = geom.area(sv, sf)
    sv, sf, q = geom.compact(sv, sf[q[sf].max(1) > 0.02], q)
    log("snow faces", len(sf), "area", round(a0, 1), "visible", round(geom.area(sv, sf), 1), "visible shoots", int((vis > 0.03).sum()))
    if stats:
        for a, b in ((-9, 0), (0, 2), (2, 4), (4, 7), (7, 11), (11, 30)):
            w = (zz >= a) & (zz < b)
            print(a, b, "n", int(w.sum()), "vis hist", np.histogram(vis[w], [0, .012, .03, .06, .1, .15, .2, .3, .5, 1])[0], flush=True)

    # level 0: real needles and a snow skin of 1-2 cm where the camera comes close
    def edge(v, q):                             # wanted length of the edges for a lens that passes 1.7 m from the trunk
        d = np.hypot(np.maximum(1.67 - np.hypot(v[:, 0], v[:, 1]), 0.45), v[:, 2] - 1.7)
        e = 0.0085 * np.clip(d / 0.9, 0.85, 9) ** 1.5 * np.clip(0.22 / (q + 1e-3), 1, 9) * np.where(v[:, 2] < 0.05, 3.0, 1.0)
        return np.where(e < 0.026, e, 1e3)

    e = edge(sv, q); a = 0.5 * np.linalg.norm(np.cross(sv[sf[:, 1]] - sv[sf[:, 0]], sv[sf[:, 2]] - sv[sf[:, 0]]), axis=1)
    s = max(1.0, math.sqrt((a / (0.6 * e[sf].mean(1) ** 2)).sum() / (0.55 * P["n_snow"])))
    v0, f0 = simplify.simplify(sv, sf, min(int(0.75 * P["n_snow"]), len(sf)),
                               weight=(0.0021 / pixel(sv[:, 2])) ** 3.5 * np.clip(q / 0.45, 0.15, 1.0) ** 2.5, keep=s * e)
    n0 = len(f0); v0, f0, s2 = geom.refine(v0, f0, edge(v0, seen(v0, f0, hh)), P["n_snow"])
    log("snow skin simplified", n0, "refined", len(f0), "edges mm", round(8.5 * s, 1), round(8.5 * s2, 1))
    v0 = geom.roughen(v0, f0, sd + 3)
    parts = [geom.snow_part(v0, f0)] + loose_snow(P, v0, f0, seen(v0, f0, hh), seg, mid, vis, upv, buried)
    num = np.zeros(len(seg))
    if P["n_needles"]:
        mul, num, g = geom.needle_plan(seg, vis, pixel(zz), P["n_needles"], buried=buried)
        log("needles", int(num.sum()), "pressure", round(g, 2), "real ones", int(num[mul < 1.1].sum()), "stand for",
            np.round(np.percentile(mul[num > 0], [10, 50, 90]), 1))
        parts.append(geom.needles(seg, upv, mul, num, sd + 9, *P["frost"], wind=(-wx, -wy), blunt=0.25))
    bare = seg[:, grow.NEED] < 0.3
    r0, v0 = P.get("twig", (0.0017, 0.03))      # thinnest twig near the camera, least visibility
    near = (zz < 3.2) & (num > 0.5) & (vis > 0.04) & (buried < 0.8)         # beside the camera path no needle without its twig
    show = near | (vis > v0) & (seg[:, grow.RAD] > np.where(zz < 3.5, np.where(vis > 0.07, r0, 1.4 * r0), np.where(bare, 0.003, 0.0055)))
    parts.append(geom.twigs(seg, np.where(show, vis, 0), upv, sd + 10, rmin=0.0, rthin=0.0026, tilt=0.66))

    def bark(bands):
        out = []
        for i, st in enumerate(stems):
            b = [(max(a, st[0, 4]), min(b, st[-1, 4] - 0.01), d, q) for a, b, d, q in bands]
            out.append(geom.trunk(st, [x for x in b if x[1] > x[0] + 0.1], sd + 11 + i, P["wind"], P["rime"]))
        return out

    for i, st in enumerate(stems):              # the lowest metres of the trunk at arm's length
        if st[0, 4] < -0.5:
            top = min(2.7, st[-1, 4] - 0.05)
            parts += geom.bark_near(st, -0.05, top, 0.0085, int(np.clip(2 * math.pi * np.interp(0.5, st[:, 4], st[:, 3]) / 0.009, 24, 130)), sd + 11 + i, P["wind"], P["rime"])
    parts += [p for st, p in zip(stems, bark([(-1.5, 0.0, 0.03, 48), (2.66, 3.6, 0.014, 84), (3.55, 99, 0.08, 11)])) if st[0, 4] < -0.5]
    parts += [p for st, p in zip(stems, bark([(-0.05, 3.2, 0.014, 84), (3.15, 99, 0.08, 11)])) if st[0, 4] >= -0.5]
    if P["lichen"]:
        k = np.nonzero((zz > 0.25) & (zz < 9) & (seg[:, grow.ORD] < 2.5) & (vis1 > 0.02) & (bare | (vis1 < 0.12)) & (seg[:, grow.RAD] < 0.02))[0]
        w = np.where(dead[seg[k, grow.BID].astype(int)], 9.0, 1.0)
        k = rng.choice(k, min(P["lichen"], len(k)), replace=False, p=w / w.sum())
        hang = (seg[k, :3], rng.uniform(0.05, 0.24, len(k)) * rng.uniform(0.5, 1.3, len(k)), rng.integers(12, 40, len(k)))
        on = show[k]                            # only on twigs that are drawn
        parts.append(geom.lichen(hang[0][on], hang[1][on], hang[2][on], sd + 12, foot=0.016, splay=0.30))
        if P["beard"]:                          # more of it where the camera passes, long on the dead twigs
            r2 = np.random.default_rng(sd + 13); dd = dead[seg[:, grow.BID].astype(int)]
            k = np.nonzero((zz > 0.5) & (zz < 4.2) & (seg[:, grow.ORD] < 3.5) & (vis > 0.03) & show & (buried < 0.3) & (bare | (vis < 0.12)) & (seg[:, grow.RAD] < 0.02))[0]
            w = np.where(dd[k], 14.0, 1.0)
            k = r2.choice(k, min(P["beard"], len(k)), replace=False, p=w / w.sum())
            parts.append(geom.lichen(seg[k, :3], np.where(dd[k], r2.uniform(0.08, 0.34, len(k)), r2.uniform(0.04, 0.14, len(k))), r2.integers(26, 72, len(k)), sd + 14, width=0.0025, segs=5, foot=0.016, splay=0.25))
    lod = {0: geom.join(parts)}
    if P["tips"] > 0.5:                         # open crowns: no lump of snow may hang in the air beside the camera path
        lod[0], big, crumbs = geom.drop_unheld(lod[0], 4.5)
        log("lumps without hold taken away", len(big), "largest cm", np.round(100 * big[:6]).astype(int), "crumbs", crumbs)
    if P["pads"] is not None:
        log("points held in", *pads.hold(lod[0], lim))
    log("L0", count(lod[0]), len(lod[0]["f"]))

    # level 1 (12-60 m) and 2 (60-250 m): the same shoots and the same snow field, coarser
    # with pads they keep the plain snowfall: made from the pads, level 1 came out 31 % darker than level 2 beside it
    f1, vis, upv, seen = SF.halve(f), vis1, upv1, seen1
    v1, t1 = geom.isosurface(f1, 2 * h, lo, volume_iso(f1))
    v1, t1 = geom.drop_small(v1, t1, 24)
    q = seen(v1, t1, 2 * h)
    v1, t1, q = geom.compact(v1, t1[q[t1].max(1) > 0.03], q)
    v1, t1 = simplify.simplify(v1, t1, P["n1"][0], weight=np.clip(q / 0.4, 0.2, 1) ** 2)
    f2 = SF.blur(SF.halve(f1), 0.6); del f1, f
    v2, t2 = geom.isosurface(f2, 4 * h, lo, volume_iso(f2))
    v2, t2 = geom.drop_small(v2, t2, 20)
    q = seen(v2, t2, 2 * h)
    v2, t2, q = geom.compact(v2, t2[q[t2].max(1) > 0.05], q)
    v2, t2 = simplify.simplify(v2, t2, P["n2"][0], weight=np.clip(q / 0.4, 0.2, 1) ** 2)
    for lv, (v, t), nn, vmin, rmin in ((1, (v1, t1), P["n1"][1], 0.05, 0.006), (2, (v2, t2), P["n2"][1], 0.09, 0.03)):
        parts = [geom.snow_part(v, t)]
        if nn:
            # real needles overlap a lot, big stand-ins do not: less area gives the same cover
            mul, num, g = geom.needle_plan(seg, np.where(vis > vmin, vis, 0), np.full(len(seg), 0.02 if lv == 1 else 0.1), nn,
                                           per_m=760.0 * (0.88 if lv == 1 else 0.72), inner=1.0)
            parts.append(geom.needles(seg, upv, mul, num, sd + 9, *P["frost"], wind=(-wx, -wy), le=0.38 if lv == 1 else 0.28))
        show = (seg[:, grow.RAD] > np.where(bare, 0.5, 1.0) * rmin) & (vis > vmin)
        parts.append(geom.twigs(seg, np.where(show, 1, 0), upv, sd + 10, rmin=0.0, rthin=0.012 if lv == 1 else 1.0))
        parts += bark([(-1.5, 5.0, 0.12, 12), (4.9, 99, 0.35, 8)] if lv == 1 else [(-1.5, 99, 1.2, 5)])
        if lv == 1 and P["lichen"]:
            parts.append(geom.lichen(hang[0], hang[1], np.maximum(hang[2] // 5, 2), sd + 12, width=0.012, segs=2))
        lod[lv] = geom.join(parts)
        log(f"L{lv}", count(lod[lv]), len(lod[lv]["f"]))
    lod[3] = far_tree(P, stems, seg, v2, pil, h)
    log("L3", len(lod[3]["f"]))

    info = describe(P, stems, seg, v2, pil, tab, h, lod)
    os.makedirs(CACHE, exist_ok=True)
    d = {f"L{l}_{k}": v for l, p in lod.items() for k, v in p.items()}
    save(name, info=json.dumps(info), **d)
    log(name, "done, triangles", [len(p["f"]) for p in lod.values()])


def loose_snow(P, v, f, q, seg, mid, vis, upv, buried):
    """Crumbs along rims, undersides and caught between the needles, and small drips of snow, near the camera path only."""
    rng = np.random.default_rng(P["seed"] + 60)
    c = v[f].mean(1); e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    n = np.cross(e1, e2); a = np.linalg.norm(n, axis=1); n = n / (a[:, None] + 1e-12); s = q[f].mean(1)
    lo, hi = P["near"]
    fade = np.clip((hi - c[:, 2]) / (hi - lo), 0, 1) ** 2 * (c[:, 2] > -0.1)
    out = []
    w = a * fade * (0.02 + np.clip((0.15 - n[:, 2]) / 0.65, 0, 1)) * np.clip(s / 0.25, 0.0, 1)
    k = rng.choice(len(f), min(P["crumbs"][0], int((w > 0).sum())), replace=False, p=w / w.sum()) if w.sum() > 0 else []
    if len(k):
        r = np.clip(rng.lognormal(math.log(0.0021), 0.35, len(k)), 0.0012, 0.0042)
        t = rng.dirichlet((1, 1, 1), len(k)); p = (v[f[k]] * t[:, :, None]).sum(1)
        out.append(geom.crumbs(p + n[k] * (0.35 * r)[:, None], np.repeat([[0, 0, 0.4]], len(k), 0), r, P["seed"] + 61))
    z = mid[:, 2]; l = np.linalg.norm(seg[:, 3:6] - seg[:, :3], axis=1)
    w = l * (seg[:, grow.NEED] > 0.3) * (vis > 0.08) * np.clip(upv / 0.3, 0, 1) * (buried < 0.2) * np.clip((hi - z) / (hi - lo), 0, 1) ** 2 * (z > -0.1)
    k = rng.choice(len(seg), min(P["crumbs"][1], int((w > 0).sum())), replace=False, p=w / w.sum()) if w.sum() > 0 and P["crumbs"][1] else []
    if len(k):
        r = np.clip(rng.lognormal(math.log(0.0024), 0.45, len(k)), 0.0013, 0.0052)
        d = (seg[k, 3:6] - seg[k, :3]) / l[k, None]
        side = np.cross(seg[k, 6:9], d)
        p = seg[k, :3] + d * (l[k] * rng.random(len(k)))[:, None] + side * rng.normal(0, 0.006, len(k))[:, None] + seg[k, 6:9] * (0.0025 + 0.5 * r)[:, None]
        out.append(geom.crumbs(p, d * 0.8, r, P["seed"] + 62))
    w = a * fade * np.clip((0.0 - n[:, 2]) / 0.6, 0, 1) * (s > 0.06)
    k = rng.choice(len(f), min(P["crumbs"][2], int((w > 0).sum())), replace=False, p=w / w.sum()) if w.sum() > 0 else []
    if len(k):                                  # clods that have half come loose
        r = np.clip(rng.lognormal(math.log(0.0070), 0.35, len(k)), 0.004, 0.013)
        out.append(geom.crumbs(c[k] - n[k] * (0.25 * r)[:, None], np.repeat([[0, 0, 0.3]], len(k), 0), r, P["seed"] + 64))
    w = a * fade * (n[:, 2] < -0.30) * (s > 0.10) * (c[:, 2] > 0.35)
    k = rng.choice(len(f), min(P["drips"], int((w > 0).sum())), replace=False, p=w / w.sum()) if w.sum() > 0 else []
    if len(k):
        r = rng.uniform(0.0055, 0.0120, len(k)); ln = np.clip(rng.lognormal(math.log(0.016), 0.45, len(k)), 0.008, 0.036)
        out.append(geom.drips(c[k] + (0, 0, 0.008), n[k, :2], ln + 0.008, r, P["seed"] + 63))
    return out


def outline(points, zs, dz, nphi, q=0.93):
    """Crown radius (a quantile) per height and azimuth sector."""
    ph = np.floor((np.arctan2(points[:, 1], points[:, 0]) / (2 * math.pi) % 1.0) * nphi).astype(int) % nphi
    r = np.hypot(points[:, 0], points[:, 1])
    out = np.zeros((len(zs), nphi))
    for i, z in enumerate(zs):
        k = np.abs(points[:, 2] - z) < dz
        for j in range(nphi):
            w = k & (ph == j)
            out[i, j] = np.quantile(r[w], q) if w.sum() > 3 else 0.0
    return out


def far_tree(P, stems, seg, snow_v, pil, h, budget=396):
    """A few hundred triangles: a thin dark core with the biggest snow pillows as white shingles, dark fringes below them.
    Everything uses the needle material, whiteness sits in the frost colour (tuned against level 2 by tools/trees_test.py calib)."""
    rng = np.random.default_rng(P["seed"] + 50)
    H = max(s[-1, 2] for s in stems)
    trunks = [geom.trunk(st, [(-1.5, st[-1, 4] - 0.01, 1.0, 5)] if not P["tiers"] else [(-1.5, 0.25 * H, 0.125 * H + 0.75, 4)],
                         P["seed"], P["wind"], P["rime"]) for st in stems]
    if not P["tiers"]:
        return geom.join(trunks)
    V, F, C, M = [], [], [], []

    def add(pts, tris, frost, mat=geom.NEEDLES):
        o = len(V); V.extend(pts); F.extend([(o + a, o + b, o + c) for a, b, c in tris]); M.extend([mat] * len(tris))
        C.extend([(min(max(q, 0.0), 1.0), 0.45, 0.0, 1.0) for q in frost])

    pts = np.concatenate([seg[:, :3], snow_v])
    # core per stem
    for st in stems:
        Hs = st[-1, 4]; ns, nr = 5, 7 if len(stems) == 1 else 5
        z0 = max(-1.2, min(seg[seg[:, grow.NEED] > 0.3][:, 2].min(), 0.4 * H))
        ss = np.linspace(max(z0, st[0, 4]), Hs, nr) if st[0, 4] < -0.5 else np.linspace(0.1 * Hs, Hs, nr)
        ring = []
        for a, s_ in enumerate(ss):
            c = grow.at(st, s_)[0]
            d = np.abs(pts[:, 2] - c[2]) < 0.05 * H + 0.1
            r = np.hypot(pts[d, 0] - c[0], pts[d, 1] - c[1])
            r = np.quantile(r[r < 2.0], 0.6) * 0.8 if (r < 2.0).sum() > 9 else 0.05
            r = 0.03 if a == nr - 1 else r
            ring.append([(c[0] + r * math.cos(6.2832 * (j + 0.5 * (a % 2)) / ns), c[1] + r * math.sin(6.2832 * (j + 0.5 * (a % 2)) / ns), c[2]) for j in range(ns)])
        T = []
        for a in range(nr - 1):
            for j in range(ns):
                p, q = a * ns + j, a * ns + (j + 1) % ns
                T += [(p, q, q + ns), (p, q + ns, p + ns)]
        add(sum(ring, []), T, [0.10 + 0.5 * (i // ns / (nr - 1)) ** 3 for i in range(ns * nr)])
    left = budget - len(F) - sum(len(t["f"]) for t in trunks)
    # shingles: per height band the biggest pillows, enlarged to cover for the ones left out
    n = np.maximum(pil[:, 0], 1.0); c = pil[:, 5:8] / n[:, None]
    ok = np.nonzero((pil[:, 0] * h ** 3 > 2e-5) & (c[:, 2] > -0.9))[0]
    m = max(1, left // 3); nb = P["tiers"]
    edge = np.linspace(-0.9, H + 0.05, nb + 1)
    k = np.clip(np.digitize(c[ok, 2], edge) - 1, 0, nb - 1)
    ext = {}
    for b in ok:
        q = pil[b, 8:14] / n[b]; x, y, z = c[b]
        K = np.array([[q[0] - x * x, q[1] - x * y, q[2] - x * z], [q[1] - x * y, q[3] - y * y, q[4] - y * z], [q[2] - x * z, q[4] - y * z, q[5] - z * z]]) + np.eye(3) * 1e-5
        w, U = np.linalg.eigh(K)
        ext[b] = (np.sqrt(w), U)
    face = np.array([ext[b][0][2] * ext[b][0][1] for b in ok])
    want = np.array([math.sqrt(max(face[k == t].sum(), 0)) for t in range(nb)])
    share = np.floor(m * want / want.sum()).astype(int)
    for t in range(nb):
        idx = np.nonzero(k == t)[0]
        idx = idx[np.argsort(-face[idx])][:max(share[t], 1)]
        if not len(idx):
            continue
        grow_ = min(math.sqrt(face[k == t].sum() / face[idx].sum()), 1.5)
        for i in idx:
            b = ok[i]; w, U = ext[b]; p = c[b]
            e1, e2, nn = U[:, 2], U[:, 1], U[:, 0]
            out = np.array([p[0], p[1], 0.0]) - np.array([*grow.at(stems[0], max(min(p[2], stems[0][-1, 4]), -1.4))[0][:2], 0.0])
            if nn @ (out / (np.linalg.norm(out) + 1e-6) + (0, 0, 0.7)) < 0:
                nn = -nn
            if e1[2] > 0:
                e1 = -e1                         # e1 points down the slope of the pillow
            if np.cross(e1, e2) @ nn < 0:
                e2 = -e2
            a1, a2 = 1.75 * w[2] * grow_, 1.75 * w[1] * grow_
            p = p + nn * w[0]
            j = rng.uniform(0.8, 1.2, 4)
            fr = rng.uniform(0.75, 1.1)
            add([p - e1 * a1 * j[0], p - e2 * a2 * j[1] + e1 * 0.35 * a1, p + e1 * a1 * j[2], p + e2 * a2 * j[3] + e1 * 0.35 * a1], [(0, 1, 2), (0, 2, 3)], [fr] * 4, geom.SNOW)
            q = p + e1 * a1 * 0.4 - nn * w[0] * 1.6
            add([q - e2 * a2 * 1.05, q + np.array([0, 0, -0.45 * a1 - 0.12]) + out * 0.05, q + e2 * a2 * 1.05], [(0, 1, 2)], [0.10, 0.04, 0.10])
    o = geom.join([geom.part(V, F, C, geom.NEEDLES)] + trunks)
    o["m"][:len(M)] = M
    return o


def describe(P, stems, seg, snow_v, pil, tab, h, lod):
    pts = np.concatenate([seg[:, :3], snow_v] + [s[:, :3] for s in stems])
    pts = pts[pts[:, 2] > -0.2]
    H = float(max(pts[:, 2].max(), max(s[-1, 2] for s in stems)))
    zs = np.linspace(0, H, 21)
    r = outline(pts, zs, 0.03 * H + 0.05, 8, 0.95)
    st = stems[0]
    top = st[-1, :3]
    sites, used = [], np.zeros((0, 3))
    for b in np.argsort(-pil[:, 0]):
        if len(sites) >= 60 or pil[b, 0] * h ** 3 < 0.0008:
            break
        p = pil[b, 1:4] / pil[b, 4]
        if p[2] < 0.6 or (len(used) and (np.linalg.norm(used - p, axis=1) < 0.22).any()):
            continue
        used = np.vstack([used, p])
        sites.append([round(float(x), 3) for x in p] + [round(float(np.clip((3 * pil[b, 0] * h ** 3 / (4 * math.pi)) ** (1 / 3), 0.05, 0.35)), 3)])
    live = tab[tab[:, 4] == 0]
    return dict(height=round(H, 2), crown_radius=round(float(r.max()), 2),
                radius_profile=[[round(float(z), 2), round(float(q.mean()), 2), round(float(q.max()), 2)] for z, q in zip(zs, r)],
                trunk_radius=round(float(np.interp(0, st[:, 4], st[:, 3])), 3),
                stems=[[round(float(x), 2) for x in (*grow.at(s, max(0, s[0, 4]))[0], s[-1, 4])] for s in stems],
                lean_deg=round(math.degrees(math.atan2(math.hypot(top[0], top[1]), top[2])), 1), top=[round(float(x), 2) for x in top],
                branches_from=round(float(live[:, 0].min()), 2) if len(live) > 1 else round(H, 2),
                triangles={f"L{l}": len(p["f"]) for l, p in lod.items()}, snow_sites=sites)


# --------------------------------------------------------------------------------------------- debris

def debris():
    """Loose bits for the snow surface, lying flat around the origin: fallen_twig_0..3 and cone_scale_litter."""
    d, tris = {}, {}
    for i, (L, wd) in enumerate(((0.30, 0.52), (0.22, 0.60), (0.36, 0.38), (0.15, 0.62))):
        out = np.empty((20000, grow.NC), np.float32)
        n = grow.branch(out, 0, np.array([-0.45 * L, 0.0, 0.004]), 0.0, 0.03, 0.0, 0.05, L, 0.0, wd, 0.10, 0, 0.0022, 0.0, False, 1.0, 0.021, 0.8, 40 + i)
        seg = out[:n].copy()
        seg[:, [2, 5]] = np.maximum(seg[:, [2, 5]] * 0.35, 0.0) + 0.006 + 0.012 * np.abs(seg[:, [0, 3]])
        l = np.linalg.norm(seg[:, 3:6] - seg[:, :3], axis=1)
        num = 620.0 * l * (seg[:, grow.NEED] > 0.3)
        up = np.full(n, 0.35)
        p = geom.join([geom.needles(seg, up, np.ones(n), num, 50 + i, 0.02, 0.22), geom.twigs(seg, np.ones(n), up, 60 + i, rmin=0.0, rthin=0.0014, frost=0.3)])
        d[f"fallen_twig_{i}"] = p
    rng = np.random.default_rng(77)
    V, F, C = [], [], []
    for q in range(170):                    # fan-shaped cone scales, thinning out from the middle
        x, y = rng.normal(0, 0.16, 2); a = rng.uniform(0, 6.283); r = rng.uniform(0.006, 0.011); tilt = rng.normal(0, 0.35, 2)
        t = np.linspace(-0.95, 0.95, 5); pts = np.concatenate([[(0, 0, 0)], np.stack([r * np.cos(t), r * np.sin(t), 0.25 * r * (1 - np.abs(t))], 1)])
        ca, sa = math.cos(a), math.sin(a)
        pts = np.stack([ca * pts[:, 0] - sa * pts[:, 1], sa * pts[:, 0] + ca * pts[:, 1], pts[:, 2]], 1)
        pts[:, 2] += 0.002 + pts[:, 0] * tilt[0] + pts[:, 1] * tilt[1]; pts[:, 2] -= min(pts[:, 2].min(), 0) * 0.7
        o = 6 * q; V.append(pts + (x, y, 0)); F += [(o, o + k, o + k + 1) for k in range(1, 5)]
        C += [(0.05 * rng.random(), rng.random(), 0.25 * rng.random(), 1)] * 6
    scales = geom.part(np.concatenate(V), F, C, geom.BARK)
    m = 420; xy = rng.normal(0, 0.2, (m, 2)); a = rng.uniform(0, 6.283, m); l = rng.uniform(0.014, 0.026, m)
    e = np.stack([np.cos(a), np.sin(a)], 1); w = np.stack([-e[:, 1], e[:, 0]], 1) * 0.0011; z = rng.uniform(0.001, 0.004, (m, 3, 1))
    nv = np.concatenate([np.stack([xy - w, xy + w, xy + e * l[:, None]], 1), z], 2).reshape(-1, 3)
    c = np.zeros((3 * m, 4)); c[:, 0] = 0.03; c[:, 1] = np.repeat(rng.random(m), 3); c[:, 3] = 1
    d["cone_scale_litter"] = geom.join([scales, geom.part(nv, np.arange(3 * m), c, geom.NEEDLES)])
    os.makedirs(CACHE, exist_ok=True)
    info = dict(extras=True, triangles={k: len(p["f"]) for k, p in d.items()})
    save("debris", info=json.dumps(info), **{f"{k}_{q}": v for k, p in d.items() for q, v in p.items()})
    log("debris", info["triangles"])


# ----------------------------------------------------------------------------------------------- pack

def tune(col, mat, faces, k):
    """Scale the frost of the foliage (of the bark on a tree without needles)."""
    w = np.zeros(len(col), bool); w[faces[mat == (geom.NEEDLES if (mat == geom.NEEDLES).any() else geom.BARK)].ravel()] = True
    c = col.copy(); c[w, 0] = np.clip(c[w, 0] * k, 0, 1)
    return c


def datablocks(names=None, lods=None, calibrated=True):
    """Mesh datablocks from the cache: {variant: {lod or extra name: mesh}}, metadata. Runs inside Blender."""
    from shared import bl
    from trees import materials
    mats = materials.all_materials()
    out, meta = {}, {}
    p = os.path.join(ASSETS, "trees_calib.json")
    calib = json.load(open(p)) if os.path.exists(p) and calibrated else {}
    for name in names or [v for v in list(VARIANTS) + ["debris"] if os.path.exists(os.path.join(CACHE, v + ".npz"))]:
        z = np.load(os.path.join(CACHE, name + ".npz"))
        meta[name] = json.loads(str(z["info"]))
        out[name] = {}
        for key in sorted({k.rsplit("_", 1)[0] for k in z.files if k != "info"}):
            lod = int(key[1:]) if name != "debris" else key
            if lods is not None and lod not in lods:
                continue
            v, f, c, mi = (z[f"{key}_{q}"] for q in ("v", "f", "col", "m"))
            if key in calib.get(name, {}):          # [width factor, frost factor] found by tools/trees_test.py calib
                wd, fr = calib[name][key]
                v = v * np.array([wd, wd, 1.0], np.float32); c = tune(c, mi, f, fr)
            used = np.unique(mi)
            remap = np.zeros(8, np.int32); remap[used] = np.arange(len(used))
            ob = bl.mesh(key if name == "debris" else f"{name}_{key}", v, f, None, materials=[mats[i] for i in used], mat_index=remap[mi])
            a = ob.data.color_attributes.new("Col", "BYTE_COLOR", "POINT")
            a.data.foreach_set("color", c.ravel())
            out[name][lod] = ob
    return out, meta


def pack(name="trees"):
    """Write assets/<name>.blend and assets/<name>.json from the cache."""
    from shared import bl
    import bpy
    bl.reset()
    obs, meta = datablocks()
    os.makedirs(ASSETS, exist_ok=True)
    json.dump(meta, open(os.path.join(ASSETS, name + ".json"), "w"), indent=1)
    path = os.path.join(ASSETS, name + ".blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
    print("saved", path, round(os.path.getsize(path) / 1e6), "MB,", sum(len(o) for o in obs.values()), "meshes", flush=True)


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if a[0] == "gen":
        for v in (list(VARIANTS) + ["debris"] if "all" in a else a[1:]):
            if v == "debris":
                debris()
            elif v in VARIANTS:
                gen(v, "stats" in a)
    elif a[0] == "pack":
        pack(*a[1:2])
