"""Test renders of the tree library in the film's light.

blender53 -b --python tools/trees_test.py -- <source> <out prefix> <mode> [options]
source: cache (assets/trees_cache, straight from the generator), blend (assets/trees.blend through trees.load) or the
        path of another library file
modes:  lineup [variants...]      every variant at level 0 side by side
        lods [variants...]        each level next to its neighbour at the distance where the film switches, plus numbers
        single <variant>          the required 1.5, 4, 12 and 40 m views with the film lens
        glade [seed]              about 40 trees on the 30 degree slope at eye height
        far [seed]                the same forest 150-500 m away with level 2 (left picture) and level 3 (right picture)
        calib [variants...]       match levels 2 and 3 to the finer level, writes assets/trees_calib.json
        match <old library> [variants...]   only measures cover, brightness and colour where the film changes level: level 0 against the old one and
                                  against level 1, level 1 against the old one and against level 2; writes nothing
"""
import json
import math
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shared import bl, config as C, snow, slope, noise as N      # noqa: E402
import bpy                                    # noqa: E402
import numpy as np                            # noqa: E402

a = bl.args()
src, out, mode, opt = a[0], os.path.abspath(a[1]), a[2], a[3:]
s = bl.reset()
bl.setup_render(s, 960, 540, samples=64, threshold=0.03)
bl.add_sky_sun(s)
SWITCH = (22.0, 45.0, 150.0)                  # film/forest.py


def library(names=None, lods=None, calibrated=True):
    if src == "cache":
        from trees import build
        o, meta = build.datablocks(names, lods, calibrated)
        lib = {}
        for k, d in o.items():
            lib[k] = {}
            for l, ob in d.items():
                lib[k][l] = ob.data
                ob.data.use_fake_user = True
                bpy.data.objects.remove(ob)
        return lib, meta
    import trees
    lib = trees.load(s, src if src.endswith(".blend") else None)
    return {k: v for k, v in lib.items() if k != "meta"}, lib["meta"]


def put(me, loc=(0, 0, 0), yaw=0.0, scale=1.0):
    ob = bpy.data.objects.new(me.name, me); s.collection.objects.link(ob)
    ob.location = loc; ob.rotation_euler = (0, 0, yaw); ob.scale = (scale,) * 3
    return ob


def shot(name, cam, w, h, spp, png=True, exposure=1 / 26.0, transparent=False):
    s.camera = cam; s.render.resolution_x, s.render.resolution_y, s.cycles.samples = w, h, spp
    s.render.film_transparent = transparent
    t0 = time.time(); p = f"{out}_{name}"
    im = s.render.image_settings; im.file_format = "OPEN_EXR"; im.color_mode = "RGBA" if transparent else "RGB"; im.color_depth = "16"
    s.render.filepath = p + ".exr"; os.makedirs(os.path.dirname(p), exist_ok=True)
    bpy.ops.render.render(write_still=True)
    if png:
        bl.tonemap_png(p + ".exr", p + ".png", exposure=exposure)
        print("RENDER", name, round(time.time() - t0, 1), flush=True)
    return p + ".exr"


def pinhole(px_per_rad, w):
    c = bpy.data.cameras.new("P"); o = bpy.data.objects.new("P", c); s.collection.objects.link(o); o.rotation_mode = "QUATERNION"
    c.sensor_width = 36; c.sensor_fit = "HORIZONTAL"; c.lens = px_per_rad * 36.0 / w; c.clip_end = 5000
    return o


def ground(size, n, f, wells=()):
    g = np.linspace(-size, size, n); X, Y = np.meshgrid(g, g, indexing="ij")
    Z = f(X, Y)
    for x, y, R, H in wells:
        r = np.hypot(X - x, Y - y); big = np.clip((H - 2) / 9, 0, 1)
        Z -= big * (0.45 + 0.2 * (Y - y) / (r + 1e-6)) * np.clip(1.05 - r / (R + 1e-6), 0, 1) ** 1.2
    return bl.mesh("ground", np.stack([X, Y, Z], -1).reshape(-1, 3), bl.grid_faces(n, n), materials=[snow.material("Snow")])


if mode == "lineup":
    names = opt or None
    lib, meta = library(names, [0])
    names = [k for k in lib if k not in ("debris", "extras")]
    x, pos = 0.0, []
    for k in names:
        R = meta[k]["crown_radius"] + 0.7
        x += R; pos.append(x); x += R
    W = x
    for k, p in zip(names, pos):
        put(lib[k][0], (p - W / 2, 0, 0), 0.0)
    ground(70, 700, lambda X, Y: 0.05 * np.sin(X * 1.3) * np.cos(Y * 0.9))
    Hm = max(meta[k]["height"] for k in names) + 1.0
    w = 2400; d = 45.0; f = w / (W + 1) * d
    cam = pinhole(f, w); bl.look(cam, (0, -d, 0.45 * Hm), 0.0, 0.0)
    shot("lineup", cam, w, int(min(w / (W + 1) * (Hm + 1.5), 1700)), 96)

elif mode == "lods":
    names = opt or None
    lib, meta = library(names)
    names = [k for k in lib if k not in ("debris", "extras")]
    g = ground(60, 200, lambda X, Y: 0 * X); g.is_holdout = True
    import OpenImageIO as oiio
    rows = []
    for k in names:
        H, R = meta[k]["height"], meta[k]["crown_radius"]
        tiles, line = [], []
        obs = {l: put(lib[k][l]) for l in range(4)}
        for o in obs.values():
            o.hide_render = True
        for j, d in enumerate(SWITCH):
            w = int(max(2.6 * R, 2.0) / d * 640) + 8; h = int((H + 1.5) / d * 640) + 8
            cam = pinhole(640.0, w)
            m = {}
            for l in (j, j + 1):
                obs[l].hide_render = False
                acc = []
                for az in (-60, 0, 60):
                    t = math.radians(az)
                    bl.look(cam, (-d * math.sin(t), -d * math.cos(t), 0.5 * H), t, 0.0)
                    e = shot("tmp", cam, w, h, 64 if j else 32, png=False, transparent=True)
                    im = oiio.ImageBuf(e).get_pixels(oiio.FLOAT); acc.append(im)
                obs[l].hide_render = True
                q = np.stack(acc); al = q[..., 3].sum((1, 2)); rgb = q[..., :3].sum((1, 2)) / 26.0
                m[l] = (al, rgb, rgb / al[:, None])
                tiles.append(acc[1])
            A, B = m[j], m[j + 1]
            cov = B[0] / A[0]; lum = B[2].mean(1) / A[2].mean(1)
            line.append(f"L{j}>L{j+1} cover " + " ".join(f"{v:.2f}" for v in cov) + " bright " + " ".join(f"{v:.2f}" for v in lum))
            bpy.data.objects.remove(cam)
        print("LOD", k.ljust(8), " | ".join(line), flush=True)
        # one row: all six tiles scaled to the same height
        hh = 520; row = []
        for im in tiles:
            f = max(1, hh // im.shape[0]); im = np.repeat(np.repeat(im, f, 0), f, 1)
            c = np.zeros((hh, im.shape[1] + 10, 3), np.float32); sky = np.array([0.10, 0.19, 0.36], np.float32) * 26
            y0 = max(0, (hh - im.shape[0]) // 2); im = im[:hh]
            c[:] = sky; c[y0:y0 + im.shape[0], 5:5 + im.shape[1]] = im[..., :3] + (1 - im[..., 3:]) * sky
            row.append(c)
        rows.append(np.concatenate(row, 1))
        for o in obs.values():
            bpy.data.objects.remove(o)
    wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 6), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
    img = np.concatenate(rows, 0).astype(np.float32)
    b = oiio.ImageBuf(oiio.ImageSpec(img.shape[1], img.shape[0], 3, oiio.FLOAT)); b.set_pixels(oiio.ROI(), img); b.write(out + "_lods.exr")
    bl.tonemap_png(out + "_lods.exr", out + "_lods.png", exposure=1 / 26.0)
    print("RENDER lods", flush=True)

elif mode == "calib":
    # match cover and brightness of level 2 to level 1 at 45 m, then of level 3 to level 2 at 150 m
    from trees import build
    import OpenImageIO as oiio
    lib, meta = library(opt or None, [1, 2, 3], False)
    names = [k for k in lib if k not in ("debris", "extras")]
    g = ground(60, 200, lambda X, Y: 0 * X); g.is_holdout = True
    P = os.path.join(C.ASSETS, "trees_calib.json"); cal = json.load(open(P)) if os.path.exists(P) else {}

    def measure(ob, H, R, d):
        ob.hide_render = False
        w = int(max(3.0 * R, 2.4) / d * 640 * 2) + 8; h = int((H + 1.0) / d * 640 * 2) + 8
        cam = pinhole(1280.0, w); al, lum = 0.0, []
        for az in (-60, 0, 60):
            t = math.radians(az); bl.look(cam, (-d * math.sin(t), -d * math.cos(t), 0.5 * H + 0.5), t, 0.0)
            im = oiio.ImageBuf(shot("tmp", cam, w, h, 48, png=False, transparent=True)).get_pixels(oiio.FLOAT)
            al += im[..., 3].sum(); lum.append(im[..., :3].sum())
        bpy.data.objects.remove(cam); ob.hide_render = True
        return al, np.array(lum) / al * 3
    for k in names:
        H, R = meta[k]["height"], meta[k]["crown_radius"]; cal[k] = {}
        obs = {l: put(lib[k][l]) for l in (1, 2, 3)}
        for o in obs.values():
            o.hide_render = True
        note = []
        for l, d in ((2, SWITCH[1]), (3, SWITCH[2])):
            A0, B0 = measure(obs[l - 1], H, R, d); me = obs[l].data
            z = np.load(os.path.join(build.CACHE, k + ".npz")); v, f, c, mi = (z[f"L{l}_{q}"] for q in ("v", "f", "col", "m"))
            wd, fr = 1.0, 1.0                           # width (level 3 only), frost of the foliage
            for it in range(6):
                me.vertices.foreach_set("co", (v * np.array([wd, wd, 1.0], np.float32)).ravel()); me.update()
                me.color_attributes["Col"].data.foreach_set("color", build.tune(c, mi, f, fr).ravel())
                A, B = measure(obs[l], H, R, d)
                note.append(f"L{l}: width {wd:.2f} frost {fr:.2f} cover {A / A0:.2f} bright {(B / B0).round(2)}")
                e = B0.mean() / B.mean()
                if abs(e - 1) < 0.02 and abs(A / A0 - 1) < 0.02:
                    break
                wd = float(np.clip(wd * (A0 / A) ** (1.0 if l == 3 else 0.0), 0.8, 1.35)); fr = float(np.clip(fr * e ** (1.3 if l == 3 else 2.2), 0.15, 5.0))
            cal[k][f"L{l}"] = [round(wd, 3), round(fr, 3)]
        print("LOD", k.ljust(8), [n for n in note if n.startswith("L2")][-1], "|", note[-1], flush=True)
        for o in obs.values():
            bpy.data.objects.remove(o)
    json.dump(cal, open(P, "w"), indent=1)
    print("saved", P)

elif mode == "match":
    import OpenImageIO as oiio
    names = opt[1:] or [f"hero_{i}" for i in range(6)] + [f"mid_{i}" for i in range(4)]
    lib, meta = library(names if src == "cache" else None, [0, 1, 2, 3])
    with bpy.data.libraries.load(os.path.abspath(opt[0]), link=False) as (sr, ds):
        want = [f"{k}_L{l}" for k in names for l in (0, 1, 2, 3)]; ds.meshes = list(want)      # Blender fills this list with the meshes
    old = dict(zip(want, ds.meshes))
    g = ground(60, 200, lambda X, Y: 0 * X); g.is_holdout = True

    def look(me, H, R, d, spp=48):
        """Cover (pixels), mean colour of what is covered; three sides."""
        o = put(me); w = int(min(max(3.0 * R, 2.4), 7.0) / d * 1280) + 8; h = int((H + 1.0) / d * 1280) + 8; cam = pinhole(1280.0, w); al = []; col = []
        for az in (-60, 0, 60):
            t = math.radians(az); bl.look(cam, (-d * math.sin(t), -d * math.cos(t), 0.5 * H + 0.5), t, 0.0)
            im = oiio.ImageBuf(shot("tmp", cam, w, min(h, 1600), spp, png=False, transparent=True)).get_pixels(oiio.FLOAT)
            al.append(im[..., 3].sum()); col.append(im[..., :3].reshape(-1, 3).sum(0))
        bpy.data.objects.remove(cam); bpy.data.objects.remove(o); al = np.array(al)
        return al, np.array(col) / al[:, None]
    T = []; A_, B_ = SWITCH[:2]
    pairs = [("L0 new/old", "n0", "o0", A_), ("L0/L1 new", "n0", "n1", A_), ("L0/L1 old", "o0", "o1", A_), ("L1 new/old", "n1", "o1", B_), ("L2/L1 new", "n2", "n1", B_)]
    print("LOD variant, then cover / brightness / blue to red in % for: " + ", ".join(f"{p[0]} {p[3]:.0f}m" for p in pairs), flush=True)
    for k in names:
        H, R = meta[k]["height"], meta[k]["crown_radius"]; seen = {}; r = []
        for _, x, y, d in pairs:
            for q in (x, y):
                if (q, d) not in seen:
                    seen[q, d] = look(lib[k][int(q[1])] if q[0] == "n" else old[f"{k}_L{q[1]}"], H, R, d, 24)
            A, B = seen[x, d], seen[y, d]; ca, cb = A[1].mean(0), B[1].mean(0)
            r += [A[0].sum() / B[0].sum() - 1, ca.sum() / cb.sum() - 1, (ca[2] / ca[0]) / (cb[2] / cb[0]) - 1]
        T.append(r)
        print("LOD", k.ljust(7), " | ".join(" ".join(f"{100 * x:+5.1f}" for x in r[i:i + 3]) for i in range(0, len(r), 3)), flush=True)
    M = np.array(T).mean(0).reshape(-1, 3) * 100
    for p_, m in zip(pairs, M):
        print("LOD mean", f"{p_[0]} {p_[3]:.0f}m".ljust(16), "cover %+.1f %%  brightness %+.1f %%  blue/red %+.1f %%" % tuple(m), flush=True)

elif mode == "single":
    k = opt[0]
    lib, meta = library([k] if src == "cache" else None, [0, 1])
    R, H = meta[k]["crown_radius"], meta[k]["height"]
    ground(60, 900, lambda X, Y: -0.0 * Y + 0.04 * np.sin(X * 1.3) * np.cos(Y * 0.9), [(0, 0, R, H)])
    o0 = put(lib[k][0]); o1 = put(lib[k][1]); cam = bl.add_camera(s)
    for nm, d, h, pit, az, spp in (("1p5m", 1.5, 1.8, 0, -35, 128), ("4m", 4.0, 1.8, 8, -20, 96), ("12m", 12.0, 2.5, 14, 0, 96), ("40m", 40.0, 5.0, 3, 10, 96)):
        o0.hide_render, o1.hide_render = d > SWITCH[0] + 2, d <= SWITCH[0] + 2
        t = math.radians(az); bl.look(cam, (-d * math.sin(t), -d * math.cos(t), h), t, math.radians(pit))
        shot(f"{k}_{nm}", cam, 1920, 1080, spp)

elif mode == "glade":
    rng = np.random.default_rng(int(opt[0]) if opt else 3)
    lib, meta = library()
    names = [k for k in lib if k not in ("debris", "extras")]
    w = np.array([3.0 if k[:4] == "hero" else 2.0 if k[:3] == "mid" else 1.3 if k[:5] == "small" else 0.12 if k[:5] == "ghost" else 0.35 for k in names]); w /= w.sum()
    P = []
    x0, y0 = 0.0, 150.0
    base = lambda x, y: slope.base(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float)))
    first = [("hero_0", 1.95, 3.6), ("hero_2", -2.4, 7.5), ("small_1", 2.7, 8.5), ("hero_1", 4.2, 12.0), ("mid_1", -4.6, 13.5), ("small_3", -1.9, 4.2)]
    for k, x, y in first:
        P.append((k, x, y))
    while len(P) < 46:
        y = rng.uniform(2, 75); x = rng.uniform(-0.55 * y - 6, 0.55 * y + 6)
        if abs(x - 1.2 * math.sin(y / 9.0)) < 2.3 or any(math.hypot(x - p[1], y - p[2]) < 2.6 for p in P):
            continue
        P.append((names[rng.choice(len(names), p=w)], x, y))
    ox, oy = x0, y0
    pts = np.array([(p[1] + ox, p[2] + oy) for p in P])
    z0 = base([ox], [oy])[0]
    zt = base(pts[:, 0], pts[:, 1]) - z0
    size = 95.0
    f = lambda X, Y: slope.base(X.ravel() + ox, Y.ravel() + oy).reshape(X.shape) - z0 + 0.03 * np.sin(X * 1.1 + Y * 0.3) * np.cos(Y * 0.7)
    ground(size, 1300, f, [(p[1], p[2], meta[p[0]]["crown_radius"], meta[p[0]]["height"]) for p in P])
    for (k, x, y), z in zip(P, zt):
        d = min(math.hypot(x - a, y - b) for a, b in ((0, 0), (0.6, 12.0), (0.8, 34.0)))      # nearest of the three cameras
        l = int(np.digitize(d, SWITCH))
        put(lib[k][l], (x, y, z), rng.uniform(0, 6.283), rng.uniform(0.85, 1.05))
    cam = bl.add_camera(s)
    bl.look(cam, (0, 0, 1.75), math.radians(4), math.radians(-14))
    shot("glade", cam, 1920, 1080, 128)
    bl.look(cam, (0.6, 12.0, base([ox + 0.6], [oy + 12.0])[0] - z0 + 1.75), math.radians(-35), math.radians(-6))
    shot("glade2", cam, 1920, 1080, 128)
    # looking back up the slope
    yb = 34.0; bl.look(cam, (0.8, yb, base([ox + 0.8], [oy + yb])[0] - z0 + 1.7), math.radians(183), math.radians(16))
    shot("glade_up", cam, 1920, 1080, 128)

elif mode == "far":
    rng = np.random.default_rng(int(opt[0]) if opt else 3)
    lib, meta = library(None, [2, 3]) if src == "cache" else library()
    names = [k for k in lib if k not in ("debris", "extras")]
    w = np.array([3.0 if k[:4] == "hero" else 2.0 if k[:3] == "mid" else 1.3 if k[:5] == "small" else 0.25 if k[:5] == "ghost" else 0.3 for k in names]); w /= w.sum()
    # an opposite slope that rises away from the camera, trees in loose groups
    f = lambda X, Y: np.where(Y > 120, (Y - 120) * 0.55, 0.0) - 25.0 + 4 * np.sin(X / 45.0)
    ground(520, 700, f)
    P = []
    while len(P) < 1500:
        x, y = rng.uniform(-260, 260), rng.uniform(150, 480)
        if N.n2(x / 38.0, y / 38.0, 4) + rng.uniform(-0.35, 0.35) > 0.05:
            P.append((names[rng.choice(len(names), p=w)], x, y, rng.uniform(0, 6.283), rng.uniform(0.8, 1.05)))
    obs = {l: [put(lib[k][l], (x, y, float(f(np.array(x), np.array(y)))), r, q) for k, x, y, r, q in P] for l in (2, 3)}
    cam = pinhole(1280.0, 1200); bl.look(cam, (0, 0, 20), 0.0, math.radians(8))
    for l in (2, 3):
        for q in (2, 3):
            for o in obs[q]:
                o.hide_render = q != l
        shot(f"far_L{l}", cam, 1200, 760, 128)
