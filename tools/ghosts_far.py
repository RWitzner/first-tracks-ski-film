"""Ghosts and small trees from far: cover (area in the picture) and brightness against the first version, and levels against each other.

blender53 -b --python tools/ghosts_far.py -- <old library.blend> calib|check [variants...]
calib: sets level 2 at 45 m and level 3 at 150 m half way between the next nearer new level and the same level of the first version
       (width and frost), but never more than 3.5 % from the first version, writes the entries of these variants into assets/trees_calib.json. The width goes into the vertices of the cache file itself, with single tips held
       inside the reach of the first version, so the width factor in the json is always 1. check: prints new / old for cover and brightness, and the step between neighbouring levels."""
import json
import math
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shared import bl, config as C            # noqa: E402
import bpy                                    # noqa: E402
import numpy as np                            # noqa: E402
import OpenImageIO as oiio                    # noqa: E402
from trees import build, ghosts               # noqa: E402

a = bl.args(); NAMES = a[2:] or ["ghost_0", "ghost_1", "ghost_2", "small_0", "small_1", "small_2", "small_3"]
s = bl.reset(); bl.setup_render(s, 960, 540, samples=64, threshold=0.02); bl.add_sky_sun(s)
g = np.linspace(-500, 500, 60)              # wide enough to hide what lies under the ground also at 300 m
X, Y = np.meshgrid(g, g, indexing="ij")
gr = bl.mesh("ground", np.stack([X, Y, 0 * X], -1).reshape(-1, 3), bl.grid_faces(60, 60)); gr.is_holdout = True
CAL = os.path.join(C.ASSETS, "trees_calib.json"); cal = json.load(open(CAL)); TMP = os.path.abspath(f"renders/tests/ghosts/far_{os.getpid()}.exr")


def put(me):
    ob = bpy.data.objects.new(me.name, me); s.collection.objects.link(ob); ob.hide_render = True; return ob


def measure(ob, H, R, d, spp=64):
    """Cover (m2) and mean radiance of a tree seen from distance d, sun from three sides."""
    ob.hide_render = False; w = int(max(3.0 * R, 2.4) / d * 1280) + 8; h = int((H + 1.0) / d * 1280) + 8
    c = bpy.data.cameras.new("P"); cam = bpy.data.objects.new("P", c); s.collection.objects.link(cam); cam.rotation_mode = "QUATERNION"; c.sensor_width = 36; c.sensor_fit = "HORIZONTAL"; c.lens = 1280 * 36.0 / w; c.clip_end = 5000; s.camera = cam
    s.render.resolution_x, s.render.resolution_y, s.cycles.samples = w, h, spp; s.render.film_transparent = True; im = s.render.image_settings; im.file_format = "OPEN_EXR"; im.color_mode = "RGBA"; im.color_depth = "16"; s.render.filepath = TMP
    al, lum = 0.0, 0.0
    for az in (-60, 0, 60):
        t = math.radians(az); bl.look(cam, (-d * math.sin(t), -d * math.cos(t), 0.5 * H + 0.5), t, 0.0); bpy.ops.render.render(write_still=True)
        p = oiio.ImageBuf(TMP).get_pixels(oiio.FLOAT); al += p[..., 3].sum(); lum += (p[..., :3] @ np.array([.26, .60, .14], np.float32)).sum()
    bpy.data.objects.remove(cam); ob.hide_render = True; return al * (d / 1280) ** 2 / 3, lum / al


new, meta = build.datablocks(NAMES, [1, 2, 3], a[1] == "check"); lib = {}
for v in NAMES:
    lib[v] = {int(str(l).lstrip("L")): ob.data for l, ob in new[v].items()}
    for ob in new[v].values():
        ob.data.use_fake_user = True; bpy.data.objects.remove(ob)
names = [f"{v}_L{l}" for v in NAMES for l in (1, 2, 3)]
for m in list(bpy.data.meshes):
    if m.name in names:
        m.name = "new_" + m.name
with bpy.data.libraries.load(os.path.abspath(a[0]), link=False) as (src, dst):
    dst.meshes = list(names)            # Blender swaps the names in this list for the meshes
old = dict(zip(names, dst.meshes)); T = []
if a[1] == "calib":
    for v in NAMES:
        H, R = meta[v]["height"], meta[v]["crown_radius"]; z = np.load(os.path.join(build.CACHE, v + ".npz")); obs = {l: put(lib[v][l]) for l in (1, 2, 3)}; cal[v] = {}; bake = {k: z[k] for k in z.files}
        for l, d in ((2, 45.0), (3, 150.0)):
            o = put(old[f"{v}_L{l}"]); An, Bn = measure(obs[l - 1], H, R, d); Ao, Bo = measure(o, H, R, d); bpy.data.objects.remove(o); A0, B0 = float(np.clip(math.sqrt(An * Ao), 0.97 * Ao, 1.03 * Ao)), float(np.clip(math.sqrt(Bn * Bo), 0.965 * Bo, 1.035 * Bo))
            me = obs[l].data; q, f, c, mi = (z[f"L{l}_{k}"] for k in ("v", "f", "col", "m")); wd = fr = 1.0
            for it in range(8):
                u = ghosts.hold(q * np.array([wd, wd, 1.0], np.float32), v, l); me.vertices.foreach_set("co", u.ravel()); me.update(); me.color_attributes["Col"].data.foreach_set("color", build.tune(c, mi, f, fr).ravel())
                A, B = measure(obs[l], H, R, d)
                if abs(B0 / B - 1) < 0.012 and abs(A / A0 - 1) < 0.012:
                    break
                wd = float(np.clip(wd * A0 / A, 0.85, 1.25)); fr = float(np.clip(fr * (B0 / B) ** 2.0, 0.15, 5.0))
            cal[v][f"L{l}"] = [1.0, round(fr, 3)]; bake[f"L{l}_v"] = u
            print("CAL", v, f"L{l}: width {wd:.3f} frost {fr:.2f} | against level {l - 1}: cover {A / An:.3f} bright {B / Bn:.3f} | against the first version: cover {A / Ao:.3f} bright {B / Bo:.3f}", flush=True)
        for o in obs.values():
            bpy.data.objects.remove(o)
        z.close(); t = os.path.join(build.CACHE, f"tmp_{v}.npz"); np.savez(t, **bake); os.replace(t, os.path.join(build.CACHE, v + ".npz"))
    json.dump(cal, open(CAL, "w"), indent=1); print("saved", CAL)
else:
    for v in NAMES:
        H, R = meta[v]["height"], meta[v]["crown_radius"]; N = {l: put(lib[v][l]) for l in (1, 2, 3)}; O = {l: put(old[f"{v}_L{l}"]) for l in (1, 2, 3)}; r = {}
        for l, d in ((1, 20.0), (1, 45.0), (2, 45.0), (2, 150.0), (3, 150.0), (3, 300.0)):
            r[l, d] = measure(N[l], H, R, d), measure(O[l], H, R, d)
        t = [(r[k][0][0] / r[k][1][0], r[k][0][1] / r[k][1][1]) for k in r]; T.append(t)
        st = [(r[2, 45.][q][0] / r[1, 45.][q][0], r[2, 45.][q][1] / r[1, 45.][q][1], r[3, 150.][q][0] / r[2, 150.][q][0], r[3, 150.][q][1] / r[2, 150.][q][1]) for q in (0, 1)]
        print("FAR", v, "new/old cover, bright: " + "  ".join(f"L{k[0]}@{k[1]:.0f} {x:.2f} {y:.2f}" for k, (x, y) in zip(r, t)), "| steps new L1-2 %.2f %.2f, L2-3 %.2f %.2f (old %.2f %.2f, %.2f %.2f)" % (*st[0], *st[1]), flush=True)
        for o in list(N.values()) + list(O.values()):
            bpy.data.objects.remove(o)
    m = np.array(T).mean(0); print("FAR all    new/old cover, bright: " + "  ".join(f"L{k[0]}@{k[1]:.0f} {x:.2f} {y:.2f}" for k, (x, y) in zip(r, m)))
if os.path.exists(TMP):
    os.remove(TMP)
