"""The whole film as one Blender scene. Everything rigid is animated for all 1200 frames once; per frame only the snow
fan and the skier's soft parts are rebuilt. Parts that do not exist yet are replaced by simple stand-ins."""
import importlib
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shared import bl, config as C, snow     # noqa: E402
import bpy                                    # noqa: E402
import numpy as np                            # noqa: E402
from film.ground import Ground                # noqa: E402

SHUTTER_S = 1 / 300.0


def part(name):
    try:
        return importlib.import_module(name)
    except Exception as e:                    # noqa: BLE001
        print(f"[scene] part {name} not available: {e}", flush=True)
        return None


def bake(ob, frames, mats):
    """Location + quaternion curves with linear interpolation from (N, 4, 4) matrices."""
    from mathutils import Matrix
    ob.rotation_mode = "QUATERNION"
    n = len(frames)
    q = np.array([Matrix(m[:3, :3].tolist()).to_quaternion() for m in mats])
    for i in range(1, n):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    act = bpy.data.actions.new(ob.name)
    slot = act.slots.new("OBJECT", ob.name)
    strip = act.layers.new("L").strips.new(type="KEYFRAME")
    bag = strip.channelbag(slot, ensure=True)
    ob.animation_data_create(); ob.animation_data.action = act; ob.animation_data.action_slot = slot
    for path, data in (("location", mats[:, :3, 3]), ("rotation_quaternion", q)):
        for i in range(data.shape[1]):
            fc = bag.fcurves.new(path, index=i)
            fc.keyframe_points.add(n)
            co = np.empty(n * 2); co[0::2] = frames; co[1::2] = data[:, i]
            fc.keyframe_points.foreach_set("co", co)
            fc.keyframe_points.foreach_set("interpolation", np.full(n, 1, np.int32))
            fc.update()


def head_to_camera(H):
    """rig 'head' (X right, Y gaze, Z up) to a Blender camera (X right, Y up, -Z gaze)."""
    M = H.copy()
    M[:, :3, 1] = H[:, :3, 2]; M[:, :3, 2] = -H[:, :3, 1]
    return M


def half_frames(t, A):
    """Sample a 240 Hz track at every half film frame."""
    f = np.arange(-1, 2 * 1200 + 2) * 0.5
    i = np.clip(np.round(f / C.FPS * 240).astype(int), 0, len(t) - 1)
    return f, A[i].astype(np.float64)


class Film:
    def __init__(self, width=C.W, height=C.H, samples=96, threshold=0.015, parts="trees,rocks,vista,gear", blur=True, ground_q=1.0):
        self.s = s = bl.reset()
        parts = parts.split(",")
        bl.setup_render(s, width, height, samples=samples, threshold=threshold, denoise=False, shutter=SHUTTER_S * C.FPS if blur else None)
        self.q = ground_q * (width / C.W) ** 0.6
        sun, sky = bl.add_sky_sun(s)
        vl = s.view_layers[0]
        for n in ("sun", "sky"):
            vl.lightgroups.add(name=n)
        sun.lightgroup = "sun"; s.world.lightgroup = "sky"
        vl.use_pass_z = True; vl.use_pass_normal = False; vl.cycles.denoising_store_passes = True
        vl.use_pass_combined = True; vl.use_pass_mist = True
        m = s.world.mist_settings; m.start = 0.0; m.depth = 1.0e5; m.falloff = "LINEAR"          # antialiased distance for the air
        a = vl.aovs.add(); a.name = "snow"; a.type = "VALUE"
        self.g = Ground(); self.t = self.g.t
        self.cam = bl.add_camera(s)
        f, H = half_frames(self.t, self.g.rig["head"])
        bake(self.cam, f, head_to_camera(H))
        self.snow = snow.material("GroundSnow")
        self.ground = None
        t0 = time.time()
        self.trees = self.add_trees() if "trees" in parts else None
        print("[scene] trees %.1fs" % (time.time() - t0), flush=True); t0 = time.time()
        self.rocks = None
        if "rocks" in parts:
            r = part("rocks")
            if r and hasattr(r, "add_to_scene"):
                try:
                    self.rocks = r.add_to_scene(s); self.rocksmod = r
                except FileNotFoundError as e:
                    print("[scene] rocks not built yet:", e, flush=True)
        self.vista = None
        if "vista" in parts:
            v = part("vista")
            if v and hasattr(v, "add_to_scene"):
                self.vista = v.add_to_scene(s)
        print("[scene] vista %.1fs" % (time.time() - t0), flush=True); t0 = time.time()
        self.gear = None
        if "gear" in parts:
            m = part("gear")
            if m and hasattr(m, "build"):
                self.gearmod = m; self.gear = m.build(s)
            else:
                self.proxy_gear()
        print("[scene] gear %.1fs" % (time.time() - t0), flush=True)

    # --- trees ------------------------------------------------------------------------------------------
    def add_trees(self):
        p = os.path.join(C.ASSETS, os.environ.get("FOREST", "forest") + ".npz")          # forest_start before the landing (tools/forest_start.py)
        if not os.path.exists(p):
            return None
        F = dict(np.load(p)); col = bpy.data.collections.new("Forest"); self.s.collection.children.link(col)
        mod = part("trees"); lib = None
        if mod and hasattr(mod, "load"):
            try:
                lib = mod.load(self.s)
                if isinstance(lib, tuple):
                    lib = lib[0]
            except Exception as e:           # noqa: BLE001
                print("[scene] trees.load failed:", e, flush=True)
        if not lib:
            lib = self.proxy_trees(F)
        from mathutils import Matrix
        groups = {}
        for i in range(len(F["x"])):
            lods = lib.get(str(F["variant"][i]))
            if not lods:
                continue
            k = {int(str(a).lstrip("Ll")): b for a, b in lods.items() if str(a).lstrip("Ll").isdigit()}
            L = int(F["lod"][i]); me = k.get(L) or k[min(k, key=lambda q: abs(q - L))]
            groups.setdefault(me.name, (me, []))[1].append(i)
        n = 0
        for me, idx in groups.values():
            rot = []
            for i in idx:
                ld = F["lean_dir"][i]
                rot.append(tuple((Matrix.Rotation(float(F["lean"][i]), 3, (math.cos(ld), -math.sin(ld), 0)) @ Matrix.Rotation(float(F["yaw"][i]), 3, "Z")).to_euler()))
            self.instancer(col, me, np.stack([F["x"][idx], F["y"][idx], F["z"][idx]], 1), np.array(rot), F["scale"][idx]); n += len(idx)
        ex = lib.get("extras") if isinstance(lib, dict) else None
        if ex and "twigs" in F:
            T = F["twigs"]; names = sorted(ex); e = 0.06
            H = lambda x, y: self.g.heights(x, y, 0.03, 0.0)[0][:, 2]          # noqa: E731
            z = H(T[:, 0], T[:, 1]); nx = (H(T[:, 0] - e, T[:, 1]) - H(T[:, 0] + e, T[:, 1])) / (2 * e); ny = (H(T[:, 0], T[:, 1] - e) - H(T[:, 0], T[:, 1] + e)) / (2 * e)
            from mathutils import Vector
            rot = np.array([tuple((Vector((a, b, 1)).to_track_quat("Z", "Y").to_matrix() @ Matrix.Rotation(float(w), 3, "Z")).to_euler()) for a, b, w in zip(nx, ny, T[:, 2])])
            for k, nm in enumerate(names):
                m = (T[:, 4].astype(int) % len(names)) == k
                if m.any():
                    self.instancer(col, ex[nm], np.stack([T[m, 0], T[m, 1], z[m] + 0.004], 1), rot[m], T[m, 3])
        print("[scene] %d trees placed in %d groups" % (n, len(groups)), flush=True)
        return col

    def instancer(self, col, me, pos, rot, scl):
        """Many copies of one mesh through a geometry-nodes instancer (thousands of separate objects are far too slow)."""
        src = bpy.data.objects.new("src_" + me.name, me)
        holder = bpy.data.collections.get("Sources") or bpy.data.collections.new("Sources")
        holder.objects.link(src)
        pm = bpy.data.meshes.new("pts_" + me.name); pm.vertices.add(len(pos)); pm.vertices.foreach_set("co", np.asarray(pos, np.float32).ravel())
        bl.set_attr(pm, "rot", rot); bl.set_attr(pm, "scl", scl)
        ob = bpy.data.objects.new("inst_" + me.name, pm); col.objects.link(ob)
        ng = bpy.data.node_groups.new("I_" + me.name, "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        N, L = ng.nodes, ng.links
        gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
        oi = N.new("GeometryNodeObjectInfo"); oi.inputs["Object"].default_value = src; oi.inputs["As Instance"].default_value = True
        r = N.new("GeometryNodeInputNamedAttribute"); r.data_type = "FLOAT_VECTOR"; r.inputs["Name"].default_value = "rot"
        e = N.new("FunctionNodeEulerToRotation")
        k = N.new("GeometryNodeInputNamedAttribute"); k.data_type = "FLOAT"; k.inputs["Name"].default_value = "scl"
        ip = N.new("GeometryNodeInstanceOnPoints")
        L.new(gi.outputs[0], ip.inputs["Points"]); L.new(oi.outputs["Geometry"], ip.inputs["Instance"])
        L.new(r.outputs[0], e.inputs[0]); L.new(e.outputs[0], ip.inputs["Rotation"]); L.new(k.outputs[0], ip.inputs["Scale"])
        L.new(ip.outputs[0], go.inputs[0])
        ob.modifiers.new("I", "NODES").node_group = ng
        return ob

    def proxy_trees(self, F):
        from film.forest import meta
        g = bpy.data.materials.new("ProxyNeedle"); nt = bl.nodes(g); d = nt.nodes.new("ShaderNodeBsdfDiffuse"); d.inputs[0].default_value = (.03, .045, .03, 1)
        o = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(d.outputs[0], o.inputs[0])
        sn = snow.material("ProxySnow", sss=False, bump=False)
        out = {}
        for k, (H, R, _) in meta().items():
            rng = np.random.default_rng(abs(hash(k)) % 1000); V, Fc, M = [], [], []
            m = 14; lay = max(int(H / 0.8), 3)
            for j in range(lay):
                u = j / lay; r = R * (1 - u) ** 0.8 * rng.uniform(.8, 1.15); z0 = H * u + 0.2
                for q, (rr, dz, mi) in enumerate(((r, 0.0, 0), (r * 0.97, 0.12, 1))):
                    b = len(V)
                    for a in range(m):
                        w = rr * rng.uniform(.82, 1.1); V.append((w * math.cos(a * 2 * math.pi / m), w * math.sin(a * 2 * math.pi / m), z0 + dz - 0.25 * w))
                    V.append((0, 0, z0 + dz + 0.75 * R))
                    for a in range(m):
                        Fc.append((b + a, b + (a + 1) % m, b + m)); M.append(mi)
            ob = bl.mesh("P_" + k, np.array(V), np.array(Fc), materials=[g, sn], mat_index=M, smooth=False)
            out[k] = {i: ob.data for i in range(4)}; bpy.data.objects.remove(ob)
        return out

    # --- skier stand-in -----------------------------------------------------------------------------------
    def proxy_gear(self):
        def mat(n, c, r=0.5):
            m = bpy.data.materials.new(n); nt = bl.nodes(m); p = nt.nodes.new("ShaderNodeBsdfPrincipled"); p.inputs["Base Color"].default_value = (*c, 1); p.inputs["Roughness"].default_value = r
            o = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(p.outputs[0], o.inputs[0]); return m
        blk, org = mat("blk", (.015, .015, .017)), mat("org", (.62, .16, .02), .7)
        r = self.g.rig

        def box(sx, sy, sz, off=(0, 0, 0)):
            v = np.array([(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * (sx, sy, sz) + off
            return v, np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        for s in "LR":
            v, f = box(.118, 1.86, .012, (0, .07, .006)); ob = bl.mesh("ski" + s, v, f, materials=[blk], smooth=False); fr, M = half_frames(self.t, r["ski_" + s]); bake(ob, fr, M)
            v, f = box(.1, .11, .11); v2, f2 = box(.016, .016, 1.2, (0, 0, -.51)); ob = bl.mesh("hand" + s, np.vstack([v, v2]), np.vstack([f, f2 + 8]), materials=[blk], smooth=False)
            fr, M = half_frames(self.t, r["hand_" + s]); bake(ob, fr, M)
            for a, b, w, mt in (("elbow_", "wrist_", .11, org), ("shoulder_", "elbow_", .14, org), ("hip_", "knee_", .17, blk), ("knee_", "ankle_", .15, blk)):
                A, B = r[a + s].astype(float), r[b + s].astype(float); y = B - A; L = np.linalg.norm(y, axis=1, keepdims=True); y /= L
                x = np.cross(y, [0, 0, 1]); x /= np.linalg.norm(x, axis=1, keepdims=True); z = np.cross(x, y)
                M = np.zeros((len(A), 4, 4)); M[:, :3, 0], M[:, :3, 1], M[:, :3, 2], M[:, :3, 3], M[:, 3, 3] = x, y, z, (A + B) / 2, 1
                v, f = box(w, float(L.mean()), w); ob = bl.mesh(a + b + s, v, f, materials=[mt], smooth=False); fr, M = half_frames(self.t, M); bake(ob, fr, M)

    # --- per frame ----------------------------------------------------------------------------------------
    def frame(self, f):
        t = f / C.FPS
        V, W, nr, na = self.g.mesh(t, self.q)
        old = self.ground
        self.ground = bl.mesh("Ground", V, bl.grid_faces(nr, na), attrs={"disturbed": W[:, 0], "litter": W[:, 1]}, materials=[self.snow])
        if old:
            me = old.data; bpy.data.objects.remove(old); bpy.data.meshes.remove(me)
        if self.gear is not None:
            self.gearmod.pose(self.gear, f)
        if self.rocks:
            self.rocksmod.settle(self.rocks, f)
        self.s.frame_set(int(f))

    def render(self, f, path):
        t0 = time.time(); self.frame(f); t1 = time.time()
        im = self.s.render.image_settings
        im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "32"; im.exr_codec = "NONE"
        self.s.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print("[scene] frame %d setup %.1fs render %.1fs" % (f, t1 - t0, time.time() - t1), flush=True)
