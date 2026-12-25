"""The skier as he sees himself: gloves on their poles, jacket sleeves, trousers, boots, bindings, skis, the snow that
sticks to them, and a body and helmet for his shadow.

    handle = gear.build(scene)        once; all rigid motion is keyed for the whole film (every half frame, linear)
    gear.pose(handle, frame)          before each render, film frame 0..1199: bends skis, wrists, cloth and grows the snow

Needs assets/rig.npz, assets/gear_static.npz and assets/gear_cloth_*.npy (tools/gear_bake.py)."""
import os
import numpy as np
from shared import config as C
from gear import fist, hand, soft
from gear.body import Rig, nrm, quats, to_local

SIDES = ("R", "L")


def _key(ob, F, times):
    """Location and rotation curves for an anchor from frames (n, 3, 4) at film frames `times`."""
    import bpy
    q = quats(F); ob.rotation_mode = "QUATERNION"
    act = bpy.data.actions.new(ob.name); ob.animation_data_create().action = act
    n = len(times); co = np.empty(2 * n, np.float32); co[0::2] = times
    for path, data in (("location", F[:, :, 3]), ("rotation_quaternion", q)):
        for i in range(data.shape[1]):
            fc = act.fcurve_ensure_for_datablock(ob, path, index=i)
            fc.keyframe_points.add(n); co[1::2] = data[:, i]
            fc.keyframe_points.foreach_set("co", co); fc.keyframe_points.foreach_set("interpolation", np.full(n, 1, np.int32)); fc.update()


def _plate(hx, hy, z, r=0.004, nx=16, ny=36):
    """Rounded plate as a height field (x, y, height), sides pulled down below the surface. -> points, quads"""
    a = np.concatenate([[-1], np.linspace(-1, 1, nx), [1]]); b = np.concatenate([[-1], np.linspace(-1, 1, ny), [1]])
    X, Y = np.meshgrid(a * hx, b * hy, indexing="ij")
    ox, oy = np.maximum(np.abs(X) - hx + r, 0), np.maximum(np.abs(Y) - hy + r, 0); d = np.hypot(ox, oy)
    k = np.where(d > r, r / np.maximum(d, 1e-9), 1.0)
    X = np.sign(X) * (np.minimum(np.abs(X), hx - r) + ox * k); Y = np.sign(Y) * (np.minimum(np.abs(Y), hy - r) + oy * k)
    H = np.full(X.shape, z); H[1], H[-2], H[:, 1], H[:, -2] = z * .7, z * .7, z * .7, z * .7
    H[0], H[-1], H[:, 0], H[:, -1] = -0.001, -0.001, -0.001, -0.001
    m = X.shape[1]; i = np.arange(X.shape[0] - 1)[:, None] * m + np.arange(m - 1)
    return X.ravel(), Y.ravel(), H.ravel(), np.stack([i, i + m, i + m + 1, i + 1], -1).reshape(-1, 4)


def _puller():
    """Zip slider, cord and grip tab lying along a zip: x = mm from the closed end, y = across, h = height; metres. -> x, y, h, quads, material"""
    out, n = [], 0
    for x0, hx, hy, z, r, m in ((.003, .0060, .0042, .0034, .0016, 0), (.018, .0120, .0015, .0030, .0012, 0), (.0345, .0065, .0030, .0040, .0018, 1)):
        X, Y, H, F = _plate(hx, hy, z, r, 9, 7); out.append((X + x0, Y, H, F + n, np.full(len(F), m))); n += len(X)
    return tuple(np.concatenate(q) for q in zip(*out))


class Gear:
    def __init__(self, scene):
        import bpy
        from shared import bl
        from gear import mats
        self.bl, self.mats = bl, mats
        self.rig = rig = Rig(); self.D = D = dict(np.load(os.path.join(C.ASSETS, "gear_static.npz")))
        P = D["pole/V"] = D["pole/V"].copy(); k = 1 + (hand.SIZE - 1) * np.clip((P[:, 2] + .16) / .06, 0, 1); P[:, :2] *= k[:, None]; P[:, 2] = np.where(P[:, 2] > 0, P[:, 2] * k, P[:, 2])      # the grip fills the larger glove
        self.col = bpy.data.collections.new("Gear"); scene.collection.children.link(self.col)
        self.obs, self.tris, self.anchor, self.faces = {}, 0, {}, {}
        self.kf = np.arange(-1, 2 * 1200 + 2) * 0.5
        for n in ["torso", "head"] + [a + s for a in ("hand_", "forearm_", "ski_", "shin_") for s in SIDES]:
            e = bpy.data.objects.new("anchor_" + n, None); self.col.objects.link(e); self.anchor[n] = e
            _key(e, rig.frame(n, np.clip(self.kf / C.FPS, 0, 39.999)), self.kf)
        g = mats.get
        for s in SIDES:                                      # which way round the sleeve is up: 90 degrees from the back of the hand
            e = D[f"cloth/sleeve_{s}/e0"]; mats.SKYWARD[s] = float(np.arctan2(e[2], e[0]) - np.radians(90))
        for s in SIDES:
            self.part("glove_" + s, "hand_" + s, mats.slots("glove")); self.part("strap_" + s, "hand_" + s, mats.slots("strap"))
            self.part("pole", "hand_" + s, mats.slots("pole"), name="pole_" + s)
            self.shell("gsnow_" + s, "hand_" + s)
            self.part("ski_" + s, "ski_" + s, mats.slots("ski_" + s))
            self.shell("ssnow_" + s, "ski_" + s)
            self.part("binding", "ski_" + s, mats.slots("binding"), name="binding_" + s); self.part("boot_" + s, "ski_" + s, mats.slots("boot"))
            self.shell("wsnow_boot_" + s, "ski_" + s); self.shell("wsnow_binding", "ski_" + s, name="wsnow_binding_" + s)
        self.skin = {a + s: fist.Skin(D[a + s + "/V"], s, a == "strap_") for a in ("glove_", "strap_", "gsnow_") for s in SIDES}
        self.cloth, self.csnow, self.wr, self.loose = {}, {}, {}, soft.Loose()
        for n, anc in (("sleeve_", "forearm_"), ("leg_", "shin_")):
            for s in SIDES:
                k = n + s; r = {a: D[f"cloth/{k}/{a}"].astype(np.float64) for a in soft.REST}
                T = self.cloth[k] = soft.Cloth(k, r, D.get(f"cloth/{k}/grid"), **(dict(tuck=0.03, waist=0.62) if n == "leg_" else {}))
                T.surface(0); V = T.verts(); f, f2 = D[f"cloth/{k}/f"], D[f"cloth/{k}/f2"]; m = T.mu * T.mv
                hem = lambda q: np.concatenate([q, np.tile(q[m - T.mv:], len(T.hp))])
                self.wr[k] = hem(D[f"cloth/{k}/wr"])
                self.add(k, V, T.F, anc + s, [g(k)], dict(sl=T.sl, inner=T.inner, dust=hem(f), dust2=hem(f2), wr=self.wr[k]))
                a, b = (T.mu - 100, T.mu) if n == "sleeve_" else (int(T.mu * .46), T.mu)
                i = np.arange(a, b - 1)[:, None] * T.mv; v = np.arange(T.mv); w = (v + 1) % T.mv
                F = np.stack([i + v, i + w, i + T.mv + w, i + T.mv + v], -1).reshape(-1, 4)
                F = F[(np.maximum(f, f2)[F] > 0.24).any(1)] - a * T.mv                # only where snow can ever lie
                self.csnow[k] = (a * T.mv, b * T.mv, f[a * T.mv:b * T.mv], f2[a * T.mv:b * T.mv], float(D[f"cloth/{k}/H"]))
                self.faces["csnow_" + k] = F, (T.sl[a * T.mv:b * T.mv] * 1e-3).astype(np.float32)
                self.add("csnow_" + k, T.G.reshape(-1, 3)[a * T.mv:b * T.mv], F, anc + s, [g("snow")], dict(rest=self.faces["csnow_" + k][1]))
        self.cap = {}
        for s in SIDES:                                      # closes the sleeves at the shoulder, where the eye would look into them. Nothing but the eye sees it
            k = "sleeve_" + s; q = self.cap[s] = soft.Cap(self.cloth[k]); up = lambda v: np.tile(v[:q.T.mv], len(q.x))
            o = self.add("sleeve_cap_" + s, q.verts(), q.F, "forearm_" + s, [g(k)], dict(sl=q.sl, inner=0 * up(self.wr[k]), dust=up(D[f"cloth/{k}/f"]), dust2=up(D[f"cloth/{k}/f2"]), wr=up(self.wr[k])))
            for a in ("diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
                setattr(o, "visible_" + a, False)
        X, Y, H, F = _plate(.0145, .038, .0019)
        self.tab = (X, Y, H)
        for s in SIDES:
            uv = np.stack([X, Y, 0 * X], 1) * 1000
            sk = [0.36 + 0.26 * np.sin(X * 190 + q) * np.cos(Y * 120 - 2 * q) + 0.16 * np.sin(X * 330 - Y * 260 + 3 * q) for q in (1.0, 2.6)]
            self.add("tab_" + s, uv * 1e-3, F, "forearm_" + s, [g("velcro")], dict(uv=uv, half=np.tile([14.5, 38.0, 0], (len(X), 1)), stick=sk[0], stick2=sk[1]))
        X, Y, H, F, m = self.pull = _puller(); self.pulls = []
        for s in SIDES:
            for i, (a, s0, s1) in enumerate(mats.sleeve_zips(s)):
                k = f"pull_{s}{i}"; self.pulls.append((k, s, a, s1 / 1000)); q = 0 * X + 0.30
                self.add(k, np.stack([X, Y, H], 1), F, "forearm_" + s, [g("dark"), g("accent")], dict(stick=q, stick2=q - 0.1, rest=np.stack([X, Y, H], 1)), m)
        self.torso = soft.Torso()
        self.add("body", self.torso.verts(np.eye(4)[:3], np.eye(4)[:3]), self.torso.F, "torso", [g("body")], dict(sl=self.torso.sl))
        self.neck = soft.Neck()
        for o in (self.part("helmet", "head", mats.slots("helmet")), self.add("neck", self.neck.verts(np.eye(4)[:3], np.eye(4)[:3]), self.neck.F, "torso", [g("dark")])):
            for a in ("camera", "diffuse", "glossy", "transmission", "volume_scatter"):
                setattr(o, "visible_" + a, False)

    # --- objects ---
    def add(self, name, V, F, anchor, materials, attrs=None, mat=None):
        ob = self.bl.mesh(name, V, F, attrs=attrs, materials=materials, mat_index=mat, collection=self.col)
        ob.parent = self.anchor[anchor]; ob.cycles.use_deform_motion = False; ob["snow"] = ob["snowmix"] = ob["slide"] = 0.0
        self.obs[name] = ob; self.tris += len(F) * (F.shape[1] - 2)
        return ob

    def part(self, key, anchor, materials, name=None):
        D = self.D; name = name or key
        a = {k.split("/a/")[1]: v for k, v in D.items() if k.startswith(key + "/a/")}; a["rest"] = D[key + "/V"]
        return self.add(name, D[key + "/V"], D[key + "/F"], anchor, materials, a, D[key + "/mat"] if len(materials) > 1 else None)

    def shell(self, key, anchor, name=None):
        self.faces[name or key] = self.D[key + "/F"], self.D[key + "/V"]
        return self.add(name or key, self.D[key + "/V"], self.D[key + "/F"], anchor, [self.mats.get("snow")], dict(rest=self.D[key + "/V"]))

    def snow(self, name, V, h):
        """Snow shell with height h per vertex, built anew from the faces that carry snow: a hidden shell just under the surface would come out
        on the other side of a sharp crease. All geometry is replaced, changing the faces of a mesh in place crashes Blender."""
        F, rest = self.faces[name]; F = F[(np.asarray(h).ravel()[F] > 0).any(1)]; me = self.obs[name].data; me.clear_geometry()
        if len(F):
            on = np.zeros(len(V), bool); on[F] = True; F = (np.cumsum(on) - 1)[F].astype(np.int32); V = np.asarray(V, np.float32)[on]
            me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel()); me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.ravel())
            me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(0, F.size, F.shape[1], dtype=np.int32)); me.update(calc_edges=True)
            me.shade_smooth(); self.bl.set_attr(me, "rest", rest[on])
        else:
            me.update()

    def setv(self, name, V, **attrs):
        me = self.obs[name].data
        me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel())
        for k, v in attrs.items():
            me.attributes[k].data.foreach_set("value", np.asarray(v, np.float32))
        me.update()

    # --- one film frame ---
    def pose(self, f):
        D, rig = self.D, self.rig
        t = np.array([min(max(f / C.FPS, 0.0), 39.999)]); flex = float(rig.at("flex", t)[0])
        am = {k: soft.snow_amount(float(t[0]), k) for k in ("glove", "sleeve", "leg", "ski")}; mx = soft.snow_mix(float(t[0])); la, slide = self.loose.at(float(t[0]))
        lump = lambda k, a: soft.snow_height((1 - mx) * D[k + "/f"] + mx * D.get(k + "/f2", D[k + "/f"]), a, D[k + "/H"])[:, None]
        for s in SIDES:
            h = rig.mat("hand_" + s, t)[0]; fa = nrm(rig.at("wrist_" + s, t) - rig.at("elbow_" + s, t))[0] @ h[:, :3]
            for a in ("glove_", "strap_", "gsnow_"):
                k = a + s
                if a == "gsnow_":
                    h = lump(k, am["glove"]); self.snow(k, self.skin[k](fa, D[k + "/N"] * h), h)
                else:
                    self.setv(k, self.skin[k](fa))
            # skis: caked snow stays, loose powder slides back over the top sheet
            on = lambda V, f: np.maximum(f, soft.tile(D["loose_" + s], V[:, 0], V[:, 1] + slide) + 0.72 * (la - am["ski"]) - 0.5 * soft.smoothstep(.12, -.05, V[:, 1]))
            V = D[f"ski_{s}/V"]; self.setv("ski_" + s, soft.ski_bend(V, flex), stick=on(V, D[f"ski_{s}/a/stick"]))
            k = "ssnow_" + s; V = D[k + "/V"].copy(); q = D[k + "/f"]; h = np.maximum(soft.snow_height(q, am["ski"], D[k + "/H"]), soft.snow_height(on(V, q) - 0.12, am["ski"], 0.0032)); V[:, 2] += h; self.snow(k, soft.ski_bend(V, flex), h)
            k = "wsnow_binding"; h = lump(k, am["leg"]); self.snow(k + "_" + s, D[k + "/V"] + D[k + "/N"] * h, h)
            q = (rig.at("knee_" + s, t) - rig.at("ankle_" + s, t))[0] @ rig.mat("ski_" + s, t)[0][:, :3]
            a, b = float(np.clip(np.arctan2(q[1], q[2]) - 0.26, -0.08, 0.42)), float(np.clip(np.arctan2(q[0], q[2]), -0.12, 0.12))
            k = "boot_" + s; self.setv(k, soft.boot_flex(D[k + "/V"], a, b)); k = "wsnow_" + k; h = lump(k, am["leg"]); self.snow(k, soft.boot_flex(D[k + "/V"] + D[k + "/N"] * h, a, b), h)
        for k, T in self.cloth.items():
            G, N = T.surface(f); self.setv(k, T.verts(), wr=np.maximum(T.squeeze(), self.wr[k]))
            a, b, q, q2, H = self.csnow[k]
            h = soft.snow_height((1 - mx) * q + mx * q2, am[k.split("_")[0]], H)
            if k.startswith("sleeve"):
                h = soft.rounded(h, T.mv)
            self.snow("csnow_" + k, G.reshape(-1, 3)[a:b] + N.reshape(-1, 3)[a:b] * h[:, None], h)
        for s in SIDES:
            self.setv("sleeve_cap_" + s, self.cap[s].verts())
        for s in SIDES:
            T = self.cloth["sleeve_" + s]; X, Y, H = self.tab
            a0 = np.arctan2(T.e0[2], T.e0[0]); al = np.radians(66.0 if s == "R" else 114.0)
            su = T.su[-1] - 0.0215 + X; P, N = T.sample(su, a0 - al + Y / T.r[-1])
            self.setv("tab_" + s, P + N * H[:, None])
        X, Y, H = self.pull[:3]; v = float(np.linalg.norm(rig.at("torso", t + .05)[0, :3, 3] - rig.at("torso", t - .05)[0, :3, 3]) / .1)
        for i, (k, s, a, s1) in enumerate(self.pulls):                     # the cord hangs towards the elbow and flutters with the speed
            T = self.cloth["sleeve_" + s]; w = np.clip((X - .004) / .036, 0, 1) ** 1.4
            y = Y + w * (.0045 * np.sin(41 * t[0] + 2.1 * i) + .003 * np.sin(67 * t[0] + i)) * min(v / 10, 1.2) + w * .004 * (-1) ** i
            P, N = T.sample(s1 - X, a + y / np.interp(s1, T.su, T.r)); self.setv(k, P + N * (H + .0008 * w)[:, None])
        tor = rig.mat("torso", t)[0]
        self.setv("body", self.torso.verts(rig.mat("pelvis", t)[0], tor)); self.setv("neck", self.neck.verts(rig.mat("head", t)[0], tor))
        for n, ob in self.obs.items():
            k = n.replace("csnow_", ""); k = "sleeve" if k.startswith(("sleeve", "pull")) else "leg" if k.startswith(("leg", "boot", "binding", "wsnow")) else "ski" if k.startswith(("ski", "ssnow")) else "glove"
            ob["snow"], ob["snowmix"], ob["slide"] = am[k], mx, slide if k == "ski" else 0.0; ob.update_tag()


def build(scene):
    return Gear(scene)


def pose(handle, frame):
    handle.pose(frame)
