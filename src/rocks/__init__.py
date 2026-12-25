"""Rock outcrops at the drop-in and rock islands on the open face.

    add_to_scene(scene)   objects, static for the whole film (reads assets/rocks.npz and assets/rocks_*.png)
    positions()           (n, 5): x, y, z of the snow contact, radius, height, for whatever has to react to the rocks
    raise_snow(V)         adds the wind scoops and drifts around the rocks to points V (n, 3) of the snow surface, in place;
                          the film's ground must do this (film.ground.Ground.heights), otherwise the rocks stand in a bare slope
Rebuild both from src/: python -m rocks.tex, python -m rocks.build. The new rocks also throw new shadows: rebuild film.sunmap after them."""
import os
import numpy as np
from shared import config as C
from rocks.drift import raise_snow       # noqa: F401

PATH = os.path.join(C.ASSETS, "rocks.npz")


def positions():
    """(n, 5): x, y, z of the snow at the centre of each rock part, its radius and its greatest height over the snow, as built.
    Keep trees at least radius + 0.3 m from x, y."""
    return np.load(PATH)["positions"]


SINK = {"i7": 0.45}


def settle(obs, f):
    """A slab that hangs free over the snow looks as if it hovers when he passes it. The outcrops in SINK therefore stand so much deeper (m).
    They go down while they are still 60 to 80 m away (pictures 150-230) and come back up far behind him, so pictures made before stay valid."""
    a, b = min(max((f - 150) / 80.0, 0.0), 1.0), min(max((f - 440) / 20.0, 0.0), 1.0); w = a * a * (3 - 2 * a) * (1 - b)
    for ob in obs:
        n = ob.name.split("_", 1)[1].split(".")[0]
        if n in SINK:
            ob.location.z = ob["z0"] - SINK[n] * w


def add_to_scene(scene, path=PATH):
    import bpy
    from mathutils import Matrix
    from shared import snow
    from rocks import mats
    k = np.load(path); F = k["Q"]; obs = []
    rm = mats.material(); sm = snow.material("GroundRocks")
    for n in map(str, k["names"]):
        for tag, mat in (("", rm), ("s", sm)):
            v, t = k[f"{n}_{tag}V"], k[f"{n}_{tag}T"]
            me = bpy.data.meshes.new(("Snow_" if tag else "Rock_") + n)
            me.vertices.add(len(v)); me.vertices.foreach_set("co", v.astype(np.float32).ravel())
            me.loops.add(3 * len(t)); me.loops.foreach_set("vertex_index", t.astype(np.int32).ravel())
            me.polygons.add(len(t)); me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(t), 3, dtype=np.int32))
            me.materials.append(mat); me.update()
            if tag:
                me.shade_smooth()
            else:
                me.shade_smooth(); me.set_sharp_from_angle(angle=0.42)
                for a in ("rk", "rl"):
                    q = k[f"{n}_{a}"].astype(np.float32) / 255; q[:, :3] = np.where(q[:, :3] < 0.0031308, 12.92 * q[:, :3], 1.055 * q[:, :3] ** (1 / 2.4) - 0.055)
                    me.attributes.new(a, "BYTE_COLOR", "POINT").data.foreach_set("color_srgb", q.ravel())
            ob = bpy.data.objects.new(me.name, me); scene.collection.objects.link(ob)
            M = np.eye(4); M[:3, :3] = F.T; M[:3, 3] = k[f"{n}_o"]; ob.matrix_world = Matrix(M.tolist()); ob["z0"] = float(M[2, 3]); obs.append(ob)
    return obs
