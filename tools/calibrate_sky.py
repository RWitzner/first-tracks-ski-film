"""Find the sun lamp that matches the sky model's own sun, and check which way sun_rotation turns."""
import os
import sys
import math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shared import bl, config as C      # noqa: E402
import bpy                              # noqa: E402
import numpy as np                      # noqa: E402
import OpenImageIO as oiio              # noqa: E402
import tempfile                         # noqa: E402

tmp = tempfile.mkdtemp()


def shot(sun_disc, lamp, normal):
    s = bl.reset()
    bl.setup_render(s, 32, 32, samples=512, threshold=0, denoise=False)
    s.cycles.max_bounces = 0
    ob, sky = bl.add_sky_sun(s, sun_strength=lamp, sun_disc=sun_disc)
    if lamp == 0:
        ob.hide_render = True
    m = bpy.data.materials.new("w")
    nt = bl.nodes(m)
    d = nt.nodes.new("ShaderNodeBsdfDiffuse"); d.inputs[0].default_value = (1, 1, 1, 1)
    o = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(d.outputs[0], o.inputs[0])
    n = np.asarray(normal, float); n /= np.linalg.norm(n)
    t = np.cross(n, [0.3, 0.5, 0.8]); t /= np.linalg.norm(t); b = np.cross(n, t)
    v = np.array([t + b, -t + b, -t - b, t - b]) * 5
    bl.mesh("p", v, [[0, 1, 2, 3]], materials=[m], smooth=False)
    cam = bpy.data.cameras.new("c"); cam.lens = 200
    co = bpy.data.objects.new("c", cam); s.collection.objects.link(co); s.camera = co
    from mathutils import Vector
    co.location = Vector((n * 3).tolist())
    co.rotation_mode = "QUATERNION"; co.rotation_quaternion = Vector(n.tolist()).to_track_quat("Z", "Y")
    p = os.path.join(tmp, "a.exr")
    s.render.image_settings.file_format = "OPEN_EXR"; s.render.image_settings.color_depth = "32"
    s.render.filepath = p
    bpy.ops.render.render(write_still=True)
    return oiio.ImageBuf(p).get_pixels(oiio.FLOAT)[..., :3].mean((0, 1))


# direction check: the brightest side of the sky without the disc
for az in (0, 52, 90, 180, 270):
    a = math.radians(az)
    print("vertical wall facing az", az, shot(False, 0, (math.sin(a), math.cos(a), 0.0)))
E_sky_up = shot(False, 0, (0, 0, 1))
a = shot(True, 0, C.SUN_DIR)
b = shot(False, 0, C.SUN_DIR)
l1 = shot(False, 1.0, C.SUN_DIR) - b
sun = a - b
print("SKY up      ", E_sky_up)
print("SUN normal  ", sun)
print("LAMP 1.0    ", l1)
need = sun / l1
print("LAMP strength", need.max(), "color", need / need.max())
