"""Blender/Cycles helpers shared by every part of the film. Runs inside Blender 5.3."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
if SRC not in sys.path:
    sys.path.insert(0, SRC)
# numba and scipy do not come with Blender: `python first_tracks.py setup` puts them in pylib/ beside src/.
_p = os.path.join(os.path.dirname(SRC), "pylib")
if os.path.isdir(_p) and _p not in sys.path:
    sys.path.append(_p)

import bpy                      # noqa: E402
import numpy as np              # noqa: E402
from mathutils import Matrix, Vector    # noqa: E402
from shared import config as C  # noqa: E402


def args():
    """Arguments after '--'."""
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    return s


def use_gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):         # the film was rendered with OptiX
        try:
            prefs.compute_device_type = kind
        except TypeError:                                             # not in this build of Blender
            continue
        prefs.get_devices()
        names = [d.name for d in prefs.devices if d.type == kind]
        if names:
            break
    else:
        scene.cycles.device = "CPU"; print("GPU: none found, rendering on the CPU (very slow)", flush=True); return
    for d in prefs.devices:
        d.use = d.type == kind
    scene.cycles.device = "GPU"
    print("GPU:", kind, names, flush=True)


def setup_render(scene, width=C.W, height=C.H, samples=96, threshold=0.02, min_samples=24, denoise=True, shutter=None):
    use_gpu(scene)
    r, c = scene.render, scene.cycles
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
    r.fps = C.FPS
    r.use_persistent_data = True
    c.samples = samples
    c.use_adaptive_sampling = threshold > 0
    c.adaptive_threshold = threshold
    c.adaptive_min_samples = min_samples
    c.use_denoising = denoise
    if denoise:
        c.denoiser = "OPENIMAGEDENOISE"
        c.denoising_use_gpu = True
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        c.denoising_prefilter = "ACCURATE"
        c.denoising_quality = "HIGH"
    c.max_bounces = 7
    c.diffuse_bounces = 5
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.transparent_max_bounces = 8
    c.volume_bounces = 0
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 6.0
    c.use_light_tree = False
    c.pixel_filter_type = "BLACKMAN_HARRIS"
    c.filter_width = 1.5
    r.use_motion_blur = shutter is not None
    if shutter is not None:
        r.motion_blur_shutter = shutter
        r.motion_blur_position = "CENTER"
    r.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"


def add_camera(scene, name="Eye"):
    cam = bpy.data.cameras.new(name)
    cam.type = "PANO"
    cam.panorama_type = "FISHEYE_LENS_POLYNOMIAL"
    cam.fisheye_fov = math.radians(175.0)
    cam.sensor_width = 36.0
    cam.sensor_fit = "HORIZONTAL"
    k, _ = C.lens_poly(36.0)
    cam.fisheye_polynomial_k0 = 0.0
    cam.fisheye_polynomial_k1 = -k[0]
    cam.fisheye_polynomial_k2 = -k[1]
    cam.fisheye_polynomial_k3 = -k[2]
    cam.fisheye_polynomial_k4 = -k[3]
    cam.clip_start, cam.clip_end = 0.02, 2.0e5
    ob = bpy.data.objects.new(name, cam)
    scene.collection.objects.link(ob)
    ob.rotation_mode = "QUATERNION"
    scene.camera = ob
    return ob


def look(cam, pos, yaw, pitch, roll=0.0):
    """Place the camera. yaw: radians from +Y towards +X (compass style), pitch: up positive, roll: right ear down positive."""
    cam.matrix_world = Matrix(look_matrix(pos, yaw, pitch, roll).tolist())


def look_matrix(pos, yaw, pitch, roll=0.0):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    f = np.array([sy * cp, cy * cp, sp])
    r = np.array([cy, -sy, 0.0])
    u = np.cross(r, f)
    cr, sr = math.cos(roll), math.sin(roll)
    r2 = cr * r - sr * u
    u2 = sr * r + cr * u
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r2, u2, -f, pos
    return M


# Measured with tools/calibrate_sky.py: what a sun lamp must emit to match the sky model's own sun disc.
SUN_STRENGTH = 149.93
SUN_COLOR = (1.0, 0.8293, 0.6094)


def add_sky_sun(scene, sun_strength=None, sky_strength=1.0, sun_disc=False):
    w = bpy.data.worlds.new("Sky")
    scene.world = w
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = sun_disc
    sky.sun_elevation = C.SUN_EL
    sky.sun_rotation = C.SUN_AZ
    sky.altitude = C.ALTITUDE
    sky.air_density = 1.0
    sky.aerosol_density = 0.35
    sky.ozone_density = 1.0
    bg.inputs["Strength"].default_value = sky_strength
    nt.links.new(sky.outputs[0], bg.inputs["Color"])
    nt.links.new(bg.outputs[0], out.inputs["Surface"])
    w.cycles.sampling_method = "MANUAL"
    w.cycles.sample_map_resolution = 512
    L = bpy.data.lights.new("Sun", "SUN")
    L.angle = math.radians(0.53)
    L.energy = SUN_STRENGTH if sun_strength is None else sun_strength
    L.color = SUN_COLOR
    ob = bpy.data.objects.new("Sun", L)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector(C.SUN_DIR.tolist()).to_track_quat("Z", "Y")
    scene.collection.objects.link(ob)
    return ob, sky


def mesh(name, verts, faces, attrs=None, smooth=True, materials=(), mat_index=None, collection=None, uvs=None):
    """Mesh object from numpy arrays. faces: (n, 3) or (n, 4) ints. attrs: name -> (n,), (n, 3) or (n, 4) point data."""
    verts = np.asarray(verts, np.float32)
    faces = np.asarray(faces, np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    k = faces.shape[1]
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, k, dtype=np.int32))
    if mat_index is not None:
        me.polygons.foreach_set("material_index", np.asarray(mat_index, np.int32))
    for m in materials:
        me.materials.append(m)
    me.update(calc_edges=True)
    if smooth:
        me.shade_smooth()
    else:
        me.shade_flat()
    for key, val in (attrs or {}).items():
        set_attr(me, key, val)
    if uvs is not None:
        lay = me.uv_layers.new(name="UVMap")
        lay.data.foreach_set("uv", np.asarray(uvs, np.float32)[faces.ravel()].ravel())
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def set_attr(me, key, val):
    val = np.asarray(val, np.float32)
    kind, field = {1: ("FLOAT", "value"), 3: ("FLOAT_VECTOR", "vector"), 4: ("FLOAT_COLOR", "color")}[
        1 if val.ndim == 1 else val.shape[1]]
    a = me.attributes.get(key) or me.attributes.new(key, kind, "POINT")
    a.data.foreach_set(field, val.ravel())


def grid_faces(nu, nv):
    """Quads for a grid stored as [u * nv + v]."""
    i = np.arange((nu - 1), dtype=np.int32)[:, None] * nv + np.arange(nv - 1, dtype=np.int32)[None, :]
    return np.stack([i, i + nv, i + nv + 1, i + 1], axis=-1).reshape(-1, 4)


def nodes(mat):
    nt = mat.node_tree
    nt.nodes.clear()
    return nt


def render_exr(scene, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im = scene.render.image_settings
    im.file_format = "OPEN_EXR"
    im.color_mode = "RGB"
    im.color_depth = "16"
    im.exr_codec = "DWAA"
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def tonemap_png(exr, png, exposure=1.0, scale=1.0):
    """Quick look at a linear EXR: a filmic-ish shoulder and sRGB, no grading."""
    import OpenImageIO as oiio
    a = oiio.ImageBuf(exr).get_pixels(oiio.FLOAT)[..., :3] * exposure
    a = a * (1 + a / 6.0) / (1 + a)          # soft shoulder, white at about 6
    s = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(np.maximum(a, 1e-8), 1 / 2.4) - 0.055)
    out = (np.clip(s, 0, 1) * 255 + 0.5).astype(np.uint8)
    b = oiio.ImageBuf(oiio.ImageSpec(out.shape[1], out.shape[0], 3, oiio.UINT8))
    b.set_pixels(oiio.ROI(), out)
    if scale != 1.0:
        b = oiio.ImageBufAlgo.resize(b, roi=oiio.ROI(0, int(out.shape[1] * scale), 0, int(out.shape[0] * scale), 0, 1, 0, 3))
    b.write(png)
