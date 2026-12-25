"""Puts the mountains into a Blender scene. Needs assets/vista_{mesh,forest}.npz and vista_{color,normal}.png
(built by terrain.py, bake.py, forest.py). add_to_scene(scene) -> list of objects."""
import os
import time
import bpy
import numpy as np
from shared import bl, config as C
from vista import forest as FO


def _image(name, srgb):
    im = bpy.data.images.load(os.path.join(C.ASSETS, name), check_existing=True)
    im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    im.alpha_mode = "CHANNEL_PACKED"
    return im


def ground_material():
    """Snow, rock, water and painted forest from the baked maps; the snow uses the film's snow parameters."""
    m = bpy.data.materials.new("VistaGround")
    nt = bl.nodes(m); N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial")
    p = N.new("ShaderNodeBsdfPrincipled"); L.new(p.outputs[0], out.inputs["Surface"])
    uv = N.new("ShaderNodeUVMap"); uv.uv_map = "UVMap"
    c = N.new("ShaderNodeTexImage"); c.image = _image("vista_color.png", True); c.interpolation = "Linear"; c.extension = "EXTEND"
    n = N.new("ShaderNodeTexImage"); n.image = _image("vista_normal.png", False); n.interpolation = "Linear"; n.extension = "EXTEND"
    L.new(uv.outputs[0], c.inputs["Vector"]); L.new(uv.outputs[0], n.inputs["Vector"])
    nm = N.new("ShaderNodeNormalMap"); nm.space = "WORLD"
    L.new(n.outputs["Color"], nm.inputs["Color"])
    L.new(c.outputs["Color"], p.inputs["Base Color"]); L.new(nm.outputs[0], p.inputs["Normal"])
    # alpha = open water: smooth and shiny
    r = N.new("ShaderNodeMapRange"); r.inputs["To Min"].default_value = 0.62; r.inputs["To Max"].default_value = 0.09
    L.new(c.outputs["Alpha"], r.inputs["Value"]); L.new(r.outputs[0], p.inputs["Roughness"])
    p.inputs["IOR"].default_value = 1.31
    # only snow, ice and water have a sheen; on painted forest and dry rock it would triple their brightness against the sun
    bw = N.new("ShaderNodeRGBToBW"); L.new(c.outputs["Color"], bw.inputs[0])
    g = N.new("ShaderNodeMapRange"); g.inputs["From Min"].default_value = 0.16; g.inputs["From Max"].default_value = 0.70; g.inputs["To Max"].default_value = 0.35
    L.new(bw.outputs[0], g.inputs["Value"])
    q = N.new("ShaderNodeMath"); q.operation = "MULTIPLY_ADD"; q.inputs[1].default_value = 0.35; q.use_clamp = True
    L.new(c.outputs["Alpha"], q.inputs[0]); L.new(g.outputs[0], q.inputs[2]); L.new(q.outputs[0], p.inputs["Specular IOR Level"])
    return m


def tree_material():
    """Dark needles with snow by vertex attribute 'sn' and per-instance 'frost'; undersides stay dark."""
    m = bpy.data.materials.new("VistaTrees")
    nt = bl.nodes(m); N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial")
    d = N.new("ShaderNodeBsdfDiffuse"); L.new(d.outputs[0], out.inputs["Surface"])
    sn = N.new("ShaderNodeAttribute"); sn.attribute_name = "sn"; sn.attribute_type = "GEOMETRY"
    fr = N.new("ShaderNodeAttribute"); fr.attribute_name = "frost"; fr.attribute_type = "INSTANCER"

    def math(op, a, b, c=None):
        k = N.new("ShaderNodeMath"); k.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                k.inputs[i].default_value = v
            else:
                L.new(v, k.inputs[i])
        return k.outputs[0]
    # snow cover = smoothstep(edge, edge + 0.35, sn), edge falls with frost
    edge = math("MULTIPLY_ADD", fr.outputs["Fac"], -0.50, 0.52)
    s = N.new("ShaderNodeMapRange"); s.interpolation_type = "SMOOTHSTEP"
    L.new(sn.outputs["Fac"], s.inputs["Value"]); L.new(edge, s.inputs["From Min"]); L.new(math("ADD", edge, 0.38), s.inputs["From Max"])
    geo = N.new("ShaderNodeNewGeometry")
    cover = math("MULTIPLY", s.outputs[0], math("SUBTRACT", 1.0, math("MULTIPLY", geo.outputs["Backfacing"], 0.92)))
    mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"
    mix.inputs[6].default_value = (0.027, 0.039, 0.028, 1); mix.inputs[7].default_value = (0.84, 0.87, 0.90, 1)
    L.new(cover, mix.inputs[0]); L.new(mix.outputs[2], d.inputs["Color"])
    return m


def _instancer(name, meshes, mats, idx, frost, scene):
    """One object that scatters mesh prototypes with full 4x4 transforms through geometry nodes."""
    col = bpy.data.collections.new(name + "Set")
    for i, ob in enumerate(meshes):
        col.objects.link(ob)
        ob.hide_render = True
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(mats))
    me.vertices.foreach_set("co", mats[:, :3, 3].astype(np.float32).ravel())
    a = me.attributes.new("m", "FLOAT4X4", "POINT"); a.data.foreach_set("value", np.transpose(mats, (0, 2, 1)).astype(np.float32).ravel())
    a = me.attributes.new("k", "INT", "POINT"); a.data.foreach_set("value", idx.astype(np.int32))
    a = me.attributes.new("frost", "FLOAT", "POINT"); a.data.foreach_set("value", frost.astype(np.float32))
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = g.nodes, g.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    ci = N.new("GeometryNodeCollectionInfo"); ci.inputs["Collection"].default_value = col
    ci.inputs["Separate Children"].default_value = True; ci.inputs["Reset Children"].default_value = True
    ip = N.new("GeometryNodeInstanceOnPoints"); ip.inputs["Pick Instance"].default_value = True
    ka = N.new("GeometryNodeInputNamedAttribute"); ka.data_type = "INT"; ka.inputs["Name"].default_value = "k"
    ma = N.new("GeometryNodeInputNamedAttribute"); ma.data_type = "FLOAT4X4"; ma.inputs["Name"].default_value = "m"
    st = N.new("GeometryNodeSetInstanceTransform")
    mp = N.new("GeometryNodeMeshToPoints")
    L.new(gi.outputs[0], mp.inputs[0]); L.new(mp.outputs[0], ip.inputs["Points"])
    L.new(ci.outputs[0], ip.inputs["Instance"]); L.new(ka.outputs["Attribute"], ip.inputs["Instance Index"])
    L.new(ip.outputs[0], st.inputs["Instances"]); L.new(ma.outputs["Attribute"], st.inputs["Transform"])
    L.new(st.outputs[0], go.inputs[0])
    md = ob.modifiers.new("scatter", "NODES"); md.node_group = g
    return ob


def _proto(name, vts, mat):
    v, t, s = vts
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel())
    me.loops.add(t.size); me.loops.foreach_set("vertex_index", t.ravel().astype(np.int32))
    me.polygons.add(len(t)); me.polygons.foreach_set("loop_start", np.arange(0, t.size, 3, dtype=np.int32))
    me.materials.append(mat)
    me.update(calc_edges=True)
    me.shade_flat()
    a = me.attributes.new("sn", "FLOAT", "POINT"); a.data.foreach_set("value", s)
    return bpy.data.objects.new(name, me)


def add_ground(scene, material=None):
    z = np.load(os.path.join(C.ASSETS, "vista_mesh.npz"))
    ob = bl.mesh("VistaGround", z["v"], z["f"], materials=[material or ground_material()], uvs=z["uv"], collection=scene.collection)
    return ob


def add_forest(scene, singles=None, tiles=None, material=None):
    """singles: replacement prototypes (objects, unit height) for the nearer trees, if a better set exists."""
    z = np.load(os.path.join(C.ASSETS, "vista_forest.npz"))
    mat = material or tree_material()
    out = []
    o = z["single"]
    protos = singles or [_proto("VistaTree%02d" % i, t, mat) for i, t in enumerate(FO.tree_set())]
    out.append(_instancer("VistaSingles", protos, FO.matrices(o, False), o[:, 7] % len(protos), o[:, 8], scene))
    o = z["tile"]
    protos = tiles or [_proto("VistaTile%03d" % i, t, mat) for i, t in enumerate(FO.tile_set())]
    out.append(_instancer("VistaTiles", protos, FO.matrices(o, True), o[:, 7], o[:, 8], scene))
    return out


def add_to_scene(scene, forest=True):
    """Everything beyond the run: ground mesh from ~330 m to the horizon and the instanced forest. World coordinates."""
    t0 = time.time()
    obs = [add_ground(scene)]
    print("vista ground %.1f s" % (time.time() - t0), flush=True)
    if forest:
        obs += add_forest(scene)
        print("vista forest %.1f s" % (time.time() - t0), flush=True)
    return obs
