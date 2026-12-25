"""Cheap procedural materials for the trees. Vertex colour attribute 'Col': R frost, G tint, B dark (cracks)."""
import bpy
from shared import bl, snow


def _new(name):
    old = bpy.data.materials.get(name)
    if old:
        bpy.data.materials.remove(old)
    m = bpy.data.materials.new(name)
    nt = bl.nodes(m)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(at.outputs["Color"], sep.inputs[0])
    return m, nt, out, sep


def _mix(nt, fac, a, b):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    for sock, val in ((n.inputs[0], fac), (n.inputs[6], a), (n.inputs[7], b)):
        if isinstance(val, (tuple, list, float, int)):
            sock.default_value = tuple(val) + (1.0,) if isinstance(val, (tuple, list)) else val
        else:
            nt.links.new(val, sock)
    return n.outputs[2]


FROST = (0.74, 0.80, 0.87)


def needles():
    m, nt, out, sep = _new("Needles")
    green = _mix(nt, sep.outputs[1], (0.012, 0.024, 0.019), (0.040, 0.062, 0.040))
    col = _mix(nt, sep.outputs[0], green, FROST)
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(col, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.55
    p.inputs["Specular IOR Level"].default_value = 0.22
    t = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(col, t.inputs["Color"])
    mx = nt.nodes.new("ShaderNodeMixShader")
    mx.inputs[0].default_value = 0.22
    nt.links.new(p.outputs[0], mx.inputs[1])
    nt.links.new(t.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    return m


def bark():
    """Scaly plates with dark cracks; small bits of snow caught on the scales where the frost value rises."""
    m, nt, out, sep = _new("Bark")
    N, L = nt.nodes, nt.links

    def math_(op, a, b, c=None, clamp=False):
        n = N.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            elif v is not None:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1.0, 1.0, 0.48); L.new(tc.outputs["Object"], mp.inputs[0])
    ns = N.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 75.0; ns.inputs["Detail"].default_value = 2.0
    L.new(tc.outputs["Object"], ns.inputs["Vector"])
    ad = N.new("ShaderNodeVectorMath"); ad.operation = "MULTIPLY_ADD"; ad.inputs[1].default_value = (0.016, 0.016, 0.016)
    L.new(ns.outputs["Color"], ad.inputs[0]); L.new(mp.outputs[0], ad.inputs[2])
    vo = N.new("ShaderNodeTexVoronoi"); vo.inputs["Scale"].default_value = 34.0; L.new(ad.outputs[0], vo.inputs["Vector"])
    cs = N.new("ShaderNodeSeparateColor"); L.new(vo.outputs["Color"], cs.inputs[0])
    a = _mix(nt, math_("MULTIPLY_ADD", sep.outputs[1], 0.55, math_("MULTIPLY", cs.outputs[0], 0.45)), (0.020, 0.016, 0.014), (0.100, 0.082, 0.070))
    rim = math_("MULTIPLY_ADD", vo.outputs["Distance"], 4.6, -2.0, True)
    a = _mix(nt, math_("MAXIMUM", rim, sep.outputs[2]), a, (0.012, 0.009, 0.008))
    white = math_("ADD", math_("MULTIPLY_ADD", ns.outputs[0], 4.2, -2.1), math_("MULTIPLY_ADD", sep.outputs[0], 2.3, -0.72), None, True)
    col = _mix(nt, white, a, (0.84, 0.88, 0.93))
    bp = N.new("ShaderNodeBump"); bp.inputs["Distance"].default_value = 0.006; bp.inputs["Strength"].default_value = 0.8
    L.new(math_("ADD", math_("MULTIPLY", vo.outputs["Distance"], -1.0), math_("ADD", math_("MULTIPLY", ns.outputs[0], 0.35), math_("MULTIPLY", white, 0.5))), bp.inputs["Height"])
    p = N.new("ShaderNodeBsdfPrincipled")
    L.new(col, p.inputs["Base Color"]); L.new(bp.outputs[0], p.inputs["Normal"])
    p.inputs["Roughness"].default_value = 0.8
    p.inputs["Specular IOR Level"].default_value = 0.2
    L.new(p.outputs[0], out.inputs["Surface"])
    return m


def lichen():
    m, nt, out, sep = _new("Lichen")
    a = _mix(nt, sep.outputs[1], (0.022, 0.018, 0.013), (0.200, 0.215, 0.125))
    col = _mix(nt, sep.outputs[0], a, FROST)
    p = nt.nodes.new("ShaderNodeBsdfDiffuse")
    nt.links.new(col, p.inputs["Color"])
    t = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(col, t.inputs["Color"])
    mx = nt.nodes.new("ShaderNodeMixShader")
    mx.inputs[0].default_value = 0.35
    nt.links.new(p.outputs[0], mx.inputs[1])
    nt.links.new(t.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    return m


def tree_snow():
    old = bpy.data.materials.get("TreeSnow")
    if old:
        bpy.data.materials.remove(old)
    return snow.material(name="TreeSnow", scale=1.0)


def all_materials():
    """In slot order: Bark, Needles, TreeSnow, Lichen (see geom.BARK ...)."""
    return [bark(), needles(), tree_snow(), lichen()]
