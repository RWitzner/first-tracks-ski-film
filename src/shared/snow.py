"""The one snow material used on ground, trees and gear, so all snow in the film matches.

Dry new snow: extremely bright, slightly blue in depth, strongly multiply scattered. At arm's length you see single
clumps of crystals (2-8 mm) with tiny shadows between them; that grain is what separates snow from plaster. Point
attributes 'disturbed' (churned by the skis) and 'litter' (needles and lichen under trees) are used when present.
A shader AOV called 'snow' marks snow pixels for the compositor (glitter)."""
import bpy
from shared import bl

ALBEDO = (0.915, 0.930, 0.948)


def material(name="Snow", scale=1.0, sss=None, bump=True, ground=None, wrap=0.10):
    """scale: size multiplier for the grain (1 = seen from 1-3 m). ground: use the ground's attributes."""
    ground = name.startswith("Ground") if ground is None else ground
    sss = ground if sss is None else sss          # scattering inside the snow is only worth its price close to the lens
    m = bpy.data.materials.new(name)
    nt = bl.nodes(m)
    N, L = nt.nodes, nt.links

    def math_(op, a, b=None, c=None, clamp=False):
        n = N.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    out = N.new("ShaderNodeOutputMaterial")
    geo = N.new("ShaderNodeNewGeometry")
    aov = N.new("ShaderNodeOutputAOV"); aov.aov_name = "snow"; aov.inputs["Value"].default_value = 1.0
    dist = N.new("ShaderNodeLightPath").outputs["Ray Length"]
    normal = None
    grain = None
    if bump:
        # (wavelength m, height m, detail, distance at which it fades out before it can alias)
        for wl, h, det, fade in ((0.047, 0.0052, 3.0, 17.0), (0.0135, 0.0030, 2.0, 7.0)):
            wl *= scale; h *= scale; fade *= scale
            t = N.new("ShaderNodeTexNoise")
            t.inputs["Scale"].default_value = 1.0 / wl
            t.inputs["Detail"].default_value = det
            t.inputs["Roughness"].default_value = 0.68
            L.new(geo.outputs["Position"], t.inputs["Vector"])
            f = math_("MULTIPLY", 2.0, math_("SUBTRACT", 1.0, math_("DIVIDE", dist, fade)), clamp=True)
            if ground:
                a = N.new("ShaderNodeAttribute"); a.attribute_name = "disturbed"
                f = math_("MULTIPLY", f, math_("ADD", 0.95, math_("MULTIPLY", a.outputs["Fac"], 0.6)))
            b = N.new("ShaderNodeBump")
            b.inputs["Distance"].default_value = h
            L.new(f, b.inputs["Strength"])
            L.new(t.outputs[0], b.inputs["Height"])
            if normal is not None:
                L.new(normal, b.inputs["Normal"])
            normal = b.outputs[0]
            grain = t.outputs[0]
    # base colour: hollows between the grains are a touch darker and bluer
    col = N.new("ShaderNodeMix"); col.data_type = "RGBA"
    col.inputs[6].default_value = (0.80, 0.845, 0.90, 1.0)
    col.inputs[7].default_value = (*ALBEDO, 1.0)
    if grain is not None:
        g = math_("MULTIPLY_ADD", grain, 3.2, -0.85, clamp=True)
        near = math_("SUBTRACT", 1.0, math_("DIVIDE", dist, 6.0 * scale), clamp=True)
        L.new(math_("SUBTRACT", 1.0, math_("MULTIPLY", near, math_("SUBTRACT", 1.0, g))), col.inputs[0])
    else:
        col.inputs[0].default_value = 1.0
    c = col.outputs[2]
    if ground:
        a = N.new("ShaderNodeAttribute"); a.attribute_name = "litter"
        t = N.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = 70.0; t.inputs["Detail"].default_value = 1.0
        L.new(geo.outputs["Position"], t.inputs["Vector"])
        t2 = N.new("ShaderNodeTexNoise"); t2.inputs["Scale"].default_value = 1.3; L.new(geo.outputs["Position"], t2.inputs["Vector"])
        sp = math_("MULTIPLY", math_("GREATER_THAN", t.outputs[0], 0.735), math_("MULTIPLY", a.outputs["Fac"], math_("MULTIPLY_ADD", t2.outputs[0], 3.0, -1.0, clamp=True)))
        mx = N.new("ShaderNodeMix"); mx.data_type = "RGBA"
        L.new(sp, mx.inputs[0]); L.new(c, mx.inputs[6]); mx.inputs[7].default_value = (0.055, 0.05, 0.032, 1.0)
        c = mx.outputs[2]
    if sss:
        p = N.new("ShaderNodeBsdfPrincipled")
        L.new(c, p.inputs["Base Color"])
        p.inputs["Roughness"].default_value = 0.62; p.inputs["IOR"].default_value = 1.31
        p.inputs["Specular IOR Level"].default_value = 0.25
        L.new(math_("SUBTRACT", 2.2, math_("DIVIDE", dist, 9.0), clamp=True), p.inputs["Subsurface Weight"])
        p.inputs["Subsurface Scale"].default_value = 0.0016 * scale
        p.inputs["Subsurface Radius"].default_value = (0.85, 1.0, 1.2)
        if normal is not None:
            L.new(normal, p.inputs["Normal"])
        surf = p.outputs[0]
    else:
        # diffuse with a little light leaking through thin crests
        d = N.new("ShaderNodeBsdfDiffuse"); L.new(c, d.inputs["Color"]); d.inputs["Roughness"].default_value = 0.0
        tr = N.new("ShaderNodeBsdfTranslucent"); tr.inputs["Color"].default_value = (0.86, 0.92, 0.98, 1.0)
        mx = N.new("ShaderNodeMixShader"); mx.inputs[0].default_value = wrap
        L.new(d.outputs[0], mx.inputs[1]); L.new(tr.outputs[0], mx.inputs[2])
        if normal is not None:
            L.new(normal, d.inputs["Normal"])
        surf = mx.outputs[0]
    L.new(surf, out.inputs["Surface"])
    return m
