"""Rock shading: baked textures laid out in the rock's own frame, steered by two painted attributes.

rk  R tone, G warmth, B cavity (1 open), A wet streaks      rl  R black lichen, G map lichen, B rust, A snow dust (shares 0..1)
The dust is shared.snow's material behind a mask, so all snow stays one material; the same mask feeds the 'snow' AOV, bare rock writes 0."""
import bpy
from shared import snow
from rocks import tex

# How dark the paint may make bare rock: the least share left in a cavity (the light darkens it further by itself), wet streaks, black lichen
CAVITY, WET, LICHEN = 0.62, (0.055, 0.051, 0.048), (0.050, 0.049, 0.046)


def material(name="Rock"):
    m = snow.material("RockSnowDust", sss=False, bump=True); m.name = name          # its surface becomes the dust
    nt = m.node_tree; N, L = nt.nodes, nt.links
    out = next(n for n in N if n.type == "OUTPUT_MATERIAL"); aov = next(n for n in N if n.type == "OUTPUT_AOV")
    dust = out.inputs["Surface"].links[0].from_socket

    def put(v, s):
        if isinstance(v, (int, float)):
            s.default_value = v
        elif isinstance(v, tuple):
            s.default_value = v if len(v) == len(s.default_value) else (*v, 1.0)
        else:
            L.new(v, s)

    def mth(op, a, b=None, c=None, clamp=False):
        n = N.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is not None:
                put(v, n.inputs[i])
        return n.outputs[0]

    def vec(op, a, b):
        n = N.new("ShaderNodeVectorMath"); n.operation = op; put(a, n.inputs[0]); put(b, n.inputs[1])
        return n.outputs[0]

    def mix(f, a, b, mode="MIX"):
        n = N.new("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = mode; put(f, n.inputs[0]); put(a, n.inputs[6]); put(b, n.inputs[7])
        return n.outputs[2]

    def ramp(v, a, b, lo=0.0, hi=1.0):
        n = N.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP"
        for i, q in enumerate((v, a, b, lo, hi)):
            put(q, n.inputs[i])
        return n.outputs[0]

    def image(key, co, box, colour=True):
        n = N.new("ShaderNodeTexImage"); im = bpy.data.images.load(tex.FILES[key], check_existing=True)
        im.alpha_mode = "CHANNEL_PACKED"; im.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        n.image = im; n.interpolation = "Linear"
        if box:
            n.projection = "BOX"; n.projection_blend = box
        L.new(co, n.inputs[0]); return n.outputs["Color"], n.outputs["Alpha"]

    def attr(nm):
        n = N.new("ShaderNodeAttribute"); n.attribute_name = nm; s = N.new("ShaderNodeSeparateColor"); L.new(n.outputs["Color"], s.inputs[0])
        return (*s.outputs, n.outputs["Alpha"])

    tc = N.new("ShaderNodeTexCoord"); geo = N.new("ShaderNodeNewGeometry"); ob = tc.outputs["Object"]
    sx = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["Normal"], sx.inputs[0]); flat = ramp(mth("ABSOLUTE", sx.outputs[2]), 0.60, 0.82)
    a, b = 1 / (4096 * tex.PX), 1 / (2048 * tex.PX)
    c1, h1 = image("side", vec("MULTIPLY", ob, (a, a, b)), 0.12); c2, h2 = image("plane", vec("MULTIPLY", ob, (b, b, b)), 0)
    grow, clump = image("grow", vec("MULTIPLY", ob, (b, b, b)), 0.08, False); gs = N.new("ShaderNodeSeparateColor"); L.new(grow, gs.inputs[0])
    tone, warm, cav, wet = attr("rk"); blk, mp, rust, dst = attr("rl")
    c = mix(flat, c1, c2); h = N.new("ShaderNodeMix"); put(flat, h.inputs[0]); L.new(h1, h.inputs[2]); L.new(h2, h.inputs[3]); h = h.outputs[0]
    # streaks run down the face, whatever way the layers dip
    st = N.new("ShaderNodeTexNoise"); st.inputs["Scale"].default_value = 1.0; st.inputs["Detail"].default_value = 2.0; L.new(vec("MULTIPLY", geo.outputs["Position"], (13.0, 13.0, 1.1)), st.inputs["Vector"]); st = st.outputs[0]
    hs = N.new("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = 0.32; L.new(c, hs.inputs["Color"]); c = hs.outputs[0]          # grey rock, the colour comes from rust and lichen
    k = mth("MULTIPLY", mth("MULTIPLY_ADD", tone, 0.62, 0.26), mth("MULTIPLY_ADD", cav, 1.0 - CAVITY, CAVITY))
    c = mix(1.0, c, mix(warm, (0.93, 0.99, 1.07), (1.08, 0.99, 0.89)), "MULTIPLY")
    c = mix(mth("MULTIPLY", rust, ramp(st, 0.36, 0.62)), c, (0.255, 0.120, 0.050))
    n = N.new("ShaderNodeVectorMath"); n.operation = "SCALE"; L.new(c, n.inputs[0]); L.new(k, n.inputs[3]); c = n.outputs[0]
    w = mth("MULTIPLY", wet, ramp(st, 0.60, 0.40)); c = mix(mth("MULTIPLY", w, 0.62), c, WET)
    one = lambda ch, share, soft: mth("MULTIPLY", ramp(ch, mth("SUBTRACT", 1.0 - soft, share), mth("SUBTRACT", 1.0 + soft, share)), ramp(share, 0.0, 0.03))
    c = mix(mth("MULTIPLY", one(gs.outputs[1], mp, 0.012), 0.80), c, (0.235, 0.255, 0.115))
    c = mix(mth("MULTIPLY", one(gs.outputs[2], mth("MULTIPLY", mp, 0.45), 0.008), 0.85), c, (0.36, 0.135, 0.022))
    c = mix(mth("MULTIPLY", one(gs.outputs[0], mth("MULTIPLY_ADD", blk, 1.35, 0.05), 0.03), 0.88), c, LICHEN)
    bp = N.new("ShaderNodeBump"); bp.inputs["Distance"].default_value = 0.02; bp.inputs["Strength"].default_value = 1.0; L.new(h, bp.inputs["Height"])
    p = N.new("ShaderNodeBsdfPrincipled"); L.new(c, p.inputs["Base Color"]); L.new(bp.outputs[0], p.inputs["Normal"])
    put(mth("SUBTRACT", mth("SUBTRACT", 0.80, mth("MULTIPLY", flat, 0.16)), mth("MULTIPLY", w, 0.42)), p.inputs["Roughness"]); p.inputs["Specular IOR Level"].default_value = 0.42
    # snow dust: on whatever small steps look up, in clumps
    s2 = N.new("ShaderNodeSeparateXYZ"); L.new(bp.outputs[0], s2.inputs[0])
    share = mth("MULTIPLY", dst, mth("ADD", 0.45, mth("MULTIPLY", 1.1, mth("SUBTRACT", s2.outputs[2], 0.10, clamp=True))), clamp=True)
    d = mth("MULTIPLY", ramp(clump, mth("SUBTRACT", 0.96, share), mth("SUBTRACT", 1.06, share)), ramp(share, 0.02, 0.10), clamp=True)
    ms = N.new("ShaderNodeMixShader"); L.new(d, ms.inputs[0]); L.new(p.outputs[0], ms.inputs[1]); L.new(dust, ms.inputs[2])
    L.new(ms.outputs[0], out.inputs["Surface"]); L.new(d, aov.inputs["Value"])
    return m
