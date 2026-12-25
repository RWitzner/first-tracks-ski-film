"""Materials of the gear: procedural nodes plus vertex attributes, no image files. Lengths in attributes are mm."""
import bpy
from shared import bl, snow


class G:
    """Tiny helper to write node graphs as expressions."""

    def __init__(self, name, rest=False):
        """rest: textures stick to the attribute `rest` (metres) instead of object coordinates, for parts that bend."""
        self.rest = rest
        self.mat = bpy.data.materials.new(name)
        self.nt = bl.nodes(self.mat)
        self.N, self.L = self.nt.nodes, self.nt.links
        self.out = self.N.new("ShaderNodeOutputMaterial")
        self._geo = None

    def put(self, sock, v):
        if v is None:
            return
        if hasattr(v, "is_output"):
            self.L.new(v, sock)
        elif isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == "RGBA":
            sock.default_value = (*v, 1.0)
        else:
            sock.default_value = v

    def attr(self, name, vec=False):
        n = self.N.new("ShaderNodeAttribute"); n.attribute_name = name
        return n.outputs["Vector" if vec else "Factor"]

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.N.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.put(n.inputs[i], v)
        return n.outputs[0]

    def add(self, a, b): return self.math("ADD", a, b)
    def sub(self, a, b): return self.math("SUBTRACT", a, b)
    def mul(self, a, b): return self.math("MULTIPLY", a, b)
    def abs(self, a): return self.math("ABSOLUTE", a)

    def ramp(self, x, a, b, lo=0.0, hi=1.0, smooth=True):
        """x from a..b mapped to lo..hi, clamped."""
        n = self.N.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"; n.clamp = True
        self.put(n.inputs[0], x)
        for i, v in zip((1, 2, 3, 4), (a, b, lo, hi)):
            self.put(n.inputs[i], v)
        return n.outputs[0]

    def mix(self, f, a, b):
        """Colour mix."""
        n = self.N.new("ShaderNodeMix"); n.data_type = "RGBA"; n.clamp_factor = True
        self.put(n.inputs[0], f); self.put(n.inputs[6], a); self.put(n.inputs[7], b)
        return n.outputs[2]

    def mixf(self, f, a, b):
        n = self.N.new("ShaderNodeMix"); n.data_type = "FLOAT"; n.clamp_factor = True
        self.put(n.inputs[0], f); self.put(n.inputs[2], a); self.put(n.inputs[3], b)
        return n.outputs[0]

    def scale(self, col, f):
        """Colour times a scalar."""
        n = self.N.new("ShaderNodeVectorMath"); n.operation = "SCALE"
        self.put(n.inputs[0], col); self.put(n.inputs["Scale"], f)
        return n.outputs[0]

    def obj(self, s=1.0):
        """Object (or rest) coordinates in metres times s."""
        v = self.attr("rest", True) if self.rest else self.N.new("ShaderNodeTexCoord").outputs["Object"]
        return v if s == 1.0 else self.vmul(v, (s, s, s))

    def vmul(self, v, k):
        n = self.N.new("ShaderNodeVectorMath"); n.operation = "MULTIPLY"
        self.put(n.inputs[0], v); n.inputs[1].default_value = k
        return n.outputs[0]

    def noise(self, vec, wl, detail=1.0, rough=0.5, col=False, dims="3D"):
        """Noise with wavelength wl in the units of vec, 0..1 round 0.5."""
        n = self.N.new("ShaderNodeTexNoise"); n.noise_dimensions = dims
        self.put(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value = 1.0 / wl; n.inputs["Detail"].default_value = detail; n.inputs["Roughness"].default_value = rough
        return n.outputs["Color" if col else "Factor"]

    def voronoi(self, vec, wl, feature="F1", rnd=1.0):
        n = self.N.new("ShaderNodeTexVoronoi"); n.feature = feature
        self.put(n.inputs["Vector"], vec); n.inputs["Scale"].default_value = 1.0 / wl
        n.inputs["Randomness"].default_value = rnd
        return n.outputs["Distance"]

    def sep(self, v):
        n = self.N.new("ShaderNodeSeparateXYZ"); self.put(n.inputs[0], v)
        return n.outputs

    def comb(self, x=0.0, y=0.0, z=0.0):
        n = self.N.new("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.put(n.inputs[i], v)
        return n.outputs[0]

    def bump(self, h, dist, normal=None, strength=1.0):
        n = self.N.new("ShaderNodeBump"); n.inputs["Distance"].default_value = dist
        self.put(n.inputs["Strength"], strength); self.put(n.inputs["Height"], h)
        if normal is not None:
            self.put(n.inputs["Normal"], normal)
        return n.outputs[0]

    def bsdf(self, color, rough, spec=0.5, normal=None, metal=0.0, sheen=0.0, sheen_tint=None, coat=0.0, coat_rough=0.1, ior=1.5):
        p = self.N.new("ShaderNodeBsdfPrincipled")
        self.put(p.inputs["Base Color"], color); self.put(p.inputs["Roughness"], rough)
        self.put(p.inputs["Specular IOR Level"], spec); self.put(p.inputs["Metallic"], metal)
        self.put(p.inputs["IOR"], ior)
        if normal is not None:
            self.put(p.inputs["Normal"], normal)
        if sheen:
            p.inputs["Sheen Weight"].default_value = sheen; p.inputs["Sheen Roughness"].default_value = 0.5
            if sheen_tint is not None:
                self.put(p.inputs["Sheen Tint"], sheen_tint)
        if coat:
            self.put(p.inputs["Coat Weight"], coat); p.inputs["Coat Roughness"].default_value = coat_rough
        return p.outputs[0]

    def prop(self, name):
        """Custom property of the object, set per frame by gear.pose."""
        n = self.N.new("ShaderNodeAttribute"); n.attribute_type = "OBJECT"; n.attribute_name = name
        return n.outputs["Factor"]

    def stick(self, name="stick"):
        """Willingness to hold snow: two patterns, mixed by the object's `snowmix`."""
        return self.mixf(self.prop("snowmix"), self.attr(name), self.attr(name + "2"))

    def film(self, f, p, wl=2.4, lo=-0.22, hi=0.06):
        """Powder stuck as a thin white film, just outside the lumps of soft.snow_height: f = willingness of the spot, p in mm."""
        n = self.noise(p, wl, 4.0, 0.68)
        x = self.sub(self.add(f, self.mul(self.sub(n, 0.5), 0.62)), self.sub(1.0, self.mul(self.prop("snow"), 0.72)))
        return self.mul(self.ramp(x, lo, hi), 0.94)

    def finish(self, sh):
        self.L.new(sh, self.out.inputs["Surface"])
        return self.mat


WHITE = (0.87, 0.895, 0.925)
TAN = (0.300, 0.150, 0.056)
TAN_WORN = (0.420, 0.245, 0.115)
CHAR = (0.026, 0.027, 0.030)
ORANGE = (0.66, 0.155, 0.018)


def glove():
    g = G("Glove", True)
    o = g.obj(1000.0)                               # mm
    tan, cloth, strap, seam, along, cav, tab = (g.attr(k) for k in ("tan", "cloth", "strap", "seam", "along", "cav", "tab"))
    part = g.attr("part")
    lea = g.ramp(tan, -0.35, 0.35)
    clo = g.ramp(cloth, -0.35, 0.35)
    st = g.ramp(strap, -0.3, 0.5)
    tb = g.mul(st, g.ramp(tab, -0.5, 0.5))
    # goatskin: colour drifts with wear, handling dirt settles in the creases, ridges rub lighter
    n1 = g.noise(o, 26.0, 3.0, 0.6); n2 = g.noise(o, 5.0, 3.0, 0.6)
    ta = g.mix(g.ramp(g.add(g.mul(n1, .6), g.mul(n2, .4)), 0.36, 0.64), (0.215, 0.100, 0.036), TAN)
    ta = g.mix(g.mul(g.ramp(cav, 0.95, 1.2), g.ramp(n2, 0.45, 0.7)), ta, TAN_WORN)
    ch = g.mix(g.ramp(n1, 0.35, 0.7), CHAR, (0.040, 0.041, 0.044))
    ch = g.mix(g.mul(g.ramp(cav, 1.0, 1.24), 0.35), ch, (0.085, 0.083, 0.080))
    wv = g.noise(o, 1.3, 1.0)                        # softshell knit
    cl = g.mix(wv, (0.020, 0.022, 0.026), (0.036, 0.039, 0.044))
    col = g.mix(lea, ch, ta)
    col = g.mix(clo, col, cl)
    dirt = g.ramp(cav, 0.15, 0.85)
    col = g.scale(col, g.add(0.38, g.mul(dirt, 0.62)))
    # stitching: pale thread, 2.6 mm on, 0.9 mm off, 0.9 mm beside the seam line
    da = g.math("FRACT", g.mul(along, 1 / 3.5))
    th = g.mul(g.ramp(g.abs(g.sub(seam, 1.5)), 0.42, 0.22), g.mul(g.ramp(da, 0.06, 0.14), g.ramp(da, 0.80, 0.72)))
    col = g.mix(g.mul(th, 0.75), col, g.mix(lea, (0.22, 0.20, 0.17), (0.50, 0.36, 0.20)))
    web = g.math("SINE", g.mul(g.sep(o)[1], 2 * 3.14159 / 1.6))
    col = g.mix(st, col, g.mix(g.ramp(web, -1, 1), (0.018, 0.018, 0.020), (0.034, 0.034, 0.037)))
    col = g.mix(tb, col, (0.030, 0.031, 0.034))
    rough = g.mixf(lea, 0.60, g.ramp(n2, 0.3, 0.7, 0.50, 0.62))
    rough = g.mixf(clo, rough, 0.88)
    rough = g.mixf(st, rough, 0.72); rough = g.mixf(tb, rough, 0.50)
    # leather grain
    v = g.voronoi(o, 1.25, "DISTANCE_TO_EDGE"); fine = g.noise(o, 0.8, 1.0)
    gr = g.add(g.ramp(v, 0.0, 0.16), g.mul(fine, 0.6))
    b = g.bump(gr, 0.00009, strength=g.mixf(clo, 0.75, 0.2))
    b = g.bump(wv, 0.00022, b, strength=clo)
    b = g.bump(g.mul(th, 1.0), 0.0003, b)
    k = g.film(g.stick(), o)
    return g.finish(g.bsdf(g.mix(k, col, WHITE), g.mixf(k, rough, .8), 0.42, g.bump(g.mul(k, g.noise(o, 1.8, 3.0, .6)), .0007, b), sheen=0.08))


def plain(name, col, rough, spec=0.5, metal=0.0, bump=0.0, wl=1.0, coat=0.0, var=0.25):
    """Solid material with a little life: tone and gloss vary, optional fine bump (mm)."""
    g = G(name); o = g.obj(1000.0)
    n = g.noise(o, 14.0, 3.0, 0.6)
    c = g.mix(n, tuple(x * (1 - var) for x in col), tuple(min(x * (1 + var), 1) for x in col))
    r = g.ramp(n, 0.3, 0.7, rough * 0.88, min(rough * 1.12, 1))
    b = g.bump(g.noise(o, wl, 2.0), bump / 1000) if bump else None
    return g.finish(g.bsdf(c, r, spec, b, metal, coat=coat))


def rubber():
    g = G("Grip rubber"); o = g.obj(1000.0)
    n = g.noise(o, 11.0, 3.0, 0.6)
    c = g.mix(n, (0.016, 0.016, 0.017), (0.030, 0.030, 0.031))
    return _dusty(g, c, g.ramp(n, .3, .7, .46, .62), g.bump(g.noise(o, 0.8, 1.0), 0.0001), spec=0.4)


def hard_plastic():
    """Black nylon. On top of the grip (z > 87 mm) a rust ring round a two-peaked mountain with a snow line: the skier's own mark."""
    g = G("Hard plastic"); o = g.obj(1000.0); p = g.sep(o)
    n = g.noise(o, 9.0, 3.0, 0.6)

    peak = lambda x0, top, k: g.sub(top, g.mul(g.abs(g.sub(p[0], x0)), k))
    h = g.math("MAXIMUM", peak(-2.7, 6.2, 1.55), peak(4.0, 1.6, 1.35)); step = lambda q: g.ramp(q, -.22, .22)
    m = g.mul(step(g.sub(h, p[1])), step(g.add(p[1], 4.4)))
    m = g.mul(m, step(g.sub(g.abs(g.sub(p[1], g.sub(2.0, g.abs(g.sub(g.math("PINGPONG", g.add(p[0], 40.0), 1.6), .8))))), .55)))      # snow line
    r = g.math("SQRT", g.add(g.mul(p[0], p[0]), g.mul(p[1], p[1]))); on = g.ramp(p[2], 87.0, 87.6)
    k = g.mul(on, g.math("MAXIMUM", m, g.ramp(g.abs(g.sub(r, 14.3)), 1.05, .75)))
    c = g.mix(k, g.mix(n, (0.020, 0.020, 0.022), (0.036, 0.036, 0.038)), g.mix(n, (.36, .085, .014), (.46, .115, .018)))
    return _dusty(g, c, g.ramp(n, .3, .7, .46, .62), g.bump(k, .00025), spec=.4)


def webbing():
    g = G("Webbing", True); o = g.obj(1000.0)
    a = g.math("SINE", g.mul(g.attr("along"), 2 * 3.14159 / 1.05)); n = g.noise(o, 7.0, 2.0)
    c = g.mix(g.ramp(a, -1, 1), (0.019, 0.019, 0.021), (0.030, 0.030, 0.033))
    return _dusty(g, g.mix(g.mul(n, .3), c, (.055, .055, .056)), 0.80, g.bump(a, 0.00009), spec=0.3)


def shaft():
    """Carbon-look shaft: near-black clear-coated tube, thin contour rings in sand and one orange band."""
    g = G("Shaft"); p = g.sep(g.obj(1000.0)); z = p[2]
    ang = g.math("ARCTAN2", p[1], p[0])
    w1 = g.math("SINE", g.add(g.mul(z, 2.4), g.mul(ang, 7.0))); w2 = g.math("SINE", g.sub(g.mul(z, 2.4), g.mul(ang, 7.0)))
    c = g.mix(g.ramp(g.mul(w1, w2), -0.6, 0.6), (0.010, 0.011, 0.012), (0.028, 0.029, 0.031))
    # contour rings that wander round the shaft, denser towards the grip
    h = g.add(g.mul(z, 1 / 30.0), g.mul(g.noise(g.comb(g.mul(p[0], 5.0), g.mul(p[1], 5.0), z), 75.0, 1.0), 5.0))
    f = g.math("FRACT", h); ln = g.mul(g.ramp(g.abs(g.sub(f, .5)), .045, .02), g.mul(g.ramp(z, -430, -400), g.ramp(z, -120, -130)))
    c = g.mix(g.mul(ln, 0.8), c, (0.42, 0.36, 0.27))
    band = g.mul(g.ramp(z, -474, -473), g.ramp(z, -446, -447))
    c = g.mix(band, c, ORANGE)
    sc = g.noise(g.vmul(g.obj(1000.0), (1, 1, 0.05)), 0.9, 2.0)
    return g.finish(g.bsdf(c, g.ramp(sc, .5, .7, .26, .42), 0.5, coat=0.5, coat_rough=0.12))


def metal(name="Steel", col=(0.52, 0.52, 0.53), rough=0.32):
    return plain(name, col, rough, 0.5, 1.0, 0.04, 0.8, var=0.12)


def fabric(name, col, dark, seams=(), rings=(), rough=0.63, panel=None, zips=()):
    """Three-layer shell fabric. Rest coordinates `sl` = (mm along, and round as a circle), `dust` = where powder settles,
    `inner` = turned-in hem. seams: angles of the long seams; rings: mm along of the cross seams;
    panel: (angle, half width, from, to, colour); zips: (angle, from, to)."""
    g = G(name); p = g.attr("sl", True); x = g.sep(p); s = x[0]
    r = g.math("SQRT", g.add(g.mul(x[1], x[1]), g.mul(x[2], x[2]))); th = g.math("ARCTAN2", x[2], x[1]); v = g.mul(th, r)
    off = lambda q: g.mul(g.math("WRAP", g.sub(th, q), 3.14159, -3.14159), r)          # mm round the tube from the angle q
    big = g.noise(p, 95.0, 2.0); mid = g.noise(p, 17.0, 2.0, 0.5); fine = g.noise(p, 2.6, 2.0, 0.6)
    c = g.mix(g.ramp(big, .3, .7), tuple(a * .92 for a in col), tuple(min(a * 1.05, 1) for a in col))
    c = g.mix(g.mul(g.ramp(mid, .52, .75), .14), c, dark)
    thr = g.add(g.noise(g.vmul(p, (1, .22, .22)), .9, 1.0), g.noise(g.vmul(p, (.22, 1, 1)), .9, 1.0))            # threads both ways, 0..2 round 1
    rip = lambda q: g.ramp(g.abs(g.sub(g.math("FRACT", g.mul(q, 1 / 5.2)), .5)), .40, .47)
    grid = g.math("MAXIMUM", rip(s), rip(v))
    c = g.scale(c, g.sub(g.add(.80, g.mul(thr, .20)), g.mul(grid, .075)))
    h = 0.0; st = 0.0
    if panel is not None:
        a, w, s0, s1, pc = panel
        e = g.math("MINIMUM", g.sub(w, g.abs(off(a))), g.math("MINIMUM", g.sub(s, s0), g.sub(s1, s)))
        k = g.ramp(e, -.3, .3); c = g.mix(k, c, g.mix(big, tuple(a * .8 for a in pc), pc)); h = g.mul(k, .5)
        st = g.mul(g.ramp(g.abs(g.sub(e, 2.2)), .55, .15), g.ramp(g.abs(g.sub(g.math("FRACT", g.mul(g.add(s, v), 1 / 3.4)), .5)), .40, .30))

    def seam(d, along):
        """A felled seam: ridge on one side, groove, two rows of stitching, and short puckers where the thread draws the cloth together."""
        a = g.abs(d)
        puck = g.mul(g.mul(g.sub(g.noise(g.comb(along, g.mul(d, .16), 5.0), 9.5, 1.0, .6), .5), 1.5), g.ramp(a, 17.0, 2.0))
        ridge = g.mul(g.ramp(d, -.2, .5), g.ramp(d, 9.0, 8.0)); groove = g.ramp(a, .9, 0.0)
        rows = g.math("MAXIMUM", g.ramp(g.abs(g.sub(d, 1.8)), .55, .15), g.ramp(g.abs(g.sub(d, 7.4)), .55, .15))
        dash = g.ramp(g.abs(g.sub(g.math("FRACT", g.mul(along, 1 / 3.6)), .5)), .40, .30)
        return g.add(puck, g.sub(g.mul(ridge, .55), g.add(g.mul(groove, .9), g.mul(g.ramp(g.abs(g.sub(d, 1.8)), 1.3, .2), .25)))), g.mul(rows, dash)
    for q in seams:
        hh, ss = seam(off(q), s); h = g.add(h, hh); st = g.math("MAXIMUM", st, ss)
    for q in rings:
        hh, ss = seam(g.sub(s, q), v); h = g.add(h, hh); st = g.math("MAXIMUM", st, ss)
    c = g.mix(g.mul(st, .7), c, tuple(a * .42 for a in col))
    zk = 0.0
    for q, s0, s1 in zips:                                  # laminated zip with round ends: matt black tape, the teeth as a line in the middle
        e = g.math("MAXIMUM", g.math("MAXIMUM", g.sub(s0, s), g.sub(s, s1)), 0.0); a = off(q)
        d = g.math("SQRT", g.add(g.mul(a, a), g.mul(e, e)))
        k = g.ramp(d, 4.4, 3.9); zk = g.math("MAXIMUM", zk, k)
        h = g.add(h, g.sub(g.mul(g.ramp(d, 7.0, 5.0), .5), g.add(g.mul(g.ramp(d, 5.2, 4.2), .7), g.mul(g.ramp(d, 1.0, .2), .7))))
    c = g.mix(zk, c, (.013, .013, .015))
    k = g.film(g.stick("dust"), p, 3.0)
    c = g.mix(k, c, WHITE)
    c = g.mix(g.attr("inner"), c, (.05, .05, .055))
    # wrinkles across the sleeve where the simulated cloth is squeezed: `wr` = their height in mm (soft.Cloth.squeeze)
    wr = g.attr("wr"); bend = g.mul(g.sub(g.noise(p, 34.0, 1.0), .5), 26.0)
    q = g.comb(g.add(s, bend), x[1], x[2]); fold = lambda n, k: g.math("POWER", g.sub(1.0, g.math("MINIMUM", g.mul(g.abs(g.sub(n, .5)), k), 1.0)), 1.5)
    w1 = g.noise(g.vmul(q, (1, .22, .22)), 15.0, 1.0, .5); w2 = g.noise(g.vmul(q, (1, .30, .30)), 7.0, 1.0, .5)
    fine_w = g.add(g.mul(g.sub(w1, .5), 2.4), g.add(g.mul(fold(w1, 5.0), .45), g.mul(g.sub(w2, .5), .9)))
    # a few long sharp creases that stay in the laminate, slanting both ways round the arm
    old = 0.0
    for tw, ph in ((.0105, 11.0), (-.0085, 57.0)):
        a = g.mul(s, tw); ca, sa = g.math("COSINE", a), g.math("SINE", a)
        t = g.comb(g.add(g.mul(s, .16), ph), g.sub(g.mul(x[1], ca), g.mul(x[2], sa)), g.add(g.mul(x[1], sa), g.mul(x[2], ca)))
        old = g.add(old, g.mul(fold(g.noise(t, 26.0, 1.0, .4), 11.0), g.mul(g.ramp(g.noise(p, 52.0 + ph * .3, 1.0), .50, .66), g.ramp(g.noise(p, 21.0 + ph * .1, 1.0), .35, .60))))
    wv = g.mul(g.math("SINE", g.mul(s, 6.2832 / .62)), g.math("SINE", g.mul(v, 6.2832 / .62)))
    near = g.ramp(g.N.new("ShaderNodeLightPath").outputs["Ray Length"], 0.55, 0.15)
    n = g.bump(h, .001)
    n = g.bump(g.add(g.mul(mid, .40), g.add(g.mul(fine_w, wr), g.mul(old, .48))), .001, n)
    n = g.bump(g.add(g.mul(fine, .10), g.mul(k, g.mul(fine, 2.5))), .0005, n, .7)
    n = g.bump(wv, .00005, n, near)
    rf = g.mixf(zk, g.ramp(fine, .3, .7, rough - .04, rough + .06), .42)
    return g.finish(g.bsdf(c, g.mixf(k, rf, .8), 0.30, n, sheen=0.07, sheen_tint=(1, .9, .8)))


def topsheet(name="Topsheet", flip=1.0):
    """Own graphic: contour map of a mountain in petrol and sand, a rust sun behind the shovel. `hgt` contour steps, `grd` steps per mm."""
    g = G(name, True); o = g.obj(1000.0); P = g.sep(o)
    h, gr = g.attr("hgt"), g.math("MAXIMUM", g.attr("grd"), 1e-4)
    f = g.math("FRACT", h); d = g.math("DIVIDE", g.math("MINIMUM", f, g.sub(1.0, f)), gr)
    idx = g.math("LESS_THAN", g.math("FLOORED_MODULO", g.math("ROUND", h), 5.0), .5)
    ln = g.math("SUBTRACT", 1.0, g.ramp(g.sub(d, g.mixf(idx, .75, 1.5)), -.35, .35))
    tint = g.mix(g.ramp(h, -4.0, 9.0), (.006, .017, .024), (.018, .062, .074))
    sun = g.math("SQRT", g.add(g.math("POWER", g.sub(P[0], 9.0 * flip), 2.0), g.math("POWER", g.sub(P[1], 735.0), 2.0)))
    disc = g.ramp(g.sub(sun, 38.0), .5, -.5)
    halo = g.ramp(g.abs(g.sub(sun, 45.0)), 1.3, .6)
    rust = g.mix(g.ramp(P[1], 700, 770), (.27, .060, .017), (.40, .115, .028))
    base = g.mix(disc, tint, rust); base = g.mix(g.mul(halo, .8), base, rust)
    zone = g.mul(g.ramp(P[1], 262, 258), g.ramp(P[1], -322, -318)); base = g.mix(zone, base, (.010, .011, .012))
    c = g.mix(g.mul(g.mul(ln, g.sub(1.0, g.mul(zone, .85))), .90), base, g.mix(disc, (.43, .365, .265), (.52, .27, .12)))
    # wear: hairline scratches mostly along the ski, some across
    sc = g.noise(g.vmul(o, (1.0, .035, 1.0)), 1.1, 2.0, .7); sc2 = g.noise(g.vmul(o, (.35, .10, 1.0)), 1.6, 1.0, .5)
    hair = g.add(g.mul(g.ramp(sc, .69, .73), .5), g.mul(g.ramp(sc2, .74, .77), .6))
    c = g.mix(g.mul(hair, .28), c, (.35, .36, .37))
    k = g.film(g.attr("stick"), g.comb(P[0], g.mul(g.add(P[1], g.mul(g.prop("slide"), 1000.0)), .45), P[2]), 2.6, -.34, .20)
    c = g.mix(k, c, WHITE)
    rf = g.mixf(k, g.add(g.ramp(g.noise(o, 30.0, 3.0), .3, .7, .20, .34), g.mul(hair, .25)), .82)
    n = g.bump(g.add(g.mul(k, g.noise(o, 2.6, 3.0, .6)), g.mul(hair, -.12)), .0011)
    return g.finish(g.bsdf(c, rf, .5, n, coat=.35, coat_rough=.12))


def _dusty(g, c, rough, n=None, metal=0.0, spec=.5, p=None):
    """Common ending: powder film where `stick` says so."""
    o = p or g.obj(1000.0); k = g.film(g.stick(), o)
    b = g.bump(g.mul(k, g.noise(o, 2.0, 3.0, .6)), .0008, n)
    return g.finish(g.bsdf(g.mix(k, c, WHITE), g.mixf(k, rough, .82), spec, b, g.mixf(k, metal, 0.0) if metal else 0.0))


def sidewall():
    g = G("Sidewall", True); n = g.noise(g.vmul(g.obj(1000.0), (1, .05, 1)), 1.5, 2.0)
    return _dusty(g, g.mix(n, (.013, .013, .014), (.030, .030, .031)), .48, g.bump(n, .0002))


def edge_steel():
    g = G("Steel edge", True); o = g.vmul(g.obj(1000.0), (1, .02, 1)); n = g.noise(o, .8, 2.0); w = g.noise(g.obj(1000.0), 60.0, 2.0)
    return g.finish(g.bsdf(g.mix(g.ramp(w, .55, .8), (.50, .50, .51), (.33, .25, .18)), g.ramp(n, .3, .7, .20, .42), .5, g.bump(n, .00004), 1.0))


def base():
    g = G("Sintered base", True); n = g.noise(g.vmul(g.obj(1000.0), (1, .015, 1)), .9, 2.0)
    return g.finish(g.bsdf((.012, .012, .013), .42, .5, g.bump(n, .00008)))


def boot_shell():
    g = G("Boot shell"); o = g.obj(1000.0); n = g.noise(o, 45.0, 3.0); sc = g.noise(g.vmul(o, (.5, .5, 1.6)), 2.2, 2.0, .7)
    c = g.mix(g.mul(g.ramp(sc, .66, .74), .35), g.mix(n, (.030, .033, .036), (.046, .050, .054)), (.16, .16, .165))
    return _dusty(g, c, g.ramp(n, .3, .7, .36, .50), g.bump(g.noise(o, 1.0, 1.0), .00006))


def dark_plastic():
    g = G("Dark plastic"); o = g.obj(1000.0); n = g.noise(o, 12.0, 3.0)
    return _dusty(g, g.mix(n, (.014, .014, .015), (.026, .026, .028)), g.ramp(n, .3, .7, .38, .55))


def alu():
    g = G("Aluminium"); n = g.noise(g.obj(1000.0), 1.2, 2.0)
    return _dusty(g, (.46, .46, .47), g.ramp(n, .3, .7, .28, .40), None, 1.0)


def accent():
    g = G("Accent"); n = g.noise(g.obj(1000.0), 18.0, 2.0)
    return _dusty(g, g.mix(n, tuple(a * .8 for a in ORANGE), ORANGE), .42)


def velcro():
    """Hook-and-loop tab: rubbery outside with a stitched border. `uv` = mm from the middle, `half` = half sizes."""
    g = G("Cuff tab"); u = g.attr("uv", True); p = g.sep(u); w = g.sep(g.attr("half", True))
    e = g.math("MINIMUM", g.sub(w[0], g.abs(p[0])), g.sub(w[1], g.abs(p[1])))
    ln = g.ramp(g.abs(g.sub(e, 3.2)), .55, .15); ds = g.ramp(g.abs(g.sub(g.math("FRACT", g.mul(g.add(p[0], p[1]), 1 / 3.2)), .5)), .40, .30)
    c = g.mix(g.mul(g.mul(ln, ds), .7), (.024, .025, .027), (.10, .10, .105)); n = g.noise(u, 1.2, 2.0)
    return _dusty(g, c, .66, g.bump(g.sub(g.mul(n, .25), g.mul(ln, .5)), .0005), p=u)


def gear_snow():
    """The film's snow, with its grain fixed to the part it sticks to (attribute `rest`, metres) instead of to the world."""
    m = snow.material("GearSnow", scale=0.42, sss=False); nt = m.node_tree
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_name = "rest"
    o = nt.nodes.new("ShaderNodeAttribute"); o.attribute_type = "OBJECT"; o.attribute_name = "slide"      # the skis' powder slides back
    c = nt.nodes.new("ShaderNodeCombineXYZ"); nt.links.new(o.outputs["Factor"], c.inputs[1])
    v = nt.nodes.new("ShaderNodeVectorMath"); nt.links.new(a.outputs["Vector"], v.inputs[0]); nt.links.new(c.outputs[0], v.inputs[1])
    for l in list(nt.links):
        if l.from_node.type == "NEW_GEOMETRY" and l.from_socket.name == "Position":
            t = l.to_socket; nt.links.remove(l); nt.links.new(v.outputs[0], t)
    return m


JACKET, PANTS, CHARCOAL = (0.560, 0.122, 0.017), (0.022, 0.031, 0.038), (0.030, 0.032, 0.036)
SKYWARD = {"R": 0.0, "L": 0.0}                # angle on each sleeve that faces the eye; set by gear.build from the cloth


def sleeve_zips(side):
    """(angle, from, to) in rest coordinates (mm): pit zip on both arms, a pass pocket on the left forearm."""
    f = 1.0 if side == "R" else -1.0; a = SKYWARD[side]
    return ((a + 0.35 * f, 20.0, 215.0),) + (((a - 0.10, 405.0, 535.0),) if side == "L" else ())


def sleeve_shell(side):
    f = 1.0 if side == "R" else -1.0; zips = sleeve_zips(side)
    return fabric("Jacket sleeve " + side, JACKET, (.38, .070, .009), seams=(2.75 * f, -1.35 * f), rings=(255.0, 632.0),
                  panel=(0.0, 52.0, 262.0, 470.0, CHARCOAL), zips=zips)


def pants_shell(side):
    return fabric("Trousers " + side, PANTS, (.012, .017, .021), seams=(1.5708, -1.5708), rings=(430.0, 640.0), rough=.62)


def jacket_body():
    return fabric("Jacket body", JACKET, (.38, .070, .009), rings=(-170.0, 300.0), zips=((1.5708, -168.0, 590.0),))


_CACHE = {}


def get(k):
    f = dict(glove=glove, rubber=rubber, plastic=hard_plastic, web=webbing, shaft=shaft, metal=metal, side=sidewall, edge=edge_steel, base=base,
             boot=boot_shell, dark=dark_plastic, alu=alu, accent=accent, velcro=velcro, body=jacket_body,
             top_R=lambda: topsheet("Topsheet R", 1.0), top_L=lambda: topsheet("Topsheet L", -1.0),
             sleeve_R=lambda: sleeve_shell("R"), sleeve_L=lambda: sleeve_shell("L"), leg_R=lambda: pants_shell("R"), leg_L=lambda: pants_shell("L"),
             snow=gear_snow)
    try:
        _CACHE[k].name                       # still alive (a new scene removes the old materials)
    except (KeyError, ReferenceError):
        _CACHE[k] = f[k]()
    return _CACHE[k]


SLOTS = dict(glove=("glove",), pole=("rubber", "shaft", "web", "metal", "plastic"), ski_R=("top_R", "side", "edge", "base"), ski_L=("top_L", "side", "edge", "base"),
             boot=("boot", "dark", "alu", "accent", "rubber"), helmet=("dark",))
SLOTS.update(strap=SLOTS["pole"], binding=SLOTS["boot"], ski=SLOTS["ski_R"])


def slots(part):
    return [get(k) for k in SLOTS[part]]


def make(kind):
    return get(kind)
