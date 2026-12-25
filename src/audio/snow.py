"""Skis in snow: the scrape of the wind-packed crest, powder closing over the skis, the snow they throw and the final slash.
Three things drive it: how hard the skis press, how fast they are dragged sideways and forwards through the snow (telemetry), and how
much snow really hangs in the air around the head in the picture (seen.npz). Deep powder has no edges: everything here is dense, breathy
noise that swells and sinks. A sound with a beginning is rare."""
import numpy as np
from audio import dsp as D, seen
from audio.scene import sm

DEEP = [(25, -6), (63, -1), (125, 0), (250, 0), (500, -1.5), (1000, -5.5), (2000, -11), (4000, -16), (8000, -24), (16000, -38)]                   # closed over: dull, heavy
RUSH = [(25, -15), (63, -9), (125, -4.5), (250, -1.5), (400, 0), (800, 0), (1250, -1), (2000, -2.5), (3150, -4), (5000, -6.5), (8000, -11), (12500, -19), (20000, -32)]
AIRY = [(100, -40), (300, -25), (600, -14), (1200, -6), (2200, -1.5), (3500, 0), (5000, -1), (8000, -5), (12500, -13), (20000, -27)]              # grains in the air


def cloud(s, name, level, rate, f0, spread, q, dirs, alpha=1.9, top=10.0, tau=None, att=None):
    """A Poisson cloud of tiny impacts whose summed level follows `level` (dBFS rms, control rate). f0: median frequency
    (curve or number), spread in nepers, q: ringing (cycles), dirs(t, g) -> directions in the head frame."""
    rate = np.where(level > -95, np.broadcast_to(rate, (s.m,)), 0.0)
    E = D.Events(name + "/t", rate); L = []
    for part, t, gone in (("", np.r_[np.zeros(E.gone), E.run], E.gone), (" start", E.start, 0)):
        g = D.rng(name + "/g" + part); k = len(t); i = np.clip((t * D.CR).astype(int), 0, s.m - 1)
        if k == gone:
            continue
        f = np.broadcast_to(f0, (s.m,))[i] * np.exp(g.normal(0, spread, k))
        ta = q / (np.pi * f) if tau is None else np.full(k, tau) * np.exp(g.normal(0, 0.3, k))
        a = np.sqrt(4 * 10 ** (level[i] / 10) / (np.maximum(rate[i], 1e-3) * np.mean(ta[gone:]))) * D.pareto(g, k, alpha, top)
        L.append([x[gone:] for x in (t, a, f, ta, dirs(t, i, g), D.rng(name + "/ph" + part).uniform(0, 2 * np.pi, k))])
    if not L:
        return np.zeros((2, s.n), np.float32)
    t, a, f, ta, d, ph = (np.concatenate(x) for x in zip(*L)); return D.grains(s.n, t, a, f, ta, d, att=att, ph=ph, name=name)


def dB(x):
    return 20 * np.log10(np.maximum(x, 1e-5))


def level(w):
    """Loudness follows the work, a little less than proportionally in the hardest turns (dB)."""
    r = 20 * np.log10(np.maximum(w, 1e-4))
    return np.where(r < -9, r, -9 + 0.62 * (r + 9))


def work(s):
    """How hard the snow is worked: 1 = belly of a big turn on the open face. Skid counts far more than gliding."""
    w = s.press * (0.15 * s.v_long + 1.0 * s.v_lat) * (0.65 + 0.35 * np.clip(s.immersion / 0.28, 0, 1.4))
    return sm(w, 0.018) / 7.0


def tinted(bank, pts, octaves):
    """A spectrum (dB) that slides up and down with a control-rate curve: bands x samples."""
    f, d = zip(*pts); x = np.log(bank.fc)[:, None] - np.log(2.0) * np.asarray(octaves)[None]
    return np.interp(x.ravel(), np.log(f), d).reshape(x.shape)


def character(s):
    """No two turns sound alike: each has its own pitch, weight, depth and grain, and all of them drift while it lasts. The steps of the
    golden section keep neighbours far apart."""
    T = np.r_[s.t_ride, [a for a, _ in s.turns if s.t_ride + 0.3 < a < s.t_slash], s.t_slash + 0.3]; n = len(T) - 1; k = np.arange(n)
    i = np.clip(np.searchsorted(T, s.t, side="right") - 1, 0, n - 1); gold = lambda a: 2 * ((a + 0.618034 * k) % 1.0) - 1
    turn = lambda a, size: sm((size * gold(a))[i], 0.17); drift = lambda n_, lo, hi: D.fluct("turn/" + n_, lo, hi, 1.1, s.m)[0]
    return dict(tone=turn(0.13, 0.70) + 0.26 * drift("tone", 0.2, 1.6), amp=turn(0.55, 1.0) + 1.5 * drift("amp", 0.25, 1.8), low=turn(0.81, 2.5) + 1.0 * drift("low", 0.2, 1.5),
                grain=np.clip(turn(0.31, 0.35) + 0.65, 0.3, 1.0), air=turn(0.72, 0.45) + 0.30 * drift("air", 0.3, 2.5), open=0.16 * drift("open", 0.4, 3.0))


def density(s):
    """The snow is wavy and uneven: denser and lighter patches (dB), bound to the ground, so they come faster at speed. Common to all he hears of it."""
    warp = np.clip((s.way + 3.0) * 100.0, 0, None)
    return 2.6 * D.fluct("snow/patches", 0.05, 0.50, 1.1, s.m, rate=100.0, warp=warp)[0]


def thrown(s):
    """How much more (+) or less (-) snow flies in the picture than a turn this hard usually throws, in dB, slowly varying. A turn that throws
    little is a dark, gliding one; one that throws a lot hisses."""
    a = 10 * np.log10(sm(s.seen["near"].sum(0), 0.30) + 0.02); b = 10 * np.log10(sm(s.work, 0.30) + 0.02)
    b = np.interp(s.t - 0.20, s.t, b)       # the snow is seen a little after the edge has bitten
    ride = (s.t > s.t_ride + 0.9) & (s.t < s.t_slash - 0.1); k, c = np.polyfit(b[ride], a[ride], 1); q = np.where(ride, a - (k * b + c), 0.0)
    return D.soft(sm(q, 0.15), 3.5, 7.0)


def sources(s):
    """Snow contact points under each ski, front and back, in the head frame."""
    out = {}
    for e in "LR":
        M = s.rig["ski_" + e]; o = M[:, :3, 3]
        out[e, "f"] = s.rel(o + 0.62 * M[:, :3, 1]); out[e, "b"] = s.rel(o - 0.50 * M[:, :3, 1])
    return out


def powder(s, bank):
    """The rush of powder over the skis: dense, breathy, swelling with the pressure of the turn and sinking when the skis float up."""
    on = D.smooth(s.t_ride - 0.004, s.t_ride + 0.06, s.t); c = s.char; w = sm(s.work, 0.060); w = sm(D._follow(np.ascontiguousarray(w), 1 - np.exp(-1 / (0.16 * D.CR)), 1 - np.exp(-1 / (0.24 * D.CR))), 0.05) * on; go = D.smooth(s.t_ride + 0.9, s.t_ride + 1.9, s.t); rel = level(w) * (1.25 - 0.13 * go) - 0.4 * go; rel = rel * (1 - go) + go * (0.46 * (rel + 7.0) - 6.4); v = np.clip(s.v / 12.0, 0.05, 1.3)
    q = np.clip((level(w) + 17.0) / 17.0 + c["open"], 0, 1.15)[None]
    S = tinted(bank, RUSH, c["tone"]) * q + tinted(bank, DEEP, 0.5 * c["tone"]) * (1 - q)
    lo = (1 - D.smooth(130, 420, bank.fc))[:, None]; hi = D.smooth(900, 2600, bank.fc)[:, None]
    src = sources(s); out = np.zeros((2, s.n), np.float32); coh = np.interp(np.log(bank.fc), np.log([30, 200, 1000, 4000]), [0.97, 0.90, 0.72, 0.45])
    swell = D.lin(D.soft(c["amp"] + D.soft(s.dens + 2.8 * D.fluct("pow/breathe", 1.2, 9.0, 1.0, s.m)[0], 4.8, 9.0), 5.0, 9.0))      # chance alone never makes a turn bigger than its load
    S = S - 3.5 * (1 - D.smooth(110, 300, bank.fc))[:, None] + 1.6 * (0.30 + 1.15 * D.smooth(600, 2600, bank.fc))[:, None] * s.thrown[None]
    for e, side in (("L", -1.0), ("R", 1.0)):
        g = [D.crumble("pow/%s%d" % (e, j), r * v, d, size=1.05) for j, (r, d) in enumerate(((110, 0.044), (230, 0.026), (600, 0.013)))]
        own = D.lin(D.soft(2.7 * D.gusty(D.fluct("pow/own" + e, 1.5, 22.0, 0.8, s.m, rows=bank.nb, corr=0.88), 0.25), 6.0, 8.0))
        tex = (lo * g[0] + (1 - lo - hi) * g[1] + hi * g[2]) ** (0.52 * (0.35 + 0.85 * c["grain"][None])); tex = D.cap(tex, 2.1) * own
        p = 0.55 * src[e, "f"] + 0.45 * src[e, "b"]; r = np.linalg.norm(p, axis=1); dl, dr, lat = D.ears(p); gl, gr = D.shadow_bands(bank, lat)
        G = D.lin(-26.6 + rel + S) * np.sqrt(2 * (0.5 - 0.20 * s.turn * side)) * (1.75 / r) * 0.72 * tex * swell
        out += D.render(bank, s.n, G * gl, G * gr, "pow/n" + e, coh, (dl, dr))
    return D.tame(out)


def glide(s, bank):
    """Under everything else the skis run through snow all the time: a quiet, porous friction that knows only speed and surface, a little different left
    and right. It holds the turns together."""
    on = D.smooth(s.t_ride + 0.5, s.t_ride + 1.3, s.t) * (1 - D.smooth(s.t_slash, s.t_slash + 0.3, s.t)) * sm((s.contact > 0.5).astype(float), 0.03)
    src = sources(s); out = np.zeros((2, s.n), np.float32)
    S = tinted(bank, [(100, -30), (200, -15), (400, -5), (700, -0.5), (1200, 0), (2200, -1), (3500, -3), (6000, -9), (10000, -18), (16000, -30)], 0.5 * s.char["tone"])
    for j, e in enumerate("LR"):
        p = 0.5 * (src[e, "f"] + src[e, "b"]); dl, dr, lat = D.ears(p); gl, gr = D.shadow_bands(bank, lat); v = s.v / 12.0
        lvl = -45.5 + 24 * np.log10(np.clip(v, 0.05, 1.4)) + D.soft(0.6 * s.dens + 2.2 * D.fluct("glide/slow" + e, 0.3, 4.0, 0.9, s.m)[0], 4.0, 6.0) + 0.4 * s.thrown
        G = D.lin(lvl + S) * D.cap(D.crumble("glide/" + e, 90.0 + 190.0 * v * D.lin(0.8 * s.dens), 0.013, size=1.2), 3.0) * on
        out += D.render(bank, s.n, G * gl, G * gr, "glide/n" + e, 0.5, (dl, dr))
    return out


def bite(s, w):
    """No two turns begin alike: some bite at once, others gather their load slowly and let go late."""
    T = np.r_[s.t_ride, [a for a, _ in s.turns if s.t_ride + 0.3 < a < s.t_slash], s.t_slash + 0.3]; n = len(T) - 1
    i = np.clip(np.searchsorted(T, s.t, side="right") - 1, 0, n - 1)
    lazy = sm(((0.39 + 0.618034 * np.arange(n)) % 1.0)[i], 0.10); lag = lambda tau: 1 - np.exp(-1 / (tau * D.CR))
    return (1 - lazy) * w + lazy * D._follow(np.ascontiguousarray(w), lag(0.17), lag(0.10))


def grit(s):
    """The finest part of the same thing: single crystals tumbling along the skis, always there, a little nearer on the side where the snow flies."""
    on = D.smooth(s.t_ride + 0.1, s.t_ride + 0.5, s.t); w = sm(s.work, 0.05) * on; rel = level(w); src = sources(s); key = list(src)
    lean = np.clip(s.seen["near"][1] - s.seen["near"][0], -1, 1)

    def under(t, i, g):
        d = np.stack([src[k] for k in key])[g.integers(0, 4, len(t)), i]; d = d + g.normal(0, 0.45, d.shape); d[:, 0] += 1.1 * lean[i]
        return d
    q = np.clip((rel + 17.0) / 17.0 + s.char["open"], 0, 1.2)
    return cloud(s, "grit/fine", -32.5 + 0.62 * rel + s.char["amp"] + D.soft(s.dens, 3.0, 8.0) + 1.2 * s.thrown + dB(on), 180 + 900 * np.clip(w, 0, 1.5), 1500 * 1.6 ** q * 2 ** s.char["tone"], 0.62, 0.9, under, alpha=2.5, top=4)


def press(s, bank):
    """The load itself: the platform under the skis giving way, felt through the legs. It leans in and lets go; it never strikes."""
    on = D.smooth(s.t_ride + 0.45, s.t_ride + 0.9, s.t); k = 1.0
    for q, _ in s.landings[1:]:                                                   # a landing has its own weight
        k = k * (1 - D.smooth(q - 0.2, q - 0.1, s.t) * (1 - D.smooth(q + 0.45, q + 0.8, s.t)))
    p = np.clip(sm(s.press, 0.06) - 0.72, 0, 1.9) * np.clip(s.v / 12.0, 0, 1.2) * on * k * (1 - D.smooth(s.t_slash - 0.1, s.t_slash + 0.3, s.t))
    S = tinted(bank, [(25, -10), (40, -3), (63, 0), (100, -1), (160, -5), (250, -12), (400, -22), (800, -42)], 0.5 * s.char["tone"])
    tx = D.fluct("press/tx", 1.5, 14.0, 0.9, s.m, rows=bank.nb, corr=0.9)
    G = D.lin(-31.0 + 0.75 * dB(p / 1.2) + s.char["low"] + S) * np.exp(0.26 * tx - 0.07) * (p > 1e-4)
    return D.render(bank, s.n, G, G, "press/n", 0.94)


def scuffs(s, bank):
    """The snow is never the same for two metres: ripples, denser skins and loose pockets that the skis brush through, several a second. Each is a
    short, soft-edged breath of noise with a colour, a length and a side of its own; none of them is a knock."""
    on = D.smooth(s.t_ride + 0.7, s.t_ride + 1.2, s.t) * (1 - D.smooth(s.t_slash - 0.1, s.t_slash + 0.1, s.t)) * (s.contact > 0.9)
    g = D.rng("scuffs"); w = sm(s.work, 0.06)
    for q, _ in s.landings[1:]:
        on = on * (1 - D.smooth(q - 0.3, q - 0.2, s.t) * (1 - D.smooth(q + 0.5, q + 0.9, s.t)))
    t = D.poisson("scuffs/t", 4.2 * np.clip(s.v / 11.0, 0, 1.3) * np.clip(0.45 + 0.8 * w, 0, 1.2) * on); L = np.zeros((bank.nb, s.m))
    R = np.zeros((bank.nb, s.m)); side = np.clip(s.seen["near"][1] - s.seen["near"][0], -1, 1)
    for a in t:
        rise, fall, pk = g.uniform(0.035, 0.130), np.exp(g.uniform(np.log(0.045), np.log(0.22))), 1250.0 * np.exp(g.normal(0, 0.60))
        i, j = s.at(a), min(s.at(a) + int((rise + 6 * fall) * D.CR), s.m); u = np.arange(j - i) / D.CR
        e = np.where(u < rise, np.sin(0.5 * np.pi * np.clip(u / rise, 0, 1)) ** 2, np.exp(-np.clip(u - rise, 0, None) / fall))
        wide = g.uniform(1.6, 4.2); lift = np.clip(g.normal(0, 3.6), -8, 6.5)
        S = D.lin(-32.5 + 0.8 * level(np.maximum(w[i], 0.08)) + 1.0 * s.thrown[i] + lift - wide * np.abs(np.log2(bank.fc / pk)) ** 1.5) ** 2
        p = np.clip(0.45 * side[i] + g.normal(0, 0.45), -0.9, 0.9)
        L[:, i:j] += S[:, None] * e[None] ** 2 * (1 - p); R[:, i:j] += S[:, None] * e[None] ** 2 * (1 + p)
    return D.render(bank, s.n, np.sqrt(L), np.sqrt(R), "scuffs/n", np.interp(np.log(bank.fc), np.log([200, 1000, 4000]), [0.8, 0.5, 0.3]))


def lumps(s, bank):
    """Now and then a pillow of denser snow gives way: a soft 'fump' that is never the same twice."""
    on = D.smooth(s.t_ride + 1.0, s.t_ride + 1.4, s.t) * (1 - D.smooth(s.t_slash - 0.5, s.t_slash - 0.3, s.t)) * (s.contact > 0.9); g = D.rng("lumps")
    t = D.poisson("lumps/t", 1.1 * np.clip(s.v / 12.0, 0, 1.2) * np.clip(0.4 + s.work, 0, 1.2) * on); G = np.zeros((bank.nb, s.m)); last = -9.0
    lat = np.zeros(s.m)
    for a in t:
        if a - last < 0.55:
            continue
        last = a; u = s.t - a; rise, fall = 2.6 * g.uniform(0.022, 0.045), 1.5 * g.uniform(0.05, 0.13); pk = 210 * np.exp(g.normal(0, 0.42)); w = s.work[s.at(a)]
        e = np.where(u < 0, 0, np.where(u < rise, np.sin(0.5 * np.pi * np.clip(u / rise, 0, 1)) ** 2, np.exp(-np.clip(u - rise, 0, None) / fall)))
        S = -(0.8 + 0.4 * g.uniform(3.0, 5.5)) * np.abs(np.log2(bank.fc / pk)) ** 1.35
        G += (D.lin(-29.5 + 0.55 * level(np.maximum(w, 0.1)) + g.normal(0, 2.0) + S)[:, None] * e[None]) ** 2
        lat += e * np.sign(-s.turn[s.at(a)]) * g.uniform(0.0, 0.45)
    a, b = D.shadow_bands(bank, np.clip(lat, -0.6, 0.6)); G = np.sqrt(G) * np.exp(0.22 * D.fluct("lumps/tx", 6, 50, 0.7, s.m, rows=bank.nb, corr=0.9) - 0.05)
    return D.render(bank, s.n, G * a, G * b, "lumps/n", np.interp(np.log(bank.fc), np.log([80, 400, 2000]), [0.97, 0.85, 0.5]))


def packed(s, bank):
    """Before the drop: skis scraping over a cold, wind-packed crest, a dry rasp that is there from the first centimetre and thickens as he gains speed.
    Crust and softer spots are fixed in the ground; at the edge it is cut off."""
    q = s.takeoffs[0]; on = 1 - D.smooth(q - 0.050, q + 0.035, s.t); v = sm(s.rub, 0.04) * on
    rel = 15 * np.log10(np.maximum(v / 2.8, 1e-4)); rel = np.where(rel > 0, D.soft(rel, 5.0, 5.0), rel)
    S = tinted(bank, [(50, -22), (100, -12), (180, -8), (350, -6), (700, -3.5), (1400, -0.5), (2500, 0), (4000, -2.5), (6000, -7), (9000, -13.5), (13000, -22), (20000, -36)], np.clip(0.30 * np.log2(np.maximum(v, 0.3) / 3.0), -0.7, 0.25))
    src = sources(s); out = np.zeros((2, s.n), np.float32); way = np.abs(s.way - s.way[0] + 2.0) * 200.0
    for j, e in enumerate("LR"):
        p = 0.5 * (src[e, "f"] + src[e, "b"]); dl, dr, lat = D.ears(p); gl, gr = D.shadow_bands(bank, np.clip(lat + (-0.15, 0.15)[j], -1, 1))
        tex = D.fluct("pack/tex" + e, 0.4, 9.0, 1.0, s.m, rate=200.0, rows=bank.nb, corr=0.85, warp=way + 9.0 * j)
        hard = D.lin(D.soft(2.2 * D.fluct("pack/hard" + e, 0.3, 2.5, 0.8, s.m, rate=200.0, warp=way)[0], 3.0, 5.0))
        fine, coarse = D.crumble("pack/cr" + e, 200 + 260 * v, 0.009, size=1.0), D.crumble("pack/lump" + e, 60 + 60 * v, 0.030, size=0.7)       # scratches and slabs, no two as long
        G = D.lin(-38.5 + (0.0, -1.5)[j] + rel + S) * D.cap(np.exp(0.24 * tex - 0.06) * np.sqrt(0.6 * fine ** 2 + 0.4 * coarse ** 2), 2.6) * hard
        out += D.render(bank, s.n, G * gl, G * gr, "pack/" + e, 0.45, (dl, dr))
    key = list(src)

    def under(t, i, g):
        return np.stack([src[k] for k in key])[g.integers(0, 4, len(t)), i] + g.normal(0, 0.2, (len(t), 3))
    own = D.soft(4.5 * D.fluct("pack/own", 1.5, 9.0, 0.7, s.m)[0], 4.0, 9.0)            # the loose grains come in drifts of their own
    out += cloud(s, "pack/grit", -46.0 + rel + own, 60 + 1500 * v * D.lin(own), 1500.0, 0.65, 1.0, under, alpha=2.6, top=3.5, att=0.0004)
    # a few crumbs of the lip follow him down
    g = D.rng("pack/lip"); m = 90; tt = q + 0.03 + g.gamma(1.6, 0.07, m); d = np.stack([g.normal(0, 0.35, m), g.normal(-0.55, 0.2, m), -np.ones(m)], 1)
    return out + D.grains(s.n, tt, D.lin(-56.0) * D.pareto(g, m, 2.4, 5), 1700 * np.exp(g.normal(0, .5, m)), 0.0007, d, name="pack/lip")


def spray(s, bank):
    """The snow in the air: a soft, wide hiss on the side where it flies, as thick, as late and as long as the picture shows it."""
    N = s.seen["near"]; c = s.char; keep = np.ones(s.m)
    for (q, _), h in zip(s.landings, s.blow):                                         # landings and the stop bring their own; his own cloud moves along
        h = h ** 0.5; keep = keep * (1 - 0.85 * D.smooth(q - 0.05, q + 0.02, s.t) * (1 - D.smooth(q + 0.55 * h, q + 1.1 * h, s.t)))
    keep = keep * (1 - 0.8 * D.smooth(s.t_slash + 0.1, s.t_slash + 0.5, s.t)) * (s.t > s.t_ride); air = np.clip(s.speed / 11.0, 0.2, 1.35)
    out = np.zeros((2, s.n), np.float32)
    for j, side in enumerate((-1.0, 1.0)):
        n = np.clip(D._follow(np.ascontiguousarray(N[j]), 1.0, 1 - np.exp(-1 / (0.15 * D.CR))), 0, 2.2); thin = 1 / (1 + 3.5 * n)
        fall = np.clip(-s.d(n, 0.06) / 3.0, 0, 1)                   # thick sheets are dull, what hangs on afterwards is light
        tone = c["air"] - 0.38 + 0.55 * thin + 0.40 * fall; dens = D.crumble("spray/cr%d" % j, 420 + 800 * n, 0.015, size=0.85)
        slow = D.lin(D.soft(0.6 * s.dens + 2.4 * D.fluct("spray/slow%d" % j, 1.0, 8.0, 1.0, s.m)[0], 3.8, 8.0))
        tex = D.fluct("spray/tex%d" % j, 3.0, 40.0, 0.8, s.m, rows=bank.nb, corr=0.95)
        lvl = -34.5 + 11.0 * np.log10(np.maximum(n, 1e-4)) + 6 * np.log10(air) + 0.4 * c["amp"]
        G = D.lin(lvl + tinted(bank, AIRY, tone)) * slow * D.cap(np.exp(0.22 * tex - 0.05) * dens, 2.3) * keep; gl, gr = D.shadow_bands(bank, np.full(s.m, 0.72 * side))
        out += D.render(bank, s.n, G * gl, G * gr, "spray/n%d" % j, np.interp(np.log(bank.fc), np.log([200, 3000]), [0.6, 0.25]))
    return out


def patter(s):
    """Grains on trousers, jacket and hood when he runs through his own cloud, and in the face when it is deep."""
    keep = 1 - D.smooth(s.t_slash + 0.2, s.t_slash + 0.6, s.t); out = np.zeros((2, s.n), np.float32)
    for q, _ in s.landings:
        keep = keep * (1 - D.smooth(q - 0.05, q, s.t) * (1 - D.smooth(q + 0.6, q + 1.0, s.t)))
    for j, side in enumerate((-1.0, 1.0)):
        b = np.clip(s.seen["body"][j], 0, 2) * keep; h = np.clip(s.seen["head"][j], 0, 2) * keep
        legs = lambda t, i, g, side=side: np.stack([side * np.abs(g.normal(0.5, 0.4, len(t))), g.normal(0.4, 0.4, len(t)), g.normal(-0.8, 0.3, len(t))], 1)
        near = lambda t, i, g, side=side: np.stack([side * np.abs(g.normal(0.5, 0.5, len(t))), g.normal(0.6, 0.5, len(t)), g.normal(0.0, 0.4, len(t))], 1)
        out += cloud(s, "patter/legs%d" % j, -40.0 + 10 * np.log10(np.maximum(b, 1e-6)), 20 + 420 * b, 1050.0, 0.55, 1.3, legs, alpha=2.3, top=5, att=0.0003)
        out += cloud(s, "patter/hood%d" % j, -36.0 + 10 * np.log10(np.maximum(h, 1e-6)), 10 + 380 * h, 1900.0, 0.55, 1.5, near, alpha=2.2, top=5, att=0.0002)
    return out


def slash(s, bank):
    """The stop: both skis across the hill. Power = braking force x speed. A deep, soft tearing that sags as the speed runs out."""
    pw = sm(s.brake * s.speed, 0.06); top = pw.max() + 1e-9; r = pw / top; n = s.m; rel = 10 * np.log10(np.maximum(r, 1e-6)); v = s.speed / 8.0
    q = np.clip(0.20 + 0.80 * v, 0, 1)[None]; on = D.smooth(s.t_slash, s.t_slash + 0.35, s.t)
    A = tinted(bank, [(25, -15), (50, -9), (100, -5), (200, -2), (400, 0), (800, 0), (1600, -1), (3150, -2.5), (5000, -5), (8000, -9), (12500, -16), (20000, -29)], 0.45 * (np.clip(v, 0, 1.1) - 0.7))
    B = D.shape(bank, [(25, -11), (50, -6), (100, -3.5), (200, -0.5), (400, -1), (800, -4), (1600, -8), (3150, -13), (6300, -19), (12500, -30), (20000, -42)])[:, None]
    # the pressure comes and goes in pushes of every length that lean on each other: nothing in it may turn into a beat
    uneven = 0.5 * np.log(D.cap(D.crumble("slash/heave", np.full(n, 18.0), 0.30, size=0.5) * D.crumble("slash/push", np.full(n, 40.0), 0.085, size=0.6), 2.0) + 0.05); src = sources(s); out = np.zeros((2, s.n), np.float32)
    for e in "LR":
        p = 0.5 * (src[e, "f"] + src[e, "b"]); dl, dr, lat = D.ears(p); gl, gr = D.shadow_bands(bank, lat)
        tex = D.fluct("slash/tex" + e, 2.0, 30.0, 0.8, n, rows=bank.nb, corr=0.93)
        G = D.lin(-28.0 + 0.85 * rel + A * q + B * (1 - q)) * np.exp(uneven + 0.14 * tex - 0.02) * D.crumble("slash/cr" + e, np.full(n, 520.0), 0.026) * on
        out += D.render(bank, s.n, G * gl, G * gr, "slash/" + e, np.interp(np.log(bank.fc), np.log([50, 400, 3000]), [0.95, 0.75, 0.45]), (dl, dr))

    def under(t, i, g):
        k = g.integers(0, 4, len(t)); return np.stack(list(src.values()))[k, i] + g.normal(0, 0.5, (len(t), 3))
    x = rel + dB(on)
    out += cloud(s, "slash/fine", -28.5 + 0.9 * x, 300 + 8000 * r, 800 + 1500 * np.clip(v, 0, 1.1), 0.62, 1.2, under, alpha=2.6, top=4)
    # the wall of snow thrown ahead and downhill: airy, wide, sifting down for a second or two
    thrown = np.convolve(pw / top, np.exp(-np.arange(int(3.4 * D.CR)) / D.CR / 0.78), mode="full")[:n] / D.CR / 0.62
    down = s.rel(s.feet + np.array([0.0, 4.0, 0.8])); dl, dr, lat = D.ears(down); gl, gr = D.shadow_bands(bank, lat)
    late = D.smooth(s.t_slash + 0.7, s.t_stop + 1.2, s.t); H = tinted(bank, AIRY, -0.45 + 0.75 * late)
    tx = D.fluct("slash/air", 1.0, 16.0, 0.9, n, rows=bank.nb, corr=0.95)
    G = D.lin(-35.5 + 0.9 * dB(thrown) + H) * np.exp(0.30 * tx - 0.09) * D.crumble("slash/aircr", np.full(n, 700.0), 0.016) * on
    air = D.render(bank, s.n, G * gl, G * gr, "slash/plume", 0.30, (dl, dr))
    fall = np.convolve(pw / top, np.interp(np.arange(int(4.5 * D.CR)) / D.CR, [0, 0.35, 0.9, 1.7, 2.8, 4.5], [0, .25, 1, .62, .20, 0]), mode="full")[:n] / D.CR

    def ahead(t, i, g):
        a = g.uniform(-1.9, 1.9, len(t)); d = down[i] / np.linalg.norm(down[i], axis=1, keepdims=True)
        return np.stack([d[:, 0] + np.sin(a) * 0.9, d[:, 1] + 0.7 * np.cos(a), g.normal(-0.55, 0.35, len(t))], 1)
    v = s.t - (s.t_slash + 0.75); rate = 4.0 + 90.0 * np.exp(-np.clip(v, 0, None) / 0.50)
    last = np.zeros((2, s.n), np.float32)      # the finest snow lands last, grain by grain
    for e, c in enumerate("LR"):
        G = D.lin(-36.5 + 10 * np.log10(rate / 100.0) + (-3.5, 2.0)[e] * D.smooth(0.3, 2.0, v) + dB(D.smooth(0, 0.25, v) * (1 - D.smooth(2.3, 3.3, v))) + tinted(bank, AIRY, np.full(n, -0.55))) * D.cap(D.crumble("slash/last" + c, rate, 0.015, size=0.8), 2.8) * (v > 0)
        last[e] += D.render(bank, s.n, G, G, "slash/last" + c, 1.0)[0]
    return out, air + last + cloud(s, "slash/rain", -36.0 + 0.9 * dB(fall), 250 + 5000 * np.clip(fall, 0, 1), 1500.0, 0.62, 1.2, ahead, alpha=2.6, top=3.5, att=0.0004)


def check(s, bank):
    """He throws the skis across his way between the trees: a short tearing, wide and dry, that rises within a tenth of a second and sags with the speed it takes.
    Power = braking force x speed, on the scale of the last stop."""
    pw = sm(s.check * s.speed, 0.030); pw = sm(D._follow(np.ascontiguousarray(pw), 1 - np.exp(-1 / (0.15 * D.CR)), 1 - np.exp(-1 / (0.15 * D.CR))), 0.05) * s.contact; r = pw / 95.0; n = s.m; rel = 10 * np.log10(np.maximum(r, 1e-6)); v = s.speed / 11.0
    S = tinted(bank, [(25, -19), (50, -14), (100, -9.5), (200, -6.5), (400, -5), (800, -5), (1600, -5.5), (3150, -6.5), (5000, -8.5), (8000, -12), (12500, -18.5), (20000, -31)], 0.35 * (np.clip(v, 0, 1.3) - 1.0))
    src = sources(s); out = np.zeros((2, s.n), np.float32); push = D.cap(D.crumble("check/push", np.full(n, 26.0), 0.075, size=0.6), 2.0)
    for e in "LR":
        p = 0.5 * (src[e, "f"] + src[e, "b"]); dl, dr, lat = D.ears(p); gl, gr = D.shadow_bands(bank, lat); tex = D.fluct("check/tex" + e, 2.0, 30.0, 0.8, n, rows=bank.nb, corr=0.92)
        G = D.lin(-25.0 + 0.85 * rel + S) * np.exp(0.18 * tex - 0.03) * push * D.crumble("check/cr" + e, np.full(n, 520.0), 0.022) * (r > 1e-4)
        out += D.render(bank, s.n, G * gl, G * gr, "check/" + e, np.interp(np.log(bank.fc), np.log([50, 400, 3000]), [0.95, 0.7, 0.4]), (dl, dr))
    return out


def caught(s, bank):
    """One ski digs in and is held: dense snow packs against it with a dull shove, tears, and lets go. Not a crack: something heavy that gives late."""
    out = np.zeros((2, s.n), np.float32); a, b = D.shadow_bands(bank, np.full(s.m, 0.25))
    for j, (t, _, held) in enumerate(s.knocks):
        if not held:
            continue
        low = s.pulse(t - 0.060, 0.085, 0.100) + 0.45 * s.pulse(t + 0.105, 0.060, 0.080); mid = s.pulse(t - 0.045, 0.105, 0.090); top = s.pulse(t + 0.020, 0.095, 0.130); o = np.log2(bank.fc)[:, None]
        G = np.sqrt((D.lin(-28.0 + dB(low) - 2.6 * np.abs(o - np.log2(125.0)) ** 1.4) * np.exp(0.12 * D.fluct("caught/low", 5, 30, 0.7, s.m, rows=bank.nb, corr=0.9))) ** 2
                    + (D.lin(-23.0 + dB(mid) - 1.7 * np.abs(o - np.log2(620.0)) ** 1.4) * D.cap(D.crumble("caught/hold", np.full(s.m, 60.0), 0.030, size=0.8), 2.2)) ** 2
                    + (D.lin(-27.5 + dB(top) - 1.4 * np.abs(o - np.log2(1900.0)) ** 1.4) * D.cap(D.crumble("caught/tear", np.full(s.m, 420.0), 0.014, size=1.0), 2.4)) ** 2)
        out += D.render(bank, s.n, G * a, G * b, "caught/n%d" % j, np.interp(np.log(bank.fc), np.log([100, 600, 2500]), [0.96, 0.7, 0.35]))
    return out


def layers(s, bank):
    s.seen = seen.load(s); s.char = character(s); s.dens = density(s)
    s.work = bite(s, work(s)) * (1 - D.smooth(s.t_slash + 0.10, s.t_slash + 0.45, s.t))          # the slash has its own sound; the turning skis hand over to it
    s.thrown = thrown(s); sl, plume = slash(s, bank)
    return (dict(packed=packed(s, bank), powder=powder(s, bank), glide=glide(s, bank), grit=grit(s), scuffs=scuffs(s, bank), press=press(s, bank), lumps=lumps(s, bank), check=check(s, bank), caught=caught(s, bank), slash=sl),
            dict(spray=spray(s, bank), patter=patter(s), plume=plume))
