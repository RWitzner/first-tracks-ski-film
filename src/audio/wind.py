"""Wind: the breeze over the ridge, the air rushing past the microphones at speed, a fluttering jacket."""
import numpy as np
from audio import dsp as D
from audio import seen
from audio.scene import sm


def field(s):
    """Air velocity relative to the head: ambient wind (strong on the ridge, sheltered below it, a breath of air at the end)
    minus the skier's own motion. Returns speed, direction the wind comes from in the head frame, ambient speed."""
    n = s.m; y = s.E[:, 1]
    s.lip = float(np.interp(s.takeoffs[0], s.t, y))
    lee = 1 - D.smooth(s.lip - 0.3, s.lip + 5.5, y)                    # the cornice faces away from the wind
    slow = D.fluct("gust/slow79", 0.05, 0.6, 1.3, n)[0]                # this seed: a lull first, then the strongest gust, just before he lets go
    early = float(s.t[np.argmax(slow[:4 * D.CR])]) - (s.t_go - 0.65); slow = np.interp(s.t + early * (1 - D.smooth(s.takeoffs[0], s.turns[0][0], s.t)), s.t, slow)
    fast = D.fluct("gust/fast", 0.6, 8.0, 1.67, n)[0]
    calm = D.smooth(s.t_stop - 1.0, s.t_stop + 2.0, s.t)
    base = 5.6 * lee + 0.6 * (1 - lee) + 0.7 * calm
    amb = np.clip(base * (1 + 0.33 * slow + 0.13 * fast), 0.05, None)
    dirn = np.radians(28.0 + 11.0 * D.fluct("gust/dir", 0.05, 1.5, 1.6, n)[0])      # blows from behind left
    W = amb[:, None] * np.stack([np.sin(dirn), np.cos(dirn), -0.25 * lee], 1)
    U = W - s.Vh
    h = np.einsum("nji,nj->ni", s.R, U); v = np.linalg.norm(h, axis=1)
    return v, sm(-h / np.maximum(v, 0.3)[:, None], 0.03), amb


def ear_gain(c):
    """dB for the wind noise in an ear; c = 1: blowing straight into it, 0: along the head, -1: the ear lies in the lee.
    Loudest when the flow brushes past, quieter at the stagnation point."""
    return -7.0 * np.clip(c + 0.1, 0, None) ** 1.5 - 3.5 * np.clip(-c - 0.35, 0, None) ** 1.3


def under(s):
    """1 while he is down in the hole he made and the snow lies over the microphones: no air moves there."""
    q = s.t - s.landings[0][0]; return D.smooth(0.0, 0.07, q) * (1 - D.smooth(0.47, 0.86, q))


def eases(s, side):
    """Falling, the wind does not grow in one line: twice it lets go for a moment (dB), not quite at the same time in both ears."""
    q = s.t - s.takeoffs[0]; return sum(a * np.exp(-0.5 * ((q - t - 0.010 * side) / w) ** 2) for t, w, a in ((0.61, 0.026, 3.2), (0.87, 0.034, 3.0)))


def buffets(s, bank, air):
    """Falling free, eddies shed by helmet and shoulders hit the microphones one after another, 30 to 150 ms long, low and blunt, now this ear, now that
    one: they only roughen the rush, none of them stands out."""
    v = air[0]; t, end = s.takeoffs[0] + 0.13, s.landings[0][0] - 0.05; g = D.rng("buffets10"); P = np.zeros((2, bank.nb, s.m)); o = np.log2(bank.fc)[:, None]
    while True:
        t += g.gamma(3.0, 0.052 / 3); d = np.exp(g.uniform(np.log(0.030), np.log(0.150))); pk = np.exp(g.uniform(np.log(55), np.log(200)))
        lv = -36.0 + g.normal(0, 2.6); rise, pan, lag = g.uniform(0.15, 0.40), g.uniform(-1, 1), g.uniform(-0.012, 0.012)
        if t > end:
            break
        S = lv + 22.0 * np.log10(v[s.at(t)] / 13.0) - np.where(o < np.log2(pk), 3.0, 5.5) * np.abs(o - np.log2(pk))
        for c, side in enumerate((-1.0, 1.0)):
            k = np.clip((s.t - t - max(side * lag, 0)) / d, 0, 1); e = np.where(k < rise, np.sin(0.5 * np.pi * k / rise), np.cos(0.5 * np.pi * (k - rise) / (1 - rise))) ** 2
            P[c] += (D.lin(S - 9.0 * max(-side * pan, 0)) * e) ** 2
    return D.render(bank, s.n, np.sqrt(P[0]), np.sqrt(P[1]), "buffets/n", np.interp(np.log(bank.fc), np.log([40, 200, 900]), [0.5, 0.2, 0.0]))


def ears(s, bank, air):
    """Turbulence at the two ears. Pressure ~ speed^2, corner frequency ~ speed, so the highs grow faster than the lows."""
    v, frm, _ = air; n = s.m
    out = []
    com = D.fluct("ear/com", 0.25, 3.0, 1.4, n)[0]
    f = bank.fc[:, None]; up = sm(s.air, 0.09); crest = 1 - D.smooth(s.takeoffs[0] - 0.1, s.takeoffs[0] + 0.2, s.t)
    hole = under(s); long = D.smooth(0.55, 0.80, s.t - s.takeoffs[0]) * (1 - D.smooth(0.0, 0.1, s.t - s.landings[0][0]))       # falling far, no single gust stands out
    near = seen.load(s)["near"]; run = D.smooth(s.t_ride + 0.9, s.t_ride + 1.9, s.t)
    q = s.t - s.landings[0][0]; out_of_it = D.smooth(0.60, 0.82, q) * (1 - D.smooth(1.2, 1.7, q))          # and when the snow lets go of him the speed is back at once
    # a head that is thrown round meets the air in a new way: for a tenth of a second or two it tears at the microphones, most on the side that comes forward
    tear = run * np.clip((D._follow(np.ascontiguousarray(sm(s.toss, 0.02)), 1 - np.exp(-1 / (0.030 * D.CR)), 1 - np.exp(-1 / (0.140 * D.CR))) - 48.0) / 55.0, 0, 1.4) * np.clip(v / 9.0, 0, 1.3); lean = np.tanh(s.d(s.gaze_yaw, 0.04) / 0.8)
    for e, side in (("l", -1.0), ("r", 1.0)):
        c = frm[:, 0] * side
        own = D.fluct("ear/own" + e, 0.8, 9.0, 1.1, n)[0]
        buf = D.fluct("ear/buf" + e, 2.0, 45.0, 1.15, n, rows=bank.nb, corr=0.80)
        u = np.clip(v * (1 + (0.11 * com + 0.20 * D.gusty(own, 0.08)) * (1 - 0.25 * long)), 0.05, None)
        x = f / (150.0 * (u / 12.0))
        T = -37.2 + np.where(u < 14.0, 39.0, 43.0) * np.log10(np.maximum(u, 0.3) / 14.0) + ear_gain(c) - 9.0 * (1 - D.smooth(5.0, 9.0, v)) - 2.0 * crest
        T = T + 9.0 * up * (1 - 0.6 * D.smooth(8.5, 12.0, v)) - 14.0 * hole + 5.0 * out_of_it + 1.0 * long * D.smooth(0.70, 1.05, s.t - s.takeoffs[0]) - eases(s, side)      # in the air nothing covers the rush any more
        S = -2.35 * 3 * np.log2(np.maximum(x, 1.0)) * (1 - 0.10 * D.smooth(1.0, 30.0, x)) - 5.0 * np.clip(np.log2(42.0 / f), 0, None)
        S = S - (2.5 + 2.0 * D.smooth(9.5, 11.5, v)) * D.smooth(38, 65, f) * (1 - D.smooth(170, 300, f)) + 2.2 * c * D.smooth(500, 3000, f) - 7.0 * (1 - D.smooth(1.5, 6.0, np.linalg.norm(s.Vh, axis=1))) * (1 - D.smooth(70, 220, f))        # standing still, a gust does not rumble
        S = S + long * (2.0 * D.smooth(250, 450, f) * (1 - D.smooth(1600, 3000, f)) - 3.0 * (1 - D.smooth(70, 130, f)))      # falling is more air than thunder
        veil = run * (1 - np.exp(-near[int(side > 0)] / 0.8)) * np.clip(1 + 0.55 * D.fluct("ear/veil" + e, 0.8, 6.0, 1.0, n)[0], 0, 1.8)      # snow in the air on that side keeps the wind from the microphone, in rags
        T = T + 5.5 * tear * (0.55 + 0.45 * (1 + side * lean)); S = S - 2.5 * tear * D.smooth(500, 3000, f)
        T = T - 2.2 * veil; S = S - 4.5 * veil * D.smooth(600, 4000, f)
        sig = (0.42 + 0.08 * D.smooth(80, 1200, f)) * (1 - 0.45 * crest)              # a calm breeze does not crackle
        out.append(D.lin(T + S) * D.cap(np.exp(1.06 * sig * D.gusty(buf, 0.40) - 1.20 * sig ** 2), 2.5 - 0.5 * long))
    coh = np.interp(np.log(bank.fc), np.log([25, 60, 200, 1000]), [0.55, 0.45, 0.12, 0.0])
    return D.render(bank, s.n, out[0], out[1], "ear", coh)


def ridge(s, bank, air):
    """The open ridge: a wide, breathing hush of wind over the crest."""
    _, frm, amb = air; n = s.m; y = s.E[:, 1]
    near = 1 - D.smooth(s.lip, s.lip + 11.0, y)
    lag = lambda a, d: np.interp(s.t - d, s.t, a)
    f = bank.fc[:, None]; gl = []
    for e, side, d in (("l", -1.0, 0.0), ("r", 1.0, 0.22)):
        a = lag(sm(amb, 0.12), d); w = D.fluct("ridge/" + e, 0.3, 7.0, 1.4, n, rows=bank.nb, corr=0.86)
        # spectral peak climbs with the gust: 330 Hz in a lull, 800 Hz in a gust
        pk = 330.0 * (np.maximum(a, 0.5) / 4.0) ** 1.1
        S = -3.3 * np.abs(np.log2(f / pk)) ** 1.45 * np.where(f > pk, 1.0, 0.75)
        T = -51.5 + 44.0 * np.log10(np.maximum(a, 0.3) / 5.5) + 2.0 * side * frm[:, 0]
        gl.append(D.lin(T + S) * np.exp(0.32 * w - 0.102) * near)
    coh = np.interp(np.log(bank.fc), np.log([25, 150, 500, 1500]), [0.8, 0.5, 0.15, 0.03])
    return D.render(bank, s.n, gl[0], gl[1], "ridge", coh)


def drift(s, bank, air):
    """Loose snow running over the crest when the wind takes hold: a thin veil that comes up from the left, crosses the skis and is gone to the right."""
    _, _, amb = air; near = 1 - D.smooth(s.lip - 0.5, s.lip + 2.0, s.E[:, 1]); a = sm(amb, 0.10); gl = []; gust = np.log10(np.maximum(a, 0.5) / a[:s.at(s.t_go)].max())
    S = D.shape(bank, [(600, -40), (1200, -18), (2200, -6), (3500, 0), (5000, -1), (7500, -6), (11000, -15), (20000, -36)])[:, None]
    for e, d in (("l", 0.05), ("r", 0.45)):
        q = np.interp(s.t - d, s.t, gust); w = D.soft(3.0 * D.fluct("drift/" + e, 0.6, 9.0, 1.0, s.m)[0], 4.0, 9.0)
        gl.append(D.lin(-50.0 + 110.0 * q + w + S) * D.cap(D.crumble("drift/cr" + e, np.full(s.m, 420.0), 0.012, size=1.1), 2.6) * near)
    return D.render(bank, s.n, gl[0], gl[1], "drift/n", 0.12)


def flutter(s, bank, air):
    """Loose jacket fabric and the hood flapping in the slipstream: a soft, irregular 'frrr' that comes and goes, harder with speed."""
    v, _, _ = air; out = np.zeros((2, s.n), np.float32)
    S = D.shape(bank, [(50, -14), (100, -5), (200, 0), (500, -1), (1000, -4), (2000, -7), (4000, -12), (8000, -22), (16000, -40)])[:, None]
    fall = D.smooth(0.10, 0.75, s.t - s.takeoffs[0]) * (1 - D.smooth(0.0, 0.10, s.t - s.landings[0][0]))        # falling, everything loose flaps
    for e, side in (("l", -1.0), ("r", 1.0)):
        sp = v * (1 + 0.16 * D.fluct("flap/u" + e, 0.3, 5.0, 1.3, s.m)[0]); catch = np.maximum(D.smooth(-0.6, 1.4, D.fluct("flap/on" + e, 0.25, 2.0, 1.0, s.m)[0]), 0.8 * fall)
        lvl = -40.0 + 45.0 * np.log10(np.maximum(sp, 1) / 13.0) + 20 * np.log10(np.maximum(catch, 1e-3)) - 2.0 * fall - 14.0 * under(s); gl, gr = D.shadow_bands(bank, np.full(s.m, 0.8 * side))
        c = D.crumble("flap/" + e, 6.0 + 1.5 * sp, 0.050, size=0.8, rise=0.25); G = D.lin(lvl + S) * np.where(fall > 0, D.cap(c, 1.8), c) * (sp > 3)
        out += D.render(bank, s.n, G * gl, G * gr, "flap/n" + e, 0.5)
    return out


def layers(s, bank):
    air = field(s); s.air_v, s.air_from, s.amb = air
    return dict(ears=ears(s, bank, air), buffets=buffets(s, bank, air), ridge=ridge(s, bank, air), drift=drift(s, bank, air), flutter=flutter(s, bank, air))
