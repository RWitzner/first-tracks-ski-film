"""One-off moments: landings, snow over the microphone, the loaded branch at the shoulder, snow sifting out of a tree, pole plants."""
import os
import sys
import numpy as np
from audio import dsp as D, seen
from audio.scene import sm
from audio.snow import AIRY, cloud, dB, tinted


def everywhere(t, i, g):
    return g.normal([0, 0.5, 0.1], [0.9, 0.5, 0.7], (len(t), 3))


def hump(bank, peak, slope, power=1.5):
    """A spectrum (dB) falling away on both sides of `peak` (Hz, number or curve)."""
    return -slope * np.abs(np.log2(bank.fc[:, None] / np.asarray(peak))) ** power


def pulse(u, rise, fall):
    """Smooth rise that ends at `rise`, then an exponential decay; u: seconds since its start."""
    return np.where(u < 0, 0, np.where(u < rise, np.sin(0.5 * np.pi * np.clip(u / rise, 0, 1)) ** 2, np.exp(-np.clip(u - rise, 0, None) / fall)))


def lay(out, t0, dur, paint):
    """A short event, rendered with a small noise bank of its own and laid into the film at t0. paint(bank, u, n) -> (2, n)."""
    n = int(dur * D.SR); y = paint(D.Bank(n), np.arange(n // D.STEP + 2) / D.CR, n); a = int(t0 * D.SR); b = max(0, -a); m = min(n, out.shape[1] - a)
    out[:, a + b:a + m] += y[:, b:m]


def crumbs(bank, u, n, name, rate, dur, f0, lv, per):
    """Crumbs of snow landing on something close by, `rate` a second: tiny crunches of plain noise, no pitch, one here, one there."""
    out = np.zeros((2, n), np.float32); rate = np.maximum(rate, 0.01)
    for j, e in enumerate("LR"):
        G = D.lin(lv + 10 * np.log10(rate / per) + 2.0 * np.sin(2.4 * u / 0.31 + 3.1 * j) + hump(bank, f0, 2.0) - 14.0 * D.smooth(3500, 11000, bank.fc)[:, None]) * D.cap(D.crumble(name + e, rate, dur, size=1.0), 2.8) * (rate > 0.5)
        y = D.render(bank, n, G, G, name + "/n" + e, 1.0)[0]; out[j] += y; out[1 - j] += 0.3 * y
    return out


def landing(s, bank, t0, k, name):
    """Falling into bottomless snow: no blow, a sinking that takes its time. The skis cut the loose top, a short breath of air; then the snow under them
    packs and pushes back, darker and denser the deeper he gets, until they stop (load x sink rate from the telemetry); under it the weight, low and
    round; and when he is down, what he has pushed aside comes up past the body and closes over hood and shoulders. Each has a curve of its own, so
    that it never becomes one bang with a tail. The harder he comes down, the bigger, lower and longer it is (s.blow, 1 = the drop it was made for)."""
    r = s.blow[k]; long = r ** 0.35; n = s.n; u = s.t - t0; first = k == 0; w = (1.0 if first else 0.70) * r ** 0.5; out = np.zeros((2, n), np.float32); on = u > -0.02
    grain = lambda e, rate, dur, size, top: D.cap(D.crumble(name + e, np.full(s.m, rate), dur, size=size), top); after = lambda a, fall: np.exp(-np.clip(u - a, 0, None) / fall)
    give = np.clip(s.d(s.depth, 0.012), 0, None) * np.clip(s.load, 0, 6) * on * (u < 0.9); give = np.sqrt(sm(give, 0.020)); give = give / give.max()
    deep = np.maximum.accumulate(np.where((u > 0) & (u < 0.5), s.depth, 0)); deep = sm(deep / deep.max(), 0.01)
    # the body coming to rest: a round swing that sinks in pitch, felt more than heard
    x = np.arange(int(0.60 * long * D.SR)) / D.SR; q = x / long; f = ((50.0 + 46.0 * np.exp(-q / 0.080)) if first else (57.0 + 50.0 * np.exp(-q / 0.055))) / long ** 0.5
    up = 0.100 if first else 0.065; y = D.smooth(0, up, q) * np.exp(-np.clip(q - up, 0, None) / (0.048 if first else 0.055)); ph = 2 * np.pi * np.cumsum(f) / D.SR; j = int((t0 + 0.004) * D.SR)
    y = (0.138 if first else 0.052) * r ** 0.5 * (y * np.sin(ph) + 0.40 * y ** 1.5 * np.sin(2 * ph + 0.6)) * (1 - D.smooth(0.34, 0.58, q)); m = min(len(x), n - j); out[:, j:j + m] += y[:m].astype(np.float32)
    # the same weight in the snow: a wide, soft push
    S = D.shape(bank, [(25, -15), (40, -8), (60, -4), (90, -1.5), (140, -1), (220, -3), (400, -9), (800, -22), (1600, -48)])[:, None]
    tx = D.fluct(name + "/w", 4, 25, 0.8, s.m, rows=bank.nb, corr=0.9); e = D.smooth(0, 0.085 * long, u) * np.maximum(give, 0.22 * after(0.11 * long, 0.10 * long))
    G = D.lin((-28.0 if first else -31.0) + dB(e * w) + S) * np.exp(0.16 * tx - 0.03) * on
    # the loose top gives way at once
    G1 = D.lin((-40.5 if first else -39.5) + dB(s.pulse(t0 - 0.004, 0.018, 0.060) * w) + hump(bank, 1500 if first else 1900, 1.6))
    # packing: it gives, holds, gives again, and the holding grows
    e = D.smooth(-0.01, 0.100 * long, u) * np.maximum(give ** 0.6 * (0.50 + 0.50 * deep), (0.75 if first else 0.62) * after(0.16 * long, (0.120 if first else 0.115) * long)) * on; pk = (640.0 * 0.40 ** deep if first else 860.0 * 0.45 ** deep) / long ** 0.5
    tx = D.fluct(name + "/c", 5, 45, 0.7, s.m, rows=bank.nb, corr=0.92)
    soft = -5.5 * first * (D.smooth(380, 750, bank.fc) * (1 - D.smooth(3500, 6500, bank.fc)))[:, None]          # so deep, nothing answers hard
    G2 = D.lin((-24.5 if first else -27.0) + dB(e * w) + hump(bank, pk, 1.8, 1.4) + soft) * np.exp(0.26 * tx - 0.07) * D.cap(grain("/hold", 30.0, 0.052, 0.75, 2.0) ** (0.8 * deep) * grain("/ccr", 330.0, 0.020, 0.95, 2.6) ** 0.8, 2.3)
    # and down there it closes over him: grows until he is under, as thick as it is seen, now more from this side, now from that
    a = (0.215 if first else 0.150) * long; near = sm(seen.load(s)["near"].sum(0), 0.03) * (u > 0) * (1 - D.smooth(0.9, 1.3, u)); near = np.clip(near / near.max(), 0, 1) ** 0.6
    b = D.smooth(0.02, a, u) ** (1.7 if first else 1.3) * np.maximum(after(a, 0.20 * long), 0.75 * near); pk = (1050 if first else 1500) + (900 if first else 1100) * (1 - D.smooth(0.0, 0.8 * a, u)) + 500 * D.smooth(0.35, 0.9, u)
    tx = D.fluct(name + "/p", 3, 40, 0.8, s.m, rows=bank.nb, corr=0.92); top = -5.0 * D.smooth(2500, 9000, bank.fc)[:, None]
    G3 = [D.lin((-27.0 if first else -25.0) + dB(b * w ** 0.7) + hump(bank, pk, 1.55) + top + D.soft(2.6 * D.fluct(name + "/side" + c, 2.5, 14.0, 0.8, s.m)[0], 3.0, 6.0)) * np.exp(0.26 * tx - 0.07) * grain("/pcr" + c, 340.0, 0.015, 1.0, 2.6) for c in "lr"]
    coh = lambda lo, mid, hi: np.interp(np.log(bank.fc), np.log([90, 500, 3000]), [lo, mid, hi])
    out += D.render(bank, n, G, G, name + "/weight", 0.95) + D.render(bank, n, G1, G1, name + "/top", 0.6) + D.render(bank, n, G2, G2, name + "/crush", coh(0.96, 0.70, 0.30)) + D.render(bank, n, *G3, name + "/puff", coh(0.8, 0.35, 0.1))
    below = lambda t, i, g: np.stack([g.normal(0, 0.7, len(t)), g.normal(0.4, 0.5, len(t)), -np.ones(len(t))], 1); around = lambda t, i, g: g.normal([0, 0.4, -0.3 + 0.2 * k], [1.0, 0.5, 0.5], (len(t), 3))
    out += cloud(s, name + "/grain", -31.0 - 3.0 * first + dB(e * w), 60 + 3000 * np.clip(e, 0, 1.2), 520 + 500 * (1 - deep), 0.62, 1.2, below, alpha=2.6, top=4)
    return out + cloud(s, name + "/fly", -33.0 - 3.0 * first + dB(b * w ** 0.7), 40 + 1300 * np.clip(b, 0, 1.2), 2300.0, 0.55, 1.1, around, alpha=2.4, top=4, att=0.0002)


def shed(s, bank, t0):
    """The snow that buried him tears open: eight lumps slide off hood and lens, each short, each with its own size and place."""
    g = D.rng("shed"); G = np.zeros((2, bank.nb, s.m)); u = s.t - t0
    for t in 0.485 + np.sort(g.uniform(0, 1, 8)) * 0.42:
        d = np.exp(g.uniform(np.log(0.018), np.log(0.065))); k = np.clip((u - t) / d, 0, 1); pan = g.uniform(-0.35, 0.35); pk = np.exp(g.uniform(np.log(550), np.log(3200)))
        e = np.sin(np.pi * k ** 0.6) ** 2 * D.cap(D.crumble("shed/%.3f" % t, np.full(s.m, 420.0), 0.009, size=1.0), 2.4); S = D.lin(-41.0 + 5.0 * (t < 0.62) + g.normal(0, 2.2) + hump(bank, pk, 2.0) - 16.0 * D.smooth(2600, 8000, bank.fc)[:, None])
        for c, p in enumerate((1 - pan, 1 + pan)):
            G[c] += (S * e * p) ** 2
    return D.render(bank, s.n, np.sqrt(G[0]), np.sqrt(G[1]), "shed/n", 0.25)


def cover(s):
    """How much snow lies over the microphone (1 = buried, more = deeper): it closes within a few hundredths after a landing and in the cloud of the
    stop, and opens unevenly as the lumps fall off - some of it stays stuck for a while."""
    m = np.zeros(s.m); wob = D.fluct("cover", 1.2, 5.0, 1.0, s.m)[0]; (a, _), (b, _) = s.landings[:2]
    # when it closes, how fast, how deep he is; then the lumps that go: (when, how long it takes, how much)
    for t0, shut, deep, steps in ((a + 0.150, 0.090, 1.30, ((0.33, 0.08, 0.35), (0.46, 0.12, 0.30), (0.62, 0.26, 0.35))), (b + 0.150, 0.060, 1.15, ((0.28, 0.10, 0.35), (0.46, 0.16, 0.30), (0.66, 0.24, 0.35))),
                                  (s.t_slash + 0.78, 0.16, 1.0, ((0.42, 0.24, 0.45), (0.80, 0.34, 0.27)))):
        u = s.t - t0; e = 0.0
        for q, w, part in steps:
            e = e + part * (1 - D.smooth(q, q + w, u))
        m = np.maximum(m, deep * np.clip(D.smooth(0, shut, u) * e * (1 + 0.22 * wob * D.smooth(shut, 0.3, u)), 0, 1))
    for q in s.ev.get("branch_dumps", []):
        if q["t"] < s.t_stop and "curtain" not in q.get("note", ""):
            u = s.t - q["t"] - 0.05; m = np.maximum(m, 0.40 * D.smooth(0, 0.08, u) * (1 - D.smooth(0.12, 0.40, u)))
    u = s.t - a; s.packed_in = D.smooth(0.10, 0.17, u) * (1 - D.smooth(0.44, 0.53, u)) * np.clip(0.80 + 0.17 * D.fluct("packed in", 2.5, 10.0, 0.8, s.m)[0], 0.60, 1.0)
    return sm(m, 0.008)


def squeeze(s, bank):
    """Snow packing itself round the helmet: right at the microphone it is pressed together, sticks and gives, a handful of dull crunches that grow
    fewer and weaker until it lies still."""
    G = np.zeros((2, bank.nb, s.m)); rough = [D.crumble("squeeze/r%d" % j, np.full(s.m, 115.0), 0.011, size=0.9) for j in range(3)]
    for k, ((t0, _), h) in enumerate(zip(s.landings, s.blow)):
        g = D.rng("squeeze%d" % k); q = t0 + 0.085 * h ** 0.35
        for j in range(8 if k == 0 else 4):
            q += g.uniform(0.035, 0.075) * (1 + 0.16 * j); lv = -32.0 - (1.2 - 0.6 * (k == 0)) * j + g.normal(0, 1.3); pk = np.exp(g.uniform(np.log(280), np.log(950))); pan = g.uniform(-0.55, 0.55)
            e = D.cap(rough[j % 3], 2.2) * s.pulse(q, g.uniform(0.018, 0.045), g.uniform(0.028, 0.060) * (1 + 0.1 * j)); S = D.lin(lv + hump(bank, pk, 3.2, 1.4) - 16.0 * D.smooth(1000, 3000, bank.fc)[:, None])
            for c, p in enumerate((1 - pan, 1 + pan)):
                G[c] += (S * e) ** 2 * p
    G = np.sqrt(G); return D.render(bank, s.n, G[0], G[1], "squeeze/n", 0.6)


def buried(s, bank):
    """What the microphone hears from inside the snow: the lump itself, pressing and grinding against the foam, and crumbs that let go one by
    one, here in the left microphone, there in the right."""
    m = s.cover; grind = D.fluct("buried/grind", 2.0, 14.0, 0.8, s.m, rows=2, corr=0.35); tx = D.fluct("buried/tx", 5.0, 50.0, 0.7, s.m, rows=bank.nb, corr=0.9)
    S = D.shape(bank, [(30, -16), (60, -7), (120, -2), (260, 0), (500, -1), (900, -4), (1800, -11), (4000, -25), (10000, -50)])[:, None]
    rest = sum(D.smooth(0.24 * h ** 0.5, 0.50 * h ** 0.5, s.t - q) * (s.t < q + 2) for (q, _), h in zip(s.landings, s.blow))
    less = -32.5 - 5.0 * (s.t < s.t_slash) - 6.0 * rest                                 # after a landing it soon lies still, in the stop it is ground in
    G = [D.lin(less + 1.1 * dB(m) + S + D.soft((2.6 - 1.1 * (s.t < s.t_slash)) * q, 3.5, 8.0)) * np.exp(0.16 * tx - 0.03) * D.crumble("buried/cr%d" % j, np.full(s.m, 260.0), 0.026, size=0.6) for j, q in enumerate(grind)]
    out = D.render(bank, s.n, G[0], G[1], "buried/n", np.interp(np.log(bank.fc), np.log([100, 1000]), [0.8, 0.3])) + squeeze(s, bank) + shed(s, bank, s.landings[0][0])
    # after a landing the snow goes on pouring over hood and shell for a while, thinner and thinner, now more on this side, now on that
    e = sum(q * s.pulse(t0 + a, 0.070, fall) for (t0, _), a, fall, q in zip(s.landings, (0.150, 0.100), (0.26, 0.36), (0.84, 1.0))); G = []
    for j in range(2):
        slow = D.fluct("pour/slow%d" % j, 2.0, 11.0, 0.8, s.m)[0]; S = tinted(bank, [(150, -20), (300, -7), (600, 0), (1000, -1), (1800, -6), (3200, -14), (6000, -26), (12000, -44)], 0.35 * slow)
        G.append(D.lin(-38.0 + dB(e) + S + D.soft(3.0 * slow, 4.0, 8.0)) * D.cap(D.crumble("pour/cr%d" % j, np.full(s.m, 520.0), 0.012, size=1.0), 2.8) * (e > 1e-4))
    out += D.render(bank, s.n, G[0], G[1], "pour/n", 0.15)
    for k, (t0, a, fall) in enumerate(((s.landings[0][0] + 0.17, 1.0, 0.30), (s.landings[1][0] + 0.12, 1.0, 0.30), (s.t_slash + 0.80, 1.0, 0.45))):
        low = -44.5 - 4.0 * (k < 2)                                                     # after a landing he is packed in: next to nothing sharp gets through
        lay(out, t0, 1.9, lambda bk, u, n: crumbs(bk, u, n, "crumb%da" % k, 48 * a * pulse(u, 0.10, fall), 0.011, 1900.0, low, 48.0) + crumbs(bk, u, n, "crumb%db" % k, 26 * a * pulse(u, 0.10, fall), 0.024, 850.0, low, 26.0))
    return out


def branch(s, bank, t0, side, name):
    """A loaded fir branch catches the shoulder: needles rake the shell, a dry twig snaps, and its snow comes down over hood and pack."""
    n = s.n; sd = 1.0 if side.startswith("r") else -1.0; d = np.array([sd * 0.95, 0.25, -0.2]); lat = D.ears(d[None])[2][0]
    a, b = D.shadow_bands(bank, np.full(s.m, lat)); r = s.pulse(t0 - 0.120, 0.090, 0.075) + 0.55 * s.pulse(t0 + 0.01, 0.05, 0.08)
    G = D.lin(-32.0 + dB(r) + hump(bank, 2500.0, 2.0)) * D.crumble(name + "/rake", np.full(s.m, 260.0), 0.016, size=0.7) * (r > 1e-4)
    out = D.render(bank, n, G * a, G * b, name + "/swish", 0.4)
    g = D.rng(name + "/twig")                                                          # the snap: a few fibres giving way within a hundredth
    for q, lv, f in ((t0 - 0.012, -31.0, 1500.0), (t0 + 0.055, -35.0, 1300.0), (t0 + 0.120, -38.0, 1000.0)):
        m = 26; u = g.gamma(1.4, 0.0032, m); fj = f * np.exp(g.normal(0, 0.45, m))
        out += D.grains(n, q + u, D.lin(lv) * D.pareto(g, m, 2.0, 5) * 0.42 * np.exp(-u / 0.006), fj, 1.5 / (np.pi * fj), np.tile(d, (m, 1)) + g.normal(0, .1, (m, 3)), name=name + "/snap%.2f" % q)
    # the shoulder pushes through, the load gives way piece by piece: from the right side in over the head
    c = sum(p * s.pulse(t0 + q, 0.034, f) for q, p, f in ((-0.085, 0.60, 0.050), (-0.030, 0.90, 0.060), (0.045, 0.60, 0.070), (0.125, 0.80, 0.060), (0.215, 0.55, 0.110)))
    w = D.smooth(0.0, 0.22, s.t - t0); a, b = D.shadow_bands(bank, lat * (1 - 0.75 * w))
    G = D.lin(-32.5 + dB(c) + hump(bank, 700.0, 2.2, 1.5) - 7.0 * (1 - D.smooth(170, 420, bank.fc))[:, None]) * D.crumble(name + "/load", np.full(s.m, 230.0), 0.028, size=0.8) * (c > 1e-4)
    out += D.render(bank, n, G * a, G * b, name + "/load", np.interp(np.log(bank.fc), np.log([100, 1000]), [0.95, 0.5]))
    e = s.pulse(t0 + 0.02, 0.13, 0.36)
    # it does not pour evenly: handfuls, thick and dull, then thin and light, each side for itself
    G = [D.lin(-27.5 + dB(e) + tinted(bank, AIRY, -0.55 + 0.45 * D.fluct(name + "/tone" + c, 2.0, 12.0, 0.8, s.m)[0])) * D.cap(D.crumble(name + "/hand" + c, np.full(s.m, 26.0), 0.070, size=0.8), 2.0) * D.crumble(name + "/sift" + c, np.full(s.m, 420.0), 0.018) * (e > 1e-4) for c in "lr"]
    out += D.render(bank, n, G[0] * a, G[1] * b, name + "/sift", 0.25)
    over = lambda t, i, g: np.stack([sd * g.normal(0.75, 0.35, len(t)) * (1 - 0.8 * w[i]), g.normal(0.1, 0.5, len(t)), g.normal(0.5, 0.4, len(t))], 1)
    out += cloud(s, name + "/grains", -28.5 + dB(e), 40 + 760 * e, 1700.0, 0.60, 1.0, over, alpha=2.6, top=3.5, att=0.0007)       # dry snow is soft: no hard ticks
    # clumps on hood, shoulder and pack, some left, most right
    lay(out, t0 + 0.02, 1.4, lambda bk, u, q: crumbs(bk, u, q, name + "/clumps", 60 * pulse(u, 0.12, 0.32), 0.016, 1900.0, -34.5, 60.0) + crumbs(bk, u, q, name + "/lumps", 34 * pulse(u, 0.14, 0.28), 0.032, 850.0, -34.5, 34.0))
    for j, (q, lv, f, p) in enumerate(((-0.020, -29.0, 620.0, 0.55), (0.045, -31.0, 900.0, 0.25), (0.120, -29.5, 520.0, 0.35), (0.205, -32.0, 1300.0, -0.10), (0.270, -31.5, 1000.0, 0.10))):
        a, b = D.shadow_bands(bank, np.full(s.m, sd * p)); r = s.pulse(t0 + q, 0.012 + 0.006 * (j % 3), 0.030 + 0.010 * (j % 2))
        G = D.lin(lv + dB(r) + hump(bank, f, 2.4)) * D.crumble(name + "/lump%d" % j, np.full(s.m, 500.0), 0.010, size=0.8) * (r > 1e-4)
        out += D.render(bank, n, G * a, G * b, name + "/lump%d" % j, 0.6)
    return out


def sift(s, bank, t0, name):
    """Snow trickling out of a tree beside the line: a thin veil of hiss that is there and gone, no build-up."""
    u = s.t - t0; e = D.smooth(-0.62, -0.25, u) * (1 - D.smooth(-0.05, 0.38, u)); lat = 0.55 * D.smooth(-0.3, 0.15, u); a, b = D.shadow_bands(bank, lat)
    slow = D.fluct(name + "/slow", 2.0, 12.0, 0.7, s.m)[0]
    G = D.lin(-39.5 + dB(e) + tinted(bank, AIRY, np.full(s.m, 0.15))) * np.exp(0.35 * slow - 0.06) * D.crumble(name + "/cr", np.full(s.m, 380.0), 0.018) * (e > 1e-4)
    return D.render(bank, s.n, G * a, G * b, name + "/n", 0.4)


# --- poles ------------------------------------------------------------------------------------------------------------------
def tips(s):
    """Pole tips in the world and their height over the untouched snow."""
    out = {}
    try:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        if src not in sys.path:
            sys.path.insert(0, src)
        from film import surface
        ground = lambda p: surface.surf(p[:, 0], p[:, 1], s.pillow)
    except Exception:                                     # without the terrain: the snow is where the skis are
        ground = lambda p: s.com[:, 2] * 0 + s.feet[:, 2] + 0.2
    for e in "LR":
        H = s.rig["hand_" + e]; p = H[:, :3, 3] - 1.11 * H[:, :3, 2]
        out[e] = (p, p[:, 2] - ground(p))
    return out


def stab(s, out, t, d, lv, name, firm=1.0):
    """A pole going into the snow: the tip breaks the skin, the basket crunches in, and the snow gives way under it."""
    g = D.rng(name); lat = D.ears(np.asarray(d)[None])[2][0]; f = np.exp(g.normal(0, 0.16, 3)); long = g.uniform(0.060, 0.100)
    crack = 0.004 + 0.003 * g.uniform(); wait, slow = g.uniform(0.010, 0.030), g.uniform(0.045, 0.080)

    def paint(bk, u, n):
        u = u - 0.02; a, b = D.shadow_bands(bk, np.full(len(u), lat)); y = 0
        for j, (e, S, cr) in enumerate((
                (0.62 * pulse(u + 0.002, 0.004, crack), hump(bk, 2000.0 * f[0], 1.9), 1.0),
                (0.70 * firm * pulse(u + 0.002, 0.024, 0.040), hump(bk, 720.0 * f[1], 2.2) - 10.0 * (1 - D.smooth(200, 420, bk.fc))[:, None], D.crumble(name + "/push", np.full(len(u), 420.0), 0.010, size=0.7)),
                (0.62 * firm * pulse(u - wait, slow, long), hump(bk, 1350.0 * f[2], 1.6) - 6.0 * (1 - D.smooth(200, 420, bk.fc))[:, None], D.crumble(name + "/sink", np.full(len(u), 230.0), 0.012, size=0.9)))):
            G = D.lin(lv + dB(e) + S) * cr * (e > 1e-4); y = y + D.render(bk, n, G * a, G * b, "%s/%d" % (name, j), 0.75)
        return y
    lay(out, t - 0.02, 0.7, paint)


def poles(s):
    """The plants of the run: a soft touch in the snow, some of them hardly heard."""
    out = np.zeros((2, s.n), np.float32); tp = tips(s)
    for t0, side in s.plants:
        p, h = tp["R" if side > 0 else "L"]; a = s.at(t0); w = np.flatnonzero((h[a:a + 400] < 0))
        t = float(s.t[a + w[0]]) if len(w) else t0 + 0.13                              # the moment the tip meets the snow
        k = max(D.rng("plant400348 %.2f" % t0).uniform(0, 1), 0.45)                    # each plant has its own luck: leaving one out changes no other
        stab(s, out, t, s.rel(p)[s.at(t)], -29.0 + 5.0 * (k - 0.7), "plant%.2f" % t, 0.6)
    return out


def layers(s, bank):
    s.cover = cover(s); out = {}
    for k, (t, v) in enumerate(s.landings):
        out["landing%d" % (k + 1)] = landing(s, bank, t, k, "land%d" % k)
    for k, b in enumerate(s.ev.get("branch_dumps", [])):
        if b["t"] < s.t_stop:
            curtain = "curtain" in b.get("note", "")
            out["dump%d" % (k + 1)] = sift(s, bank, float(b["t"]), "dump%d" % k) if curtain else branch(s, bank, float(b["t"]), b.get("side", "right"), "dump%d" % k)
    out["poles"] = poles(s)
    return out
