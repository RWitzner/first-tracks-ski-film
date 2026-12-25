"""The skier: breath, cloth, boots and snow creaking under shifting weight, snow settling on him after the stop."""
import json
import os
import numpy as np
from scipy.signal import lfilter
from audio import dsp as D, tract
from audio.scene import sm, ASSETS

# How a breath is shaped: tract at the start, middle and end of it, how much of a wave the glottis sends back, where the air tears at the palate or
# teeth (slice) and how much against the noise from the throat, then the tilt of the noise: (corner Hz, dB of a shelf above 2.6 kHz)
KIND = {
    "mouth_out": (("huh", "hah", "huh"), 0.40, 21, 0.10, (520, -4.0)),
    "puff":      (("huh", "hah", "hoo"), 0.38, 21, 0.16, (560, -3.0)),
    "mouth_in":  (("hih", "heh", "huh"), 0.27, 12, 0.80, (640, -2.0)),
    "nose_in":   (("nose", "nose", "nose"), 0.24, 20, 0.85, (700, -2.0)),
    "sniff":     (("nose", "nose", "nose"), 0.10, 20, 1.00, (1300, 4.0)),
}


MOUTHS = (("huh", "hah", "huh"), ("hoo", "huh", "hoo"), ("heh", "hah", "haw"), ("haw", "hoo", "hoo"), ("hih", "heh", "huh"))      # neighbours never share one


def flow_curve(kind, dur, t):
    """Air flow of one breath (peak about 1) at times t after its start."""
    u = np.clip(t / dur, 0, 1)
    if kind.endswith("in"):
        return np.sin(np.pi * u ** 0.82) ** 0.75 * (1 - 0.35 * u) * (1 - D.smooth(0.93, 1.0, u))
    if kind == "puff":
        return (1 - np.exp(-t / 0.016)) * np.exp(-(u * 2.1) ** 1.25) * (1 - D.smooth(0.85, 1.0, u))
    return (1 - np.exp(-t / (0.05 + 0.05 * dur))) * np.exp(-(u * 1.55) ** 1.6) * (1 - D.smooth(0.85, 1.0, u))


def heard_flow(kind, dur, t, g):
    """The same breath as the ear meets it: people pull air in ever harder and stop short, let it go with a push and run out unevenly."""
    u = np.clip(t / dur, 0, 1); end = 1 - D.smooth(0.88, 1.0, u); a = g.uniform(0.75, 1.25)
    if kind.endswith("in"):
        b = g.uniform(0.0, 0.15); catch = b * np.exp(-((t - 0.055) / 0.026) ** 2); q = np.clip((t - 0.05) / max(dur - 0.05, 0.1), 0, 1)
        return catch + D.smooth(0, 0.40 * a, q) * (0.62 + 0.38 * D.smooth(0.15, 0.70, q)) * (1 - 0.94 * D.smooth(0.70, 0.97, q)) * (1 - D.smooth(0.95, 1.0, u))
    if kind == "sniff":
        return D.smooth(0, 0.22, u) * (1 - D.smooth(0.62, 1.0, u))
    if kind == "puff":
        return D.smooth(0, 0.080, t) * (0.80 * np.exp(-(u * 2.3) ** 1.3) + 0.30 * np.exp(-((u - 0.45 * a) / 0.28) ** 2)) * end
    f = 0.72 * np.exp(-(u * 1.9) ** 1.4) + 0.42 * np.exp(-((u - 0.42 * a) / 0.30) ** 2)
    for q in g.uniform(0.35, 0.95, 3):                                  # it does not run out evenly: the chest gives way in steps
        f = f * (1 - g.uniform(0.10, 0.40) * np.exp(-((u - q) / g.uniform(0.04, 0.09)) ** 2))
    return D.smooth(0, 0.120 * a, t) * f * end


def one_breath(name, kind, dur, shake=None, grunt=0.0, lips=None, sigh=0.0):
    """A single breath: flow -> turbulence in the throat and at the teeth -> vocal tract -> what reaches a microphone on the helmet. Unit peak
    rms, two ears. shake: jolts of the ride (control rate), grunt: how much voice slips out with it, sigh: the same, but let go slowly, lips: the shapes
    of the mouth on the way. Each has a colour of its own: more or less throat, teeth and air."""
    g = D.rng(name); n = int((dur + 0.12) * D.SR); t = np.arange(n) / D.SR; m = n // D.STEP + 2
    shapes, op, pos, teeth, (fc, hs) = KIND[kind]; shapes = lips or shapes; h = D.rng(name + "/colour"); fc = fc * np.exp(h.normal(0, 0.18)); hs = hs + h.uniform(-3.0, 2.0)
    inn = kind.endswith("in"); flow = heard_flow(kind, dur, t, g) * (1 + (0.20 if inn else 0.11) * D.upsample(D.fluct(name + "/w", 1.5, 8.0, 1.2, m)[0], n))
    if shake is not None:
        flow = flow * np.clip(1 + D.upsample(np.resize(shake, m), n), 0.3, 1.8)
    flow = np.clip(flow, 0, None); amp = flow ** 1.55 * np.exp((0.17 if inn else 0.09) * D.upsample(D.fluct(name + "/t", 9.0, 80.0, 0.8, m)[0], n))
    mixes = []
    for q in shapes:                                                    # no two mouths are held alike
        o = g.choice(["hah", "huh", "heh", "hih"] if kind.endswith("in") else ["hah", "huh", "hoo", "haw"]) if "nose" not in q else "nose"; w = g.uniform(0.2, 0.8); mixes.append({q: 1 - w, o: w} if o != q else {q: 1.0})
    src = g.standard_normal(n) * amp; mo = g.standard_normal(n) * amp * teeth
    if grunt > 0:                                                       # the folds catch for a moment: a grunt, not a word
        e = D.smooth(0.0, 0.03, t) * np.exp(-np.clip(t - 0.06, 0, None) / 0.055); f0 = 128 * np.exp(-0.45 * np.clip(t / 0.25, 0, 1.2))
        src = src * (1 - 0.35 * e) + grunt * 5.5 * tract.pulses(name + "/v", n, f0) * e
    if sigh > 0:
        e = D.smooth(0.03, 0.16, t) * np.exp(-np.clip(t - 0.18, 0, None) / 0.13); f0 = 116 * np.exp(-0.38 * np.clip(t / 0.5, 0, 1.2))
        src = src * (1 - 0.25 * e) + sigh * 5.5 * tract.pulses(name + "/v", n, f0) * e
    gl = src * (0.25 if kind in ("mouth_in", "nose_in", "sniff") else 1.0)
    y = tract.blow(gl, mo, pos, mixes, [0, 0.4 * dur, dur], open_=op + g.uniform(-0.08, 0.08), size=1 + 1.6 * g.uniform(-0.06, 0.06))
    b, a = [1 - np.exp(-2 * np.pi * fc / D.SR)], [1, -np.exp(-2 * np.pi * fc / D.SR)]; y = lfilter(b, a, lfilter(b, a, y))
    bright = np.clip(flow, 0, 1)                                       # weak air sounds dull
    y = D.filt(y, ("lp", 1500, 0.6)) * (1 - bright) + D.filt(y, ("hs", 2600, 0.6, hs)) * bright
    y = D.filt(y, ("hp", 130), ("lp", (5600 if kind.endswith("in") else 4600) * np.exp(h.uniform(-0.28, 0.20)), 0.6))
    cut = 2500 * np.exp(h.uniform(-0.28, 0.28)); top = D.filt(y, ("hp", cut, 0.7)); air = D.filt(g.standard_normal(n) * amp ** 1.15, ("hp", cut, 0.7), ("lp", 3800, 0.5), ("lp", 7800, 0.6))
    y = y - top + air * np.sqrt(np.mean(top ** 2) / max(np.mean(air ** 2), 1e-12)) * D.lin(h.uniform(-6.0, 1.0))      # up there a mouth is wide: no resonances, plain hiss
    jaw = [0, 0.3 * dur, 0.65 * dur, dur]; w1 = np.log(g.uniform(430, 860, 4))
    w2 = np.log(np.sort(g.uniform(1300, 3000, 4)) if kind.endswith("in") else np.sort(g.uniform(1250, 2500, 4))[::-1])
    move = lambda f, q: D.lin(-3.5 * np.exp(-0.5 * np.log(np.maximum(f, 20) / 580.0) ** 2 / 0.32 ** 2) + 2.5 * np.exp(-0.5 * (np.log(np.maximum(f, 20)) - np.interp(q, jaw, w1)) ** 2 / 0.22 ** 2) + 3.0 * np.exp(-0.5 * (np.log(np.maximum(f, 20)) - np.interp(q, jaw, w2)) ** 2 / 0.16 ** 2))
    y = D.tvfilt(y.astype(np.float32), move)[0]                        # throat and mouth never hold still: pulled air grows brighter, let go it sinks
    y = np.stack([y, y]).astype(np.float32); p = np.sqrt(np.convolve(y[0] ** 2, np.ones(3840) / 3840, "same").max())
    return y / p


def plan(s):
    """When the skier breathes: (start, duration, kind, level dBFS). Breath follows effort: one deep breath before he lets go, out through the
    belly of a turn, in at the edge change, held in the air."""
    a, b = s.t_go, s.takeoffs[0]; P = [(a - 0.80, 0.66, "nose_in", -42.5)]; t = P[0][0] - 0.10
    while t > 0.3:                                     # standing at the edge, counted back from there: calm, with room between the breaths
        d = min(1.20, t - 0.02); P.append((t - d, d, "mouth_out", -40.5)); t -= d + 0.12
        if t > 0.35:
            d = min(0.75, t - 0.02); P.append((t - d, d, "nose_in", -43.0)); t -= d + 0.10
    # one clear breath out as the skis begin to run, and he fills up again before the edge
    P.append((a + 0.10, 0.72, "mouth_out", -35.5)); P.append((b - 0.80, 0.46, "mouth_in", -36.5))
    air = list(zip(s.takeoffs, [q for q, _ in s.landings]))
    held = lambda t: any(p - 0.28 < t < q + 0.35 for p, q in air)
    for i, (q, v) in enumerate(s.landings):
        P.append((q + 0.035 * s.blow[i], 0.42 * s.blow[i] ** 0.45, "puff", (-20.5 if i == 0 else -23.0) + 5.0 * np.log10(s.blow[i])))
        P.append((q + 0.62, 0.40, "mouth_in", -29.5))
    T = [a for a, _ in s.turns if s.landings[0][0] + 0.9 < a < s.t_slash + 0.1]
    for i in range(len(T) - 1):
        a, b = T[i], T[i + 1]; d = b - a; g = D.rng("breath/turn%d" % i)
        if held(a):
            continue
        soft = g.uniform(-2.5, 1.0) + (-2.0 if d < 1.4 and i % 3 == 2 else 0)
        P.append((a - 0.10 * d + g.normal(0, .02), min(0.36 * d, 0.62), "mouth_in", -31.0 + soft))
        if held(a + 0.45 * d):                         # taking off: the breath stays in
            continue
        P.append((a + 0.33 * d + g.normal(0, .03), min(0.50 * d, 0.85), "mouth_out" if d > 1.6 else "puff", -25.5 + soft))
    for t, hard, held_ski in s.knocks:                             # what knocks him takes the breath: it stops, and comes out by itself. When the ski is caught he gasps first
        P = [b for b in P if not (t - 0.55 < b[0] < t + (1.25 if held_ski else 0.75) or b[0] < t < b[0] + b[1])]
        P += [(t + 0.09, 0.21, "mouth_in", -24.5), (t + 0.44, 0.80, "mouth_out", -22.5)] if held_ski else [(t + 0.10, 0.27 + 0.05 * hard, "puff", -24.5 + 1.2 * hard)]
    P.append((s.t_slash - 0.30, 0.44, "mouth_in", -30.0))
    P.append((s.t_slash + 0.35, 0.95, "mouth_out", -23.5))
    t = s.t_stop - 0.25; per = 1.40; lv = -25.5                       # hard breathing that slowly calms down
    hush = [b["t"] for b in s.ev.get("branch_dumps", []) if b["t"] > s.t_stop]
    while t < s.dur:
        kind = ("mouth_in", "mouth_out")
        for q in list(hush):                                         # something moves in the forest: he holds his breath and listens
            if t + 0.95 * per > q - 0.05:
                t = max(t, q + 0.62); hush.remove(q); per = 1.75; lv -= 5.0; kind = ("nose_in", "mouth_out")
        P.append((t, 0.38 * per, kind[0], lv - 3.0)); P.append((t + 0.42 * per, 0.50 * per, kind[1], lv))
        t += per * (1.0 if hush else 1.5); per *= 1.12; lv -= 2.4
    P.sort(); Q = []
    for b in P:                                                     # nobody breathes in twice: let go in between, or skip one
        if Q and Q[-1][2].endswith("in") and b[2].endswith("in"):
            end = Q[-1][0] + Q[-1][1]; gap = b[0] - end
            if gap < 0.45:
                continue
            Q.append((end + 0.07, min(gap - 0.10, 0.62), "puff", -28.5))
        Q.append(b)
    s.breaths = Q
    return Q


def write_exhales(s, path=None):
    """assets/breath.json: every audible outflow as {t0, t1, strength}, so that the vapour in the picture and the sound share one source."""
    out = []
    for t, d, kind, lv in plan(s):
        if kind.endswith("in") or t > s.dur - 0.1:
            continue
        x = np.arange(0, d, 0.001); f = flow_curve(kind, d, x); k = np.flatnonzero(f > 0.12 * f.max())
        out.append(dict(t0=round(float(t + x[k[0]]), 3), t1=round(min(float(t + x[k[-1]]), s.dur), 3), strength=round(float(np.clip(1 + (lv + 20.5) / 26.0, 0.1, 1.0)), 3)))
    path = path or os.path.join(ASSETS, "breath.json")
    with open(path, "w", encoding="utf-8") as q:
        json.dump(out, q, indent=1)
    return out


def heard(s, i, t, d, kind, lv):
    """A breath as it reaches the microphone: level (dBFS, None = lost in the noise) and how much longer it sounds than the vapour lasts.
    In the run only the hardest ones get through, no two alike."""
    g = D.rng("breath/ear%d" % i); inn = kind.endswith("in"); hit = min((t - q for q, _ in s.landings if t > q), default=9.0)
    if t < s.t_ride - 0.3:                                     # before the drop there is nothing to hide it
        return lv, 1.0
    if hit < 0.1:
        return lv - 5.5, 1.2
    if hit < 1.0 and inn and t < s.t_ride + 1.0 and s.blow[0] > 1.5:       # knocked out of him: he gasps for air as he comes up out of the snow
        return lv - 6.0, 1.0
    if any(0 < t - q < 0.6 for q, _, _ in s.knocks):
        return lv - 4.5, 1.0
    if t < s.t_slash - 0.1:
        work = float(s.load[s.at(t):s.at(t + d)].mean()); p = g.uniform()
        lv = lv - (6.0 if 18.5 < t < 24.6 else 0.0)      # between the trees he concentrates: held back, let go softly
        if inn:
            return (lv - 8.0 + 4.0 * (p - 0.8) / 0.2, 1.0) if p > 0.80 else (None, 1.0)
        return (lv - 9.5 + 5.0 * (p - 0.45) / 0.55, 0.6 + 0.9 * g.uniform()) if p > 0.45 and work > 1.35 else (None, 1.0)
    return lv - 6.0, 1.0


def panting(s, P):
    """The same breaths after the stop as the ear meets them. The blows keep the times of the plan (their vapour is in the picture); in between the air
    is pulled in as it comes: one long pull, one that catches and starts again, one calm one through the nose. (start, duration, kind, level, lips)"""
    out = []
    for j, (t, d, kind, lv) in enumerate([p for p in P if p[0] > s.t_stop - 0.3 and not p[2].endswith("in")]):
        lv = (-30.5, -33.5, -35.5)[min(j, 2)]
        if j == 0:
            out += [(t - 0.62, 0.50, "mouth_in", lv - 2.0, ("huh", "heh", "heh")), (t, 1.30 * d, kind, lv + 1.0, ("hah", "haw", "hoo"))]
        elif j == 1:
            out += [(t - 0.74, 0.32, "mouth_in", lv - 7.5, ("heh", "heh", "hih")), (t - 0.43, 0.42, "mouth_in", lv - 2.5, ("hah", "huh", "hih")), (t, 1.50 * d, kind, lv - 1.0, ("hoo", "huh", "hah"))]
        else:
            out += [(t - 0.90, 0.72, "nose_in", lv - 1.0, None), (t, 1.25 * d, kind, lv - 1.0, ("hoo", "hoo", "haw"))]
    return out


def breath(s):
    """Every breath one can hear, shaken by the ride. The blow of a landing knocks a grunt out of him."""
    out = np.zeros((2, s.n), np.float32); jolt = sm(s.press, 0.015) - sm(s.press, 0.12); shake = np.clip(0.35 * jolt * np.clip(s.v / 10.0, 0, 1), -0.4, 0.5)
    hit = [q for q, _ in s.landings]; P = plan(s); L = []; n0 = D.KEPT.get("breaths", 0) - sum(p[0] < s.t_ride for p in P)   # breaths are counted from the landing
    for i, (t, d, kind, lv) in enumerate(P, n0):
        if t < s.t_stop - 0.3:
            lv, longer = heard(s, i, t, d, kind, lv); L.append((t, d * longer, kind, lv, MOUTHS[i % len(MOUTHS)] if kind in ("puff", "mouth_out") and t > s.t_ride + 1.0 else None))
    last = panting(s, P); own = [j for j, p in enumerate(last) if p[2] == "mouth_out"]
    for i, (t, d, kind, lv, lips) in enumerate(L + last, n0):
        if lv is None or t >= s.dur - 0.05:
            continue
        late = 0.09 * (0 < t - hit[0] < 0.1)                         # after the big drop the air comes out of him when the thump is over
        a = int((max(t, 0) + late) * D.SR); grunt = 0.25 if min((t - q for q in hit if t > q), default=9.0) < 0.1 else 0.20 if kind == "puff" and any(0 < t - q < 0.2 for q, _, _ in s.knocks) else 0.0
        y = one_breath("breath%d" % i, kind, d, shake[s.at(t):s.at(t + d) + 1], grunt, lips, (0.05 if i - n0 - len(L) in own[:1] else 0.07 if i - n0 - len(L) in own[1:2] else 0.09 if any(0.3 < t - q < 0.6 and h for q, _, h in s.knocks) else 0.0)) * D.lin(lv)
        if i - n0 - len(L) in own[:1]:
            y = D.filt(y, ("pk", 620, 1.4, -4.0))                    # the first long breath out is all air: with this tone in it he sounds like an animal
        g = D.rng("breath/hood%d" % i); ir = g.standard_normal((2, 900)) * np.exp(-np.arange(900) / D.SR / 0.004); ir = ir / np.sqrt((ir ** 2).sum(1, keepdims=True))
        y = y + 0.16 * D.conv(y.mean(0), ir.astype(np.float32)); m = min(y.shape[1], s.n - a)      # collar and hood blur it a little, each time in another way
        out[:, a:a + m] += y[:, :m]
    return out


def swish(s, name, v, lvl, bank, S, coh, lat, delay=None):
    """Cloth sliding on cloth: a soft rush that follows the movement, uneven like folds that catch and let go."""
    tr = D.fluct(name + "/folds", 2.0, 34.0, 0.7, s.m)[0]; tx = D.fluct(name + "/tx", 5.0, 60.0, 0.6, s.m, rows=bank.nb, corr=0.9)
    gl, gr = D.shadow_bands(bank, lat)
    G = D.lin(lvl + S) * np.exp(0.36 * tr + 0.16 * tx - 0.155) * D.crumble(name + "/weave", 400 + 700 * np.clip(v, 0, 2), 0.016, size=0.45)
    return D.render(bank, s.n, G * gl, G * gr, name, coh, delay)


def cloth(s, bank):
    """Shell fabric moving on itself: sleeves driven by the arms, hood and collar by the head turning against the body, trousers by the knees."""
    R = s.rig["torso"][:, :3, :3]; o = s.rig["torso"][:, :3, 3]; ride = D.smooth(s.t_ride + 0.5, s.t_ride + 1.5, s.t) * (1 - D.smooth(s.t_stop - 0.3, s.t_stop, s.t))
    calm = 20 * np.log10(1 - 0.60 * ride) + 1.5 * (1 - D.smooth(s.t_go - 0.5, s.t_go, s.t)) + 1.0 * D.smooth(s.t_stop, s.t_stop + 0.5, s.t)
    out = np.zeros((2, s.n), np.float32)
    S = D.shape(bank, [(120, -26), (300, -13), (600, -5), (1200, -0.5), (2000, 0), (3500, -4), (6000, -11), (12000, -23), (20000, -40)])[:, None]
    for e, side in (("L", -1.0), ("R", 1.0)):
        v = 0
        for j in ("elbow_", "hand_"):
            p = s.rig[j + e]; p = p[:, :3, 3] if p.ndim == 3 else p
            v = v + 0.5 * np.linalg.norm(s.d(np.einsum("nji,nj->ni", R, p - o), 0.03), axis=1)
        p = s.rel(0.5 * s.rig["elbow_" + e] + 0.5 * o); dl, dr, lat = D.ears(p)
        out += swish(s, "cloth/" + e, v, -54.0 + 18 * np.log10(np.maximum(v, 0.01)) + calm, bank, S, 0.6, lat, (dl, dr))
        k = np.abs(s.d(np.linalg.norm(s.rig["hip_" + e] - s.rig["ankle_" + e], axis=1), 0.03)) if "hip_" + e in s.rig else np.abs(s.d(s.rig["leg"], 0.03)).reshape(s.m, -1)[:, 0]
        out += swish(s, "trousers/" + e, k, -55.0 + 17 * np.log10(np.maximum(k, 0.01)) + 0.5 * calm, bank, S - 3.0 * D.smooth(1500, 5000, bank.fc)[:, None], 0.6, np.full(s.m, 0.3 * side))
    ty = np.unwrap(np.arctan2(R[:, 0, 1], R[:, 1, 1])); w = np.abs(s.d(s.gaze_yaw - ty, 0.05)) + 0.35 * np.abs(s.d(np.arcsin(np.clip(s.R[:, 2, 1], -1, 1)), 0.05))
    H = D.shape(bank, [(80, -14), (200, -6), (450, -1), (900, 0), (1800, -2), (3500, -6), (7000, -14), (12000, -26), (20000, -42)])[:, None]
    for e, side in (("l", -1.0), ("r", 1.0)):                                       # the hood lies against the helmet: dull and close
        out += swish(s, "hood/" + e, w, -51.0 + 18 * np.log10(np.maximum(w, 0.01)) + calm, bank, H, 0.35, np.full(s.m, 0.55 * side))
    return out


def stickslip(s, name, t0, dur, rate, modes, level, d, tau=0.004, rise=0.35, glide=0.25):
    """A creak: a train of tiny breaks whose rate slides and stumbles, ringing a handful of modes."""
    g = D.rng(name); t = 0.0; T = []; A = []
    while t < dur:
        u = t / dur; r = rate * (1 + glide * np.sin(np.pi * u) - 0.5 * glide * u) * np.exp(g.normal(0, 0.13)); T.append(t)
        A.append(np.sin(np.pi * u ** rise) ** 0.8 * np.exp(g.normal(0, 0.35))); t += 1.0 / r
    T = np.array(T) + t0; A = np.array(A); k = len(T); m = len(modes)
    f = np.array(modes)[None] * np.exp(g.normal(0, 0.05, m))[None] * (1 + g.normal(0, 0.008, (k, m)))
    a = A[:, None] * np.array([1.0, 0.8, 0.62, 0.42, 0.28, 0.2])[:m][None] * np.exp(g.normal(0, 0.3, (k, m)))
    ta = tau * (modes[0] / f) ** 0.7
    return D.grains(s.n, np.repeat(T, m), a.ravel() * 10 ** (level / 20), f.ravel(), ta.ravel(), np.tile(np.asarray(d, float), (k * m, 1)), att=0.00012, name=name)


def creaks(s):
    """Cold snow under the skis when the weight shifts, and boot shells flexing under load. The start has draws of its own, so that nothing after it
    moves when it is changed."""
    out = np.zeros((2, s.n), np.float32); feet = s.rel(s.feet); turn = np.abs(s.d(s.gaze_yaw, 0.08)); fl = np.abs(s.d(s.rig["flex"], 0.02))

    def snow(name, a, g, lift=0.0):
        """a: when, None: only draw the numbers"""
        base = g.uniform(640, 1150); x = g.choice([-1, 1]) * 0.22; dur, rate, lv = g.uniform(0.07, 0.24), g.uniform(75, 170), g.uniform(-43, -36); k = 60
        u, size, f, w = g.uniform(0, 0.22, k), D.pareto(g, k, 2.3, 5), 1700 * np.exp(g.normal(0, .5, k)), g.normal(0, .2, (k, 3))
        if a is None:
            return 0
        d = feet[s.at(a)] + np.array([x, 0.1, 0])
        return stickslip(s, "creak/snow" + name, a, dur, rate, [base, base * 1.72, base * 2.61, base * 3.9, base * 5.6], lv + lift, d, tau=0.0024) + \
            D.grains(s.n, a + u, size * D.lin(-53 + lift), f, 0.0004, np.tile(d, (k, 1)) + w, name="creak/crunch" + name)

    def boot(name, a, g, lift=0.0):
        base = g.uniform(260, 420); x = g.choice([-1, 1]) * 0.12; dur, rate, lv = g.uniform(0.05, 0.13), g.uniform(45, 95), g.uniform(-41, -35)
        if a is None:
            return 0
        return stickslip(s, "creak/boot" + name, a, dur, rate, [base, base * 1.83, base * 3.05, base * 4.7], lv + lift, feet[s.at(a)] + np.array([x, 0, 0.15]), tau=0.005)

    # standing at the edge: the snow under him when he turns and looks, the boots when he bends forward and lets go
    g = D.rng("creaks start"); lean = np.linalg.norm(s.d(s.rig["pelvis"][:, :3, 3] - s.feet, 0.08), axis=1); on = (s.t > 0.3) & (s.t < s.t_go - 0.45); push = (s.t > s.t_go - 0.45) & (s.t < s.t_go + 0.1)
    out += snow(" start0", float(s.t[np.argmax(turn * on)]), g) + snow(" start1", float(s.t[np.argmax(lean * push)]), g) + boot(" start0", float(s.t[np.argmax(fl * push)]), g, -8.0)
    E = D.Events("creak/boot", np.clip(0.16 * fl, 0, 1.6) * s.contact * (s.t > s.t_go))
    for i, a in enumerate(E.start):
        out += boot(" start%d" % (i + 1), a, g)
    # the run and the stop: the same draws in the same order as ever
    g = D.rng("creaks"); snow("", None, g); still = (s.speed < 0.05) * (s.t > s.t_stop + 0.9)
    for i, a in enumerate(D.poisson("creak/snow", 0.30 * still * (0.45 + 1.1 * np.clip(turn, 0, 1.5))), 1):
        out += snow("%d" % i, a, g)
    for i in range(E.k):
        out += boot("%d" % i, E.run[i - E.gone] if i >= E.gone else None, g)
    return out


def crystals(s, bank):
    """Snow settling on him after the stop: crumbs on hood, shoulders and goggles, fewer and fewer, and a few handfuls sliding off the jacket."""
    u = s.t - (s.t_stop - 0.35); k = (u > 0) * np.clip(u / 0.4, 0, 1); g = D.rng("crystal")
    t = D.poisson("crystal/t", k * (36 * np.exp(-u.clip(0) / 0.8) + 5.0 * np.exp(-u.clip(0) / 2.2) + 0.7)); m = len(t)
    d = np.stack([g.choice([-1, 1], m) * np.abs(g.normal(0.8, 0.35, m)), g.normal(0.2, 0.6, m), g.normal(-0.15, 0.6, m)], 1)
    a = D.lin(-42.0) * np.exp(g.normal(0, 0.55, m)); f = 1900 * np.exp(g.normal(0, 0.45, m))
    out = D.grains(s.n, t, a, f, 0.00045 * (2500 / f), d, att=0.00016, name="crystal/tick") + D.grains(s.n, t + 0.0002, a * 0.9 * np.exp(g.normal(0, .4, m)), g.uniform(380, 900, m), 0.0016, d, att=0.0005, name="crystal/pat")
    G = np.zeros((bank.nb, s.m)); lat = np.zeros(s.m)
    for j, (dt, lv, pk, side) in enumerate(((0.32, -39.0, 900.0, 0.6), (0.95, -42.0, 1500.0, -0.7), (2.05, -45.0, 1100.0, -0.3), (4.35, -47.0, 1300.0, 0.5))):
        v = s.t - (s.t_stop + dt); e = D.smooth(0, 0.07 + 0.02 * j, v) * np.exp(-np.clip(v - 0.08, 0, None) / (0.10 + 0.05 * (j % 3))) * (v > 0)
        G += (D.lin(lv - 2.2 * np.abs(np.log2(bank.fc / pk)) ** 1.5)[:, None] * e[None]) ** 2; lat += e * side
    a, b = D.shadow_bands(bank, np.clip(lat, -0.8, 0.8)); G = np.sqrt(G) * D.crumble("crystal/slide", np.full(s.m, 260.0), 0.02)
    return out + D.render(bank, s.n, G * a, G * b, "crystal/n", 0.5)


def layers(s, bank):
    return dict(breath=breath(s), cloth=cloth(s, bank), creaks=creaks(s), crystals=crystals(s, bank))
