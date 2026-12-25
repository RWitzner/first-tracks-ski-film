"""The soundtrack of the film, synthesised from the physics of the run. One command rebuilds everything:

  python src/audio/synth.py [out/name.wav]     -> out/audio.wav or the name given (48 kHz, 24 bit, stereo), assets/audio_stems/*.wav, assets/breath.json

All timing comes from assets/telemetry.npz, rig.npz, events.json, forest.npz and src/audio/seen.npz. Levels are set in the table below (dB)."""

# --- MIX: dB per layer, relative to the level the physics gives it. 0 = as designed. -99 = off ------------------------------
MIX = {
    "wind":   dict(ears=4.0, buffets=4.0, ridge=2.0, drift=2.0, flutter=-5.0),
    "skis":   dict(packed=0.0, powder=0.0, glide=6.5, grit=-2.0, scuffs=0.0, press=-7.0, lumps=-11.0, check=-4.0, caught=-7.0, slash=0.0),
    "spray":  dict(spray=0.0, patter=-6.0, plume=0.0),
    "body":   dict(breath=0.0, cloth=0.0, creaks=5.0, crystals=0.0, buried=0.0),
    "trees":  dict(passing=-9.0, whoosh=-1.0, room=-5.0, needles=3.0),
    "events": dict(landing1=-1.0, landing2=-3.0, dump1=0.0, dump2=0.0, poles=0.0, slide=0.0),
}
STEMS = dict(wind=0.0, skis=0.0, spray=0.0, body=0.0, trees=0.0, events=0.0)       # dB per stem
LOUDNESS = -18.0            # LUFS, integrated
CEILING = -1.8              # dBTP
FADE_OUT = 0.12             # seconds at the very end: the forest is there to the last picture
THUNDER = -4.0              # dB round 135 Hz in wind and snow: with more of it he seems to ski in a storm
STILL = dict(cloth=-8.0, creaks=-6.0, crystals=-6.0, plume=-4.0, needles=-5.0, slide=-3.0)      # dB per layer when he has stopped: he stands and breathes, he does not rattle
CLOSE = -5.0                # dB: after the second landing the snow closes round the skis, and they are heard again over half a second. Without it: a second hit
CHEST = 1.5                 # dB round 460 Hz in his breath when he stands still: a chest behind it, not only air
FADE_IN = 0.05
HOOD = (("pk", 1250, 0.45, -6.5), ("hs", 1500, 0.5, -3.5), ("hs", 3600, 0.6, -3.5), ("hs", 7500, 0.7, -5.0), ("lp", 14000, 0.7))
#      ^ hood and helmet padding over the ears: colours everything outside the body. Real recordings from a helmet fall off like this:
#        octaves 63 Hz to 8 kHz about -6 -6 -7 -9 -12 -17 -21 -33 dB of the total while riding (tools/audio_analyze.py measures ours)
AGC = 0.40                  # share of everything louder than a hard turn that the camera's automatic gain takes away (0 = off)
HISS = -73.0                # dBFS per third octave: the microphone's own noise, heard when everything else has stopped
# ------------------------------------------------------------------------------------------------------------------------------

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from audio import body, dsp as D, events, forest, scene, snow, wind


def build(only=None):
    """All layers, dry of any mix decision: {stem: {layer: (2, n) float32}}."""
    t0 = time.time(); s = scene.Scene(); bank = D.Bank(s.n); L = {}

    def lap(what):
        print("%6.1f s  %s" % (time.time() - t0, what), flush=True)
    L["wind"] = wind.layers(s, bank); lap("wind")
    L["skis"], L["spray"] = snow.layers(s, bank); lap("skis, spray")
    L["body"] = body.layers(s, bank); body.write_exhales(s); lap("body, assets/breath.json")
    L["events"] = events.layers(s, bank); L["body"]["buried"] = events.buried(s, bank); lap("events")
    L["trees"] = forest.layers(s, bank, own_sound(L)); lap("trees")
    L["events"].update(forest.far(s, bank)); lap("far")
    return s, L


def own_sound(L):
    """The skier's own dry sound, which the trees and the forest throw back. A landing is swallowed by the snow it digs into, and what falls on his
    own hood is too close to have an echo: with one it would sound like a shot."""
    x = sum(v * D.lin(MIX["skis"][k]) for k, v in L["skis"].items()) + sum(v * D.lin(MIX["spray"][k]) for k, v in L["spray"].items())
    x = x + 0.35 * L["wind"]["ears"] + 0.3 * sum(v for k, v in L["events"].items() if k.startswith("landing"))
    return D.filt(x + 0.7 * L["body"]["breath"], ("hp", 90))


def under_snow(x, m, deep, down, join=0.30):
    """Snow over the microphone: the top goes (to `deep` Hz), the level sinks, left and right grow together; m = 0..1 at the control rate."""
    t = np.arange(len(m)) / D.CR; y = []
    for c, lag in enumerate((0.0, 0.040)):                             # it closes everywhere at once, but does not fall off both ears at the same moment
        at = lambda q: np.maximum(np.interp(q, t, m), np.interp(q - lag, t, m))
        y.append(D.tvfilt(x[c], lambda f, q: D.lin(-down * at(q) ** 3) / np.sqrt(1 + (f / (15000.0 * (deep / 15000.0) ** at(q))) ** 4 * (at(q) > 1e-3)))[0])
    k = join * D.upsample(m, x.shape[1]); return np.stack([y[0] * (1 - k) + y[1] * k, y[1] * (1 - k) + y[0] * k])


def overload(x, top=0.36):
    """What a small microphone does to the deepest gusts and thumps: it rounds them off. Returns only the difference it makes."""
    lo = D.tvfilt(x, lambda f, q: np.ones_like(q) / (1 + (f / 480.0) ** 6), nfft=2048); return top * np.tanh(lo / top) - lo


def mix(s, L):
    """Stems as the camera hears them: hood, snow over the microphone, automatic gain. Then the sum at the target loudness under a
    transparent limiter."""
    stems = {}; duck = np.zeros(s.m); cover = s.cover if hasattr(s, "cover") else events.cover(s)
    for b in s.ev.get("branch_dumps", []):                             # the tree at the shoulder is what one hears just then
        if b["t"] < s.t_stop and "curtain" not in b.get("note", ""):
            u = s.t - b["t"]; duck = np.maximum(duck, D.smooth(-0.14, -0.04, u) * (1 - D.smooth(0.22, 0.55, u)))
    for k, layers in L.items():
        t = np.arange(s.n) / D.SR; still = D.smooth(s.t_stop + 0.1, s.t_stop + 0.9, t).astype(np.float32); q = t - s.landings[1][0]
        shut = D.lin(CLOSE * D.smooth(0.03, 0.16, q) * (1 - D.smooth(0.30, 0.75, q))).astype(np.float32)
        calm = lambda j, v: v * D.lin(STILL[j] * still) if j in STILL else v * shut if j == "powder" else D.filt(v, ("pk", 245, 0.8, -4.0)) if j == "landing2" else v + still * (D.filt(v, ("pk", 460, 0.7, CHEST)) - v) if j == "breath" else v          # noqa: E731
        x = sum(D.lin(MIX[k].get(j, 0.0)) * calm(j, v) for j, v in layers.items() if MIX[k].get(j, 0.0) > -90) * D.lin(STEMS[k])
        if k in ("wind", "skis"):
            x = D.filt(x, ("pk", 135, 0.55, THUNDER))
        if k in ("skis", "spray"):                                     # the skis stop: the deep part of it goes first, the last snow is heard running off them
            x = D.tvfilt(x, lambda f, q: D.lin(-6.0 * D.smooth(s.t_stop - 0.55, s.t_stop + 0.05, q) / (1 + (f / 420.0) ** 4)))
        if k == "body":
            own = D.lin(MIX[k]["buried"]) * layers.get("buried", 0); x = under_snow(x - own, cover, 3200.0, 1.0) + own
        else:
            x = under_snow(D.filt(x, *HOOD), cover, 1500.0, 4.5)
        x = under_snow(x, s.packed_in, 1000.0, 0.0, 0.10)               # after the big drop the snow lies tight round the microphones for a moment
        if k in ("skis", "spray", "trees", "wind"):
            x = x * D.upsample(D.lin(-(1.5 if k == "wind" else 4.0) * duck), s.n)
        stems[k] = D.filt(x, ("hp", 24, 0.7))
    bank = D.Bank(s.n); S = D.lin(HISS + D.shape(bank, [(25, -20), (200, -6), (1000, 0), (8000, 5), (20000, 6)]))[:, None] * np.ones(s.m)
    stems["body"] = stems["body"] + D.render(bank, s.n, S, S, "mic hiss", 0.0)
    stems["wind"] = stems["wind"] + overload(sum(stems.values()))
    t = np.arange(s.n) / D.SR; x = sum(stems.values()); g0 = LOUDNESS - D.lufs(x)
    env = (D.smooth(0, FADE_IN, t) * (1 - D.smooth(s.dur - FADE_OUT, s.dur - 0.01, t))).astype(np.float32)
    env = env * D.upsample(D.lin(D.agc(x * D.lin(g0), AGC)), s.n)
    stems = {k: v * env for k, v in stems.items()}
    x = sum(stems.values()); g = LOUDNESS - D.lufs(x)
    for _ in range(4):                                   # the limiter takes a little loudness away: aim again
        y, gr = D.limiter(x * D.lin(g), CEILING); e = LOUDNESS - D.lufs(y); g += e
        if abs(e) < 0.03:
            break
    q = np.flatnonzero(gr < 0.99) / D.SR; when = np.unique(np.round(q, 1)); s.limited = when
    print("gain %.2f dB, limiter at most %.1f dB, active %.1f %% of the time (%s)" % (g, D.db(gr.min()), 100 * np.mean(gr < 0.99), " ".join("%.1f" % v for v in when[:40])))
    return {k: v * D.lin(g) for k, v in stems.items()}, y


def write(stems, y, path=None):
    path = path or os.path.join(scene.ROOT, "out", "audio.wav"); sd = os.path.join(scene.ASSETS, "audio_stems")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); os.makedirs(sd, exist_ok=True)
    D.write_wav(path, y)
    c = min(1.0, 0.98 / max(D.true_peak(v) for v in stems.values()))          # one gain for all: together they are the mix before the limiter
    for k, v in stems.items():
        D.write_wav(os.path.join(sd, k + ".wav"), v * c, "dither/" + k)
    print("assets/audio_stems/  %s: they add up to the mix before the limiter, %.1f dB lower" % (", ".join(stems), -D.db(c)))
    print("%s  %.2f LUFS  %.2f dBTP" % (path, D.lufs(y), D.db(D.true_peak(y))))


def main():
    s, L = build(); write(*mix(s, L), path=next((a for a in sys.argv[1:] if a.endswith(".wav")), None))


if __name__ == "__main__":
    main()
