"""Looks at the soundtrack instead of listening to it: spectrograms, level curves, third-octave spectra, texture statistics.

  python tools/audio_analyze.py [wav] [--ref]     writes PNGs and numbers to renders/tests/audio/

The statistics are the same ones that were measured on real ski footage for tools/audio_real.py."""
import json
import os
import sys
import numpy as np
import scipy.fft as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from audio import dsp as D

SR = D.SR
OUT = os.path.join(ROOT, "renders", "tests", "audio")
NB, HOP, M, DEC = 65536, 32768, 4096, 8
KEEP = M // 2 // DEC
erb = lambda x: 21.4 * np.log10(1 + 0.00437 * x)
inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
B = 32
E0 = erb(40.0); DE = (erb(12000.0) - E0) / (B - 1)
FC = inv(E0 + np.arange(B) * DE)
T3 = 1000 * 10 ** (np.arange(-17, 14) / 10)


def envelopes(x):
    """ERB band envelopes at 375 Hz (2 x B x n) and third-octave powers per hop, exactly like the browser probe."""
    df = SR / NB
    n = (x.shape[1] - NB) // HOP + 1
    if n < 1:
        x = np.pad(x, ((0, 0), (0, NB - x.shape[1]))); n = 1
    spans = []
    for b in range(B):
        c = E0 + b * DE; k1 = max(1, int(np.ceil(inv(c - DE) / df))); k2 = int(np.floor(inv(c + DE) / df))
        spans.append((k1, k2, np.cos(np.pi / 2 * (erb(np.arange(k1, k2 + 1) * df) - c) / DE)))
    t3 = [(max(1, int(round(f * 10 ** -0.05 / df))), int(round(f * 10 ** 0.05 / df))) for f in T3]
    E = np.zeros((2, B, n * KEEP), np.float32); P = np.zeros((n, len(T3), 4))
    for i in range(n):
        X = sf.rfft(x[:, i * HOP:i * HOP + NB], axis=1, workers=4)
        for b, (k1, k2, h) in enumerate(spans):
            Y = np.zeros((2, M), np.complex128)
            idx = (np.arange(k1, k2 + 1) - k1) & (M - 1)
            for c in range(2):
                np.add.at(Y[c], idx, X[c, k1:k2 + 1] * h)
            y = np.abs(sf.ifft(Y, axis=1) * M)[:, M // 4:M // 4 + M // 2]
            E[:, b, i * KEEP:(i + 1) * KEEP] = 2 * y.reshape(2, KEEP, DEC).mean(2) / NB
        for j, (a, z) in enumerate(t3):
            L, R = X[0, a:z + 1], X[1, a:z + 1]; c = np.sum(L * np.conj(R)); s = 2 / NB / NB
            P[i, j] = (np.sum(np.abs(L) ** 2) * s, np.sum(np.abs(R) ** 2) * s, c.real * s, c.imag * s)
    T = (np.arange(n) * HOP + NB / 2) / SR
    return E, P, T


def stats(E, P, T, t0=-1, t1=1e9, sel=None):
    k = (T >= t0) & (T <= t1)
    if sel is not None:
        k &= sel
    k = np.flatnonzero(k); n = len(k)
    p = P[k].mean(0)
    O = dict(n=int(n), sec=n * HOP / SR, third=10 * np.log10((p[:, 0] + p[:, 1]) / 2 + 1e-14),
             coh=np.hypot(p[:, 2], p[:, 3]) / np.sqrt(p[:, 0] * p[:, 1] + 1e-30), ild=10 * np.log10((p[:, 1] + 1e-14) / (p[:, 0] + 1e-14)))
    idx = (k[:, None] * KEEP + np.arange(KEEP)).ravel()
    e = E[:, :, idx]
    x = (np.sqrt((e[0].astype(np.float64) ** 2 + e[1].astype(np.float64) ** 2) / 2) + 1e-7) ** 0.3
    m = x.mean(1, keepdims=True); z = x - m; s2 = (z ** 2).mean(1)
    O["env"] = np.c_[FC, 20 * np.log10(m[:, 0] ** (1 / 0.3)), np.sqrt(s2) / m[:, 0], (z ** 3).mean(1) / s2 ** 1.5, (z ** 4).mean(1) / s2 ** 2]
    z /= np.sqrt(s2)[:, None]
    O["xc"] = [float(np.mean([np.mean(z[b] * z[b + o]) for b in range(B - o)])) for o in (1, 2, 4, 8, 16)]
    N = len(idx); W = 1
    while W * 2 <= N and W < 32768:
        W *= 2
    ed = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 187]; fr = np.arange(W // 2) * 375 / W
    h = np.sqrt(8 / 3) * (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(W) / W)); acc = 0; c = 0
    for o in range(0, N - W + 1, W // 2):
        A = np.abs(np.fft.rfft(z[:, o:o + W] * h, axis=1)[:, :W // 2]) ** 2 * 2 / W / W; acc = acc + A; c += 1
    acc = acc / c
    O["mod"] = np.stack([acc[:, (fr >= a) & (fr < b)].sum(1) for a, b in zip(ed[:-1], ed[1:])], 1)
    q = 38; ne = e[:, :, :len(idx) // KEEP * KEEP].reshape(2, B, -1, KEEP)[..., :KEEP // q * q].reshape(2, B, -1, KEEP // q, q)
    pw = (ne.astype(np.float64) ** 2).sum(-1).sum(0) / q / 2
    f = lambda a, ps: [round(float(v), 1) for v in np.percentile(10 * np.log10(a.ravel() + 1e-14), [100 * u for u in ps])]
    O["lvl"] = f(pw.sum(0), (.05, .25, .5, .75, .95)); O["wind"] = f(pw[FC < 200].sum(0), (.05, .5, .95))
    O["snow"] = f(pw[(FC > 600) & (FC < 8000)].sum(0), (.05, .5, .95))
    return O


def loud_split(E, P, T, t0, t1, lo, hi):
    """Hops whose 700-8000 Hz level lies between two quantiles: quiet = edge changes, loud = turn bellies."""
    n = len(T); b = np.arange(B)
    p = (E[0, 10:29].reshape(19, n, KEEP).astype(np.float64) ** 2).sum((0, 2))
    k = (T >= t0) & (T <= t1); a, z = np.quantile(p[k], [lo, hi])
    return k & (p >= a) & (p <= z)


def spectrogram(ax, x, t0=0.0, t1=None, fmin=25, fmax=20000, nfft=4096, hop=None, vmin=-95, vmax=-25, rows=260):
    """Log-frequency spectrogram in dBFS per third octave-ish row (constant relative bandwidth display)."""
    t1 = x.shape[-1] / SR if t1 is None else t1
    a, z = int(t0 * SR), int(t1 * SR); y = np.pad(x[a:z], nfft // 2)
    hop = hop or max(1, (z - a) // 1800)
    w = np.hanning(nfft); n = (len(y) - nfft) // hop + 1
    idx = np.arange(nfft)[None] + hop * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(y[idx] * w, axis=1)) ** 2 * 2 / np.sum(w ** 2) / SR            # PSD
    f = np.fft.rfftfreq(nfft, 1 / SR); fl = np.geomspace(fmin, fmax, rows)
    C = np.concatenate([np.zeros((n, 1)), np.cumsum(S, 1)], 1) * (f[1] - f[0])
    g = lambda q: np.stack([np.interp(q, np.r_[f, f[-1] + f[1]] - f[1] / 2, c) for c in C])
    P = np.maximum(g(fl * 2 ** (1 / 6)) - g(fl * 2 ** (-1 / 6)), 1e-14)
    im = ax.pcolormesh(t0 + np.arange(n) * hop / SR, fl, 10 * np.log10(P).T, vmin=vmin, vmax=vmax, cmap="magma", shading="nearest", rasterized=True)
    ax.set_yscale("log"); ax.set_ylim(fmin, fmax); ax.set_yticks([50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]); ax.set_yticklabels("50 100 200 500 1k 2k 5k 10k 20k".split())
    return im


def texture(E, k):
    """Texture inside single 0.68 s windows, freed from the slow swell of the turns (each envelope compressed, detrended, divided by its
    mean): variation, skew, kurtosis, correlation between bands, modulation depth (%) per octave 2-4 .. 128-190 Hz."""
    k = np.flatnonzero(k); K = KEEP; x = np.stack([E[0, :, i * K:(i + 1) * K] for i in k]).astype(np.float64)
    x = (x + 1e-7) ** 0.3; m = x.mean(2, keepdims=True); j = np.arange(K) - (K - 1) / 2
    x = (x - m - (x @ j / np.sum(j * j))[..., None] * j) / m; s2 = (x ** 2).mean(2)
    fr = np.arange(K // 2) * 375 / K; ed = [2, 4, 8, 16, 32, 64, 128, 190]; w = np.sqrt(8 / 3) * (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(K) / K))
    A = np.abs(np.fft.rfft(x * w, axis=2)[..., :K // 2]) ** 2 * 2 / K / K
    z = x / np.sqrt(s2)[..., None]
    return dict(n=len(k), cv=np.sqrt(s2).mean(0), skew=((x ** 3).mean(2) / s2 ** 1.5).mean(0), kurt=((x ** 4).mean(2) / s2 ** 2).mean(0),
                xc=[float(np.mean(z[:, :B - o] * z[:, o:])) for o in (1, 2, 4, 8, 16)],
                mod=np.stack([100 * np.sqrt(A[..., (fr >= a) & (fr < b)].sum(2).mean(0)) for a, b in zip(ed[:-1], ed[1:])], 1))


def ftex(o, lab):
    p = lambda a, k=2: " ".join(("%." + str(k) + "f") % v for v in a)
    print("%s (%d windows)\n  cv   %s\n  skew %s\n  kurt %s\n  xc   %s" % (lab, o["n"], p(o["cv"][1::3]), p(o["skew"][1::3]), p(o["kurt"][1::3]), p(o["xc"])))
    for b in (4, 10, 16, 22, 28):
        print("  mod %5d: %s" % (FC[b], p(o["mod"][b], 1)))


def cochleagram(x, png, segs, lo=-67, hi=-14, width=1024, h=180):
    """The same picture __draw() makes of real footage in the browser: 32 ERB bands from 40 Hz to 12 kHz, a few milliseconds per column."""
    from matplotlib import colormaps
    from PIL import Image
    E, _, T = envelopes(x); t = (T[:, None] - NB / 2 / SR + NB / 4 / SR + (np.arange(KEEP) + 0.5) / 375).ravel(); rows = []
    for a, b in segs:
        k = np.clip(((t - a) / (b - a) * width).astype(int), -1, width); g = np.zeros((B, width)); c = np.zeros(width) + 1e-9
        i = np.flatnonzero((t >= a) & (t < b) & (k < width)); np.add.at(c, k[i], 1)
        for q in range(B):
            np.add.at(g[q], k[i], E[0, q, i].astype(np.float64) ** 2)
        d = 10 * np.log10(g / c / 2 + 1e-14); im = (colormaps["magma"](np.clip((d[::-1] - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
        rows += [np.repeat(im, int(round(h / B)) , 0), np.zeros((4, width, 3), np.uint8)]
    Image.fromarray(np.concatenate(rows[:-1])).save(os.path.join(OUT, png))


def fmt(o):
    p = lambda a, k=1: " ".join(("%." + str(k) + "f") % v for v in a)
    print("  sec %.1f  lvl %s  wind %s  snow %s  xc %s" % (o["sec"], o["lvl"], o["wind"], o["snow"], p(o["xc"], 2)))
    print("  third", p(o["third"], 0)); print("  coh  ", p(o["coh"][::2], 2)); print("  ild  ", p(o["ild"][::3], 1))
    e = o["env"]; print("  cv   ", p(e[::3, 2], 2)); print("  skew ", p(e[::3, 3], 2)); print("  kurt ", p(e[::3, 4], 1))
    print("  mod  ", " | ".join(p(m, 2) for m in o["mod"][1::6]))


def report(x, name, marks=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    fig, ax = plt.subplots(4, 1, figsize=(19, 14), sharex=True, gridspec_kw=dict(height_ratios=[3, 3, 1.5, 1.5]))
    for a, c, l in ((ax[0], 0, "left"), (ax[1], 1, "right")):
        spectrogram(a, x[c]); a.set_ylabel(l)
    t, m = D.loud_curve(x); ax[2].plot(t, m, "k", lw=1.2, label="momentary LUFS"); t, s = D.loud_curve(x, 3.0); ax[2].plot(t, s, "r", lw=1.5, label="short-term")
    ax[2].set_ylim(-60, -5); ax[2].legend(loc="lower right"); ax[2].grid(alpha=.3)
    from scipy.signal import butter, sosfilt
    for (lo, hi, c, l) in ((25, 200, "tab:blue", "25-200"), (200, 1200, "tab:green", "200-1200"), (1200, 12000, "tab:red", "1.2-12k")):
        y = sosfilt(butter(4, [lo, hi], "band", fs=SR, output="sos"), x, axis=1) ** 2
        k = int(.05 * SR); p = y.sum(0)[:y.shape[1] // k * k].reshape(-1, k).mean(1) / 2
        ax[3].plot((np.arange(len(p)) + .5) * .05, 10 * np.log10(p + 1e-14), c, lw=.9, label=l)
    ax[3].set_ylim(-75, -8); ax[3].legend(loc="lower right"); ax[3].grid(alpha=.3); ax[3].set_xlim(0, x.shape[1] / SR)
    for a in ax:
        for q in marks:
            a.axvline(q, color="c", lw=.5, alpha=.6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name + ".png"), dpi=80); plt.close(fig)


def check(x):
    """What can be verified without ears, for whenever the ride is baked again and the soundtrack rebuilt."""
    from audio.scene import Scene
    from scipy.ndimage import median_filter
    from scipy.signal import stft
    s = Scene(); ok = True

    def say(good, what):
        nonlocal ok; ok &= bool(good); print("  %-5s %s" % ("ok" if good else "LOOK", what))
    n = x.shape[1]; L = D.lufs(x); P = D.db(D.true_peak(x)); say(n == s.n, "length %.3f s" % (n / SR)); say(-18.2 < L < -15.8, "loudness %.1f LUFS" % L); say(P < -1.5, "true peak %.2f dBTP" % P)
    say(np.abs(x.mean(1)).max() < 1e-4, "DC %.0e" % np.abs(x.mean(1)).max()); say(np.abs(x[:, -48:]).max() < 1e-3 and np.abs(x[:, :48]).max() < 1e-2, "silent at both ends")
    q = SR // 10; f = -0.691 + 10 * np.log10((D.kweight(x.astype(np.float64)) ** 2).sum(0)[:n // q * q].reshape(-1, q).mean(1) + 1e-12); tf = (np.arange(len(f)) + .5) / 10
    m = lambda a, b, p=50: float(np.percentile(f[(tf >= a) & (tf <= b)], p)); ride = m(s.t_ride + 1, s.t_slash)
    say(m(0, s.t_push) < ride - 8 and m(s.t_stop + 1, s.dur - 1) < ride - 8, "arc (median, LUFS): ridge %.0f, riding %.0f, end %.0f" % (m(0, s.t_push), ride, m(s.t_stop + 1, s.dur - 1)))
    say(m(s.t_slash, s.t_stop, 95) >= m(s.t_ride + 1, s.t_slash, 97) - 0.5, "the slash is the biggest sound: %.1f against %.1f in the hardest turns" % (m(s.t_slash, s.t_stop, 95), m(s.t_ride + 1, s.t_slash, 97)))
    p = np.sqrt((D.filt(x, ("hp", 150)) ** 2).mean(0)[:n // 480 * 480].reshape(-1, 480).mean(1))
    for t0, _ in s.landings:
        i = int(t0 * 100); d = np.diff(np.log(p + 1e-6))[i - 15:i + 15]; e = (i - 15 + d.argmax() + 1) / 100 - t0; say(abs(e) < 0.035, "landing at %.3f s: sound within %.0f ms" % (t0, 1000 * abs(e)))
    d = np.abs(np.diff(x, axis=1)).max(0) / (np.sqrt(np.convolve((x ** 2).mean(0), np.ones(480) / 480, "same"))[1:] + 1e-3); say(d.max() < 7, "clicks: largest sample step %.1f x local rms at %.2f s" % (d.max(), d.argmax() / SR))
    bal = 10 * np.log10((x[0] ** 2).mean() / (x[1] ** 2).mean()); say(abs(bal) < 1.5, "balance left/right %+.1f dB" % bal)
    k = D.kweight(x.astype(np.float64)); mono = 10 * np.log10((((k[0] + k[1]) / 2) ** 2).mean() / (k ** 2).mean()); say(mono > -3, "mono sum loses %.1f dB" % -mono)
    fr, t, S = stft(x.mean(0), SR, nperseg=8192, noverlap=7168); X = 10 * np.log10(np.abs(S) ** 2 + 1e-16); X = X - median_filter(X, (41, 1)); X[(fr < 200) | (fr > 12000)] = 0
    r = np.minimum.reduce([X[:, i:X.shape[1] - 5 + i] for i in range(6)]).max(0); bird = np.zeros(len(r), bool)
    for c in s.ev.get("chickadee", []):
        bird |= (t[:len(r)] > c - .3) & (t[:len(r)] < c + 1.8)
    i = np.where(bird, 0, r).argmax(); say(r[i] < 16, "no stray whistles: strongest tone outside the bird %.0f dB above its neighbours at %.2f s" % (r[i], t[i]))
    print("all ok" if ok else "something to look at")


def main():
    a = [q for q in sys.argv[1:] if not q.startswith("--")]
    path = a[0] if a else os.path.join(ROOT, "out", "audio.wav"); x = D.read_wav(path)
    name = os.path.splitext(os.path.basename(path))[0]
    te = np.load(os.path.join(ROOT, "assets", "telemetry.npz")); ev = json.load(open(os.path.join(ROOT, "assets", "events.json")))
    marks = list(te["landings"][:, 0]) + list(te["takeoffs"]) + [b["t"] for b in ev["branch_dumps"]] + ev["chickadee"] + [float(te["t_slash"])]
    report(x, name, marks)
    print(name, "integrated %.2f LUFS, true peak %.2f dBTP, DC %s" % (D.lufs(x), D.db(D.true_peak(x)), x.mean(1)))
    E, P, T = envelopes(x)
    for lab, u, v in (("ridge", 0, 3.3), ("open face", 6.6, 16), ("trees", 16, 24.4), ("deep trees", 25.6, 32.6), ("end", 35, 39.3)):
        print(lab); fmt(stats(E, P, T, u, v))
    print("riding, quiet fifth"); print("  third", " ".join("%.0f" % v for v in stats(E, P, T, sel=loud_split(E, P, T, 6.6, 32.6, 0, .2))["third"]))
    print("riding, loud fifth"); print("  third", " ".join("%.0f" % v for v in stats(E, P, T, sel=loud_split(E, P, T, 6.6, 32.6, .8, 1))["third"]))
    print("checks"); check(x)


if __name__ == "__main__":
    main()
