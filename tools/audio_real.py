"""Is our soundtrack inside the spread of real helmet camera recordings?

  python tools/audio_real.py [wav=out/audio.wav]                                      against the stored numbers of 16 real clips
  python tools/audio_real.py <real_a.json> [<real_b.json> ...] [wav=out/audio.wav]    against raw windows

Each json holds 0.68 s windows of a real recording: third-octave levels, and per
ERB band the variation, skew, kurtosis, modulation and correlation of the envelope. Windows are grouped into clips of one recording.
Every clip is compared with all the other clips: how many standard deviations (between real clips) it lies from their mean, per family
of measures. Our film is measured the same way. Numbers like those of a real clip = these measures cannot tell it from a real one."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audio_analyze as A          # noqa: E402

ED = [2, 4, 8, 16, 32, 64, 128, 190]


def ours(path):
    x = A.D.read_wav(path); E, P, T = A.envelopes(x); K, B = A.KEEP, A.B; W = []
    j = np.arange(K) - (K - 1) / 2; w = np.sqrt(8 / 3) * (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(K) / K)); fr = np.arange(K // 2) * 375 / K
    for i in range(len(T)):
        e = E[0, :, i * K:(i + 1) * K].astype(np.float64); y = (e + 1e-7) ** 0.3; m = y.mean(1, keepdims=True)
        y = (y - m - (y @ j / np.sum(j * j))[:, None] * j) / m; s2 = (y ** 2).mean(1); z = y / np.sqrt(s2)[:, None]
        S = np.abs(np.fft.rfft(y * w, axis=1)[:, :K // 2]) ** 2 * 2 / K / K; S[:, 0] = 0
        W.append(dict(t=T[i], third=10 * np.log10(P[i, :, :2].mean(1) + 1e-14), lev=10 * np.log10((e ** 2).mean(1) + 1e-14), cv=np.sqrt(s2), sk=(y ** 3).mean(1) / s2 ** 1.5, ku=(y ** 4).mean(1) / s2 ** 2,
                      mod=[[100 * np.sqrt(S[b][(fr >= a) & (fr < c)].sum()) for a, c in zip(ED[:-1], ED[1:])] for b in range(4, B, 6)],
                      xc=[(z[:, :][:B - o] * z[o:]).mean(1).sum() / (B - o) for o in (1, 2, 4, 8, 16)]))
    return W


def families(w):
    """One window as a dict of feature vectors, free of the recording level."""
    th = np.asarray(w["third"], float); p = 10 * np.log10(np.sum(10 ** (th[2:27] / 10)))
    return dict(spectrum=th[2:27] - p, variation=np.log(np.asarray(w["cv"], float)), skew=np.asarray(w["sk"], float), kurtosis=np.log(np.asarray(w["ku"], float)),
                rhythm=np.log(np.asarray(w["mod"], float).ravel() + 0.2), bands=np.asarray(w["xc"], float))


def snow(w):
    """Level of the snow range, to pick the windows in which somebody is riding."""
    return 10 * np.log10(np.sum(10 ** (np.asarray(w["lev"], float)[12:27] / 10)))


def clips(W, gap=20.0, n_min=25):
    """Split at jumps in time; keep the louder two thirds of each clip (riding, not waiting)."""
    out, cur = [], [W[0]]
    for a, b in zip(W[:-1], W[1:]):
        if abs(b["t"] - a["t"]) > gap:
            out.append(cur); cur = []
        cur.append(b)
    out.append(cur); res = []
    for c in out:
        c = c[1:]
        if len(c) < n_min:
            continue
        s = np.array([snow(w) for w in c]); res.append([w for w, q in zip(c, s) if q >= np.quantile(s, 0.33)])
    return res


REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_real_ref.json")       # mean and spread of 16 real clips (2 films, 24/12 2026)


def against_ref(wav):
    """How far our film lies from the middle of the 16 real clips, in standard deviations between them. Real clips themselves: 0.4 - 1.7 over all, median 0.75."""
    R = json.load(open(REF)); W = [w for w in ours(wav) if 6.6 < w["t"] < 32.6]; s = np.array([snow(w) for w in W]); W = [w for w, q in zip(W, s) if q >= np.quantile(s, 0.33)]; tot = []
    for k, (m, sd) in R.items():
        m, sd = np.array(m), np.array(sd); sd = np.sqrt(sd ** 2 + 0.15 * np.mean(sd ** 2)); z = (np.mean([families(w)[k] for w in W], 0) - m) / sd; tot.append(np.sqrt(np.mean(z ** 2)))
        print("%-10s %.2f  " % (k, tot[-1]), " ".join("%.1f" % v for v in z))
    print("all %.2f" % np.mean(tot))


def main():
    wav = "out/audio.wav"; C, names = [], []
    if not [a for a in sys.argv[1:] if not a.startswith("wav=")]:
        return against_ref(next((a[4:] for a in sys.argv[1:] if a.startswith("wav=")), wav))
    for a in sys.argv[1:]:
        if a.startswith("wav="):
            wav = a[4:]; continue
        for c in clips(json.load(open(a))):
            C.append({k: np.mean([families(w)[k] for w in c], 0) for k in families(c[0])}); names.append("%s %4.0f s" % (os.path.basename(a)[:12], c[0]["t"]))
    W = [w for w in ours(wav) if 6.6 < w["t"] < 32.6]; s = np.array([snow(w) for w in W]); W = [w for w, q in zip(W, s) if q >= np.quantile(s, 0.33)]
    O = {k: np.mean([families(w)[k] for w in W], 0) for k in families(W[0])}; F = list(O)
    print("%-22s" % "distance (sd)", "".join("%11s" % f for f in F), "      all")

    def row(x, rest, label):
        r = []
        for f in F:
            M = np.stack([c[f] for c in rest]); sd = np.sqrt(M.var(0, ddof=1) + (0.15 * M.var(0, ddof=1).mean())); r.append(np.sqrt(np.mean(((x[f] - M.mean(0)) / sd) ** 2)))
        print("%-22s" % label, "".join("%11.2f" % v for v in r), "%9.2f" % np.mean(r)); return r
    R = [row(c, C[:i] + C[i + 1:], n) for i, (c, n) in enumerate(zip(C, names))]; R = np.array(R)
    print("%-22s" % "real, middle", "".join("%11.2f" % v for v in np.median(R, 0)), "%9.2f" % np.median(R.mean(1)))
    print("%-22s" % "real, largest", "".join("%11.2f" % v for v in R.max(0)), "%9.2f" % R.mean(1).max())
    r = np.array(row(O, C, "OUR FILM"))
    print("our rank among %d real clips (1 = most typical): " % len(C) + "  ".join("%s %d" % (f, 1 + int((R[:, i] < r[i]).sum())) for i, f in enumerate(F)) + "  all %d" % (1 + int((R.mean(1) < r.mean()).sum())))
    np.set_printoptions(precision=1, suppress=True, linewidth=200)
    M = {f: np.stack([c[f] for c in C]) for f in F}
    for f in F:
        print(f, "ours - real mean, in sd:", ((O[f] - M[f].mean(0)) / np.sqrt(M[f].var(0, ddof=1) + 0.15 * M[f].var(0, ddof=1).mean()))[:35])


if __name__ == "__main__":
    main()
