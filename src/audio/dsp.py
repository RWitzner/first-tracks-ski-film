"""DSP toolbox of the soundtrack: noise banks, turbulence statistics, grains, a simple head, rooms, loudness.
Only numpy, scipy and numba. Everything is deterministic: random streams are seeded by name.

Levels: a layer is designed as third-octave levels in dBFS (mean square), the same unit the reference study uses."""
import json
import math
import os
import zlib
import numpy as np
import scipy.fft as sf
from numba import njit, prange
from scipy.signal import lfilter, oaconvolve, resample_poly

SR = 48000
CR = 1000                       # control rate for all envelopes
STEP = SR // CR
C_AIR = 325.0                   # speed of sound at -12 C
HEAD = 0.0925                   # head radius with a hood and helmet padding, metres
WORK = 4                        # FFT threads


def rng(name):
    return np.random.default_rng(zlib.crc32(name.encode()))


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-9))


def lin(d):
    return 10.0 ** (np.asarray(d) / 20.0)


def smooth(a, b, x):
    u = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


# --- band noise ---------------------------------------------------------------------------------------------------
class Bank:
    """Third-octave filters (raised cosine on a log scale) that add up to exactly 1, so one gain curve per band is a
    clean time-varying filter. The first band reaches down to 0 Hz, the last one up to 24 kHz."""

    def __init__(self, n, lo=-16, hi=13):
        self.n = sf.next_fast_len(n + SR // 2, real=True)
        self.fc = 1000.0 * 2.0 ** (np.arange(lo, hi + 1) / 3.0)
        self.nb = len(self.fc)
        f = sf.rfftfreq(self.n, 1 / SR)
        self.u = 3.0 * np.log2(np.maximum(f, 1e-3) / 1000.0) - lo
        self.f = f
        # gain that turns unit white noise into 0 dBFS per third octave
        self.unit = np.sqrt(SR / 2 / (0.2316 * self.fc)).astype(np.float32)

    def span(self, b):
        lo = 0 if b == 0 else int(np.searchsorted(self.u, b - 1))
        hi = len(self.u) if b == self.nb - 1 else int(np.searchsorted(self.u, b + 1))
        w = np.cos(0.5 * np.pi * np.clip(np.abs(self.u[lo:hi] - b), 0, 1)) ** 2
        if b == 0:
            w[self.u[lo:hi] < 0] = 1
        if b == self.nb - 1:
            w[self.u[lo:hi] > b] = 1
        return lo, hi, w.astype(np.float32)

    def white(self, name):
        x = rng(name).standard_normal(self.n, dtype=np.float32)
        return sf.rfft(x, workers=WORK)

    def band(self, W, b):
        lo, hi, w = self.span(b)
        X = np.zeros(len(self.u), np.complex64)
        X[lo:hi] = W[lo:hi] * w
        return sf.irfft(X, self.n, workers=WORK)


@njit(fastmath=True, parallel=True, cache=True)
def mac(out, x, g, step):
    """out += x * g, g given at the control rate, linear in between."""
    n = min(len(out), (len(g) - 1) * step)
    for k in prange((n + step - 1) // step):
        a = g[k]; d = (g[k + 1] - a) / step
        if a == 0.0 and d == 0.0:
            continue
        for i in range(step):
            j = k * step + i
            if j < n:
                out[j] += x[j] * (a + d * i)


def upsample(g, n):
    return np.interp(np.arange(n) * (CR / SR), np.arange(len(g)), g).astype(np.float32)


def shape(bank, pts):
    """Third-octave spectrum (dB) from (Hz, dB) points, interpolated on a log frequency axis."""
    f, d = zip(*pts)
    return np.interp(np.log(bank.fc), np.log(f), d)


def render(bank, n, L, R, name, coh=0.0, delay=None):
    """Band noise with gain curves L, R (bands x control samples, amplitude per third octave). coh: share of the noise that both
    ears have in common (per band or one number); delay = (dl, dr) in seconds at the control rate for that common part."""
    coh = np.broadcast_to(np.asarray(coh, np.float64), (bank.nb,))
    WC = bank.white(name + "/c") if coh.max() > 0 else None
    WL, WR = (bank.white(name + "/l"), bank.white(name + "/r")) if coh.min() < 1 else (None, None)
    out = np.zeros((2, n), np.float32); com = np.zeros((2, n), np.float32)
    for b in range(bank.nb):
        gl = np.asarray(L[b], np.float32) * bank.unit[b]; gr = np.asarray(R[b], np.float32) * bank.unit[b]
        if max(np.abs(gl).max(), np.abs(gr).max()) < 1e-7:
            continue
        if coh[b] > 0:
            x = bank.band(WC, b); s = np.float32(math.sqrt(coh[b]))
            mac(com[0], x, gl * s, STEP); mac(com[1], x, gr * s, STEP)
        if coh[b] < 1:
            s = np.float32(math.sqrt(1 - coh[b]))
            mac(out[0], bank.band(WL, b), gl * s, STEP); mac(out[1], bank.band(WR, b), gr * s, STEP)
    if delay is not None:
        com = np.stack([vdelay(com[0], delay[0]), vdelay(com[1], delay[1])])
    return out + com


# --- turbulence -----------------------------------------------------------------------------------------------------
def fluct(name, f0, f1, slope, n, rate=CR, rows=1, corr=0.0, warp=None):
    """Unit-variance Gaussian fluctuations whose spectrum falls as f^-slope between f0 and f1 (rows x n).
    corr: correlation between neighbouring rows. warp: positions (in units of 1/rate) to read the noise at, e.g. the way
    travelled over the snow, so that texture frozen in space is heard faster at speed."""
    g = rng(name)
    m = n if warp is None else int(np.ceil(np.max(warp))) + 4
    M = sf.next_fast_len(int(m * 1.1) + 64, real=True)
    f = sf.rfftfreq(M, 1 / rate)
    a = np.where((f >= f0 * 0.5) & (f <= f1 * 2), np.maximum(f, 1e-9) ** (-slope / 2), 0.0)
    a *= smooth(f0 * 0.5, f0, f) * (1 - smooth(f1, f1 * 2, f))
    z = g.standard_normal((rows, M // 2 + 1)) + 1j * g.standard_normal((rows, M // 2 + 1))
    if corr > 0:
        for r in range(1, rows):
            z[r] = corr * z[r - 1] + math.sqrt(1 - corr * corr) * z[r]
    x = sf.irfft(z * a, M, axis=1)
    x /= 2 * math.sqrt(np.sum(a * a)) / M
    if warp is not None:
        i = np.floor(warp).astype(np.int64); u = warp - i
        return x[:, i] * (1 - u) + x[:, i + 1] * u
    return x[:, :n]


def bursts(name, rate, fall, share, size=0.6, rise=0.006):
    """Amplitude envelope (mean square 1) of a material that gives way in small, sudden clumps: Poisson events (rate per second,
    control-rate curve), each a quick swell of power decaying over `fall` seconds; `share` of the power comes in the clumps."""
    n = len(rate); g = rng(name); t = poisson(name + "/t", rate); e = np.zeros(n + 1)
    w = np.exp(g.normal(0, size, len(t)) - size * size / 2) / np.maximum(np.interp(t, np.arange(n) / CR, rate), 1e-3)
    np.add.at(e, np.clip((t * CR).astype(int), 0, n), w * CR)
    k = np.arange(int(CR * (rise * 4 + fall * 8))) / CR
    h = (1 - np.exp(-k / rise)) * np.exp(-k / fall); h /= h.sum()
    e = oaconvolve(e, h)[:n]
    return np.sqrt(np.where(rate > 0.5, 1 - share + share * e, 1.0))


def crumble(name, rate, dur, size=0.6, rise=0.4):
    """Amplitude envelope (mean square 1) of a crowd of small, soft grains: `rate` per second (curve), each one swelling and fading within
    `dur` seconds. Many overlap, so the sound is granular without any hard edge. size: spread of their weights in nepers."""
    n = len(rate); E = Events(name + "/t", rate); t = E.t; e = np.zeros(n + 2)
    w = np.exp(E.marks(name, lambda g, k: g.normal(0, size, k)) - size * size / 2) / np.maximum(np.interp(t, np.arange(n) / CR, rate), 1e-3) * CR
    i = np.clip((t * CR).astype(int), 0, n - 1); u = t * CR - i
    np.add.at(e, i, w * (1 - u)); np.add.at(e, i + 1, w * u)
    k = (np.arange(max(int(np.ceil(dur * CR)), 2)) + 0.5) / max(np.ceil(dur * CR), 2)
    h = np.where(k < rise, np.sin(0.5 * np.pi * k / rise) ** 2, np.cos(0.5 * np.pi * (k - rise) / (1 - rise)) ** 2); h /= h.sum()
    e = np.maximum(oaconvolve(e, h)[:n], 0)
    return np.sqrt(np.where(rate > 0.5, e, 1.0))


def cap(m, top=2.4):
    """Rounds off the rarest peaks of an envelope (top = amplitude ceiling relative to rms 1)."""
    return m / (1 + (np.abs(m) / top) ** 6) ** (1 / 6)


def soft(x, up=4.0, down=8.0):
    """Keeps a swing in dB within bounds without corners: it may sink further than it may rise, so that nothing jumps out as a blow."""
    return np.where(x > 0, up * np.tanh(x / up), down * np.tanh(x / down))


def tame(x, hit=6.6, foot=3.0, keep=0.25, lo=150.0, hi=1500.0, win=0.010, around=0.36):
    """Now and then chance piles all the bands of a noise into one hard knock, like a blow on something hollow. Such a peak (more than `hit` dB above what is
    around it) is folded down towards `foot` dB, `keep` of it is left; everything else stays as rough as it was."""
    from scipy.ndimage import gaussian_filter1d, label, maximum, median_filter
    from scipy.signal import butter, sosfiltfilt
    y = sosfiltfilt(butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), x.mean(0)); h = np.hanning(int(win * SR) | 1)
    d = 10 * np.log10(np.maximum(oaconvolve(y * y, h / h.sum(), mode="same"), 1e-14))[::SR // CR]; r = d - median_filter(d, int(around * CR) | 1)
    r = np.where(d > d.max() - 45, r, 0.0); g, k = label(r > foot); top = np.r_[0.0, maximum(r, g, np.arange(1, k + 1))][g]
    cut = gaussian_filter1d(np.where(top > hit, (keep - 1) * (r - foot), 0.0), 2.0)
    return (x * upsample(lin(cut), x.shape[1])).astype(np.float32)


def gusty(z, k=0.25):
    """Leans a Gaussian fluctuation upwards: long quiet stretches, now and then a real push. Still zero mean, unit variance."""
    return (z + k * (z * z - 1)) / math.sqrt(1 + 2 * k * k)


# --- head -------------------------------------------------------------------------------------------------------------
def ears(d):
    """Direction (…, 3) in the head frame (X right, Y front, Z up) -> per-ear delay (s) and cosine of incidence."""
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
    s = np.clip(d[..., 0], -1, 1)
    lat = np.arcsin(s)
    itd = HEAD / C_AIR * (lat + s)                         # > 0: the right ear leads
    return np.maximum(itd, 0), np.maximum(-itd, 0), s      # delay left, delay right, sine of the lateral angle


def shadow(f, s, side):
    """Head shadow magnitude at frequency f for lateral sine s; side = -1 left ear, +1 right ear (Brown and Duda)."""
    inc = np.degrees(np.arccos(np.clip(s * side, -1, 1)))
    a = 1.05 + 0.95 * np.cos(np.radians(inc * 180.0 / 150.0))
    x = np.asarray(f) / (2 * C_AIR / HEAD / (2 * np.pi))
    return np.sqrt((1 + (a * x) ** 2) / (1 + x * x))


def shadow_bands(bank, s):
    """Gains (nb x n) for both ears from a lateral-sine curve at the control rate."""
    f = bank.fc[:, None]
    return shadow(f, s[None], -1), shadow(f, s[None], 1)


@njit(fastmath=True, parallel=True, cache=True)
def _vdelay(x, d, step, out):
    n = len(x); m = len(d) - 1
    for i in prange(n):
        k = i // step
        if k >= m:
            k = m - 1
        u = (i - k * step) / step
        p = i - (d[k] + (d[k + 1] - d[k]) * u)
        j = int(math.floor(p)); a = p - j
        if j < 1 or j > n - 3:
            continue
        # four-point Lagrange
        c0 = -a * (a - 1) * (a - 2) / 6; c1 = (a + 1) * (a - 1) * (a - 2) / 2
        c2 = -(a + 1) * a * (a - 2) / 2; c3 = (a + 1) * a * (a - 1) / 6
        out[i] = c0 * x[j - 1] + c1 * x[j] + c2 * x[j + 1] + c3 * x[j + 2]


def vdelay(x, d):
    """Time-varying delay; d in seconds at the control rate."""
    out = np.zeros_like(x)
    _vdelay(x, (np.asarray(d) * SR).astype(np.float64), STEP, out)
    return out


# --- grains -----------------------------------------------------------------------------------------------------------
@njit(fastmath=True, cache=True)
def _grains(L, R, t, a, f, tau, att, ph, gl, gr, dl, dr, sr):
    n = L.shape[0]
    for i in range(len(t)):
        w = 2 * math.pi * f[i] / sr
        r1 = math.exp(-1.0 / (tau[i] * sr)); r2 = math.exp(-1.0 / (att[i] * sr) - 1.0 / (tau[i] * sr))
        cw, sw = math.cos(w), math.sin(w)
        m = int(tau[i] * sr * 7.5) + 2
        for e in range(2):
            g = a[i] * (gl[i] if e == 0 else gr[i])
            if g == 0.0:
                continue
            p = (t[i] + (dl[i] if e == 0 else dr[i])) * sr
            k0 = int(math.ceil(p)); u = (k0 - p)
            e1 = math.exp(-u / (tau[i] * sr)); e2 = math.exp(-u / (att[i] * sr) - u / (tau[i] * sr))
            c = math.cos(ph[i] + w * u); s = math.sin(ph[i] + w * u)
            o = L if e == 0 else R
            for j in range(m):
                k = k0 + j
                if 0 <= k < n:
                    o[k] += g * (e1 - e2) * s
                e1 *= r1; e2 *= r2
                c, s = c * cw - s * sw, s * cw + c * sw


def grains(n, t, amp, f, tau, dirs=None, att=None, ph=None, name="grains", width=None):
    """Adds up tiny damped impacts. t (s), amp, f (Hz), tau (s) per grain; dirs = (g, 3) directions in the head frame."""
    g = rng(name + "/ph")
    t = np.asarray(t, np.float64); k = len(t)
    L = np.zeros(n, np.float64); R = np.zeros(n, np.float64)
    if k == 0:
        return np.stack([L, R]).astype(np.float32)
    f = np.broadcast_to(np.asarray(f, np.float64), (k,)).copy(); tau = np.broadcast_to(np.asarray(tau, np.float64), (k,)).copy()
    f = np.clip(f, 20, 19000)
    att = 0.12 * tau if att is None else np.broadcast_to(np.asarray(att, np.float64), (k,)).copy()
    ph = g.uniform(0, 2 * np.pi, k) if ph is None else ph
    if dirs is None:
        gl = gr = np.ones(k); dl = dr = np.zeros(k)
    else:
        dl, dr, s = ears(np.asarray(dirs, np.float64))
        gl, gr = shadow(f, s, -1), shadow(f, s, 1)
    _grains(L, R, t, np.asarray(amp, np.float64), f, tau, np.maximum(att, 4e-6), ph, gl, gr, dl, dr, float(SR))
    return np.stack([L, R]).astype(np.float32)


RUN = FILM = 0          # scene.py sets them: the control step where the turns begin, and the number of steps in the whole film
KEPT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kept.json"), encoding="utf-8"))


class Events:
    """A Poisson process with a rate curve (events per second) at the control rate. What happens before the run has draws of its own, and
    kept.json says how many events each process had behind it at that point when the run was last judged by ear: so the start of the film can
    be changed without moving a single grain of the rest. t: all times; k: draws of the run, of which the first `gone` belong to that old start."""

    def __init__(self, name, rate):
        cum = np.concatenate([[0], np.cumsum(np.maximum(rate, 0)) / CR]); a = RUN if len(rate) == FILM else 0; at = np.arange(len(cum)) / CR
        c = KEPT.get(name, cum[a]) if a else 0.0; top = c + cum[-1] - cum[a]; g = rng(name); self.k = g.poisson(top); u = np.sort(g.uniform(0, top, self.k))
        self.gone = int(np.sum(u < c)); run = np.interp(u[self.gone:] - c + cum[a], cum, at); g = rng(name + " start")
        self.start = np.interp(np.sort(g.uniform(0, cum[a], g.poisson(cum[a]))), cum, at); self.t = np.r_[self.start, run]; self.run = run

    def marks(self, name, draw):
        """One number (or row) per event: draw(generator, how many)."""
        return np.concatenate([draw(rng(name + " start"), len(self.start)), draw(rng(name), self.k)[self.gone:]])


def poisson(name, rate):
    """Event times of a Poisson process with a rate curve (events per second) at the control rate."""
    return Events(name, rate).t


def pareto(g, k, alpha, top):
    """Impact sizes: many small, few big (power law with a ceiling), scaled to unit mean square."""
    u = g.uniform(0, 1, k)
    x = (1 - u * (1 - top ** -alpha)) ** (-1 / alpha)
    ms = np.mean(((1 - np.linspace(0, 1, 20001)[:-1] * (1 - top ** -alpha)) ** (-1 / alpha)) ** 2)
    return x / math.sqrt(ms)


# --- filters and space ------------------------------------------------------------------------------------------------
def biquad(kind, f, q=0.7071, gain=0.0):
    A = 10 ** (gain / 40); w = 2 * math.pi * f / SR; c, s = math.cos(w), math.sin(w); al = s / (2 * q)
    if kind == "lp":
        b = [(1 - c) / 2, 1 - c, (1 - c) / 2]; a = [1 + al, -2 * c, 1 - al]
    elif kind == "hp":
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]; a = [1 + al, -2 * c, 1 - al]
    elif kind == "bp":
        b = [al, 0, -al]; a = [1 + al, -2 * c, 1 - al]
    elif kind == "pk":
        b = [1 + al * A, -2 * c, 1 - al * A]; a = [1 + al / A, -2 * c, 1 - al / A]
    elif kind in ("ls", "hs"):
        k = 1 if kind == "ls" else -1; r = 2 * math.sqrt(A) * al
        b = [A * ((A + 1) - k * (A - 1) * c + r), k * 2 * A * ((A - 1) - k * (A + 1) * c), A * ((A + 1) - k * (A - 1) * c - r)]
        a = [(A + 1) + k * (A - 1) * c + r, -k * 2 * ((A - 1) + k * (A + 1) * c), (A + 1) + k * (A - 1) * c - r]
    b, a = np.array(b) / a[0], np.array(a) / a[0]
    return b, a


def filt(x, *stages):
    for kind, f, *rest in stages:
        b, a = biquad(kind, f, *rest)
        x = lfilter(b, a, x, axis=-1)
    return x.astype(np.float32)


def tvfilt(x, gain, nfft=1024):
    """Filter that changes with time. gain(f, t) -> linear gain for frames t (k, 1) and frequencies f (1, bins)."""
    x = np.atleast_2d(x); n = x.shape[1]; hop = nfft // 4; w = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nfft) / nfft)).astype(np.float32)
    k = n // hop + 5; f = np.fft.rfftfreq(nfft, 1 / SR); t = (np.arange(k) * hop - nfft + nfft / 2) / SR
    H = np.asarray(gain(f[None], np.clip(t, 0, n / SR)[:, None]), np.float32); out = np.zeros_like(x, dtype=np.float32)
    for c in range(len(x)):
        y = np.zeros((k + 4) * hop, np.float32); y[nfft:nfft + n] = x[c]
        F = np.lib.stride_tricks.sliding_window_view(y, nfft)[::hop][:k] * w
        F = sf.irfft(sf.rfft(F, axis=1, workers=WORK) * H, nfft, axis=1, workers=WORK) * (w / 2)
        z = np.zeros_like(y)
        for q in range(4):                                  # frames q, q + 4, ... do not overlap
            a = F[q::4].ravel(); z[q * hop:q * hop + len(a)] += a
        out[c] = z[nfft:nfft + n]
    return out


def conv(x, h):
    """Stereo or mono x with a stereo impulse response, length of x."""
    x = np.atleast_2d(x)
    return np.stack([oaconvolve(x[min(i, len(x) - 1)], h[i])[:x.shape[1]] for i in range(2)]).astype(np.float32)


# --- loudness and the master ----------------------------------------------------------------------------------------------
_K = (([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585]),
      ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]))       # BS.1770 at 48 kHz


def kweight(x):
    y = np.asarray(x, np.float64)
    for b, a in _K:
        y = lfilter(b, a, y, axis=-1)
    return y


def loud_curve(x, win=0.4, hop=0.1):
    y = kweight(x); p = np.concatenate([[0], np.cumsum(np.sum(y * y, 0))])
    w, h = int(win * SR), int(hop * SR)
    i = np.arange(0, x.shape[1] - w + 1, h)
    return (i + w / 2) / SR, -0.691 + 10 * np.log10(np.maximum((p[i + w] - p[i]) / w, 1e-12))


def lufs(x):
    _, m = loud_curve(x)
    p = 10 ** ((m + 0.691) / 10)
    g = m > -70
    rel = -0.691 + 10 * np.log10(p[g].mean()) - 10
    return -0.691 + 10 * np.log10(p[g & (m > rel)].mean())


def true_peak(x):
    return max(float(np.abs(resample_poly(c.astype(np.float64), 4, 1)).max()) for c in np.atleast_2d(x))


def limiter(x, ceiling_db=-1.8, look=0.004, release=0.12):
    """Look-ahead limiter on the 4x oversampled peak of both channels. Returns the audio and the gain curve."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    c = 10 ** (ceiling_db / 20)
    pk = np.zeros(x.shape[1])
    for ch in x:
        u = np.abs(resample_poly(ch.astype(np.float64), 4, 1))
        pk = np.maximum(pk, u[:4 * x.shape[1]].reshape(-1, 4).max(1))
    pk = maximum_filter1d(pk, 3)
    g = np.minimum(1.0, c / np.maximum(pk, 1e-9))
    w = int(look * SR) | 1
    g = minimum_filter1d(g, 2 * w + 1)
    g = _release(np.log(g), math.exp(-1 / (release * SR)))
    k = np.hanning(2 * w + 3)[1:-1]; k /= k.sum()
    g = np.exp(np.convolve(np.pad(g, w, mode="edge"), k, mode="valid"))
    return (x * g).astype(np.float32), g


@njit(cache=True)
def _release(g, r):
    o = np.empty_like(g); s = 0.0
    for i in range(len(g)):
        s = g[i] if g[i] < s else g[i] + (s - g[i]) * r
        o[i] = s
    return o


def agc(x, slope=0.5, knee=-17.5, attack=0.06, release=0.50):
    """Gain (dB, control rate) of a camera that turns itself down when it gets loud: `slope` of everything above `knee` (LUFS-like) is taken away,
    quickly down, slowly up again. Quiet places stay as quiet as they are."""
    y = kweight(x); p = (y ** 2).sum(0); m = x.shape[1] // STEP + 1; c = np.concatenate([[0.0], np.cumsum(p, dtype=np.float64)]); i = np.arange(m) * STEP
    a, b = np.clip(i - 2400, 0, len(p)), np.clip(i + 2400, 1, len(p)); lv = -0.691 + 10 * np.log10((c[b] - c[a]) / np.maximum(b - a, 1) + 1e-9)
    over = _follow(np.logaddexp(0, (lv - knee) / 1.5) * 1.5, 1 - math.exp(-1 / (attack * CR)), 1 - math.exp(-1 / (release * CR)))
    return -slope * over


@njit(cache=True)
def _follow(d, up, dn):
    o = np.empty_like(d); s = d[0]
    for i in range(len(d)):
        s += (d[i] - s) * (up if d[i] > s else dn); o[i] = s
    return o


def write_wav(path, x, name="dither"):
    """24-bit PCM with triangular dither."""
    import wave
    g = rng(name)
    y = np.asarray(x, np.float64).T * (2 ** 23 - 1)
    y = np.round(y + g.uniform(-0.5, 0.5, y.shape) + g.uniform(-0.5, 0.5, y.shape))
    i = np.clip(y, -2 ** 23, 2 ** 23 - 1).astype("<i4")
    raw = i.view(np.uint8).reshape(i.shape + (4,))[..., :3].tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(y.shape[1]); w.setsampwidth(3); w.setframerate(SR); w.writeframes(raw)


def read_wav(path):
    import wave
    with wave.open(path, "rb") as w:
        n, ch, sw = w.getnframes(), w.getnchannels(), w.getsampwidth(); raw = np.frombuffer(w.readframes(n), np.uint8)
    b = raw.reshape(n * ch, sw)
    v = np.zeros((n * ch, 4), np.uint8); v[:, 4 - sw:] = b
    return (v.view("<i4").reshape(n, ch).T / 2.0 ** 31).astype(np.float32)
