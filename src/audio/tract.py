"""Breath as physics: noise blown through a tube of 24 slices from the glottis to the lips (Kelly and Lochbaum's vocal tract).
The shape of the tube gives a breath its human colour; it moves while the air flows, so no two breaths have the same one."""
import numpy as np
from numba import njit
from audio import dsp as D

# Cross-sections in cm2 from the glottis to the lips, 7.3 mm apart (one sample at 48 kHz in warm air)
SHAPE = {
    "hah": [0.9, 0.8, 1.0, 1.5, 2.0, 2.1, 1.9, 1.7, 1.6, 1.7, 1.9, 2.3, 2.9, 3.6, 4.3, 5.0, 5.5, 5.9, 6.1, 6.0, 5.6, 5.2, 5.0, 5.0],
    "huh": [0.9, 0.9, 1.2, 1.8, 2.4, 2.7, 2.8, 2.7, 2.6, 2.6, 2.7, 2.9, 3.1, 3.3, 3.5, 3.7, 3.8, 3.9, 3.9, 3.7, 3.4, 3.1, 2.9, 2.8],
    "hoo": [0.9, 0.9, 1.3, 2.0, 2.8, 3.3, 3.5, 3.4, 3.1, 2.8, 2.6, 2.6, 2.8, 3.2, 3.7, 4.2, 4.5, 4.6, 4.3, 3.6, 2.6, 1.7, 1.2, 1.0],
    "hih": [1.7, 1.6, 1.9, 2.7, 3.6, 4.2, 4.4, 4.2, 3.7, 3.0, 2.3, 1.8, 1.5, 1.4, 1.4, 1.5, 1.7, 2.0, 2.3, 2.5, 2.4, 2.1, 1.9, 1.9],
    "heh": [1.3, 1.3, 1.7, 2.6, 3.7, 4.6, 5.1, 5.2, 4.8, 4.0, 3.1, 2.3, 1.7, 1.3, 1.1, 1.05, 1.15, 1.4, 1.8, 2.3, 2.8, 3.2, 3.4, 3.5],
    "haw": [0.9, 0.8, 0.8, 0.9, 1.1, 1.3, 1.5, 1.8, 2.3, 3.0, 3.8, 4.7, 5.6, 6.3, 6.8, 7.0, 6.9, 6.5, 5.8, 4.9, 3.9, 3.1, 2.6, 2.4],
    "nose": [1.4, 1.3, 1.6, 2.2, 2.8, 3.0, 2.7, 2.1, 1.5, 1.3, 1.6, 2.1, 2.5, 2.7, 2.7, 2.6, 2.3, 2.0, 1.7, 1.3, 0.9, 0.6, 0.55, 0.7],
}


@njit(fastmath=True, cache=True)
def _tube(gl, mo, pos, R, step, rg, out):
    n = len(gl); N = R.shape[1] + 1; f = np.zeros(N); b = np.zeros(N); lp = 0.0; old = 0.0; loss = 0.9965
    for i in range(n):
        k = min(i // step, R.shape[0] - 2); u = i / step - k
        end = f[N - 1] + mo[i] * 0.5 * (pos == N - 1); lp += 0.62 * (end - lp); back = -0.90 * lp
        p = end + back; out[i] = p - 0.93 * old; old = p              # what leaves the lips is heard as its rate of change
        first = gl[i] + (rg[k] + (rg[k + 1] - rg[k]) * u) * b[0]
        x = f[0]
        for j in range(N - 1):
            r = R[k, j] + (R[k + 1, j] - R[k, j]) * u; d = r * (x - b[j + 1]); y = f[j + 1]
            f[j + 1] = (x + d) * loss; b[j] = (b[j + 1] + d) * loss; x = y
            if j == pos:                                              # turbulence at a narrow place pushes both ways
                f[j + 1] += mo[i]; b[j] -= mo[i]
        f[0] = first; b[N - 1] = back


def blow(gl, mo, pos, shapes, times, open_=0.28, size=1.0):
    """gl, mo: noise at the glottis and at slice `pos`; shapes: names or mixes at `times` (s); open_: how much a wave comes back from
    the glottis (0 = wide open); size: length of this person's tract relative to 17.5 cm."""
    n = len(gl); step = 240; k = n // step + 2; t = np.arange(k) * step / D.SR
    A = np.log(np.stack([np.asarray(SHAPE[q], float) if isinstance(q, str) else sum(w * np.asarray(SHAPE[z], float) for z, w in q.items()) for q in shapes]))
    x = np.linspace(0, 23, 24); A = np.stack([np.interp(x / size if size > 1 else x * 1.0, x, a) for a in A])
    A = np.exp(np.stack([np.interp(t, times, A[:, j]) for j in range(24)], 1)); R = (A[:, :-1] - A[:, 1:]) / (A[:, :-1] + A[:, 1:])
    out = np.zeros(n); _tube(np.asarray(gl, np.float64), np.asarray(mo, np.float64), pos, R, step, np.full(k, float(open_)), out)
    return out


def pulses(name, n, f0, breathy=0.5):
    """Vocal folds that hardly meet: soft, uneven pulses. f0 in Hz per sample; the body of a grunt, never a sung tone."""
    m = n // D.STEP + 2; j = D.upsample(D.fluct(name + "/j", 2, 60, 0.6, m)[0], n); a = D.upsample(D.fluct(name + "/a", 5, 90, 0.4, m)[0], n)
    ph = np.cumsum(f0 * (1 + 0.035 * j)) / D.SR; u = ph - np.floor(ph); q = 0.72
    x = np.where(u < q, np.sin(np.pi * np.clip(u / q, 0, 1)) ** 2 * (0.6 + 0.8 * u / q), 0.0); x = np.diff(x, prepend=0.0) * 30.0
    return x * (1 + 0.22 * a)
