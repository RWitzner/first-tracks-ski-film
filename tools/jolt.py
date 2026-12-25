"""The small knocks a stabilised helmet camera lets through: a turn of the finished picture about the lens, which is exactly what a small turn of the head does.

  jolt.py curve                          the turns alone -> renders/jolt.npy (1200, 3): pitch (+ up), yaw (+ left), roll in degrees, in the middle of each picture
  jolt.py <from dir> <to dir> [a-b] [amount=1]   pictures without a knock are linked as they are

Knocks come where the skis meet something (they start at once and swing out in two or three beats), a fine rattle grows with speed and load, the two landings and the slash hit harder. Nothing in the air."""
import os, sys, numpy as np
N = 1200; FPS = 30.0; HZ = 1200; SHUT = 1 / 300
T = np.load("assets/telemetry.npz"); LAND = T["landings"][:, 0]; TAKE = np.ravel(T["takeoffs"]); STOP = 34.45
t = np.arange(int(N / FPS * HZ) + 1) / HZ


def step(a, b, x): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)


def band(lo, hi, seed):                                   # noise in one frequency band, rms 1
    r = np.random.default_rng(seed); f = np.fft.rfftfreq(len(t), 1 / HZ); F = (r.normal(size=len(f)) + 1j * r.normal(size=len(f))) * np.exp(-0.5 * (np.log2(np.maximum(f, 1e-3) / np.sqrt(lo * hi)) / (0.5 * np.log2(hi / lo))) ** 4)
    x = np.fft.irfft(F, len(t)); return x / x.std()


def curve(amount=1.0):
    q = lambda k: np.interp(t, T["t"], T[k])                                                                                    # noqa: E731
    air = np.interp(t, T["t"], (T["air"] > 0.02).astype(float)); on = 1 - np.clip(np.convolve(air, np.hanning(int(0.05 * HZ)) / np.hanning(int(0.05 * HZ)).sum(), "same"), 0, 1)
    v = q("speed"); load = np.clip(q("load"), 0, 2.5); ride = on * step(2.55, 3.2, t) * (1 - step(33.9, STOP, t)); start = 1 - step(4.0, 6.0, t)
    open_ = step(6.1, 7.0, t) * (1 - step(13.0, 16.0, t))                                                                       # on the open face the rig itself is too smooth: the trees need less
    env = ride * (0.35 + 0.65 * np.clip(v / 13, 0, 1.3)) * (0.55 + 0.45 * load) * (1 - 0.55 * start) * (1 + 0.5 * open_); S = np.zeros((len(t), 3))
    m = np.clip(0.9 + 0.75 * band(0.25, 0.8, 5), 0.15, 2.4)                                                                     # the ground is not equally rough everywhere
    for k, (p, y, r, lo, hi) in enumerate(((0.022, 0.010, 0.016, 4.0, 7.0), (0.007, 0.004, 0.005, 7.0, 11.0))):                 # fine rattle, degrees rms
        for a, g in enumerate((p, y, r)): S[:, a] += g * env * m * band(lo, hi, 100 + 10 * k + a)
    rg = np.random.default_rng(2612); s = 2.7                                                                                  # single knocks
    while s < 34.2:
        i = int(s * HZ); e = env[i] * m[i] ** 0.5; A = min(0.21 * np.exp(rg.normal(0, 0.55)), 0.60) * e; f = rg.uniform(2.3, 4.2); d = rg.uniform(0.10, 0.165); u = t - s; w = np.where(u > 0, np.exp(-u / d) * (1 - np.exp(-np.maximum(u, 0) / 0.030)) * np.sin(2 * np.pi * f * np.maximum(u, 0)), 0)
        S[:, 0] += -A * w; S[:, 1] += rg.normal(0, 0.18) * A * w; S[:, 2] += rg.normal(0, 0.40) * A * w; s += rg.gamma(2.2, 0.24)
    for (s, A, f, d) in ((LAND[0], 2.3, 2.6, 0.17), (LAND[1], 1.4, 3.0, 0.14)):                                                 # landings: the head goes on down, comes back past the middle
        u = np.maximum(t - s, 0); w = np.exp(-u / d) * np.sin(2 * np.pi * f * u); w /= w.max(); S[:, 0] -= A * w; S[:, 2] += 0.28 * A * np.exp(-u / (1.2 * d)) * np.sin(2 * np.pi * 1.35 * f * u); S[:, 1] += 0.15 * A * np.exp(-u / d) * np.sin(2 * np.pi * 1.1 * f * u)
    sl = step(33.0, 33.25, t) * (1 - step(33.9, 34.5, t)); S[:, 0] += 0.085 * sl * band(3.5, 7.5, 201); S[:, 1] += 0.05 * sl * band(3.5, 7.5, 202); S[:, 2] += 0.11 * sl * band(3.0, 6.5, 203)      # the slash
    if "brake" in T:                                                                                                             # skis thrown across his way between the trees: they chatter, and a ski that is caught throws the head forward
        ck = np.clip(np.abs(q("brake")) / 7.0, 0, 1.15)
        for a, (g, lo, hi) in enumerate(((0.120, 4.0, 8.0), (0.060, 4.0, 8.0), (0.130, 3.5, 7.0))): S[:, a] += g * ck * band(lo, hi, 211 + a)
        c = q("caught")
        if c.max() > 0.5:
            u = np.maximum(t - t[np.argmax(c > 0.35 * c.max())], 0); w = np.exp(-u / 0.13) * np.sin(2 * np.pi * 3.3 * u); w /= w.max(); S[:, 0] -= 0.55 * w; S[:, 2] += 0.42 * np.exp(-u / 0.16) * np.sin(2 * np.pi * 2.6 * u); S[:, 1] += 0.16 * np.exp(-u / 0.12) * np.sin(2 * np.pi * 3.9 * u)
    return S * amount


def zoom(s):
    """Room for the knocks at the edges of the picture: a few per cent that come slowly while he falls and go while he sees nothing but white. Never a pulse."""
    a, b = LAND; return 1 + 0.067 * step(a - 1.12, a - 0.02, s) * (1 - step(a + 0.14, a + 0.38, s)) + 0.024 * step(b - 0.52, b - 0.04, s) * (1 - step(b + 0.10, b + 0.32, s)) + 0.017 * step(a + 0.14, a + 0.38, s) * (1 - step(34.6, 36.6, s))


def room(at, W=1920, H=1080, K=0.70, F=585.0):
    """How much each picture must be enlarged so that its edges never show what the camera did not see."""
    a, b = np.linspace(-1, 1, 49), np.linspace(-1, 1, 33); x = np.r_[a, a, -np.ones(33), np.ones(33)] * (W - 1) / 2; y = np.r_[np.ones(49), -np.ones(49), b, b] * (H - 1) / 2
    r = np.hypot(x, y); th = np.arctan(K * r / F) / K; D = np.stack([np.sin(th) * x / r, np.sin(th) * y / r, -np.cos(th)], -1); out = np.ones(N)
    for f in range(N):
        for s in at(f / FPS + np.array([-0.5, 0.0, 0.5]) * SHUT):
            p, w, c = np.radians(s); Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]); Ry = np.array([[np.cos(w), 0, np.sin(w)], [0, 1, 0], [-np.sin(w), 0, np.cos(w)]]); Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
            d = D @ (Ry @ Rx @ Rz).T; q = np.hypot(d[:, 0], d[:, 1]) + 1e-12; R = F * np.tan(K * np.arctan2(q, -d[:, 2])) / K; out[f] = max(out[f], np.abs(d[:, 0] / q * R).max() / (W / 2), np.abs(d[:, 1] / q * R).max() / (H / 2))
    return out


if __name__ == "__main__":
    o = dict(a.split("=", 1) for k, a in enumerate(sys.argv[1:]) if "=" in a); S = curve(float(o.get("amount", 1))); at = lambda s: np.stack([np.interp(s, t, S[:, i]) for i in range(3)], -1); C = at(np.arange(N) / FPS)      # noqa: E731
    if sys.argv[1] == "curve":
        np.save("renders/jolt.npy", C); q = np.abs(C); print("largest: pitch %.2f at %d, yaw %.2f at %d, roll %.2f at %d degrees" % tuple(v for i in range(3) for v in (q[:, i].max(), q[:, i].argmax())))
        for a, b in ((75, 137), (171, 200), (200, 390), (390, 735), (757, 790), (790, 990), (990, 1035)): print(a, b, "rms", np.sqrt((C[a:b] ** 2).mean(0)).round(3), "largest", q[a:b].max(0).round(2))
        need = room(at); z = zoom(np.arange(N) / FPS); short = (need - z) * 540; bad = np.flatnonzero(short > 0.5)
        print("edge: pictures that show more than was seen:", " ".join("%d(%.0f px)" % (f, short[f]) for f in bad) or "none", "| zoom largest %.3f at %d" % (z.max(), z.argmax())); sys.exit()
    import cv2; cv2.setNumThreads(int(o.get("threads", 4))); src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True); a, b = map(int, sys.argv[3].split("-")) if len(sys.argv) > 3 and "=" not in sys.argv[3] else (0, N - 1)
    W, H = 1920, 1080; K, F = 0.70, 585.0; g = 8; Y, X = np.meshgrid(np.arange(-g, H + 2 * g, g, dtype=np.float64), np.arange(-g, W + 2 * g, g, dtype=np.float64), indexing="ij"); x, y = X - (W - 1) / 2, (H - 1) / 2 - Y
    r = np.hypot(x, y) + 1e-9; th = np.arctan(K * r / F) / K; D = np.stack([np.sin(th) * x / r, np.sin(th) * y / r, -np.cos(th)], -1)

    def maps(s):
        p, w, c = np.radians(s); Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]); Ry = np.array([[np.cos(w), 0, np.sin(w)], [0, 1, 0], [-np.sin(w), 0, np.cos(w)]]); Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
        d = D @ (Ry @ Rx @ Rz).T; q = np.hypot(d[..., 0], d[..., 1]) + 1e-12; R = F * np.tan(K * np.arctan2(q, -d[..., 2])) / K; u, v = d[..., 0] / q * R - x, -(d[..., 1] / q * R) + y      # only the difference is scaled up: smooth, so nothing is lost
        up = lambda z: cv2.warpAffine(z.astype(np.float32), np.array([[1 / g, 0, 1], [0, 1 / g, 1]], np.float64), (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)                                    # noqa: E731
        A, B = up(u) + np.arange(W, dtype=np.float32)[None] - (W - 1) / 2, up(v) + np.arange(H, dtype=np.float32)[:, None] - (H - 1) / 2
        return A, B

    def look(im, s, z):
        A, B = maps(s); return cv2.remap(im, A / z + (W - 1) / 2, B / z + (H - 1) / 2, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)

    for f in range(a, b + 1):
        i, j = f"{src}/c{f:04d}.png", f"{dst}/c{f:04d}.png"
        if os.path.exists(j): os.remove(j)
        q = at(f / FPS + np.linspace(-0.5, 0.5, 9) * SHUT); px = np.abs(q).max() * 10.2
        if px < 0.05 and zoom(f / FPS) < 1.00005: os.link(i, j); continue
        im = cv2.imread(i); n = int(np.ceil(np.hypot(*(np.ptp(q, 0)[:2])) * 10.2 / 0.7)); s = [at(f / FPS)] if n < 2 else at(f / FPS + (np.arange(n) + 0.5) / n * SHUT - SHUT / 2)
        z = float(zoom(f / FPS)); o_ = [look(im, k, z) for k in s]; cv2.imwrite(j, o_[0] if len(o_) == 1 else np.mean(np.stack(o_).astype(np.float32), 0).round().astype(np.uint8))
    print("done", a, b)
