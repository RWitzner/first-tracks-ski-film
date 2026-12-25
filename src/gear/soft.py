"""What changes shape from frame to frame, as plain numpy (runs inside Blender): bent skis, sleeves and trousers from the
baked cloth, the jacket body, and snow that sticks to all of it (the gloves are in fist.py). Metres, in the anchor's frame."""
import os
import numpy as np
from shared import config as C
from gear.body import nrm

UNIT = 2.0e-5                   # cloth is stored as int16 in steps of 0.02 mm


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


LANDINGS = ((5.70, 1.0), (25.17, 0.95))
# per part: resting amount, what a landing adds, share of that which stays, seconds until the rest has fallen off, slash at 33 s
_SNOW = dict(glove=(0.22, 0.76, 0.26, 3.4, 0.14), sleeve=(0.17, 0.60, 0.20, 2.3, 0.10), leg=(0.40, 0.60, 0.55, 5.0, 0.12), ski=(0.34, 0.46, 0.55, 3.0, 0.10))


def snow_amount(t, part="glove"):
    """How much powder sits on a part (0..1): dusted on the ridge, plastered by the landings, shaken off again in between."""
    a, add, keep, tau, sl = _SNOW[part]
    for tl, k in LANDINGS:
        t0 = tl + 0.28
        a += add * k * smoothstep(tl + 0.03, t0, t) * (keep + (1 - keep) * np.exp(-max(t - t0, 0.0) / tau)) * (1 - smoothstep(25.17, 25.42, t) * (tl < 20) * 0.8)
    a += sl * smoothstep(33.0, 33.6, t) + 0.025 * np.sin(1.7 * t) * smoothstep(5, 7, t) * (1 - smoothstep(32, 34, t))
    return float(np.clip(a, 0, 1))


def snow_mix(t):
    """Which of the two patterns the snow follows: drifts slowly as lumps fall off, a new one after the second landing."""
    return float(0.38 * smoothstep(6.5, 17.0, t) + 0.62 * smoothstep(25.20, 25.42, t) - 0.30 * smoothstep(27.0, 38.0, t))


class Loose:
    """Loose powder on the top sheets: it comes on when the skis have been under the snow, slides back and thins out."""

    def __init__(self):
        T = np.load(os.path.join(C.ASSETS, "telemetry.npz")); self.t = t = T["t"]; dt = t[1] - t[0]
        under = np.clip(T["depth"] / 0.12, 0, 1) * smoothstep(3.6, 4.4, t); a = np.zeros(len(t))
        for i in range(1, len(t)):
            k = 0.10 if under[i] > a[i - 1] else (0.55 if T["air"][i] > .5 else 1.6)
            a[i] = a[i - 1] + (under[i] - a[i - 1]) * dt / k
        self.a = a; self.s = np.cumsum(np.clip(0.055 * T["speed"], 0, 0.75) * smoothstep(.5, 4.0, T["speed"])) * dt

    def at(self, t):
        return float(np.interp(t, self.t, self.a)), float(np.interp(t, self.t, self.s))


def tile(A, x, y, dx=0.004):
    """Periodic lookup (in y) in a table A[ny, nx] with cells of dx metres, x centred."""
    ny, nx = A.shape
    u = (np.asarray(y) / dx) % ny; v = np.clip(np.asarray(x) / dx + 0.5 * (nx - 1), 0, nx - 1.001)
    i, j = u.astype(int) % ny, v.astype(int); a, b = u - np.floor(u), v - j; k = (i + 1) % ny
    return (1 - a) * ((1 - b) * A[i, j] + b * A[i, j + 1]) + a * ((1 - b) * A[k, j] + b * A[k, j + 1])


# --- skis --------------------------------------------------------------------------------------------------------------

_Y = np.linspace(-0.86, 1.02, 1201)


def ski_line(flex):
    """Base line under load: (y table, bent y, height, slope angle). flex 0 = in the air, 1 = standing, 2-3 = pressed deep."""
    y = _Y
    z = 0.066 * np.clip((y - 0.50) / 0.51, 0, None) ** 2.1 + 0.036 * np.clip((-0.52 - y) / 0.33, 0, None) ** 2.0
    z = z + 0.004 * (1 - min(flex, 1.0)) * np.exp(-(y / 0.34) ** 2)                            # camber, gone when standing
    z = z + max(flex - 0.55, 0.0) * (0.030 * (np.abs(y) / 0.9) ** 2.3 * np.where(y > 0, 1.0, 0.62))
    a = np.arctan(np.gradient(z, y))
    s = np.cumsum(np.concatenate([[0], np.diff(y) * np.cos(0.5 * (a[1:] + a[:-1]))]))
    return y, s - np.interp(0, y, s), z - np.interp(0.0, y, z), a


def ski_bend(P, flex):
    """Rest vertices (x, y, height above the base) -> bent vertices in the ski frame."""
    t, yy, zz, a = ski_line(flex)
    A = np.interp(P[:, 1], t, a)
    return np.stack([P[:, 0], np.interp(P[:, 1], t, yy) - np.sin(A) * P[:, 2], np.interp(P[:, 1], t, zz) + np.cos(A) * P[:, 2]], 1)


# --- cloth tubes ---------------------------------------------------------------------------------------------------------

def up_matrix(n, m, closed):
    """n uniform cubic B-spline control values -> m samples, evenly from end to end (open) or all the way round (closed)."""
    A = np.zeros((m, n))
    for r in range(m):
        x = r * n / m if closed else r * (n - 1) / (m - 1); i = int(x + 1e-9); f = max(x - i, 0.0)
        w = ((1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f * f + 4) / 6, (-3 * f ** 3 + 3 * f * f + 3 * f + 1) / 6, f ** 3 / 6)
        for q, j in zip(w, (i - 1, i, i + 1, i + 2)):
            if closed:
                A[r, j % n] += q
            elif j < 0:
                A[r, 0] += 2 * q; A[r, 1] -= q
            elif j > n - 1:
                e = j - (n - 1); A[r, n - 1] += 2 * q; A[r, n - 1 - e] -= q
            else:
                A[r, j] += q
    return A.astype(np.float32)


def grid_normals(G):
    """Outward normals of a tube grid (nu, nv, 3), closed in v."""
    a = np.gradient(G, axis=0); b = np.roll(G, -1, 1) - np.roll(G, 1, 1)
    return nrm(np.cross(b, a))


REST = ("s", "c", "th", "e0", "du")          # what gear_static.npz keeps of each garment's cut


class Cloth:
    """One baked garment tube, upsampled to a grid of (rings, points round), with a turned-in hem."""

    def __init__(self, name, rest, grid=None, hem=0.0016, tuck=0.016, waist=None):
        self.D = np.load(os.path.join(C.ASSETS, f"gear_cloth_{name}.npy"), mmap_mode="r")
        self.s, self.th, self.c, self.e0 = rest["s"], rest["th"], rest["c"], rest["e0"]
        self.nu, self.nv = len(self.s), len(self.th)
        i = np.arange(self.nu); k = max(2, int(round(0.010 / (self.s[1] - self.s[0])))); self.lo, self.hi = np.maximum(i - k, 0), np.minimum(i + k, self.nu - 1)
        R = np.concatenate([np.zeros((1, self.nv)), np.cumsum(rest["du"][:-1], 0)]); self.path = R[self.hi] - R[self.lo]      # cloth between ring i - k and i + k, 20 mm
        self.mu, self.mv = (int(q) for q in grid) if grid is not None else (2 * self.nu - 1, 2 * self.nv)
        self.Au, self.Av = up_matrix(self.nu, self.mu, False), up_matrix(self.nv, self.mv, True)
        self.hem, self.tuck = hem, tuck
        self.waist = None if waist is None else (waist + (1 - waist) * smoothstep(0.02, 0.27, np.linspace(0, 1, self.mu))).astype(np.float32)
        self.free = smoothstep(0.03, 0.09, self.Au @ self.s) * smoothstep(0.035, 0.085, self.s[-1] - self.Au @ self.s)
        s = self.Au @ self.s; r = (self.Au @ self.c) / 2 / np.pi; th = np.arange(self.mv) * 2 * np.pi / self.mv
        self.su, self.r, self.tv = s, r, th
        # hem: over the edge and back up inside
        self.hp = [(0.0004, 0.12), (0.0007, 0.5), (0.0004, 0.88), (-0.002, 1.0), (-0.5 * tuck, 1.15), (-tuck, 1.3)]
        su = np.concatenate([s, [s[-1] + a for a, _ in self.hp]]); r = np.concatenate([r, [r[-1]] * len(self.hp)])
        R = np.repeat(r[:, None], self.mv, 1); S = np.repeat(su[:, None], self.mv, 1)
        self.sl = np.stack([S, R * np.cos(th), R * np.sin(th)], -1).reshape(-1, 3) * 1000      # rest place in mm: along, and round as a circle
        self.inner = np.concatenate([np.zeros(self.mu), np.linspace(0.2, 1, len(self.hp))]).repeat(self.mv)
        n = self.mu + len(self.hp)
        i = np.arange(n - 1)[:, None] * self.mv; v = np.arange(self.mv); w = (v + 1) % self.mv
        self.F = np.stack([i + v, i + w, i + self.mv + w, i + self.mv + v], -1).reshape(-1, 4).astype(np.int32)

    def surface(self, f):
        self.f = int(f); P = self.D[self.f].astype(np.float32).reshape(self.nu, self.nv, 3) * UNIT
        G = np.einsum("ui,ijk->ujk", self.Au, P, optimize=True)
        self.G = np.einsum("vj,ujk->uvk", self.Av, G, optimize=True)
        if self.waist is not None:                  # drawn in at the top so that the hip stays inside the jacket
            c = self.G.mean(1, keepdims=True); self.G = c + (self.G - c) * self.waist[:, None, None]
        self.N = grid_normals(self.G)
        # laminate folds with a crisp ridge, the spline above rounds it off: lift ridges and press valleys. Not at the ends of the tube, and
        # not where the cloth lies double, there it would be pushed through itself
        e = self.folded(self.f); q = np.pad(e, ((2, 2), (0, 0)), "edge"); e = np.max([q[i:i + self.nu] for i in range(5)], 0); e = np.max([np.roll(e, i, 1) for i in range(-2, 3)], 0)
        w = np.clip((self.Au @ smoothstep(0.22, 0.05, e)) @ self.Av.T, 0, 1) * self.free[:, None]
        h = sum(k * self.relief(r) for r, k in self.CRISP); lim = 0.0032
        self.G = self.G + self.N * (lim * np.tanh(h / lim) * w)[..., None]; self.N = grid_normals(self.G)
        return self.G, self.N

    CRISP = ((4, 1.1), (9, 0.55))          # (half width in cells of 2.5 mm, gain)

    def relief(self, r):
        """How far the surface stands above its own mean over 2 r + 1 cells both ways (m)."""
        n = 2 * r + 1; A = np.concatenate([np.repeat(self.G[:1], r + 1, 0), self.G, np.repeat(self.G[-1:], r, 0)]); A = np.cumsum(A, 0, dtype=np.float64); A = (A[n:] - A[:-n]) / n
        A = np.concatenate([A[:, -r - 1:], A, A[:, :r]], 1); A = np.cumsum(A, 1); A = (A[:, n:] - A[:, :-n]) / n
        h = ((self.G - A) * self.N).sum(-1)
        return (h - h.mean(1, keepdims=True)).astype(np.float32)          # without the roundness of the tube itself

    def verts(self):
        G, N = self.G, self.N
        ax = nrm(G[-1] - G[-5])
        rings = [G[-1] + ax * a - N[-1] * self.hem * b for a, b in self.hp[:3]]
        for a, b in self.hp[3:]:
            k = np.interp(self.su[-1] + a, self.su, np.arange(self.mu)); i = min(int(k), self.mu - 2); q = k - i
            rings.append((1 - q) * G[i] + q * G[i + 1] - N[i] * self.hem * b)
        return np.concatenate([G.reshape(-1, 3), np.stack(rings).reshape(-1, 3)])

    def cavity(self, r=3):
        """> 0 in the folds, < 0 on the ridges (mm), for dirt, dust and snow."""
        A = self.G
        for ax in (0, 1):
            B = A if ax else np.concatenate([np.repeat(A[:1], r, 0), A, np.repeat(A[-1:], r, 0)])
            if ax:
                A = sum(np.roll(B, k, 1) for k in range(-r, r + 1)) / (2 * r + 1)
            else:
                A = sum(B[k:k + self.mu] for k in range(2 * r + 1)) / (2 * r + 1)
        c = ((A - self.G) * self.N).sum(-1) * 1000
        return np.concatenate([c.ravel(), np.zeros(len(self.hp) * self.mv)])

    def folded(self, f):
        """How much shorter the straight way over four cells (20 mm) is than the cloth itself: 0 where it lies flat, up to 0.8 in a tight fold.
        `du` is the true rest length; the ring spacing `s` would show the pre-curved cut of elbow and knee instead of the pose."""
        P = self.D[min(max(f, 0), len(self.D) - 1)].astype(np.float32).reshape(self.nu, self.nv, 3) * UNIT
        return 1 - np.linalg.norm(P[self.hi] - P[self.lo], axis=2) / self.path

    def squeeze(self, wl=12.0):
        """Height (mm) of the wrinkles that are finer than the simulated cloth, at wavelength wl: they sit where it folds.
        A mean over five frames, so that they come and go softly."""
        e = sum(k * self.folded(self.f + d) for d, k in zip(range(-2, 3), (1, 2, 3, 2, 1))) / 9
        q = np.concatenate([e[:1], e, e[-1:]]); e = 0.5 * e + 0.25 * (q[2:] + q[:-2]); e = 0.5 * e + 0.25 * (np.roll(e, 1, 1) + np.roll(e, -1, 1))
        A = wl / np.pi * np.sqrt(np.clip(0.5 * (e - 0.01), 0, 0.16))
        A = (self.Au @ A) @ self.Av.T
        return np.concatenate([A.ravel(), np.tile(A[-1] * 0.5, len(self.hp))]).astype(np.float32)

    def sample(self, su, th):
        """Points and normals of the surface at rest coordinates (m along, angle round)."""
        a = np.interp(su, self.su, np.arange(self.mu)); b = (np.asarray(th) / (2 * np.pi) * self.mv) % self.mv
        i = np.clip(a.astype(int), 0, self.mu - 2); j = b.astype(int) % self.mv; u, v = (a - i)[:, None], (b - np.floor(b))[:, None]
        k = (j + 1) % self.mv
        f = lambda A: (1 - u) * ((1 - v) * A[i, j] + v * A[i, k]) + u * ((1 - v) * A[i + 1, j] + v * A[i + 1, k])
        return f(self.G), nrm(f(self.N))


class Cap:
    """The shoulder of a sleeve, from the armhole up. The simulated tube is open there, and the eye would look down into it whenever the upper arm
    comes into the picture. A rounded lid that goes on in the direction of the cloth; for the eye only, the shadow has the yoke of Neck."""

    def __init__(self, T, n=14, high=0.060):
        self.T, self.high, self.x = T, high, np.linspace(0, .985, n)[:, None, None]; m = T.mv; q = self.x[..., 0] * np.pi / 2; r = T.r[0] * np.cos(q)
        self.sl = np.stack([np.repeat(-high * np.sin(q), m, 1), r * np.cos(T.tv), r * np.sin(T.tv)], -1).reshape(-1, 3) * 1000
        i = np.arange(n - 1)[:, None] * m; v = np.arange(m); w = (v + 1) % m
        self.F = np.stack([i + v, i + m + v, i + m + w, i + w], -1).reshape(-1, 4).astype(np.int32)

    def verts(self):
        G = self.T.G; p, c = G[0], G[0].mean(0); e = p - c; a = nrm(np.cross(e, np.roll(e, -1, 0)).sum(0)); a = a if a @ (c - G[8].mean(0)) > 0 else -a
        x = self.x; d = p - G[6]; k = len(d) // 16; d = sum(np.roll(d, i, 0) for i in range(-k, k + 1)); m0, m1 = nrm(d) * 1.5 * self.high, -1.5 * e          # the direction without the small folds
        return ((2 * x ** 3 - 3 * x ** 2 + 1) * p + (x ** 3 - 2 * x ** 2 + x) * m0 + (3 * x ** 2 - 2 * x ** 3) * (c + a * self.high) + (x ** 3 - x ** 2) * m1).reshape(-1, 3)


def boot_flex(P, a, b):
    """The cuff follows the shin: turned round the ankle by a (forward) and b (sideways) radians, blended in over the ankle."""
    w = smoothstep(.120, .190, P[:, 2]); y, z = P[:, 1] + .020, P[:, 2] - .155; c, s = np.cos(a * w), np.sin(a * w)
    return np.stack([P[:, 0] + z * np.tan(b * w), -.020 + c * y + s * z, .155 - s * y + c * z], 1)


# --- jacket body ---------------------------------------------------------------------------------------------------------

class Torso:
    """Jacket from the hem to the collar along a spine between pelvis and torso frames."""

    def __init__(self, nu=74, nv=96):
        u = np.linspace(-0.19, 0.60, nu); th = np.arange(nv) * 2 * np.pi / nv
        t = [-.19, -.10, .02, .14, .26, .38, .455, .50, .535, .565, .60]
        a = np.interp(u, t, [.224, .220, .206, .190, .194, .204, .200, .165, .110, .090, .088])
        b = np.interp(u, t, [.160, .156, .144, .128, .118, .112, .098, .084, .074, .070, .070])
        for _ in range(3):
            a[1:-1] = .5 * a[1:-1] + .25 * (a[2:] + a[:-2]); b[1:-1] = .5 * b[1:-1] + .25 * (b[2:] + b[:-2])
        c, s = np.cos(th), np.sin(th); e = 2 / 2.35
        X = a[:, None] * np.sign(c) * np.abs(c) ** e; Y = b[:, None] * np.sign(s) * np.abs(s) ** e
        rng = np.random.default_rng(77); w = np.zeros((nu, nv))            # soft rolls across the front, bunched at the waist
        for k in range(26):
            u0, a0, l, h = rng.uniform(-.17, .5), rng.uniform(0, 2 * np.pi), rng.uniform(.010, .022), rng.uniform(.002, .006)
            sl = rng.uniform(-.05, .05); d = np.angle(np.exp(1j * (th - a0)))
            w += h * np.exp(-((u[:, None] - u0 - sl * d) / l) ** 2) * np.exp(-(d / rng.uniform(.4, 1.0)) ** 2) * (1.5 if u0 < .2 else 0.8)
        q = nrm(np.stack([X / a[:, None] ** 2, Y / b[:, None] ** 2], -1))
        self.X, self.Y, self.u = X + q[..., 0] * w, Y + q[..., 1] * w, u
        r = a.mean()
        self.sl = np.stack([np.repeat(u[:, None], nv, 1), X, Y], -1).reshape(-1, 3) * 1000
        i = np.arange(nu - 1)[:, None] * nv; v = np.arange(nv); k = (v + 1) % nv
        self.F = np.stack([i + v, i + k, i + nv + k, i + nv + v], -1).reshape(-1, 4).astype(np.int32)

    def verts(self, pel, tor):
        """Frames (3, 4) in any common space -> vertices in the torso frame."""
        R, o = tor[:, :3], tor[:, 3]
        P = R.T @ pel[:, :3]; p = R.T @ (pel[:, 3] - o)
        L = np.linalg.norm(p); x = np.clip(self.u / 0.5, 0, 1)[:, None]
        h = lambda x: ((2 * x ** 3 - 3 * x ** 2 + 1) * p + (x ** 3 - 2 * x ** 2 + x) * P[:, 2] * L - (x ** 2 - x ** 3) * np.array([0, 0, 1.0]) * L)
        dh = lambda x: ((6 * x ** 2 - 6 * x) * p + (3 * x ** 2 - 4 * x + 1) * P[:, 2] * L - (2 * x - 3 * x ** 2) * np.array([0, 0, 1.0]) * L)
        c = h(x) - np.array([0, 0.085, 0]) * smoothstep(.10, .46, self.u)[:, None]; T = nrm(dh(x))
        below = np.minimum(self.u, 0)[:, None]; above = np.maximum(self.u - 0.5, 0)[:, None]
        c = c + below * P[:, 2] * (L / .5) + above * np.array([0, 0.10, 1.0])
        s = x[:, 0][:, None]; s = s * s * (3 - 2 * s)
        X = nrm(P[:, 0] * (1 - s) + np.array([1.0, 0, 0]) * s); X = nrm(X - (X * T).sum(1, keepdims=True) * T); Y = np.cross(T, X)
        return (c[:, None] + X[:, None] * self.X[..., None] + Y[:, None] * self.Y[..., None]).reshape(-1, 3)


class Neck:
    """Neck and shoulders, for the shadow only: a tube that bends with the head and a rounded yoke that joins the sleeves to the jacket."""

    def __init__(self, nu=12, nv=28):
        self.u, th = np.linspace(0, 1, nu), np.arange(nv) * 2 * np.pi / nv; self.c, self.s = np.cos(th), np.sin(th)
        i = np.arange(nu - 1)[:, None] * nv; v = np.arange(nv); k = (v + 1) % nv
        F = np.stack([i + v, i + k, i + nv + k, i + nv + v], -1).reshape(-1, 4)
        m = 14; q = np.linspace(-1, 1, m) * np.pi / 2; j = np.arange(m - 1)[:, None] * nv
        self.yoke = np.stack([np.repeat(np.sin(q)[:, None] * .262, nv, 1), np.cos(q)[:, None] ** .6 * self.c * .085 - .040, np.cos(q)[:, None] ** .6 * self.s * .080 - .012], -1).reshape(-1, 3)
        self.F = np.concatenate([F, nu * nv + np.stack([j + v, j + k, j + nv + k, j + nv + v], -1).reshape(-1, 4)]).astype(np.int32)

    def verts(self, head, tor):
        """Frames (3, 4) in any common space -> vertices in the torso frame."""
        R = tor[:, :3].T @ head[:, :3]; o = tor[:, :3].T @ (head[:, 3] - tor[:, 3]); x = self.u[:, None]
        a, b = np.array([0, -.088, .015]), R @ np.array([0, -.095, -.030]) + o; ta, tb = np.array([0, .03, .12]), R @ np.array([0, .02, .10])
        c = (2 * x ** 3 - 3 * x ** 2 + 1) * a + (x ** 3 - 2 * x ** 2 + x) * ta + (3 * x ** 2 - 2 * x ** 3) * b + (x ** 3 - x ** 2) * tb
        T = nrm(np.gradient(c, axis=0)); X = nrm(np.array([1.0, 0, 0]) - T[:, :1] * T); Y = np.cross(T, X); r = (.074 - .014 * np.sin(np.pi * x))
        return np.concatenate([(c[:, None] + (r * X)[:, None] * self.c[None, :, None] + (1.08 * r * Y)[:, None] * self.s[None, :, None]).reshape(-1, 3), self.yoke])


# --- snow that sticks ------------------------------------------------------------------------------------------------------

def snow_height(f, amount, H, sharp=0.55):
    """Packed powder: f = how willing the spot is to hold snow (about 0..1), amount 0..1 -> height with thin edges;
    below zero = hidden under the surface. The materials whiten the same places a little earlier (G.film)."""
    x = np.clip((f - (1.0 - 0.72 * amount)) / sharp, 0, 1)
    return np.where(x > 0, H * (0.25 * x + 0.75 * x * x * (3 - 2 * x)) + 0.0003 * (x > 0), -0.0009)


def rounded(h, nv):
    """Heights on a tube grid with soft edges."""
    q = h.reshape(-1, nv)
    for _ in range(3):
        q = 0.5 * q + 0.25 * (np.roll(q, 1, 1) + np.roll(q, -1, 1)); p = np.concatenate([q[:1], q, q[-1:]]); q = 0.5 * q + 0.25 * (p[2:] + p[:-2])
    return q.ravel()
