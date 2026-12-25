"""Simulation of all airborne snow in the film, driven by the rig and telemetry at 240 Hz.

  python -m spray.sim all [--jobs 3] [--q 1.0]      (from src/)
  python -m spray.sim win <name> [--q 1.0]          one time window (writes assets/spray/parts/<name>/)
  python -m spray.sim merge [a-b]                   join the parts into assets/spray/fNNNN.npz
  python -m spray.sim list | plan | need a-b        the windows; what every turn throws; the windows with snow in the air in frames a-b

The film is cut into windows at the edge changes, where little snow is thrown. Every window has its own moving box of air
(air.py). Snow is emitted from the skis, boots and shins at the rate the turn throws it out: the force that bends the
skier's path is momentum given to snow, so the thrown mass follows load x sin(lean).
"""
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                              # noqa: E402
import spray                                    # noqa: E402,F401
from shared import config as C, noise as N      # noqa: E402
from film import surface                        # noqa: E402
from spray import air as A, data as D, events as EV      # noqa: E402

G = 9.81
HZ = 240
RHO_S = 70.0                # the powder he skis in, kg/m3
M_MIST = 9.0e-5             # kg per mist parent
M_SHED = 1.2e-5       # ... of a pinch of dust that a flying grain loses
M_GRAIN = 1.8e-4            # kg per grain parent (stands for ~20 drawn grains and the finer ones around them)

# How the thrown snow is made up (by mass): landings, poles, the slash stop. The turns have their own mix, see TURNS.
SPLIT = dict(mist=0.47, grain=0.31, crumb=0.14, chunk=0.08)

# No two turns are alike: here he leans on the skis and buries them, there he lets them run and hardly stirs the snow. A turn throws its
# snow in a few separate bursts, most of it round and just after the fall line, and stops before the edges are changed.
#   key = when the turn begins (s; the nearest moment in ride.THROWS is meant), kg = snow thrown and high = height of the throw, both relative to what
#   load and lean give, n = bursts, base = what still comes between them, late = seconds after the hardest pressure where it begins to end,
#   along = share of his speed that the snow keeps, relative to the others, dust = share of it that is fine dust, lump = kg in a typical lump
TURNS = {
    6.30: dict(kg=0.62, high=0.80, n=1, base=0.40, late=0.10, along=-0.04, dust=0.40, lump=0.16),
    7.70: dict(kg=0.80, high=0.86, n=4, base=0.24, late=0.15, along=0.00, dust=0.36, lump=0.22),
    10.10: dict(kg=1.00, high=0.98, n=4, base=0.20, late=0.20, along=-0.04, dust=0.40, lump=0.28),
    12.60: dict(kg=1.18, high=1.14, n=5, base=0.24, late=0.16, along=0.02, dust=0.36, lump=0.32, kept=True),
    14.95: dict(kg=0.50, high=0.68, n=3, base=0.24, late=0.05, along=-0.08, dust=0.34, lump=0.16),
    16.28: dict(kg=2.30, high=1.15, n=2, base=0.34, late=0.10, along=0.14, dust=0.42, lump=0.20),      # he brakes with the skis across
    17.20: dict(kg=1.50, high=0.80, n=1, base=0.40, late=0.06, along=0.06, dust=0.40, lump=0.16),      # .. and a little once more, to the other side
    17.88: dict(kg=0.90, high=0.66, n=2, base=0.30, late=0.08, along=-0.04, dust=0.38, lump=0.14),
    19.25: dict(kg=1.35, high=1.05, n=3, base=0.22, late=0.12, along=0.06, dust=0.38, lump=0.24),      # a check that turns into a turn
    20.25: dict(kg=0.80, high=0.84, n=2, base=0.26, late=0.05, along=-0.06, dust=0.34, lump=0.18),
    22.40: dict(kg=0.95, high=0.95, n=3, base=0.18, late=0.10, along=0.02, dust=0.38, lump=0.22),
    23.40: dict(kg=0.85, high=0.80, n=1, base=0.40, late=0.05, along=-0.04, dust=0.44, lump=0.14),
    25.25: dict(kg=0.90, high=0.86, n=1, base=0.35, late=0.05, along=0.00, dust=0.38, lump=0.18),
    26.25: dict(kg=1.12, high=1.10, n=5, base=0.24, late=0.18, along=0.02, dust=0.38, lump=0.26),      # the long one across the hill
    27.88: dict(kg=0.80, high=0.78, n=2, base=0.32, late=0.08, along=-0.05, dust=0.40, lump=0.18),
    30.36: dict(kg=6.00, high=0.90, n=1, base=0.40, late=0.04, along=0.20, dust=0.30, lump=0.16),      # the ski that is caught
    30.62: dict(kg=0.70, high=0.98, n=3, base=0.20, late=0.10, along=0.00, dust=0.36, lump=0.26),
    31.63: dict(kg=0.74, high=0.88, n=2, base=0.28, late=0.06, along=-0.02, dust=0.42, lump=0.18),
}

# Dials of the turn spray (all can be overridden with --set name=value,...)
PAR = dict(
    sheet=40.0,         # kg/s thrown off the edges at load x sin(lean) = 1 and 12 m/s
    bow=1.8,            # snow pushed along by shins, boots and shovels
    front=0.58,         # where along the ski (m ahead of the boot) most of the snow leaves
    along=0.80,         # share of the skier's speed it keeps, at the front of the ski ...
    along_tail=0.36,    # ... and at the tail: what is thrown falls behind him
    along_var=0.17,     # how much that differs from lump to lump
    peak=2.2,           # exponent of the force: larger = the snow comes where the turn presses hardest
    burst=1.0,          # how clearly the bursts stand apart (0 = steady)
    end=0.20,           # the throw dies away within this share of the turn after its hardest moment
    out=0.72,           # typical fast throw sideways and up, share of the skier's speed; a few lumps fly up to twice as fast
    wide=2.0,           # shape of the spread of throw speeds (gamma distribution): smaller = wider
    rise=1.25,          # tilt of the throw away from the ski base towards the slope normal
    fan=0.70,           # how much that tilt differs from lump to lump
    lumps=0.72,         # share of the snow that leaves in lumps, the rest is a low, thin sheet
    grow=1.0,           # how fast a lump comes apart
    heavy=0.55,         # clumps are thrown this much slower than the dust: they fall back at once
    haze=0.08,          # share of the snow that is whirled up as the finest dust and stays where it was
    shin_up=0.15,       # how fast snow climbs in front of the shins, share of the speed
    lump=1.0,           # strength of the jets and lumps in the thin sheet
    hit=1.0,            # the first landing this many times harder than the telemetry says (for trying)
    scrape=0.12,        # kg/s of dry snow scraped off the hard crest at 3 m/s
    lip=8.0,            # kg/s that break off where a ski crosses the edge, before gaps ...
    clods=36.0,         # ... and fist-sized clods per second
    turb=0.80,          # small eddies below the grid size
    fall=0.35,          # share of its weight the mist feels (small = it hangs longer)
    shed=0.55,          # pinches of fine dust a flying grain loses per second: the veil that stays behind in the air
    life=0.60,          # seconds until coarse dust has fallen out of a cloud ...
    life_fine=4.6,      # ... and how many more the finest dust hangs
)
STILL = dict(PAR, sheet=56.0, bow=2.0, front=0.60, along=0.88, along_tail=0.48, peak=2.1, puff=1.5, slow=0.80, life=0.75, life_fine=3.2)      # the slash stop, the dumps


# --- the ride ---------------------------------------------------------------------------------------------

class Ride:
    def __init__(self):
        te = dict(np.load(os.path.join(C.ASSETS, "telemetry.npz"))); rg = dict(np.load(os.path.join(C.ASSETS, "rig.npz")))
        self.te, self.rg, self.t = te, rg, te["t"]
        self.pillow = te["pillow"].astype(float)
        self.feet = te["feet"].astype(float); self.vfeet = self._smooth(np.gradient(self.feet, 1 / HZ, axis=0), 5)
        self.eye = rg["head"][:, :3, 3].astype(float); self.head = rg["head"].astype(float)
        self.ski = {s: rg["ski_" + s].astype(float) for s in "LR"}
        self.hand = {s: rg["hand_" + s].astype(float) for s in "LR"}
        self.pt = {k: rg[k].astype(float) for k in rg if k.split("_")[0] in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")}
        self.vel = {k: self._smooth(np.gradient(v, 1 / HZ, axis=0), 5) for k, v in self.pt.items()}
        self.veye = self._smooth(np.gradient(self.eye, 1 / HZ, axis=0), 5)
        self.torso = rg["torso"][:, :3, 3].astype(float); self.pelvis = rg["pelvis"][:, :3, 3].astype(float)
        self.vtorso = np.gradient(self.torso, 1 / HZ, axis=0); self.vpelvis = np.gradient(self.pelvis, 1 / HZ, axis=0)
        self.load = np.clip(te["load"], 0, 4); self.depth = np.clip(te["depth"], 0, 0.6) * (te["air"] < 0.5)
        self.ground = 1.0 - te["air"]
        # what the snow must take: the turn, and the brakes (skis across his way: the snow goes off the edges like in a turn to that side) and a ski that is caught
        z = np.zeros(len(self.t)); self.lean, self.brake, self.caught = te["lean"], te.get("brake", z), te.get("caught", z); self.alat = te["a_lat"] + self.brake
        self.stop = np.hypot(self.brake, self.caught) / 9.81
        self.speed = np.linalg.norm(self.vfeet, axis=1)

    @staticmethod
    def _smooth(a, n):
        k = np.hanning(n + 2)[1:-1]; k /= k.sum()
        p = np.pad(a, ((n // 2, n // 2), (0, 0)), mode="edge")
        return np.stack([np.convolve(p[:, j], k, mode="valid") for j in range(a.shape[1])], -1)

    def at(self, arr, t):
        u = np.clip(np.asarray(t) * HZ, 0, len(self.t) - 1.001); i = u.astype(int); f = u - i
        a, b = arr[i], arr[i + 1]
        return a + (b - a) * f.reshape(f.shape + (1,) * (a.ndim - f.ndim))

    def surf(self, x, y):
        return surface.surf(x, y, self.pillow)

    def normal(self, x, y, e=0.6):
        gx = (self.surf(x + e, y) - self.surf(x - e, y)) / (2 * e); gy = (self.surf(x, y + e) - self.surf(x, y - e)) / (2 * e)
        n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


class Tilt:
    """Right-handed frame tilted with the slope: x = world X, y = down the slope, z = out of the slope."""

    def __init__(self, origin, deg):
        th = math.radians(deg); c, s = math.cos(th), math.sin(th)
        self.O = np.asarray(origin, float)
        self.R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])       # rows = axes in world coordinates

    def loc(self, p):
        return (p - self.O) @ self.R.T

    def dloc(self, v):
        return v @ self.R.T

    def world(self, q):
        return q @ self.R + self.O

    def heights(self, ride, x0, x1, y0, y1, res):
        """Snow surface as height along the tilted z axis."""
        a = np.arange(x0, x1 + res, res); b = np.arange(y0, y1 + res, res)
        Xg, Yg = np.meshgrid(a, b, indexing="ij"); lo = np.full(Xg.shape, -16.0); hi = np.full(Xg.shape, 16.0)
        for _ in range(17):                 # halving instead of stepping: the wall under the edge is steeper than any slope
            z = 0.5 * (lo + hi); w = self.world(np.stack([Xg, Yg, z], -1).reshape(-1, 3)); under = (w[:, 2] < ride.surf(w[:, 0], w[:, 1])).reshape(Xg.shape); lo = np.where(under, z, lo); hi = np.where(under, hi, z)
        return (0.5 * (lo + hi)).astype(np.float32)


# --- emission ---------------------------------------------------------------------------------------------

class Pool:
    """Collects freshly thrown snow for one step (world coordinates)."""

    def __init__(self, rng):
        self.rng = rng; self.out = []

    def add(self, kind, p, v, m, r=None, tau=None, pre=0.0):
        n = len(p)
        if n == 0:
            return
        rng = self.rng
        if kind == A.MIST:
            r = np.zeros(n); tau = np.exp(rng.uniform(math.log(0.018), math.log(0.17), n)) if tau is None else tau
        else:
            tau = np.full(n, 135.0) if tau is None else tau       # for solids this column holds their density
        q = np.zeros((n, A.NCOL), np.float32)
        q[:, 0:3] = p + v * np.reshape(pre, (-1, 1)); q[:, 3:6] = v; q[:, A.MASS] = m; q[:, A.RAD] = r; q[:, A.TAU] = tau
        q[:, A.SIZE] = 0.012; q[:, A.AGE] = pre
        self.out.append((np.full(n, kind, np.int8), q, np.asarray(p + v * np.reshape(pre, (-1, 1)), np.float64)))


def poisson(rng, x):
    return int(rng.poisson(max(x, 0.0)))


def radii(rng, n, a, b, p):
    """Power-law radii between a and b, number density ~ r^-p."""
    u = rng.random(n); k = 1.0 - p
    return (a ** k + u * (b ** k - a ** k)) ** (1.0 / k)


def step(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


class Plan:
    """When and how the turns of the whole film throw their snow (TURNS): rate = kg/s on the clock of the telemetry, lumps = every single
    lump with its moment, mass, place along the ski, speed and direction. The same in every window and for any number of threads."""

    def __init__(self, r):
        te, t = r.te, r.t; k = np.hanning(17)[1:-1]; f = np.convolve(r.load * np.abs(np.sin(r.lean)), k / k.sum(), mode="same"); f = np.hypot(f, r.stop); self.f = f
        E = PAR["sheet"] * 1.256 * (f / 1.2) ** PAR["peak"] * r.speed / 12.0 * (1 - te["slash"]) * (r.ground > 0.5); ec = [float(a) for a in te["throws"]]
        self.rate = np.zeros(len(t)); self.turns = []; out = []; keys = np.array(sorted(TURNS))
        for a, b in zip(ec[:-1], ec[1:]):
            i = np.flatnonzero((t >= a) & (t < b)); q = keys[np.argmin(np.abs(keys - a))]
            if f[i].max() < 0.28 or a > float(te["t_slash"]) - 0.4:
                continue
            known = abs(q - a) < 0.05; rng = np.random.default_rng((771, int(round(100 * (q if known else a)))))
            c = TURNS[float(q)] if known else dict(kg=rng.uniform(0.5, 1.1), high=rng.uniform(0.7, 1.05), n=int(rng.integers(1, 4)), base=0.12, late=0.04, along=0.0, dust=rng.uniform(0.3, 0.42), lump=0.22)
            tp = float(t[i][np.argmax(f[i])]) + c["late"]; g = E[i] * (1 - step(tp, tp + PAR["end"] * (b - a), t[i])); cdf = np.cumsum(g) / g.sum(); B = np.full(len(i), float(c["base"])); n = c["n"]; tk = []
            for j in range(n):
                tk.append(float(np.interp((j + 0.5 + 0.5 * (rng.random() - 0.5)) / n, cdf, t[i]))); w = rng.uniform(0.032, 0.058) * (2.0 if n == 1 else 1.0)
                x = (t[i] - tk[-1]) / np.where(t[i] < tk[-1], w, 1.6 * w); B += math.exp(0.40 * rng.normal()) * np.exp(-0.5 * x * x)
            h = g * (1 - PAR["burst"] + PAR["burst"] * B); h *= c["kg"] * E[i].sum() / h.sum(); self.rate[i] = h; M = h.sum() / HZ
            # the lumps, taken from the same bursts; every burst has its own height, direction and place along the ski
            m = max(int(M * PAR["lumps"] / c["lump"]), 1); kg = np.exp(0.85 * rng.normal(size=m)); kg *= M * PAR["lumps"] / kg.sum(); tl = np.interp((np.arange(m) + rng.random(m)) / m, np.cumsum(h) / h.sum(), t[i])
            z = np.abs(tl[:, None] - np.array(tk)[None]).argmin(1); hb, yb, ab, pb = np.exp(0.20 * rng.normal(size=n)), 0.16 * rng.normal(size=n), 0.06 * rng.normal(size=n), 0.10 * rng.normal(size=n)
            o = -np.tanh(np.interp(tl, t, r.alat) / 2.0); sg = np.where(o >= 0, 1.0, -1.0); fl = np.interp(tl, t, f); right = np.where(rng.random(m) < 0.62, sg > 0, sg < 0)
            pa = np.clip(PAR["front"] + pb[z] + 0.62 * (rng.random(m) + rng.random(m) - 1.0) - 0.45 * rng.random(m) ** 3, -0.78, 0.90); u = np.clip((pa + 0.45) / 1.0, 0, 1)
            be = PAR["out"] * (0.62 + 0.38 * np.minimum(fl / 1.2, 1.2)) * c["high"] * hb[z] * 0.50 * rng.gamma(PAR["wide"], 1.0 / PAR["wide"], m) * (kg / kg.mean()) ** -0.12
            al = PAR["along_tail"] + (PAR["along"] - PAR["along_tail"]) * u + c["along"] + ab[z] + PAR["along_var"] * rng.normal(size=m)
            out.append(dict(t=tl, dur=rng.uniform(0.006, 0.024, m), kg=kg, a=pa, right=right.astype(float), side=np.where(rng.random(m) < 0.5 + 0.5 * np.abs(o), sg, -sg), be=np.minimum(be, 2.2 * PAR["out"]), al=np.clip(al, 0.05, 1.20),
                            rise=PAR["rise"] * (1 + PAR["fan"] * rng.uniform(-1, 1, m)), yaw=yb[z] + 0.16 * rng.normal(size=m), r=(0.016 + 0.030 * rng.random(m)) * (kg / 0.25) ** (1 / 3), str=rng.uniform(0.08, 0.30, m),
                            dust=np.clip(c["dust"] + 0.10 * rng.normal(size=m), 0.12, 0.60)))
            if c.get("kept"):                                       # the turn that was under way where version 4 takes over: the snow as version 3 planned it, and thinner soon after
                K = np.load(os.path.join(C.ASSETS, "plan_kept.npz")); out[-1] = {k_: K["l_" + k_].copy() for k_ in out[-1]}; tl = out[-1]["t"]; assert abs(float(K["t0"]) - a) < 0.01 and len(K["rate"]) == len(i)
                h = K["rate"] * (1 - 0.20 * step(13.25, 13.55, t[i])); self.rate[i] = h; out[-1]["kg"] *= 1 - 0.20 * step(13.25, 13.55, tl); out[-1]["be"] *= 1 - 0.12 * step(13.25, 13.55, tl); M, m = h.sum() / HZ, len(tl)
            self.turns.append(dict(t0=a, t1=b, peak=tp - c["late"], kg=M, lumps=m, top=float(h.max()), bursts=[round(v, 2) for v in tk]))
        self.lumps = {k_: np.concatenate([a[k_] for a in out]) for k_ in out[0]} if out else dict(t=np.zeros(0), dur=np.zeros(0), kg=np.zeros(0))
        self.top = 67.97 if any(c.get("kept") for c in TURNS.values()) else float(np.median([a["top"] for a in self.turns])) if self.turns else 1.0          # what an ordinary turn throws at most (kg/s): version 3's


class Emitter:
    def __init__(self, ride, q=1.0):
        self.r, self.q = ride, q; self.plan = Plan(ride)
        te = ride.te
        self.lands = [float(a) for a in te["landings"][:, 0]]
        self.dumps = [self.place(d) for d in EV.DUMPS]; self.sticks = self.contacts(); self.hits = [self.hit(k) for k in range(len(self.lands))]

    # -- where the branch dumps hang --------------------------------------------------------------------
    def place(self, d):
        r = self.r; c = np.array(d["tree"], np.float64); R = 1.5; H = 15.0
        p = os.path.join(C.ASSETS, "forest.npz")
        if os.path.exists(p):
            F = np.load(p); k = np.flatnonzero(np.hypot(F["x"] - c[0], F["y"] - c[1]) < 1.5)
            if len(k):
                k = k[np.argmax(F["height"][k])]; c = np.array([F["x"][k], F["y"][k]], np.float64); R = float(F["radius"][k]); H = float(F["height"][k])
        w = np.abs(r.t - d["t"] - 0.2) < (2.5 if d.get("pads") else 1.2); q = r.eye[w, :2]; q = q[np.argmin(np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]))]
        a = math.atan2(q[0] - c[0], q[1] - c[1]) + math.radians(d["side"])
        out = dict(d, c=c + R * 0.75 * np.array([math.sin(a), math.cos(a)]), trunk=c, az=a, R=R, H=H)
        out["z0"] = float(r.surf(out["c"][0], out["c"][1]))
        if d.get("pads"):                                            # the snow really lying on its branches there, from the top down: (direction, height, distance from the trunk)
            S = self.pads(F, k)[0]; e = S - np.array([*c, out["z0"]]); a_ = np.arctan2(e[:, 0], e[:, 1]); u = np.abs((a_ - a + math.pi) % (2 * math.pi) - math.pi)
            j = np.flatnonzero((u < math.radians(d["pads"])) & (e[:, 2] > d["h"][0]) & (e[:, 2] < d["h"][1])); j = j[np.argsort(-e[j, 2])]
            out["pads"] = [(float(a_[q]), float(e[q, 2]), float(np.hypot(e[q, 0], e[q, 1]))) for q in j]; out["branches"] = len(j)
            print("pads:", " ".join("%.0f deg %.1f m high %.2f m out," % (math.degrees(q[0]), q[1], q[2]) for q in out["pads"]))
        return out

    @staticmethod
    def pads(F, i):
        """Where the snow lies on the branches of tree i of the forest (world), and how wide each pad is. The same turn and lean as film/scene.py."""
        with open(os.path.join(C.ASSETS, "trees.json")) as q:
            S = np.array(json.load(q)[str(F["variant"][i])]["snow_sites"], np.float64)
        ld, a, y = (float(F[n][i]) for n in ("lean_dir", "lean", "yaw")); u = np.array([math.cos(ld), -math.sin(ld), 0.0]); K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        M = (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K) @ np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
        return np.array([F["x"][i], F["y"][i], F["z"][i]]) + float(F["scale"][i]) * S[:, :3] @ M.T, S[:, 3] * float(F["scale"][i])

    # -- jets: snow leaves in lumps and fingers, not as an even sheet --------------------------------------
    def jets(self, te, s, seed):
        a = N.fbm3_points(np.stack([te / 0.034, s / 0.24, np.full_like(te, seed * 3.7)], -1), 1.0, 2, 0.55, 2.3, 8100 + seed)
        b = N.fbm3_points(np.stack([te / 0.012, s / 0.085, np.full_like(te, seed * 5.1)], -1), 1.0, 2, 0.6, 2.2, 8200 + seed)
        return a, b

    def split(self, pool, p, v, pre, kg, mist=None, mix=None, heavy=None):
        """Turn sample paths into particles of all classes. p, v: many candidate paths; kg: total mass they carry; heavy: the velocities
        of crumbs and clumps, when they do not fly like the dust."""
        rng = pool.rng; n = len(p)
        if n == 0 or kg <= 0:
            return
        s = dict(SPLIT)
        if mix is not None:
            s = mix
        elif mist is not None:
            k = (1 - mist) / (1 - s["mist"]); s = {a: b * k for a, b in s.items()}; s["mist"] = mist
        for kind, m0 in (("mist", M_MIST / self.q), ("grain", M_GRAIN / self.q)):
            c = poisson(rng, kg * s[kind] / m0); i = rng.integers(0, n, c)
            jit = rng.normal(0, 0.012, (c, 3)); dv = rng.normal(0, 0.028 if kind == "mist" else 0.045, (c, 3)) * np.linalg.norm(v[i], axis=1, keepdims=True)
            if kind == "mist":
                pool.add(A.MIST, p[i] + jit, v[i] + dv, m0, pre=pre[i])
            else:
                pool.add(A.GRAIN, p[i] + jit, v[i] + dv, m0, r=radii(rng, c, 0.0005, 0.0024, 2.2), tau=rng.uniform(90, 170, c), pre=pre[i])
        # crumbs and chunks carry their own true mass
        for kind, ra, rb, pw in ((A.CRUMB, 0.0016, 0.0075, 3.0), (A.CHUNK, 0.0075, 0.030, 3.4)):
            rho = 120.0 if kind == A.CRUMB else 105.0
            z = radii(np.random.default_rng(1), 20000, ra, rb, pw); mean = rho * 4.18879 * np.mean(z ** 3)
            c = poisson(rng, kg * s["crumb" if kind == A.CRUMB else "chunk"] * (0.10 if kind == A.CRUMB else 0.20) / mean); i = rng.integers(0, n, c)
            r = radii(rng, c, ra, rb, pw)
            u = v[i] * (1.0 if kind == A.CRUMB else 0.86) if heavy is None else heavy[i]
            dv = rng.normal(0, 0.06, (c, 3)) * np.linalg.norm(v[i], axis=1, keepdims=True)
            pool.add(kind, p[i] + rng.normal(0, 0.02, (c, 3)), u + dv, rho * 4.18879 * r ** 3, r=r, tau=np.full(c, rho), pre=pre[i])

    # -- the turn ----------------------------------------------------------------------------------------
    def turn(self, pool, t0, dt):
        """Snow leaves the skis in lumps. Each has its own moment, place along the ski, speed and direction, keeps together for a tenth of a
        second and then comes apart: what is seen is a torn cloud, and the hill between its pieces, never an even sheet."""
        r, rng, pl = self.r, pool.rng, self.plan; tm = t0 + 0.5 * dt
        V = float(r.at(r.speed, tm)); d = float(r.at(r.depth, tm)); al = float(r.at(r.alat, tm)); ld = float(r.at(r.load, tm)); f = math.hypot(ld * math.sin(float(r.at(r.lean, tm))), float(r.at(r.stop, tm)))
        if V < 1.0 or d < 0.02:
            return
        os_ = -math.tanh(al / 2.0); rate = float(r.at(pl.rate, tm)); L = pl.lumps
        # the lumps that leave during this step
        k = np.flatnonzero((L["t"] < t0 + dt) & (L["t"] + L["dur"] > t0))
        if len(k):
            on = (np.minimum(L["t"][k] + L["dur"][k], t0 + dt) - np.maximum(L["t"][k], t0)) / L["dur"][k]; kg = L["kg"][k] * on; n = 2200; i = k[rng.choice(len(k), n, p=kg / kg.sum())]
            te = np.clip(L["t"][i] + L["dur"][i] * rng.random(n), t0, t0 + dt); pre = t0 + dt - te
            self._lumps(pool, i, te, pre, float(kg.sum()), V)
        # the thin sheet close to the ski that connects them
        e = rate * (1.0 - PAR["lumps"] - PAR["haze"]) * dt
        if e > 1e-5:
            n = 700; te = t0 + dt * rng.random(n); a = np.clip(PAR["front"] + 0.62 * (rng.random(n) + rng.random(n) - 1.0) - 0.45 * rng.random(n) ** 3, -0.80, 0.90)
            n1, n2 = self.jets(te, a, 1); keep = rng.random(n) < np.clip(0.35 + 1.5 * n1 + 0.7 * n2, 0.0, 1.0); n1, n2 = n1[keep], n2[keep]
            if keep.any():
                self._sheet(pool, te[keep], a[keep], t0 + dt - te[keep], n1, n2, os_, e, V, f, 0.42, dict(PAR, slow=1.1, puff=0.0))
        # the finest dust: whirled up behind the bindings, stays where it was
        e = rate * PAR["haze"] * dt
        if e > 1e-6:
            n = 260; te = t0 + dt * rng.random(n); right = rng.random(n) < 0.5 + 0.12 * os_; M = np.where(right[:, None, None], r.at(r.ski["R"], te), r.at(r.ski["L"], te))
            p = M[:, :3, 3] + M[:, :3, 1] * rng.uniform(-0.8, 0.5, n)[:, None]; p[:, 2] = np.maximum(p[:, 2], r.surf(p[:, 0], p[:, 1]) + 0.02); nn = r.normal(p[:, 0], p[:, 1]); w = r.at(r.vfeet, te); lat = unit(np.cross(unit(w), nn))
            v = w * (0.10 + 0.35 * rng.random(n))[:, None] + nn * (0.4 + 2.4 * rng.random(n) ** 1.5)[:, None] + lat * (os_ * 1.6 * rng.random(n) + 0.7 * rng.normal(size=n))[:, None]
            c = poisson(rng, e / (M_MIST / self.q)); i = rng.integers(0, n, c); pool.add(A.MIST, p[i] + rng.normal(0, 0.03, (c, 3)), v[i] + rng.normal(0, 0.25, (c, 3)), M_MIST / self.q, tau=rng.uniform(0.016, 0.028, c), pre=(t0 + dt - te)[i])
        # bow wave: shins and boots push snow along in front of the legs, the shovels part it; more of it when the skis are pressed down
        E2 = PAR["bow"] * V * d * (0.35 + 0.50 * min(ld, 2.2)) * (0.65 + 0.35 * min(rate / max(pl.top, 1e-6) * 1.6, 1.4))
        self._bow(pool, t0, dt, E2, V, os_, f)

    def _lumps(self, pool, i, te, pre, kg, V):
        r, rng, L = self.r, pool.rng, self.plan.lumps; n = len(i)
        right = L["right"][i] > 0; M = np.where(right[:, None, None], r.at(r.ski["R"], te), r.at(r.ski["L"], te)); X, Y, O = M[:, :3, 0], M[:, :3, 1], M[:, :3, 3]
        sd = L["side"][i]; a = np.clip(L["a"][i] + 0.05 * rng.normal(size=n), -0.85, 0.95)
        p = O + Y * a[:, None] + X * (sd * 0.055)[:, None]; nn = r.normal(p[:, 0], p[:, 1])
        d = unit(X * sd[:, None] + nn * L["rise"][i][:, None] + Y * L["yaw"][i][:, None])
        dep = np.clip(r.surf(p[:, 0], p[:, 1]) - p[:, 2], 0, 0.6); p = p + d * np.minimum(dep / np.maximum(d[:, 2], 0.25), 0.55)[:, None] + rng.normal(size=(n, 3)) * L["r"][i][:, None]
        w = r.at(r.vfeet, te); be = L["be"][i] * V
        # inside a lump the front runs ahead of the back (it is drawn out into a finger) and everything drifts apart
        s = 1.0 + L["str"][i] * rng.normal(size=n); loose = PAR["grow"] * (0.28 + 0.075 * be)
        v = w * (L["al"][i] + 0.035 * rng.normal(size=n))[:, None] + d * (be * np.clip(s, 0.15, 2.0))[:, None] + rng.normal(size=(n, 3)) * loose[:, None]
        vh = w * (0.90 * L["al"][i])[:, None] + d * (PAR["heavy"] * be * np.clip(s, 0.15, 2.0))[:, None] + rng.normal(size=(n, 3)) * (0.7 * loose)[:, None]
        # lumps of one turn differ in how dusty they are; the mix of the step is that of its heaviest lumps
        m = float(np.mean(L["dust"][i])); h = 1.0 - m
        self.split(pool, p, v, pre, kg, mix=dict(mist=m, grain=0.52 * h, crumb=0.26 * h, chunk=0.22 * h), heavy=vh)

    def run_in(self, pool, t0, dt, scale=1.0, high=1.0):
        """Steady spray of the run into the slash stop."""
        PAR = STILL; r, rng = self.r, pool.rng
        V = float(r.at(r.speed, t0)); d = float(r.at(r.depth, t0)); ld = float(r.at(r.load, t0)); ln = float(r.at(r.lean, t0)); al = float(r.at(r.alat, t0))
        if V < 1.0 or d < 0.02:
            return
        slash = float(r.at(r.te["slash"], t0))
        f = ld * abs(math.sin(ln))
        puff = float(N.fbm3_points(np.array([[t0 / 0.16, 3.3, 7.7]]), 1.0, 2, 0.6, 2.2, 8300)[0]); high = high * min(max(1 + 0.36 * PAR["puff"] * puff, 0.6), 1.4)
        E1 = PAR["sheet"] * 1.256 * (f / 1.2) ** PAR["peak"] * (V / 12.0) * scale * (1 - slash) * min(max(1 + PAR["puff"] * puff, 0.25), 2.0)
        E2 = PAR["bow"] * V * d * (0.45 + 0.55 * min(ld, 2.2)) * (0.5 + 0.5 * scale) * (1 - slash)          # shins and tips always plough
        os_ = -math.tanh(al / 2.0)                      # +1: thrown to the skier's right
        # the sheet off the outside edges
        n = 900
        te = t0 + dt * rng.random(n); pre = t0 + dt - te
        a = np.clip(PAR["front"] + 0.62 * (rng.random(n) + rng.random(n) - 1.0) - 0.45 * rng.random(n) ** 3, -0.80, 0.90)
        n1, n2 = self.jets(te, a, 1)
        keep = rng.random(n) < np.clip(0.55 + 0.75 * n1 + 0.35 * n2, 0.04, 1.0); te, a, pre, n1, n2 = te[keep], a[keep], pre[keep], n1[keep], n2[keep]
        self._sheet(pool, te, a, pre, n1, n2, os_, E1 * dt * keep.mean() / 0.55, V, f, high, PAR)
        # bow wave: shins and boots push snow along in front of the legs, the shovels part it
        self._bow(pool, t0, dt, E2, V, os_, f)

    def _sheet(self, pool, te, a, pre, n1, n2, os_, kg, V, f, high, PAR):
        r, rng = self.r, pool.rng; n = len(te)
        if n == 0:
            return
        outer = rng.random(n) < 0.62
        right = outer if os_ > 0 else ~outer
        M = np.where(right[:, None, None], r.at(r.ski["R"], te), r.at(r.ski["L"], te))
        X, Y, O = M[:, :3, 0], M[:, :3, 1], M[:, :3, 3]
        sgn = 1.0 if os_ >= 0 else -1.0
        sd = np.where(rng.random(n) < 0.5 + 0.5 * abs(os_), sgn, -sgn)
        p = O + Y * a[:, None] + X * (sd * 0.055)[:, None]
        nn = r.normal(p[:, 0], p[:, 1])
        d = unit(X * sd[:, None] + nn * (PAR["rise"] * (0.7 + 0.8 * rng.random(n)))[:, None])
        dep = np.clip(r.surf(p[:, 0], p[:, 1]) - p[:, 2], 0, 0.6)
        p = p + d * np.minimum(dep / np.maximum(d[:, 2], 0.25), 0.55)[:, None]
        w = r.at(r.vfeet, te)
        u = np.clip((a + 0.45) / 1.0, 0, 1); L = PAR["lump"]
        al = np.clip(PAR["along_tail"] + (PAR["along"] - PAR["along_tail"]) * u + 0.13 * rng.normal(size=n) + 0.14 * L * n1, 0.22, 1.12)
        top = PAR["out"] * (0.62 + 0.38 * min(f / 1.2, 1.2)) * high
        be = top * rng.random(n) ** PAR["slow"] * np.clip(1.0 + 0.55 * L * n1 + 0.40 * L * n2, 0.25, 2.0)
        v = w * al[:, None] + d * (be * V)[:, None] + nn * (V * 0.035 * n2)[:, None]
        self.split(pool, p, v, pre, kg)

    def _bow(self, pool, t0, dt, kgps, V, os_, f):
        r, rng = self.r, pool.rng
        n = 420
        te = t0 + dt * rng.random(n); pre = t0 + dt - te
        right = rng.random(n) < 0.5 + 0.18 * os_
        ank = np.where(right[:, None], r.at(r.pt["ankle_R"], te), r.at(r.pt["ankle_L"], te)); kne = np.where(right[:, None], r.at(r.pt["knee_R"], te), r.at(r.pt["knee_L"], te))
        M = np.where(right[:, None, None], r.at(r.ski["R"], te), r.at(r.ski["L"], te))
        w = r.at(r.vfeet, te); tv = unit(w)
        # where the shin leaves the snow
        z = r.surf(ank[:, 0], ank[:, 1]) - ank[:, 2]; ax = unit(kne - ank)
        p = ank + ax * np.clip(z / np.maximum(ax[:, 2], 0.3), 0.0, 0.42)[:, None]
        nn = r.normal(p[:, 0], p[:, 1]); lat = unit(np.cross(tv, nn))
        side = rng.normal(size=n)
        p = p + tv * 0.10 + lat * (0.075 * np.clip(side, -1.6, 1.6))[:, None]
        n1, n2 = self.jets(te, side * 0.12, 2)
        al = np.clip(0.84 + 0.10 * rng.normal(size=n) + 0.10 * n1, 0.45, 1.10)
        up = np.abs(PAR["shin_up"] * (0.95 + 1.0 * rng.normal(size=n))) * np.clip(1 + 0.8 * n1 + 0.5 * n2, 0.2, 2.2) * (0.8 + 0.35 * min(f, 1.6))
        v = w * al[:, None] + nn * (V * up)[:, None] + lat * (V * (0.13 * side + 0.07 * os_))[:, None]
        burst = np.clip(0.55 + 0.9 * n1, 0.0, 1.6)
        k = rng.random(n) < burst / 1.6
        self.split(pool, p[k], v[k], pre[k], kgps * 0.55 * dt * k.mean() * 1.6 / 0.60)
        # shovels: two small wings where the tips cut in
        a = rng.uniform(0.42, 0.82, n); sd = np.where(rng.random(n) < 0.5 + 0.3 * os_, 1.0, -1.0)
        p = M[:, :3, 3] + M[:, :3, 1] * a[:, None] + M[:, :3, 0] * (0.06 * sd)[:, None]
        nn = r.normal(p[:, 0], p[:, 1]); dep = np.clip(r.surf(p[:, 0], p[:, 1]) - p[:, 2], -0.05, 0.5)
        ok = dep > -0.02
        p = p + nn * np.maximum(dep, 0)[:, None]; d = unit(M[:, :3, 0] * sd[:, None] + nn * 0.7)
        v = w * np.clip(0.66 + 0.14 * rng.normal(size=n), 0.2, 1.0)[:, None] + d * (V * 0.21 * rng.random(n) ** 0.8)[:, None]
        self.split(pool, p[ok], v[ok], pre[ok], kgps * 0.45 * dt * ok.mean())

    # -- landings ------------------------------------------------------------------------------------------
    def hit(self, k):
        """EV.LANDINGS tells what a landing at the speed v (straight down, m/s) throws up. The harder he really comes down, the more snow
        flies, the higher and for the longer; s = how much harder than that. pace = how fast he still is in the bottom of the hole."""
        L = EV.LANDINGS[min(k, len(EV.LANDINGS) - 1)]; r = self.r; tl = self.lands[k]; vz = abs(float(r.at(r.te["vel"], tl - 0.02)[2])); s = min(max(vz / L["v"], 0.6), 2.0) * (PAR["hit"] if k == 0 else 1.0)
        t = tl + np.linspace(0.0, 0.45, 40); w = r.at(r.veye, t); nn = r.normal(*r.at(r.eye, t)[:, :2].T); pace = float(np.linalg.norm(w - nn * np.sum(w * nn, 1, keepdims=True), axis=1).min())
        return dict(L, s=s, kg=L["kg"] * s ** 1.5, dur=L["dur"] * s ** 0.6, up=(L["up"][0] * s ** 0.3, L["up"][1] * s ** 0.45), pace=pace)

    def landing(self, pool, t0, dt, k):
        L = self.hits[k]; tl = self.lands[k]; r, rng = self.r, pool.rng
        u = (t0 + 0.5 * dt - tl) / L["dur"]
        if not 0.0 <= u <= 1.0:
            return
        hard = L["crater"] > 0
        kg = L["kg"] * (math.sin(math.pi * u ** (0.55 if hard else 0.7)) ** 2) / ((0.46 if hard else 0.5) * L["dur"]) * dt
        n = 1400
        te = t0 + dt * rng.random(n); pre = t0 + dt - te
        right = rng.random(n) < 0.5
        M = np.where(right[:, None, None], r.at(r.ski["R"], te), r.at(r.ski["L"], te))
        a = rng.uniform(-0.85, 0.95, n); b = rng.normal(0, 0.10, n) + np.where(right, 0.10, -0.10)
        p = M[:, :3, 3] + M[:, :3, 1] * a[:, None] + M[:, :3, 0] * b[:, None]
        p[:, 2] = r.surf(p[:, 0], p[:, 1]) + 0.01
        nn = r.normal(p[:, 0], p[:, 1]); w = r.at(r.vfeet, te); wt = w - nn * np.sum(w * nn, 1, keepdims=True)
        tv = unit(wt); lat = unit(np.cross(tv, nn))
        if hard:                            # the hole stops him: the snow goes on at the pace he has left in it, so he is through the cloud as soon as he picks up speed
            wt = tv * np.minimum(np.linalg.norm(wt, axis=1), L["pace"])[:, None]
        face = rng.random(n) < L["face"]
        psi = rng.uniform(0, 2 * np.pi, n); n1, n2 = self.jets(te * 0.5 + psi * 0.02, a, 5 + k)
        out = lat * np.sign(b)[:, None] * np.abs(np.cos(psi))[:, None] + tv * (np.sin(psi) * 0.8)[:, None]
        up = L["up"][0] + (L["up"][1] - L["up"][0]) * rng.random(n) ** 1.1
        amp = np.clip(1 + 0.55 * n1 + 0.35 * n2, 0.3, 1.9)
        v1 = wt * np.clip(0.55 + 0.20 * rng.normal(size=n), 0.0, 1.1)[:, None] + out * (rng.uniform(0.8, 4.6, n) * amp)[:, None] + nn * (0.80 * up * amp)[:, None]
        v2 = wt * np.clip(L["along"] + (0.16 if hard else 0.09) * rng.normal(size=n), 0.5, 1.15 if not hard else 1.4)[:, None] + lat * (1.1 * rng.normal(size=n))[:, None] + nn * (up * amp)[:, None]
        v = np.where(face[:, None], v2, v1)
        if L["swirl"] > 0:                  # the snow in front of the lens tumbles: no two handfuls fly the same way, so nothing lines up into rays
            v = v + self.swirl(te, a, b, 60 + k) * (L["swirl"] * np.where(face, 1.0, 0.6))[:, None]
        if hard:                            # it bursts out in handfuls with gaps between them
            keep = rng.random(n) < np.clip(0.42 + 1.5 * n1 + 0.8 * n2, 0.0, 1.0)
            if keep.any():
                self.split(pool, p[keep], v[keep], pre[keep], kg, mix=dict(mist=0.48, grain=0.35, crumb=0.10, chunk=0.07))
            # it blows out a crater: a crown of snow leaves low in all directions ...
            h = L["crater"]; psi = rng.uniform(0, 2 * np.pi, n); n1, n2 = self.jets(psi * 0.10, te, 25 + k); o = lat * np.cos(psi)[:, None] + tv * (0.65 * np.sin(psi))[:, None]
            keep = rng.random(n) < np.clip(0.45 + 1.4 * n1 + 0.7 * n2, 0.0, 1.0); g = (0.55 + 0.75 * rng.random(n)) * np.clip(1 + 0.6 * n1, 0.5, 1.6)
            v = wt * (0.75 + 0.20 * rng.normal(size=n))[:, None] + o * (6.4 * g)[:, None] + nn * ((3.0 + 2.2 * rng.random(n)) * g)[:, None]
            q = p + o * (0.25 + 0.35 * u) + rng.normal(0, 0.04, (n, 3)); q[:, 2] = np.maximum(q[:, 2], r.surf(q[:, 0], q[:, 1]) + 0.01)
            if keep.any():
                self.split(pool, q[keep], v[keep], pre[keep], 0.75 * h * kg, mix=dict(mist=0.28, grain=0.41, crumb=0.14, chunk=0.17))
            # ... and clumps go up in front of him and rain down round his head a moment later
            v = wt * rng.uniform(0.9, 2.0, n)[:, None] + lat * (1.5 * rng.normal(size=n))[:, None] + nn * rng.uniform(4.5, 9.5, n)[:, None]
            self.split(pool, p, v, pre, 0.16 * h * kg, mix=dict(mist=0.05, grain=0.25, crumb=0.25, chunk=0.45))
        else:
            self.split(pool, p, v, pre, kg, mist=0.52)

    def swirl(self, te, a, b, seed):
        """Velocity noise (about 1 m/s) that is alike within a few centimetres of the ski and a hundredth of a second."""
        q = np.stack([te / 0.013, a / 0.10, b / 0.08], -1)
        return np.stack([N.fbm3_points(q, 1.0, 2, 0.6, 2.2, 8400 + 10 * seed + j) for j in range(3)], -1) * 3.2

    # -- the slash stop --------------------------------------------------------------------------------------
    def slash(self, pool, t0, dt):
        r, rng = self.r, pool.rng; S = EV.SLASH
        s = float(r.at(r.te["slash"], t0)); V = float(r.at(r.speed, t0)); d = float(r.at(r.depth, t0))
        if t0 < 32.0 or s < 0.01 or V < 0.35:
            return
        w0 = r.at(r.vfeet, t0); head = math.atan2(w0[0], w0[1]); yaw = float(r.at(r.te["ski_yaw"], t0))
        kg = S["share"] * RHO_S * V * d * 1.75 * abs(math.sin(yaw - head)) * dt * min(1.0, 3.0 * s)
        n = 1800
        te = t0 + dt * rng.random(n); pre = t0 + dt - te
        right = rng.random(n) < 0.35                    # the downhill ski does most of the ploughing
        M = np.where(right[:, None, None], r.at(r.ski["R"], te), r.at(r.ski["L"], te))
        a = rng.uniform(-0.88, 0.95, n); n1, n2 = self.jets(te, a, 9)
        p = M[:, :3, 3] + M[:, :3, 1] * a[:, None]
        w = r.at(r.vfeet, te); nn = r.normal(p[:, 0], p[:, 1]); tv = unit(w - nn * np.sum(w * nn, 1, keepdims=True))
        p = p + tv * (0.10 + 0.10 * rng.random(n))[:, None]
        p[:, 2] = np.maximum(r.surf(p[:, 0], p[:, 1]) + 0.01, p[:, 2])
        lat = unit(np.cross(tv, nn))                   # to the right of the travel direction
        ph = np.radians(S["yaw"]) + 0.20 * rng.normal(size=n) + 0.22 * a
        dr = tv * np.cos(ph)[:, None] + lat * np.sin(ph)[:, None]
        amp = np.clip(1 + 0.42 * n1 + 0.30 * n2, 0.35, 1.8)
        al = np.clip(0.98 + 0.17 * rng.normal(size=n), 0.5, 1.5) * (0.92 + 0.10 * n1)
        up = (0.10 + 0.66 * rng.random(n) ** 1.15) * amp
        # a share goes nearly straight up, rains down for a second in the low sun and leaves its dust hanging there
        hi = rng.random(n) < S["high"]; up[hi] = (0.62 + 0.55 * rng.random(int(hi.sum()))) * (0.75 + 0.25 * amp[hi]); al[hi] *= 0.80
        keep = rng.random(n) < np.clip(0.55 + 0.7 * n1 + 0.3 * n2, 0.05, 1)
        v = dr * (V * al)[:, None] + nn * (V * up + 0.35)[:, None]
        self.split(pool, p[keep], v[keep], pre[keep], kg * keep.mean() / 0.55)

    # -- small things ----------------------------------------------------------------------------------------
    def contacts(self):
        """When a pole meets the snow and leaves it: (moment, side, kg, True = the basket comes out). The moments are read from the rig, near
        the planned pole plants; when the basket brushes the snow once more on its way back, only a little flies. Before the take-off every
        push counts, poles that rest in the snow do not."""
        r = self.r; out = []; off = float(r.te["takeoffs"][0])
        for s in "LR":
            H = r.hand[s]; tip = H[:, :3, 3] - 1.11 * H[:, :3, 2]; dip = r.surf(tip[:, 0], tip[:, 1]) - tip[:, 2]; v = np.linalg.norm(np.gradient(tip, 1 / HZ, axis=0), axis=1); on = dip > 0.0
            begin = np.flatnonzero(on[1:] & ~on[:-1]) + 1; last = -9.0; plan = [float(a) for a, q in r.te["plants"] if (q > 0) == (s == "R")]
            for i in begin:
                t = float(r.t[i]); j = i + int(np.argmin(on[i:i + 200])) if not on[i:i + 200].all() else i + 200; j = min(j, len(on) - 1)
                hit = any(-0.12 < t - a < 0.28 for a in plan); push = t < off and v[i] > 0.6 and t > 0.5
                if hit or push:
                    again = t - last < 0.5; last = t; out.append((t, s, 0.012 if again else 0.034 if hit else 0.045, False)); out.append((float(r.t[j]) - 0.02, s, 0.008 if again else 0.014, True))
            # a plant that only brushes the surface still stirs a little
            for a in plan:
                k = (r.t > a - 0.12) & (r.t < a + 0.28)
                if not on[k].any() and dip[k].max() > -0.06:
                    out.append((float(r.t[k][np.argmax(dip[k])]), s, 0.012, False))
        return sorted(out)

    def poles(self, pool, t0, dt):
        r, rng = self.r, pool.rng
        for te_, s, kg, leaves in self.sticks:
            dur = 0.05 if leaves else 0.075; u = (t0 + 0.5 * dt - te_) / dur
            if not 0 <= u <= 1:
                continue
            f = lambda q: r.at(r.hand[s], q)[:3, 3] - r.at(r.hand[s], q)[:3, 2] * 1.11
            tip = f(t0); w = (f(t0 + 0.01) - f(t0 - 0.01)) / 0.02; z = float(r.surf(tip[0], tip[1]))
            if tip[2] > z + 0.12:
                continue
            ax = r.at(r.hand[s], t0)[:3, 2]; tip = tip + ax * max((z - tip[2]) / max(ax[2], 0.2), 0.0); nn = r.normal(tip[0:1], tip[1:2])[0]; w = w - nn * min(float(w @ nn), 0.0)
            n = 90; pre = dt * rng.random(n); psi = rng.uniform(0, 2 * np.pi, n); g = rng.uniform(0.35, 1.3, n); o = np.stack([np.cos(psi), np.sin(psi), np.zeros(n)], -1)
            v = w * (rng.uniform(0.25, 0.60, n) if leaves else rng.uniform(0.05, 0.30, n))[:, None] + o * (0.75 * g)[:, None] + nn * ((0.5 + 1.1 * rng.random(n)) * g)[:, None]
            self.split(pool, tip + o * (0.035 + 0.02 * rng.random(n))[:, None], v, pre, kg * dt / dur * 2 * math.sin(math.pi * u) ** 2, mist=0.42)

    def crest(self, pool, t0, dt):
        """The slide down the hard crest before the take-off: the skis scrape off a little dry snow that runs down beside them."""
        r, rng = self.r, pool.rng; V = float(r.at(r.speed, t0))
        if V < 0.25 or t0 > float(r.te["takeoffs"][0]) or float(r.at(r.ground, t0)) < 0.5:
            return
        for s in "LR":
            n = 160; te = t0 + dt * rng.random(n); pre = t0 + dt - te; M = r.at(r.ski[s], te); a = rng.uniform(-0.85, 0.88, n); sd = np.where(rng.random(n) < 0.5, 1.0, -1.0)
            p = M[:, :3, 3] + M[:, :3, 1] * a[:, None] + M[:, :3, 0] * (sd * rng.uniform(0.045, 0.065, n))[:, None]; h = r.surf(p[:, 0], p[:, 1]); ok = p[:, 2] < h + 0.03; p[:, 2] = h + 0.006
            nn = r.normal(p[:, 0], p[:, 1], 0.2); w = r.at(r.vfeet, te); n1, n2 = self.jets(te * 0.4, a, 41 if s == "L" else 42); ok &= rng.random(n) < np.clip(0.30 + 1.6 * n1 + 0.8 * n2, 0.0, 1.0)
            if not ok.any():
                continue
            v = w * np.clip(0.70 + 0.18 * rng.normal(size=n), 0.2, 1.1)[:, None] + M[:, :3, 0] * (sd * V * 0.16 * rng.random(n))[:, None] + nn * (V * 0.11 * rng.random(n) ** 1.5)[:, None]
            e = PAR["scrape"] * V / 3.0 * dt * ok.mean() / 0.35; self.split(pool, p[ok], v[ok], pre[ok], 0.5 * e, mix=dict(mist=0.10, grain=0.50, crumb=0.40, chunk=0.0))
            c = poisson(rng, 260 * min(V, 4.0) / 3.0 * dt * ok.mean() / 0.35); i = rng.choice(np.flatnonzero(ok), c); q = radii(rng, c, 0.0020, 0.0085, 2.6)          # small plates and crumbs that go on sliding
            pool.add(A.CHUNK, p[i], v[i] * rng.uniform(0.7, 1.1, (c, 1)), 105.0 * 4.18879 * q ** 3, r=q, tau=np.full(c, 105.0), pre=pre[i])

    def lip(self, pool, t0, dt):
        """The skis push the soft edge of the nose over the brink: a few clods and loose grains leave with him and fall beside him. What the
        tips shove ahead flies in front of him, what crumbles off beside the skis drops straight down, the tails knock off the last of it."""
        r, rng = self.r, pool.rng; off = float(r.te["takeoffs"][0])
        if not off - 0.40 < t0 < off + 0.20:
            return
        V = float(r.at(r.speed, t0)); w = r.at(r.vfeet, min(t0, off))
        for s in "LR":
            M = r.at(r.ski[s], t0); q = M[:3, 3] + M[:3, 1] * np.linspace(-0.85, 0.95, 37)[:, None]; ly = np.array([surface.edge_y(float(x)) for x in q[:, 0]])
            on = float((np.exp(-((q[:, 1] - ly) / 0.20) ** 2) * (q[:, 2] < r.surf(q[:, 0], np.minimum(q[:, 1], ly - 0.10)) + 0.10)).sum()) / 7.0 * min(V / 4.5, 1.2)
            if on < 0.02:
                continue
            n = 500; te = t0 + dt * rng.random(n); pre = t0 + dt - te; ahead = rng.random(n) < 0.55
            x = M[0, 3] + np.where(ahead, rng.normal(0, 0.10, n), rng.normal(0, 0.38, n)); lp = np.array([surface.edge_y(float(b)) for b in x])
            p = np.stack([x, lp + rng.uniform(-0.10, 0.22, n), np.zeros(n)], -1); p[:, 2] = r.surf(p[:, 0], lp - 0.10) - rng.uniform(-0.03, 0.13, n)
            n1, n2 = self.jets(te, x, 11); keep = rng.random(n) < np.clip(0.10 + 2.2 * n1 + 1.4 * n2, 0.0, 1.0) ** 2           # clods and gaps, not a curtain
            f = np.where(ahead, 0.98 + 0.17 * rng.normal(size=n) + 0.15 * n1, 0.40 + 0.20 * rng.normal(size=n) + 0.25 * n1); f = np.clip(f, 0.1, 1.4)
            v = w * f[:, None] + np.stack([np.where(ahead, 0.55, 0.30) * rng.normal(size=n), np.zeros(n), np.where(ahead, 1.0 * rng.random(n), -0.2 * rng.random(n))], -1)
            if keep.any():
                self.split(pool, p[keep], v[keep], pre[keep], PAR["lip"] * on * dt * keep.mean(), mix=dict(mist=0.05, grain=0.27, crumb=0.32, chunk=0.36))          # what is seen are the pieces, hardly any dust
            # some fist-sized clods, heavy enough to keep up with him on the way down
            c = poisson(rng, PAR["clods"] * on * dt); j = rng.integers(0, n, c); k = radii(rng, c, 0.022, 0.060, 2.4)
            pool.add(A.CHUNK, p[j], v[j] + rng.normal(0, 0.25, (c, 3)), 115.0 * 4.18879 * k ** 3, r=k, tau=np.full(c, 115.0), pre=pre[j])

    def dump(self, pool, t0, dt, d):
        """One branch after the other lets its load go. It runs off in strings: thin streams that start and stop one by one,
        stretch while they fall and drag a veil of dust behind them. What they hit further down goes on as new strings."""
        rng = pool.rng; nb = d["branches"]; key = d.get("key", int(d["t"] * 100)); tm = t0 + 0.5 * dt; R = d["R"]; r0, r1 = d["reach"]; M = 28
        for k in range(nb):
            f = k / max(nb - 1, 1); q, w, e, g = (N.rnd(k, j, key, 31) for j in (1, 2, 3, 4))
            h = d["h"][1] + (d["h"][0] - d["h"][1]) * f + 0.5 * (q - 0.5); tb = d["t"] + (f * d["down"] if d["down"] > 0 else (f - 1.0) * d["down"]) + 0.12 * g
            az = d["az"] + ((0.31 + 0.618 * k) % 1.0 - 0.5 + 0.2 * (e - 0.5)) * d["width"] / R; dr = np.array([math.sin(az), math.cos(az)]); tg = np.array([dr[1], -dr[0]])
            kg = d["kg"] / nb * (0.45 + 1.1 * w); tip = r1 * (0.78 + 0.22 * e)
            if d.get("pads"):
                az, h, tip = d["pads"][k]; tip = 1.10 * tip / R; r0 = 0.62 * tip; h += 0.25 * (tip - r0) * R; dr = np.array([math.sin(az), math.cos(az)]); tg = np.array([dr[1], -dr[0]])
            for j in range(3):
                dz = j * (0.55 + 0.75 * N.rnd(k, 10 + j, key, 31)) if j else 0.0
                t1 = tb + (0.05 + math.sqrt(2 * dz / 9.0) if j else 0.0)
                if h - dz < 0.5 or not 0 < tm - t1 < 1.6 * d["dur"]:
                    continue
                g = np.random.default_rng((key, k, j)); du = d["dur"] * (0.30 + 0.60 * g.random(M)); ts = t1 + 0.8 * d["dur"] * g.random(M) ** 1.2; m = g.random(M) ** 3 + 0.03; m *= (0.60, 0.22, 0.18)[j] * kg / m.sum()
                rr = r0 + (tip - r0) * g.random(M) ** 0.7; side = g.normal(size=M) * (0.06 + 0.16 * rr); hs = 0.06 * g.normal(size=M); wide = 0.008 + 0.030 * g.random(M) ** 2
                a = 6.2832 * g.random(M); c = (0.08, 0.35, 0.45)[j] * g.random(M); out = d["push"] * (0.2 + 0.8 * g.random(M)) * (1.0, 0.5, 0.4)[j]
                u = (tm - ts) / du; rate = np.where((u > 0) & (u < 1), 6 * u * (1 - u), 0.0) * m / du
                if rate.sum() <= 0:
                    continue
                n = 40 * int((rate > 0).sum()); i = rng.choice(M, n, p=rate / rate.sum())
                x = d["trunk"] + dr * (rr[i] * R)[:, None] + tg * side[i][:, None] + rng.normal(size=(n, 2)) * wide[i][:, None]
                z = d["z0"] + h - dz - 0.40 * (rr[i] - r0) * R + hs[i] + 0.02 * rng.normal(size=n)
                v = np.stack([out[i] * dr[0] + c[i] * np.cos(a[i]), out[i] * dr[1] + c[i] * np.sin(a[i]), -0.3 - 0.5 * g.random(M)[i] + 0.10 * rng.normal(size=n)], 1)
                self.split(pool, np.concatenate([x, z[:, None]], 1), v, dt * rng.random(n), rate.sum() * dt, mist=(1.0, 1.7, 1.7)[j] * d["mist"])


# --- windows of the film -------------------------------------------------------------------------------------

_te = {}


def windows():
    """name, first emission, last emission, end of the run, what is emitted, box (m): (left, right, back, front, up), cell, wind.
    The first two follow the telemetry: the slide over the crest and the take-off, then the landing, a larger box for a harder one."""
    if not _te:
        z = np.load(os.path.join(C.ASSETS, "telemetry.npz")); _te.update({k: z[k] for k in ("t", "speed", "vel", "feet", "takeoffs", "landings")})
    t = _te["t"]; off = float(_te["takeoffs"][0]); down = float(_te["landings"][0, 0]); go = t[(t > 0.6) & (_te["speed"] > 0.2)]; go = min(float(go[0]) if len(go) else 3.5, off - 0.9)
    fa, fb = (np.array([np.interp(q, t, _te["feet"][:, j]) for j in range(3)]) for q in (go, down)); dive = round(math.degrees(math.atan2(fa[2] - fb[2], fb[1] - fa[1])), 1)
    vz = abs(float(np.interp(down - 0.02, t, _te["vel"][:, 2]))); m = max(vz / 7.6 - 1.0, 0.0); wide = 3.84 * (1 + 0.25 * min(m, 1)); r5 = lambda v: round(v * 20) / 20          # noqa: E731
    turn = (-3.84, 3.84, -3.3, 4.38, 2.70)
    W = [dict(name="lip", t0=r5(go - 0.10), t1=r5(off + 0.45), t2=r5(down + 0.30), what="poles,crest,lip", box=(-2.4, 2.4, -2.2, 5.5, 5.76), h=0.06, wind=(0.35, 0.6), tilt=dive),
         dict(name="land1", t0=r5(down - 0.10), t1=6.95, t2=8.0, what="land0,turn", box=(-wide, wide, -3.0 * wide / 3.84, 4.68 * wide / 3.84, 3.36 * (1 + 0.55 * min(m, 1))), h=0.06, wind=(0.1, 0.2)),
         ]
    ed = [6.95, 7.70, 10.10, 12.60, 14.95, 16.28, 17.88, 19.25, 20.25, 22.40, 23.40, 24.80]
    for a, b in zip(ed[:-1], ed[1:]):
        W.append(dict(name="t%05.2f" % a, t0=a, t1=b, t2=b + TAIL, what="turn,poles", box=turn, h=0.06, wind=(0.1, 0.1)))
    W.append(dict(name="land2", t0=25.10, t1=26.25, t2=27.35, what="land1,turn,poles", box=(-3.84, 3.84, -3.0, 4.68, 3.36), h=0.06, wind=(0.1, 0.1)))
    ed = [26.25, 27.88, 29.55, 30.62, 31.63, 32.70]
    for a, b in zip(ed[:-1], ed[1:]):
        W.append(dict(name="t%05.2f" % a, t0=a, t1=b, t2=b + TAIL, what="turn,poles", box=turn, h=0.06, wind=(0.1, 0.1)))
    W.append(dict(name="slash", t0=32.70, t1=34.75, t2=39.99, what="run_in,slash", box=(-4.8, 8.0, -3.0, 9.8, 4.80), h=0.08, wind=EV.SLASH["drift"], stop=34.0))
    W.append(dict(name="d_gate", t0=20.58, t1=22.3, t2=23.1, what="dump0", box=(-2.4, 2.4, -2.4, 2.4, 6.72), h=0.06, wind=(0.1, 0.1), at=0))
    W.append(dict(name="d_curtain", t0=28.85, t1=30.25, t2=30.95, what="dump1", box=(-3.1, 3.1, -3.1, 3.1, 6.4), h=0.065, wind=(0.15, 0.1), at=1))
    W.append(dict(name="d_uphill", t0=37.63, t1=38.8, t2=39.99, what="dump2", box=(-3.6, 3.6, -3.6, 3.6, 7.8), h=0.08, wind=(0.35, 0.15), at=2))
    for k, w in enumerate(W):
        w["id"] = D.DUMP_ID + w["at"] if "at" in w else k
    assert len(W) - 3 <= D.DUMP_ID
    return W


TAIL = 1.25          # seconds a window is followed after its last emission
UNTIL = [99.0]       # --until: stop earlier, for trials


def even(x, m=16):
    return int(math.ceil(x / m - 1e-6)) * m


def run(name, q=1.0, frames=None, verbose=True):
    r = Ride(); E = Emitter(r, q)
    w = next(a for a in windows() if a["name"] == name); w["t2"] = min(w["t2"], UNTIL[0])
    h = w["h"] / q ** (1 / 3)
    box = w["box"]; shape = (even((box[1] - box[0]) / h), even((box[3] - box[2]) / h), even(box[4] / h))
    tm = 0.5 * (w["t0"] + w["t1"])
    still = "at" in w
    if still:
        d = E.dumps[w["at"]]; c0 = np.array([d["c"][0], d["c"][1], d["z0"]])
        print("[%s] tree at (%.2f, %.2f), %.1f m high, crown radius %.1f" % (name, *d["trunk"], d["H"], d["R"]), flush=True)
    else:
        c0 = r.at(r.feet, tm)
    if "tilt" in w:
        deg = w["tilt"]
    else:
        y0, y1 = (c0[1] - 2, c0[1] + 2) if still else (r.at(r.feet, w["t0"])[1] - 1, r.at(r.feet, w["t1"])[1] + 3)
        x_ = c0[0]; deg = math.degrees(math.atan2(float(r.surf(x_, y0) - r.surf(x_, y1)), y1 - y0))
    T = Tilt(c0, deg)
    # snow surface under the whole path of the window
    ts = np.arange(w["t0"], w["t2"] + 1e-6, 1 / HZ)
    foot = T.loc(np.tile(c0, (len(ts), 1)) if still else r.at(r.feet, np.minimum(ts, w.get("stop", 99.0))))
    if still and False:
        foot[:] = 0
    x0, x1 = foot[:, 0].min() + box[0] - 0.5, foot[:, 0].max() + box[1] + 0.5; y0_, y1_ = foot[:, 1].min() + box[2] - 0.5, foot[:, 1].max() + box[3] + 0.5
    hres = 0.06; hm = T.heights(r, x0, x1, y0_, y1_, hres)
    if verbose:
        print("[%s] tilt %.1f cells %s h %.3f surface %s" % (name, deg, shape, h, hm.shape), flush=True)
    win = A.Window(shape, h, wind=(w["wind"][0], w["wind"][1], 0.0) if len(w["wind"]) == 2 else w["wind"])
    g = T.dloc(np.array([0.0, 0.0, -G]))
    dt = 1 / HZ
    rng = np.random.default_rng(9000 + w["id"])
    cap = 1 << 16
    P = np.zeros((cap, A.NCOL), np.float32); K = np.zeros(cap, np.int8); I = np.zeros(cap, np.uint32); n = 0; made = 0
    what = w["what"].split(","); D_ = PAR if "turn" in what else STILL
    caps_of = lambda t: skier_capsules(r, T, t)
    dump_dir = os.path.join(D.PARTS, name); os.makedirs(dump_dir, exist_ok=True)
    for f in os.listdir(dump_dir):
        os.remove(os.path.join(dump_dir, f))
    ground0 = None; tic = time.time(); clock = np.zeros(8)
    ns = int(round((w["t2"] - w["t0"]) * HZ))
    for it in range(ns + 1):
        t = w["t0"] + it * dt
        # frames sit on multiples of 8 steps from t = 0
        k240 = int(round(t * HZ))
        if k240 % 8 == 0 and n > 0:
            D.write_part(os.path.join(dump_dir, "%04d.npz" % (k240 // 8)), r, k240 // 8, T, P[:n], K[:n], I[:n], w["id"])
        if it == ns:
            break
        a = time.time()
        fl = foot[min(it, len(foot) - 1)]
        cx, cy = fl[0] + box[0], fl[1] + box[2]
        i0, i1 = int((cx - x0) / hres), int((cx + shape[0] * h - x0) / hres); j0, j1 = int((cy - y0_) / hres), int((cy + shape[1] * h - y0_) / hres)
        low = float(np.percentile(hm[max(i0, 0):i1:4, max(j0, 0):j1:4], 12)) - 0.12
        ground0 = low if ground0 is None else ground0 + (low - ground0) * 0.05
        win.place(np.round(np.array([cx, cy, ground0]) / h).astype(np.int64)); gc = win.corner
        clock[0] += time.time() - a; a = time.time()
        # --- new snow
        if t < w["t1"]:
            pool = Pool(rng)
            if "turn" in what:
                E.turn(pool, t, dt)
            if "run_in" in what:
                E.run_in(pool, t, dt)
            if "poles" in what:
                E.poles(pool, t, dt)
            if "crest" in what:
                E.crest(pool, t, dt)
            if "lip" in what:
                E.lip(pool, t, dt)
            if "slash" in what:
                E.slash(pool, t, dt)
            for k in range(3):
                if "land%d" % k in what:
                    E.landing(pool, t, dt, k)
                if "dump%d" % k in what:
                    E.dump(pool, t, dt, E.dumps[k])
            for kind, qn, pw in pool.out:
                m = len(kind)
                while n + m > len(P):
                    P = np.concatenate([P, np.zeros_like(P)]); K = np.concatenate([K, np.zeros_like(K)]); I = np.concatenate([I, np.zeros_like(I)])
                qn[:, 0:3] = T.loc(pw); qn[:, 3:6] = T.dloc(qn[:, 3:6].astype(np.float64))
                P[n:n + m] = qn; K[n:n + m] = kind; I[n:n + m] = np.arange(made, made + m, dtype=np.uint32); n += m; made += m
        clock[1] += time.time() - a; a = time.time()
        # --- air
        gust = 1.0 + 0.35 * N.n2(t * 0.7, 3.3, 77)
        caps = np.zeros((0, 13)) if still else caps_of(t)
        win.advect(dt); clock[2] += time.time() - a; a = time.time()
        A.solids(win.solid, hm, x0, y0_, hres, *gc, h, caps, win.wind)
        A.sponge(win.U, win.V, win.W, win.wind[0] * gust, win.wind[1] * gust, win.wind[2], 5)
        clock[3] += time.time() - a; a = time.time()
        beta = np.zeros(max(n, 1), np.float32)
        o, cnt = A.bins(P[:n], gc[0], h, shape[0], 4)
        A.deposit(P[:n], K[:n], o, cnt, win.U, win.V, win.W, win.A[0], win.B[0], win.A[1], win.B[1], win.A[2], win.B[2], *gc, h, dt, beta, 1.0)
        A.drag_air(win.U, win.A[0], win.B[0]); A.drag_air(win.V, win.A[1], win.B[1]); A.drag_air(win.W, win.A[2], win.B[2])
        clock[4] += time.time() - a; a = time.time()
        A.bodies(win.U, win.V, win.W, win.solid, *gc, h, caps, 0.985)
        win.project(2)
        clock[5] += time.time() - a; a = time.time()
        A.coarse(win.U, win.V, win.W, win.C)
        A.move(P[:n], K[:n], I[:n], win.U, win.V, win.W, win.C, *gc, h, dt, t + dt, beta, g, hm, x0, y0_, hres, caps, win.wind, D_["turb"], D_["fall"], D_["life"], D_["life_fine"], 5)
        if it % 4 == 3 and n and D_["shed"] > 0:
            hit = np.zeros(n, np.uint8); A.shedding(P[:n], K[:n], I[:n], win.U, win.V, win.W, *gc, h, D_["shed"] * (4 if still else 1) * 4 * dt, it, 5, hit)
            j = np.flatnonzero(hit); m = len(j)
            if m:
                while n + m > len(P):
                    P = np.concatenate([P, np.zeros_like(P)]); K = np.concatenate([K, np.zeros_like(K)]); I = np.concatenate([I, np.zeros_like(I)])
                q = np.zeros((m, A.NCOL), np.float32); q[:, 0:6] = P[j, 0:6]; q[:, A.MASS] = M_SHED; q[:, A.TAU] = rng.uniform(0.016, 0.030, m); q[:, A.SIZE] = 0.020
                P[n:n + m] = q; K[n:n + m] = A.MIST; I[n:n + m] = np.arange(made, made + m, dtype=np.uint32); n += m; made += m
        clock[6] += time.time() - a; a = time.time()
        if it % 2 == 0 and n:
            D.puff_size(P[:n], K[:n], o, cnt, win.solid, *gc, h, dt * 2)
        if it % 12 == 0 and n:
            alive = P[:n, A.MASS] > 0
            # what has fallen far behind him never comes back into view
            if not still:
                e = T.loc(r.at(r.eye, t + dt)[None])[0]
                gone = (P[:n, 1] < e[1] - 5.0) if t < 33.0 else (P[:n, 1] < e[1] - 9.0)
                alive &= ~gone
            m = int(alive.sum())
            P[:m] = P[:n][alive]; K[:m] = K[:n][alive]; I[:m] = I[:n][alive]; n = m
        clock[7] += time.time() - a
        if verbose and it % 120 == 0:
            U = max(np.abs(win.U).max(), np.abs(win.V).max(), np.abs(win.W).max())
            print("[%s] t %.2f  n %7d  made %8d  |u|max %.1f  %.1fs" % (name, t, n, made, U, time.time() - tic), flush=True)
    if verbose:
        print("[%s] done in %.1fs, clock place %.1f emit %.1f advect %.1f solids %.1f couple %.1f project %.1f move %.1f size %.1f" % (name, time.time() - tic, *clock), flush=True)


def skier_capsules(r, T, t):
    """Legs, trunk, arms and head as capsules in window coordinates: a, b, radius, va, vb."""
    c = []

    def add(a, b, rad, va, vb):
        c.append(np.concatenate([T.loc(a[None])[0], T.loc(b[None])[0], [rad], T.dloc(va), T.dloc(vb)]))
    for s in "LR":
        g = lambda k: r.at(r.pt[k + s], t); v = lambda k: r.at(r.vel[k + s], t)
        add(g("ankle_"), g("knee_"), 0.072, v("ankle_"), v("knee_"))
        add(g("knee_"), g("hip_"), 0.085, v("knee_"), v("hip_"))
        add(g("shoulder_"), g("elbow_"), 0.055, v("shoulder_"), v("elbow_"))
        add(g("elbow_"), g("wrist_"), 0.050, v("elbow_"), v("wrist_"))
    add(r.at(r.pelvis, t), r.at(r.torso, t), 0.16, r.at(r.vpelvis, t), r.at(r.vtorso, t))
    e = r.at(r.eye, t); ve = r.at(r.veye, t)
    add(e, e + np.array([0, 0, 0.02]), 0.15, ve, ve)
    return np.array(c)


# --- command line --------------------------------------------------------------------------------------------

def main():
    a = sys.argv[1:]
    q = float(a[a.index("--q") + 1]) if "--q" in a else 1.0
    jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 3
    only = a[a.index("--only") + 1].split(",") if "--only" in a else None
    sets = a[a.index("--set") + 1] if "--set" in a else ""
    for x in sets.split(","):
        if "=" in x:
            k, v = x.split("="); PAR[k] = type(PAR[k])(float(v))
    if "--until" in a:
        UNTIL[0] = float(a[a.index("--until") + 1])
    if a and a[0] == "win":
        run(a[1], q)
    elif a and a[0] == "drift":
        from spray import drift, breath
        r = Ride(); drift.bake(r); breath.bake(r)
    elif a and a[0] == "merge":
        f = [int(v) for v in a[1].split("-")] if len(a) > 1 and a[1][0].isdigit() else [0, 1199]; D.merge(range(f[0], f[-1] + 1))
    elif a and a[0] == "need":                      # which windows have snow in the air in these frames
        f = [int(v) / C.FPS for v in a[1].split("-")]; print(",".join([w["name"] for w in windows() if w["t0"] <= f[-1] and w["t2"] >= f[0]] + (["drift"] if f[0] < 6 or f[-1] > 34 else [])))
    elif a and a[0] == "plan":                      # what every turn throws
        r = Ride(); E = Emitter(r); L = E.plan.lumps
        for u in E.plan.turns:
            k = (L["t"] >= u["t0"]) & (L["t"] < u["t1"])
            print("%5.2f-%5.2f  peak %5.2f  %5.1f kg  %3d lumps  most %5.1f kg/s  bursts %s  speed off the ski %.1f +- %.1f m/s, kept %.2f +- %.2f" % (u["t0"], u["t1"], u["peak"], u["kg"], u["lumps"], u["top"], u["bursts"],
                  float(np.mean(L["be"][k] * r.at(r.speed, L["t"][k]))), float(np.std(L["be"][k] * r.at(r.speed, L["t"][k]))), float(np.mean(L["al"][k])), float(np.std(L["al"][k]))))
        print("poles:", [(round(t, 2), s, "out" if o else "in") for t, s, kg, o in E.sticks]); print("landings:", E.hits)
    elif a and a[0] == "list":
        for w in windows():
            print("%-10s %5.2f - %5.2f s, followed until %5.2f s" % (w["name"], w["t0"], w["t1"], w["t2"]))
        print("%-10s spindrift over the ridge and breath" % "drift")
    elif a and a[0] == "all":
        names = [w["name"] for w in windows()] + ["drift"]
        if only:
            names = [n for n in names if n in only]
        # the longest first, so the machine is evenly used
        names.sort(key=lambda n: 0 if n == "slash" else 1)
        th = max(2, (os.cpu_count() or 8) // (jobs + (0 if jobs > 3 else 1)))
        env = dict(os.environ, NUMBA_NUM_THREADS=str(th))
        run_ = []; tic = time.time()
        while names or run_:
            while names and len(run_) < jobs:
                nm = names.pop(0)
                cmd = [sys.executable, "-m", "spray.sim"] + (["drift"] if nm == "drift" else ["win", nm]) + ["--q", str(q)] + (["--set", sets] if sets else [])
                run_.append((nm, subprocess.Popen(cmd, env=env, cwd=os.path.join(C.ROOT, "src"))))
                if len(run_) == 1 and not only:
                    time.sleep(25)       # let the first process fill the compile cache
            time.sleep(0.5)
            for nm, p in list(run_):
                if p.poll() is not None:
                    run_.remove((nm, p))
                    if p.returncode:
                        raise SystemExit("window %s failed" % nm)
        print("simulated in %.0fs" % (time.time() - tic), flush=True)
        D.merge(); print("all done in %.0fs" % (time.time() - tic), flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
