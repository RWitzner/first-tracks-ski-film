"""Builds assets/rocks.npz: every outcrop as rock mesh and snow mesh.

  python -m rocks.build [cell] [names|all] [out.npz]        from src/ (numpy and numba only). Cell 0.020 is what the film uses.
"""
import inspect
import os
import sys
import time
import numpy as np
from rocks import _cache                    # noqa: F401
from shared import config as C
from shared.noise import fbm2_grid
from film.ground import Ground
from rocks import drift, field, geo, layout, mesh

PATH = os.path.join(C.ASSETS, "rocks.npz")


class Snow:
    """The film's snow surface without track and trees, as a function and as a raster."""

    def __init__(self):
        a = dict(track=False, forest=False)
        if "rocks" in inspect.signature(Ground.__init__).parameters:
            a["rocks"] = False                            # without our own drifts
        self.g = Ground(**a)

    def __call__(self, x, y, sp=0.05):
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        return self.g.heights(x.ravel(), y.ravel(), sp, 0.0)[0][:, 2].astype(np.float64).reshape(x.shape)

    def raster(self, lo, hi, cell):
        x = np.arange(lo[0], hi[0] + cell, cell); y = np.arange(lo[1], hi[1] + cell, cell)
        X, Y = np.meshgrid(x, y, indexing="ij")
        return self(X, Y), np.array([lo[0], lo[1], cell])


def make(o, snow):
    """The blocks of one outcrop of the layout."""
    st = [(x, y, float(snow(np.array([x]), np.array([y]))[0]) + up, size, tilt) for x, y, up, size, tilt in o.get("stones", ())]
    r = geo.Rock(layout.rows(o["parts"], snow), layout.F, o["seed"], shatter=o["shatter"], amp=o["amp"], pluck=o.get("pluck", 0.10), gaps=o.get("gaps", 1.0),
                 rough=o.get("rough", 0.0), beds=o.get("beds"), stones=st)
    return r.first(o["keep"], o.get("trim")) if "keep" in o else r


def rocks(only=None):
    snow = Snow(); return snow, {k: make(o, snow) for k, o in layout.OUTCROPS.items() if not only or k in only}


class Grid:
    """Voxels of one outcrop: V rock distance, G snow height per column, S the same with scoops and drifts, X snow distance."""

    def __init__(self, r, snow, line, h=0.035, scour=False):
        self.h, self.o, self.r = h, r.lo.copy(), r; self.n = np.ceil((r.hi - r.lo) / h).astype(np.int64); o = self.o
        self.V = field.voxelize(o, self.n, h, r.args)
        self.x = o[0] + np.arange(self.n[0]) * h; self.y = o[1] + np.arange(self.n[1]) * h
        self.G = snow(*np.meshgrid(self.x, self.y, indexing="ij"))
        self.M = field.grounded(self.V, self.G, o, h); field.clear(self.V, self.M)
        f = field.footprint(self.V, self.G, o, h); self.e = f[0]; self.at = f[1:3]; self.D = self.D0 = field.drift(*f, o, h, r.seed, field.WIND, line)
        if scour:
            self.D = self.D0 + field.scour(*f, o, h, r.seed, field.WIND, line)

    def snow(self, S, amount, plaster, fill=0.0):
        o, h, V, r, D = self.o, self.h, self.V, self.r, field.sphere(48); self.S = S; self.low = np.minimum(S, self.G)
        Vb = field.blur(V, 0.075 / h); Z, C_ = field.ledges(V, S, o, h, 7); rm, w = field.rims(Z, V, S, o, h, 14)
        T = field.deposit(Z, C_, rm, w, V, Vb, S, o, h, D, r.seed, amount)
        if fill > 0.0:
            T = field.cram(T, Z, C_, rm, V, S, o, h, r.seed, fill)
        sg = 0.045; O = field.blur(field.occupy(V, Z, T, S, o, h), sg / h)
        self.X = field.skin(O, V, Vb, S, S, o, h, sg, D, field.WIND, r.seed, plaster)


class Raster:
    """All drifts together, the layer that rocks.drift.raise_snow puts on the film's ground."""

    def __init__(self, box=(-20.0, -10.0, 18.0, 92.0), c=0.04):
        self.o = np.array([box[0], box[1], c]); self.D = np.zeros((int((box[2] - box[0]) / c), int((box[3] - box[1]) / c))); self.E = np.full(self.D.shape, 9.0)
        self.x = box[0] + np.arange(self.D.shape[0]) * c; self.y = box[1] + np.arange(self.D.shape[1]) * c

    def put(self, g, D):
        i = np.where((self.x > g.x[0]) & (self.x < g.x[-1]))[0]; j = np.where((self.y > g.y[0]) & (self.y < g.y[-1]))[0]
        P = np.stack([*np.meshgrid(self.x[i], self.y[j], indexing="ij"), np.zeros((len(i), len(j)))], -1).reshape(-1, 3)
        q = field.sample2(D, [*g.o[:2], g.h], P).reshape(len(i), len(j)); s = np.ix_(i, j); a = self.D[s]; self.D[s] = np.where(np.abs(q) > np.abs(a), q, a)
        self.E[s] = np.minimum(self.E[s], field.sample2(np.minimum(g.e, 9.0), [*g.o[:2], g.h], P).reshape(len(i), len(j)))

    def soften(self, line):
        c = self.o[2]; self.D = field.soften(self.D, *(field.blur2(self.D, s / c) for s in (0.05, 0.13, 0.30)), self.E, self.o, line)

    def hold(self, first, d):
        """Near his skis (d: distance to them) and above the lip the snow stays exactly as first built."""
        s = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
        self.D = first.D + (self.D - first.D) * s(1.65, 2.5, d) * s(2.0, 3.0, self.y)[None]

    def on(self, x, y):
        V = np.stack([*np.broadcast_arrays(x, y), np.zeros(np.broadcast(x, y).shape)], -1).reshape(-1, 3).copy(); drift.add(V, self.D.astype(np.float32), *self.o)
        return V[:, 2].reshape(np.broadcast(x, y).shape)


class Eyes:
    """Camera positions and view directions every tenth of a second while rock is near."""

    def __init__(self):
        r = np.load(os.path.join(C.ASSETS, "rig.npz")); i = np.searchsorted(r["t"], np.arange(0, 17.0, 0.1)); H = r["head"][i].astype(np.float64)
        self.E = H[:, :3, 3].copy(); self.G = H[:, :3, 1].copy()

    def dist(self, V, n):
        return np.clip(field.seen_from(V.astype(np.float64), n, self.E, self.G, 0.10), 3.0, 60.0)


def simplify(V, T, eyes, px, edge):
    """px: allowed error in metres per metre of distance (1.6e-3 is one pixel in full HD)."""
    d = eyes.dist(V, field.normals(V, T))
    return mesh.simplify(V, T, 1.0 / d, tol=px, edge=edge)


def one(g, raster, h):
    k, r = g.k, g.r; o = layout.OUTCROPS[k]; t = time.time(); g.snow(g.G + raster.on(*np.meshgrid(g.x, g.y, indexing="ij")), o.get("amount", 0.8), o.get("plaster", 0.9), o.get("fill", 0.0)); t1 = time.time()
    go = [*g.o[:2], g.h]; V, T = mesh.contour(r.args, r.lo, r.hi, h, g.low, go); n0 = len(T); q = field.loose(g.V, g.M, g.o, g.h, V.astype(np.float64)); V, T = mesh.compact(V, T[~q[T].any(1)]); n0 = (n0, int(q.sum()))
    A = field.openness(V.astype(np.float64), field.normals(V, T), g.V, g.low - 0.03, g.o, g.h, field.sphere(72), 1.6)
    V, T, A = mesh.compact(V, T[A[T, 2].max(1) > 0], A); t2 = time.time(); m = 1.5 * g.h
    Vs, Ts = mesh.contour(r.args, r.lo + m, r.hi - m, g.h, g.S, go, 0.15, g.X, [*g.o, g.h])
    dr = field.sample(g.V, g.o, g.h, Vs); up = Vs[:, 2] - field.sample2(g.S, go, Vs)
    # what sticks to the rock, not the slope that closes the solid
    out = (dr > -0.03) & (up > -0.03) & ((dr < 0.12) | (up > 0.10)) & ((dr < 0.29) | (up > 0.35)); Vs, Ts = mesh.compact(Vs, Ts[out[Ts].any(1)]); t3 = time.time()
    return dict(k=k, r=r, g=g, V=V, T=T, Vs=Vs, Ts=Ts, n=(n0, len(T), len(Ts)), t=(t1 - t, t2 - t1, t3 - t2))


def extent(E, V, g):
    """x, y, z of the snow at its centre, radius and height over the local snow per part, measured on the finished rock."""
    go = [*g.o[:2], g.h]; up = V[:, 2] - field.sample2(g.S, go, V.astype(np.float64)); W = V[up > 0.05]; up = up[up > 0.05]; d = np.hypot(W[:, None, 0] - E[None, :, 0], W[:, None, 1] - E[None, :, 1])
    a = (d / (0.5 * (E[:, 2] + E[:, 3]))).argmin(1); pos = []
    for i, e in enumerate(E):
        z = float(field.sample2(g.G, go, np.array([[e[0], e[1], 0.0]]))[0]); m = a == i
        pos.append([e[0], e[1], z, float(np.percentile(d[m, i], 99)) if m.any() else 0.5 * (e[2] + e[3]), float(up[m].max()) if m.any() else 0.2])
    return pos


def graft(a, b, ra, rb, c=0.045, under=-0.45):
    """a: rock ra finished as first built. b: rb, the same rock with some blocks gone. Every triangle of a whose surface still stands
    is kept to the bit; from b come only the faces that have come to light, with a narrow overlap, and nothing above the height `under`."""
    W = a["V"].astype(np.float64) @ layout.F + a["o"]; T = a["T"]; P = np.concatenate([W, W[T].mean(1)]); gone = field.dist(P, rb.args) - field.dist(P, ra.args) > 0.01
    T = T[~(gone[:len(W)][T].any(1) | gone[len(W):])]; U = b["V"].astype(np.float64) @ layout.F + b["o"]; lo = np.minimum(W.min(0), U.min(0)) - 0.2
    n = np.ceil((np.maximum(W.max(0), U.max(0)) + 0.2 - lo) / c).astype(int); new = ~field.hit(U, field.stamp(W, T, lo, c, *map(int, n)), lo, c); t = b["T"]
    for _ in range(3):
        new[t[new[t].any(1)]] = True
    new &= U[:, 2] < under
    p = mesh.compact(a["V"], T, a["rk"], a["rl"]); q = mesh.compact(b["V"], t[new[t].all(1)], b["rk"], b["rl"]); print("       kept %d triangles as first built, %d new" % (len(p[1]), len(q[1])), flush=True)
    return dict(b, V=np.concatenate([p[0], q[0]]), T=np.concatenate([p[1], q[1] + len(p[0])]).astype(np.int32), rk=np.concatenate([p[2], q[2]]), rl=np.concatenate([p[3], q[3]]))


def grit(g, n, line):
    """Bits that broke off and lie in the snow at the foot: many small, few large, in clusters, more of them below the rock than above,
    none where his poles reach. Too small for the voxels, so they are made straight from their planes. Vertices, triangles and the two painted attributes."""
    rng = np.random.default_rng(g.r.seed + 9000); X, Y = np.meshgrid(g.x, g.y, indexing="ij"); e = np.maximum(g.e, 1e-6)
    a = (np.arange(g.n[1])[None] - g.at[1]) * g.h / e; w = np.where((g.e > 0.02) & (g.e < 1.7), np.exp(-g.e / 0.42), 0.0) * (0.45 + 0.55 * np.clip(a + 0.5, 0, 1))
    w *= np.clip(0.15 + 1.5 * fbm2_grid(X, Y, 0.8, 2, 0.5, 2.0, g.r.seed + 27), 0, 1) * (field.near(g.x, g.y, line) > 2.9)
    gy = np.gradient(g.S, g.h, axis=1); gx = np.gradient(g.S, g.h, axis=0); VV, TT, KK, LL, m = [], [], [], [], 0
    for c in rng.choice(w.size, n, False, w.ravel() / w.sum()):
        i, j = divmod(int(c), w.shape[1]); size = float(np.clip(0.040 * rng.random() ** -0.50, 0.040, 0.24)); P, _, _ = geo.boulder(rng, (0, 0, 0), size, rng.uniform(0, 24), (0.16, 0.50))
        z = np.array([-gx[i, j], -gy[i, j], 1.0]); z /= np.linalg.norm(z); u = np.cross([0, 1.0, 0], z); u /= np.linalg.norm(u); M = np.stack([u, np.cross(z, u), z])      # it lies on the slope
        P[:, :3] = P[:, :3] @ M; p = np.array([X[i, j], Y[i, j], g.S[i, j]]) + z * size * rng.uniform(-0.14, 0.05); P[:, 3] += P[:, :3] @ p; V, T = geo.solid(P)
        if len(T) < 4:
            continue
        r = rng.random(6); VV.append(V); TT.append(T + m); m += len(V)
        KK.append(np.tile([0.36 + 0.34 * r[0], 0.40 + 0.3 * r[1], 0.80, 0.15 + 0.4 * r[2]], (len(V), 1))); LL.append(np.tile([0.10 * r[3], 0.0, 0.25 * r[4] ** 2, 0.42 * r[5] ** 2], (len(V), 1)))
    return np.concatenate(VV), np.concatenate(TT), *((np.concatenate(a) * 255 + 0.5).astype(np.uint8) for a in (KK, LL))


def finish(q, eyes, line):
    """Fewer triangles, then the painted masks on what is left."""
    k, r, g = q["k"], q["r"], q["g"]; V, T = simplify(q["V"], q["T"], eyes, layout.OUTCROPS[k].get("px", 1.50e-3), 0.036); Vs, Ts = simplify(q["Vs"], q["Ts"], eyes, 1.8e-3, 0.060)
    n = field.normals(V, T); A = field.openness(V.astype(np.float64), n, g.V, g.S, g.o, g.h, field.sphere(160), 1.0)
    K, L = field.paint(V.astype(np.float64), n, A, g.X, g.o, g.h, r.args, field.WIND, np.array(C.SUN_DIR, np.float64))
    if layout.OUTCROPS[k].get("dust"):
        ds = field.sample(g.X, g.o, g.h, V.astype(np.float64)); u = np.clip((n[:, 2] + 0.45) / 0.60, 0, 1); L = L.copy()
        L[:, 3] = np.maximum(L[:, 3], (255 * 0.98 * layout.OUTCROPS[k]["dust"] * np.exp(-np.maximum(ds - 0.01, 0) / 0.050) * u * u * (3 - 2 * u)).astype(np.uint8))
    o = np.array([r.E[0, 0], r.E[0, 1], r.E[0, 6]]); F = layout.F
    pos = extent(r.E, V, g)
    if layout.OUTCROPS[k].get("grit"):
        a = grit(g, layout.OUTCROPS[k]["grit"], line); T = np.concatenate([T, a[1] + len(V)]).astype(np.int32); V = np.concatenate([V, a[0]]); K = np.concatenate([K, a[2]]); L = np.concatenate([L, a[3]])
    return k, dict(V=((V - o) @ F.T).astype(np.float32), T=T, rk=K, rl=L, sV=((Vs - o) @ F.T).astype(np.float32), sT=Ts, o=o), pos


def build(h=0.020, only=None, log=True):
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time(); snow, R = rocks(only); eyes = Eyes(); parts = []; res = {}; pos = []
    if log:
        print("blocks", {k: r.blocks for k, r in R.items()}, "%.1fs" % (time.time() - t0), flush=True)
    line = np.load(os.path.join(C.ASSETS, "telemetry.npz")); line = line["feet"][(line["t"] < 17.0)][::6].astype(np.float64); grids = {}
    skis = np.load(os.path.join(C.ASSETS, "rig.npz")); skis = np.concatenate([line[:, :2]] + [skis[a][skis["t"] < 17.0][::4, :2, 3].astype(np.float64) for a in ("ski_L", "ski_R")])
    for k, r in R.items():
        g = Grid(r, snow, line, scour=layout.OUTCROPS[k].get("scour", False)); g.k = k; grids[k] = g
    raster, first = Raster(), Raster(); before = {}
    for k, g in grids.items():
        raster.put(g, g.D)
        if k in layout.FIRST:
            g = Grid(make(layout.FIRST[k], snow), snow, line); g.k = k
            if "keep" in layout.OUTCROPS[k]:
                before[k] = g
        if k in layout.FIRST or not layout.OUTCROPS[k].get("beds"):
            first.put(g, g.D0)
    first.soften(line)
    raster.soften(line); raster.hold(first, field.near(raster.x, raster.y, skis))
    if log:
        print("voxels %.1fs, drifts %.2f .. %.2f m" % (time.time() - t0, raster.D.min(), raster.D.max()), flush=True)
    for k, g in grids.items():
        q = one(g, raster, h if k in layout.NOSE else 1.2 * h); parts.append(q)
        if log:
            print("%-6s grid %s, rock %d of %s (total, loose), snow %d triangles, snow field %.1fs rock %.1fs snow %.1fs" % (k, "x".join(map(str, q["g"].n)), q["n"][1], q["n"][0], q["n"][2], *q["t"]), flush=True)
    t = time.time()
    with ThreadPoolExecutor(1) as ex:
        for k, m, p in ex.map(lambda q: finish(q, eyes, skis), parts):
            if k in before:
                m = graft(finish(one(before[k], first, h), eyes, skis)[1], m, before.pop(k).r, grids[k].r)
            res[k] = m; pos += p
            print("%-6s rock %d, snow %d triangles, %.1fs" % (k, len(m["T"]), len(m["sT"]), time.time() - t), flush=True)
    return res, np.array(pos), raster


def save(M, pos, raster, path=PATH):
    np.savez_compressed(drift.PATH if path == PATH else path[:-4] + "_drift.npz", D=raster.D.astype(np.float16), o=raster.o)
    np.savez(path, **{f"{k}_{n}": v for k, m in M.items() for n, v in m.items()}, names=np.array(list(M)), Q=layout.F, positions=pos)


if __name__ == "__main__":
    t = time.time(); a = sys.argv[1:]; M, pos, ra = build(float(a[0]) if a else 0.020, a[1].split(",") if len(a) > 1 and a[1] != "all" else None); out = os.path.abspath(a[2]) if len(a) > 2 else PATH; save(M, pos, ra, out)
    print("rock %d + snow %d triangles" % (sum(len(m["T"]) for m in M.values()), sum(len(m["sT"]) for m in M.values())), "- wrote", out, round(os.path.getsize(out) / 1e6, 1), "MB, %.0fs" % (time.time() - t))
