"""New jacket sleeves for the arms in assets/rig.npz, fast: every sleeve is simulated in pieces at the same time. Runs on Linux, from a workspace:
  python tools/arms_cloth.py [pieces=6] [from=0] [to=1200]        -> assets/gear_cloth_sleeve_L|R.npy and the sleeves' part of assets/gear_static.npz
A piece settles two seconds in its first pose, runs at least LEAD frames that are thrown away, and takes over from the piece before where that arm is out
of the picture. A sleeve cannot settle round a sharply bent elbow (it tears itself apart at 114 to 124 degrees), so every piece starts where the elbow is
open enough and the arm calm, and the one at frame 0 gets a run-up; a piece that is torn all the same starts again from another
moment, and after three of them everything stops. With from/to only those frames are made again, the rest is kept from the packed files that
are there. join=<list> skips the simulation and joins pieces that lie there already: join=L:0:0:212,R:201:180:269 (side:first frame:simulated from:end).
Files that are links to a shared folder are replaced, never written through."""
import os, re, shutil, subprocess, sys, time
import gear_env, numpy as np
from shared import config as C
A = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x); n, a0, b0 = int(A.get("pieces", 6)), int(A.get("from", 0)), int(A.get("to", 1200)); LEAD, BEND = 14, 92; T0 = time.time()
RUNUP = dict(L=["open=15", "lead=60"], R=["open=40", "lead=48"])                    # the piece that starts the film: the elbow bends into its first pose, see tools/arms_lead.py
r = {k: np.asarray(v, float) for k, v in np.load("assets/rig.npz").items()}; H = r["head"]; f8 = np.arange(1200) * 8


def out(s):
    """Frames where glove and sleeve of this arm are out of the picture, with a margin."""
    o = np.ones(1200, bool)
    for p in (r["hand_" + s][:, :3, 3], r["wrist_" + s], .5 * r["wrist_" + s] + .5 * r["elbow_" + s], r["elbow_" + s]):
        d = np.einsum("nji,nj->ni", H[f8, :3, :3], p[f8] - H[f8, :3, 3]); x, y, z = d.T; q = np.hypot(x, z) + 1e-9; th = np.arctan2(q, y); k = np.asarray(C.lens_radius(np.minimum(th, 2.0)))
        o &= (np.abs(k * x / q) > .56 * C.W) | (np.abs(k * z / q) > .56 * C.H) | (th > 2.0)
    return o


def bend(s):
    """The elbow at each frame: degrees from straight."""
    u, w = r["elbow_" + s] - r["shoulder_" + s], r["wrist_" + s] - r["elbow_" + s]; c = (u * w).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(w, axis=1); return np.degrees(np.arccos(np.clip(c, -1, 1)))[f8]


def pace(s):
    """How fast the hand moves about the trunk at each frame (m/s)."""
    T = r["torso"]; p = np.einsum("nji,nj->ni", T[:, :3, :3], r["wrist_" + s] - T[:, :3, 3]); return np.linalg.norm(np.gradient(p, 1 / 240, axis=0), axis=1)[f8]


BENDS, PACES = {s: bend(s) for s in "LR"}, {s: pace(s) for s in "LR"}


def starts(s, a):
    """Moments where a piece that takes over at frame a may begin, the best first: LEAD to 45 frames before, as late as elbow and hand allow."""
    if a == 0: return [0]
    k = np.arange(max(a - 45, 0), max(a - LEAD, 0) + 1); b, v = BENDS[s][k], PACES[s][k]; o = []
    for f in list(k[(b < BEND) & (v < 1.2)][::-1]) + list(k[np.argsort(b + 12 * v)]):
        if all(abs(f - q) > 5 for q in o): o.append(int(f))
    return o


def first(s, a):
    return starts(s, a)[0]


def cuts(s, a, b, n):
    """Seams: near even places, where the arm is hidden for a few frames on both sides and the next piece can settle."""
    o = out(s); e = BENDS[s]; c = [f for f in range(a + 41, b - 40) if o[max(f - 4, 0):f + 5].all() and e[first(s, f)] < BEND]; K = []
    for g in np.linspace(a, b, n + 1)[1:-1]:
        d = [f for f in c if abs(f - g) < .8 * (b - a) / n]
        if d: K.append(min(d, key=lambda f: abs(f - g)))
    return sorted(set(K))


def edge(s, f):
    """The hidden moment nearest to f."""
    if f in (0, 1200): return f
    c = np.flatnonzero(out(s)); return int(c[np.abs(c - f).argmin()])


def start(s, a, b, f0, tag):
    log = open("renders/cloth_%s%s.log" % (s, tag), "w")
    run = ["tools/arms_lead.py", "sleeve_" + s, str(b), "tag=" + tag] + RUNUP[s] if a == 0 else ["tools/gear_cloth.py", "sleeve_" + s, "15", "3.5", str(f0), str(b - f0)]
    return subprocess.Popen([sys.executable] + run, env=dict(os.environ, OUTTAG=tag, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1"), stdout=log, stderr=log)


P = []                                                                                                                  # side, first frame, end, simulated from, tag, process
if "join" in A:
    for x in A["join"].split(","):
        s, a, f0, b = x.split(":"); P.append([s, int(a), int(b), int(f0), "_p" + a, None])
if "redo" in A:                                                                                                         # redo=<list>: these pieces once more, the others as they lie there: same form as join
    for x in A["redo"].split(","):
        s, a, f0, b = x.split(":"); q = [i for i, p in enumerate(P) if p[0] == s and p[1] == int(a)]; assert len(q) == 1 and P[q[0]][2] == int(b); P[q[0]][3] = int(f0); P[q[0]][5] = start(s, int(a), int(b), int(f0), "_p" + a)
for s in "LR" if not P else "":
    a, b = edge(s, a0), edge(s, b0); E = [a] + cuts(s, a, b, max(1, round(n * (b - a) / 1200))) + [b]; print("sleeve", s, "pieces", E, "simulated from", [first(s, a) for a in E[:-1]], flush=True)
    for a, b in zip(E[:-1], E[1:]):
        f0 = first(s, a); tag = "_p%d" % a
        P.append([s, a, b, f0, tag, start(s, a, b, f0, tag)])


def torn(p):
    """Has this piece failed or torn? Its log gives the stretch of the cloth, normally 1.1 to 1.2."""
    w = [float(x) for x in re.findall(r"stretch ([\d.]+)", open("renders/cloth_%s%s.log" % (p[0], p[4])).read())]; return bool(p[5] and p[5].poll()) or (len(w) and not max(w) < 1.6)


tried = {}
while True:
    for p in P:
        if p[5] and p[1] and torn(p):                      # once more from another moment
            t = tried.setdefault((p[0], p[1]), [p[3]]); q = [f for f in starts(p[0], p[1]) if all(abs(f - x) > 5 for x in t)]
            if len(t) > 3 or not q: break
            if p[5].poll() is None: p[5].kill(); p[5].wait()
            print("sleeve %s from %d: torn when simulated from %d, now from %d" % (p[0], p[1], p[3], q[0]), flush=True); p[3] = q[0]; t.append(q[0]); p[5] = start(*p[:5])
    bad = [p for p in P if torn(p)]
    if bad:
        for p in P:
            if p[5] and p[5].poll() is None: p[5].kill()
        sys.exit("torn or failed: %s (see renders/cloth_*.log)" % [p[:4] for p in bad])
    if all(p[5] is None or p[5].poll() == 0 for p in P): break
    time.sleep(3)
print("simulated in %.0f s" % (time.time() - T0), flush=True)
from gear import soft                                                                                                   # noqa: E402
for f in ["assets/gear_static.npz"] + ["assets/gear_cloth_sleeve_%s.npy" % s for s in "LR"]:
    if os.path.islink(f):
        q = os.path.realpath(f); os.unlink(f)
        if os.path.exists(q): shutil.copyfile(q, f)
for s in sorted({p[0] for p in P}):
    X = sorted((p for p in P if p[0] == s), key=lambda p: p[1]); full = X[0][1] == 0 and X[-1][2] == 1200; p = "assets/gear_cloth_sleeve_%s.npy" % s; G = None; assert all(x[2] == y[1] for x, y in zip(X, X[1:])), "hole between the pieces"
    for _, a, b, f0, tag, _ in X:
        L = np.load("assets/gear_sim_sleeve_%s%s.npy" % (s, tag)); assert np.isfinite(L).all() and np.abs(L).max() < 0.655 and len(L) >= b - f0, (s, a)
        if G is None: G = np.zeros((1200,) + L.shape[1:], np.int16) if full else np.load(p)
        assert G.shape[1:] == L.shape[1:], "the sleeve has a new cut: make all 1200 frames"; G[a:b] = np.round(L[a - f0:b - f0] / soft.UNIT).astype(np.int16)
    np.save(p + ".tmp.npy", G); os.replace(p + ".tmp.npy", p); shutil.copyfile("assets/gear_sim_sleeve_%s%s_rest.npz" % (s, X[0][4]), "assets/gear_sim_sleeve_%s_rest.npz" % s)
    d = np.linalg.norm(np.diff(G.astype(np.float32), axis=0) * soft.UNIT * 1000, axis=2); o = out(s); v = ~(o[1:] & o[:-1]); w = np.percentile(d, 99, axis=1); print("sleeve %s: step from picture to picture, 99 %% of the cloth: while seen %.1f mm in the median, at most %.1f at frame %d; at the seams %s" % (
        s, np.median(w[v]), w[v].max(), np.flatnonzero(v)[w[v].argmax()] + 1, " ".join("%d: %.1f%s" % (x[1], w[x[1] - 1], " SEEN" if v[x[1] - 1] else "") for x in X[1:])), flush=True)
os.environ["GARMENTS"] = "sleeve_L,sleeve_R"; sys.argv = ["gear_bake.py", "rest"]; exec(compile(open("tools/gear_bake.py").read(), "gear_bake.py", "exec"), dict(__name__="bake"))          # the drawn sleeves' rest data
for x in P:
    for e in ("", "_rest"):
        f = "assets/gear_sim_sleeve_%s%s%s" % (x[0], x[4], ".npy" if not e else "_rest.npz")
        if os.path.exists(f): os.unlink(f)
print("all in %.0f s" % (time.time() - T0), flush=True)
