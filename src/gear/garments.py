"""What is sewn and where it hangs: sleeves, trouser legs and jacket body as cloth tubes with their body colliders.
Each function returns what cloth.run needs. Runs in the bake only."""
import os
import numpy as np
from shared import noise as N
from gear import cloth
from gear.body import Rig, nrm, pack, to_local

FPS = 30
ENV = lambda k, v: float(os.environ.get(k, v))          # numbers of the sleeves can be tried from the command line
SLACK, CREASE, LINES, TWIST = ENV("SLACK", 0.045), ENV("CREASE", 24.0), ENV("LINES", 38.0), np.radians(ENV("TWIST", 38.0))
# Round the sleeve (m) from the shoulder to the cuff. Measured on skiers' own helmet films (24/12): the cuff goes outside the glove and is as wide
# as the fist, the forearm is half as wide again: a roomy shell over a mid layer.
ROUND = [.545, .530, .515, .475, .405, .345, .334]
CUFF = (47.0e-3, 57.0e-3)                               # half width and half depth of the opening: back of the hand, thumb side


def gauss(a, sig):
    r = int(sig * 4) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2); k /= k.sum()
    p = np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)])
    return np.stack([np.convolve(p[:, j], k, "valid") for j in range(a.shape[1])], 1)


class Clock:
    """Substep times: `pre` frames of settling in the first pose, then film frames 0..nf-1."""

    def __init__(self, rig, sub=48, pre=60, f0=0, nf=1200, fine=10):
        self.rig, self.sub, self.pre, self.f0, self.nf, self.fine = rig, sub, pre, f0, nf, fine
        self.k = np.arange((pre + nf) * sub + 1)
        self.t = np.clip((self.k / sub - pre - 1) / FPS + f0 / FPS, f0 / FPS, 39.999)
        self.dt = 1.0 / FPS / sub
        o = gauss(rig.at("torso", np.arange(0, 40.0, 1 / 240))[:, :3, 3], 0.05 * 240)
        rig.d["_o"] = np.concatenate([o, np.repeat(o[-1:], rig.n - len(o), 0)])
        self.o = rig.at("_o", self.t)
        v = np.gradient(o, 1 / 240, axis=0); rig.d["_ov"] = np.concatenate([v, np.repeat(v[-1:], rig.n - len(o), 0)])
        a = np.gradient(v, 1 / 240, axis=0); rig.d["_oa"] = np.concatenate([a, np.repeat(a[-1:], rig.n - len(o), 0)])
        run = np.clip((self.k / sub - pre + 14) / 15, 0, 1)[:, None]         # settle first, then the ride takes over
        self.acc = np.array([0, 0, -9.81]) - rig.at("_oa", self.t) * run
        self.air = (np.array([-0.8, -0.5, 0.0]) - rig.at("_ov", self.t)) * run

    def rel(self, p):
        return p - self.o

    def relf(self, F):
        G = F.copy(); G[:, :, 3] -= self.o
        return G


def smooth_table(x, xp, fp, w=0.02):
    """Piecewise linear table with rounded corners."""
    return sum(np.interp(x + d, xp, fp) * k for d, k in ((-w, .25), (0, .5), (w, .25)))


def arm_axes(rig, s, t):
    S, E, W = rig.at("shoulder_" + s, t), rig.at("elbow_" + s, t), rig.at("wrist_" + s, t)
    ua, fa = nrm(E - S), nrm(W - E)
    m = S + ((E - S) * nrm(W - S)).sum(1, keepdims=True) * nrm(W - S)
    return S, E, W, ua, fa, nrm(E - m)


def creases(circ, amp, seed, lu=0.035, lv=0.09, tilt=0.5, lines=None):
    """Curvature the fabric remembers from being worn: short waves along the garment, longer round it, on a slant.
    amp(s, th) in 1/m. `lines` in 1/m: sharp old fold lines on top, some up, some down, with flat cloth between them.
    Seamless round the tube (noise sampled on a cylinder)."""
    def f(S, Q):
        r = circ / 2 / np.pi; n = lambda ax, ay, au, t, q: N.fbm3_points(np.stack([np.cos(Q) * r / lv * ax + 7.3, np.sin(Q) * r / lv * ay + 1.7, S / lu * au + t], -1).reshape(-1, 3), 1.0, 1, 0.5, 2.0, q).reshape(S.shape)
        c = n(1, 1, 1, tilt * np.sin(Q), seed) + 0.6 * n(2.1, 2.1, 1.9, -tilt * np.cos(Q), seed + 1); c = amp(S, Q) * c * 1.6
        if lines:
            for k, (l, t) in enumerate(((0.62, 1.1), (0.50, -1.3), (0.36, 0.3))):            # three families that cross each other
                e = n(l * 2.0, l * 2.0, l, t * np.sin(Q + k), seed + 2 + k); g = n(0.9, 0.9, 0.45, k, seed + 5 + k); c = c + lines * np.exp(-(e / 0.075) ** 2) * np.clip(g * 5, -1, 1)
        return c
    return f


def sleeve(rig, s, ck, h=0.0035):
    sg = 1.0 if s == "R" else -1.0
    S, E, W, ua, fa, out = arm_axes(rig, s, ck.t)
    L = 0.612 + SLACK; K = L / 0.612
    T = cloth.Tube(L, lambda x: smooth_table(x, [0, .14, .30, .45 * K, L - .057, L - .034, L], ROUND, .008), h,
                   bend=lambda x: 0.20 * np.exp(-((x - 0.31) / 0.085) ** 2),
                   crease=creases(0.40, lambda x, th: CREASE * (0.45 + np.exp(-((x - .33) / .11) ** 2)) * np.clip((L - .045 - x) / .02, 0, 1), 41 if s == "L" else 42, lines=LINES),
                   stiff=lambda x, th: 1.0 + 1.5 * np.clip((x - L + .040) / .008, 0, 1) + 1.6 * np.exp(-((np.abs(np.angle(np.exp(1j * (th - 2.75)))) * .06) / .006) ** 2)
                   + 1.2 * np.exp(-((x - 0.255 - 0.02 * np.cos(th)) / .005) ** 2))
    # where the outside of the elbow points, seen from the forearm and from the torso: means over the whole film
    ff = rig.frame("forearm_" + s, ck.t); to = rig.mat("torso", ck.t)
    roll = lambda t, fa, out: (lambda F, d: np.unwrap(np.arctan2((d * F[:, :, 2]).sum(1), (d * F[:, :, 0]).sum(1))))(rig.frame("forearm_" + s, t), nrm(out - (out * fa).sum(1, keepdims=True) * fa))
    tf = np.arange(1200) / FPS; _, _, _, uf, ff_, of = arm_axes(rig, s, tf); tl = lambda v: np.einsum("nji,nj->ni", rig.mat("torso", tf)[:, :, :3], v)
    a0 = np.angle(np.exp(1j * roll(tf, ff_, of)).mean()); e0 = np.array([np.cos(a0), 0, np.sin(a0)])
    ax = nrm(tl(uf).mean(0)[None])[0]
    axw = nrm(0.45 * (to[:, :, :3] @ ax) + 0.55 * ua)                     # the armhole follows the arm half way
    ow = to[:, :, :3] @ nrm(tl(of).mean(0)[None])[0]
    ow = nrm(ow - (ow * axw).sum(1, keepdims=True) * axw)
    shf = pack(ow, np.cross(axw, ow), axw, S - axw * 0.02)                 # X = outside, Y = round, Z = along
    # the cuff turns with the hand, but only so far: beyond that the glove slips round inside it. An oval that fits the glove,
    # CUFF, along the forearm's X (back of the hand) and Z (thumb)
    d = np.angle(np.exp(1j * (roll(ck.t, fa, out) - a0))); al = a0 + d - TWIST * np.tanh(d / TWIST); al = al[:, None]
    X_, Z_ = ff[:, :, 0] * CUFF[0], ff[:, :, 2] * CUFF[1]
    cuf = pack(X_ * np.cos(al) + Z_ * np.sin(al), X_ * np.sin(al) - Z_ * np.cos(al), fa, W - fa * 0.006)
    # pins: first ring to the shoulder, last ring to the wrist
    th = T.th; r0 = T.c[0] / 2 / np.pi
    p0 = np.stack([r0 * np.cos(th), r0 * np.sin(th), 0 * th], 1); p1 = np.stack([np.cos(th), np.sin(th), 0 * th], 1)
    # body inside: arm with a mid layer, glove cuff, ribs
    caps = [(S - axw * .02, E, .069, .061), (E, W, .061, .046), (W - fa * .075, W + fa * .02, .0425, .0385)]
    # start: rings strung along the bent arm
    k = int(ck.pre * ck.sub * 0)
    x = T.s / L * (0.30 + 0.27)
    A, B, C = S[k], E[k], W[k]
    mid = lambda q: np.where((q < .30)[:, None], A + (B - A) * (q / .30)[:, None], B + (C - B) * ((q - .30) / .27)[:, None])
    c = sum(mid(np.clip(x + dd, 0, .57)) for dd in np.linspace(-.05, .05, 11)) / 11
    c[0], c[-1] = A - axw[k] * .02, C - fa[k] * .006
    ta = nrm(np.gradient(c, axis=0)); o = nrm(out[k] - (ta @ out[k])[:, None] * ta); b = np.cross(ta, o)
    r = np.maximum(T.c / 2 / np.pi, .050)[:, None, None]
    X = c[:, None] + r * (np.cos(th)[None, :, None] * o[:, None] + np.sin(th)[None, :, None] * b[:, None])
    rng = np.random.default_rng(5 if s == "L" else 6)
    X = X + rng.normal(0, 2e-4, X.shape)
    par = dict(B=ENV("BEND", 4e-5), shear=ENV("SHEAR", 200.0), aero=ENV("AERO", 0.15), give=ENV("GIVE", 60.0), left=ENV("LEFT", 0.12))
    return dict(T=T, X=X.reshape(-1, 3) - ck.o[k], caps=caps, pin0=p0, pin1=p1, frames=[shf, cuf], anchor="forearm_" + s, e0=e0, par=par, seed=11 if s == "L" else 12)


def leg(rig, s, ck, h=0.0075):
    """Trouser leg from the hip to the hem, which is hooked round the boot just above the ankle joint."""
    sg = 1.0 if s == "R" else -1.0
    H, K, A = rig.at("hip_" + s, ck.t), rig.at("knee_" + s, ck.t), rig.at("ankle_" + s, ck.t)
    ta, sa = nrm(K - H), nrm(A - K)
    m = H + ((K - H) * nrm(A - H)).sum(1, keepdims=True) * nrm(A - H)
    sf, sk, pe = rig.frame("shin_" + s, ck.t), rig.mat("ski_" + s, ck.t), rig.mat("pelvis", ck.t)
    front = -np.cross(sf[:, :, 0], sa); front = nrm(front * np.sign((front * sk[:, :, 1]).sum(1, keepdims=True)))
    P3 = .06                                                # start 60 mm above the hip joint
    path = P3 + .44 + .43 - .02
    L = path + 0.055
    T = cloth.Tube(L, lambda x: smooth_table(x, [0, .22, .48, .62, .80, L - .03, L], [.72, .635, .545, .515, .515, .530, .520], .012), h,
                   bend=lambda x: 0.24 * np.exp(-((x - .515) / .10) ** 2),
                   crease=creases(0.55, lambda x, th: 17.0 * (0.4 + np.exp(-((x - .56) / .16) ** 2)), 51 if s == "L" else 52, 0.045, 0.12, 0.8),
                   stiff=lambda x, th: 1.0 + 1.5 * np.clip((x - L + .045) / .01, 0, 1) + 1.0 * np.exp(-((np.abs(np.angle(np.exp(1j * (th - np.pi / 2)))) * .085) / .007) ** 2)
                   + 1.0 * np.exp(-((np.abs(np.angle(np.exp(1j * (th + np.pi / 2)))) * .085) / .007) ** 2))
    th = T.th
    ax = nrm(0.55 * -pe[:, :, 2] + 0.45 * ta)               # the seat follows half the swing of the thigh
    o0 = nrm(sk[:, :, 1] * .5 + pe[:, :, 1] - ((sk[:, :, 1] * .5 + pe[:, :, 1]) * ax).sum(1, keepdims=True) * ax)
    top = pack(o0, np.cross(ax, o0), ax, H - ax * P3 + pe[:, :, 0] * sg * .01)
    hx = nrm(0.6 * sa - 0.4 * sk[:, :, 2]); ho = nrm(front - (front * hx).sum(1, keepdims=True) * hx)
    hem = pack(ho, np.cross(hx, ho), hx, A - sa * .02 + ho * .008)
    r0 = T.c[0] / 2 / np.pi
    pin0 = np.stack([r0 * 1.04 * np.cos(th), r0 * .95 * np.sin(th), 0 * th], 1)
    pin1 = np.stack([.0925 * np.cos(th), .0725 * np.sin(th), 0 * th], 1)
    caps = [(H - ta * .02, K, .090, .064), (K, A, .062, .062), (K + sa * .16, A + sa * .02, .072, .066)]
    x = T.s / L * path; k = 0
    A0, B0, C0 = (H - ax * P3)[k], K[k], (A - sa * .02)[k]
    q1 = np.linalg.norm(B0 - A0); q2 = np.linalg.norm(C0 - B0); x = x / x[-1] * (q1 + q2)
    mid = lambda q: np.where((q < q1)[:, None], A0 + (B0 - A0) * (q / q1)[:, None], B0 + (C0 - B0) * ((q - q1) / q2)[:, None])
    c = sum(mid(np.clip(x + dd, 0, q1 + q2)) for dd in np.linspace(-.06, .06, 11)) / 11
    c[0], c[-1] = top[k, :, 3], hem[k, :, 3]
    tt = nrm(np.gradient(c, axis=0)); o = nrm(front[k] - (tt @ front[k])[:, None] * tt); b = np.cross(tt, o)
    r = np.maximum(T.c / 2 / np.pi, .078)[:, None, None]
    X = c[:, None] + r * (np.cos(th)[None, :, None] * o[:, None] + np.sin(th)[None, :, None] * b[:, None])
    X = X + np.random.default_rng(7 if s == "L" else 8).normal(0, 2e-4, X.shape)
    return dict(T=T, X=X.reshape(-1, 3) - ck.o[k], caps=caps, pin0=pin0, pin1=pin1, frames=[top, hem], anchor="shin_" + s, e0=np.array([0.0, 1.0, 0.0]),
                par=dict(B=3.0e-5, mass=0.21, aero=0.20), seed=21 if s == "L" else 22)


def simulate(g, ck, log=True):
    """-> positions (frames, verts, 3) in the anchor's frame."""
    import time
    T = g["T"]; n = T.nu * T.nv
    fab, par, q = cloth.setup(T, ck.dt, fine=ck.fine, **g["par"])
    if log:
        print("grid %d x %d, step %.3f ms, stability ratio %.2f (limit 1)" % (T.nu, T.nv, par[0] * 1000, q), flush=True)
    A = np.stack([ck.rel(c[0]) for c in g["caps"]], 1); B = np.stack([ck.rel(c[1]) for c in g["caps"]], 1)
    R = np.array([[c[2], c[3]] for c in g["caps"]])
    PF = np.stack([ck.relf(f) for f in g["frames"]], 1)
    G = g["X"].reshape(T.nu, T.nv, 3).transpose(2, 0, 1)
    X = np.concatenate([G[:, :, -1:], G, G[:, :, :1]], 2).copy(); V = np.zeros_like(X)
    out = np.empty((ck.nf, n, 3), np.float32); pre = np.empty((0, n, 3), np.float32)
    t0 = time.time()
    a = (T.nu, T.nv, X, V) + fab + (A, B, R, g["pin0"], g["pin1"], PF, ck.acc, ck.air, par, ck.sub)
    w0 = cloth.run(*a, 0, ck.pre, pre, g["seed"])
    if log:
        print("settled", round(time.time() - t0, 1), "s, stretch %.3f" % w0, flush=True)
    step = 100
    for f in range(0, ck.nf, step):
        m = min(step, ck.nf - f)
        w = cloth.run(*a, ck.pre + f, m, out[f:f + m], g["seed"])
        if log and f % 300 == 0:
            print("frame", ck.f0 + f, round(time.time() - t0, 1), "s, stretch %.3f" % w, "finite", bool(np.isfinite(X).all()), flush=True)
    k = (ck.pre + np.arange(ck.nf) + 1) * ck.sub
    F = ck.rig.frame(g["anchor"], ck.t[k]); F[:, :, 3] -= ck.o[k]
    return to_local(F, out.astype(np.float64)).astype(np.float32)
