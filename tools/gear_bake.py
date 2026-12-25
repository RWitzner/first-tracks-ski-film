"""Bake the gear.  gear_bake.py static cloth rest     (any of them; cloth packs what tools/gear_cloth.py simulated, rest renews
only the garments' part of an existing gear_static.npz)
  assets/gear_static.npz    every rigid mesh with its attributes, snow willingness, rest data of the garments
  assets/gear_cloth_*.npy   garment vertices per film frame, int16 in steps of 0.02 mm, in the anchor's frame"""
import gear_env, sys, time, numpy as np
from shared import noise as N
from gear import soft
from gear.body import Rig, nrm
from gear.geo import Mesh, join, vnormals, grid
what = sys.argv[1:] or ["static", "cloth"]
import os
GARMENTS = ("sleeve_R", "sleeve_L", "leg_R", "leg_L"); DO = [g for g in GARMENTS if g in os.environ.get("GARMENTS", ",".join(GARMENTS)).split(",")]        # GARMENTS=sleeve_L,sleeve_R: only these
D = {}


def fb(P, wl, o=2, seed=1, g=0.5):
    return N.fbm3_points(np.ascontiguousarray(P, np.float64), wl, o, g, 2.1, seed)


def put(name, m, k=1e-3, N_=None):
    D[name + "/V"] = (m.V * k).astype(np.float32); D[name + "/F"] = m.F.astype(np.int32); D[name + "/mat"] = m.mat.astype(np.int8)
    if N_ is not None:
        D[name + "/N"] = N_.astype(np.float32)
    for a, v in m.attr.items():
        D[name + "/a/" + a] = v.astype(np.float32)
    print("%-14s %7d tris" % (name, len(m.F)), flush=True)


def shell(name, V, F, Nr, f, H, k=1e-3, lo=0.10):
    """Snow shell: the faces that can ever carry snow, with willingness f (one pattern or two) and height H (m)."""
    f, f2 = f if isinstance(f, tuple) else (f, None)
    q = ((f if f2 is None else np.maximum(f, f2)) > lo)[F].any(1); G = F[q]; ids = np.unique(G); new = np.full(len(V), -1); new[ids] = np.arange(len(ids))
    D[name + "/V"] = (V[ids] * k).astype(np.float32); D[name + "/F"] = new[G].astype(np.int32); D[name + "/N"] = Nr[ids].astype(np.float32)
    D[name + "/f"] = f[ids].astype(np.float32)
    if f2 is not None:
        D[name + "/f2"] = f2[ids].astype(np.float32)
    D[name + "/H"] = np.broadcast_to(np.asarray(H, float), f.shape)[ids].astype(np.float32)
    print("%-14s %7d tris" % (name, len(G)), flush=True)


def topsnow(x, y, seed):
    """Snow on a ski's top sheet: willingness and height. Caked round the binding, streaks and patches elsewhere."""
    from gear import ski
    P = np.stack([x * 1000 + seed * 900, y * 1000, 0 * x], 1); e = np.abs(x) / np.maximum(ski.width(y) / 2, .004)
    st = fb(P * np.array([1, .22, 1]), 24.0, 3, 11); lu = fb(P, 38.0, 3, 12); fi = fb(P, 9.0, 3, 13)
    near = np.clip(np.exp(-((np.abs(y + .02) - .20) / .17) ** 2) + np.exp(-(y / .16) ** 2), 0, 1)
    f = 0.13 + 0.45 * st + 0.55 * lu + 0.20 * fi * (1 - 0.75 * near) + 0.62 * near - 0.30 * soft.smoothstep(.86, 1.0, e) + 0.10 * np.exp(-((y - .45) / .2) ** 2)
    return f, 0.0035 + 0.017 * near * (0.6 + 0.8 * np.clip(lu + .3, 0, 1)) + 0.004 * np.clip(lu, 0, 1)


if "cloth" in what:
    for n in DO:
        L = np.load(f"assets/gear_sim_{n}.npy", mmap_mode="r")
        assert np.abs(L).max() < 0.655, n
        np.save(f"assets/gear_cloth_{n}.npy", np.round(np.asarray(L) / soft.UNIT).astype(np.int16)); print("packed", n, L.shape, flush=True)
if "static" in what:
    from gear import glove, pole, ski, models
    t0 = time.time(); rig = Rig(); ts = np.arange(5, 34, 0.1)
    g = glove.build(); pol, stp = pole.build()
    for s in "RL":
        up = rig.mat("hand_" + s, ts)[:, 2, :3].mean(0)               # world up as the hand sees it, on average
        m, n = (g, g.N) if s == "R" else (g.mirror(), g.N * np.array([-1, 1, 1]))
        st = stp if s == "R" else stp.mirror(); us = vnormals(st.V, st.F) @ nrm(up[None])[0]
        st.attr["stick"], st.attr["stick2"] = (0.20 + 0.26 * us + 0.50 * fb(st.V + q, 19.0, 2, 41) + 0.25 * fb(st.V + q, 6.0, 2, 42) for q in (0, 900)); put("strap_" + s, st)
        u = n @ nrm(up[None])[0]

        def stick(P):
            a = fb(P, 21.0, 2, 3); b = fb(P, 7.5, 3, 4); c = fb(P, 2.6, 2, 6)
            f = 0.20 + 0.36 * u + 0.66 * a + 0.24 * b + 0.10 * c + 0.34 * (1 - np.clip(m.attr["cav"], 0, 1)) - 0.10 * (m.attr["cav"] > 1.1)
            return f - 0.5 * soft.smoothstep(100, 125, -m.V[:, 1]) - 0.8 * (np.hypot(m.V[:, 0], m.V[:, 1]) < 21)
        P = m.V + (500 if s == "L" else 0); f = stick(P), stick(P + 1700.0)
        m.attr["stick"], m.attr["stick2"] = f; put("glove_" + s, m, N_=n)
        shell("gsnow_" + s, m.V, m.F, n, f, 0.0050 + 0.0030 * np.clip(fb(P, 30.0, 1, 5) * 1.5, -1, 1), lo=0.20)
    un = vnormals(pol.V, pol.F)[:, 2]; z = pol.V[:, 2]        # the grip's top and the basket catch powder, the shaft hardly any
    pol.attr["stick"], pol.attr["stick2"] = (np.where(z > 55, 0.10 + 0.20 * un, np.where(z < -1010, 0.42 + 0.10 * un, -0.10)) + 0.50 * fb(pol.V + q, 15.0, 2, 43) + 0.22 * fb(pol.V + q, 5.0, 2, 44) for q in (0, 900))
    put("pole", pol)
    r = ski.build()
    for s, seed in (("R", 1), ("L", 2)):
        h, gr = ski.terrain(r.V[:, 0], r.V[:, 1], seed); r.attr["hgt"], r.attr["grd"] = h, gr
        r.attr["stick"] = topsnow(r.V[:, 0], r.V[:, 1], seed)[0]
        # loose powder that slides along the top sheet: a strip of patches and streaks, 4 mm cells, periodic along the ski
        L = 1536; yy, xx = np.meshgrid(np.arange(L + 128) * 4.0, (np.arange(41) - 20) * 4.0, indexing="ij"); q = np.stack([xx + seed * 5000, yy, 0 * xx], -1).reshape(-1, 3)
        A = 0.30 + 0.62 * fb(q * np.array([1, .40, 1]), 58.0, 3, 51) + 0.24 * fb(q * np.array([1, .13, 1]), 11.0, 3, 52) + 0.20 * fb(q, 14.0, 3, 53)
        A = A.reshape(L + 128, 41); w = np.linspace(0, 1, 128)[:, None]; A[:128] = w * A[:128] + (1 - w) * A[L:]; D["loose_" + s] = A[:L].astype(np.float32)
        put("ski_" + s, r, 1.0)
        # snow on the top sheet: a grid of its own
        ny, nx = 470, 33
        y = np.linspace(ski.TAIL + .012, ski.TIP - .012, ny); t = np.linspace(-1, 1, nx); hw = np.maximum(ski.width(y) / 2 - .0030, .001)
        X = (hw[:, None] * t[None]).ravel(); Y = np.repeat(y, nx); Z = np.repeat(ski.thick(y), nx) + 0.0005
        f, H = topsnow(X, Y, seed)
        shell("ssnow_" + s, np.stack([X, Y, Z], 1), np.concatenate([grid(ny, nx)[:, [0, 1, 2]], grid(ny, nx)[:, [0, 2, 3]]]), np.tile([0, 0, 1.0], (len(X), 1)), f, H, 1.0, lo=-9)
    top = ski.thick(np.zeros(1))[0] * 1000
    bi = models.binding(2.8); bi.V[:, 2] += top
    bo = models.boot(4.2); bo.V[:, 2] += top
    for nme, m, seed in (("boot_R", bo, 21), ("boot_L", bo.mirror(), 22), ("binding", bi, 23)):
        n = vnormals(m.V, m.F); P = m.V + seed * 100.0
        f = 0.20 + 0.40 * n[:, 2] + 0.60 * fb(P, 32.0, 2, seed) + 0.30 * fb(P, 10.0, 2, seed + 1) + 0.25 * np.exp(-((m.V[:, 2] - 40) / 30) ** 2)
        m.attr["stick"] = m.attr["stick2"] = f; put(nme, m)
        shell("wsnow_" + nme, m.V, m.F, n, f, 0.010, lo=0.22)
    put("helmet", models.helmet(9.0))
    print("static baked in %.1f s" % (time.time() - t0))
if "rest" in what:
    rig = Rig(); D = dict(np.load("assets/gear_static.npz"))
if "static" in what or "rest" in what:
    for n in DO:
        r = np.load(f"assets/gear_sim_{n}_rest.npz")
        for k in soft.REST:
            D[f"cloth/{n}/{k}"] = np.asarray(r[k], np.float32)
        nu, nv = len(r["s"]), len(r["th"])
        mu, mv = (263, 160) if n.startswith("sleeve") else (2 * nu - 1, 2 * nv); D[f"cloth/{n}/grid"] = np.array([mu, mv], np.int32)      # drawn cells: 2.5 mm on the sleeves
        T = soft.Cloth(n, {k: np.asarray(r[k], float) for k in soft.REST}, (mu, mv)); s_, rr, th = T.su, T.r, T.tv
        P = np.stack([np.repeat(s_[:, None], mv, 1), rr[:, None] * np.cos(th), rr[:, None] * np.sin(th)], -1).reshape(-1, 3) * 1000 + GARMENTS.index(n) * 500.0
        x = np.repeat(s_[-1] - s_, mv) * 1000                         # mm from the hem
        U = np.zeros(mu * mv); K = U.copy(); W = U.copy()
        an = ("forearm_" if n.startswith("sleeve") else "shin_") + n[-1]; fr = np.arange(150, 1050, 9)
        for q in fr:                                                    # how much each spot looks up and how deep it lies in a fold, on average
            U += (T.surface(q)[1] @ rig.frame(an, np.array([q / 30.0]))[0, 2, :3]).ravel() / len(fr); K += T.cavity()[:len(U)] / len(fr); W += T.squeeze()[:len(U)] / len(fr)
        D[f"cloth/{n}/wr"] = (0.45 * W).astype(np.float32)          # the laminate remembers where it is squeezed most
        for key, Q in (("f", P), ("f2", P + 1700.0)):
            f = 0.36 * U + 0.07 * np.clip(K, -2, 4)
            if n.startswith("sleeve"):
                f += 0.02 + 0.22 * np.exp(-(x / 60) ** 2) - 0.25 * np.exp(-(x / 6) ** 2) + 0.64 * fb(Q, 30.0, 2, 31) + 0.26 * fb(Q, 9.0, 3, 32) + 0.08 * fb(Q, 2.8, 2, 35); H = 0.0050
            else:
                f += -0.02 + 0.30 * np.exp(-(x / 160) ** 2) + 0.12 * np.exp(-((x - 420) / 90) ** 2) + 0.64 * fb(Q, 48.0, 2, 33) + 0.28 * fb(Q, 14.0, 3, 34) + 0.08 * fb(Q, 4.0, 2, 36); H = 0.010
            D[f"cloth/{n}/{key}"] = f.astype(np.float32)
        D[f"cloth/{n}/H"] = np.float32(H)
    np.savez_compressed("assets/gear_static.npz", **D)
