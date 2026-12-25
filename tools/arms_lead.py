"""The sleeve's first seconds with a run-up:  arms_lead.py sleeve_R <frames to make> [open=40] [lead=48] [rest=12] [tag=_p0]   -> assets/gear_sim_<name><tag>.npy
At frame 0 the elbow is already bent past square. A sleeve that is laid round such an elbow crosses itself in the crook and balls up into a knot that stays there.
So the arm begins `lead` frames before the film with an elbow of only `open` degrees and bends it to the first pose, the last `rest` frames it holds still. The film's
own arms are not touched. Join it with: tools/arms_cloth.py join=R:0:0:<frames>"""
import gear_env, sys, numpy as np
from gear import garments as G
from gear.body import Rig, nrm
name, nf = sys.argv[1], int(sys.argv[2]); A = dict(x.split("=") for x in sys.argv[3:]); opening, lead, rest, tag = float(A.get("open", 40)), int(A.get("lead", 48)), int(A.get("rest", 12)), A.get("tag", "_p0"); s = name[-1]


def turn(v, k, a):
    """v turned by the angles a round the unit axis k."""
    c, q = np.cos(a)[:, None], np.sin(a)[:, None]; return v * c + np.cross(k, v) * q + k * (v @ k)[:, None] * (1 - c)


class Lead(Rig):
    """The film's body, and before t = 0 the same first pose with this arm's elbow opening backwards in time."""

    def at(self, key, t):
        a = super().at(key, t); t = np.asarray(t, float)
        if key not in ("wrist_" + s, "hand_" + s) or not (t < 0).any(): return a
        S, E, W = (self.d[k + s][0] for k in ("shoulder_", "elbow_", "wrist_")); u, w = nrm(E - S), nrm(W - E); k = nrm(np.cross(u, w)); b = np.arccos(np.clip(u @ w, -1, 1))
        x = np.clip((t * 30 + lead) / (lead - rest), 0, 1); x = x * x * x * (x * (6 * x - 15) + 10); q = -(b - np.radians(opening)) * (1 - x); m = t < 0; n = int(m.sum())
        if key[0] == "w": a[m] = E + turn(np.repeat((W - E)[None], n, 0), k, q[m]); return a
        M = self.d["hand_" + s][0]; a[m, :3, 3] = E + turn(np.repeat((M[:3, 3] - E)[None], n, 0), k, q[m])
        for j in range(3): a[m, :3, j] = turn(np.repeat(M[None, :3, j], n, 0), k, q[m])
        return a


rig = Lead(); ck = G.Clock(rig, 48, 60, -lead, lead + nf, 15); g = G.sleeve(rig, s, ck, 0.0035); T = g["T"]; e = [np.degrees(np.arccos(np.clip((nrm(rig.at("elbow_" + s, t) - rig.at("shoulder_" + s, t)) * nrm(rig.at("wrist_" + s, t) - rig.at("elbow_" + s, t))).sum(1), -1, 1)))[0] for t in (np.array([-lead / 30]), np.array([-.8]), np.array([-1e-4]), np.array([0.0]))]
print(name, "elbow bend at the first pose, 0.8 s before, just before and at frame 0:", np.round(e, 1), flush=True); L = G.simulate(g, ck); assert np.isfinite(L).all()
np.save(f"assets/gear_sim_{name}{tag}.npy", L[lead:]); np.savez(f"assets/gear_sim_{name}{tag}_rest.npz", s=T.s, c=T.c, th=T.th, du=T.du, dv=T.dv, h=0.0035, f0=0, e0=g["e0"]); print("done", flush=True)
