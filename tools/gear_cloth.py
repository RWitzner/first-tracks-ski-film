"""Simulate one garment:  gear_cloth.py sleeve_L [fine] [h mm] [f0 nf]   -> assets/gear_sim_<name>.npy (frames, verts, 3) in its anchor frame.
The film uses fine 15, h 3.5 for the sleeves (13 minutes each) and fine 10, h 7.5 for the legs."""
import gear_env, os, sys, time, numpy as np
from gear import garments as G
from gear.body import Rig
name = sys.argv[1]; leg = name.startswith("leg"); fine = int(sys.argv[2]) if len(sys.argv) > 2 else 10 if leg else 15; h = float(sys.argv[3]) / 1000 if len(sys.argv) > 3 else 0.0075 if leg else 0.0035
f0, nf = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1200)
rig = Rig(); ck = G.Clock(rig, 48, 60, f0, nf, fine)
kind, _, s = name.partition("_")
g = getattr(G, kind)(rig, s, ck, h)
T = g["T"]; print(name, flush=True)
L = G.simulate(g, ck)
j = np.linalg.norm(L[2:] - 2 * L[1:-1] + L[:-2], axis=2)
print("jitter (second difference) mm: median %.2f, 99%% %.2f, max %.1f" % (np.median(j) * 1000, np.percentile(j, 99) * 1000, j.max() * 1000))
name += os.environ.get("OUTTAG", "")
np.save(f"assets/gear_sim_{name}.npy", L); np.savez(f"assets/gear_sim_{name}_rest.npz", s=T.s, c=T.c, th=T.th, du=T.du, dv=T.dv, h=h, f0=f0, e0=g["e0"] if "e0" in g else 0)
