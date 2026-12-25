"""Where do two rigs differ?  python tools/rig_diff.py <old rig.npz> <new rig.npz>     prints first and last picture, and by how much, for every joint"""
import sys, numpy as np
a, b = (np.load(p) for p in sys.argv[1:3]); t = a["t"]
for k in a.files:
    if k == "t": continue
    x, y = a[k].astype(float), b[k].astype(float); d = np.abs(x - y).reshape(len(t), -1).max(1); i = np.flatnonzero(d > 1e-6)
    print("%-10s" % k, "same" if not len(i) else "pictures %.1f to %.1f, most %.4f at %.1f; from picture 215 on %.2e" % (i[0] / 8, i[-1] / 8, d.max(), d.argmax() / 8, d[1720:].max()))
