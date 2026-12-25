"""Frame-to-frame stability of finished pictures: flicker.py <dir> <a-b>   (flow-aligned, before/after average against the middle frame)"""
import os, sys, cv2, numpy as np
d = sys.argv[1]; a, b = map(int, sys.argv[2].split("-")); G = {}
def g(f):
    if f not in G: G[f] = cv2.cvtColor(cv2.imread(f"{d}/c{f:04d}.png"), cv2.COLOR_BGR2GRAY)
    return G[f]
D = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
for f in range(a + 1, b):
    if not all(os.path.exists(f"{d}/c{q:04d}.png") for q in (f - 1, f, f + 1)): continue
    x = g(f); h, w = x.shape; Y, X = np.mgrid[0:h, 0:w].astype(np.float32); r = []
    for q in (f - 1, f + 1):
        fl = D.calc(x, g(q), None); r.append(cv2.remap(g(q), X + fl[..., 0], Y + fl[..., 1], cv2.INTER_LINEAR).astype(np.float32))
    e = x.astype(np.float32) - (r[0] + r[1]) / 2; ok = np.abs(r[0] - r[1]) < 12; lo = cv2.GaussianBlur(np.where(ok, e, 0), (0, 0), 8 * w / 960)
    print("%4d  mean %.2f  low-frequency: median %.2f p99 %.2f  fine %.2f  unmatched %.0f %%" % (f, x.mean(), np.median(np.abs(lo)), np.percentile(np.abs(lo), 99), np.median(np.abs(e[ok])), 100 * (1 - ok.mean())))
