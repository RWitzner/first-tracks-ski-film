"""Find things that are there in one single picture only: pops.py <dir> <a-b> [out.npz]   (flow-aligned, the picture against both neighbours, borders left out)"""
import os, sys, cv2, numpy as np
d = sys.argv[1]; a, b = map(int, sys.argv[2].split("-")); S = 2
def g(f): return cv2.resize(cv2.cvtColor(cv2.imread(f"{d}/c{f:04d}.png"), cv2.COLOR_BGR2GRAY), None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA)
D = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); P = g(a - 1); X_ = g(a); out = []
for f in range(a, b + 1):
    N = g(f + 1); h, w = X_.shape; Y, X = np.mgrid[0:h, 0:w].astype(np.float32); r = []; ok = np.ones((h, w), bool)
    for q in (P, N):
        fl = D.calc(X_, q, None); x, y = X + fl[..., 0], Y + fl[..., 1]; ok &= (x > 2) & (y > 2) & (x < w - 3) & (y < h - 3)
        r.append(cv2.remap(q, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32))
    lo, hi = np.minimum(*r), np.maximum(*r); e = np.where(ok, np.maximum(X_ - hi, 0) - np.maximum(lo - X_, 0), 0).astype(np.float32)   # outside the span of both neighbours
    m = cv2.GaussianBlur(e, (0, 0), 6); j = np.argmax(np.abs(m)); out.append((f, float(np.abs(m).flat[j]), int(j % w) * S, int(j // w) * S, float((np.abs(m) > 8).mean() * 100)))
    P, X_ = X_, N
np.savez(sys.argv[3] if len(sys.argv) > 3 else "renders/pops.npz", o=np.array(out))
