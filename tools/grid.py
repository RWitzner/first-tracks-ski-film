"""Pictures side by side for viewing: grid.py <dir> <out.jpg> <frames, e.g. 944-1028:12 or 1,5,9> [cols=2] [w=800] [crop=x0,y0,x1,y1 in 0..1]"""
import sys, os, cv2, numpy as np
d, out, spec = sys.argv[1:4]; o = dict(cols="2", w="800", crop="0,0,1,1"); o.update(dict(k.split("=", 1) for k in sys.argv[4:])); fs = []
for p in spec.split(","):
    st = 1
    if ":" in p: p, st = p.split(":")
    a, _, b = p.partition("-"); fs += list(range(int(a), int(b or a) + 1, int(st)))
fs = [f for f in fs if os.path.exists(f"{d}/c{f:04d}.png")]; W = int(o["w"]); n = int(o["cols"]); x0, y0, x1, y1 = map(float, o["crop"].split(",")); ims = []
for f in fs:
    a = cv2.imread(f"{d}/c{f:04d}.png"); h, w = a.shape[:2]; a = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]; H = round(W * a.shape[0] / a.shape[1])
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if W < a.shape[1] else cv2.INTER_CUBIC); cv2.putText(a, "%d  %.2fs" % (f, f / 30), (8, 20), 0, 0.55, (0, 255, 255), 1, cv2.LINE_AA); ims.append(a)
if not ims: sys.exit("no such frames yet")
while len(ims) % n: ims.append(np.zeros_like(ims[0]))
cv2.imwrite(out, np.vstack([np.hstack(ims[k:k + n]) for k in range(0, len(ims), n)]), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(len(fs), "frames", fs[0], "-", fs[-1])
