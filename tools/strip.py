"""Consecutive pictures side by side, to see the movement: strip.py <dir> <a-b[:step]> <out.jpg> [cols=8] [w=300]"""
import os, sys
import cv2, numpy as np
d, r, out = sys.argv[1:4]; o = dict(k.split("=", 1) for k in sys.argv[4:]); n = int(o.get("cols", 8)); w = int(o.get("w", 300)); r, _, st = r.partition(":"); a, b = [int(x) for x in r.split("-")]; T = []
for f in range(a, b + 1, int(st or 1)):
    im = cv2.imread(os.path.join(d, f"c{f:04d}.png")); im = np.zeros((1080, 1920, 3), np.uint8) if im is None else im
    im = cv2.resize(im, (w, w * 9 // 16), interpolation=cv2.INTER_AREA); cv2.putText(im, str(f), (4, 14), 0, 0.42, (0, 255, 255), 1, cv2.LINE_AA); T.append(im)
while len(T) % n: T.append(np.zeros_like(T[0]))
cv2.imwrite(out, np.vstack([np.hstack(T[i:i + n]) for i in range(0, len(T), n)]), [1, 90])
