"""Compose saved layers again: recomp.py <outdir> <frames> [src=dir[,dir]] [spray=1] [half=0] [part=0/1] [skip=1] [stat=1]

Runs in Blender's Python or in plain Python with OpenImageIO. half=1 composes at 960x540 (preview and metering).
live=1 waits for the exposure: only pictures up to the number in <outdir>/ready.txt are made, with assets/ae_live.npy as it is at that moment.
stat=1 also writes s####.npy = (metered level, darkest tone) beside each picture, which tools/meter.py turns into the exposure."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shared import bl
import numpy as np
from film import layers, comp
a = bl.args(); out = os.path.abspath(a[0]); o = dict(k.split("=", 1) for k in a[2:] if "=" in k); src = [os.path.abspath(p) for p in o.get("src", a[0]).split(",")]; os.makedirs(out, exist_ok=True)
r = []
for p in a[1].split(","):
    st = 1
    if ":" in p: p, st = p.split(":")
    x, _, y = p.partition("-"); r += list(range(int(x), int(y or x) + (1 if int(st) > 0 else -1), int(st)))
i, n = [int(k) for k in o.get("part", "0/1").split("/")]
C = comp.Comp(spray=o.get("spray", "1") == "1"); half = o.get("half") == "1"; wait = float(o.get("wait", "0")) * 60; t0 = time.time()
if half and o.get("ae") != "1": C.ae = None          # metering: the exposure of each picture by itself; ae=1 keeps the film's exposure


def small(L):
    q = lambda v: (v[::2, ::2].astype(np.float32) + v[1::2, ::2] + v[::2, 1::2] + v[1::2, 1::2]) / 4          # noqa: E731
    return {k: (v[::2, ::2] if k == "depth" else q(v)) for k, v in L.items()}


todo = r[i::n]; left = []
while todo:
    left = []
    for f in todo:
        if o.get("skip", "1") == "1" and os.path.exists(f"{out}/c{f:04d}.png"): continue
        p = next((f"{d}/l{f:04d}.exr" for d in src if os.path.exists(f"{d}/l{f:04d}.exr") and time.time() - os.path.getmtime(f"{d}/l{f:04d}.exr") > 4), None)
        if p is None: left.append(f); continue
        if o.get("live") == "1":
            g = f"{out}/ready.txt"
            if not os.path.exists(g) or f > int(open(g).read() or -1): left.append(f); continue
            k = f"{out}/c{f:04d}.lock"                                        # several processes share the list: the one that sets the lock makes the picture
            if os.path.exists(k) and time.time() - os.path.getmtime(k) > 180: os.remove(k)
            try: h = os.open(k, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(h, str(os.getpid()).encode()); os.close(h)
            except FileExistsError: left.append(f); continue
            C.ae = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "ae_live.npy"))
        t = time.time(); L = layers.load_saved(p); L = small(L) if half else L
        e = C.frame(f, L)
        if o.get("stat", "1") == "1": np.save(f"{out}/s{f:04d}.npy", np.array([C.stat["meter"], C.stat["dark"]]))
        comp.save_png(f"{out}/t{f:04d}.png", e); os.replace(f"{out}/t{f:04d}.png", f"{out}/c{f:04d}.png")      # never half a picture under its real name
        print("[comp] %d %.1f s" % (f, time.time() - t), flush=True)
        if o.get("live") == "1" and os.path.exists(k): os.remove(k)
    if not left or time.time() - t0 > wait: break
    todo = left; time.sleep(4 if o.get("live") == "1" else 20)
print("[comp] done, missing", len(left), flush=True)
