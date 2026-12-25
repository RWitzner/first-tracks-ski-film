"""Render film frames to layers (and finished pictures). Run in Blender:

  render_film.py <outdir> <frames: a-b[:step][,..]> [w=1920] [spp=96] [thr=0.015] [parts=trees,rocks,vista,gear] [comp=1] [keep=1] [spray=1] [max=60]

A range may run backwards (1199-479:-1). Skips frames that already exist, so several machines or restarts can share a list; `max` frames per process keeps memory clean."""
import os, sys, time
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"), os.path.dirname(os.path.abspath(__file__))]
from shared import bl, config as C
import numpy as np

a = bl.args(); out = os.path.abspath(a[0]); os.makedirs(out, exist_ok=True)
o = dict(w="1920", spp="96", thr="0.015", parts="trees,rocks,vista,gear", comp="1", keep="1", spray="1", max="60", q="1")
o.update(dict(k.split("=", 1) for k in a[2:]))


def frames(s):
    r = []
    for p in s.split(","):
        st = 1
        if ":" in p: p, st = p.split(":")
        x, _, y = p.partition("-"); r += list(range(int(x), int(y or x) + (1 if int(st) > 0 else -1), int(st)))
    return r


keep, docomp = o["keep"] == "1", o["comp"] == "1"
done = lambda f: os.path.exists(f"{out}/{'l' if keep else 'c'}{f:04d}.{'exr' if keep else 'png'}") or os.path.exists(f"{out}/l{f:04d}.far")          # noqa: E731   (.far: the other machine has it)
todo = [f for f in frames(a[1]) if not done(f)]
print("[render] %d frames to do" % len(todo), flush=True)
if todo:
    from film.scene import Film
    from film import layers, comp
    w = int(o["w"]); F = Film(w, w * 9 // 16, int(o["spp"]), float(o["thr"]), parts=o["parts"], ground_q=float(o["q"]))
    if "trees" in o["parts"]:
        from trunk_foot import foot
        foot()
    CP = comp.Comp(spray=o["spray"] == "1") if docomp else None
    n = 0
    for f in todo:
        if done(f): continue
        t0 = time.time(); tmp = f"{out}/tmp_{os.getpid()}.exr"
        F.render(f, tmp); t1 = time.time(); L = layers.load(tmp); os.remove(tmp); t2 = time.time()
        if keep: layers.save(f"{out}/l{f:04d}.exr", L)
        t3 = time.time()
        if CP: comp.save_png(f"{out}/c{f:04d}.png", CP.frame(f, L))
        print("[render] %d render %.1f denoise %.1f save %.1f comp %.1f" % (f, t1 - t0, t2 - t1, t3 - t2, time.time() - t3), flush=True)
        n += 1
        if n >= int(o["max"]): break
