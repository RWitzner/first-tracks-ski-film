#!/usr/bin/env python3
"""First Tracks: rebuild the film, a single picture or the soundtrack.

  python first_tracks.py setup                 numba, scipy and OpenCV for Blender's own Python, into pylib/
  python first_tracks.py scene                 download the baked scene and unpack it into assets/
  python first_tracks.py still 640             one finished picture                    -> out/stills/c0640.png
  python first_tracks.py sound                 the soundtrack                          -> out/audio.wav
  python first_tracks.py film                  all 1200 pictures, sound and the film   -> out/first-tracks.mp4
  python first_tracks.py bake run              make a part of the scene again from its code (see `bake --list`)

Needs Python 3.9 or newer, Blender 5.3 and, for the finished film, ffmpeg. Set BLENDER if Blender is not found by itself."""
import argparse
import concurrent.futures
import glob
import hashlib
import http.client
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(ROOT, "pylib")
RELEASE = "https://github.com/RWitzner/first-tracks-ski-film/releases/download/v1.0.0/"
PACKS = {"first-tracks-scene.zip": "50edb5f5b6ca68f7734e88fec8eb18d48d347d13ca5c28cdb0a02c10f3752003", "first-tracks-snow.zip": "60e63ac74b09ea0355ade1d2e42ecffda837186a13d55f652c0ca046ced43c52"}
PIP = ["numba==0.64.0", "llvmlite==0.46.0", "scipy", "opencv-python-headless"]
FRAMES = 1200


def blender():
    for p in [os.environ.get("BLENDER"), shutil.which("blender"),
              r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe", "/Applications/Blender.app/Contents/MacOS/Blender"]:
        if p and os.path.isfile(p):
            return os.path.realpath(p)
    sys.exit("Blender 5.3 was not found. Set BLENDER to its program file.")


def blender_python():
    d = os.path.dirname(blender())
    for q in ("*/python/bin/python.exe", "*/python/bin/python3.*", "../Resources/*/python/bin/python3.*"):
        f = [p for p in sorted(glob.glob(os.path.join(d, q))) if "config" not in p]
        if f:
            return f[0]
    sys.exit("Blender's own Python was not found beside " + d)


def environment(**more):
    path = os.pathsep.join([LIB, os.path.join(ROOT, "src"), os.path.join(ROOT, "tools")])
    return dict(os.environ, BLENDER=blender(), PYTHONPATH=path, PYTHONUTF8="1", **more)


def python(*a, cwd=ROOT, **env):
    subprocess.check_call([blender_python(), *a], cwd=cwd, env=environment(**env))


def in_blender(script, *a, **env):
    subprocess.check_call([blender(), "-b", "--factory-startup", "--python-exit-code", "1", "--python", script, "--", *map(str, a)], cwd=ROOT, env=environment(**env))


def need(*files):
    miss = [f for f in files if not os.path.exists(os.path.join(ROOT, "assets", f))]
    if miss:
        sys.exit("missing in assets/: %s. Run `python first_tracks.py scene` first." % ", ".join(miss))


def setup(_):
    py = blender_python()
    if subprocess.call([py, "-m", "pip", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL):
        subprocess.check_call([py, "-m", "ensurepip", "--user"])
    subprocess.check_call([py, "-m", "pip", "install", "--no-deps", "--upgrade", "--target", LIB, *PIP])
    print("ready:", LIB)


def fetch(name, p, block=16 << 20, at_once=8):
    """Eight pieces at a time, because one connection is slow. What is fetched is kept if the command stops."""
    part, seen = p + ".part", p + ".pieces"
    with urllib.request.urlopen(urllib.request.Request(RELEASE + name, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    done = set()
    if os.path.exists(part) and os.path.exists(seen) and os.path.getsize(part) == size:
        done = set(map(int, open(seen).read().split()))
    else:
        with open(part, "wb") as f:
            f.truncate(size)
        open(seen, "w").close()
    lock = threading.Lock()

    def piece(k):
        a, b = k * block, min(size, (k + 1) * block)
        for wait in (2, 5, 15, 30, 60, None):
            try:
                q = urllib.request.Request(RELEASE + name, headers={"Range": "bytes=%d-%d" % (a, b - 1)})
                with urllib.request.urlopen(q, timeout=60) as r:
                    data = r.read()
                if r.status == 206 and len(data) == b - a:
                    break
            except (OSError, http.client.HTTPException):
                pass
            if wait is None:
                raise OSError("no answer")
            time.sleep(wait)
        with lock:
            with open(part, "r+b") as f:
                f.seek(a); f.write(data)
            with open(seen, "a") as f:
                f.write("%d\n" % k)
            done.add(k)
            print("\r%s  %.0f of %.0f MB" % (name, min(size, len(done) * block) / 1e6, size / 1e6), end="", flush=True)

    with concurrent.futures.ThreadPoolExecutor(at_once) as pool:
        jobs = [pool.submit(piece, k) for k in range((size + block - 1) // block) if k not in done]
        try:
            for x in concurrent.futures.as_completed(jobs):
                x.result()
        except (OSError, KeyboardInterrupt):
            pool.shutdown(wait=False, cancel_futures=True)
            sys.exit("\nThe download stopped. Start the command again to go on from there.")
    print()
    os.replace(part, p)
    os.remove(seen)


def scene(o):
    os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
    for name, want in PACKS.items():
        p = os.path.join(o.packs or ROOT, name)
        if not os.path.exists(p):
            fetch(name, p)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while chunk := f.read(1 << 22):
                h.update(chunk)
        if h.hexdigest() != want:
            sys.exit("%s is damaged or from another version. Delete it and try again." % p)
        with zipfile.ZipFile(p) as z:
            z.extractall(ROOT)
        if not o.packs:
            os.remove(p)
        print("unpacked", name)


def parts(f):
    """The rocks lie behind the skier between 520 and 1049. Up to 180 the forest is seen from above, and a thinner one is used."""
    return "trees,vista,gear" if 520 <= f < 1050 else "trees,rocks,vista,gear", "forest_start" if f <= 180 else "forest"


def render(out, a, b, width, samples):
    q, forest = parts(a)
    in_blender("tools/render_film.py", out, "%d-%d" % (a, b), "w=%d" % width, "spp=%d" % samples, "parts=" + q, "keep=0", "comp=1", FOREST=forest)


def still(o):
    need("rig.npz", "trees.blend", "ae.npy", "spray"); out = os.path.join(ROOT, "out", "stills")
    for f in o.frame:
        if not 0 <= f < FRAMES:
            sys.exit("the film has the pictures 0 to 1199")
        p = os.path.join(out, "c%04d.png" % f)
        if os.path.exists(p):
            os.remove(p)
        render(out, f, f, o.width, o.samples); print(p)


def sound(o):
    need("rig.npz", "telemetry.npz", "forest.npz", "events.json"); python("src/audio/synth.py", os.path.join(ROOT, "out", "audio.wav"))


def film(o):
    need("rig.npz", "trees.blend", "ae.npy", "spray"); raw = os.path.join(ROOT, "renders", "film"); a, _, b = o.frames.partition("-"); a, b = int(a), int(b or a)
    have = lambda f: os.path.exists(os.path.join(raw, "c%04d.png" % f))                                    # noqa: E731
    while todo := [f for f in range(a, b + 1) if not have(f)]:                                              # at most 60 pictures per process: Blender's memory stays clean
        n = next((i for i, f in enumerate(todo) if f != todo[0] + i or parts(f) != parts(todo[0]) or i == 60), len(todo))
        render(raw, todo[0], todo[0] + n - 1, o.width, o.samples)
    left = sum(not have(f) for f in range(FRAMES))
    if left:
        return print("%d pictures are still missing for the whole film" % left)
    done = raw
    if o.width == 1920:                                                                                     # the small knocks a stabilised helmet camera lets through
        done = os.path.join(ROOT, "renders", "final"); n = max(1, min(6, (os.cpu_count() or 4) // 4)); e = [FRAMES * i // n for i in range(n + 1)]
        run = [subprocess.Popen([blender_python(), "tools/jolt.py", raw, done, "%d-%d" % (x, y - 1)], cwd=ROOT, env=environment()) for x, y in zip(e, e[1:])]
        if any([p.wait() for p in run]):
            sys.exit("the knocks could not be added to every picture")
    if not os.path.exists(os.path.join(ROOT, "out", "audio.wav")):
        sound(o)
    python("tools/assemble.py", done, "out/first-tracks.mp4", "crf=14"); print(os.path.join(ROOT, "out", "first-tracks.mp4"))


SRC = os.path.join(ROOT, "src")
BAKES = {
    "run": ("the skier: line, body, head, arms and skis at 240 Hz", lambda: python("-m", "film.rig", cwd=SRC)),
    "track": ("the track the skis leave in the snow", lambda: python("-m", "film.track", cwd=SRC)),
    "sun": ("where the sun reaches the ground", lambda: in_blender("src/film/sunmap.py")),
    "snow": ("all snow in the air", lambda: (python("-m", "spray.sim", "all", cwd=SRC), python("tools/spray_bunch.py"))),
    "sleeves": ("the jacket's sleeves", lambda: python("tools/arms_cloth.py")),
    "trousers": ("the legs of the trousers", lambda: [python("tools/gear_cloth.py", "leg_" + s) for s in "LR"] and python("tools/gear_bake.py", "cloth", "rest", GARMENTS="leg_L,leg_R")),
    "mountains": ("the ranges, the valley and the far forest", lambda: [python("src/vista/%s.py" % s) for s in ("terrain", "bake", "forest")]),
}


def bake(o):
    if o.list or not o.part:
        return print("\n".join("%-10s %s" % (k, v[0]) for k, v in BAKES.items()))
    os.makedirs(os.path.join(ROOT, "renders"), exist_ok=True)
    for p in o.part:
        BAKES[p][1]()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = a.add_subparsers(dest="what", required=True)
    s.add_parser("setup").set_defaults(run=setup)
    p = s.add_parser("scene"); p.add_argument("--packs", help="folder that already holds the two zip files"); p.set_defaults(run=scene)
    for name, run in (("still", still), ("film", film)):
        p = s.add_parser(name); p.set_defaults(run=run)
        p.add_argument("--width", type=int, default=1920); p.add_argument("--samples", type=int, default=96)
        if name == "still":
            p.add_argument("frame", type=int, nargs="+", help="0 to 1199, 30 a second")
        else:
            p.add_argument("--frames", default="0-1199", help="only these pictures, for several machines or an evening at a time")
    s.add_parser("sound").set_defaults(run=sound)
    p = s.add_parser("bake"); p.add_argument("part", nargs="*", choices=list(BAKES)); p.add_argument("--list", action="store_true"); p.set_defaults(run=bake)
    o = a.parse_args(); o.run(o)


if __name__ == "__main__":
    main()
