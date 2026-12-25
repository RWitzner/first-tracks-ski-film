"""Everything airborne: powder spray, grains, chunks, spindrift, ice crystals, specks on the lens.

  sim.py     the simulation of the whole film, baked per film frame        python -m spray.sim   (from src/)
  render.py  render(frame, cam4x4, depth, scene, cfg), chunks(frame), lens(frame)
  events.py  table of the special events (branch dumps, landings), edit positions there
"""
import glob
import hashlib
import os
import sys

import shared                      # keys the numba cache on src/shared + src/film

_h = hashlib.md5()
for _f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"))):
    if os.path.basename(_f) in ("sim.py", "events.py"):
        continue                   # no compiled code in these: settings can change without compiling everything again
    with open(_f, "rb") as _fh:
        _h.update(os.path.basename(_f).encode()); _h.update(_fh.read().replace(b"\r\n", b"\n"))
CACHE = os.path.join(shared.CACHE, "spray_" + _h.hexdigest()[:12])
os.makedirs(CACHE, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = CACHE
if "numba" in sys.modules:
    sys.modules["numba"].config.CACHE_DIR = CACHE
