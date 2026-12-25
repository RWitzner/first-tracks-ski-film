"""Imported first by the gear bake tools: numba's cache is keyed on the gear sources too, so edits never run stale code."""
import glob, hashlib, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import shared  # noqa: E402,F401
h = hashlib.md5()
for f in sorted(glob.glob(os.path.join(ROOT, "src", "gear", "*.py"))):
    if os.path.basename(f) in ("geo.py", "glove.py", "fist.py", "boot.py", "cloth.py", "ski.py", "models.py", "pole.py", "garments.py"):
        h.update(open(f, "rb").read())
d = os.path.join(shared.CACHE, "gear_" + h.hexdigest()[:12]); os.makedirs(d, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = d
import numba  # noqa: E402
numba.config.CACHE_DIR = d
