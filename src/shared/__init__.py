"""Numba's on-disk cache does not notice when a function in another file changes. Key the cache folder on the contents
of src/shared and src/film, so edited noise or terrain code can never live on inside old compiled callers."""
import glob
import hashlib
import os
import sys
import tempfile

_src = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_h = hashlib.md5()
for _f in sorted(glob.glob(os.path.join(_src, "shared", "*.py")) + glob.glob(os.path.join(_src, "film", "*.py"))):
    with open(_f, "rb") as _fh:
        _h.update(os.path.basename(_f).encode()); _h.update(_fh.read().replace(b"\r\n", b"\n"))
_base = os.environ.get("FIRST_TRACKS_CACHE") or os.path.join(tempfile.gettempdir(), "first_tracks_numba")
CACHE = os.path.join(_base, _h.hexdigest()[:12])
os.makedirs(CACHE, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = CACHE
if "numba" in sys.modules:
    sys.modules["numba"].config.CACHE_DIR = CACHE
