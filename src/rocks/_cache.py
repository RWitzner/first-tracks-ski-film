"""Numba's compile cache does not see changes in functions from other files, so the folder is keyed on this part's numba code.
Import this before geo, mesh, field and tex; whatever is imported afterwards gets the folder it had before."""
import hashlib
import os
import shared
import numba
from shared import noise, slope            # noqa: F401
from film import surface                   # noqa: F401

_h = hashlib.md5()
for _f in ("geo.py", "mesh.py", "field.py", "tex.py"):
    _h.update(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), _f), "rb").read().replace(b"\r\n", b"\n"))
_old = numba.config.CACHE_DIR
numba.config.CACHE_DIR = shared.CACHE + "_rocks_" + _h.hexdigest()[:10]
os.makedirs(numba.config.CACHE_DIR, exist_ok=True)
try:
    from rocks import geo, mesh, field, tex     # noqa: E402,F401
finally:
    numba.config.CACHE_DIR = _old
