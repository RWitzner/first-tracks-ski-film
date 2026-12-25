"""Which places along the run see the sun past the trees. A depth map of the forest drawn from the sun (Blender), and
`sunvis(P)` with soft edges that widen with the distance to the branch, for the airborne snow in the compositor.

  blender -b --python src/film/sunmap.py -- [cell_m]      writes assets/sunmap.npz (after film.forest)
"""
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    from shared import bl               # noqa: E402,F401  (inside Blender this also finds numba)
except ImportError:
    bl = None
from shared import config as C          # noqa: E402
from numba import njit, prange          # noqa: E402

PATH = os.path.join(C.ASSETS, "sunmap.npz")
S = C.SUN_DIR
U = np.cross([0, 0, 1.0], S); U /= np.linalg.norm(U)
V = np.cross(S, U)
FAR = 420.0


@njit(parallel=True, fastmath=True, cache=True)
def _vis(P, M, c, U, V, S, res, lo):
    n = len(P); o = np.empty(n, np.float32); nx, ny = M.shape
    for i in prange(n):
        x = P[i, 0] - c[0]; y = P[i, 1] - c[1]; z = P[i, 2] - c[2]
        u = (x * U[0] + y * U[1] + z * U[2] - lo[0]) / res; v = (x * V[0] + y * V[1] + z * V[2] - lo[1]) / res; w = x * S[0] + y * S[1] + z * S[2]
        if u < 3 or v < 3 or u > nx - 4 or v > ny - 4:
            o[i] = 1.0; continue
        # distance to the branches that may block, from a small neighbourhood
        d = 0.0; m = 0
        for a in (-2, 0, 2):
            for b in (-2, 0, 2):
                q = M[int(u + a), int(v + b)] - w
                if q > 0.06:
                    d += q; m += 1
        r = 1.0 if m == 0 else max(1.0, d / m * 0.0047 / res)
        s = 0.0
        for k in range(12):
            a = 2.399963 * k + 1.7 * (i % 7); q = r * math.sqrt((k + 0.5) / 12)
            uu = min(max(u + q * math.cos(a), 0.0), nx - 1.0); vv = min(max(v + q * math.sin(a), 0.0), ny - 1.0)
            if M[int(uu), int(vv)] - w <= 0.06:
                s += 1.0 / 12
        o[i] = s
    return o


_m = None


def sunvis(P):
    """0..1 for world points (n, 3)."""
    global _m
    P = np.ascontiguousarray(np.asarray(P, np.float64).reshape(-1, 3))
    if _m is None:
        if not os.path.exists(PATH):
            return np.ones(len(P), np.float32)
        k = np.load(PATH); _m = (np.ascontiguousarray(k["m"].astype(np.float32)), k["c"].astype(float), float(k["res"]), k["lo"].astype(float))
    m, c, res, lo = _m
    return _vis(P, m, c, U, V, S, res, lo)


def build(res=0.05):
    from shared import bl
    import bpy
    from film.scene import Film
    from shared.slope import base
    x, y = np.meshgrid(np.linspace(-16, 18, 35), np.linspace(-14, 274, 289)); z = base(x, y) + 3.0 * (y < 0)          # the snow nose at the start is up to 8 m high
    P = np.concatenate([np.stack([x, y, z + h], -1).reshape(-1, 3) for h in (-1.0, 6.0)]); c = P.mean(0)
    q = np.stack([(P - c) @ U, (P - c) @ V], 1); lo, hi = q.min(0) - 0.5, q.max(0) + 0.5
    nu, nv = [int(math.ceil(a / res)) for a in (hi - lo)]
    F = Film(nu, nv, 1, parts="trees,rocks", blur=False); s = F.s
    cam = bpy.data.cameras.new("sunmap"); cam.type = "ORTHO"; cam.ortho_scale = max(nu, nv) * res; cam.clip_end = 2000
    ob = bpy.data.objects.new("sunmap", cam); s.collection.objects.link(ob); s.camera = ob
    from mathutils import Matrix
    mid = c + U * (lo[0] + nu * res / 2) + V * (lo[1] + nv * res / 2) + S * FAR
    ob.matrix_world = Matrix(np.vstack([np.column_stack([U, V, S, mid]), [0, 0, 0, 1]]).tolist())
    s.render.use_motion_blur = False; s.cycles.max_bounces = 0; s.cycles.samples = 1; s.cycles.use_adaptive_sampling = False
    p = os.path.join(C.RENDERS, "sunmap.exr"); im = s.render.image_settings
    im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "32"; im.exr_codec = "NONE"
    s.render.filepath = p; bpy.ops.render.render(write_still=True)
    from film import layers
    d = layers.read(p)["depth"]; os.remove(p)
    m = np.where(d > 1e5, -1e4, FAR - d)[::-1].T.astype(np.float32)            # index [u, v], v upwards
    np.savez_compressed(PATH, m=np.round(m * 64) / 64, c=c, res=res, lo=lo)
    print("sunmap %d x %d, share of texels with trees %.2f" % (nu, nv, (m > -1e3).mean()))


if __name__ == "__main__":
    from shared import bl
    a = bl.args(); build(float(a[0]) if a else 0.05)
