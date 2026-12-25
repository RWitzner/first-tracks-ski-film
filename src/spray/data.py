"""Baked snow per film frame: assets/spray/fNNNN.npz.

Positions are metres relative to the eye of that frame, stored as float16: about a third of a pixel anywhere in the
picture. Velocities are world velocities in m/s.
  eye (3,)          eye position, world, float64
  m*                mist parents     p (n,3) v (n,3) float16, s uint8 (radius, 0.25 mm steps), a uint8 (age, 20 ms steps), i uint32
  g*                grain parents    p v float16, r float16 (m), i uint32
  c*                crumbs           p v float16, r float16, i uint32
  k*                chunks           p float32 (world), v float16, r float16, a float32 (rolled angle), i uint32
  mm, gm            mass of one mist / grain parent (kg)
"""
import os
import numpy as np
from numba import njit, prange
from shared import config as C
from spray import air as A

DIR = os.environ.get("SPRAY_DIR") or os.path.join(C.ASSETS, "spray")        # variants can live elsewhere while tuning
DUMP_ID = 20         # windows from this number to 59 are branch dumps: snow that falls in calm air stays together in thin strings
PARTS = os.path.join(DIR, "parts") if os.environ.get("SPRAY_DIR") else os.path.join(C.ROOT, "out", "spray_parts")


@njit(parallel=True, fastmath=True, cache=True)
def _sizes(P, K, rho, gx, gy, gz, h, dt):
    nx, ny, nz = rho.shape
    for a in prange(len(P)):
        if K[a] != 0:
            continue
        x = (P[a, 0] - gx) / h - 0.5; y = (P[a, 1] - gy) / h - 0.5; z = (P[a, 2] - gz) / h - 0.5
        if 0.0 < x < nx - 1.0 and 0.0 < y < ny - 1.0 and 0.0 < z < nz - 1.0:
            m = P[a, A.MASS]; r = A.tri(rho, x, y, z) - 0.30 * m / (h * h * h)          # without its own share
            s = 0.55 * (m / max(r, 1e-5)) ** 0.33333
            s = min(max(s, 0.008, 0.010 + 0.10 * P[a, A.AGE]), 0.063)
        else:
            s = 0.063
        P[a, A.SIZE] += (s - P[a, A.SIZE]) * min(1.0, dt / 0.06)


def puff_size(P, K, o, cnt, solid, gx, gy, gz, h, dt):
    """Radius of a mist parent follows the distance to its neighbours, so the cloud stays closed while it thins out."""
    rho = np.zeros(solid.shape, np.float32)
    A.density(P, K, o, cnt, rho, gx, gy, gz, h)
    _sizes(P, K, rho, gx, gy, gz, h, dt)


def pack(eye, gaze, pw, vw, P, K, I, wid, rmax=70.0):
    """World positions and velocities to the stored arrays of one frame."""
    d = pw - eye; r = np.linalg.norm(d, axis=1); f = d @ gaze
    keep = ((f > -0.9) | (r < 1.3)) & (r < rmax) & (P[:, A.MASS] > 0)
    ids = (np.uint32(wid) << np.uint32(26)) | (I & np.uint32((1 << 26) - 1))
    # what the lens cannot see only throws and scatters light: one in three is enough, three times as heavy
    out_ = (f < 0.06 * r) | ((f < 0.17 * r) & (r > 0.9)); third = I % np.uint32(3) == 0
    keep &= ~out_ | third; P = P.copy(); P[out_, A.MASS] *= 3.0; keep &= ~(out_ & (K >= A.CRUMB) & (K < A.CHUNK))
    out = {}
    h = np.float16
    m = keep & (K == A.MIST)
    opt = np.sqrt(0.045 / np.clip(P[:, A.TAU], 0.015, 0.2)) if wid < 60 else np.ones(len(P))        # finer dust hides more per kilogram
    out.update(mp=d[m].astype(h), mv=vw[m].astype(h), ms=np.clip(P[m, A.SIZE] / 0.00025 + 0.5, 1, 255).astype(np.uint8), ma=np.clip(P[m, A.AGE] / 0.02, 0, 255).astype(np.uint8), mi=ids[m],
               mm=(P[m, A.MASS] * opt[m]).astype(np.float32))
    m = keep & (K == A.GRAIN)
    out.update(gp=d[m].astype(h), gv=vw[m].astype(h), gr=P[m, A.RAD].astype(h), ga=np.clip(P[m, A.AGE] / 0.02, 0, 255).astype(np.uint8), gi=ids[m], gm=P[m, A.MASS].astype(np.float32))
    m = keep & (K == A.CRUMB)
    out.update(cp=d[m].astype(h), cv=vw[m].astype(h), cr=P[m, A.RAD].astype(h), ci=ids[m])
    m = keep & (K == A.CHUNK)
    out.update(kp=pw[m].astype(np.float32), kv=vw[m].astype(h), kr=P[m, A.RAD].astype(h), ka=P[m, A.AUX].astype(np.float32), ki=ids[m])
    return out


def write_part(path, ride, frame, T, P, K, I, wid):
    t = frame / C.FPS
    H = ride.at(ride.head, t)
    o = pack(H[:3, 3], H[:3, 1], T.world(P[:, 0:3].astype(np.float64)), P[:, 3:6].astype(np.float64) @ T.R, P, K, I, wid)
    np.savez(path, **o)


ARR = dict(m="pvsai", g="pvrai", c="pvri", k="pvrai")


class Settle:
    """The simulation knows the smooth snow only. Pieces that lie on the snow or are about to land are moved onto the real
    ground of that moment: down into the track, up onto the thrown snow beside it."""
    def __init__(self):
        from film.ground import Ground
        self.g = Ground()

    def __call__(self, out, t):
        from film import surface
        p = out["kp"].astype(np.float64)
        if len(p) == 0:
            return
        z = np.asarray(surface.surf(p[:, 0], p[:, 1], self.g.pil), np.float64); near = p[:, 2] - z < 0.6
        if near.any():
            q = p[near]; h = self.g.heights(q[:, 0], q[:, 1], 0.03, t)[0][:, 2]; w = np.clip(1.25 - (q[:, 2] - z[near] - out["kr"][near]) / 0.35, 0, 1)
            q[:, 2] += w * (h - z[near]); p[near] = q; out["kp"] = p.astype(np.float32)


def merge(frames=range(1200)):
    """Join the windows of every frame into one file."""
    settle = Settle()
    root = PARTS; os.makedirs(DIR, exist_ok=True); names = sorted(os.listdir(root)); total = 0; peak = 0
    rig = np.load(os.path.join(C.ASSETS, "rig.npz")); head = rig["head"]
    have = {n: set(os.listdir(os.path.join(root, n))) for n in names}
    for f in frames:
        fn = "%04d.npz" % f; parts = [np.load(os.path.join(root, n, fn)) for n in names if fn in have[n]]
        eye = head[min(f * 8, len(head) - 1), :3, 3].astype(np.float64)
        out = dict(eye=eye)
        for c, keys in ARR.items():
            for k in keys:
                a = [p[c + k] for p in parts if len(p[c + k])]
                out[c + k] = np.concatenate(a) if a else empty(c + k)
            if c in "mg":
                # parents weigh differently: one mass per frame and the ratio in 255 steps, dithered with the id
                w = [np.broadcast_to(p[c + "m"], len(p[c + "p"])) for p in parts if len(p[c + "p"])]
                w = np.concatenate(w) if w else np.zeros(0, np.float32)
                m = float(w.max()) if len(w) else 0.0; d = (out[c + "i"].astype(np.uint64) * np.uint64(2654435761) % np.uint64(4096)).astype(np.float32) / 4096
                out[c + "m"] = np.float32(m); out[c + "w"] = np.clip(np.floor(w / max(m, 1e-12) * 255 + d), 0, 255).astype(np.uint8)
        settle(out, f / C.FPS)
        p = os.path.join(DIR, "f%04d.npz" % f)
        np.savez(p, **out); s = os.path.getsize(p); total += s; peak = max(peak, len(out["mp"]))
    print("merged %d frames, %.2f GB, up to %d mist parents in one frame" % (len(list(frames)), total / 1e9, peak), flush=True)


def empty(key):
    t = dict(p=np.float16, v=np.float16, s=np.uint8, a=np.uint8, i=np.uint32, r=np.float16)[key[1]]
    if key[0] == "k" and key[1] in "pa":
        t = np.float32
    return np.zeros((0, 3) if key[1] in "pv" else 0, t)


PICK = [None]          # (window, True) = load only the snow of that window, (window, False) = everything but it


def load(frame):
    p = os.path.join(DIR, "f%04d.npz" % int(frame))
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    if PICK[0] is not None:
        for c in ARR:
            k = ((d[c + "i"] >> np.uint32(26)) == PICK[0][0]) == PICK[0][1]
            d.update({q: v[k] for q, v in d.items() if q[0] == c and np.ndim(v)})
    return d
