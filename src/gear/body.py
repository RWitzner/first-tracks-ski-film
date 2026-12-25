"""Moving frames of the body from assets/rig.npz (numpy only; used by the bake and in Blender).
A frame is (n, 3, 4): columns X, Y, Z, origin."""
import os
import numpy as np
from shared import config as C

HZ = 240


def nrm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


class Rig:
    def __init__(self, path=None):
        z = np.load(path or os.path.join(C.ASSETS, "rig.npz"))
        self.d = {k: z[k].astype(np.float64) for k in z.files}
        self.n = len(self.d["t"])

    def at(self, key, t):
        """Catmull-Rom interpolation of a track at times t (seconds)."""
        a = self.d[key]
        u = np.clip(np.asarray(t, float) * HZ, 0, self.n - 1.0001)
        i = u.astype(int); f = (u - i).reshape((-1,) + (1,) * (a.ndim - 1))
        g = lambda k: a[np.clip(i + k, 0, self.n - 1)]
        p, q, r, s = g(-1), g(0), g(1), g(2)
        return q + 0.5 * f * (r - p + f * (2 * p - 5 * q + 4 * r - s + f * (3 * (q - r) + s - p)))

    def mat(self, key, t):
        M = self.at(key, t)
        y = nrm(M[:, :3, 1]); z = nrm(M[:, :3, 2] - (M[:, :3, 2] * y).sum(1, keepdims=True) * y)
        return pack(np.cross(y, z), y, z, M[:, :3, 3])

    # --- derived frames ---
    def forearm(self, s, t):
        """Origin at the wrist, Y = elbow -> wrist, X = towards +X of the hand (square to Y)."""
        e, w, h = self.at("elbow_" + s, t), self.at("wrist_" + s, t), self.mat("hand_" + s, t)
        y = nrm(w - e); x = h[:, :, 0]; x = nrm(x - (x * y).sum(1, keepdims=True) * y)
        return pack(x, y, np.cross(x, y), w)

    def shin(self, s, t):
        """Origin at the knee, Z = ankle -> knee, X = right."""
        k, a, m = self.at("knee_" + s, t), self.at("ankle_" + s, t), self.mat("ski_" + s, t)
        z = nrm(k - a); x = m[:, :, 0]; x = nrm(x - (x * z).sum(1, keepdims=True) * z)
        return pack(x, np.cross(z, x), z, k)

    def frame(self, name, t):
        if name.startswith("forearm_"):
            return self.forearm(name[-1], t)
        if name.startswith("shin_"):
            return self.shin(name[-1], t)
        return self.mat(name, t)


def pack(x, y, z, o):
    return np.stack([x, y, z, o], -1)


def to_local(F, P):
    """World points (..., 3) into frames F (n, 3, 4); P is (n, m, 3)."""
    return np.einsum("nji,nmj->nmi", F[:, :, :3], P - F[:, None, :, 3])


def to_world(F, P):
    return np.einsum("nij,nmj->nmi", F[:, :, :3], P) + F[:, None, :, 3]


def quats(F):
    """Unit quaternions (w, x, y, z), sign-continuous, for frames (n, 3, 4)."""
    R = F[:, :, :3]
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    q = np.empty((len(R), 4))
    c = np.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], 1)
    k = c.argmax(1); s = np.sqrt(np.maximum(c[np.arange(len(R)), k], 1e-12)) * 2
    a = np.stack([0.25 * s, (R[:, 2, 1] - R[:, 1, 2]) / s, (R[:, 0, 2] - R[:, 2, 0]) / s, (R[:, 1, 0] - R[:, 0, 1]) / s], 1)
    b = np.stack([(R[:, 2, 1] - R[:, 1, 2]) / s, 0.25 * s, (R[:, 0, 1] + R[:, 1, 0]) / s, (R[:, 0, 2] + R[:, 2, 0]) / s], 1)
    d = np.stack([(R[:, 0, 2] - R[:, 2, 0]) / s, (R[:, 0, 1] + R[:, 1, 0]) / s, 0.25 * s, (R[:, 1, 2] + R[:, 2, 1]) / s], 1)
    e = np.stack([(R[:, 1, 0] - R[:, 0, 1]) / s, (R[:, 0, 2] + R[:, 2, 0]) / s, (R[:, 1, 2] + R[:, 2, 1]) / s, 0.25 * s], 1)
    for j, v in enumerate((a, b, d, e)):
        q[k == j] = v[k == j]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    flip = np.cumprod(np.concatenate([[1.0], np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0)]))
    return q * flip[:, None]
