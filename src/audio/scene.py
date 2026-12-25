"""Everything the sound needs to know about the run, read from assets/ and resampled to the control rate (1 kHz).
No times are written down here: they come from telemetry.npz, rig.npz, events.json and forest.npz."""
import json
import os
import numpy as np
from scipy.ndimage import gaussian_filter1d
from audio import dsp as D

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ASSETS = os.path.join(ROOT, "assets")
CR = D.CR


def sm(a, s):
    return gaussian_filter1d(a, s * CR, axis=0, mode="nearest")


def nrm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


class Scene:
    def __init__(self):
        te = np.load(os.path.join(ASSETS, "telemetry.npz")); rig = np.load(os.path.join(ASSETS, "rig.npz"))
        self.ev = json.load(open(os.path.join(ASSETS, "events.json"), encoding="utf-8"))
        t0 = np.asarray(te["t"], np.float64)
        self.dur = float(np.round(t0[-1])); self.n = int(self.dur * D.SR); self.m = int(self.dur * CR) + 1
        self.t = t = np.arange(self.m) / CR

        def up(a):
            a = np.asarray(a, np.float64); s = a.shape
            a = a.reshape(len(t0), -1)
            return np.stack([np.interp(t, t0, a[:, j]) for j in range(a.shape[1])], 1).reshape((len(t),) + s[1:])
        self.up = up
        g = {k: up(te[k]) for k in ("speed", "load", "depth", "air", "a_lat", "slash", "slope_deg", "vel", "feet", "com", "lean")}
        self.__dict__.update(g)
        self.landings = [(float(a), float(b)) for a, b in te["landings"]]; self.takeoffs = [float(a) for a in te["takeoffs"]]
        self.plants = [(float(a), int(b)) for a, b in te["plants"]]; self.turns = [(float(a), float(b)) for a, b in te["edge_changes"]]
        self.t_slash = float(te["t_slash"]); self.breath_hz = float(te["breath_hz"]); self.pillow = te["pillow"]
        H = up(rig["head"]); self.E = sm(H[:, :3, 3], 0.004); self.R = H[:, :3, :3]
        self.gaze_yaw = np.unwrap(np.arctan2(H[:, 0, 1], H[:, 1, 1]))
        self.rig = {k: up(rig[k]) for k in ("ski_L", "ski_R", "hand_L", "hand_R", "torso", "pelvis", "elbow_L", "elbow_R", "hip_L", "hip_R", "ankle_L", "ankle_R", "flex", "leg")}
        self.d = lambda a, s=0.012: np.gradient(sm(a, s), 1 / CR, axis=0)
        self.Vh = self.d(self.E, 0.02)
        w = np.stack([np.gradient(sm(self.R[:, :, j], 0.012), 1 / CR, axis=0) for j in range(3)], 2); self.toss = np.degrees(np.linalg.norm(w, axis=(1, 2)) / np.sqrt(2))       # how fast the head turns, whichever way (degrees/s)
        self.contact = 1.0 - sm(self.air, 0.004)

        # --- skis against snow
        vf = self.d(self.feet, 0.02); vf[:, 2] = 0
        ax = nrm(0.5 * (self.rig["ski_L"][:, :3, 1] + self.rig["ski_R"][:, :3, 1])); rt = nrm(np.cross(ax, [0, 0, 1.0]))
        still = self.speed < 0.02
        self.v = np.where(still, 0, self.speed) * self.contact
        self.v_long = np.abs(np.sum(vf * ax, 1)) * self.contact; self.v_lat = np.abs(np.sum(vf * rt, 1)) * self.contact
        self.press = np.clip(sm(self.load, 0.012), 0, 4) * self.contact
        self.way = np.concatenate([[0], np.cumsum(self.speed[:-1]) / CR])             # metres travelled, counted back from the stop: the snow
        self.way += D.KEPT.get("way", self.way[-1]) - self.way[-1]                     # of the run stays where it is, wherever he starts
        self.immersion = np.clip(self.depth, 0, 0.6) * self.contact
        self.turn = np.clip(sm(self.a_lat, 0.05) / 8.0, -1, 1)                         # +1 = turning right, snow flies left
        dv = -np.gradient(sm(self.speed, 0.03), 1 / CR)
        self.brake = np.clip(dv, 0, 12) * self.contact * (t > self.t_slash)
        z = np.zeros(len(t0)); self.check = np.abs(up(te["brake"] if "brake" in te.files else z)); self.caught = up(te["caught"] if "caught" in te.files else z)      # brakes between the trees, a ski that is caught (m/s2)
        moving = np.flatnonzero((self.speed > 0.05) & (t > self.t_slash)); self.t_stop = float(t[moving[-1]]) if len(moving) else self.t_slash + 1.8
        self.t_ride = self.landings[0][0]                                             # first contact with the powder
        # how fast the skis scrape over the snow, and how hard each landing is (speed square to the slope against that of the landing its sound was made for)
        p = [self.rig["ski_" + e][:, :3, 3] + q * self.rig["ski_" + e][:, :3, 1] for e in "LR" for q in (0.62, -0.50)]
        self.rub = np.mean([np.linalg.norm(self.d(a, 0.02), axis=1) for a in p], axis=0)   # speed of the skis over the snow, turning on the spot included
        self.t_go = self.t_push = float(te["t_push"]); self.blow = []                                 # he lets go
        for (a, _), made_for in zip(self.landings, (3.218, 4.676)):
            fall = self.vel[self.at(a - 0.006)]; tilt = np.radians(np.median(self.slope_deg[self.at(a):self.at(a + 0.3)]))
            self.blow.append(float(-fall[2] * np.cos(tilt) - np.hypot(fall[0], fall[1]) * np.sin(tilt)) / made_for)
        # the moments that knock him: (when, how hard); a skid counts by the speed it takes, the ski that is caught always
        self.knocks = []
        for a, most in ((self.check, 4.0), (self.caught, 1.0)):
            on = np.flatnonzero((a[1:] > 0.25) & (a[:-1] <= 0.25))
            for i in on:
                k = i + int(np.argmax(a[i:i + 700]))
                if a[k] > most:
                    self.knocks.append((float(self.t[i] + 0.06), float(np.sum(a[i:i + 700]) / CR), a is self.caught))
        self.knocks.sort()
        D.RUN, D.FILM = self.at(self.turns[0][0] + 0.2), self.m
        # first and last moment of the ride through the forest: how closed the space is
        f = os.path.join(ASSETS, "forest.npz"); y = self.E[:, 1]
        if os.path.exists(f):
            z = np.load(f); k = np.hypot(z["x"] - np.interp(z["y"], self.com[:, 1], self.com[:, 0]), 0) < 60
            k &= (z["y"] > -5) & (z["y"] < y.max() + 60)
            self.trees = np.stack([z["x"], z["y"], z["z"], z["height"], z["radius"]], 1)[k].astype(np.float64)
        else:
            self.trees = self._placeholder()
        T = self.trees; T = T[T[:, 3] > 3.0]
        den = np.zeros(self.m)
        for i in range(0, self.m, 50):          # trees within 14 m, weighted by size and nearness
            r = np.hypot(T[:, 0] - self.E[i, 0], T[:, 1] - self.E[i, 1]); w = np.clip(1 - r / 14.0, 0, 1)
            den[i:i + 50] = np.sum(w * T[:, 4])
        self.closed = sm(np.clip(den / 6.0, 0, 1.3), 0.35)                              # 0 = open face, ~1 = dense forest

    def _placeholder(self):
        g = D.rng("placeholder trees"); y = g.uniform(100, 300, 1500); x = np.interp(y, self.com[:, 1], self.com[:, 0]) + g.uniform(-45, 45, 1500)
        d = np.min(np.hypot(x[:, None] - self.E[None, ::40, 0], y[:, None] - self.E[None, ::40, 1]), 1)
        k = d > 1.7; x, y = x[k], y[k]
        z = np.interp(y, self.feet[:, 1], self.feet[:, 2]); h = g.uniform(4, 20, len(x))
        return np.stack([x, y, z, h, 0.35 + 0.06 * h], 1)

    def rel(self, P, i=None):
        """World points (n, 3) or (3,) -> vectors in the head frame (right, front, up) at every control step."""
        E, R = (self.E, self.R) if i is None else (self.E[i], self.R[i])
        return np.einsum("nji,nj->ni", R, np.asarray(P) - E)

    def at(self, t):
        return min(int(round(t * CR)), self.m - 1)

    def ctl(self, a, rate=None):
        return np.asarray(a)

    def pulse(self, t0, rise, fall, shape=1.0):
        """Envelope: smooth rise ending at t0 + rise, then exponential decay with time constant fall."""
        u = (self.t - t0)
        return np.where(u < 0, 0, np.where(u < rise, np.sin(0.5 * np.pi * np.clip(u / rise, 0, 1)) ** 2, np.exp(-np.clip(u - rise, 0, None) / fall)))
