"""Space: the skier's own sound thrown back by every tree he passes, the damped forest around him, a breath of air in the
needles, and after the stop snow sliding off a branch."""
import math
import numpy as np
from numba import njit
from audio import dsp as D
from audio.snow import cloud


# --- trees going by ------------------------------------------------------------------------------------------------------
@njit(fastmath=True, cache=True)
def _reflect(lo, hi, dl, dr, g, sl, sr, k0, step, L, R):
    """One scatterer: the source signal delayed by the way out and back (a curve per ear), split in lows (heard by both ears)
    and highs (shadowed by the head)."""
    n = len(lo); m = len(g) - 1
    for k in range(m):
        if g[k] == 0.0 and g[k + 1] == 0.0:
            continue
        for i in range(step):
            u = i / step; j = (k0 + k) * step + i
            if j >= n:
                return
            a = g[k] + (g[k + 1] - g[k]) * u
            for e in range(2):
                d = dl if e == 0 else dr; s = sl if e == 0 else sr
                p = j - (d[k] + (d[k + 1] - d[k]) * u)
                q = int(math.floor(p)); f = p - q
                if q < 0 or q + 1 >= n:
                    continue
                h = s[k] + (s[k + 1] - s[k]) * u
                v = a * ((lo[q] + (lo[q + 1] - lo[q]) * f) + h * (hi[q] + (hi[q + 1] - hi[q]) * f))
                if e == 0:
                    L[j] += v
                else:
                    R[j] += v


def passing(s, src):
    """Every tree near the line returns the hiss of the skis and the rush of air from its own direction, with its own changing delay:
    that moving comb is what a whoosh is. Each tree is a handful of scatterers (trunk, loaded branches)."""
    lo = D.filt(src, ("lp", 750, 0.6)); hi = D.filt(src - lo, ("lp", 5200, 0.6))
    L = np.zeros(s.n); R = np.zeros(s.n); foot = s.feet + np.array([0, 0, 0.3]); late = D.rng("scatter"); early = D.rng("scatter start")
    T = s.trees; near = []
    for x, y, z, h, r in T:
        d = np.hypot(s.E[::20, 0] - x, s.E[::20, 1] - y); k = int(np.argmin(d)) * 20
        if d.min() < 11.0 and h > 1.2 and s.speed[k] > 1.0:
            near.append((s.t[k], x, y, z, h, r, float(d.min())))
    for tc, x, y, z, h, r, dm in near:
        a, b = s.at(tc - 1.6), s.at(tc + 1.6); g = late if tc > s.turns[0][0] else early
        for j in range(11):                             # many small ones: a crown blurs what it returns, a single echo would ring
            top = min(h * 0.8, 3.2); az = g.uniform(0, 2 * np.pi); rr = r * math.sqrt(g.uniform(0.02, 0.8)); zz = z + g.uniform(0.25, 1.0) * top
            P = np.array([x + rr * math.cos(az), y + rr * math.sin(az), zz])
            i = slice(a, b); p = s.rel(P, i); r2 = np.linalg.norm(p, axis=1); r1 = np.linalg.norm(P - foot[i], axis=1)
            dl, dr, lat = D.ears(p); path = (r1 + r2) / D.C_AIR
            size = 0.37 * math.sqrt(r * min(top, 3.0)) * g.uniform(0.5, 1.4) * g.choice([-1, 1])
            amp = size / (np.hypot(r1, 1.1) * np.hypot(r2, 1.1)) * np.sin(np.pi * np.arange(b - a) / (b - a)) ** 0.7
            _reflect(lo, hi, (path + dl) * D.SR, (path + dr) * D.SR, amp, D.shadow(3000.0, lat, -1), D.shadow(3000.0, lat, 1), a, D.STEP, L, R)
    s.passes = near
    return np.stack([L, R]).astype(np.float32)


def whoosh(s, bank):
    """What the comb alone does not give: the air dragged through the branches as a crown goes by within arm's reach."""
    f = bank.fc[:, None]; gl = np.zeros((bank.nb, s.m)); gr = np.zeros((bank.nb, s.m))
    for tc, x, y, z, h, r, dm in s.passes:
        if h < 2.0 or dm > 6.5:
            continue
        p = s.rel(np.array([x, y, z + min(0.45 * h, 1.7)])); d = np.linalg.norm(p, axis=1)
        gap = np.maximum(d - 0.7 * r, 0.45); e = np.clip(1.6 / gap, 0, 2.2) ** 2
        e = e * np.clip(s.speed / 10.0, 0, 1.6) ** 1.6 * min(h / 8.0, 1.15)
        ap = D.smooth(0.0, 1.0, 1.4 - 0.25 * d); e = e * ap
        pk = 520.0 + 900.0 * np.clip(e / 2.0, 0, 1)
        S = -2.6 * np.abs(np.log2(f / pk)) ** 1.5
        _, _, lat = D.ears(p); a, b = D.shadow_bands(bank, lat)
        G = (D.lin(-43.5 + S) * np.sqrt(e)) ** 2
        gl += G * a * a; gr += G * b * b
    tx = D.fluct("whoosh", 3.0, 40.0, 0.9, s.m, rows=bank.nb, corr=0.92); w = np.exp(0.32 * tx - 0.10)
    return D.render(bank, s.n, np.sqrt(gl) * w, np.sqrt(gr) * w, "whoosh", 0.3)


# --- the room ------------------------------------------------------------------------------------------------------------------
def impulse(name, dens, rmin, rmax, rt_low, rt_high, tail=0.9, hf=2600.0):
    """Impulse response of a snowy forest: single echoes from trunks scattered around the listener that merge into a short, dark,
    diffuse tail. Snow underfoot swallows the highs."""
    g = D.rng(name); n = int(tail * D.SR); k = g.poisson(dens * np.pi * (rmax ** 2 - rmin ** 2))
    r = np.sqrt(g.uniform(rmin ** 2, rmax ** 2, k)); az = g.uniform(0, 2 * np.pi, k); t = 2 * r / D.C_AIR
    a = g.normal(0, 1, k) / r ** 1.5; keep = t < tail - 0.02; r, az, t, a = r[keep], az[keep], t[keep], a[keep]
    d = np.stack([np.sin(az), np.cos(az), np.zeros(len(r))], 1); fc = hf * np.exp(g.normal(0, 0.4, len(r))) / (1 + r / 45.0)
    h = np.zeros((2, n), np.float32); dl, dr, lat = D.ears(d)
    # early part: every trunk a short, dull click
    out = D.grains(n, t, a, np.clip(fc * 0.55, 200, 6000), 0.00035 * 2600.0 / fc, d, att=0.00004, name=name + "/e")
    h += out / (np.sqrt((out ** 2).sum()) + 1e-12)
    b = D.Bank(n); tt = np.arange(int(tail * D.CR) + 1) / D.CR
    rt = np.interp(np.log(b.fc), np.log([80, 400, 1500, 5000, 12000]), [rt_low * 0.8, rt_low, 0.5 * (rt_low + rt_high), rt_high, rt_high * 0.6])
    lv = np.interp(np.log(b.fc), np.log([60, 250, 1000, 3000, 8000, 16000]), [-12, -3, 0, -5, -14, -26])
    G = np.stack([10 ** (lv[i] / 20) * 10 ** (-3 * tt / rt[i]) * np.clip(tt / 0.035, 0, 1) for i in range(b.nb)])
    w = D.render(b, n, G, G, name + "/t", np.interp(np.log(b.fc), np.log([80, 400, 1500]), [0.9, 0.35, 0.05]))
    h += 0.62 * w / (np.sqrt((w ** 2).sum()) + 1e-12)
    h[:, -480:] *= np.linspace(1, 0, 480, dtype=np.float32)
    return h / np.sqrt((h ** 2).sum() / 2)


def room(s, dry):
    """Own sound returned by the forest: nothing on the open face, close and dry between the trees, wide around the clearing."""
    m = dry.mean(0); near = np.clip(s.closed, 0, 1.2); edge = D.smooth(s.t_slash - 1.0, s.t_slash + 1.0, s.t) * 0.8
    a = D.conv(m * D.upsample(near, s.n), impulse("ir/forest", 0.055, 2.0, 60.0, 0.42, 0.20))
    b = D.conv(m * D.upsample(edge, s.n), impulse("ir/clearing", 0.02, 11.0, 90.0, 0.85, 0.30, tail=1.5, hf=2000.0))
    return 0.105 * a + 0.075 * b


def needles(s, bank):
    """Light air in snow-loaded needles: a soft, high sigh that comes and goes, different on each side."""
    on = D.smooth(s.t_stop - 1.2, s.t_stop + 1.6, s.t); f = bank.fc[:, None]; g = []
    for e in "lr":
        a = D.fluct("needles/" + e, 0.08, 0.9, 1.2, s.m)[0]; w = D.fluct("needles/f" + e, 0.5, 9.0, 1.1, s.m, rows=bank.nb, corr=0.9)
        pk = 950.0 * np.exp(0.30 * a)
        S = -2.4 * np.abs(np.log2(f / pk)) ** 1.5
        g.append(D.lin(-58.5 + 3.8 * a + S) * np.exp(0.20 * w - 0.04) * on)
    return D.render(bank, s.n, g[0], g[1], "needles", 0.12)


def slide(s, bank, t0, pos):
    """Snow letting go of a branch: a sigh of sliding powder, a soft, dull thud half a second later, fine snow sifting down after it."""
    i = s.at(t0); p = s.rel(np.asarray(pos)[None], slice(i, i + 1))[0]; r = max(np.linalg.norm(p), 1.0); d = p / r
    dirs = lambda t, i, g: d + g.normal(0, 0.10, (len(t), 3))
    u = s.t - t0; e = lambda a, b, c, q: D.smooth(a, b, u) * np.exp(-np.clip(u - b, 0, None) / c) * q
    lvl = 20 * np.log10(np.maximum(e(0.0, 0.34, 0.11, 1.0) + e(0.44, 0.50, 0.22, 0.75) + 0.16 * e(0.6, 1.0, 0.55, 1.0), 1e-5)); k = 20 * np.log10(12.0 / r)
    f = bank.fc[:, None]; pk = 2100.0 * (1 - 0.45 * D.smooth(0.3, 0.6, u)); S = -2.2 * np.abs(np.log2(f / pk)) ** 1.5
    _, _, lat = D.ears(d[None]); a, b = D.shadow_bands(bank, np.full(s.m, lat[0])); tx = D.fluct("slide", 3, 60, 0.7, s.m, rows=bank.nb, corr=0.93)
    G = D.lin(-49.0 + k + lvl + S) * np.exp(0.4 * tx - 0.16) * (lvl > -80)
    out = D.render(bank, s.n, G * a, G * b, "slide", 0.75)
    out += cloud(s, "slide/g", -43.0 + k + lvl, 900 * D.lin(lvl) + 5, 1300.0, 0.6, 1.2, dirs, alpha=2.3, top=5)
    m = 9; g = D.rng("slide/thud"); tt = t0 + 0.49 + np.abs(g.normal(0, 0.055, m)); tt[0] = t0 + 0.485
    out += D.grains(s.n, tt, D.lin(-30.0 + k) * np.r_[1.0, g.uniform(0.15, 0.5, m - 1)], np.r_[92.0, g.uniform(80, 210, m - 1)], np.r_[0.030, g.uniform(0.010, 0.024, m - 1)], np.tile(d, (m, 1)), att=0.004, name="slide/t")
    dry = out.mean(0)
    return out + 0.22 * D.conv(dry, impulse("ir/far/slide", 0.03, 5.0, 80.0, 0.8, 0.3, tail=1.3, hf=2600.0))


def layers(s, bank, own):
    """own: the skier's dry sound (skis, spray, air) that the forest throws back."""
    mono = own.mean(0)
    out = dict(passing=passing(s, mono), whoosh=whoosh(s, bank), room=room(s, own), needles=needles(s, bank))
    return out


def far(s, bank):
    out = {}
    for b in s.ev.get("branch_dumps", []):
        if b["t"] > s.t_stop:                       # the one seen while standing still, uphill
            i = s.at(b["t"] + 0.2)
            if "x" in b:
                pos = np.array([b["x"], b["y"], b.get("z", s.E[i, 2] + 2.0)])
            else:
                h = s.R[i][:, 1] * [1, 1, 0]; h = h / np.linalg.norm(h); pos = s.E[i] + 12.0 * h + np.array([0, 0, 3.0])
            out["slide"] = out.get("slide", 0) + slide(s, bank, float(b["t"]), pos)
    return out
