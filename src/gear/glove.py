"""Freeride glove closed round a ski pole grip: a hand skeleton (finger chains wrapped round the grip), dressed in
panels, seams, a knuckle guard, a cinch strap and a cuff, as one signed distance field, then meshed.

Right hand, millimetres, in the rig's hand frame: X = back of the hand, Y = knuckles, Z = up the pole (thumb side).
The grip runs through the origin along Z, the wrist sits at about (0, -85, 0). Mirror in X for the left hand.
"""
import math
import numpy as np
from numba import njit, prange
from shared import noise as N
from gear.fist import GRIP_R, SEG, META, TH          # the hand skeleton
from gear.geo import smin, smax, sstep, ellipsoid, nets, grad, nrm, Mesh

_F = dict(fastmath=True, cache=True)
TIP = float(TH[-1, 8] + TH[-1, 9])                  # length of the thumb chain


@njit(inline="always", **_F)
def _limb(px, py, pz, S, e, last):
    """Slightly squared-off capsule. Returns d, s along the limb, dorsal (away from the grip) and side offsets in radii, radius."""
    ax, ay, az = S[0], S[1], S[2]
    ux, uy, uz = S[3] - ax, S[4] - ay, S[5] - az
    L = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux /= L; uy /= L; uz /= L
    qx, qy, qz = px - ax, py - ay, pz - az
    t0 = qx * ux + qy * uy + qz * uz
    t = 0.0 if t0 < 0.0 else (L if t0 > L else t0)
    dx, dy, dz = qx - t * ux, qy - t * uy, qz - t * uz
    vt = dx * ux + dy * uy + dz * uz
    # side direction: z made square to the axis; dorsal: the remaining one, signed away from the grip
    m = math.sqrt(1.0 - uz * uz)
    bx, by, bz = -uz * ux / m, -uz * uy / m, (1.0 - uz * uz) / m
    vb = dx * bx + dy * by + dz * bz
    ox, oy, oz = dx - vt * ux - vb * bx, dy - vt * uy - vb * by, dz - vt * uz - vb * bz
    vn = math.sqrt(ox * ox + oy * oy + oz * oz)
    if ox * (ax + t * ux) + oy * (ay + t * uy) < 0.0:
        vn = -vn
    c = (abs(vn) ** e + abs(vb) ** e + 1e-9) ** (1.0 / e)
    r = S[6] + (S[7] - S[6]) * t / L
    return math.sqrt(c * c + vt * vt) - r, S[8] + (t0 if (last and t0 > L) else t), vn / r, vb / r, r


@njit(**_F)
def _core(px, py, pz, SEG, META, TH, o):
    """The dressed hand without fine detail; o collects distances and coordinates of the parts:
    0 palm 1 fingers 2 thumb | 3 finger id 4 s 5 dorsal 6 side | 7 hand s 8 dorsal | 9 thumb s 10 dorsal 11 side | 12 web 13 wrist."""
    dp = 1e9; best = 1e9; pn = 0.0; sa = 0.0; sw = 0.0
    for m in range(4):
        d, si, a, b, r = _limb(px, py, pz, META[m], 2.3, True)
        if d < best:
            best = d; pn = a
        dp = smin(dp, d, 11.0) if m else d
        g = math.exp(-((pz - (META[m, 5] + 0.25 * (META[m, 2] - META[m, 5]) * sstep(0.0, -60.0, si))) / 13.0) ** 2) + 1e-6
        d1, s1, a, b, r = _limb(px, py, pz, SEG[m * 3], 2.2, False)
        t = sstep(-9.0, 9.0, d - d1)
        sa += g * (si * (1.0 - t) + s1 * t); sw += g
    o[7] = sa / sw; o[8] = pn
    dp = smin(dp, ellipsoid(px, py, pz, -4.0, -47.0, 20.0, 17.5, 27.0, 19.5), 11.0)       # ball of the thumb
    dp = smin(dp, ellipsoid(px, py, pz, -1.0, -47.0, -28.0, 16.5, 29.0, 17.0), 11.0)      # heel of the hand
    # wrist and cuff
    y = py
    wx = 27.0 + 5.5 * sstep(-88.0, -112.0, y) + 3.0 * sstep(-112.0, -140.0, y) + 2.5 * sstep(-80.0, -62.0, y)
    wz = 31.5 + 6.0 * sstep(-88.0, -112.0, y) + 3.0 * sstep(-112.0, -140.0, y) + 3.0 * sstep(-80.0, -60.0, y)
    q = math.sqrt((px / wx) ** 2 + (pz / wz) ** 2) + 1e-9
    dw = (q - 1.0) * math.sqrt(px * px + pz * pz + 1e-9) / q
    dw = smax(dw, y + 60.0, 6.0)
    o[13] = sstep(-4.0, 4.0, dp - dw)
    dp = smin(dp, dw, 16.0)
    # fingers: creased against each other, melted into the palm
    df = 1e9
    for f in range(4):
        d1 = 1e9; b1 = 1e9; s1 = 0.0; a1 = 0.0; c1 = 0.0
        for j in range(3):
            e, si, a, b, r = _limb(px, py, pz, SEG[f * 3 + j], 2.2, j == 2)
            if e < b1:
                b1 = e; s1 = si; a1 = a; c1 = b
            d1 = smin(d1, e, 6.0) if j else e
        if d1 < df:
            o[3] = f; o[4] = s1; o[5] = a1; o[6] = c1
        df = smin(df, d1, 0.8) if f else d1
    # thumb
    dt = 1e9; b1 = 1e9
    for j in range(3):
        e, si, a, b, r = _limb(px, py, pz, TH[j], 2.1, j == 2)
        if e < b1:
            b1 = e; o[9] = si; o[10] = a; o[11] = b
        dt = smin(dt, e, 6.0) if j else e
    o[0] = dp; o[1] = df; o[2] = dt
    d = smin(dp, df, 6.0)
    k = 1.0 + 15.0 * (1.0 - sstep(30.0, 60.0, o[9]))
    h = k - abs(d - dt)
    o[12] = h / k if h > 0 else 0.0
    return smin(d, dt, k)


@njit(inline="always", **_F)
def _groove(x, w, h):
    """A sewn seam: a narrow valley with the material puffing up beside it."""
    a = abs(x) / w
    if a > 5.0:
        return 0.0
    return -h * math.exp(-a * a * 2.2) + 0.42 * h * math.exp(-(a - 2.3) ** 2 * 0.9)


@njit(inline="always", **_F)
def _patch(px, py, pz):
    """Signed distance (mm, + = inside) to the edge of the leather patch sewn over the web between thumb and hand."""
    x, y = px + 1.0, py + 27.0
    c, s = 0.86, 0.51
    u, v = c * x + s * y, -s * x + c * y
    r = math.sqrt((u / 27.0) ** 2 + (v / 24.0) ** 2) + 1e-6
    return min((1.0 - r) * 25.0, pz - 9.0)


@njit(inline="always", **_F)
def _strap_y(th):
    return -77.0 + 1.2 * math.sin(th + 0.7)


@njit(**_F)
def _detail(px, py, pz, o):
    """Height (mm, outwards) of everything sewn, padded, creased. Parts blend by weight, so nothing steps."""
    dp, df, dt = o[0], o[1], o[2]
    wt = sstep(-3.0, 3.0, min(dp, df) - dt)
    wf = (1.0 - wt) * sstep(-3.0, 3.0, dp - df)
    wp = 1.0 - wt - wf
    h = 0.85 * N.n3(px / 25.0, py / 25.0, pz / 25.0, 41) + 0.36 * N.n3(px / 9.5, py / 9.5, pz / 9.5, 42)
    # soft worn-leather creases everywhere, sharper in the valleys
    q = N.n3(px / 13.0 + 3.1, py / 13.0, pz / 13.0, 48)
    h -= 0.55 * math.exp(-(q / 0.10) ** 2) * (0.35 + 0.65 * wt)
    if wf > 0.0:
        s, vn, vb = o[4], o[5], o[6]
        up = sstep(-0.35, -0.05, vn)
        g = up * (_groove((vb - 0.64) * 12.5, 1.1, 0.9) + _groove((vb + 0.64) * 12.5, 1.1, 0.9))
        for sj in (44.0, 71.0):
            e = math.exp(-((s - sj) / 9.0) ** 2)
            g += 0.8 * e * sstep(-0.2, 0.7, vn)
            q = (s - sj) / 4.2 + 1.5 * N.n3(px / 9.0, py / 9.0, pz / 9.0, 43)
            g += 0.55 * math.exp(-((s - sj) / 14.0) ** 2) * math.sin(q * 3.1) * sstep(0.85, 0.1, vn)
        g += _groove(s - 77.0 + 5.0 * vb * vb, 1.0, 0.6)
        h += wf * g
    if wt > 0.0:
        s, vn, vb = o[9], o[10], o[11]
        g = 0.0
        for sj, wd, am in ((46.5, 13.0, 0.95), (81.5, 10.0, 0.75)):
            q = (s - sj) / 5.0 + 1.5 * N.n3(px / 12.0, py / 12.0, pz / 12.0, 44)
            g += am * math.exp(-((s - sj) / wd) ** 2) * math.sin(q * 3.0) * sstep(1.0, -0.2, vn)
            g += 0.7 * math.exp(-((s - sj - 2.0) / 9.0) ** 2) * sstep(0.2, 0.9, vn)
        # seam over the back of the thumb and round its tip
        g += sstep(40.0, 48.0, s) * sstep(0.1, 0.35, vn) * _groove((vb - 0.42) * 13.5, 1.1, 1.0)
        g += _groove(s - TIP + 9.0 - 4.0 * vb * vb, 1.0, 0.6) * sstep(0.0, 0.4, vn)
        h += wt * g
    # web between thumb and hand: folds running back from the grip, under a sewn-on patch
    if pz > 8.0:
        rho = math.sqrt(px * px + py * py)
        ph = math.atan2(px, -py)
        q = ph * 5.2 + 0.9 * N.n3(px / 19.0, py / 19.0, pz / 19.0, 45)
        h += o[12] * 0.95 * math.sin(q * 2.0) * sstep(17.0, 30.0, rho) * sstep(-66.0, -52.0, py)
        e = _patch(px, py, pz)
        h += (sstep(-0.6, 0.6, e) * 0.9 + _groove(e - 2.4, 0.8, 0.45)) * sstep(8.0, 14.0, pz)
    hs, pn = o[7], o[8]
    if wp + wf > 0.0 and o[13] < 1.0:
        w = (wp + wf) * (1.0 - o[13])
        # knuckle guard: a padded strip over the four knuckles, quilted
        kx = sstep(-18.5, -16.0, hs) * sstep(16.0, 13.5, hs) * sstep(-0.15, 0.25, pn if wp > wf else o[5])
        kx *= sstep(42.5, 40.0, pz) * sstep(-61.0, -58.5, pz) * w
        if kx > 0.0:
            q = math.sin((hs + 1.0) * math.pi / 8.6)
            h = h * (1.0 - 0.6 * kx) + kx * (2.7 - 1.7 * math.exp(-(q * q) * 7.0))
        # panel seams and cross folds on the back of the hand
        b = sstep(0.0, 0.5, pn) * w * sstep(-12.0, -20.0, hs)
        if b > 0.0:
            h += b * _groove(hs + 36.0 + 0.008 * (pz + 6.0) ** 2, 1.0, 0.8)
            q = (hs + 50.0) / 6.5 + 1.6 * N.n3(px / 19.0, py / 19.0, pz / 19.0, 46)
            h += b * 0.75 * math.sin(q * 2.2) * sstep(-36.0, -50.0, hs)
    if py < -50.0:
        th = math.atan2(pz, px)
        # elastic gathers on both sides of the cinch strap
        g = sstep(-54.0, -63.0, py) * sstep(-114.0, -100.0, py)
        h += g * 0.75 * math.sin(th * 26.0 + 2.4 * N.n3(px / 15.0, py / 10.0, pz / 15.0, 47)) * (0.6 + 0.5 * N.n3(px / 21.0, py / 21.0, pz / 21.0, 49))
        # the strap itself: 22 mm webbing with a rubber tab folded back on the back of the hand
        e = 11.0 - abs(py - _strap_y(th))
        if e > -1.5:
            q = sstep(-0.8, 0.8, e)
            h = h * (1.0 - 0.8 * q) + q * 2.6
            tab = sstep(-0.95, -0.90, th) * sstep(0.62, 0.57, th)
            h += tab * q * (1.9 + 0.35 * math.sin(th * 56.0) * sstep(3.0, 6.0, e))
        h += 1.2 * math.exp(-((py + 133.0) / 2.5) ** 2)
    return max(min(h, 5.5), -2.2)


@njit(parallel=True, **_F)
def _eval(P, SEG, META, TH, detail):
    out = np.empty(len(P))
    for i in prange(len(P)):
        o = np.zeros(14)
        x, y, z = P[i, 0], P[i, 1], P[i, 2]
        d = _core(x, y, z, SEG, META, TH, o)
        if detail and abs(d) < 9.0:
            d -= _detail(x, y, z, o)
        d = smax(d, GRIP_R + 0.2 - math.sqrt(x * x + y * y), 1.2)      # the grip goes through the fist
        d = smax(d, -y - 137.0, 1.5)
        out[i] = d
    return out


@njit(parallel=True, **_F)
def _attr(P, SEG, META, TH):
    """Per vertex: signed mm to panel edges (tan leather, cloth, strap), distance to a seam, coordinate along it, part."""
    A = np.zeros((len(P), 7))
    for i in prange(len(P)):
        o = np.zeros(14)
        x, y, z = P[i, 0], P[i, 1], P[i, 2]
        _core(x, y, z, SEG, META, TH, o)
        dp, df, dt = o[0], o[1], o[2]
        wt = sstep(-3.0, 3.0, min(dp, df) - dt); wf = (1.0 - wt) * sstep(-3.0, 3.0, dp - df); wp = 1.0 - wt - wf
        hs = o[7]
        # every panel rule is a signed distance; parts blend by weight, so the borders run on smoothly
        tt = max(min(o[9] - 18.0 + 30.0 * sstep(-50.0, -59.0, y), 9.0), min(2.0 - 14.0 * o[10], 9.0))      # all leather down to the cuff
        fe = (0.64 - abs(o[6])) * 12.5
        tf = max(max(-fe, min(-14.0 * (o[5] + 0.2), 9.0)), o[4] - 77.0 + 5.0 * o[6] * o[6])
        back = o[8] * 14.0 + 2.0                            # palm leather wraps round to the back of the hand
        tan = wt * tt + wf * max(min(tf, 9.0), -9.0) + wp * max(min(-back, 9.0), -9.0)
        cloth = wp * max(min(min(back, -hs - 18.5), 9.0), -9.0) - 9.0 * (1.0 - wp)
        pat = _patch(x, y, z) - 12.0 * wf
        tan = max(tan, pat); cloth = min(cloth, -pat)
        cuff = -65.5 - y                                    # behind the strap's edge everything is knitted cuff
        tan = min(tan, -cuff); cloth = max(cloth, cuff)
        seam = 9.0; part = 3.0; along = z
        if wt > 0.5:
            part = 1.0; along = o[9]
            if o[10] > 0.0 and o[9] > 42.0:
                seam = min(abs(o[11] - 0.42) * 13.5, abs(o[9] - TIP + 9.0 - 4.0 * o[11] * o[11]))
        elif wf > 0.5:
            part = 2.0; along = o[4]
            seam = min(abs(fe) if o[5] > -0.2 else 9.0, abs(o[4] - 77.0 + 5.0 * o[6] * o[6]))
        else:
            seam = min(abs(back), abs(hs + 36.0 + 0.008 * (z + 6.0) ** 2) if back > 3.0 else 9.0)
        if pat > -1.0:
            seam = abs(pat - 2.4); along = 25.0 * math.atan2(y + 27.0, x + 1.0)
        if cuff > -2.0:
            seam = 9.0
        th = math.atan2(z, x)
        st = 11.0 - abs(y - _strap_y(th))
        A[i, 0] = max(min(tan, 9.0), -9.0); A[i, 1] = max(min(cloth, 9.0), -9.0)
        A[i, 2] = max(min(st, 9.0), -9.0)
        A[i, 3] = min(seam, 9.0); A[i, 4] = along; A[i, 5] = part
        A[i, 6] = min((0.60 - th), (th + 0.93)) * 30.0
    return A


def field(P, detail=True):
    return _eval(np.ascontiguousarray(P), SEG, META, TH, detail)


def cavity(V, NR, dist=(2.0, 5.0)):
    """0 in creases, 1 on open or ridged leather: how much room there is in front of the surface."""
    c = np.ones(len(V)) * 1.25
    for r in dist:
        c = np.minimum(c, np.clip(field(V + NR * r) / r, 0, 1.25))
    return c


def build(h=1.15):
    V, F = nets(field, (-66, -141, -72), (66, 72, 76), h)
    V, F = biggest(V, F)
    NR = nrm(grad(field, V, 0.5))
    A = _attr(V, SEG, META, TH)
    m = Mesh(V, F, 0, tan=A[:, 0], cloth=A[:, 1], strap=A[:, 2], seam=A[:, 3], along=A[:, 4], part=A[:, 5], tab=A[:, 6], cav=cavity(V, NR))
    m.N = NR
    return m


def biggest(V, F, keep=0.02):
    """Keep connected pieces with more than `keep` of all vertices."""
    lab = pieces(len(V), np.asarray(F, np.int64))
    ok = np.bincount(lab, minlength=len(V))[lab] > keep * len(V)
    new = np.cumsum(ok) - 1
    return V[ok], new[F[ok[F].all(1)]].astype(np.int32)


@njit(cache=True)
def pieces(n, F):
    """Connected component label (index of a root vertex) per vertex."""
    p = np.arange(n)
    for i in range(len(F)):
        for k in range(1, F.shape[1]):
            a, b = F[i, 0], F[i, k]
            while p[a] != a:
                p[a] = p[p[a]]; a = p[a]
            while p[b] != b:
                p[b] = p[p[b]]; b = p[b]
            if a < b:
                p[b] = a
            else:
                p[a] = b
    for i in range(n):
        a = i
        while p[a] != a:
            a = p[a]
        p[i] = a
    return p
