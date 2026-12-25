"""The first seconds: he stands on the snow nose, lets go, slides to the edge and drops. Everything the body does until the run takes over."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from shared import noise as N

HZ = 240
GAZE = (np.array([-1, 0.0, 0.8, 1.6, 2.3, 3.0, 3.8, 4.4, 4.72, 5.12, 5.46, 5.66, 5.95, 6.5]),   # s, then where he looks: to the side and up/down (deg). In the air his eyes
        np.array([-22, -21, -9, 9, 2, 0, 1, 0, -1.0, 1.5, 0.5, 0, 0, 0.0]),                      # go down with the place where he will land, faster and faster
        np.array([-25, -25, -28, -35, -43, -38, -39, -45.5, -49.5, -56.5, -62.0, -61.5, -47, -39.0]))
# The landing in the neck and in the legs: s, how far the head is thrown forward (deg), how far it tilts (deg), how far he sinks (m). It comes up in jerks, not evenly.
BLOW = np.array([(5.670, 0, 0, 0), (5.790, 7.6, 1.2, .050), (5.900, 6.2, 3.0, .092), (6.030, 7.4, 1.4, .100), (6.170, 3.6, -1.9, .066), (6.290, 4.7, -2.3, .058), (6.430, 0.6, -0.3, .012), (6.560, -1.5, 1.2, -.016),
                 (6.710, 0.5, 0.7, .004), (6.880, -0.3, -0.2, .000), (7.060, 0, 0, 0)])
TAKE_OVER = (5.95, 6.25)        # s: here the arms go over to the choreography of the run (film/arms.py)


def sm(a, s):
    return gaussian_filter1d(a, s * HZ, axis=0, mode="nearest")


def nrm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def noise1(t, freq, seed):
    return np.array([N.n2(float(a) * freq, seed * 1.37, 700 + seed) for a in t])


# The arms until the run takes over: s, fist seen from between the shoulders (out, forward, up; m), how high the elbow is, where the pole points (same axes).
# Before he lets go he holds the poles in front of him, elbows bent; the push goes past the hips, one hand after the other; in the air the right arm goes up and
# out while the left one drops and comes back, the poles swing out behind.
HANDS = dict(
    R=((-1.0, .26, .35, -.22, .15, .15, -.40, -.90), (0.00, .26, .35, -.22, .15, .15, -.40, -.90), (0.50, .24, .38, -.19, .18, .12, -.20, -.97), (0.98, .24, .42, -.13, .24, .02, .20, -.98),
       (1.36, .22, .42, -.16, .20, -.05, .28, -.96), (1.75, .25, .38, -.22, .16, .14, -.30, -.94), (2.12, .26, .40, -.19, .22, .18, -.52, -.83), (2.36, .26, .45, -.14, .30, .18, -.60, -.78),
       (2.60, .31, .25, -.36, .20, .20, -.80, -.56), (2.90, .36, .13, -.41, .20, .26, -.84, -.47), (3.30, .32, .29, -.32, .22, .26, -.80, -.54), (3.66, .31, .38, -.23, .30, .28, -.76, -.58),
       (3.98, .33, .35, -.27, .28, .30, -.78, -.55), (4.34, .30, .38, -.20, .34, .28, -.70, -.65), (4.60, .37, .41, -.09, .60, .32, -.62, -.72), (4.84, .46, .34, .02, .95, .42, -.78, -.47), (5.08, .47, .29, .03, 1.0, .52, -.80, -.30),
       (5.32, .43, .37, -.05, .85, .50, -.72, -.48), (5.52, .39, .43, -.09, .72, .40, -.62, -.68), (5.70, .37, .44, -.14, .60, .34, -.62, -.70), (5.88, .36, .40, -.32, .35, .30, -.70, -.65), (6.12, .32, .36, -.24, .32, .30, -.76, -.58), (6.6, .31, .36, -.22, .32, .32, -.80, -.50)),
    L=((-1.0, .20, .39, -.17, .20, -.30, .24, -.92), (0.00, .20, .39, -.17, .20, -.30, .24, -.92), (0.42, .17, .42, -.12, .26, -.34, .16, -.93), (0.80, .19, .41, -.15, .22, -.20, .02, -.98),
       (1.20, .25, .35, -.24, .16, .14, -.34, -.93), (1.70, .26, .36, -.25, .16, .18, -.44, -.88), (2.18, .25, .40, -.20, .22, .18, -.54, -.82), (2.46, .26, .44, -.15, .30, .18, -.62, -.76),
       (2.78, .32, .24, -.36, .20, .22, -.80, -.55), (3.14, .37, .12, -.42, .20, .26, -.84, -.47), (3.60, .32, .31, -.30, .24, .26, -.78, -.57), (3.86, .29, .37, -.24, .28, .28, -.76, -.58), (4.16, .31, .33, -.28, .27, .28, -.77, -.57),
       (4.46, .30, .38, -.21, .36, .28, -.68, -.67), (4.68, .34, .38, -.15, .50, .32, -.66, -.67), (4.90, .38, .30, -.23, .52, .36, -.82, -.44), (5.14, .39, .25, -.29, .52, .44, -.85, -.29), (5.38, .38, .34, -.19, .66, .46, -.72, -.52),
       (5.57, .36, .42, -.12, .66, .38, -.60, -.70), (5.74, .36, .43, -.18, .55, .34, -.64, -.68), (5.92, .35, .39, -.35, .32, .30, -.72, -.62), (6.18, .31, .36, -.26, .30, .30, -.76, -.57), (6.6, .31, .36, -.23, .32, .32, -.80, -.50)))


def hands(t, s):
    """The keys above as smooth curves (n, 7), like film/arms.py makes them: sideways a little late, the elbow leads."""
    K = np.array(HANDS[s]); K[:, 5:8] = nrm(K[:, 5:8]); lag = (.022, -.008, 0, -.03, -.03, -.03, -.03); k = 40 if s == "R" else 45
    q = np.stack([PchipInterpolator(K[:, 0], K[:, 1 + j])(np.clip(t - lag[j], K[0, 0], K[-1, 0])) for j in range(7)], -1)
    q[:, :3] += 0.010 * np.stack([noise1(t, 0.7, k), noise1(t, 0.9, k + 1), noise1(t, 1.1, k + 2)], -1)
    q[:, 4:7] = nrm(q[:, 4:7]); return q
