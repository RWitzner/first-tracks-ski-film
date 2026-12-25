"""Special events for the airborne snow. EDIT HERE when trees move or when an event should sit somewhere else, then run
spray.sim again (--only d_gate and so on is enough).

Branch dumps. `tree` = world (x, y): the tallest tree within 1.5 m of that point is used; without one the point itself.
`t` = moment the first branch lets go, `side` = where around the crown, in degrees from the direction of the skier's path
(0 = the side nearest to the path, + = clockwise seen from above), `h` = heights of the lowest and the highest branch that
unloads (m above the snow), `branches` = how many, `down` = seconds from the first to the last one (from the top down;
negative = from the bottom up), `width` = how much of the crown takes part (m along its edge), `reach` = from where to where
the load lies on a branch, as a share of the crown radius, `kg` = snow that falls, `dur` = seconds one branch keeps pouring,
`push` = m/s towards the path, `mist` = share of fine dust (the more, the denser the veil). `pads` = the snow comes from the pads that really lie
on that tree, within so many degrees to either side and between the heights `h`; then branches, width and reach follow from them. Without it the
snow can seem to fall out of thin air when he passes close by. `apart` = until this second it is lit by itself, see apart().
`key` = which of all possible falls of snow it is; without it `t` decides, so that another moment gives another fall.
"""
DUMPS = [
    dict(name="gate", t=20.63, key=2055, tree=(0.03, 169.24), side=0, h=(3.0, 6.0), pads=62, branches=0, down=0.40, width=2.2, reach=(0.50, 1.05), kg=4.2, dur=0.65, push=0.35, mist=0.14, apart=22.68),
    dict(name="curtain", t=28.90, key=2876, tree=(-6.14, 232.40), side=-25, h=(1.9, 5.6), branches=14, down=0.70, width=3.0, reach=(0.45, 1.35), kg=5.6, dur=0.75, push=0.5, mist=0.14),
    dict(name="uphill", t=37.66, tree=(-2.48, 248.99), side=-55, h=(1.6, 7.0), branches=18, down=1.15, width=1.5, reach=(0.40, 1.10), kg=3.4, dur=0.55, push=0.35, mist=0.14),
]

# Landings: kilograms thrown up, seconds it keeps bursting out, upward speeds, share of it that comes up in front of him (the
# face shot) and how much of his own speed that part keeps: at 0.9 the cloud rides along with him, at 0.75 he is through it in
# about a quarter of a second. v = the vertical speed (m/s) these numbers belong to; at another speed in the telemetry they grow or shrink
# by themselves (Emitter.hit). swirl = how unequal the ways of neighbouring handfuls are (m/s, 0 = they fan out like rays). crater = a
# landing that stops him in a hole: how much is blown out sideways and as clumps on top, share of kg; along then counts from the pace he
# has left in the hole.
LANDINGS = [
    dict(kg=42.0, dur=0.17, up=(2.4, 9.2), face=0.52, along=0.92, v=12.3, swirl=0.9, crater=0.60),      # from the snow nose, 5.68 s
    dict(kg=30.0, dur=0.13, up=(2.8, 9.6), face=0.55, along=0.80, v=10.0, swirl=1.3, crater=0.0),       # pillow, 25.17 s
]

# The slash stop: yaw offset (degrees, + = towards the right of view) of the throw and the drift that carries the cloud
# into the low sun afterwards (m/s along +X and +Y). `high` = share that flies 2-3 m up and leaves the veil he looks at.
SLASH = dict(yaw=24.0, share=0.30, drift=(0.55, 0.20), high=0.14)

# Wind over the ridge while he stands on top (m/s, world X and Y). It blows over the lip and out into the air.
RIDGE_WIND = (0.9, 4.6)
SPINDRIFT = 0.55             # 0 = none, 2 = twice as thick

# The two landings that blind him, pictures on[0]-on[1] only: how the renderer shows the snow of that moment. A list of (picture, value) is
# followed in straight lines. Needs no new simulation. Same rule as above: no compiled code in this file, so trying numbers is quick.
WHITE = [dict(
    on=(172, 215), until=None,                                                               # until (s): snow that leaves the ground later is left alone
    crisp=[(172, 0.30), (175, 0.80), (200, 1.00), (208, 0.60), (215, 0.30)],              # share of the exposure in which snow is drawn: loose snow streaks along its own way
    aperture=[(172, 0.0022), (176, 0.0060), (200, 0.0060), (214, 0.0022)],                # m, near lumps are out of focus
    still=[(172, 1.0), (176, 0.30), (186, 0.30), (200, 1.0)],                             # times inside_still
    # inside: billows of thicker and thinner dust that pass slowly, the sun's side brighter, fine snow that shoots past
    inside=[(173, 0.0), (175, 1.0), (186, 1.0), (195, 0.6), (204, 0.0)],
    billow=0.36, top=0.14, curl=0.55, sunny=0.13, rush=0.16, slow=0.30, tint=-0.10,               # strengths (log of the light; top = how far a billow may go above the mean, more makes the lumps in front look grey), share of his own speed at which the billows pass, hue of the dark ones
    # tearing open: the side `right`, `up` first, over `spread` pictures, torn by noise of `large` and `small` pictures
    open_at=188.2, right=7.0, up=2.0, large=9.0, small=4.5, spread=2.2,
    thick=[(172, 1.0), (178, 1.0), (183, 2.2), (190, 7.0), (200, 7.0), (212, 1.0)],         # dust where it is still closed, times what the simulation has
    veil=[(183, 0.22), (188, 0.30), (192, 1.2), (200, 1.6)],                                # the same where it has opened: at first the simulated cloud is still too thick there
    rag=[(172, 0.0), (176, 1.0), (204, 1.0), (214, 0.0)],
    # lumps: only in bunches, of very unequal sizes
    clods=[(172, 1.0), (175, 0.45), (184, 0.30), (204, 0.30), (214, 1.0)], clod_slope=[(172, 1.6), (175, 1.25), (204, 1.25), (214, 1.6)],
    clod_max=[(172, 0.025), (175, 0.040), (204, 0.040), (214, 0.025)], clod_px=[(172, 16.0), (175, 30.0), (204, 30.0), (214, 16.0)],
    keep=[(172, 1.0), (175, 0.55), (184, 0.26), (204, 0.26), (214, 1.0)],                   # share of the loose lumps that is left
    bunch=0.42, unequal=1.0,
)]
WHITE.append(dict(WHITE[0],                     # the pillow: opens from the left, fewer streaks (they pull towards one point there), the skis throw up fresh snow from 25.8 s
    on=(757, 795), until=25.45,
    crisp=[(757, 0.30), (760, 0.50), (766, 0.65), (769, 0.90), (772, 0.85), (776, 0.45), (779, 0.30)], aperture=[(757, 0.0022), (761, 0.0060), (767, 0.0055), (774, 0.0032), (786, 0.0022)],
    still=[(757, 1.0), (761, 0.50), (768, 0.40), (774, 1.0)], inside=[(757, 0.0), (760, 0.5), (762, 1.0), (766, 1.0), (770, 0.45), (775, 0.0)], billow=0.27, rush=0.10, tint=0.03,
    open_at=770.0, right=-5.0, up=2.5, thick=[(757, 1.0), (763, 1.0), (767, 1.8), (771, 3.2), (778, 3.2), (788, 1.0)],
    veil=[(766, 0.25), (770, 0.35), (774, 1.2), (780, 1.6)], rag=[(757, 0.0), (760, 1.0), (780, 1.0), (790, 0.0)],
    clods=[(757, 1.0), (760, 0.45), (767, 0.26), (782, 0.24), (792, 1.0)], clod_slope=[(757, 1.6), (760, 1.25), (774, 1.25), (784, 1.6)],
    clod_max=[(757, 0.025), (760, 0.040), (774, 0.040), (784, 0.025)], clod_px=[(757, 16.0), (760, 30.0), (774, 30.0), (784, 16.0)],
    keep=[(757, 1.0), (760, 0.55), (767, 0.17), (773, 0.10), (782, 0.10), (792, 1.0)],
))

# What sticks to the lens after them. Snow: x, y (0..1 of the picture), radius (px at 1920), first and last picture, how solid, seed.
# None in the middle. Then water: the same, with its way until it is gone (px at 1920; 0 = it dries where it sits).
STUCK = [
    (0.115, 0.215, 98, 182, 214, 0.80, 11), (0.885, 0.700, 124, 182, 208, 0.74, 23), (0.735, 0.085, 70, 182, 203, 0.78, 37),
    (0.245, 0.915, 86, 182, 211, 0.70, 41), (0.965, 0.330, 54, 182, 199, 0.78, 59),
    (0.100, 0.330, 96, 766, 794, 0.74, 67), (0.865, 0.180, 82, 766, 789, 0.76, 71), (0.660, 0.070, 58, 766, 785, 0.72, 83),
    (0.022, 0.640, 168, 766, 842, 0.84, 139), (0.978, 0.905, 104, 766, 818, 0.78, 149),        # packed on along the edges: it lets go late
]
WET = [
    (0.128, 0.235, 23, 205, 254, 0.95, 3, (0, 0)), (0.098, 0.180, 14, 208, 240, 0.90, 5, (-10, 26)), (0.872, 0.680, 26, 200, 259, 0.95, 7, (0, 0)),
    (0.902, 0.735, 16, 202, 232, 0.90, 13, (60, 38)), (0.742, 0.100, 18, 196, 243, 0.90, 17, (0, 0)), (0.255, 0.890, 20, 204, 249, 0.90, 19, (0, 0)),
    # after the second cloud more of it melts, and the wind drives the drops slowly up and out over the glass
    (0.118, 0.350, 23, 786, 868, 0.95, 101, (34, -44)), (0.152, 0.292, 12, 788, 834, 0.90, 103, (78, -58)), (0.848, 0.205, 27, 783, 884, 0.95, 107, (52, -34)), (0.905, 0.150, 13, 785, 838, 0.90, 109, (92, -22)),
    (0.655, 0.085, 17, 780, 846, 0.90, 113, (22, -20)), (0.952, 0.560, 19, 794, 908, 0.90, 127, (38, -66)), (0.070, 0.700, 27, 828, 880, 0.95, 131, (-26, -74)), (0.205, 0.930, 15, 790, 852, 0.90, 137, (-40, 30)),
]


def apart(frame):
    """The fall of snow (its place in DUMPS) that is lit by itself in this picture, because it is not his own spray: until its `apart`."""
    for k, d in enumerate(DUMPS):
        if d["t"] <= frame / 30.0 < d.get("apart", 0.0):
            return k
    return None
