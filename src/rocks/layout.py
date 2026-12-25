"""Where the rock stands. Outlines only; geo.py breaks them into blocks. World metres: +X right of the line, +Y downhill."""
import math
import numpy as np
from rocks import geo

F = geo.frame(24.0, 35.0)           # foliation dips 24 degrees, down the slope and a little to the right


def part(cx, cy, hx, hy, top=None, h=None, turn=0.0, su=0.0, sv=-0.25, power=2.8, flare=0.22, deep=1.6):
    """One buttress. top: world height of its top; or h: height above the snow at its middle. su, sv: slope of the top."""
    return dict(cx=cx, cy=cy, hx=hx, hy=hy, top=top, h=h, turn=turn, su=su, sv=sv, power=power, flare=flare, deep=deep)


def stone(x, y, up, size, tilt):
    """A fallen block: place, height of its middle over the snow, size in metres, tilt in degrees."""
    return x, y, up, size, tilt


# keep: only the blocks of the first parts stay (the rest of the list still shapes the breaking, so the tower is the same to the bit);
# trim: see geo.Rock.first
# dust: how much of the bare edge beside the snow is rimed over (0..1), so that no thin dark line runs round a white ledge
# beds: broken by geo.quarry, with beds of very different thickness; fill: snow in the gaps; scour: wind hollows; grit: loose bits at the foot
OUTCROPS = {
    # the snow nose he starts from is packed on a rib of rock (24/12): its bones come out on both flanks and under the front. The right side stands in
    # full sun, the left one in shadow; the tops lie lower than the crest, so that he looks down on them
    "nose_r": dict(seed=1207, rough=0.55, amount=0.80, plaster=0.75, shatter=0.24, amp=0.50, pluck=0.05, fill=0.55, scour=True, grit=300,
        beds=dict(thick=0.80, thin=0.075, master=2.3, recess=0.28, weld=0.6, step=0.46), parts=[
        part(5.0, -4.9, 0.95, 0.85, h=1.15, turn=8, su=-0.62, sv=-0.10, power=2.8, flare=0.22),
        part(6.9, -3.7, 1.60, 1.15, h=2.30, turn=-6, su=-0.50, sv=-0.16, power=3.2, flare=0.18, deep=2.4),
        part(9.1, -5.6, 1.50, 1.30, h=2.00, turn=14, su=-0.50, sv=-0.12, power=2.8, flare=0.20, deep=2.4),
        part(4.3, -1.9, 0.80, 0.70, h=1.30, turn=-14, su=-0.55, sv=-0.30, power=2.7, flare=0.22, deep=2.2),
        part(8.7, -0.7, 1.70, 1.40, h=2.60, turn=5, su=-0.55, sv=-0.35, power=3.2, flare=0.18, deep=2.6)]),
    "nose_l": dict(seed=1311, rough=0.55, amount=0.85, plaster=0.80, shatter=0.26, amp=0.52, pluck=0.05, fill=0.60, scour=True, grit=260,
        beds=dict(thick=0.85, thin=0.075, master=2.3, recess=0.28, weld=0.6, step=0.46), parts=[
        part(-5.2, -3.9, 1.10, 0.95, h=1.35, turn=-8, su=0.60, sv=-0.14, power=2.9, flare=0.22, deep=2.2),
        part(-7.4, -2.7, 1.70, 1.30, h=2.40, turn=7, su=0.50, sv=-0.20, power=3.2, flare=0.18, deep=2.6),
        part(-9.3, -6.1, 1.50, 1.20, h=1.90, turn=-12, su=0.45, sv=-0.10, power=2.8, flare=0.20, deep=2.4),
        part(-5.4, -0.8, 1.00, 0.90, h=1.70, turn=16, su=0.45, sv=-0.40, power=2.8, flare=0.20, deep=2.4)]),
    # the band under the edge that he drops over
    "front": dict(seed=1609, rough=0.55, amount=1.45, plaster=1.00, shatter=0.26, amp=0.45, pluck=0.05, fill=0.85, scour=True, grit=90, dust=1.0,
        beds=dict(thick=0.55, thin=0.06, master=1.5, recess=0.18, weld=0.6, step=0.30), parts=[
        part(0.4, -1.95, 1.55, 0.42, top=2.75, turn=5, su=-0.10, sv=-0.20, power=3.0, flare=0.14, deep=2.2),
        part(2.3, -1.75, 0.80, 0.45, top=1.75, turn=-10, su=-0.35, sv=-0.25, power=2.7, flare=0.16, deep=2.2),
        part(-1.9, -1.80, 0.75, 0.42, top=1.90, turn=12, su=0.35, sv=-0.25, power=2.7, flare=0.16, deep=2.2)]),
    # the shoulders of the rib, passed on the run-out: a buttress that stands up over the snow on the right, a lower wall on the left
    "rib_r": dict(seed=1441, rough=0.55, amount=0.85, plaster=0.80, shatter=0.22, amp=0.50, pluck=0.05, fill=0.65, scour=True, grit=380,
        beds=dict(thick=0.95, thin=0.075, master=2.5, recess=0.30, weld=0.6, step=0.50), parts=[
        part(7.3, 4.1, 1.70, 1.60, h=4.60, turn=6, su=-0.18, sv=-0.55, power=3.3, flare=0.16, deep=2.8),
        part(6.5, 8.2, 1.15, 1.35, h=2.20, turn=-12, su=-0.30, sv=-0.70, power=2.7, flare=0.20, deep=2.2),
        part(8.8, 10.6, 1.50, 1.60, h=2.40, turn=-16, su=-0.40, sv=-0.66, power=2.7, flare=0.18, deep=2.4)],
        stones=[stone(5.3, 11.6, 0.10, 0.95, 34), stone(6.1, 12.6, 0.02, 0.55, 58)]),
    "rib_l": dict(seed=1553, rough=0.60, amount=0.75, plaster=0.75, shatter=0.26, amp=0.55, pluck=0.05, fill=0.55, scour=True, grit=260,
        beds=dict(thick=0.80, thin=0.07, master=2.1, recess=0.26, weld=0.6, step=0.44), parts=[
        part(-7.2, 3.4, 1.50, 1.50, h=2.80, turn=-6, su=0.30, sv=-0.55, power=3.0, flare=0.18, deep=2.6),
        part(-6.9, 7.4, 1.15, 1.20, h=1.80, turn=12, su=0.30, sv=-0.66, power=2.7, flare=0.20, deep=2.2),
        part(-9.4, 9.8, 1.40, 1.50, h=2.00, turn=-10, su=0.35, sv=-0.60, power=2.7, flare=0.18, deep=2.4)]),
    # stands close beside the fall: he drops past it
    "spire": dict(seed=1877, rough=0.60, amount=1.15, plaster=1.00, shatter=0.16, amp=0.62, pluck=0.06, fill=0.80, scour=True, grit=160, dust=0.55,
        beds=dict(thick=1.45, thin=0.09, master=3.1, recess=0.36, weld=0.75, step=0.62), parts=[
        part(-3.80, 1.70, 1.05, 1.15, h=3.95, turn=-17, su=0.34, sv=-0.50, power=2.4, flare=0.26, deep=2.6),
        part(-4.55, 0.75, 0.80, 0.70, h=4.55, turn=24, su=0.40, sv=-0.38, power=2.3, flare=0.24, deep=2.6),
        part(-3.25, 3.55, 0.66, 0.78, h=1.45, turn=12, su=0.22, sv=-0.62, power=2.4, flare=0.26, deep=2.2)]),
    # islands on the open face, met between 7 and 14 seconds
    "i1": dict(seed=538, rough=0.6, amount=0.5, plaster=0.45, shatter=0.22, amp=0.35, pluck=0.05, fill=0.5, scour=True, grit=110,
        beds=dict(thick=0.55, thin=0.06, master=1.5, recess=0.16, weld=0.6, step=0.30, start=-9.35, set=(0.55, 0.05, 0.10, 1.55, 0.06, 0.12, 0.42)),
        parts=[part(2.1, 17.6, 1.35, 0.95, h=1.35, turn=14, su=0.10, sv=-0.64, power=2.8), part(3.4, 19.2, 0.6, 0.6, h=0.7, sv=-0.7)]),
    "i2": dict(seed=302, rough=0.6, amount=0.5, plaster=0.45, fill=0.55, scour=True, grit=110, shatter=0.40, amp=0.55, parts=[part(-11.5, 24.6, 1.3, 1.5, h=1.7, turn=-18, su=-0.10, sv=-0.55), part(-13.0, 27.2, 0.8, 0.7, h=0.9, sv=-0.6)]),
    "i3": dict(seed=303, rough=0.6, amount=0.5, plaster=0.45, fill=0.55, scour=True, grit=110, shatter=0.50, amp=0.55, parts=[part(-2.3, 30.2, 1.0, 1.3, h=1.3, turn=22, su=0.1, sv=-0.55), part(-0.7, 31.6, 0.7, 0.6, h=0.8, sv=-0.6)]),
    "i4": dict(seed=304, rough=0.6, amount=0.5, plaster=0.45, fill=0.55, scour=True, grit=110, shatter=0.42, amp=0.55, parts=[part(10.3, 53.4, 1.2, 1.0, h=1.5, turn=-10, su=0.12, sv=-0.50)]),
    "i5": dict(seed=305, rough=0.6, amount=0.5, plaster=0.45, fill=0.55, scour=True, grit=110, shatter=0.38, amp=0.55, parts=[part(-0.5, 60.4, 1.7, 1.4, h=1.8, turn=16, su=-0.08, sv=-0.50), part(-2.7, 62.3, 0.8, 0.9, h=1.0, sv=-0.55)]),
    "i6": dict(seed=306, rough=0.6, amount=0.5, plaster=0.45, fill=0.55, scour=True, grit=110, shatter=0.45, amp=0.55, parts=[part(-11.6, 79.8, 1.4, 1.2, h=1.6, turn=-24, su=-0.05, sv=-0.45)]),
    "i7": dict(seed=307, rough=0.6, amount=0.5, plaster=0.45, fill=0.55, scour=True, grit=110, shatter=0.50, amp=0.55, parts=[part(-2.7, 83.8, 0.9, 1.0, h=1.2, turn=8, su=0.05, sv=-0.45)]),
}


# The new ones (everything else keeps its triangles, see tools/rocks_nose.py)
NOSE = ("nose_r", "nose_l", "front", "rib_r", "rib_l", "spire")
FIRST = {}


def rows(parts, ground):
    """The part list as the array geo.env_at wants. ground(x, y) gives the snow height."""
    E = []
    for p in parts:
        g = float(ground(np.array([p["cx"]]), np.array([p["cy"]]))[0])
        top = p["top"] if p["top"] is not None else g + p["h"]
        a = math.radians(p["turn"])
        E.append([p["cx"], p["cy"], p["hx"], p["hy"], math.cos(a), math.sin(a), top, p["su"], p["sv"], p["power"], p["flare"], g - p["deep"]])
    return np.array(E)
