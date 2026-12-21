"""Nessa the Plesiosaur - Saint Columba at the River Ness, 565 (front; reverse: nessa-plesiosaur-loch).

In 565 the abbot Columba found the people of the River Ness burying a man bitten by a water beast,
and sent a monk swimming across as bait. Nessa rose up roaring; Columba raised his hand and made the
sign of the cross, and she fled "more quickly than if she had been pulled back with ropes".

Nessa (the shared figure in _nessa_plesiosaur_common.py) rears out of the river on the left, her
long neck one big S up the left side of the window, her small head at the top lunging right with the
jaws open and the teeth showing, and stops dead, eye wide: a Celtic cross is raised in front of her
from the bank, held up in a fist that reaches in from the right out of a monk's dark sleeve. Her near
flipper comes up between them. Behind: a stand of pines on the far bank, the heather hills of the
Highlands, and the sun's rays fanning from the hole, one shaft falling on the cross. She has no
nimbus yet; she gets it on the reverse, after her second chance.

Design units are mm on the medallion; the builder lands at ~1.01 mm/unit. The fit is set by Nessa's
body on the ring at the lower left, her snout and the cross against the collar, and the pines (subject
parts) against the ring on the right.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nessa_plesiosaur_common import (clean, flat, hatch, nessa, nessa_textures, smooth, tidy,  # noqa: E402
                                      wedge)

from medallion_lib import Subject, catmull, curve  # noqa: E402

WL = 28.0            # where she rises out of the water
Y_FAR = 22.4         # the far bank of the river (level)

POSE = dict(
    head=dict(base=(7.25, 14.45), tilt=-4, scale=1.17, facing=1, gape=24),
    neck=([(10.6, 29.8), (13.1, 27.7), (14.3, 25.2), (13.5, 22.9), (10.9, 21.2), (7.6, 19.7), (5.2, 17.5),
           (4.8, 15.5), (5.55, 14.25), (6.85, 13.9), (8.1, 14.4)],
          [4.6, 3.8, 3.1, 2.7, 2.45, 2.3, 2.2, 2.15, 2.15, 2.2, 2.3]),
    throat=0.2,
    body=[(7.9, 29.6), (8.1, 27.4), (9.2, 26.0), (10.9, 25.4), (12.8, 26.2), (14.3, 27.6), (14.6, 29.6)],
    flippers=[([(13.4, 27.5), (15.0, 25.9), (16.6, 24.3), (17.9, 22.8)], [1.8, 2.5, 2.1, 0.55])],
    waterline=WL,
    eye="wide",
    gaze=(0.22, -0.1),
    halo=None,          # no nimbus yet: this is the moment before her second chance (the reverse has it);
                        # behind this head it also shows only as a crescent that reads as a crest
)

# ---- the Celtic cross, held up from the bank ----
CX, CY = 22.2, 19.1          # centre of the ring
RING_R, RING_IN = 2.25, 1.38
ARM_W, ARM_END, ARM_FLARE = 0.6, 3.55, 0.75      # half-width at the ring, reach of the arms, half-width at the ends
SHAFT_W = 0.55
FOOT = 27.7


def celtic_cross():
    """Arms with flared ends, a shaft, and the ring (a disc behind the arms)."""
    def arm(rot):
        a = np.radians(rot)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pts = [(0.0, -ARM_W), (RING_R, -ARM_W), (ARM_END, -ARM_FLARE), (ARM_END, ARM_FLARE),
               (RING_R, ARM_W), (0.0, ARM_W)]
        return Polygon([tuple(np.array([CX, CY]) + R @ np.array(p)) for p in pts])
    arms = unary_union([arm(0), arm(180), arm(270)])
    shaft = box(CX - SHAFT_W, CY, CX + SHAFT_W, FOOT)
    ring = Point(CX, CY).buffer(RING_R, 96)
    cross = unary_union([arms, shaft]).buffer(0.08, join_style="mitre").buffer(-0.08, join_style="mitre")
    return cross, ring


def pine(x, base, h, w):
    """A pine seen far off: three stacked tiers, each a triangle a little narrower than the one below."""
    tiers = [(w / 2, base, base - 0.52 * h), (0.36 * w, base - 0.3 * h, base - 0.8 * h),
             (0.24 * w, base - 0.58 * h, base - h)]
    return unary_union([Polygon([(x - hw, yb), (x + hw, yb), (x, ya)]) for hw, yb, ya in tiers]).buffer(0)


# the pines on the far bank to the right are subject parts, so the grove stops the builder sliding the whole
# design right and growing it until the hand runs into the ring
PINES_R = [(27.3, 5.0, 2.1), (30.35, 4.7, 1.95), (28.95, 6.3, 2.4)]     # x, height, width (the last is in front)


def build(style):
    N = nessa(POSE)
    cross, ring = celtic_cross()

    # the hand: a fist round the shaft (knuckles to the left, the thumb lying over the top),
    # a narrower wrist going off to the right into the sleeve
    fist = smooth([(CX + x, y) for x, y in [
        (-0.85, 23.75), (-0.1, 23.45), (0.9, 23.4), (1.6, 23.55), (2.05, 23.95), (2.75, 24.2), (2.85, 25.75),
        (2.0, 26.05), (0.8, 26.35), (-0.3, 26.25), (-0.85, 25.95), (-1.0, 25.2), (-1.0, 24.4)]], n=8)
    fingers = [curve([(CX - 0.98, y), (CX - 0.35, y + 0.05), (CX + 0.25, y)], n=5) for y in (24.4, 25.05, 25.65)]
    thumb = curve([(CX - 0.45, 24.0), (CX + 0.5, 23.92), (CX + 1.3, 24.05), (CX + 1.85, 24.4)], n=6)

    cross_all = clean(unary_union([cross, ring]).difference(fist.buffer(0.01)))
    pines = [pine(x, Y_FAR + 0.15, h, w) for x, h, w in PINES_R]
    grove = clean(unary_union(pines))
    parts = [N["sil"], cross_all, fist, grove]
    leads = list(N["leads"]) + [cross.exterior.intersection(ring.buffer(0.02)), ring.exterior,
                                pines[-1].exterior.intersection(grove.buffer(-0.02))]

    def role_of(pt, pane):
        if fist.buffer(0.02).contains(pt):
            return "skin_pale"
        if grove.buffer(0.02).contains(pt):
            return "pine"
        if cross_all.buffer(0.02).contains(pt):
            return "cross_gold" if cross.buffer(0.02).contains(pt) else "cross_ring"
        return N["role"](pt)

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        if os.environ.get("NESSA_DEBUG"):
            print(f"placement: k={ctx.k:.4f} off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})")
        hc = np.array(fr["hole_c"])
        regs = []
        # sky: the sun's rays fanning from the hole; one light shaft falls on the cross
        a_cross = np.degrees(np.arctan2(*(ctx.Tp([(CX, CY)])[0] - hc)[::-1]))
        edges = list(np.arange(a_cross - 8, a_cross - 8 + 360, 22.0))
        for i in range(len(edges)):
            lo, hi = edges[i], edges[(i + 1) % len(edges)] + (360 if i + 1 == len(edges) else 0)
            regs.append({"poly": wedge(hc, lo, hi), "role": "sunbeam" if i % 2 == 0 else "sky"})
        big = 60
        # Highland hills behind the far bank: a long heather hill on the right, a low one on the left
        hills = [((14, Y_FAR + 0.1), [(14.0, Y_FAR + 0.1), (18.5, 20.6), (23.0, 17.2), (27.0, 14.6), (31.0, 13.6),
                                      (36.0, 14.4), (40, 15.6)]),
                 ((-6, Y_FAR + 0.1), [(-6, 19.4), (0.0, 18.8), (3.5, 19.6), (6.0, Y_FAR + 0.1)])]
        for (x0, y0), pts in hills:
            regs.append({"poly": ctx.T(Polygon(catmull(pts, n=10).tolist() + [(pts[-1][0], Y_FAR + 0.1), (x0, y0)]).buffer(0)),
                         "role": "heather"})
        # the river
        regs.append({"poly": ctx.T(box(-big, Y_FAR, big, big)), "role": "river"})
        # the monk's wide, dark sleeve: from the wrist it falls away toward the bottom of the window
        wx0, wy0, wx1, wy1 = CX + 2.7, 24.2, CX + 2.85, 25.75
        sleeve = Polygon([(wx0 - 0.3, wy0 + 0.05), (wx0 + 1.5, wy0 - 0.4), (wx0 + 10.0, wy0 - 0.5)]
                         + catmull([(wx1 + 6.0, wy1 + 12.0), (wx1 + 2.2, wy1 + 3.6), (wx1 + 0.8, wy1 + 0.95),
                                    (wx1 - 0.3, wy1 - 0.05)], n=8).tolist()).buffer(0)
        # the turned-back cuff: a slanting band across the sleeve at the wrist
        cuff = sleeve.intersection(Polygon([(wx0 - 1.0, wy0 - 3.0), (wx0 + 1.7, wy0 - 3.0), (wx1 + 2.9, wy1 + 6.0),
                                            (wx1 - 1.0, wy1 + 6.0)]))
        regs.append({"poly": ctx.T(sleeve), "role": "habit"})
        regs.append({"poly": ctx.T(cuff), "role": "cuff"})
        return tidy(regs, fr["avail"], hard=("pine", "habit", "cuff"))

    # ---------------- textures (mm) ----------------
    tex = nessa_textures(N)

    def sunbeam(pane, ctx):
        """Sunlight: fine streaks straight out of the hole."""
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        out = []
        for a in np.linspace(0, 2 * np.pi, 160, endpoint=False):
            d = np.array([np.cos(a), np.sin(a)])
            out += flat(LineString([hc, hc + d * 40]).intersection(reg))
        return out

    def sky(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.45, 0)

    def heather(pane, ctx):
        """Heather on the hills: purple glass (the other diagonal)."""
        return hatch(pane.buffer(-0.08), 0.42, -45)

    def pine_tex(pane, ctx):
        reg = pane.buffer(-0.07)
        return hatch(reg, 0.3, 45) + hatch(reg, 0.3, -45)

    RIP_C = (12.0, WL + 0.1)

    def river(pane, ctx):
        """The River Ness: level dashes, and rings of ripples spreading from where she broke the surface."""
        reg = pane.buffer(-0.12)
        c = ctx.Tp([RIP_C])[0]
        th = np.linspace(0, 2 * np.pi, 241)
        out = []
        for a in (5.0, 6.6, 8.2):
            out += flat(LineString(np.c_[c[0] + a * np.cos(th), c[1] + a / 4.5 * np.sin(th)]).intersection(reg))
        calm = reg.difference(Polygon(np.c_[c[0] + 9.0 * np.cos(th), c[1] + 9.0 / 4.5 * np.sin(th)]))
        x0, y0, x1, y1 = pane.bounds
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.45)):
            x = x0 - (0.8 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 1.3, y)]).intersection(calm))
                x += 1.9
        return [l for l in out if l.length > 0.15]

    def habit(pane, ctx):
        """Columba's habit: dark wool."""
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.34, 30) + hatch(reg, 0.34, -60)

    def cuff(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.3, 60)

    def gold_dots(reg, pitch=0.5, r=0.075):
        out = []
        x0, y0, x1, y1 = reg.bounds
        for row, y in enumerate(np.arange(y0, y1, pitch * 0.866)):
            for x in np.arange(x0 + (pitch / 2 if row % 2 else 0), x1, pitch):
                if reg.contains(Point(x, y)):
                    out.append(LineString(Point(x, y).buffer(r, 8).exterior.coords))
        return out

    def cross_gold(pane, ctx):
        """The cross: gold (dots), with a boss where the arms meet."""
        c = ctx.Tp([(CX, CY)])[0]
        out = [LineString(Point(*c).buffer(0.32, 24).exterior.coords)]
        return out + gold_dots(pane.buffer(-0.2).difference(Point(*c).buffer(0.5)))

    def cross_ring(pane, ctx):
        """The ring of the Celtic cross: the same gold stone, pierced by a clear opening in each quarter."""
        c = ctx.Tp([(CX, CY)])[0]
        rin = RING_IN * ctx.k
        out = flat(Point(*c).buffer(rin, 64).exterior.intersection(pane.buffer(-0.1)))
        band = pane.buffer(-0.18).difference(Point(*c).buffer(rin + 0.17, 64))
        return out + gold_dots(band, 0.42, 0.07)

    tex.update({"sunbeam": sunbeam, "sky": sky, "heather": heather, "pine": pine_tex, "river": river,
                "habit": habit, "cuff": cuff, "cross_gold": cross_gold, "cross_ring": cross_ring,
                "skin_pale": lambda pane, ctx: []})

    details = list(N["details"]) + fingers + [thumb]
    return Subject(
        name="nessa-plesiosaur",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=N["eyes"],
        halo=N["halo"],
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
