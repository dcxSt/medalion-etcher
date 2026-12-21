"""Selah the Flamingo - the pillar saint (front).

Selah stands on one leg on top of a tall fluted pillar in the Syrian desert, as Saint Simeon
Stylites did, for thirty-seven restful years: her long neck in an easy S, bent black-tipped beak,
the other leg folded up under her, haloed, high in the left shoulder of the window beside the
hole. From an arm off the capital a basket heaped with loaves hangs on its rope from a pulley,
on its way up (whoever is hauling it is out of sight). The pilgrims' tents stand at the foot of
the pillar and climb the hillside behind; the desert runs to a low, level horizon under a sunburst
of sky wedges from the hole.

Design units are mm on the medallion (the builder lands at about 1:1); scenery goes through ctx.T.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _selah_flamingo_common import (Pose, clean, flat, hatch, place, selah, selah_role,  # noqa: E402
                                    selah_textures, smooth, wedge)

from medallion_lib import Subject, catmull  # noqa: E402

S, AT = 0.72, (10.75, 22.25)       # her scale and where her standing foot rests (mm); she faces left
PX = AT[0]                         # the pillar's axis
Y_TOP, Y_BASE = AT[1], 30.1        # top of the capital, foot of the pillar
Y_H = 26.6                         # the desert horizon (level, low: the pillar stands against the sky)
PULLEY = (PX + 3.0, Y_TOP + 0.55)
BASKET_Y = Y_TOP + 3.55            # top of the basket
RIDGE = [(11.0, 27.3), (14.0, 26.75), (17.0, 25.85), (20.5, 24.45), (24.0, 23.05), (27.5, 22.05), (31.0, 21.5), (36.0, 21.3)]
RIDGE_TENTS = [(19.6, 1.95), (23.7, 1.8), (27.9, 1.68)]     # (x, height): the camp climbing the hill, receding
TENTS = [(16.9, 2.8, 29.95, 2.4), (22.6, 2.6, 29.45, 2.2)]  # (x centre, width, base, height): at the pillar's foot
SKY_EDGES = [-25, 0, 22, 46, 74, 96, 145, 195, 212, 335]   # sky wedge edges (deg from the hole, y down)


def tent(xc, w, yb, h, dw=0.32, dh=0.62):
    """A pilgrim's tent: canvas curving from the ridge pole's top out to the pegs, the door open (dark)."""
    x0, x1, ya = xc - w / 2, xc + w / 2, yb - h
    left = catmull([(x0, yb), (xc - w * 0.3, yb - h * 0.52), (xc - w * 0.06, ya + h * 0.07), (xc, ya)], n=8)
    right = catmull([(xc, ya), (xc + w * 0.06, ya + h * 0.07), (xc + w * 0.3, yb - h * 0.52), (x1, yb)], n=8)
    body = Polygon(list(left) + list(right)[1:]).buffer(0)
    door = Polygon([(xc - w * dw / 2, yb), (xc, yb - h * dh), (xc + w * dw / 2, yb)])
    return body, door


def build(style):
    B = place(selah(Pose(body_tilt=-12)), True, S, *AT)

    # ---------------- the pillar ----------------
    abacus = box(PX - 1.6, Y_TOP, PX + 1.6, Y_TOP + 0.75)
    echinus = Polygon([(PX - 1.35, Y_TOP + 0.7), (PX + 1.35, Y_TOP + 0.7), (PX + 0.8, Y_TOP + 1.4),
                       (PX - 0.8, Y_TOP + 1.4)])
    y_s0, y_s1 = Y_TOP + 1.4, Y_BASE - 1.0
    shaft = box(PX - 0.8, y_s0, PX + 0.8, y_s1)
    plinth = box(PX - 1.4, y_s1, PX + 1.4, Y_BASE)
    pillar = clean(unary_union([abacus, echinus, shaft, plinth]))
    # a fluted column of stone drums (the flutes are painted, see the "drum" textures)
    joints = np.linspace(y_s0, y_s1, 5)[1:-1]
    pillar_leads = [LineString([(PX - 3, y_s0), (PX + 3, y_s0)]), LineString([(PX - 3, y_s1), (PX + 3, y_s1)])] + \
        [LineString([(PX - 3, y), (PX + 3, y)]) for y in joints]

    # ---------------- the basket on its rope, from a pulley on an arm off the capital ----------------
    arm = box(PX + 1.55, Y_TOP + 0.12, PULLEY[0] + 0.1, Y_TOP + 0.42)
    pulley = Point(*PULLEY).buffer(0.2, 24)
    bx = PULLEY[0] + 0.22
    rim = BASKET_Y + 0.95
    # a heap of round loaves on top of the basket; the rope is tied round the top loaf
    heap = unary_union([Point(bx - 0.78, rim + 0.05).buffer(0.55, 32), Point(bx + 0.78, rim + 0.05).buffer(0.55, 32),
                        Point(bx, rim - 0.2).buffer(0.68, 32)]).intersection(box(bx - 3, rim - 3, bx + 3, rim + 0.05))
    rope = box(bx - 0.04, PULLEY[1], bx + 0.04, rim - 0.8)
    basket = smooth([(bx - 1.35, rim), (bx + 1.35, rim), (bx + 1.05, rim + 1.5), (bx - 1.05, rim + 1.5)], n=6)

    parts = list(B["parts"].values()) + [pillar, arm, pulley, rope, basket, heap]
    leads = list(B["leads"]) + [l.intersection(pillar) for l in pillar_leads] + \
        [LineString([(bx - 2, rim), (bx + 2, rim)]).intersection(basket.union(heap))]

    srole = selah_role(B)

    def role_of(pt, pane):
        r = srole(pt)
        if r:
            return r
        if shaft.buffer(-0.05).contains(pt):
            return "drum"
        if pillar.buffer(0.05).contains(pt):
            return "stone"
        if heap.buffer(0.02).contains(pt) and pt.y < rim:
            return "bread"
        if basket.buffer(0.05).contains(pt):
            return "wicker"
        return "clear"

    # ---------------- the scene (mm) ----------------
    ridge = LineString(catmull(RIDGE, n=12))

    def ridge_y(x):
        return ridge.intersection(LineString([(x, 0), (x, 40)])).coords[0][1]

    hill_poly = Polygon(list(ridge.coords) + [(36.0, Y_H + 0.4), (10.5, Y_H + 0.4)]).buffer(0)
    hill_cuts = [LineString([(x, ridge_y(x) - 0.5), (x + 1.4, Y_H + 0.5)]) for x in (21.6, 26.4, 30.6)]
    tents = [tent(*t) for t in TENTS]
    for x, h in RIDGE_TENTS:                 # standing on the ridge: their feet follow the slope
        body, door = tent(x, h * 1.45, ridge_y(x) + 0.6, h + 0.45, 0.2, 0.62)
        tents.append((body.difference(hill_poly), door.difference(hill_poly)))

    def scenery(ctx, fr):
        T = ctx.T
        hc = np.array(fr["hole_c"])
        big = 60
        regs = []
        for i, (a0, a1) in enumerate(zip(SKY_EDGES[:-1], SKY_EDGES[1:])):
            regs.append({"poly": wedge(hc, a0, a1), "role": "sky_a" if i % 2 else "sky_b"})
        regs.append({"poly": T(hill_poly), "role": "hill", "leads": [T(l) for l in hill_cuts]})
        regs.append({"poly": T(box(-big, Y_H, big, big)), "role": "sand_far"})
        regs.append({"poly": T(Polygon([(-big, 28.4), (big, 28.0), (big, big), (-big, big)])), "role": "sand"})
        for body, door in tents:
            regs.append({"poly": T(body), "role": "canvas"})
            # the open door: dark, packed with lead so it etches solid
            x0, y0, x1, y1 = door.bounds
            fill = [T(LineString([(x, y0 - 1), (x, y1 + 1)])) for x in np.arange(x0 + 0.1, x1, 0.2)]
            regs.append({"poly": T(door), "role": "door", "leads": fill})
        return [dict(r, poly=clean(r["poly"])) for r in regs]

    tex = selah_textures(B)

    def stone(pane, ctx):
        """Capital and plinth: lit stone, a little shade on the right end."""
        x0, y0, x1, y1 = pane.bounds
        return hatch(pane.intersection(box(x1 - 0.55, y0 - 1, x1 + 1, y1 + 1)).buffer(-0.1), 0.3, 90)

    def drum(pane, ctx):
        """A drum of the fluted shaft: the flutes as paired lines, shade hatched down the right side."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        cx = ctx.Tp([(PX, 0)])[0][0]
        out = []
        for fx in (-0.45, 0.0):
            out += flat(LineString([(cx + fx, y0), (cx + fx, y1)]).intersection(reg))
        out += hatch(pane.intersection(box(cx + 0.3, y0 - 1, x1 + 1, y1 + 1)).buffer(-0.1), 0.17, 90)
        return out

    def wicker(pane, ctx):
        """Basket weave: short alternating strokes."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.25, y1, 0.32)):
            for x in np.arange(x0 + (0.18 if j % 2 else 0.0), x1, 0.36):
                out += flat(LineString([(x, y), (x + 0.2, y)]).intersection(reg))
        return out

    def bread(pane, ctx):
        """The loaves: plain golden glass (too slim a pane for painted detail)."""
        return []

    def door(pane, ctx):
        return []

    def sand(pane, ctx):
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        r2 = np.random.default_rng(7)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.55)):
            for x in np.arange(x0 + (0.3 if j % 2 else 0.0), x1, 0.6):
                q = Point(x + r2.uniform(-0.15, 0.15), y + r2.uniform(-0.15, 0.15))
                if reg.contains(q):
                    out.append(q.buffer(0.07, 6).exterior)
        return out

    def sand_far(pane, ctx):
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.42)):
            x = x0 - (0.6 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 0.9, y)]).intersection(reg))
                x += 1.4
        return out

    def canvas(pane, ctx):
        """Striped tent canvas: vertical stripes in pairs."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for x in np.arange(x0 + 0.3, x1, 0.9):
            for dx in (0.0, 0.22):
                out += flat(LineString([(x + dx, y0), (x + dx, y1)]).intersection(reg))
        return out

    def hill(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.38, 45)

    tex.update({"stone": stone, "drum": drum, "wicker": wicker, "bread": bread,
                "sand": sand, "sand_far": sand_far, "canvas": canvas, "hill": hill, "door": door})

    return Subject(
        name="selah-flamingo",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=[B["marks"]["eye"]],
        halo=(tuple(np.array(B["marks"]["head_c"]) + [0.6, -0.95]), 2.35),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
