"""Sylvester the Viper - leaving Ireland, fifth century (reverse; front: sylvester-viper).

After Malta, Sylvester emigrated to Ireland to make a fresh start, and was the last snake to leave when
Saint Patrick drove them all into the sea. He took a packed lunch.

The green cliffs of Ireland rise on the left: a grassy top, a rock face in three planes of green glass (the
shadowed side cross-hatched), and on the clifftop a high cross (dark stone, its ring pierced in four
places) beside a round tower with a conical cap and a doorway high up the wall. Sylvester (the shared figure
in _sylvester_viper_common.py: the same head, eye, brow, blush, grin, forked tongue and diamond chain as on
the front), haloed, swims away to the right through the waves in a long S, his head up, looking back up over
his shoulder with the same sheepish face. His tail rises out of the water behind him and hooks over a stick,
holding his bundle up out of the spray: a round spotted kerchief tied to the stick with a dark knot. A low
headland lies far off on the horizon to the right; two rows of wave crests fill the sea below.

Design units are mm on the medallion. The cliff and the far headland are cut by the ring (left and right),
which pins the builder's placement at about 1:1. Y points down.

Generator notes (worked around here, the library is unchanged):
  * The builder searches placements on a 0.15 mm grid, so a part cut by the ring can land up to ~0.1 mm off
    the ring's lead and leave a hairline of glass. A scenery "grout" band along each ring cut, whose own
    boundary lead covers any such gap, closes it whatever the placement.
  * The body below the waterline is hidden by the near sea (Body(hide=...)), so his outline and his
    diamonds stop cleanly at the wave crests.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _sylvester_viper_common import (Body, HeadFrame, blade, body_textures, catmull, clean, doubled, flat, hatch,  # noqa: E402
                                     resample, solid, tidy, viper_head, wedge)

from medallion_lib import Subject  # noqa: E402

C0, HOLE = np.array([17.5, 17.5]), np.array([17.5, 8.6])
RIM = 14.69                      # the cliff and the far headland are cut by the ring here
Y_H = 18.6                       # the sea's horizon
WL = 25.4                        # the water he swims in

# ---- Sylvester, swimming away to the right along the surface in a long S, his head up; his tail rises out
# of the water behind him and holds up the stick of his bundle, to keep his packed lunch dry ----
PATH = [(15.5, 18.7), (15.3, 17.7), (14.4, 17.2), (13.4, 17.6), (12.9, 18.9), (13.0, 20.6), (13.6, 22.2),
        (14.6, 23.6), (16.0, 24.6), (17.8, 24.9), (19.4, 24.0), (20.6, 22.6), (22.0, 21.5), (23.4, 21.6)]
HEAD_AT, HEAD_ANG, HEAD_K = (24.6, 21.1), -16, 1.13
W_BODY, W_NECK, TAIL = 2.85, 2.45, 7.0


def waves_top(y0, amp, per, ph, x0=-1, x1=36):
    """The top of a row of waves: rounded crests with sharp troughs between them."""
    xs = np.linspace(x0, x1, 400)
    return [(x, y0 - amp * np.abs(np.sin((x + ph) * np.pi / per))) for x in xs]


SEA_NEAR = waves_top(WL, 0.8, 3.4, 1.0)     # the wave crests he swims among


def sylvester():
    """Sylvester swimming (mm). Returns (Body, head dict, HeadFrame)."""
    c = catmull(PATH + [HEAD_AT], n=30)
    c2, ss = resample(c, 0.06)
    L = ss[-1]
    w = np.interp(ss, [0, 1.5, 3.2, TAIL, L - 2.0, L], [0.55, 0.8, 1.05, W_BODY, W_NECK, W_NECK])
    H = HeadFrame(HEAD_AT, HEAD_ANG, HEAD_K, 1)
    hd = viper_head(H, gaze=(0.0, -0.18))
    hide = Polygon(SEA_NEAR + [(36, 40), (-1, 40)]).buffer(0)
    B = Body(c2, w, np.linspace(0, 1, len(ss)), head=hd["head"], turns=False, diamonds=(TAIL * 0.9, L - 2.2),
             dlen=1.15, hide=hide)
    return B, hd, H


# ---- the bundle on its stick: a round spotted kerchief, tied to the end of the stick with a dark knot ----
STICK = [(11.9, 19.5), (14.2, 18.4), (16.2, 17.7), (18.1, 17.25)]
SACK_C, SACK_R = (18.1, 19.85), 1.6                # the round sack, hanging under the end of the stick
KNOT_C = (18.15, 17.3)                             # a dark knot tied round the end of the stick
NECK = [(17.45, 18.7), (17.7, 18.0), (18.6, 18.0), (18.85, 18.7)]                 # the gathered cloth below it

# ---- Ireland: green cliffs on the left, a round tower and a high cross on top ----
CLIFF = [(0.0, 15.0), (2.0, 14.7), (4.4, 14.4), (7.0, 14.6), (9.4, 14.4), (10.8, 14.9), (11.6, 16.6), (11.0, 18.4),
         (12.0, 20.4), (11.4, 22.4), (12.4, 24.6), (11.8, 27.0), (12.6, 30.0), (12.0, 34.0), (0.0, 34.0)]
GRASS_LINE = [(-1, 16.6), (2.0, 16.4), (4.4, 16.2), (7.0, 16.5), (9.0, 16.3), (10.6, 16.8), (12.2, 16.4)]
RIDGES = [[(9.0, 16.3), (8.6, 19.6), (9.6, 22.4), (8.8, 26.0), (9.4, 34.0)],
          [(4.4, 16.2), (5.0, 19.0), (4.4, 22.0), (5.2, 26.0), (4.6, 34.0)]]
TOWER = (7.5, 9.1, 14.5, 7.6, 6.3)          # x0, x1, base, top of the wall, tip of the cap
CROSS_C, CROSS_R = (4.9, 11.9), 1.05


def build(style):
    B, hd, H = sylvester()
    sack = Point(*SACK_C).buffer(SACK_R, 64)
    knot = affinity.scale(Point(*KNOT_C).buffer(1.0, 32), 0.75, 0.68)
    stick0 = blade(STICK, [0.95, 0.95, 0.95, 0.9], n=6)
    bundle = unary_union([sack, Polygon(NECK)]).buffer(0.3).buffer(-0.3).difference(knot)
    # notches between the knot, the sack and the stick too narrow for glass are closed into the sack
    both = unary_union([bundle, stick0, knot])
    bundle = clean(unary_union([bundle, both.buffer(0.35).buffer(-0.35).difference(both)]).difference(knot))
    stick0 = stick0.difference(knot)
    stick = stick0.difference(bundle.buffer(-0.01))
    stick = clean(stick.difference(B.sil))                 # it passes behind his tail, curled over it
    # Ireland: the cliff (cut by the ring on the left), its grass cap, and the round tower on top
    rim = Point(*C0).buffer(RIM, 512)
    x0, x1, base, top, tip = TOWER
    tower = box(x0, top, x1, base + 0.3)
    cap = Polygon([(x0 - 0.25, top + 0.05), ((x0 + x1) / 2, tip), (x1 + 0.25, top + 0.05)])
    cliff = clean(Polygon(CLIFF).buffer(0).intersection(rim))
    grass = clean(cliff.intersection(Polygon(GRASS_LINE[::-1] + [(-1, 10), (13, 10)]).buffer(0)))
    tower_up = clean(unary_union([tower.difference(cliff), cap]))
    # a low headland far off on the right horizon; cut by the ring like the cliff, it stops the builder
    # sliding the design sideways, so both meet the ring
    far = clean(Polygon(catmull([(28.6, Y_H + 0.05), (29.6, 17.2), (30.8, 16.7), (32.2, 16.4), (33.6, 16.5)], n=8).tolist()
                        + [(33.6, Y_H + 0.05)]).buffer(0).intersection(rim))
    parts = [clean(unary_union([B.sil, stick, bundle, knot, cliff, tower_up, far]).buffer(0.005).buffer(-0.005))]
    leads = (list(B.leads) + flat(stick.boundary) + flat(bundle.boundary) + flat(knot.boundary) + flat(cap.boundary)
             + flat(tower.boundary.difference(cliff.buffer(-0.01))) + flat(cliff.boundary.intersection(tower.buffer(0.01)))
             + flat(LineString(GRASS_LINE).intersection(cliff)))
    ridges = [LineString(catmull(r, n=8)).intersection(cliff).difference(grass.buffer(0.01)) for r in RIDGES]
    leads += [l for r in ridges for l in flat(r)]
    lit = Polygon(catmull(RIDGES[0], n=8).tolist() + [(14, 34), (14, 10)]).buffer(0)
    shade = Polygon(catmull(RIDGES[1], n=8).tolist() + [(-2, 34), (-2, 10)]).buffer(0)

    def role_of(pt, pane):
        if hd["head"].buffer(-0.05).contains(pt):
            return "v_head"
        if knot.buffer(0.02).contains(pt):
            return "cap"
        if bundle.buffer(0.02).contains(pt):
            return "bundle"
        if B.sil.buffer(0.02).contains(pt):
            return B.role(pt)
        if stick.buffer(0.02).contains(pt):
            return "wood"
        if cap.buffer(0.02).contains(pt):
            return "cap"
        if far.buffer(0.02).contains(pt):
            return "far_land"
        if tower_up.buffer(0.02).contains(pt):
            return "tower"
        if grass.buffer(0.02).contains(pt):
            return "grass"
        if lit.contains(pt):
            return "rock_lit"
        if shade.contains(pt):
            return "rock_dark"
        return "cliff"

    cx, cy = CROSS_C
    cross = unary_union([box(cx - 0.36, cy, cx + 0.36, 14.5), box(cx - 1.35, cy - 0.33, cx + 1.35, cy + 0.33),
                         box(cx - 0.36, cy - 1.5, cx + 0.36, cy + 0.3), Point(cx, cy).buffer(CROSS_R, 48),
                         box(cx - 0.7, 13.9, cx + 0.7, 14.6)])

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.array(fr["hole_c"])
        regs = []
        for i, a in enumerate(np.arange(-90, 270, 24)):
            regs.append({"poly": wedge(hc, a, a + 24), "role": "sky_a" if i % 2 else "sky_b"})
        big = 60
        regs.append({"poly": ctx.T(box(-big, Y_H, big, big)), "role": "sea_far"})
        regs.append({"poly": ctx.T(cross), "role": "cross_stone"})
        # grout: where the land is cut by the ring, the builder's placement grid can leave a hairline of glass
        # between the land's outline and the ring's lead; this band's own fat lead covers it
        band = Point(*fr["c0"]).buffer(fr["ring_r"] + 0.3, 256).difference(Point(*fr["c0"]).buffer(fr["ring_r"] - 0.7, 256))
        for land in (cliff, far):
            regs.append({"poly": ctx.T(land).buffer(0.3).intersection(band), "role": "grout"})
        regs.append({"poly": ctx.T(Polygon(SEA_NEAR + [(36, 40), (-1, 40)])), "role": "sea_near"})
        regs.append({"poly": ctx.T(Polygon(waves_top(28.4, 1.0, 4.6, 2.2) + [(36, 40), (-1, 40)])), "role": "sea_deep"})
        return tidy(regs, fr["avail"], hard=("cross_stone", "grout"))

    tex = body_textures()

    def sea(pane, ctx, pitch=0.42, dash=1.1, gap=0.5):
        """Water: staggered level dashes."""
        reg = pane.buffer(-0.1)
        x0_, y0, x1_, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.25, y1, pitch)):
            x = x0_ - (0.7 if j % 2 else 0.0)
            while x < x1_:
                out += flat(LineString([(x, y), (x + dash, y)]).intersection(reg))
                x += dash + gap
        return out

    def tower_tex(pane, ctx):
        """Coursed stone, and the round tower's doorway high up the wall (dark)."""
        x0_, x1_, base_, top_, _ = TOWER
        door = ctx.T(unary_union([box(x0_ + 0.5, 11.0, x1_ - 0.5, 12.2), Point((x0_ + x1_) / 2, 11.0).buffer(0.3, 16)]))
        reg = pane.buffer(-0.1).difference(door.buffer(0.12))
        return hatch(reg, 0.5, 0) + solid(door.intersection(pane), 0.04)

    def bundle_tex(pane, ctx):
        """The kerchief: red (vertical lines) with white spots, a few folds gathered up into the knot."""
        c = np.array(ctx.Tp([SACK_C])[0])
        top = c + np.array([0.0, -SACK_R * ctx.k * 1.05])
        gathers = [LineString([top + (dx * 0.12, 0.1), top + (dx * 0.75, 1.15)]).intersection(pane.buffer(-0.18))
                   for dx in (-1.0, 1.0)]
        reg = pane.buffer(-0.1).difference(unary_union(gathers).buffer(0.12))
        spots = []
        x0_, y0, x1_, y1 = pane.bounds
        for j, y in enumerate(np.arange(c[1] - 0.2, y1 - 0.3, 0.95)):
            for x in np.arange(x0_ + (0.5 if j % 2 else 1.0), x1_, 1.0):
                sp = Point(x, y).buffer(0.26, 16)
                if pane.buffer(-0.2).contains(sp):
                    spots.append(sp)
        out = [LineString(sp.exterior.coords) for sp in spots]
        out += [d for l in gathers for g in flat(l) for d in doubled(g, 0.05)]
        free = reg.difference(unary_union([sp.buffer(0.1) for sp in spots])) if spots else reg
        return out + hatch(free, 0.36, 90)

    def cross_tex(pane, ctx):
        """The high cross: dark stone, the four openings of its ring left clear."""
        c = np.array(ctx.Tp([CROSS_C])[0])
        holes = []
        for a in (45, 135, 225, 315):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            holes.append(Point(*(c + d * 0.62 * ctx.k)).buffer(0.2 * ctx.k, 16))
        return solid(pane.buffer(0.02).difference(unary_union(holes)), step=0.04)

    tex.update({"sea_far": lambda p, c: sea(p, c, 0.4, 1.4, 0.6), "sea_near": lambda p, c: sea(p, c, 0.45, 1.0, 0.6),
                "sea_deep": lambda p, c: hatch(p.buffer(-0.08), 0.4, 0),
                # the green cliffs: the grass cap dense green, the rock face in lighter green planes, the shadowed
                # plane cross-hatched
                "grass": lambda p, c: hatch(p.buffer(-0.08), 0.32, 45), "cliff": lambda p, c: hatch(p.buffer(-0.08), 0.46, 45),
                "tower": tower_tex, "cap": lambda p, c: solid(p.buffer(0.02), 0.04),
                "cross_stone": cross_tex, "bundle": bundle_tex,
                "rock_lit": lambda p, c: hatch(p.buffer(-0.12), 0.8, 45),
                "far_land": lambda p, c: hatch(p.buffer(-0.08), 0.42, 45), "grout": lambda p, c: solid(p, 0.04),
                "rock_dark": lambda p, c: hatch(p.buffer(-0.08), 0.32, 45) + hatch(p.buffer(-0.08), 0.32, -45),
                "wood": lambda p, c: hatch(p.buffer(-0.1), 0.3, -22, 0.3)})
    return Subject(
        name="sylvester-viper-ireland",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=hd["details"],
        halo=(tuple(H(1.7, -0.3)), 3.4),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
