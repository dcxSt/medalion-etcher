"""Lucia the Firefly - the catacombs of Syracuse.

When the young Lucy of Syracuse carried bread to the Christians hiding in the catacombs, she
wore a wreath of candles on her head to keep her hands free; the candles were Lucia's idea, and
so was the light in the narrowest tunnels, which she supplied herself.

Lucia flies right, down a catacomb passage dug in the tufa under Syracuse, haloed: a slim dark
firefly (the shared beetle of _lucia_firefly_common.py: pronotum shield with its pale rim and dark
spot, long black wing cases with pale edges, hind wing raised, small head and eye, thread antennae)
with her lantern blazing at her tail in a starburst of glow that lights the passage. She carries
the bread for the hidden Christians: a wicker basket (a diamond lattice, as on the bread baskets of
the Tabgha mosaic) with three round loaves, scored, hanging by its handle from her middle feet.

The passage: three round stone arches (clear glass ribs) recede to a vanishing point behind her,
the walls and vault between them pale lit tufa (a sparse stipple), the burial niches (loculi) cut
into the walls in two tiers, dark glass; the far passage beyond the first arch is dark glass, and
its floor runs away to the vanishing point.

Pinned layout: Lucia and the basket are drawn in mm for a 1:1 placement (POS/SIZE are the
builder's own fit, baked in; the basket is sized in mm), and the passage is drawn directly in mm
round VP. check_pin() warns if the builder's placement ever drifts from that. Scenery goes through
resolve() (folds slivers away) and flatten() (one snapped grid, so GEOS stays happy).
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
from _lucia_firefly_common import (Pose, check_pin, crosshatch, firefly_role, firefly_textures,  # noqa: E402
                                   flatten, hatch_lines, make_firefly, resolve, snap)

from medallion_lib import Subject, catmull, flat  # noqa: E402

POS, TILT, SIZE = (19.723, 21.569), 12.0, 0.8469   # her wing hinge (mm), nose-up tilt (deg), scale: the 1:1 fit
VP = np.array([17.5, 19.0])          # the passage's vanishing point (behind her)
FRAMES = [8.0, 12.3, 16.2]           # the passage's round-arched profile at three depths (radius, mm)
FLOOR_K = 1.15                       # floor depth below the springing, per mm of radius
TIERS = [(0.1, 0.4), (0.56, 0.86)]   # loculi: two tiers up the wall (0 = floor, 1 = springing line)
RIB = 0.95                           # the width of each arch rib (mm)
BASKET_W, BASKET_H, HANDLE_H = 7.2, 3.0, 2.7   # the bread basket: width, depth, handle above the rim (mm)
BURST_R = 7.5                        # the glow round her lantern


def frame_poly(r):
    """The passage's profile at radius r: a round arch on straight walls down to the floor."""
    th = np.linspace(np.pi, 0, 60)
    arc = [(VP[0] + r * np.cos(t), VP[1] - r * np.sin(t)) for t in th]
    return Polygon([(VP[0] - r, VP[1] + FLOOR_K * r)] + arc + [(VP[0] + r, VP[1] + FLOOR_K * r)])


def build(style):
    F = make_firefly("carry", Pose(POS, angle=TILT, s=SIZE))
    gx, gy = F["grip"]

    # ---------------- the basket of loaves, hanging from her middle feet by its handle (sizes in mm)
    bw = BASKET_W / 2
    rim_y = gy + HANDLE_H
    basket = Polygon([(gx - bw, rim_y), (gx + bw, rim_y), (gx + bw - 0.6, rim_y + BASKET_H),
                      (gx - bw + 0.6, rim_y + BASKET_H)]).buffer(0.45, join_style=1).buffer(-0.45, join_style=1)
    RIM_H = 0.9
    rim_band = box(gx - 9, rim_y, gx + 9, rim_y + RIM_H).intersection(basket)
    # three round loaves, the middle one in front of the other two
    loaf_g = [Point(x, rim_y + 0.15).buffer(r, 48).difference(box(-99, rim_y + 0.15, 99, 99))
              for x, r in [(gx - 1.75, 1.0), (gx + 1.75, 1.0), (gx, 1.15)]]
    loaves = unary_union(loaf_g)
    hx = bw - 0.2                                         # the handle rises from the rim's ends
    handle_c = [(gx - hx, rim_y + 0.2), (gx - hx - 0.05, rim_y - 0.9), (gx - hx * 0.6, gy + 0.45),
                (gx, gy + 0.05), (gx + hx * 0.6, gy + 0.45), (gx + hx + 0.05, rim_y - 0.9), (gx + hx, rim_y + 0.2)]
    handle = LineString(catmull(handle_c, n=10)).buffer(0.17)   # thin: it etches as one solid stroke

    parts = F["parts"] + [basket, loaves, handle]
    leads = F["leads"] + [LineString([(gx - 9, rim_y + RIM_H), (gx + 9, rim_y + RIM_H)]).intersection(basket)]
    chord_y = rim_y + 0.15
    leads += flat(LineString([(gx - 9, chord_y), (gx + 9, chord_y)]).intersection(basket))   # the loaves sit on the rim
    arc = loaf_g[2].exterior.difference(box(-99, chord_y - 0.02, 99, 99))           # the middle loaf in front
    leads += flat(arc.intersection(unary_union(loaf_g[:2]).buffer(0.01)))

    def role_of(pt, pane):
        if loaves.buffer(0.02).contains(pt) and not basket.contains(pt):
            return "loaf"
        if rim_band.buffer(0.02).contains(pt):
            return "rim"
        if basket.buffer(0.02).contains(pt):
            return "wicker"
        return firefly_role(F, pt)

    # ---------------- the catacomb passage (mm)
    def scenery(ctx, fr):
        check_pin(ctx, "lucia-firefly")
        regs = [{"poly": Point(17.5, 17.5).buffer(20), "role": "deep"}]
        # the floor of the passage beyond the first arch, running away to the vanishing point
        r0 = FRAMES[0]
        regs.append({"poly": Polygon([tuple(VP), (VP[0] - r0, VP[1] + FLOOR_K * r0), (VP[0] + r0, VP[1] + FLOOR_K * r0)]),
                     "role": "floor"})
        # between each pair of arches: the vault, the two walls with their loculi, the floor
        frames = [frame_poly(r) for r in FRAMES]
        for i in range(len(frames) - 1, 0, -1):
            band = frames[i].difference(frames[i - 1])
            r0, r1 = FRAMES[i - 1], FRAMES[i]
            regs.append({"poly": band.intersection(box(-99, -99, 99, VP[1])), "role": "vault"})
            floor = band.intersection(Polygon([tuple(VP), (VP[0] - 60, VP[1] + 60 * FLOOR_K),
                                               (VP[0] + 60, VP[1] + 60 * FLOOR_K)]))
            for side in (-1, 1):
                wall = band.intersection(box(-99, VP[1], 99, 99)).difference(floor)
                wall = wall.intersection(box(-99, -99, VP[0], 99) if side < 0 else box(VP[0], -99, 99, 99))
                regs.append({"poly": wall, "role": "wall"})
                m = 0.14 * (r1 - r0)
                xa, xb = r0 + RIB + m, r1 - m
                for t0, t1 in TIERS:                      # each loculus converges on the vanishing point
                    e0, e1 = np.array([side, FLOOR_K * (1 - t0)]), np.array([side, FLOOR_K * (1 - t1)])
                    regs.append({"poly": Polygon([tuple(VP + e1 * xa), tuple(VP + e1 * xb),
                                                  tuple(VP + e0 * xb), tuple(VP + e0 * xa)]), "role": "loculus"})
            regs.append({"poly": floor, "role": "floor"})
        # the arch ribs: plain dressed stone, from the floor up behind the collar
        for r in FRAMES[:-1]:
            rib = frame_poly(r + RIB).difference(frame_poly(r)).difference(box(-99, VP[1] + FLOOR_K * r, 99, 99))
            regs.append({"poly": rib, "role": "rib"})
        for r in regs:
            r["poly"] = snap(r["poly"])
        regs = resolve(regs, fr["avail"], sticky=("rib", "loculus"), min_r=0.42, min_area=0.6)
        return flatten(regs, fr["avail"])

    # ---------------- painted textures (mm)
    def t_tufa(pane, ctx):
        """The soft tufa the catacombs are dug in, lit by her lantern: a sparse grain of stipples."""
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(abs(x0 * 100 + y0 * 37)))
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.6)):
            for x in np.arange(x0 + (0.35 if j % 2 else 0), x1, 0.7):
                q = Point(x + rng.uniform(-0.15, 0.15), y + rng.uniform(-0.15, 0.15))
                if reg.contains(q):
                    out.append(LineString(q.buffer(0.06, 6).exterior.coords))
        return out

    def t_wicker(pane, ctx):
        """Woven wicker: a diamond lattice of withies."""
        reg = pane.buffer(-0.12)
        return hatch_lines(reg, 0.5, 58) + hatch_lines(reg, 0.5, -58)

    def t_loaf(pane, ctx):
        """A round loaf, its crust scored: a short cross on the middle loaf, a slash on the others."""
        reg = pane.buffer(-0.22)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = reg.bounds
        cx, cy = (x0 + x1) / 2, y0 + 0.55 * (y1 - y0)
        h = min(0.3 * (x1 - x0), 0.5)
        out = flat(LineString([(cx - h, cy), (cx + h, cy)]).intersection(reg))
        if x1 - x0 > 1.6:
            out += flat(LineString([(cx, cy - h), (cx, cy + h)]).intersection(reg))
        return out

    tex = firefly_textures(F)
    tex.update({
        "deep": lambda p, c: crosshatch(p.buffer(-0.07), 0.36),        # the dark far passage
        "loculus": lambda p, c: crosshatch(p.buffer(-0.07), 0.3),      # the dark burial niches
        "vault": t_tufa,
        "wall": t_tufa,
        "floor": lambda p, c: hatch_lines(p.buffer(-0.08), 0.4, 0),
        "rib": lambda p, c: [],                                        # clear: dressed stone
        "wicker": t_wicker,
        "rim": lambda p, c: hatch_lines(p.buffer(-0.08), 0.3, 90),     # the plaited rim
        "loaf": t_loaf,
    })
    return Subject(name="lucia-firefly", parts=parts, leads=leads, role_of=role_of, eyes=F["eyes"],
                   halo=(F["halo_c"], F["halo_r"] * 0.94), textures=tex, scenery=scenery, sky_rays=0)
