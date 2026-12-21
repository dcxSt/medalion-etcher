"""Unicornus the Narwhal - "Will the unicorn be willing to serve thee?" (Job 39:9-10, KJV).

The King James Bible mentions the unicorn nine times, and in every case the creature meant was
Unicornus, who was asked by Job whether he would serve a farmer and abide by his crib, or harrow
the valleys after him; he would not.

An Arctic sea under a sky of light. Unicornus surges up out of the water facing left, haloed, his long
spiral tusk raised high, his nose in the air and his eyes shut: no, thank you. Right under his nose
an empty ox yoke floats on the surface, adrift and tilted: a hewn beam with its two U-bows hanging
solid black into the water. Behind it, on the far shore to the left, the farmer's ploughed field
(furrows running toward us) and his barn; on the right, beyond the narwhal's back, a tall faceted
iceberg, its sheer cliff lit (clear glass with crevasses) and its stepped flank in shadow (blue). His
tail curls round under him and the flukes lie flat on the water behind; the sea deepens in bands
toward the bottom of the window.

The narwhal comes from _unicornus_narwhal_common.py (the reverse uses the same figure). The plough of
the brief is left out: at this size it read as a stick and a lump, and the barn and furrows already
say "farm". Design units are mm on the medallion, pinned at ~1:1: the narwhal spans the window from the
tip of his tusk (ring, upper left) to the tip of his flukes (ring, right), so the builder cannot scale
him up (re-check the build's scale if the outline or NS/NX/NY change). The
sky is drawn as scenery wedges from the hole (sky_rays=0), their edges placed clear of the spire, the
tusk's tip and the barn. Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _unicornus_narwhal_common import (catmull, clean, hatch, narwhal, narwhal_role,  # noqa: E402
                                       narwhal_textures, place)
from medallion_lib import Subject, flat, tube  # noqa: E402

NS, NX, NY = 0.85, 18.53, 25.98       # the narwhal: scale, and where his local origin lands (mm); mirrored
Y_H = 21.6                           # the sea's surface = the horizon (level)
SKY_EDGES = [-60, -26, -2, 20, 44, 68, 92, 116, 140, 164, 188, 210, 240]   # sky wedges (deg, from the hole)
YOKE_C, YOKE_W, YOKE_TILT = (8.3, Y_H + 0.4), 7.2, -6.0   # the yoke: middle of its beam (afloat), length, tilt


def yoke_shapes(c, w, tilt=0.0):
    """A double ox yoke, side view: a hewn wooden beam, gently arched, squared at the ends, with two neck
    hollows underneath; two deep U-bows (straight arms, round bottoms, solid black) hang from the hollows.
    w = its length; tilted by `tilt` degrees (clockwise). Returns (beam, [bows])."""
    cx, cy = c
    h = w / 2
    q = w / 7.8                                                    # hollows and bows scale with the length
    a = np.radians(tilt)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def P(pts):
        return [tuple(np.array([cx, cy]) + R @ np.array(q_)) for q_ in pts]
    top = [(-h, -0.8), (-h + 0.35, -1.0), (-1.6 * q, -1.22), (0.0, -1.34), (1.6 * q, -1.22), (h - 0.35, -1.0), (h, -0.8)]
    bot = [(h, 0.0), (h - 0.6, 0.12)]
    for sx in (1, -1):
        hol = [(2.95, -0.02), (2.5, -0.2), (2.0, -0.26), (1.5, -0.2), (1.05, -0.02)]
        bot += [(sx * x * q, y) for x, y in (hol if sx == 1 else hol[::-1])]
        if sx == 1:
            bot += [(0.55 * q, 0.26), (0.0, 0.34), (-0.55 * q, 0.26)]
    bot += [(-h + 0.6, 0.12), (-h, 0.0)]
    beam = Polygon(P(top + bot)).buffer(0.12, join_style="round").buffer(-0.12, join_style="round")
    bows = []
    for bx in (-2.0 * q, 2.0 * q):
        aa = 0.95 * q                                             # half the bow's width (centre line)
        cl = [(bx - aa, -0.6), (bx - aa, 0.4), (bx - aa, 1.5)] + \
             [(bx - aa * np.cos(t), 1.5 + aa * np.sin(t)) for t in np.linspace(0.3, np.pi - 0.3, 7)] + \
             [(bx + aa, 1.5), (bx + aa, 0.4), (bx + aa, -0.6)]
        bows.append(tube(P(catmull(cl, n=6)), 0.42, 0.42, n_per_unit=10))     # thin: the outline etches it solid
    return beam, bows


def build(style):
    N = place(narwhal("decline", flow_pitch=0.42 / NS), NS, NX, NY, mirror=True)
    beam, bows = yoke_shapes(YOKE_C, YOKE_W, YOKE_TILT)
    # the yoke floats right under his nose, its right end tucked behind his chin (he is in front of it)
    yoke = clean(unary_union([beam] + bows).difference(N["sil"]))
    beam = clean(beam.difference(N["sil"]))

    parts = [N["sil"], yoke]
    leads = list(N["leads"]) + [beam.exterior.difference(N["sil"].buffer(0.02)), N["sil"].exterior]

    def role_of(pt, pane):
        if yoke.buffer(0.05).contains(pt):
            return "wood"
        return narwhal_role(N, pt) or "clear"

    def scenery(ctx, fr):
        T = ctx.T

        def below(y, amp, wl, ph):
            """Everything under a long, low swell at height y (the sea's deeper bands)."""
            xs = np.linspace(-5, 40, 200)
            return Polygon(list(zip(xs, y + amp * np.sin(2 * np.pi * xs / wl + ph))) + [(40, 45), (-5, 45)])
        # the sky: wedges of light from the hole, glowing arcs and streaks in turn (no level hatching, so the
        # blue shadow of the ice stands out); the edges are placed clear of the spire, the tusk tip and the barn
        hc = np.asarray(fr["hole_c"])
        regs = []
        for i, (lo, hi) in enumerate(zip(SKY_EDGES[:-1], SKY_EDGES[1:])):
            a = np.radians(np.linspace(lo, hi, 16))
            regs.append({"poly": Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a]),
                         "role": "glow" if i % 2 else "streak"})
        regs += [{"poly": T(box(-5, Y_H, 40, 45)), "role": "sea"},
                {"poly": T(below(26.0, 0.35, 9.0, 0.6)), "role": "sea_deep"},
                {"poly": T(below(29.6, 0.3, 8.0, 2.2)), "role": "sea_deeper"}]
        # the Arctic on the right: one bold iceberg, a sheer lit cliff on the left, a table top, a spire,
        # and shadowed facets stepping down to the right (it runs on behind the ring)
        pts = [(17.6, Y_H), (18.4, 19.4), (19.9, 18.6), (21.0, 16.2), (22.4, 15.2), (24.6, 14.6), (25.6, 12.2),
               (26.6, 10.0), (27.4, 11.6), (28.6, 12.2), (29.8, 14.4), (31.0, 15.0), (33.5, 16.5), (34, Y_H)]
        berg = Polygon(pts).buffer(0)
        r1 = LineString([(26.6, 10.0), (26.4, 13.2), (27.1, 16.8), (26.7, Y_H + 0.3)])
        r2 = LineString([(22.4, 15.2), (22.8, 17.8), (22.5, Y_H + 0.3)])
        lit = Polygon(list(r1.coords) + [(14, Y_H + 0.3), (14, 8)]).buffer(0).intersection(berg)
        regs.append({"poly": T(clean(berg.difference(lit))), "role": "ice_shadow"})
        regs.append({"poly": T(clean(lit)), "role": "ice_lit", "leads": [T(r2)]})
        # the farm on the far shore, on the left: a level bank of ploughed field (its furrows run toward
        # us, fanning out from far away) and a little barn
        bank = Polygon(catmull([(-2.0, 18.7), (3.0, 18.5), (7.0, 18.8), (9.6, 19.3), (11.4, 19.9), (13.5, 20.6)], n=10).tolist()
                       + [(13.5, Y_H + 0.3), (-2, Y_H + 0.3)]).buffer(0)
        vp = np.array([6.5, 4.0])
        furrows = []
        for xb in np.arange(4.4, 9.5, 1.6):
            d = np.array([xb, Y_H + 0.5]) - vp
            furrows.append(LineString([tuple(vp + d * 0.78), (xb, Y_H + 0.5)]))
        regs.append({"poly": T(clean(bank)), "role": "field", "leads": [T(f) for f in furrows]})
        barn = Polygon([(3.4, 18.9), (3.4, 16.7), (4.0, 15.6), (5.4, 14.9), (6.8, 15.6), (7.4, 16.7), (7.4, 18.9)])
        door = box(4.6, 17.0, 6.2, 18.9)
        regs.append({"poly": T(barn), "role": "barn"})
        regs.append({"poly": T(door), "role": "barn_door"})
        return regs

    def sea(pane, ctx):
        """The sea: staggered level dashes (deeper bands add blue hatching)."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.45)):
            x = x0 - (0.7 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 1.1, y)]).intersection(reg))
                x += 1.6
        return out

    def ice_lit(pane, ctx):
        """Sunlit ice: clear glass, with a few fine crevasses running down from the top edge."""
        reg = pane.buffer(-0.18)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for i, x in enumerate(np.arange(x0 + 0.7, x1 - 0.3, 0.75)):
            v = LineString([(x, y0 - 1), (x - 0.15, y1 + 1)]).intersection(reg)
            for g in flat(v):
                top = min(g.coords, key=lambda c: c[1])
                ln = 0.9 + 0.7 * ((i * 7) % 3)                       # crevasses of a few lengths, from the top
                out += flat(LineString([top, (top[0] - 0.12 * ln / 1.6, top[1] + ln)]).intersection(reg))
        return [g for g in out if g.length > 0.3]

    textures = narwhal_textures(N)
    textures.update({
        "wood": lambda p, c: hatch(p.buffer(-0.1), 0.35, 0),
        "sea": sea,
        "field": lambda p, c: hatch(p.buffer(-0.1), 0.4, 45),
        "ice_shadow": lambda p, c: hatch(p.buffer(-0.1), 0.36, 0),
        "ice_lit": ice_lit,
        "glow": lambda p, c: [g for r in np.arange(7.4, 30, 0.5)
                              for g in flat(Point(*c.hole_c).buffer(r, 200).exterior.intersection(p.buffer(-0.1)))
                              if g.length > 0.15],
        "streak": lambda p, c: [g for a in np.linspace(0, 2 * np.pi, 220, endpoint=False)
                                for g in flat(LineString([tuple(c.hole_c), tuple(np.asarray(c.hole_c) + 40 * np.array([np.cos(a), np.sin(a)]))]).intersection(p.buffer(-0.12)))
                                if g.length > 0.2],
        "barn": lambda p, c: hatch(p.buffer(-0.1), 0.36, 90),
        "barn_door": lambda p, c: [l for l in [LineString([(p.bounds[0], p.bounds[1]), (p.bounds[2], p.bounds[3])]),
                                               LineString([(p.bounds[0], p.bounds[3]), (p.bounds[2], p.bounds[1])])]
                                   for l in flat(l.intersection(p.buffer(-0.12)))],
        "sea_deep": lambda p, c: sea(p, c) + hatch(p.buffer(-0.1), 0.9, 0),
        "sea_deeper": lambda p, c: hatch(p.buffer(-0.1), 0.45, 0),
    })

    r, d, n = N["tusk_axis"]
    return Subject(
        name="unicornus-narwhal",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[N["mouth"]] + N["lid_shut"],          # eyes shut, nose in the air: no, thank you
        eyes=[],
        halo=(N["halo_c"], 3.6),
        avoid=[LineString([tuple(r), tuple(r + d * N["tusk_len"])])],
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
