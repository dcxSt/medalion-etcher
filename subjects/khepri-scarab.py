"""Khepri the Scarab - "Sun, stand thou still upon Gibeon" (Joshua 10:12-13).

The Egyptians believed a scarab rolled the sun across the sky every day, and Khepri never
corrected them, because it was true. On the day Joshua commanded the sun to stand still
upon Gibeon, Khepri dug in his heels and held it for a whole day, which put his back out
for a century.

The hole is the sun. Khepri stands on his head on the hilltop of Gibeon the way a dung
beetle braces against its ball, his back to us (as on a scarab amulet), and holds the sun
still with his two long hind legs, their feet pressed flat against its rim. His middle legs
are braced wide on the brow of the hill and his toothed front legs are dug into the rock;
his halo is round his head, down by the ground. A black, glossy beetle: cross-hatched wing
cases with painted glints, a six-toothed head shield.

Round him: the sun's rays in wedges, and the moon over the valley of Aijalon in the left
shoulder (Joshua 10:12). Far below, beyond the brow, the valley floor and the hills of Judah
on a level horizon; the two armies show only as spears and a swallowtail banner on each side.
The hilltop in front is broken into boulders, lit on the left and shaded on the right.

Pinned layout: the design is drawn in mm. Two feet pressed on the sun and his front feet on
the ring hold the builder at 1:1 (it lands at k ~ 1.01), so the feet stay on the sun's rim;
check_pin() warns if that ever drifts. The beetle himself is in _khepri_scarab_common.py.
"""
import os
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union, voronoi_diagram

sys.path.insert(0, os.path.dirname(__file__))
from _khepri_scarab_common import (Beetle, Pose, check_pin, hatch_lines, jointed, limits, on_sun,  # noqa: E402
                                   rim_foot, spines)
from medallion_lib import Subject, polys  # noqa: E402

MID = 17.5                    # the design is symmetric about this line
Y_HOR = 21.6                  # far horizon
Y_BROW = 26.25                # the brow of the hilltop he stands on


def mx(pts):
    return [(2 * MID - x, y) for x, y in pts]


def merge_slivers(items, avail, min_w=0.9):
    """Clip rock faces to what shows, then fold every visible piece thinner than min_w (mm), or
    smaller than 1 mm^2, into the neighbour it shares the longest edge with (no slivers by the legs)."""
    items = [[c, r] for p, r in items for c in polys(p.intersection(avail).buffer(0)) if c.area > 0.01]
    changed = True
    while changed:
        changed = False
        for i, (p, r) in enumerate(items):
            if not p.buffer(-min_w / 2).is_empty and p.area > 1.0:
                continue
            shared = [(p.buffer(0.08).intersection(q).area, j) for j, (q, _) in enumerate(items) if j != i]
            if not shared:
                continue
            a, j = max(shared)
            if a <= 1e-4:
                continue
            items[j][0] = unary_union([items[j][0], p.buffer(0.01)]).buffer(0)
            del items[i]
            changed = True
            break
    return items


def build(style):
    lim = limits(style)
    B = Beetle(Pose((MID, 24.3), s=1.03))
    cx = B.coxa

    # ------------------------------------------------------------------ legs (right side; the left mirrors it)
    # straight segments with sharp joints; 0.375 mm wide so, with the 0.45 mm outline, the lead fill
    # packs solid with no centre hairline
    W = 0.375
    hind = [tuple(cx["hind"]), (24.9, 19.9), on_sun(lim, 47)]          # up to the sun
    mid = [tuple(cx["mid"]), (25.3, 22.5), (26.5, 26.3)]                # braced on the brow
    front = [tuple(cx["front"]), (23.0, 28.3), (24.5, 30.12)]           # dug into the rock, on the ring
    parts = [B.body]
    for pts, ws, (seg, side, fs, size) in [(hind, [W, W, 0.32], (1, 1, [0.3, 0.55], 0.45)),
                                           (mid, [W, W, 0.28], (1, -1, [0.35, 0.65], 0.42)),
                                           (front, [W, W, 0.3], (1, -1, [0.2, 0.6], 0.62))]:
        for P_, sgn in ((pts, 1), (mx(pts), -1)):
            parts.append(jointed(P_, ws))
            parts += spines(P_[seg], P_[seg + 1], side * sgn, fs, size)   # front tibiae: digging teeth
    parts += [rim_foot(lim, 47, 62), rim_foot(lim, 180 - 47, 180 - 62)]  # the feet flat on the sun

    def role_of(pt, pane):
        if B.head.buffer(0.02).contains(pt) and not B.pronotum.contains(pt):
            return "dark"
        return "glossy"

    # ------------------------------------------------------------------ the scene (mm)
    def scenery(ctx, fr):
        check_pin(ctx, "khepri-scarab")
        big = 60
        regs = []
        hc = np.asarray(fr["hole_c"])

        def wedge(a0, a1):
            a = np.radians(np.linspace(a0, a1, 16))
            return Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a])

        # the sun's rays: wedges round the hole, symmetric; no edge runs along a leg
        edges = sorted(e % 360 for e in [-90, -66, -42, -18, 6, 30, 150, 174, 198, 222, 246])
        for i, a0 in enumerate(edges):
            a1 = edges[(i + 1) % len(edges)] + (360 if i + 1 == len(edges) else 0)
            regs.append({"poly": wedge(a0, a1), "role": "ray" if i % 2 == 0 else "sky_b"})

        # the hills of Judah on the far horizon (feet kept clear of the hind legs)
        def ridge(pts):
            return Polygon(pts + [(pts[-1][0], Y_HOR + 0.5), (pts[0][0], Y_HOR + 0.5)]).buffer(0)
        regs.append({"poly": ridge([(-2, Y_HOR), (3.6, 19.5), (5.5, 20.3), (7.6, 19.1), (9.5, Y_HOR)]), "role": "hills"})
        regs.append({"poly": ridge([(25.5, Y_HOR), (27.4, 19.1), (29.5, 20.3), (31.4, 19.5), (37, Y_HOR)]),
                     "role": "hills"})

        # the valley of Aijalon, far below
        regs.append({"poly": Polygon([(-big, Y_HOR), (big, Y_HOR), (big, big), (-big, big)]), "role": "valley"})

        # the hilltop of Gibeon: a level, gently broken brow; boulders (Voronoi cells), lit on the
        # left, shaded on the right
        brow = [(-2, Y_BROW + 0.15), (2.5, Y_BROW - 0.15), (5.5, Y_BROW + 0.2), (9.0, Y_BROW - 0.1),
                (12.5, Y_BROW + 0.1), (17.5, Y_BROW - 0.05), (22.5, Y_BROW + 0.1), (26.0, Y_BROW - 0.1),
                (29.5, Y_BROW + 0.2), (32.5, Y_BROW - 0.15), (37, Y_BROW + 0.15)]
        summit = Polygon(brow + [(37, big), (-2, big)]).buffer(0)
        seeds = [(3.6, 28.4), (7.4, 27.6), (6.4, 31.0), (11.6, 29.4),
                 (31.4, 28.4), (27.6, 27.6), (28.6, 31.0), (23.4, 29.4), (17.5, 33.0)]
        cells = voronoi_diagram(MultiPoint(seeds), envelope=Polygon([(-20, 0), (55, 0), (55, 60), (-20, 60)]))
        rocks = []
        for cell in cells.geoms:
            piece = cell.intersection(summit)
            if not piece.is_empty:
                rocks.append((piece, "rock" if piece.centroid.x < MID - 0.5 else "rock_shade"))
        for piece, role in merge_slivers(rocks, fr["avail"]):
            regs.append({"poly": piece, "role": role})

        # the armies far below the brow: the spears of the ranks and a swallowtail banner in each
        # host (thin all-lead regions: they etch as solid strokes)
        def stick(p0, p1, w=0.22):
            return {"poly": shapely.set_precision(LineString([p0, p1]).buffer(0.005, cap_style="flat"), 0.001),
                    "role": "pole", "lead_mm": w}

        def spear(x, h, lean):
            foot = np.array([x, Y_BROW + 0.3]); tip = foot + np.array([lean, -h])
            d = (tip - foot) / np.linalg.norm(tip - foot); n = np.array([-d[1], d[0]])
            head = Polygon([tuple(tip + d * 0.5), tuple(tip + n * 0.17), tuple(tip - d * 0.05), tuple(tip - n * 0.17)])
            return [stick(tuple(foot), tuple(tip)), {"poly": head, "role": "pole", "lead_mm": 0.2}]

        def standard(x, h, fly):
            top = (x, Y_BROW - h)
            f = Polygon([(x, top[1] + 0.25), (x + fly * 2.0, top[1] + 0.4), (x + fly * 1.45, top[1] + 0.95),
                         (x + fly * 2.0, top[1] + 1.5), (x, top[1] + 1.65)]).buffer(0)
            knob = Point(x, top[1] - 0.05).buffer(0.2, 12)
            return [stick((x, Y_BROW + 0.3), top, 0.26), {"poly": knob, "role": "pole", "lead_mm": 0.4},
                    {"poly": f, "role": "banner"}]

        for x, h, lean in [(4.4, 1.9, -0.2), (5.5, 2.3, 0.3), (7.1, 2.0, 0.05)]:
            regs += spear(x, h, lean)
        regs += standard(6.6, 4.1, -1)
        for x, h, lean in [(27.9, 2.0, -0.05), (29.5, 2.3, -0.3), (30.6, 1.9, 0.2)]:
            regs += spear(x, h, lean)
        regs += standard(28.4, 4.1, 1)

        # the moon over the valley of Aijalon, in the left shoulder
        moon = Point(6.5, 11.8).buffer(2.35, 96).difference(Point(7.65, 11.05).buffer(2.05, 96))
        regs.append({"poly": moon, "role": "moon"})
        return regs

    # ------------------------------------------------------------------ painted textures (mm)
    def t_ray(pane, ctx):
        """Sunlight: fine streaks straight out from the sun."""
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        return [LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, 140, endpoint=False)]

    def t_valley(pane, ctx):
        """Fields far below: rows of short dashes."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.5)):
            x = x0 - (0.6 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 0.6, y)]).intersection(reg))
                x += 1.3
        return out

    srng = np.random.default_rng(7)

    def t_rock(pane, ctx):
        """Sunlit rock: a sparse grain of small stipples."""
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.62)):
            for x in np.arange(x0 + (0.36 if j % 2 else 0), x1, 0.72):
                q = Point(x + srng.uniform(-0.15, 0.15), y + srng.uniform(-0.15, 0.15))
                if reg.contains(q):
                    out.append(q.buffer(0.06, 6).exterior)
        return out

    return Subject(
        name="khepri-scarab",
        parts=parts,
        leads=B.leads(),
        role_of=role_of,
        halo=(tuple(B.head_c), 4.8),
        scenery=scenery,
        sky_rays=0,                   # the scene brings its own sunburst
        textures={"ray": t_ray, "valley": t_valley, "rock": t_rock,
                  "rock_shade": lambda p, c: hatch_lines(p.buffer(-0.1), 0.36, -60),
                  "hills": lambda p, c: hatch_lines(p.buffer(-0.1), 0.42, 45),
                  "banner": lambda p, c: hatch_lines(p.buffer(-0.08), 0.3, 90),
                  "glossy": lambda p, c: B.glossy(c, p), "pole": lambda p, c: []},
        # "moon" is not a style role or texture, so it renders as clear glass
    )
