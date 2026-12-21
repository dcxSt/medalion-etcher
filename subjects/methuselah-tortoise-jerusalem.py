"""Methuselah the Tortoise - arriving at the New Jerusalem (reverse of methuselah-tortoise).

He set out for the New Jerusalem the moment it was promised and expects to arrive, by his own
calculation, just after it opens. Here he has: very late, and very pleased.

The hole is a gate of the holy city, "every several gate was of one pearl" (Revelation 21:21):
round, set in a wall built in courses of precious stones (cut lozenges on gold, coloured
blocks), battlements along its top and the light of the city shining over it. The river of
life, "clear as crystal", comes out from under the gate and runs down to the rim. Methuselah,
the tortoise of the front (same figure, shared module), haloed, has stopped at its bank,
stretched out his old neck and is drinking, eyes shut in contentment. On the far bank stands
the tree of life with its fruit, pomegranates (Revelation 22:2). Outside the gate, a millefleur
meadow: small clear flowers on green glass.

The tree is a subject part on purpose: it balances the group, so the builder's centring leaves
the tortoise left of the gate and the river can be seen leaving it. The wall and the gate belong
to the frame, so they are drawn in absolute mm; the river's course and everything tied to the
figures go through ctx.Tp, so they follow wherever the builder places the group. Wall blocks cut
thin by the collar, the rim or the tree are folded into a neighbour (no slivers). y points down.
"""
import os
import sys

import numpy as np
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polylabel, unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _methuselah_tortoise_common import hatch, place, tortoise, tortoise_role, tortoise_textures  # noqa: E402

from medallion_lib import Subject, catmull, flat, polys  # noqa: E402

W_TOP = 9.4                     # top of the wall (foot of the battlements), mm
MERLON = 0.95                   # battlement height
COURSES = [9.4, 11.35, 13.3, 15.25]      # course lines, top to bottom (the last is the wall's foot)
BLOCK = 2.7                     # block length
MERLON_X = [8.15, 10.45, 12.75]  # battlement centres, measured out from the gate's axis
GATE_FOOT = (17.5, 14.4)        # the river starts under the gate (mm, absolute)


def band(cl, w0, w1, n=12):
    """A polygon along a smooth centreline, widening from w0 to w1; also returns the centreline + normals."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    tg = np.vstack([seg, seg[-1:]]); tg /= np.linalg.norm(tg, axis=1)[:, None]
    nn = np.c_[-tg[:, 1], tg[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]; s /= s[-1]
    w = (w0 + (w1 - w0) * s) / 2
    return Polygon(np.vstack([c + nn * w[:, None], (c - nn * w[:, None])[::-1]])).buffer(0), c, nn, s


def merge_thin(items, min_half=0.5, min_area=1.2):
    """Fold every piece thinner than 2 * min_half (or smaller than min_area) into the neighbour it shares the
    longest edge with (keeping the neighbour's role)."""
    items = [[p, r] for p, r in items if p.area > 0.005]
    changed = True
    while changed:
        changed = False
        for i, (p, r) in enumerate(items):
            if not p.buffer(-min_half).is_empty and p.area >= min_area:
                continue
            shared = [(p.buffer(0.06).intersection(q).area, j) for j, (q, _) in enumerate(items) if j != i]
            if not shared:
                continue
            a, j = max(shared)
            if a <= 1e-5:
                continue
            items[j][0] = set_precision(unary_union([items[j][0], p.buffer(0.01)]).buffer(0), 0.002)
            del items[i]
            changed = True
            break
    return items


def build(style):
    T = place(tortoise("drink"), 0.9, 12.3, 25.4)

    # ---------------- the tree of life, on the far bank (Revelation 22:2) ----------------
    # a round, gently scalloped crown of leaves on a sturdy trunk with a root flare
    TC, TR = np.array([28.75, 14.3]), 2.6
    th = np.linspace(0, 2 * np.pi, 361)[:-1]
    rr = TR + 0.17 * np.abs(np.cos(5.5 * th)) ** 0.7
    crown = Polygon(np.c_[TC[0] + rr * np.cos(th), TC[1] + rr * np.sin(th) * 0.95]).buffer(0)
    trunk = Polygon(np.vstack([catmull([(28.0, 25.9), (28.3, 25.5), (28.35, 22.5), (28.2, 19.5), (27.95, 16.5)], n=8),
                               catmull([(29.6, 16.5), (29.35, 19.5), (29.25, 22.5), (29.3, 25.5), (29.6, 25.9)],
                                       n=8)])).buffer(0)
    tree = unary_union([trunk, crown]).buffer(0.2).buffer(-0.2)
    tree_leads = [crown.exterior.intersection(trunk.buffer(0.02))]
    FRUIT = [(27.35, 14.0), (28.75, 12.6), (30.15, 13.25), (29.55, 15.25), (27.95, 15.95)]

    def role_of(pt, pane):
        if tree.buffer(0.05).contains(pt):
            return "crown" if crown.buffer(0.02).contains(pt) else "bark"
        return tortoise_role(T, pt)

    # the river's course in design units after it leaves the gate (it passes under his chin)
    RIVER_CL = [(19.0, 17.3), (21.1, 20.6), (22.9, 23.9), (23.6, 27.6), (23.6, 33.5)]
    river_mm = {}

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        hc = np.array(fr["hole_c"])
        regs = []

        def wedge(lo, hi, role):
            a_ = np.radians(np.linspace(lo, hi, 24))
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a_]
            return {"poly": Polygon(pts), "role": role}

        # the light of the city, above the wall
        for i, (lo, hi) in enumerate([(150, 200), (200, 232), (232, 270), (270, 308), (308, 340), (340, 390)]):
            regs.append(wedge(lo, hi, "glory" if i % 2 == 0 else "clearsky"))

        big = 60
        # the flowery meadow outside the gate
        regs.append({"poly": box(-big, COURSES[-1], big, big), "role": "meadow"})

        # the river of life: out from under the gate, under his chin, down to the rim
        cl = [GATE_FOOT] + [tuple(p) for p in ctx.Tp(RIVER_CL)]
        poly, c, nn, s = band(cl, 2.7, 5.8)
        river_mm.update(poly=poly, c=c, nn=nn, s=s)

        # the wall: battlements (only whole ones), then courses of precious stones with staggered joints;
        # a block cut thin by the gate, the rim or the tree is folded into its neighbour in the course
        avail = fr["avail"].difference(poly)
        for sgn in (-1, 1):                                   # battlements, symmetric about the gate
            for d in MERLON_X:
                xc = 17.5 + sgn * d
                m = box(xc - 0.62, W_TOP - MERLON, xc + 0.62, W_TOP + 0.01)
                if m.intersection(avail).area > 0.9 * m.area:
                    regs.append({"poly": m, "role": "merlon"})
        colours = ["gem_red", "gem_blue", "gem_green", "gem_gold"]
        pieces = []
        for ci in range(len(COURSES) - 1):
            y0, y1 = COURSES[ci], COURSES[ci + 1]
            off = BLOCK / 2 if ci % 2 else 0.0                # joints symmetric about the gate, staggered
            for sgn in (-1, 1):
                for k in range(8):
                    xa = 17.5 + sgn * (off + k * BLOCK)
                    xb = xa + sgn * BLOCK
                    role = "gem_cab" if (ci + k) % 2 == 0 else colours[(ci + k // 2 + (0 if sgn < 0 else 2)) % 4]
                    for piece in polys(box(min(xa, xb), y0, max(xa, xb), y1).intersection(avail)):
                        pieces.append([piece, role])
        for piece, role in merge_thin(pieces):
            regs.append({"poly": piece, "role": role})

        regs.append({"poly": poly, "role": "river"})
        return regs

    # ---------------- textures (mm) ----------------
    def glory(pane, ctx):
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        out = []
        for a in np.linspace(0, 2 * np.pi, 160, endpoint=False):
            d = np.array([np.cos(a), np.sin(a)])
            out += flat(LineString([hc, hc + d * 40]).intersection(reg))
        return out

    def clearsky(pane, ctx):
        """Glow rings round the gate."""
        reg = pane.buffer(-0.1)
        hc = Point(*ctx.hole_c)
        out = []
        for r in np.arange(7.5, 30, 0.45):
            out += flat(hc.buffer(r, 200).exterior.intersection(reg))
        return [l for l in out if l.length > 0.15]

    def merlon(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.36, 0)

    def gem_cab(pane, ctx):
        """A cut stone: a lozenge with its table and facets, on gold."""
        reg = pane.buffer(-0.12)
        if reg.is_empty:
            return []
        big_ = max([g for g in getattr(reg, "geoms", [reg])], key=lambda g: g.area)
        x0, y0, x1, y1 = big_.bounds
        c = np.array(polylabel(big_, 0.01).coords[0])
        a, b = min((x1 - x0) / 2 - 0.15, 1.0), min((y1 - y0) / 2 - 0.12, 0.72)
        lz = Polygon([(c[0] - a, c[1]), (c[0], c[1] - b), (c[0] + a, c[1]), (c[0], c[1] + b)])
        if a < 0.45 or b < 0.35 or not big_.contains(lz):
            return hatch(reg, 0.4, 45)
        tb = Polygon([(c[0] - a * 0.45, c[1]), (c[0], c[1] - b * 0.45), (c[0] + a * 0.45, c[1]), (c[0], c[1] + b * 0.45)])
        out = [lz.exterior, tb.exterior]
        for (p, q) in zip(list(lz.exterior.coords)[:4], list(tb.exterior.coords)[:4]):
            out.append(LineString([p, q]))
        ground = big_.difference(lz.buffer(0.18, join_style=2))
        for j, y in enumerate(np.arange(y0 + 0.2, y1, 0.42)):
            for x in np.arange(x0 + (0.22 if j % 2 else 0.0), x1, 0.45):
                if ground.buffer(-0.08).contains(Point(x, y)):
                    out.append(Point(x, y).buffer(0.06, 6).exterior)
        return out

    def gem_red(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.38, 90)

    def gem_blue(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.38, 0)

    def gem_green(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.38, 45)

    def gem_gold(pane, ctx):
        reg = pane.buffer(-0.2)
        out = []
        x0, y0, x1, y1 = pane.bounds
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.48)):
            for x in np.arange(x0 + (0.27 if j % 2 else 0), x1, 0.55):
                if reg.contains(Point(x, y)):
                    out.append(Point(x, y).buffer(0.08, 8).exterior)
        return out

    def flower(c, r=0.36):
        out = [Point(*c).buffer(0.09, 8).exterior]
        for i in range(5):
            a = np.radians(-90 + 72 * i)
            out.append(Point(c[0] + r * 0.62 * np.cos(a), c[1] + r * 0.62 * np.sin(a)).buffer(r * 0.42, 10).exterior)
        return out

    def meadow(pane, ctx):
        """Millefleur: small clear flowers on a green ground, as in a medieval tapestry."""
        reg = pane.buffer(-0.45)
        out, holes = [], []
        g = np.random.default_rng(int(pane.bounds[0] * 7) + 11)
        x0, y0, x1, y1 = pane.bounds
        placed_f = []
        for j, y in enumerate(np.arange(y0 + 0.6, y1, 1.25)):
            for x in np.arange(x0 + (0.8 if j % 2 else 0.0), x1, 1.6):
                c = (x + g.uniform(-0.35, 0.35), y + g.uniform(-0.3, 0.3))
                r = g.uniform(0.32, 0.4)
                if reg.contains(Point(*c).buffer(r)) and all(np.hypot(c[0] - a, c[1] - b) > 1.2 for a, b in placed_f):
                    placed_f.append(c)
                    out += flower(c, r)
                    holes.append(Point(*c).buffer(r + 0.2))
        ground = pane.buffer(-0.08)
        if holes:
            ground = ground.difference(unary_union(holes))
        return out + hatch(ground, 0.4, 45)

    def river_tex(pane, ctx):
        """Clear as crystal: rows of small waves across the stream."""
        reg = pane.buffer(-0.16)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.55)):
            x = x0 - (0.55 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString(catmull([(x, y), (x + 0.3, y - 0.14), (x + 0.6, y), (x + 0.9, y)],
                                               n=6)).intersection(reg))
                x += 1.3
        return [l for l in out if l.length > 0.25]

    def crown_tex(pane, ctx):
        """Leaves (small scallops) and the twelve manner of fruits (round, gold)."""
        reg = pane.buffer(-0.14)
        out, holes = [], []
        for f in FRUIT:
            q = Point(*ctx.Tp([f])[0])
            if pane.buffer(-0.5).contains(q):                                       # a pomegranate
                out.append(q.buffer(0.36, 24).exterior)
                x, y = q.x, q.y
                out.append(LineString([(x - 0.16, y - 0.33), (x - 0.16, y - 0.52), (x - 0.05, y - 0.42),
                                       (x, y - 0.56), (x + 0.05, y - 0.42), (x + 0.16, y - 0.52), (x + 0.16, y - 0.33)]))
                holes.append(q.buffer(0.55).union(Point(x, y - 0.5).buffer(0.3)))
        if holes:
            reg = reg.difference(unary_union(holes))
        x0, y0, x1, y1 = reg.bounds
        th = np.linspace(0, np.pi, 10)
        for row, y in enumerate(np.arange(y0 - 0.5, y1 + 0.5, 0.5)):
            for x in np.arange(x0 - 0.6 + (0.32 if row % 2 else 0), x1 + 0.6, 0.64):
                out += flat(LineString(np.c_[x + 0.32 * np.cos(th), y + 0.32 * np.sin(th)]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def bark(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.32, 80)

    return Subject(
        name="methuselah-tortoise-jerusalem",
        parts=T["parts"] + [tree],
        leads=T["leads"] + tree_leads,
        role_of=role_of,
        details=T["details"],
        eyes=T["eyes"],
        halo=T["halo"],
        avoid=T["avoid"],
        scenery=scenery,
        sky_rays=0,
        textures={**tortoise_textures(T),
                  "glory": glory, "clearsky": clearsky, "merlon": merlon, "gem_cab": gem_cab, "gem_red": gem_red,
                  "gem_blue": gem_blue, "gem_green": gem_green, "gem_gold": gem_gold, "meadow": meadow,
                  "river": river_tex, "crown": crown_tex, "bark": bark},
    )
