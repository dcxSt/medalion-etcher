"""Zacchaeus the Raccoon - up the sycamore (Luke 19:4). Front of the pair (reverse: zacchaeus-raccoon-fourfold).

Chief tax collector of Jericho, and a raccoon: twice over the most mistrusted creature in town. Too
short to see over the crowd, he climbed a sycamore-fig to get a look at the teacher passing through.

Zacchaeus (the shared figure in _zacchaeus_raccoon_common.py) lies out along a limb of the
sycamore-fig, haloed, his pale face with its black bandit mask turned to us, chin on the bark and
both hands resting on the bark either side of his chin, fingers curled over the edge, peering down.
His ringed tail hangs over the limb. The fig's thick trunk stands at the right edge of the window
and rises out of it; sprays of its broad leaves (herringbone-veined, shaded and sunlit by turns)
hang round the hole in both shoulders, and light falls from the hole between them. Below the
limb, against the stone walls of Jericho, is the crowd he could not see over: a row of heads seen
from behind, some in turbans.

Design units are mm on the medallion. The limb and trunk run out to the ring, which pins the
builder's placement at about 1:1 (K0, OFF0 below; `scenery` warns if it moves). The trunk is cut
where it passes behind the leaves, through that placement, and painted again under the leaves as
scenery so a small mismatch shows bark, never sky. `tidy` folds scenery scraps into neighbours.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _zacchaeus_raccoon_common import (Head, Tail, blade, hatch, leaf, paw, raccoon_textures, smooth,  # noqa: E402
                                       strokes, tidy, unit)

from medallion_lib import Subject, catmull, tex_hatch, tex_rings  # noqa: E402

K0, OFF0 = 1.0, (0.0, 0.0)            # design placement; the builder lands at k=0.9988, off=(0.04, -0.01)
C0 = np.array([17.5, 17.5])
RING_FIT = 14.69                      # subject parts may reach this far from the centre (mm)


def to_units(g):
    """mm on the medallion -> design units, through the recorded placement."""
    from shapely import affinity
    return affinity.affine_transform(g, [1 / K0, 0, 0, 1 / K0, -OFF0[0] / K0, -OFF0[1] / K0])


# ---- the fig's leaves (mm on the medallion): a spray in each shoulder, springing from behind the
# collar and pointing every way, shaded and sunlit leaves alternating; listed back to front.
# (base, tip, width, sunlit)
LEAVES_L = [((12.0, 12.4), (4.8, 16.2), 5.0, False), ((11.8, 7.6), (6.4, 2.6), 4.6, True),
            ((11.6, 10.2), (3.4, 10.4), 5.6, True), ((12.2, 10.8), (6.0, 6.0), 4.6, False)]
LEAVES_R = [((35 - a[0], a[1]), (35 - b[0], b[1]), w, lit) for a, b, w, lit in LEAVES_L]
LEAVES = [(leaf(a, b, w)[0], np.array(a, float), np.array(b, float), w, lit) for a, b, w, lit in LEAVES_L + LEAVES_R]
CANOPY = unary_union([g for g, *_ in LEAVES])


def build(style):
    # ================================================================ the sycamore-fig
    ring_fit = to_units(Point(*C0).buffer(RING_FIT, 256))
    limb_cl = [(29.0, 22.0), (24.0, 22.8), (18.0, 23.2), (12.0, 23.0), (6.0, 22.4), (1.5, 21.6)]
    limb = blade(limb_cl, [3.4, 2.9, 2.6, 2.4, 2.2, 2.0], n=16)
    # the trunk hugs the right edge of the window, flaring at its foot, and rises out of it at the top
    trunk = smooth([(24.6, 34.0), (25.4, 31.6), (26.5, 28.2), (27.2, 24.2), (27.4, 20.2), (27.6, 16.0),
                    (28.1, 12.0), (28.9, 8.0), (29.6, 4.0), (36.0, 6.0), (36.0, 30.0), (33.0, 35.0)], n=10)
    tree_full = unary_union([limb, trunk])
    tree = tree_full.intersection(ring_fit).difference(to_units(CANOPY.buffer(0.2)))
    flute = LineString(catmull([(29.8, 34.0), (29.4, 29.0), (29.7, 24.0), (29.5, 19.0), (30.0, 14.0), (30.8, 9.0),
                                (31.6, 4.0)], n=10))

    # ================================================================ Zacchaeus
    head = Head((9.4, 19.35), 0.95, tilt=0.0, look=(0.25, 0.8))
    body = smooth([(11.4, 21.9), (11.8, 19.0), (13.2, 17.95), (15.5, 17.75), (18.0, 17.6), (20.4, 17.0),
                   (22.0, 16.65), (23.6, 17.2), (24.8, 18.6), (25.1, 20.2), (24.6, 21.6), (23.4, 22.5),
                   (20.0, 22.7), (16.0, 22.65), (12.5, 22.4)], n=14)
    # the hands rest on top of the limb, tucked behind the jaw, fingers curled down over its front
    paw_l, fing_l = paw((6.45, 20.8), 1.9, 1.85, ang=9)
    paw_r, fing_r = paw((12.05, 20.9), 1.9, 1.85, ang=-8)
    paw_l, paw_r = paw_l.difference(head.outline), paw_r.difference(head.outline)
    fing_l = [f.difference(head.outline) for f in fing_l]
    fing_r = [f.difference(head.outline) for f in fing_r]
    foot, fing_f = paw((21.9, 22.1), 2.0, 1.7, ang=-10)
    tail = Tail([(23.4, 19.4), (24.5, 21.6), (24.6, 24.0), (23.8, 25.8), (22.2, 26.6), (20.6, 26.5)],
                [2.0, 2.5, 2.7, 2.6, 2.35, 2.1], n=6)
    thigh_line = LineString(catmull([(21.3, 16.6), (20.4, 18.6), (20.5, 20.6), (21.4, 22.6)], n=10))
    arm_line = LineString(catmull([(16.4, 17.4), (15.6, 19.6), (14.2, 21.2), (13.1, 22.4)], n=10))

    raccoon = unary_union([head.sil, body, paw_l, paw_r, foot, tail.shape])
    parts = [tree, raccoon]

    leads = head.leads() + [
        body.exterior.difference(head.outline.buffer(-0.05)),
        tail.shape.exterior.difference(body.buffer(-0.05)),
        paw_l.exterior, paw_r.exterior, foot.exterior,
        thigh_line.difference(foot.buffer(0.02)), arm_line.difference(paw_r.buffer(0.02)),
    ] + [c.intersection(tail.shape).difference(body.buffer(-0.02)) for c in tail.cuts] + \
        [trunk.exterior.intersection(limb.buffer(-0.05)).difference(raccoon.buffer(0.02)),
         flute.difference(raccoon.buffer(0.02))]

    haunch = Polygon(list(thigh_line.coords) + [(30, 30), (30, 10)]).buffer(0)
    arm = Polygon(list(arm_line.coords) + [(5, 30), (5, 10)]).buffer(0)
    trunk_lit = Polygon(list(flute.coords) + [(10, 4), (10, 34)]).buffer(0)

    def role_of(pt, pane):
        r = head.role(pt)
        if r:
            return r
        for p in (paw_l, paw_r, foot):
            if p.buffer(0.02).contains(pt):
                return "r_paw"
        if tail.shape.buffer(0.02).contains(pt) and not body.contains(pt):
            return "r_tail_dark" if tail.dark(pt) else "r_tail_light"
        if body.buffer(0.02).contains(pt):
            if haunch.contains(pt):
                return "r_haunch"
            if arm.contains(pt):
                return "r_arm"
            return "r_fur"
        if limb.buffer(-0.3).contains(pt) and not trunk.contains(pt):
            return "bark_limb"
        return "bark_lit" if trunk_lit.contains(pt) else "bark_shade"

    # ================================================================ scenery (mm on the medallion)
    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.006 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.15:
            print("WARNING: placement moved - set K0, OFF0 to the values below so the trunk meets the leaves")
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.array(fr["hole_c"])
        regs = [{"poly": Point(*C0).buffer(20), "role": "sky_glow"}]
        # light from the hole: wedges below it, alternating plain and glowing glass
        RAYS = [12, 34, 56, 78, 102, 124, 146, 168]
        for i, a0 in enumerate(RAYS[:-1]):
            a1 = RAYS[i + 1]
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                 for a in np.linspace(a0, a1, 6)]
            regs.append({"poly": Polygon(pts), "role": "sky_glow" if i % 2 else "sky_plain"})
        # the walls of Jericho behind the street
        regs.append({"poly": box(0, 21.0, 35, 35), "role": "wall"})
        # the crowd, seen from behind: round heads, some in turbans, over a row of shoulders
        for i, (x, kind) in enumerate([(6.9, "turban"), (9.6, "hair"), (12.3, "turban"), (15.0, "hair"),
                                       (17.7, "turban")]):
            y = 27.9 + (0.3 if i % 2 else 0)
            sh = smooth([(x - 2.05, 34), (x - 2.0, y + 2.6), (x - 1.55, y + 1.65), (x - 0.75, y + 1.15),
                         (x + 0.75, y + 1.15), (x + 1.55, y + 1.65), (x + 2.0, y + 2.6), (x + 2.05, 34)], n=6)
            regs.append({"poly": sh, "role": "robe_a" if i % 2 else "robe_b"})
            regs.append({"poly": Point(x, y).buffer(1.1, 32), "role": "hair"})
            if kind == "turban":
                regs.append({"poly": smooth([(x - 1.28, y + 0.2), (x - 1.15, y - 0.65), (x - 0.6, y - 1.22), (x, y - 1.38),
                                             (x + 0.6, y - 1.22), (x + 1.15, y - 0.65), (x + 1.28, y + 0.2),
                                             (x + 0.6, y - 0.05), (x, y - 0.12), (x - 0.6, y - 0.05)], n=8),
                             "role": "turban"})
        # the tree again under the leaves, so a small placement mismatch shows bark, never sky
        regs.append({"poly": ctx.T(tree_full), "role": "bark_shade"})
        # the fig leaves, each split by its midrib into two panes of the same glass
        for g, base, tip, w, lit in LEAVES:
            u = unit(tip - base)
            nv = np.array([-u[1], u[0]])
            half = Polygon([tuple(base - u * 2), tuple(tip + u * 2), tuple(tip + u * 2 + nv * 6),
                            tuple(base - u * 2 + nv * 6)])
            role = "leaf_lit" if lit else "leaf"
            regs.append({"poly": g.intersection(half), "role": role})
            regs.append({"poly": g.difference(half), "role": role})
        return tidy(regs, fr["avail"], min_w=0.85, min_area=0.6)

    # ================================================================ textures (mm)
    def fur(pane, ctx):
        return strokes(pane.buffer(-0.14), unit([1.0, 0.25]), 0.6, 0.55, 0.5, 3, curl=0.1, jitter=0.1)

    def haunch_tex(pane, ctx):
        return strokes(pane.buffer(-0.14), unit([0.4, 1.0]), 0.6, 0.55, 0.5, 4, curl=0.1, jitter=0.1)

    def arm_tex(pane, ctx):
        return strokes(pane.buffer(-0.14), unit([-0.5, 1.0]), 0.55, 0.5, 0.5, 5, curl=0.1, jitter=0.1)

    def tail_dark(pane, ctx):
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.3, 45) + hatch(reg, 0.3, -45)

    def bark_lines(pane, along, pitch, amp, seed, seg=(1.2, 2.6), gap=(0.4, 0.8)):
        """Bark: broken, gently waving strokes along the trunk or limb."""
        reg = pane.buffer(-0.12)
        if reg.is_empty:
            return []
        d = unit(along)
        nv = np.array([-d[1], d[0]])
        c = np.array(reg.centroid.coords[0])
        R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
        rng = np.random.default_rng(seed)
        out = []
        for k in np.arange(-R, R, pitch):
            ph = rng.uniform(0, 6.3)
            t = -R + rng.uniform(0, 1.5)
            while t < R:
                ln = rng.uniform(*seg)
                ts = np.linspace(t, t + ln, 10)
                out.append(LineString([c + nv * (k + amp * np.sin(q * 0.9 + ph)) + d * q for q in ts]).intersection(reg))
                t += ln + rng.uniform(*gap)
        return out

    def leaf_tex(pane, ctx, pitch=0.36, lit=False):
        """Green glass hatched in a herringbone, out from the midrib toward the tip, like the veins;
        a sunlit leaf is pale glass with only its veins painted."""
        c = pane.representative_point()
        cands = [L for L in LEAVES if L[4] == lit] or LEAVES
        g, base, tip, w, _ = min(cands, key=lambda L: L[0].distance(c) + 0.01 * np.linalg.norm(L[1] - c.coords[0]))
        u = unit(tip - base)
        side = 1 if (np.array([-u[1], u[0]]) @ (np.array(c.coords[0]) - base)) > 0 else -1
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        v = u * np.cos(np.radians(50)) + np.array([-u[1], u[0]]) * side * np.sin(np.radians(50))
        return hatch(reg, pitch, np.degrees(np.arctan2(v[1], v[0])))

    def wall(pane, ctx):
        """The walls of Jericho: coursed stone."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(21.0, y1, 0.9)):
            out.append(LineString([(x0 - 1, yy), (x1 + 1, yy)]).intersection(reg))
            for xx in np.arange(x0 - 1 + (0.9 if j % 2 else 0), x1 + 1, 1.8):
                out.append(LineString([(xx, yy), (xx, yy + 0.9)]).intersection(reg))
        return out

    def turban(pane, ctx):
        """Wrapped cloth: a few curved folds."""
        reg = pane.buffer(-0.08)
        x0, y0, x1, y1 = pane.bounds
        cx = (x0 + x1) / 2
        return [LineString(catmull([(cx - 1.4, y), (cx, y - 0.5), (cx + 1.4, y)], n=8)).intersection(reg)
                for y in np.arange(y0 + 0.5, y1 + 0.5, 0.36)]

    blank = lambda pane, ctx: []
    tex = raccoon_textures([head])
    tex.update({
        "r_fur": fur, "r_haunch": haunch_tex, "r_arm": arm_tex, "r_tail_dark": tail_dark, "r_tail_light": blank,
        "r_paw": blank, "wall": wall, "leaf": leaf_tex, "turban": turban,
        "leaf_lit": lambda p, c: leaf_tex(p, c, 0.95, True),
        "bark_lit": lambda p, c: bark_lines(p, (0.12, 1.0), 0.6, 0.12, 1),
        "bark_shade": lambda p, c: bark_lines(p, (0.12, 1.0), 0.36, 0.1, 2, gap=(0.25, 0.5)),
        "bark_limb": lambda p, c: bark_lines(p, (1.0, 0.03), 0.34, 0.08, 3, seg=(1.6, 3.4), gap=(0.25, 0.45)),
        "hair": lambda p, c: hatch(p.buffer(-0.08), 0.3, 90),
        "robe_a": lambda p, c: hatch(p.buffer(-0.08), 0.36, 90),
        "robe_b": lambda p, c: hatch(p.buffer(-0.08), 0.36, -45),
        "sky_glow": lambda p, c: tex_rings(p, c.hole_c, 0.45),
        "sky_plain": lambda p, c: tex_hatch(p, 0.45, 0),
    })
    return Subject(
        name="zacchaeus-raccoon",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=head.details("smile") + fing_l + fing_r + fing_f,
        eyes=head.pupils,
        halo=(head.p(0, -0.45), 4.6),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
