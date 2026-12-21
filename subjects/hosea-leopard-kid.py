"""Hosea the Leopard - the peaceable kingdom (Isaiah 11:6).  Reverse of hosea-leopard.

"Concluding that the prophet had a point, he gave up on changing his appearance and changed his diet instead,
and became the first leopard in history to lie down with a kid, a scene Isaiah later wrote up as a prophecy."
"The leopard shall lie down with the kid" (Isaiah 11:6).

The gentlest coin in the series. Hosea lies couchant on a flowering meadow, asleep, haloed, facing left, his chin
resting on the back of a young goat kid curled up asleep between his forepaws; his spotted tail comes round from
his rump and lies along the front of them both. Same leopard as the front (rosettes, domed head, heavy white chin,
small round ear), here with his eyes shut and a small smile. The kid (after the series' goat, Gregory) lies with
its head on his paw: a long wedge of a head, short dark horns swept back, a drooping ear, a wisp of beard, eyes
shut. Behind them gentle hills roll away in two bands; an olive tree rises at the right behind his rump, its
trunk furrowed, its crown spreading over both shoulders of the window beside the collar (green glass, sprays of
narrow leaves, olives). Four anemones (lilies of the field) and tufts of grass grow in the meadow below. The sun
is the hole; its rays fill the sky between the crowns.

The leopard (head, tail, rosettes, textures) and the kid's head are shared with the front
(_hosea_leopard_common.py). Design units are mm on the medallion; the builder lands at about 0.97 mm/unit. The
hills, meadow and flowers go through ctx.T; the olive tree is drawn in mm (it belongs to the window's shoulders).
Notes:
  * His head is a shape of its own laid over his chest, so the space under his chin is chest, not a pocket of
    background between him and the kid.
  * The kid's horns are thinner than 0.9 mm and carry a lead down their middle, so they etch solid black.
  * Scenery goes through lc.tidy against the free field grown by 0.05 mm: tidying against the exact free field
    left snapped edges lying along the subject's outline, and the builder's later clip then failed with a GEOS
    "non-noded intersection" (SKILL.md, GEOS errors).
"""
import os
import sys

import numpy as np
from shapely.affinity import rotate as shapely_rotate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _hosea_leopard_common as lc  # noqa: E402
import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject  # noqa: E402

G = 28.4                         # the ground they lie on (design units ~ mm)
HC, HTILT = (10.1, 20.2), -2.0   # his eye (shut), the head's tilt; he faces left, his chin on the kid's back
# the olive tree's crown: in each shoulder of the window beside the collar, one scalloped region, the union of these
# bumps (mm on the medallion; the right crown mirrors the left about the coin's axis)
CROWN_L = [(5.4, 12.3, 2.0), (4.0, 14.7, 1.9), (7.3, 10.2, 2.0), (5.6, 8.2, 2.2), (9.3, 7.6, 1.9), (8.6, 4.9, 2.2),
           (11.6, 3.6, 2.2), (7.9, 12.6, 1.35), (3.0, 11.6, 1.8), (10.3, 9.6, 1.4), (11.2, 6.2, 1.6)]
OLIVES_MM = [(6.4, 13.6), (8.9, 9.3), (4.3, 10.8), (10.6, 5.3), (6.6, 6.6)]
HILLS_FAR = [(-6, 19.4), (2, 17.7), (8, 18.8), (14, 17.5), (20, 18.5), (26, 17.1), (33, 18.5), (41, 17.6)]
HILLS_NEAR = [(-6, 21.4), (4, 20.0), (10.5, 20.9), (17.0, 22.4), (26.0, 23.4), (30.0, 21.0), (33.5, 20.2), (41, 20.6)]
Y_MEADOW = 22.4
FLOWERS = [(11.4, 31.0, -6.0), (15.0, 32.4, 4.0), (19.6, 32.4, -3.0), (23.6, 32.3, 7.0)]   # (x, y, lean deg)


def cup(x, y, lean):
    """An anemone's bloom (a lily of the field): a three-petalled cup."""
    F = lc.frame((x, y), lean)
    return lc.smooth(F([(-0.9, -1.6), (-0.45, -1.15), (0.0, -1.65), (0.45, -1.15), (0.9, -1.6), (0.85, -0.75),
                        (0.35, -0.3), (-0.35, -0.3), (-0.85, -0.75)]), n=6)


def build(style):
    head = lc.Head(HC, s=1.0, tilt=HTILT, mirror=True, eyes="shut", mouth="smile")
    hp = head.poly()

    # ---------------- Hosea, couchant, asleep, facing left: the kid curled between his paws ----------------
    # one outline from his brow round the back of his head, down his chest and forepaws, along the ground, round his
    # rump and along his back (his chest and forelegs run on behind the kid, so no background shows between them)
    body = lc.smooth(head.top[2:] + head.under + [
        (13.2, 23.4), (12.0, 24.0), (9.6, 24.2), (8.1, 24.3), (6.3, 24.8), (4.9, 25.6), (4.1, 26.7), (4.3, 28.3),
        (8.0, G), (13.0, G), (17.0, G), (21.0, G), (24.5, G), (27.2, 28.1),
        (28.4, 26.7), (28.6, 24.6), (27.9, 22.8), (26.4, 21.5), (24.3, 20.6), (21.5, 20.3), (18.5, 20.0), (16.4, 19.2),
        (14.9, 18.9), (13.9, 18.1), (12.9, 17.7)], n=10)
    # his tail comes round from his rump and lies along the front of him, its dark tip curled up against the kid
    tail = lc.Tail([(27.2, 23.8), (28.5, 25.6), (28.75, 27.4), (27.6, 28.75), (25.0, 29.05), (20.5, 28.95), (17.2, 28.7),
                    (15.3, 28.2), (14.5, 27.0)], [1.6, 1.55, 1.5, 1.45, 1.4, 1.35, 1.28, 1.2, 1.12], dark=0.15)
    leopard = unary_union([body, head.ear, tail.shape]).buffer(0)

    # ---------------- the kid, curled up asleep between his paws, against his chest, facing left ----------------
    kh = lc.KidHead((6.87, 24.97), tilt=2.0, scale=0.98, dir=-1)                  # its head laid on his paw
    kid_body = lc.smooth([(7.2, 24.4), (8.4, 23.55), (10.3, 23.2), (12.3, 23.35), (13.5, 24.6), (13.5, 26.5),
                          (12.6, 27.95), (10.3, 28.45), (8.2, 28.4), (7.0, 27.7), (6.7, 26.0)], n=10)
    kid_haunch = lc.curve([(13.4, 24.4), (11.6, 24.6), (10.8, 25.9), (11.3, 27.4), (12.2, 28.6)], n=10)   # folded hind leg
    kid_head = unary_union([kh.head, kh.beard]).buffer(0.2).buffer(-0.2)
    kid_ear, kid_horn = kh.ear, unary_union([kh.horn, kh.horn_far])
    kid = unary_union([kid_body, kid_head, kid_ear, kid_horn]).buffer(0)
    kid_vis = kid.difference(tail.shape).difference(hp)                    # his head and tail lie over the kid

    parts = [lc.snap(leopard), lc.snap(kid)]

    # ---------------- leads ----------------
    leads = head.leads(body)
    leads += [kid.boundary.difference(tail.shape.buffer(-0.02)).difference(hp.buffer(-0.02)),
              hp.exterior.intersection(kid.buffer(0.1)),                   # his chin, resting on the kid's back
              tail.shape.exterior, tail.cut.intersection(tail.shape)]
    leads += [g.intersection(kid_vis) for g in
              [kid_head.exterior.difference(kid_ear.buffer(-0.02)), kid_ear.exterior, kid_horn.exterior, kid_haunch]]
    leads += [kh.horn_cl.intersection(kid_horn), kh.horn_far_cl.intersection(kid_horn)]   # (solid dark horns)
    shoulder = lc.curve([(16.0, 18.0), (15.0, 20.2), (14.9, 22.6), (15.6, 25.0), (16.0, 29.5)], n=10)
    thigh = lc.curve([(20.8, 29.5), (20.7, 26.4), (21.6, 23.7), (23.8, 22.0), (26.6, 21.0), (27.9, 20.6)], n=10)
    leads += [shoulder.difference(kid).difference(tail.shape), thigh.difference(tail.shape)]

    H = head.regions(body)

    def role_of(pt, pane):
        if tail.shape.buffer(0.02).contains(pt):
            return "lp_dark" if tail.is_tip(pt) else "lp_tail"
        if kid_vis.buffer(0.02).contains(pt):
            return "kid_ear" if kid_ear.buffer(0.02).contains(pt) else "kid"
        if head.ear.buffer(0.02).contains(pt) and not hp.buffer(-0.05).contains(pt):
            return "lp_ear"
        if hp.buffer(0.02).contains(pt) and H["jaw"].contains(pt):
            return "lp_white"
        return "lp_coat"

    # ---------------- the olive tree (mm): a furrowed trunk rising behind his rump, forking into the crown -------
    trunk = lc.blade([(32.6, 23.0), (30.2, 21.0), (28.9, 19.4), (28.4, 17.6), (28.6, 16.0), (28.3, 14.6)],
                     [3.0, 2.5, 2.2, 2.1, 2.0, 1.9])
    limb_l = lc.blade([(28.3, 15.4), (27.0, 13.4), (25.7, 11.6)], [1.5, 1.25, 1.0])
    limb_r = lc.blade([(28.6, 15.2), (29.8, 13.5), (30.6, 12.0)], [1.35, 1.15, 0.95])
    tree = unary_union([trunk, limb_l, limb_r]).buffer(0.3).buffer(-0.3)

    # ---------------- the hills, the meadow, the flowers, the tree ----------------
    def scenery(ctx, fr):
        T = ctx.T
        far = Polygon(lc.catmull(HILLS_FAR, n=10).tolist() + [(41, 45), (-6, 45)]).buffer(0)
        near = Polygon(lc.catmull(HILLS_NEAR, n=10).tolist() + [(41, 45), (-6, 45)]).buffer(0)
        regs = [{"poly": T(far), "role": "hill_far"}, {"poly": T(near), "role": "hill_near"},
                {"poly": T(box(-6, Y_MEADOW, 41, 45)), "role": "meadow"}]
        for x, y, lean in FLOWERS:
            regs.append({"poly": T(cup(x, y, lean)), "role": "flower"})
        regs.append({"poly": tree, "role": "bark"})
        for crown in (CROWN_L, [(35.0 - x, y, r) for x, y, r in CROWN_L]):
            g = unary_union([Point(x, y).buffer(r, 48) for x, y, r in crown]).buffer(0.15).buffer(-0.15)
            regs.append({"poly": g, "role": "leaves"})
        regs = [{"poly": lc.snap(r["poly"]), "role": r["role"], "leads": r.get("leads", [])} for r in regs]
        return lc.tidy(regs, fr["avail"].buffer(0.05), min_w=0.9, min_area=0.8, hard=("flower",))

    # ---------------- painted glass (mm) ----------------
    rosettes = lc.rosette_field(box(10, 18, 30, 30), pitch=2.5, r=0.82, seed=9)
    spots = lc.spot_field(box(2, 15, 32, 32), pitch=1.0, r=0.19, seed=3)
    belly_spots = lc.spot_field(box(2, 15, 32, 32), pitch=1.5, r=0.15, seed=4)
    tex = lc.leopard_textures([head], rosettes, spots, belly_spots, tails=[tail])

    def meadow(pane, ctx):
        """The meadow: the anemones' stems and leaves, and little tufts of grass."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(5)
        out, keep = [], []
        for x, y, lean in FLOWERS:
            F = lc.frame(tuple(ctx.Tp([(x, y)])[0]), lean, ctx.k)
            stem = lc.curve(F([(0.0, -0.3), (0.05, 0.6), (0.0, 1.35)]), n=6)
            lv = [lc.curve(F([(0.0, 1.1), (-0.5, 0.95), (-1.0, 0.55)]), n=6),
                  lc.curve(F([(0.0, 1.1), (0.5, 0.95), (1.0, 0.55)]), n=6)]
            out += ml.flat(stem.intersection(pane.buffer(-0.05)))
            for g in lv:                                                     # the leaves drawn bold
                for dd in (-0.04, 0.0, 0.04):
                    out += ml.flat(g.parallel_offset(dd, "left").intersection(pane.buffer(-0.05)))
            keep.append(Point(*F([(0.0, 0.5)])[0]).buffer(1.25 * ctx.k))
        reg = reg.difference(unary_union(keep)) if keep else reg
        for j, y in enumerate(np.arange(y0 + 0.9, y1 + 0.5, 1.05)):
            for x in np.arange(x0 + (0.9 if j % 2 else 0.0), x1, 1.8):
                b = np.array([x, y]) + rng.uniform(-0.25, 0.25, 2)
                for dx, h, lean in ((-0.22, 0.42, -0.14), (0.0, 0.62, 0.02), (0.22, 0.42, 0.15)):
                    pts = [b + (dx + lean * t * t, -h * t) for t in np.linspace(0, 1, 5)]
                    out += ml.flat(LineString(pts).intersection(reg))
        return out

    def bark(pane, ctx):
        """Olive bark: long furrows twisting up the gnarled trunk."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for x in np.arange(x0 - 2, x1 + 2, 0.36):
            ys = np.arange(y0 - 0.5, y1 + 0.5, 0.05)
            xs = x + 0.12 * (ys - y0) + 0.18 * np.sin(ys * 1.7 + x * 3.1)
            out += ml.flat(LineString(np.c_[xs, ys]).intersection(reg))
        return [g for g in out if g.length > 0.3]

    def leaves(pane, ctx):
        """Olive foliage: green glass (diagonal hatching) with narrow leaves standing out clear in sprays of three,
        and olives hanging among them (small solid ovals)."""
        reg = pane.buffer(-0.12)
        olives = [(35.0 - x, y) for x, y in OLIVES_MM] + OLIVES_MM
        rng = np.random.default_rng(int(pane.centroid.x * 10) % 991)
        lv = []
        x0, y0, x1, y1 = pane.bounds
        for j, y in enumerate(np.arange(y0, y1 + 0.8, 1.05)):
            for x in np.arange(x0 + (0.7 if j % 2 else 0.0), x1 + 0.8, 1.4):
                c = np.array([x, y]) + rng.uniform(-0.2, 0.2, 2)
                base = rng.uniform(0, np.pi)
                for da in (-0.55, 0.0, 0.55):
                    d = np.array([np.cos(base + da), np.sin(base + da)])
                    nrm = np.array([-d[1], d[0]])
                    p0 = c + d * 0.15
                    leaf = Polygon([tuple(p0), tuple(p0 + d * 0.45 + nrm * 0.17), tuple(p0 + d * 0.95),
                                    tuple(p0 + d * 0.45 - nrm * 0.17)])
                    if reg.buffer(-0.08).contains(leaf):
                        lv.append(leaf)
        holes = unary_union([unary_union(lv).buffer(0.1) if lv else Polygon()] +
                            [Point(x, y).buffer(0.45) for x, y in olives])
        out = lc.hatch(reg.difference(holes), 0.36, 45) + [g.exterior for g in lv]
        for x, y in olives:
            o = shapely_rotate(Polygon([(x + 0.3 * np.cos(t), y + 0.21 * np.sin(t))
                                        for t in np.linspace(0, 2 * np.pi, 16)]), 60)
            if reg.contains(o):
                out += lc.solid(o)
        return out

    tex.update({
        "kid": lambda p, c: lc.strokes(p.buffer(-0.18), np.array([0.5, 0.87]), 0.7, 0.62, 0.3, 21,
                                       curl=0.12, jitter=0.1),                  # a white kid: soft fur strokes
        "kid_ear": lambda p, c: lc.hatch(p.buffer(-0.1), 0.3, 90),
        "meadow": meadow,
        "hill_far": lambda p, c: lc.hatch(p.buffer(-0.1), 0.4, 0),
        "hill_near": lambda p, c: lc.hatch(p.buffer(-0.1), 0.42, 45),
        "flower": lambda p, c: lc.hatch(p.buffer(-0.08), 0.26, 90),             # red anemones
        "bark": bark,
        "leaves": leaves,
    })

    return Subject(name="hosea-leopard-kid", parts=parts, leads=leads, role_of=role_of,
                   details=head.details() + kh.details(), eyes=[],
                   halo=(head.p(-0.8, -1.3), 4.0),
                   scenery=scenery, textures=tex)
