"""Gabriel the Hummingbird - "Consider the lilies of the field" (reverse; the front is gabriel-hummingbird).

"He spent the rest of his life in the hills of Galilee among the lilies of the field, which neither toil nor spin,
and he says neither did he, though his wings beat seventy times a second." (Matthew 6:28)

The open, joyful side, in level bands: the sun (the hole) throws its rays across the sky; below it the hills of
Galilee roll along the far shore of the lake, where a fishing boat sails; on this side of the lake a meadow of
lilies on the hillside - a hatched far field with small red anemones and white lilies, then, over its brow, the
bright near meadow with tufts of grass and bigger flowers. Gabriel hovers big at the right, haloed, facing left,
his wings at another moment of the beat than on the front (swept further back, a wider V), sipping from a scarlet
lily of the field (one of the traditional candidates for Matthew's lilies) that rises on a tall leafy stem from
the meadow at the left, its trumpet turned to his beak and a bud above it. The white lily in the vase indoors on
the front, the scarlet lily growing wild out here: the same flower, before and after.

He is the shared hummingbird of _gabriel_hummingbird_common.py, mirrored. Design units are mm on the medallion;
the builder lands at about 1.02 (the lily's stem, planted at the ring, sets the fit, so his tail stays clear of
it). The sky's wedges are drawn about the hole in true mm; everything else goes through ctx.T. Notes:
  * The trumpet is placed from his beak's tip (its mouth 0.75 mm short of it), so the beak is always in it.
  * The far field's small flowers have no painted stems (at that distance they read as stray marks crossing
    the brow); the near meadow's flowers do, with a pair of leaves each, and the grass keeps clear of them.
  * Small flowers, the sail and the hull are tidy's "hard" roles, so their shapes are never merged away.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _gabriel_hummingbird_common as hb  # noqa: E402
from medallion_lib import Subject, catmull, flat  # noqa: E402

H, S, TURN = (20.6, 18.4), 1.1, 0.0    # his head, scale, turn (deg; he is mirrored to face left)
FAR_TOP = [(-3, 14.4), (2.5, 13.0), (6.5, 13.9), (10.5, 12.7), (14.5, 14.0), (17.5, 14.5), (21.0, 13.4),
           (25.0, 14.2), (29.0, 12.8), (33.0, 13.7), (38, 14.4)]
SHORE_FAR = 16.9                        # the lake's far shore
MEADOW_TOP = [(-3, 20.5), (4.0, 20.0), (9.0, 20.5), (14.0, 20.2), (19.0, 20.6), (24.0, 20.2), (29.0, 20.5), (38, 20.1)]
BOAT = (5.4, 18.7)                      # the fishing boat on the lake: the middle of its keel
# the lilies of the field: (x, y of the flower's base, kind, scale, lean deg)
FIELD = [(4.4, 23.3, "lily", 0.46, 8), (12.4, 22.9, "anem", 0.44, -4), (15.3, 23.5, "lily", 0.46, -6),
         (26.2, 22.6, "anem", 0.44, 6), (29.0, 22.45, "lily", 0.44, -8),
         (12.9, 26.4, "anem", 0.6, 6), (11.0, 29.7, "lily", 0.68, -6), (16.6, 28.8, "anem", 0.72, -4),
         (27.6, 26.6, "lily", 0.6, 8)]
N_FAR = 5                               # FIELD[:5] grow in the far field, the rest in the near meadow
BROW = [(-3, 24.3), (5.0, 24.6), (11.0, 24.2), (17.0, 24.0), (23.0, 23.7), (30.0, 23.3), (38, 23.6)]


def small_flower(x, y, kind, s, lean):
    """A small flower of the meadow (scenery): an anemone cup (three petals) or a lily's trumpet held up."""
    F = hb.Pose((x, y), angle=lean, s=s)
    if kind == "anem":
        pts = [(0.0, 0.0), (-1.0, -0.35), (-1.55, -1.3), (-1.5, -2.35), (-0.95, -1.85), (-0.5, -2.65), (0.0, -2.05),
               (0.5, -2.65), (0.95, -1.85), (1.5, -2.35), (1.55, -1.3), (1.0, -0.35)]
    else:
        pts = [(0.0, 0.0), (-0.62, -0.75), (-0.9, -1.85), (-1.45, -2.7), (-1.78, -3.55), (-0.98, -3.2), (-0.55, -3.85),
               (0.0, -3.25), (0.55, -3.85), (0.98, -3.2), (1.78, -3.55), (1.45, -2.7), (0.9, -1.85), (0.62, -0.75)]
    return F.g(Polygon(catmull(pts, closed=True, n=5)).buffer(0.05).buffer(-0.05)), F


def build(style):
    G = hb.place(hb.hummingbird(near_deg=110.0, far_deg=138.0), hb.Pose(H, s=S, angle=TURN, mirror=True))
    bird = G["sil"]

    # ---------------- the scarlet lily of the field he sips from: its trumpet turned to his beak ----------------
    bt = np.array(G["marks"]["beak_tip"])
    bd = bt - np.array(G["marks"]["head_c"])
    bd /= np.linalg.norm(bd)
    mouth = bt - 0.75 * bd                       # the trumpet's mouth sits just short of his beak's tip
    t_s, t_a = 1.0, 3.0
    L1 = hb.trumpet(tuple(mouth - 4.9 * t_s * hb._dir(t_a)), t_a, s=t_s)
    b0 = np.array(L1["P"].p1((0.0, 0.0)))
    L2 = hb.trumpet((b0[0] - 0.3, b0[1] - 0.55), 112, s=0.66, bud=True)
    stem = hb.blade([tuple(b0 + (0.2, 0.0)), (b0[0] - 0.45, b0[1] + 2.4), (b0[0] - 0.55, b0[1] + 5.4),
                     (b0[0] - 0.15, b0[1] + 7.8), (b0[0] + 0.25, b0[1] + 10.45)], [0.42] * 5, n=8)
    lv1, _ = hb.leaf_blade((b0[0] - 0.55, b0[1] + 4.6), 148, 3.0, 1.25, bend=-25)
    lv2, _ = hb.leaf_blade((b0[0] - 0.45, b0[1] + 3.0), 32, 2.9, 1.2, bend=22)
    leaves = [lv1.difference(stem.buffer(0.01)), lv2.difference(stem.buffer(0.01))]
    blooms = unary_union([L1["poly"], L2["poly"]])
    flower = unary_union([blooms, stem] + leaves)

    parts = list(G["parts"].values()) + [flower]
    leads = list(G["leads"]) + L1["leads"] + [L1["poly"].exterior, L2["poly"].exterior] + [l.boundary for l in leaves]

    def role_of(pt, pane):
        if bird.buffer(0.02).contains(pt):
            return hb.bird_role(G, pt)
        if blooms.buffer(0.02).contains(pt):
            return "scarlet"
        return "leaf"

    smalls = [small_flower(*f) for f in FIELD]

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.asarray(fr["hole_c"])
        big = 60
        far = Polygon(list(catmull(FAR_TOP, n=10)) + [(38, SHORE_FAR), (-3, SHORE_FAR)]).buffer(0)
        regs = []
        # the sun's rays across the sky
        edges = list(np.arange(-180 + 7.5, 1, 15.0))
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            a = np.radians(np.linspace(a0, a1, 12))
            regs.append({"poly": Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a]),
                         "role": "ray_a" if i % 2 else "ray_b"})
        regs.append({"poly": T(far), "role": "hills"})
        regs.append({"poly": T(box(-big, SHORE_FAR, big, big)), "role": "lake"})
        regs.append({"poly": T(Polygon(list(catmull(MEADOW_TOP, n=10)) + [(38, 45), (-3, 45)]).buffer(0)),
                     "role": "far_field"})
        regs.append({"poly": T(Polygon(list(catmull(BROW, n=10)) + [(38, 45), (-3, 45)]).buffer(0)),
                     "role": "meadow"})
        # the fishing boat: a dark hull and a white sail
        bx, by = BOAT
        hull = Polygon([(bx - 1.6, by - 0.75), (bx + 1.6, by - 0.75), (bx + 1.0, by), (bx - 1.0, by)])
        sail = Polygon([(bx - 0.15, by - 0.95), (bx - 0.15, by - 3.6), (bx + 1.45, by - 0.95)])
        regs.append({"poly": T(sail), "role": "sail"})
        regs.append({"poly": T(hull), "role": "hull"})
        for poly, _ in smalls:
            regs.append({"poly": T(poly), "role": "field_lily"})
        regs = [{"poly": hb.snap(r["poly"]), "role": r["role"]} for r in regs if not r["poly"].is_empty]
        return hb.tidy(regs, fr["avail"].buffer(0.05), min_w=0.9, min_area=0.8, hard=("field_lily", "sail", "hull"))

    def meadow(pane, ctx):
        """The meadow: the small flowers' stems and leaves, and tufts of grass."""
        reg = pane.buffer(-0.15)
        out, keep = [], []
        for (poly, F), f in list(zip(smalls, FIELD))[N_FAR:]:   # (the far field's small flowers show no stems)
            s = f[3]
            stem = LineString(F.p([(0.0, -0.05), (0.08, 1.4), (0.0, 2.8)]))
            stem = ctx.T(stem)
            out += flat(stem.intersection(pane.buffer(-0.06)))
            for lf in ([(0.0, 1.8), (-0.8, 1.45), (-1.4, 0.8)], [(0.0, 1.8), (0.8, 1.45), (1.4, 0.8)]):
                g = ctx.T(LineString(catmull(F.p(lf), n=5)))
                for dd in (-0.04, 0.0, 0.04):
                    out += flat(g.parallel_offset(dd, "left").intersection(pane.buffer(-0.06)))
            keep.append(ctx.T(Point(*F.p1((0.0, 1.3))).buffer(1.6 * s + 0.5)))
        reg = reg.difference(unary_union(keep)) if keep else reg
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(7)
        for j, y in enumerate(np.arange(y0 + 0.9, y1 + 0.5, 1.15)):
            for x in np.arange(x0 + (0.95 if j % 2 else 0.0), x1, 1.9):
                b = np.array([x, y]) + rng.uniform(-0.25, 0.25, 2)
                for dx, h, ln in ((-0.22, 0.4, -0.14), (0.0, 0.6, 0.02), (0.22, 0.4, 0.15)):
                    pts = [b + (dx + ln * t * t, -h * t) for t in np.linspace(0, 1, 5)]
                    out += flat(LineString(pts).intersection(reg))
        return out

    def field_lily(pane, ctx):
        """The small flowers: red anemones (vertical lines), white lilies (clear)."""
        c = np.array(ctx.Tinv(pane.centroid).coords[0])
        i = min(range(len(FIELD)), key=lambda j: np.hypot(FIELD[j][0] - c[0], FIELD[j][1] - c[1]))
        if FIELD[i][2] == "anem":
            return hb.hatch(pane.buffer(-0.08), 0.26, 90)
        return []

    tex = hb.bird_textures(G)
    tex.update({
        "scarlet": lambda p, c: hb.hatch(p.buffer(-0.08), 0.27, 90),
        "leaf": lambda p, c: hb.hatch(p.buffer(-0.08), 0.3, 45),
        "ray_a": lambda p, c: hb.rings_about(p.buffer(-0.1), c.hole_c, 0.45),
        "ray_b": lambda p, c: hb.rays_about(p.buffer(-0.1), c.hole_c, 2.0),
        "hills": lambda p, c: hb.hatch(p.buffer(-0.1), 0.4, -45),
        "lake": lambda p, c: hb.hatch(p.buffer(-0.1), 0.42, 0),             # blue water
        "meadow": meadow,
        "far_field": lambda p, c: hb.hatch(p.buffer(-0.1), 0.42, 45),
        "field_lily": field_lily,
        "sail": lambda p, c: [],
        "hull": lambda p, c: hb.hatch(p.buffer(-0.06), 0.3, 45) + hb.hatch(p.buffer(-0.06), 0.3, -45),
    })
    return Subject(name="gabriel-hummingbird-lilies", parts=parts, leads=leads, role_of=role_of,
                   eyes=[G["eye"]], halo=(G["marks"]["head_c"], 3.3 * S), scenery=scenery, sky_rays=0, textures=tex)
