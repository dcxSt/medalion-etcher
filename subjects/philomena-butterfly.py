"""Philomena the Butterfly - Holy Saturday.

Philomena spent the three days between Good Friday and Easter morning as a chrysalis hanging
from an olive twig in the garden near the tomb, which she says was the longest weekend of her life.

Night in the garden, and everything is still. The hole is the Paschal full moon over a night sky
of dark glass with small clear stars. Philomena hangs in the middle, plumb under the moon, from a
twig of the old olive tree on the right: a jade chrysalis drawn like a jewel, a band of gold pearls
(the "crown" of a real chrysalis) under her sleeping face, a halo behind her head, and her folded
wing showing faintly gold through the case, its veins leaded. On the left the tomb, cut in faceted
rock: the round stone rolled across its dark doorway and sealed with a Roman wax seal pressed over
the gap, on the side it would roll to. At the foot of the tree the Easter lilies are still shut in
bud (on Easter morning one has opened).

Design units are mm on the medallion; the parts are placed so the builder lands at k ~ 1,
offset ~ 0 (see the printed placement). Scenery and textures map design geometry with ctx.T,
so they stay registered with the subject even if the placement drifts a little.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _philomena_butterfly_common import (DOOR_C, DOOR_TOP, DOOR_W, Y_G, Pose, bark, blade,  # noqa: E402
                                         chrysalis, chrysalis_role, dots, door_poly, halves, hatch_lines, lily,
                                         olive_twig, resolve, rock_facets, rock_lit, rock_shade, snap, star_shape,
                                         stone)

from medallion_lib import Subject, catmull, flat  # noqa: E402

ATTACH = (17.5, 18.2)
TWIG_PATH = [(29.75, 13.0), (28.0, 14.2), (25.8, 15.7), (23.0, 17.25), (20.2, 18.05), ATTACH,
             (15.8, 18.0), (14.9, 17.65)]
LEAVES = [((26.9, 14.85), 112, 3.8, 1.3), ((25.0, 16.2), 214, 3.8, 1.28), ((15.0, 17.7), 150, 3.6, 1.22)]
TRUNK = [(27.4, Y_G + 0.8), (27.15, 25.3), (27.7, 23.0), (27.35, 20.6), (27.95, 18.2), (28.2, 16.2),
         (28.0, 14.6), (28.2, 12.6), (28.9, 10.4), (29.3, 8.0), (30.0, 5.0)]
TRUNK_SPLIT = [(29.1, Y_G + 0.8), (28.8, 24.5), (29.55, 21.5), (29.3, 18.5), (30.2, 15.8), (30.9, 13.5),
               (30.7, 10.5), (31.2, 5.0)]
SKY_EDGES = [90, 124, 150, 176, 204, 236, 270, 304, 336, 362, 384, 416, 450]   # night panes from the moon (deg)


def build(style):
    C = chrysalis(Pose(ATTACH, s=0.95))
    T = olive_twig(TWIG_PATH, 1.55, 0.72, LEAVES)
    # the twig grows out of the trunk: it ends exactly on the trunk's edge, flared
    trunk_d = Polygon(catmull(TRUNK, n=8).tolist() + [(40, 5.0), (40, Y_G + 0.8)]).buffer(0)
    T["stem"] = T["stem"].difference(trunk_d).buffer(0)
    S = stone()
    # the Roman seal: a wax disc pressed across the dark gap between the stone and the door jamb, on the
    # side the stone would roll to. Centred on the gap so it laps over both edges (no pockets of glass)
    sc = S["c"]
    sy = sc[1] - 1.85
    stone_x = sc[0] + np.sqrt(S["r"] ** 2 - (sy - sc[1]) ** 2)
    dr = DOOR_W / 2
    jamb_x = DOOR_C + np.sqrt(dr ** 2 - (sy - (DOOR_TOP + dr)) ** 2)
    seal_c = np.array([(stone_x + jamb_x) / 2, sy])
    # an irregular disc of red wax (a few soft lobes, not a flower), the signet's ring and star pressed into it
    lobes = [0.0, 0.07, -0.05, 0.09, -0.02, 0.06, -0.07, 0.04]
    seal = Polygon([tuple(seal_c + (1.08 + sum(a_ * np.cos((k + 2) * t + k) for k, a_ in enumerate(lobes)))
                          * np.array([np.cos(t), np.sin(t)]))
                    for t in np.linspace(0, 2 * np.pi, 180, endpoint=False)]).buffer(0)
    signet = Point(*seal_c).buffer(0.5, 48)
    signet_star = star_shape(seal_c, 0.36, k=0.4)
    # Easter lilies, still in bud, at the foot of the olive tree
    buds = [lily((24.45, 24.9), 96, s=0.95, bud=True), lily((24.95, 26.6), 62, s=0.74, bud=True)]
    bud_leaves = [blade((24.75, 29.5), 152, 3.8, 1.0, bend=-28)[0],
                  blade((24.95, 29.5), 36, 3.1, 0.95, bend=26)[0]]
    bud_stem = unary_union([LineString(catmull([(24.85, 29.65), (24.6, 27.4), (24.45, 25.0)], n=8)).buffer(0.3),
                            LineString(catmull([(24.75, 28.3), (24.8, 27.4), (24.95, 26.7)], n=6)).buffer(0.28)])
    buds_parts = [b["poly"] for b in buds] + bud_leaves + [bud_stem]
    seams = [b["P"].g(LineString(catmull([(1.3, 0.05), (2.6, 0.15), (3.7, 0.08), (4.25, 0.0)], n=6)))
             for b in buds]                                       # the seam where each bud will open

    parts = C["parts"] + [T["stem"]] + T["leaves"] + [S["disc"], seal] + buds_parts
    leads = list(C["leads"]) + list(T["leads"])
    leads += halves(S["face"].exterior.coords)
    leads += halves(seal.exterior.coords)
    leads += flat(C["case"].exterior.intersection(T["stem"].buffer(0.05)))
    for b in buds:
        leads += halves(b["poly"].exterior.coords)
    bsil = unary_union(buds_parts)

    def role_of(pt, pane):
        if seal.buffer(0.02).contains(pt):
            return "seal"
        if S["disc"].buffer(0.02).contains(pt):
            return "stone_face" if S["face"].contains(pt) else "stone_rim"
        if bsil.buffer(0.02).contains(pt):
            for b in buds:
                if b["poly"].buffer(0.02).contains(pt):
                    return "bud"
            return "lily_leaf"
        for l in T["leaves"]:
            if l.buffer(0.02).contains(pt):
                return "olive_leaf"
        if T["stem"].buffer(0.02).contains(pt) and not C["case"].contains(pt):
            return "twig"
        return chrysalis_role(C, pt)

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.asarray(fr["hole_c"])
        regs = []
        # the night sky in long panes from the moon
        def wedge(a0, a1):
            a = np.radians(np.linspace(a0, a1, 32))
            return Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a])
        for a0, a1 in zip(SKY_EDGES[:-1], SKY_EDGES[1:]):
            regs.append({"poly": wedge(a0, a1), "role": "night"})
        # the tomb
        for p, role in rock_facets():
            regs.append({"poly": ctx.T(p), "role": role})
        regs.append({"poly": ctx.T(door_poly(only_above=S["c"][1] + 1.6)), "role": "door"})
        # the old olive tree
        regs.append({"poly": ctx.T(trunk_d), "role": "trunk_lit"})
        shade = Polygon(catmull(TRUNK_SPLIT, n=8).tolist() + [(40, 5.0), (40, Y_G + 0.8)]).buffer(0)
        regs.append({"poly": ctx.T(shade.intersection(trunk_d)), "role": "trunk_shade"})
        # the garden
        regs.append({"poly": ctx.T(box(-5, Y_G, 40, 40)), "role": "ground"})
        for d in regs:
            d["poly"] = snap(d["poly"])
        return resolve(regs, fr["avail"], sticky=("door", "trunk_shade"), frozen=("night",),
                       min_r=0.4, min_area=0.7, arm=0.4)

    # ---------------- textures (mm)
    rng = np.random.default_rng(11)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.6)):
        for gx in np.arange(0.3 + (0.3 if j % 2 else 0), 35, 0.6):
            p = np.array([gx, gy]) + rng.uniform(-0.2, 0.2, 2)
            r = rng.choice([0.0, 0.4, 0.5, 0.72], p=[0.4, 0.3, 0.18, 0.12])
            star_field.append((p, r))
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    placed = []

    def t_night(pane, ctx):
        """Night: dark glass (cross-hatch) with small clear stars, a few big eight-pointed ones."""
        reg = pane.buffer(-0.08)
        if reg.is_empty:
            return []
        inner = pane.buffer(-0.35)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p, r in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            rr = r if r > 0 else 0.3
            if inner.is_empty or not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < (1.9 if r > 0.6 else 1.25) for q in placed):
                continue
            placed.append(p)
            if r > 0:
                s_ = star_shape(p, r, k=0.3, n=8 if r > 0.6 else 4)
                out.append(LineString(s_.exterior.coords))
                holes.append(s_.buffer(0.16, join_style="mitre"))
            else:
                out.append(LineString(Point(*p).buffer(0.1, 10).exterior.coords))
                holes.append(Point(*p).buffer(0.3, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch_lines(reg, 0.34, 45) + hatch_lines(reg, 0.34, -45)

    def t_dark(pane, ctx):
        reg = pane.buffer(-0.07)
        return hatch_lines(reg, 0.3, 45) + hatch_lines(reg, 0.3, -45)

    def t_ground(pane, ctx):
        """The garden at night: dark green glass."""
        return hatch_lines(pane.buffer(-0.08), 0.32, 45)

    def t_stone_face(pane, ctx):
        """Dressed stone in moonlight: sparse grain, a crescent of shading on the side away from the light."""
        out = rock_lit(pane, seed=3)
        c = ctx.Tp([S["c"]])[0]
        shade = pane.difference(Point(*(c + np.array([-0.75, -0.75]))).buffer((S["r"] - 0.75) * ctx.k, 96))
        return out + hatch_lines(shade.buffer(-0.08), 0.3, 125)

    def t_stone_rim(pane, ctx):
        """The stone's thick rim: lit (grain) toward the moon, shaded (close hatching) on the far side."""
        c = ctx.Tp([S["c"]])[0]
        lit_half = Polygon([tuple(c + 20 * np.array([np.cos(a), np.sin(a)]))
                            for a in np.radians(np.linspace(135, 315, 30))] + [tuple(c)])
        reg = pane.buffer(-0.08)
        return rock_lit(pane.intersection(lit_half), seed=5) + hatch_lines(reg.difference(lit_half), 0.28, 125)

    def t_case(pane, ctx):
        """Pale jade glass (sparse diagonals), shaded closer on her far side, away from the light."""
        cx = ctx.Tp([ATTACH])[0][0]
        reg = pane.buffer(-0.08)
        far = reg.intersection(box(cx + 1.2 * ctx.k, 0, 40, 40))
        near = reg.difference(far.buffer(0.01))
        return hatch_lines(near, 0.55, -45) + hatch_lines(far, 0.32, -45)

    def t_band(pane, ctx):
        """Her crown: a row of gold pearls."""
        reg = pane.buffer(-0.1)
        m = ctx.T(C["band_mid"])
        out = []
        for s_ in np.arange(0.3, m.length, 0.52):
            q = m.interpolate(s_)
            if reg.contains(q.buffer(0.15)):
                out.append(LineString(q.buffer(0.14, 10).exterior.coords))
        return out

    def t_pad(pane, ctx):
        """Her wings showing faintly gold through the case."""
        return dots(pane.buffer(-0.15), 0.48, 0.06)

    def t_leaf(pane, ctx):
        out = []
        for r in T["ribs"]:
            out += flat(ctx.T(r).intersection(pane.buffer(-0.12)))
        return [l for l in out if l.length > 0.3]

    def t_twig(pane, ctx):
        """Olive wood: one line of grain along the twig."""
        grain = ctx.T(LineString(catmull(TWIG_PATH, n=10))).intersection(pane.buffer(-0.12))
        return [g for g in flat(grain) if g.length > 0.4]

    def t_seal(pane, ctx):
        """Red wax, the signet's ring pressed into it (left clear)."""
        sg = ctx.T(signet)
        return [LineString(sg.exterior.coords), LineString(ctx.T(signet_star).exterior.coords)] + \
            hatch_lines(pane.buffer(-0.07).difference(sg.buffer(0.12)), 0.26, 90)

    tex = {"night": t_night, "door": t_dark, "ground": t_ground,
           "rock_lit": lambda p, c: rock_lit(p), "rock_shade": lambda p, c: rock_shade(p),
           "stone_face": t_stone_face, "stone_rim": t_stone_rim, "chry_case": t_case, "chry_band": t_band,
           "chry_pad": t_pad, "chry_face": lambda p, c: [], "olive_leaf": t_leaf,
           "twig": t_twig,
           "trunk_lit": lambda p, c: bark(p, pitch=0.7),
           "trunk_shade": lambda p, c: hatch_lines(p.buffer(-0.08), 0.3, 80),
           "seal": t_seal,
           "bud": lambda p, c: [], "lily_leaf": lambda p, c: hatch_lines(p.buffer(-0.07), 0.3, 45)}

    return Subject(
        name="philomena-butterfly",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=C["details"] + seams,
        eyes=C["eyes"],
        halo=(C["halo_c"], C["halo_r"]),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
