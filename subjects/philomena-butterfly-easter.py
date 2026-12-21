"""Philomena the Butterfly - Easter morning.

When the stone was rolled away at dawn on the third day she broke out of her case at the same
moment and flew straight out over the lilies, and the early Church took the butterfly as a sign
of the resurrection ever after.

The hole is the rising sun, and its rays burst across the whole sky. Philomena rises straight up
out of the tomb into it, big and haloed, a swallowtail with her wings spread: her veins are the
leads (a butterfly's wing IS a stained-glass window), gold glass in a black border of yellow
spots, a band of blue lunules and a red eyespot on each hindwing, the long black tails, clubbed
antennae, and (awake now) a small smile. Right under her the tomb stands open: an outcrop of
faceted rock whose ridges run in to the dark doorway, the round stone rolled aside. On the left
the Easter lily has opened at dawn beside a bud; on the right her empty chrysalis, the same case
as on Holy Saturday, split down the front, still hangs from the olive twig.

Design units are mm on the medallion; the parts are placed so the builder lands at k ~ 1,
offset ~ 0 (see the printed placement). Scenery and textures map design geometry with ctx.T,
so they stay registered with the subject even if the placement drifts a little.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, polylabel, unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _philomena_butterfly_common import (Pose, bark, butterfly, dots, empty_chrysalis, hatch_lines,  # noqa: E402
                                         lily, olive_twig, rays_about, resolve, rings_about, rock_lit,
                                         rock_shade, snap, stone, tapered)

from medallion_lib import Subject, catmull, polys  # noqa: E402

DOOR_C, DOOR_W, DOOR_TOP = 17.5, 3.4, 28.15
STONE_C, STONE_R = (20.65, 30.05), 1.9
CHRY_AT = (28.0, 19.4)
TWIG = [(31.4, 17.3), (30.1, 18.45), (29.0, 19.25), CHRY_AT, (27.45, 19.5)]
BRANCH = [(36.5, 14.6), (33.6, 15.9), (31.6, 17.0), (30.3, 17.95)]    # the bough's centre line, from the rim


def build(style):
    B = butterfly(Pose((17.5, 20.85), s=0.92))
    E = empty_chrysalis(Pose(CHRY_AT, s=0.5))
    T = olive_twig(TWIG, 1.2, 1.05, [((28.95, 19.2), 110, 2.6, 1.08)])
    branch = tapered(BRANCH, 2.6, 1.15)
    T["stem"] = T["stem"].difference(branch).buffer(0)          # the twig grows out of the branch
    # Easter lilies in the lower left, growing up the gap between her hindwing and the rim: one has opened
    # at dawn, the other (shut in bud, as on Holy Saturday) is about to
    L = [lily((8.45, 25.35), 116, s=0.78), lily((10.0, 28.7), 136, s=0.66, bud=True)]
    stem = LineString(catmull([(10.35, 30.1), (9.8, 28.2), (8.5, 25.45)], n=8)).buffer(0.22, cap_style=1)
    lily_parts = [l["poly"] for l in L] + [stem]
    parts = B["parts"] + E["parts"] + [T["stem"]] + T["leaves"] + lily_parts
    leads = list(B["leads"]) + list(E["leads"]) + list(T["leads"])
    for l in L:
        leads += l["leads"]
    bsil = unary_union(B["parts"])
    lsil = unary_union(lily_parts)

    def role_of(pt, pane):
        if bsil.buffer(0.02).contains(pt):
            if B["head"].buffer(0.02).contains(pt):
                return "b_head"
            if B["thorax"].buffer(0.02).contains(pt) or B["abdomen"].buffer(0.02).contains(pt):
                return "b_body"
            for e in B["eyespots"]:
                if e.buffer(0.02).contains(pt):
                    return "eyespot"
            for t in B["tails"]:
                if t.buffer(0.02).contains(pt):
                    return "b_body"
            for k, (kind, sd, w) in enumerate(B["wings"]):
                if w.buffer(0.02).contains(pt):
                    if B["borders"][k].buffer(0.02).contains(pt):
                        return "fore_border" if kind == "fore" else "hind_band"
                    return "wing_gold"
            return "wing_gold"
        if lsil.buffer(0.02).contains(pt):
            return "lily"
        if E["gap"].buffer(0.02).contains(pt):
            return "hollow"
        if E["shell"].buffer(0.02).contains(pt):
            return "chry_empty"
        for lf in T["leaves"]:
            if lf.buffer(0.02).contains(pt):
                return "olive_leaf"
        return "twig"

    S = stone(STONE_C, STONE_R, rim=0.8)

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.asarray(fr["hole_c"])
        regs = []

        # the sunrise: rays from the hole across the whole sky
        def wedge(a0, a1):
            a = np.radians(np.linspace(a0, a1, 24))
            return Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a])
        # the thin strip where the collar tucks under the ring (straight up) is one wedge, so no ray lead
        # chops it into crumbs
        edges = [97.5, 112.5, 127.5, 142.5, 157.5, 172.5, 187.5, 202.5, 337.5, 352.5, 367.5, 382.5, 397.5,
                 412.5, 427.5, 442.5, 457.5]
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append({"poly": wedge(a0, a1), "role": "ray_a" if i % 2 else "ray_b"})
        # the olive branch reaching in from the right
        regs.append({"poly": ctx.T(branch), "role": "trunk"})
        # the tomb, a low outcrop of rock right under her: hard, faceted, lit on the left and in shadow
        # on the right, split by ridges that run down to the doorway and the stone
        rock = Polygon([(11.6, 36), (11.9, 30.6), (12.9, 27.7), (15.0, 25.7), (17.5, 24.85), (20.4, 25.2),
                        (23.2, 26.6), (25.0, 29.2), (25.8, 36)])
        # ridges meet behind the doorway (it hides the knot), a spine runs on down behind it
        knot = (17.0, 29.6)
        ridges = [LineString([(12.9, 27.7), knot]), LineString([(15.0, 25.7), knot]),
                  LineString([(20.4, 25.2), knot]), LineString([knot, (17.0, 36.5)]),
                  LineString([(23.2, 26.6), STONE_C, (20.3, 36.5)])]
        facets = [f for f in polygonize(unary_union([LineString(rock.exterior.coords)] + ridges)) if f.area > 0.05]
        # light from the upper left: the left flank and the crown are lit, the faces turned right in shadow
        for f in facets:
            c_ = np.array(f.centroid.coords[0])
            lit = (c_[0] < 14.6) or (16.2 < c_[0] < 18.6 and c_[1] < 27.5)
            regs.append({"poly": ctx.T(f), "role": "rock_lit" if lit else "rock_shade"})
        door = Polygon([(DOOR_C + DOOR_W / 2 * np.cos(t), DOOR_TOP + DOOR_W / 2 - DOOR_W / 2 * np.sin(t))
                        for t in np.linspace(0, np.pi, 32)]
                       + [(DOOR_C - DOOR_W / 2, 36), (DOOR_C + DOOR_W / 2, 36)]).buffer(0)
        regs.append({"poly": ctx.T(door), "role": "door"})
        regs.append({"poly": ctx.T(S["disc"]), "role": "stone_rim"})
        regs.append({"poly": ctx.T(S["face"]), "role": "stone_face"})
        for d in regs:
            d["poly"] = snap(d["poly"])                 # everything on one grid: GEOS stays happy
        return resolve(regs, fr["avail"], sticky=("door",),
                       frozen=("ray_a", "ray_b", "stone_rim", "stone_face"), min_r=0.4, min_area=0.7, arm=0.4)

    # ---------------- textures (mm)
    def t_gold(pane, ctx):
        return dots(pane.buffer(-0.15), 0.5, 0.065)

    def t_dark(pane, ctx):
        reg = pane.buffer(-0.07)
        return hatch_lines(reg, 0.3, 45) + hatch_lines(reg, 0.3, -45)

    def t_border(pane, ctx):
        """The black border of the forewing, a yellow spot in each cell of it."""
        reg = pane.buffer(-0.07)
        core = pane.buffer(-0.28)
        out, holes = [], []
        if not core.is_empty:
            big = max(polys(core), key=lambda g: g.area)
            c = polylabel(big, 0.01)
            r = min(0.4, c.distance(big.exterior) + 0.12)
            if r > 0.2:
                spot = c.buffer(r, 24)
                out.append(LineString(spot.exterior.coords))
                holes.append(spot.buffer(0.12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch_lines(reg, 0.3, 45) + hatch_lines(reg, 0.3, -45)

    def t_empty(pane, ctx):
        """The empty case: clear and hollow, its crown of pearls still on it."""
        m = ctx.T(E["band_mid"])
        reg = pane.buffer(-0.12)
        out = []
        for s_ in np.arange(0.25, m.length, 0.42):
            q = m.interpolate(s_)
            if reg.contains(q.buffer(0.12)):
                out.append(LineString(q.buffer(0.1, 8).exterior.coords))
        return out

    def t_stone_face(pane, ctx):
        return rock_lit(pane, seed=3)

    def t_stone_rim(pane, ctx):
        """The stone's thick rim: lit toward the sun (grain), shaded (hatching) on the far side."""
        c = ctx.Tp([STONE_C])[0]
        lit_half = Polygon([tuple(c + 20 * np.array([np.cos(a), np.sin(a)]))
                            for a in np.radians(np.linspace(135, 315, 30))] + [tuple(c)])
        return rock_lit(pane.intersection(lit_half), seed=5) + \
            hatch_lines(pane.buffer(-0.08).difference(lit_half), 0.28, 125)

    tex = {
        "wing_gold": t_gold, "fore_border": t_border,
        "hind_band": lambda p, c: hatch_lines(p.buffer(-0.08), 0.3, 0),           # blue lunules
        "b_body": t_dark, "b_head": lambda p, c: [],
        "eyespot": lambda p, c: hatch_lines(p.buffer(-0.08), 0.26, 90),           # red
        "lily": lambda p, c: [],
        "chry_empty": t_empty, "hollow": t_dark,
        "olive_leaf": lambda p, c: [], "twig": lambda p, c: hatch_lines(p.buffer(-0.07), 0.3, 90),
        "ray_a": lambda p, c: rays_about(p.buffer(-0.12), c.hole_c, 150),
        "ray_b": lambda p, c: rings_about(p.buffer(-0.1), c.hole_c, 0.45),
        "rock_lit": lambda p, c: rock_lit(p), "rock_shade": lambda p, c: rock_shade(p),
        "door": t_dark, "stone_face": t_stone_face, "stone_rim": t_stone_rim,
        "trunk": lambda p, c: bark(p, pitch=0.7),
    }
    return Subject(
        name="philomena-butterfly-easter",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=B["beyes"] + [a for l in L for a in l.get("anthers", [])],
        details=[s_ for l in L for s_ in l.get("stamens", [])] + E["painted"] + [B["bsmile"]],
        halo=(B["halo_c"], B["halo_r"]),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
