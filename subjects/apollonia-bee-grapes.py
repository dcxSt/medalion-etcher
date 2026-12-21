"""Apollonia the Honeybee - the land flowing with milk and honey (Numbers 13:23).

Her daughters followed the spies into Canaan and found a land flowing with milk and honey,
and a bunch of grapes so large it took two men to carry it on a pole.

The hole is the sun over Canaan; its rays fan across the sky above the spies' carrying pole,
which passes behind the sun and runs off both sides of the window (the two men are beyond the
frame: only the pole shows). From it hangs the enormous cluster of grapes, round grape panes with
the lower ones in front. Apollonia, big and haloed, buzzes in from the right with her legs
tucked up, reaching for the grapes. Below: the low hills of Canaan on a level horizon and a
meadow of flowers.

Design units are mm on the medallion; the pose and the cluster are placed so the builder
lands at k ~ 1, offset ~ 0 (see the printed placement).
"""
import os
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _apollonia_bee_common import (Pose, bee_role, bee_textures, dots, halo_textures, hatch_lines,  # noqa: E402
                                   make_bee, resolve)

from medallion_lib import Subject, catmull, flat  # noqa: E402

POLE_Y = (14.3, 15.4)             # the carrying pole: top and bottom edge (mm); it passes behind the sun
Y_HOR = 28.6                      # the horizon: the foot of the hills of Canaan, where the meadow begins
RIM_W = 0.8                       # the halo's pearled rim

# ---------------------------------------------------------------------------
# the cluster: grapes on a staggered lattice inside a bunch-shaped envelope
# ---------------------------------------------------------------------------
GR = 1.2                          # grape radius
GD = 2.0                          # lattice spacing (overlapping: no gaps between grapes)
CL_TOP = np.array([9.4, 17.75])   # centre of the top row
ENVELOPE = [(-5.3, -0.9), (-5.0, 2.7), (-3.6, 6.6), (-1.5, 10.0), (0.0, 12.2), (1.5, 10.0), (3.6, 6.6),
            (5.0, 2.7), (5.3, -0.9), (0.0, -1.6)]


def grapes():
    env = Polygon([tuple(CL_TOP + p) for p in ENVELOPE]).buffer(0)
    out = []
    for j in range(8):
        y = CL_TOP[1] + j * GD * 0.866
        off = GD / 2 if j % 2 else 0.0
        for i in range(-4, 5):
            x = CL_TOP[0] + i * GD + off
            if env.contains(Point(x, y)):
                out.append((x, y, j))
    return out


def build(style):
    B = make_bee("buzz", Pose((21.05, 22.2), angle=12.0, s=0.855, mirror=True), leg_w=0.335)   # limbs ~0.29 mm
    bee_sil = unary_union(B["parts"])
    hc, hr = np.asarray(B["halo_c"]), B["halo_r"]
    halo = Point(*hc).buffer(hr, 128)

    # ---------------- the grapes: lower rows in front, each grape the part of its disc not hidden
    gs = grapes()
    order = sorted(range(len(gs)), key=lambda i: (gs[i][2], -abs(gs[i][0] - CL_TOP[0])))   # back -> front
    discs = [Point(x, y).buffer(GR, 48) for x, y, _ in gs]
    cluster = unary_union(discs)
    grape_leads = []
    for n, i in enumerate(order):
        front = unary_union([discs[k] for k in order[n + 1:]]) if n + 1 < len(order) else Polygon()
        grape_leads += flat(discs[i].exterior.difference(front.buffer(0.01)))
    # the stalk from the pole down into the bunch
    sx = CL_TOP[0]
    stalk = Polygon([(sx - 0.5, POLE_Y[0] + 0.35), (sx + 0.5, POLE_Y[0] + 0.35), (sx + 0.55, CL_TOP[1]),
                     (sx - 0.55, CL_TOP[1])]).difference(cluster)          # it goes in behind the top grape
    fruit = unary_union([cluster, stalk])

    # ---------------- her halo, painted inside the subject: in front of the bunch, behind her
    parts = B["parts"] + [cluster, stalk, halo]
    leads = list(B["leads"])
    leads += [g for l in grape_leads for g in flat(l.difference(halo))]
    leads += flat(bee_sil.boundary.intersection(unary_union([fruit, halo]).buffer(0.02)))   # her outline over them
    leads += flat(halo.exterior.difference(bee_sil.buffer(-0.02)))
    leads += flat(Point(*hc).buffer(hr - RIM_W, 128).exterior.difference(bee_sil.buffer(-0.02)))

    centres = [np.array([x, y]) for x, y, _ in gs]

    def role_of(pt, pane):
        if bee_sil.buffer(0.02).contains(pt):
            return bee_role(B, pt)
        if halo.buffer(0.02).contains(pt):
            return "halo_pearls" if pt.distance(Point(*hc)) > hr - RIM_W else "halo_glory"
        if stalk.contains(pt) and not cluster.contains(pt):
            return "stalk"
        return "grape"

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hcen = np.asarray(fr["hole_c"])
        avail = fr["avail"]
        regs = []

        # the sky above the pole: the sun's rays
        def wedge(a0, a1):
            a = np.radians(np.linspace(a0, a1, 24))
            return Polygon([tuple(hcen)] + [tuple(hcen + 40 * np.array([np.cos(t), np.sin(t)])) for t in a])
        edges = [-90, -66, -42, -18, 6, 30, 54, 78, 102, 126, 150, 174, 198, 222, 246, 270]
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append({"poly": wedge(a0, a1).intersection(box(-1, -1, 36, Y_HOR + 0.5)),
                         "role": "sky_ray" if i % 2 else "sky_plain"})
        hills = [[(-1.0, Y_HOR), (2.0, 25.0), (5.5, 24.1), (9.5, 24.9), (13.5, Y_HOR)],
                 [(10.5, Y_HOR), (14.5, 25.4), (18.0, 24.6), (21.5, 25.3), (25.5, Y_HOR)],
                 [(22.5, Y_HOR), (26.5, 24.7), (30.0, 23.9), (33.5, 24.8), (36.5, Y_HOR)]]
        for k, h in enumerate(hills):
            pts = catmull(h, n=10).tolist()
            regs.append({"poly": Polygon(pts + [(h[-1][0], Y_HOR + 0.5), (h[0][0], Y_HOR + 0.5)]).buffer(0),
                         "role": "hill_a" if k % 2 == 0 else "hill_b"})
        regs.append({"poly": box(-1, Y_HOR, 36, 40), "role": "meadow"})
        # the pole, running off both sides of the window
        regs.append({"poly": ctx.T(box(-3, POLE_Y[0], 38, POLE_Y[1])), "role": "pole"})   # moves with the bunch
        for d in regs:
            if d["role"] not in ("sky_ray", "sky_plain"):
                d["poly"] = shapely.set_precision(d["poly"].buffer(0), 0.002)
        return resolve(regs, avail, sticky=("pole",), frozen=("sky_ray", "sky_plain"),
                       min_r=0.46, min_area=0.8, arm=0.43)

    # ---------------- textures (mm)
    def t_grape(pane, ctx):
        """Purple glass with a highlight toward the light (upper left)."""
        pt = np.array(pane.representative_point().coords[0])
        c = min(centres, key=lambda q: np.linalg.norm(q - pt))
        shine = Point(*(c + np.array([-0.42, -0.42]))).buffer(0.3, 24)
        reg = pane.buffer(-0.07).difference(shine.buffer(0.12))
        out = hatch_lines(reg, 0.34, -45)
        if pane.buffer(-0.05).contains(shine):
            out.append(LineString(shine.exterior.coords))
        return out

    def t_pole(pane, ctx):
        """Brown wood (heraldic red-brown: upright hatching), so the pole stands out from the sky."""
        return hatch_lines(pane.buffer(-0.07), 0.3, 90)

    def t_sky_ray(pane, ctx):
        reg = pane.buffer(-0.12)
        h = np.asarray(ctx.hole_c)
        return [g for a in np.linspace(0, 2 * np.pi, 160, endpoint=False)
                for g in flat(LineString([h, h + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
                if g.length > 0.2]

    def t_meadow(pane, ctx):
        """Stippled grass with little daisies."""
        rng = np.random.default_rng(3)
        reg = pane.buffer(-0.25)
        if reg.is_empty:
            return []
        out, placed = [], []
        x0, y0, x1, y1 = reg.bounds
        for _ in range(120):
            p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            if reg.contains(Point(*p).buffer(0.58)) and all(np.linalg.norm(p - q) > 2.4 for q in placed):
                placed.append(p)
                out.append(LineString(Point(*p).buffer(0.13, 10).exterior.coords))
                for a in np.arange(0, 2 * np.pi, 2 * np.pi / 6):
                    u = np.array([np.cos(a), np.sin(a)])
                    out.append(LineString(Point(*(p + u * 0.37)).buffer(0.17, 10).exterior.coords))
        rest = reg.difference(unary_union([Point(*q).buffer(0.8) for q in placed])) if placed else reg
        return out + dots(rest, 0.6, 0.05, seed=5, jitter=0.12)

    tex = bee_textures(B)
    tex.update(halo_textures(B, RIM_W))
    tex.update({"grape": t_grape, "stalk": lambda p, c: [], "pole": t_pole,
                "sky_ray": t_sky_ray, "sky_plain": lambda p, c: hatch_lines(p.buffer(-0.07), 0.45, 0),
                "sky_low": lambda p, c: hatch_lines(p.buffer(-0.07), 0.5, 0),
                "hill_a": lambda p, c: hatch_lines(p.buffer(-0.08), 0.4, 45),
                "hill_b": lambda p, c: hatch_lines(p.buffer(-0.08), 0.4, -45),
                "meadow": t_meadow})
    return Subject(
        name="apollonia-bee-grapes",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=B["eyes"],
        details=B["details"],
        halo=None,
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
