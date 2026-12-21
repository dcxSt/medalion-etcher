"""Mandible the Ant, reverse - Joseph's granaries in Egypt (Genesis 41:48).

She had learned the trade in Egypt, where in the seven years of plenty she advised Joseph on
the storage of grain, and Pharaoh's granaries were laid out exactly like her nest.

Noon in Egypt; the hole is the sun and its rays stream across the sky. Mandible (the front's
ant, turned to face left), haloed, stands in Pharaoh's granary yard with her head up and both
antennae stretched toward the door of the great beehive granary, directing. Along the path in
front of her, her line of workers marches toward it, each with a grain of wheat held up in her
jaws as Mandible carries hers on the front - small black silhouettes of the same ant, with clear
gaps so the line never reads as a chain. A workers' basket (just the basket) stands full of
grain at the granary's foot. Far off behind her back, two pyramids.

Layout: design units are mm on the medallion. The granary meets the ring on the left, her gaster
on the right and her near antenna the collar, so the builder places the design at about 1:1
(k ~ 1.01); scenery (workers, pyramids, the far dome, sand, sky) is mapped through ctx.T.
The workers are scenery, filled solid, so their thin legs sit under 0.3 mm leads and each body
segment stays a pane of its own (as subject parts the 0.45 mm outline swallowed them). The sky is
hand-placed wedges, none where the collar meets the ring; the horizon is set above her waist so
it never cuts the notch at the petiole. Mandible herself is in _mandible_ant_common.py.
"""
import os
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _mandible_ant_common import (Ant, Pose, dots, grain_shape, hatch_lines, jointed, smooth,  # noqa: E402
                                  solid)
from medallion_lib import Subject, catmull, flat  # noqa: E402

Y_G = 24.8                      # where Mandible stands
Y_PATH = 29.0                   # the workers' path, in front of her
Y_FAR = 17.9                    # the horizon (the pyramids' feet)
# the sun's rays round the hole: (start angle in deg, y down, texture); no edge between ~212 and ~328 deg,
# where the collar meets the ring; 240-300 is hidden behind the collar
SKY = [(18, "sky"), (150, "ray"), (196, "sky"), (240, "ray"), (300, "ray"), (332, "sky"), (354, "ray")]


def snap(g):
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def worker(foot_x, y, s=1.0):
    """A small worker ant walking left with a grain of wheat in her jaws, held up in front of her (as
    Mandible carries hers on the front), in mm: (silhouette, grain). Painted as scenery: the silhouette is
    filled solid black (gaster, thorax and head are each big enough to be a pane of their own, joined by
    thin waist and neck), the grain is gold glass."""
    def M(pts):                                   # local (facing +x, feet at y=0) -> mm, mirrored to face left
        return [(foot_x - s * x, y + s * yy) for x, yy in pts]
    gaster = smooth(M([(-3.2, -1.45), (-2.95, -2.2), (-2.25, -2.45), (-1.5, -2.2), (-1.3, -1.6),
                       (-1.65, -1.05), (-2.45, -0.95)]), n=8)
    thorax = smooth(M([(-0.95, -1.7), (-0.7, -2.2), (0.0, -2.35), (0.6, -2.1), (0.75, -1.7), (0.2, -1.45),
                       (-0.55, -1.42)]), n=8)
    head = smooth(M([(0.95, -2.0), (1.15, -2.55), (1.7, -2.7), (2.15, -2.4), (2.15, -1.85), (1.6, -1.6)]), n=8)
    joins = [jointed(M([(-1.45, -1.65), (-0.85, -1.72)]), [0.3, 0.3]),                    # waist
             jointed(M([(0.65, -1.92), (1.05, -2.05)]), [0.3, 0.3])]                      # neck
    legs = [jointed(M(p), [0.27] * len(p)) for p in
            ([(0.4, -1.55), (1.05, -0.9), (1.4, 0.0)], [(0.0, -1.5), (0.1, -0.8), (-0.3, 0.0)],
             [(-0.4, -1.48), (-0.85, -0.65), (-1.5, 0.0)])]
    feel = jointed(M([(1.5, -2.6), (1.3, -3.35), (1.95, -3.75)]), [0.27] * 3)
    grain = grain_shape(M([(3.0, -2.75)])[0], 2.5 * s, 1.35 * s, -42)
    sil = unary_union([gaster, thorax, head, feel] + joins + legs).buffer(0.1).buffer(-0.1)
    return sil.difference(grain.buffer(0.01)), grain


def build(style):
    # ------------------------------------------------------------------ Mandible, pointing the way
    S = 0.8
    P = Pose((24.3, Y_G - 5.6 * S), angle=0.0, s=S, mirror=True)
    A = Ant(P, body={"meso": 0.0, "head": 10.0}, jaws=0.72,
            legs={"front": [(9.8, 1.9), (11.0, 4.8), (12.4, 5.6)],
                  "front_f": [(8.8, 2.3), (9.4, 4.9), (10.4, 5.6)],
                  "mid": [(4.4, 2.7), (3.6, 4.9), (2.6, 5.6)],
                  "mid_f": [(6.3, 2.6), (6.5, 4.9), (7.3, 5.6)],
                  "hind": [(0.6, 2.3), (-2.2, 4.8), (-4.0, 5.6)],
                  "hind_f": [(1.8, 2.7), (0.0, 4.9), (-1.3, 5.6)]},
            antennae=[[(13.0, -3.85), (13.45, -4.7), (15.0, -5.05), (16.4, -5.0), (17.5, -4.6), (18.2, -4.0)],
                      [(15.0, -3.35), (16.3, -3.2), (17.3, -2.75), (17.85, -2.2)]])

    # ------------------------------------------------------------------ the workers' baskets
    def basket(cx, by, w, h):
        """A woven basket seen a little from above: the body, and the oval of its open rim full of grain,
        a loop handle at each side: (basket, grain in the rim)."""
        rim_c, rx, ry = (cx, by - h), w / 2, 0.42
        body = Polygon(catmull([(cx - rx, rim_c[1]), (cx - w * 0.47, by - h * 0.45), (cx - w * 0.36, by - 0.05),
                                (cx + w * 0.36, by - 0.05), (cx + w * 0.47, by - h * 0.45), (cx + rx, rim_c[1])],
                               n=8).tolist()).buffer(0)
        mouth = shapely.affinity.scale(Point(*rim_c).buffer(1.0, 48), rx, ry)
        handles = [jointed([(cx + sg * (rx - 0.15), rim_c[1] + 0.05), (cx + sg * (rx + 0.3), rim_c[1] + 0.3),
                            (cx + sg * (rx - 0.05), rim_c[1] + 0.75)], [0.3, 0.3, 0.3]) for sg in (-1, 1)]
        return unary_union([body, mouth] + handles), mouth

    baskets = [basket(12.35, Y_G, 2.5, 1.9)]

    # ------------------------------------------------------------------ Pharaoh's granary
    # a tall beehive dome of mud brick with a door at its foot (a second one peeps out
    # behind it, painted as scenery)
    def dome(cx, base, w, h, foot=0.0):
        """A beehive granary: a tall dome, widest at its foot, rounding in steadily to its top."""
        prof = [(0.0, 0.5), (0.25, 0.485), (0.5, 0.44), (0.7, 0.37), (0.85, 0.28), (0.95, 0.17), (0.995, 0.06)]
        pts = [(cx - w * f, base - h * t) for t, f in prof] + [(cx, base - h)] + \
              [(cx + w * f, base - h * t) for t, f in prof[::-1]]
        ring = catmull(pts, n=12).tolist()
        if foot:
            ring += [(cx + w * 0.5, base + foot), (cx - w * 0.5, base + foot)]
        return Polygon(ring).buffer(0)

    GX, GW, GH = 7.2, 5.0, 11.8
    granary = dome(GX, Y_G, GW, GH)
    g_far = dome(3.6, Y_G - 1.0, 4.4, 7.4, foot=1.0)
    door = Polygon(catmull([(7.65, Y_G + 0.3), (7.65, Y_G - 1.5), (8.35, Y_G - 2.35), (9.05, Y_G - 1.5),
                            (9.05, Y_G + 0.3)], n=8).tolist()).buffer(0).intersection(granary.buffer(-0.02))

    # the line of workers on the path, marching left toward the granary, grain held high
    workers = [worker(x, Y_PATH, 0.85) for x in (11.6, 17.9, 24.2)]
    parts = A.parts + [b for b, _ in baskets] + [h for _, h in baskets] + [granary]
    leads = list(A.leads)
    leads += flat(door.exterior)
    for b, h in baskets:
        leads += flat(h.exterior)

    def role_of(pt, pane):
        if door.buffer(0.02).contains(pt):
            return "doorway"
        if granary.buffer(0.02).contains(pt):
            return "brick"
        for b, h in baskets:
            if h.buffer(0.02).contains(pt):
                return "heap"
            if b.buffer(0.02).contains(pt):
                return "basket"
        return A.role(pt)

    # the pyramids, far off in the right shoulder: lit face left, shaded face right
    def pyramid(ax, ay, half, base):
        ridge = (ax + half * 0.25, base)
        return (Polygon([(ax, ay), (ax - half, base), ridge]), Polygon([(ax, ay), ridge, (ax + half, base)]))

    pyrs = [pyramid(26.8, 12.4, 5.6, Y_FAR + 0.2), pyramid(20.9, 15.75, 2.4, Y_FAR + 0.2)]

    def scenery(ctx, fr):
        if abs(ctx.k - 1) > 0.03 or np.hypot(*ctx.off) > 0.5:
            print("WARNING: placement k=%.4f off=(%.2f, %.2f) - re-check the layout" % (ctx.k, *ctx.off))
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        regs = []
        hc = np.asarray(fr["hole_c"])
        for i, (a0, role) in enumerate(SKY):          # the sun's rays from the hole
            a1 = SKY[(i + 1) % len(SKY)][0] + (360 if i + 1 == len(SKY) else 0)
            a = np.radians(np.linspace(a0, a1, 24))
            regs.append({"poly": Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a]),
                         "role": role})
        for lit, shade in pyrs[::-1]:
            regs.append({"poly": T(snap(shade)), "role": "pyr_shade"})
            regs.append({"poly": T(snap(lit)), "role": "pyr_lit"})
        regs.append({"poly": T(snap(Polygon([(-5, Y_FAR), (40, Y_FAR), (40, 60), (-5, 60)]))), "role": "sand"})
        regs.append({"poly": T(snap(g_far)), "role": "brick_shade"})
        for body, grain in workers:
            regs.append({"poly": T(snap(body)), "role": "worker"})
            regs.append({"poly": T(snap(grain)), "role": "wgrain"})
        return regs

    # ------------------------------------------------------------------ textures (mm)
    def t_ray(pane, ctx):
        """Sunlight: fine streaks straight out from the sun."""
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        return [LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, 150, endpoint=False)]

    def t_sand(pane, ctx):
        rng = np.random.default_rng(3)
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.62)):
            for x in np.arange(x0 + (0.36 if j % 2 else 0), x1, 0.72):
                q = Point(x + rng.uniform(-0.15, 0.15), y + rng.uniform(-0.12, 0.12))
                if reg.contains(q):
                    out.append(q.buffer(0.06, 6).exterior)
        return out

    def t_brick(pane, ctx, shade=False):
        """Mud brick: courses of bricks, joints staggered."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y1 - 0.55, y0, -0.62)):
            out.append(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
            for x in np.arange(x0 + (0.6 if j % 2 else 0), x1, 1.2):
                out.append(LineString([(x, y), (x, y - 0.62)]).intersection(reg))
        if shade:
            out += hatch_lines(reg, 0.42, 45)
        return out

    def t_basket(pane, ctx):
        """Coiled basketry: the coils (horizontal lines) bound with slanted stitches between them."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        ys = np.arange(y0 + 0.36, y1, 0.42)
        for j, y in enumerate(ys):
            out.append(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
            for x in np.arange(x0 + (0.18 if j % 2 else 0), x1, 0.36):
                out.append(LineString([(x, y + 0.36), (x + 0.14, y + 0.06)]).intersection(reg))
        return out

    tex = A.textures()
    tex.update({
        "ray": t_ray, "sky": lambda p, c: hatch_lines(p.buffer(-0.07), 0.45, 0),
        "sand": t_sand, "brick": t_brick, "brick_shade": lambda p, c: t_brick(p, c, True),
        "doorway": lambda p, c: hatch_lines(p.buffer(-0.06), 0.3, 45) + hatch_lines(p.buffer(-0.06), 0.3, -45),
        "pyr_lit": lambda p, c: hatch_lines(p.buffer(-0.1), 0.62, 0),
        "pyr_shade": lambda p, c: hatch_lines(p.buffer(-0.08), 0.36, -60),
        "worker": lambda p, c: solid(p),
        "wgrain": lambda p, c: dots(p.buffer(-0.15), 0.4, 0.06),
        "heap": lambda p, c: dots(p.buffer(-0.12), 0.36, 0.06),
        "basket": t_basket,
    })
    return Subject(
        name="mandible-ant-granary",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=[(A.pupil, 0.42 * S)],
        halo=(A.halo_c, A.halo_r),
        avoid=A.avoid,
        sky_rays=0,
        scenery=scenery,
        textures=tex,
    )
