"""Mandible the Ant - "Go to the ant, thou sluggard; consider her ways, and be wise" (Proverbs 6:6).

When Solomon wrote it he was looking at Mandible, who was at that moment carrying a grain of
wheat four times her own weight past a sloth who had been asleep in the same tree for eleven
years. The sloth is believed to have been Bonifacius.

Harvest. Mandible, a harvester ant, haloed, walks home along the level ground with a grain of
wheat in her jaws, bigger than her head, her elbowed antennae arched over it. Below the ground
the anthill is cut away: her granary, three dark chambers heaped with the same dotted grain,
joined by tunnels to the entrance crater in front of her. Above, on a bough in the left
shoulder, Bonifacius the Sloth (the cameo from his own coin, in his own pose: the same face mask
and eye stripes) hangs slung under the branch, fast asleep - head lolling, eyes shut, smiling.

Layout: design units are mm on the medallion. Her gaster and the grain meet the ring at the
sides, the deepest chamber rests on it at the bottom and the near antenna reaches the collar, so
the builder places the design at 1:1 (k = 1.000); scenery is mapped through ctx.T regardless, and
`scenery` warns if the placement drifts. Mandible herself is in _mandible_ant_common.py.

Generator notes (worked around here; the library is unchanged):
  * The sloth's eye stripes are painted solid inside the face and fur panes, not leaded: at cameo
    size a 0.3 mm lead ring round each stripe would leave no glass to fill. The shut eyes are
    scratched out of the paint.
  * The sky is hand-placed wedges (sky_rays=0) with no edge between ~212 and ~328 deg, where the
    collar tucks behind the ring and any edge leaves a crumb.
  * Solid strokes (legs, antennae, waist, tunnels) are 0.36 / 0.27 mm so the builder's nested lead
    fill lands its innermost lines on the centre line (other widths leave a glass hairline).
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
from medallion_lib import Subject, catmull  # noqa: E402

Y_G = 25.2                      # the ground
# sky wedges round the hole: (start angle in deg, y down, texture). No edge between ~212 and ~328 deg, where
# the collar meets the ring (they would leave crumbs); 240-300 is hidden behind the collar.
SKY = [(14, "horiz"), (135, "glow"), (205, "horiz"), (240, "glow"), (300, "glow"), (333, "horiz"), (353, "glow")]


def rot_pts(pts, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return np.asarray(pts, float) @ R.T


def snap(g):
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def build(style):
    # ------------------------------------------------------------------ Mandible
    S = 0.956
    P = Pose((11.47, Y_G - 5.6 * S), angle=0.0, s=S)
    A = Ant(P, body={"meso": 0.0, "head": 6.0},
            legs={"front": [(9.8, 1.9), (11.0, 4.8), (12.4, 5.6)],
                  "front_f": [(8.8, 2.3), (9.4, 4.9), (10.4, 5.6)],
                  "mid": [(4.4, 2.7), (3.6, 4.9), (2.6, 5.6)],
                  "mid_f": [(6.3, 2.6), (6.5, 4.9), (7.3, 5.6)],
                  "hind": [(0.6, 2.3), (-2.2, 4.8), (-4.0, 5.6)],
                  "hind_f": [(1.8, 2.7), (0.0, 4.9), (-1.3, 5.6)]},
            antennae=[[(13.05, -4.3), (13.3, -5.95), (14.5, -6.65), (16.0, -6.9), (17.4, -6.6), (18.35, -5.9)],
                      [(15.4, -5.0), (16.5, -5.4), (17.75, -5.2), (18.65, -4.45)]],
            carry=((18.3, -0.3), 6.6, 3.6, 12))

    # ------------------------------------------------------------------ the granary under the ground
    chambers = [((10.6, 27.7), 2.5, 1.4), ((17.5, 30.36), 3.05, 1.85), ((24.5, 27.6), 2.35, 1.35)]
    cham = [shapely.affinity.scale(Point(*c).buffer(1.0, 64), rx, ry) for c, rx, ry in chambers]
    tunnels_cl = [[(28.3, Y_G - 0.4), (28.15, 25.9), (26.5, 26.75)],          # entrance shaft -> right chamber
                  [(22.3, 27.25), (21.2, 28.1), (20.1, 28.95)],               # right -> middle
                  [(14.9, 28.95), (13.95, 27.95), (13.0, 27.15)]]             # middle -> left
    tunnels = []
    for t in tunnels_cl:
        c = catmull(t, n=6)
        tunnels.append(jointed(c, [0.36] * len(c)))
    nest = unary_union(cham + tunnels)
    # grain heaped on the floor of each chamber, the same plump dotted grains she carries; the heap sinks into
    # the floor (each grain is cut by the chamber wall), so the dark of the chamber is one clean piece above it
    GL, GW = 2.6, 1.35
    heaps = [[(-1.0, 0.62, 12), (1.05, 0.66, -10)],
             [(-1.8, 0.8, 16), (0.05, 0.98, -2), (1.85, 0.76, -16), (0.0, -0.2, 3)],
             [(-0.95, 0.58, -10), (0.95, 0.62, 12)]]
    grains = []
    for (c, rx, ry), ch, heap in zip(chambers, cham, heaps):
        inner = ch.buffer(-0.02)
        for dx, dy, ang in heap:
            grains.append(grain_shape((c[0] + dx, c[1] + dy), GL, GW, ang).intersection(inner))
    # the ones on top lie behind the ones on the floor
    vis = []
    for i, g in enumerate(grains):
        for h in grains[:i]:
            g = g.difference(h)
        vis.append(g.buffer(0))
    grains = vis

    parts = A.parts + [nest]
    leads = A.leads + [LineString(q.exterior.coords) for q in grains]

    def role_of(pt, pane):
        if nest.buffer(0.02).contains(pt):
            if any(q.buffer(0.03).contains(pt) for q in grains):
                return "store"
            return "cave"
        return A.role(pt)

    # ------------------------------------------------------------------ the scene (design units ~ mm)
    # Bonifacius, asleep, in the pose of his own coin: slung under a bough by his long arms and legs like a
    # hammock, his head at the near end turned to us (the same face mask and eye stripes), eyes shut, smiling
    bough_cl = [(1.0, 11.15), (4.5, 10.35), (8.0, 9.5), (11.6, 8.6)]
    BW = 1.05
    bough = Polygon(np.vstack([catmull([(x, y + BW / 2) for x, y in bough_cl], n=8),
                               catmull([(x, y - BW / 2) for x, y in bough_cl[::-1]], n=8)])).buffer(0)
    bough_c = catmull(bough_cl, n=20)

    def on_bough(x):
        return np.array([x, np.interp(x, bough_c[:, 0], bough_c[:, 1])])

    body = smooth([(5.6, 12.35), (7.2, 11.85), (8.9, 11.7), (10.2, 12.05), (10.8, 12.9), (10.35, 13.8),
                   (9.0, 14.35), (7.3, 14.5), (5.9, 14.3)], n=10)
    HC, HR = np.array([5.3, 13.85]), 1.72
    head = Point(*HC).buffer(HR, 64)
    grips = [(5.75, 1), (10.35, -1)]               # where the hands hold the bough, and which way the claws hook
    limbs = [jointed([(6.95, 12.7), tuple(on_bough(grips[0][0]) + (0.05, 0.62))], [1.15, 0.9]),
             jointed([(9.75, 12.55), tuple(on_bough(grips[1][0]) + (-0.05, 0.62))], [1.2, 0.9])]
    FC, FT = HC + (0.0, 0.1), -10.0                 # the face: centre and tilt (deg: his head lolls)

    def F(pts):
        return [tuple(p) for p in (rot_pts(pts, FT) + FC)]

    mask = smooth(F([(1.22 * np.cos(a), 1.0 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]),
                  n=6)
    stripes, lids = [], []
    for sg in (-1, 1):
        stripes.append(smooth(F([(sg * 0.2, -0.18), (sg * 0.55, -0.42), (sg * 0.95, -0.36), (sg * 1.35, -0.1),
                                 (sg * 1.8, 0.16), (sg * 1.8, 0.56), (sg * 1.2, 0.36), (sg * 0.78, 0.18),
                                 (sg * 0.38, 0.1)]), n=8).intersection(head.buffer(-0.1)))
        lids.append(LineString(catmull(F([(sg * 0.86 - 0.3, -0.12), (sg * 0.86, 0.06), (sg * 0.86 + 0.3, -0.12)]),
                                       n=6)))
    nose = F([(0.0, 0.2)])[0]
    smile = LineString(catmull(F([(-0.4, 0.56), (0.0, 0.72), (0.4, 0.56)]), n=6))
    claws = []
    for gx, sg in grips:                            # three hooked claws curled over the top of the bough
        for k in (-1, 0, 1):
            b0 = on_bough(gx + k * 0.3)
            claws.append(jointed([tuple(b0 + (0, 0.62)), tuple(b0 + (0.0, -0.3)),
                                  tuple(b0 + (sg * 0.22, -0.5))], [0.2, 0.18, 0.11]))
    claws = unary_union(claws)
    # the cameo is drawn, then grown a little about a point on the bough (his hands stay on it) and moved
    # off the ring: as big as the shoulder between the bough and her gaster allows
    SL, ANCHOR, SHIFT = 1.1, tuple(on_bough(8.05)), (0.3, 0.05)

    def grow(g):
        return shapely.affinity.translate(shapely.affinity.scale(g, SL, SL, origin=ANCHOR), *SHIFT)

    body, head, mask, claws, smile = grow(body), grow(head), grow(mask), grow(claws), grow(smile)
    limbs = [grow(lb) for lb in limbs]
    stripes = [grow(st) for st in stripes]
    lids = [grow(ld) for ld in lids]
    nose = grow(Point(*nose)).coords[0]

    def scenery(ctx, fr):
        if abs(ctx.k - 1) > 0.03 or np.hypot(*ctx.off) > 0.4:
            print("WARNING: placement k=%.4f off=(%.2f, %.2f) - re-check the layout" % (ctx.k, *ctx.off))
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        big = 60
        regs = []
        # the sky: wedges of light from the hole, placed by hand - none along her legs or antennae, one
        # between the sloth and her gaster; glow rings and plain lines alternate
        hc = np.asarray(fr["hole_c"])
        for i, (a0, role) in enumerate(SKY):
            a1 = SKY[(i + 1) % len(SKY)][0] + (360 if i + 1 == len(SKY) else 0)
            a = np.radians(np.linspace(a0, a1, 24))
            wedge = Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a])
            regs.append({"poly": wedge, "role": role})
        soil = Polygon([(-5, Y_G), (40, Y_G), (40, big), (-5, big)])
        # the nest's crater: a low ring of dug-out earth, the entrance shaft in the dip at its middle
        crater = Polygon(catmull([(25.6, Y_G + 0.4), (26.4, Y_G - 0.25), (27.35, Y_G - 0.95), (27.95, Y_G - 0.9),
                                  (28.3, Y_G - 0.55), (28.65, Y_G - 0.9), (29.35, Y_G - 1.0), (30.3, Y_G - 0.45),
                                  (31.4, Y_G + 0.4)], n=8)).buffer(0)
        regs.append({"poly": T(snap(soil.union(crater))), "role": "soil"})
        regs.append({"poly": T(snap(bough)), "role": "bark"})
        for lb in limbs:
            regs.append({"poly": T(snap(lb)), "role": "fur"})
        regs.append({"poly": T(snap(body)), "role": "fur"})
        regs.append({"poly": T(snap(head)), "role": "fur"})
        regs.append({"poly": T(snap(mask)), "role": "sloth_face"})
        return regs

    # ------------------------------------------------------------------ textures (mm)
    def t_soil(pane, ctx):
        rng = np.random.default_rng(5)
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.55)):
            for x in np.arange(x0 + (0.32 if j % 2 else 0), x1, 0.64):
                q = Point(x + rng.uniform(-0.18, 0.18), y + rng.uniform(-0.18, 0.18))
                if reg.contains(q):
                    out.append(q.buffer(rng.choice([0.05, 0.07, 0.1]), 6).exterior)
        return out

    def t_cave(pane, ctx):
        reg = pane.buffer(-0.07)
        return hatch_lines(reg, 0.34, 45) + hatch_lines(reg, 0.34, -45)

    def t_store(pane, ctx):
        """Stored grain: gold glass (dots), like the grain she carries."""
        return dots(pane.buffer(-0.17), 0.44, 0.065)

    def stripe_paint(pane, ctx):
        """The eye stripes, painted solid wherever they fall, with the shut eyes scratched out."""
        out = []
        lid_mm = unary_union([ctx.T(l).buffer(0.055) for l in lids])
        for st in stripes:
            g = ctx.T(st).intersection(pane.buffer(0.03)).difference(lid_mm)
            if not g.is_empty and g.area > 0.01:
                out += solid(g, grow=0.0)
        return out

    def t_fur(pane, ctx):
        """Shaggy hanging fur: short strokes falling straight down, kept off the stripes."""
        reg = pane.buffer(-0.1).difference(unary_union([ctx.T(st).buffer(0.12) for st in stripes]))
        rng = np.random.default_rng(9)
        x0, y0, x1, y1 = reg.bounds
        out = []
        for j, y in enumerate(np.arange(y0 - 0.2, y1 + 0.3, 0.55)):
            for x in np.arange(x0 + (0.19 if j % 2 else 0), x1, 0.38):
                p = np.array([x, y]) + rng.uniform(-0.07, 0.07, 2)
                out.append(LineString([p, p + (rng.uniform(-0.06, 0.06), 0.55)]).intersection(reg))
        return out + stripe_paint(pane, ctx)

    def t_face(pane, ctx):
        n = ctx.Tp([nose])[0]
        out = [ctx.T(smile).intersection(pane.buffer(-0.08))]
        out += solid(Point(*n).buffer(0.22 * SL * ctx.k, 16), grow=0.0)
        return out + stripe_paint(pane, ctx)

    def t_bark(pane, ctx):
        """Bark along the bough, and the sloth's claws hooked over it (painted solid)."""
        cl = ctx.T(claws)
        reg = pane.buffer(-0.1).difference(cl.buffer(0.12))
        line = ctx.T(LineString(bough_c))
        out = []
        for o in (-0.2, 0.0, 0.2):
            seg = line.offset_curve(o)
            Lo, t = seg.length, 0.3 + 0.4 * (o + 0.2)
            while t < Lo:                              # broken bark lines along the bough
                out.append(LineString([seg.interpolate(u).coords[0] for u in np.linspace(t, min(t + 1.6, Lo), 6)]).intersection(reg))
                t += 2.1
        return out + solid(cl.intersection(pane.buffer(0.2)), grow=0.0)

    tex = A.textures()
    tex.update({"soil": t_soil, "cave": t_cave, "store": t_store, "fur": t_fur, "sloth_face": t_face, "bark": t_bark})
    return Subject(
        name="mandible-ant",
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
