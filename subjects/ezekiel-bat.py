"""Ezekiel the Bat - the idols cast to the bats.

"In that day a man shall cast his idols of silver, and his idols of gold ... to the moles and to the
bats" (Isaiah 2:20). Ezekiel took it literally and spent sixty years living on a golden idol in a
ruined temple, which he found comfortable but cold.

Night in the ruined temple. Ezekiel hangs upside down in the middle of the window, wrapped in his
wings like a cloak (the long finger bones run down the cloak as its leads), his clawed feet gripping
the outstretched arm of a toppled golden idol, his halo upside down with him. He looks unimpressed.
The idol has fallen against a broken pillar on the right and leans there, stiff as ever: a golden
pillar-god in the Egyptian manner (the golden calf came out of Egypt) with a striped headcloth, a
broad beaded collar and staring almond eyes, cracked across, its arm still held out over the temple,
pointing. Its plinth went over with it. On the left the temple's broken columns; a crescent moon and stars in the night sky;
the paved floor below.

Design units are mm on the medallion. The moon (left) and the idol's headcloth (right) touch the ring
on either side and his ears rest on the ring at the bottom, so the builder lands at about k = 1,
offset 0 (see the printed placement). Scenery and textures map design geometry with ctx.T, so they
stay registered with the subject even if the placement drifts a little.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ezekiel_bat_common import (Pose, dots, grain, hatch_lines, hanging, rays_about,  # noqa: E402
                                 resolve, smooth, snap, solid, star_shape, strokes, wedge)

from medallion_lib import Subject, catmull, flat  # noqa: E402

GRIP = (17.5, 18.6)          # where his feet grip the underside of the idol's arm (mm)
ARM_TOP = 17.17               # the top edge of the arm above the grip
Y_FLOOR = 26.6                # the far edge of the temple floor (level)
TILT = 25.0                   # the idol's lean (degrees, its top toward the pillar on the right)
IDOL_BASE = (24.95, 27.8)     # the middle of the idol's broken-off foot
MOON_C, MOON_R = (5.65, 13.52), 2.2
SKY_EDGES = [140, 176, 208, 236, 304, 334, 370, 417, 500]   # deg from the hole, y down (90 = down)


def idol():
    """The golden idol, drawn upright about IDOL_BASE, then leaned TILT degrees."""
    bx, by = IDOL_BASE
    # a stiff pillar for a body, snapped off at the ankles (a jagged break)
    body = Polygon([(bx - 1.75, by - 0.1), (bx - 1.05, by + 0.15), (bx - 0.45, by - 0.25), (bx + 0.35, by + 0.1),
                    (bx + 1.0, by - 0.3), (bx + 1.75, by - 0.05), (bx + 2.2, by - 7.4), (bx + 2.25, by - 8.25),
                    (bx + 1.7, by - 8.95), (bx - 1.7, by - 8.95), (bx - 2.25, by - 8.25), (bx - 2.2, by - 7.4)])
    body = body.buffer(0.12).buffer(-0.12)
    hc = (bx, by - 11.25)                                   # the face's centre
    # the headcloth: round over the crown, flaring out past the jaw, its lappets falling on the chest
    nr = [(0.0, -2.95), (0.95, -2.85), (1.6, -2.3), (1.85, -1.2), (2.05, 0.2), (2.3, 1.35), (2.05, 1.6),
          (1.55, 1.7), (1.5, 2.75), (1.05, 2.9), (0.0, 2.65)]
    nemes = smooth([(hc[0] + x, hc[1] + y) for x, y in nr + [(-x, y) for x, y in nr[-2:0:-1]]], n=6)
    fr = [(0.0, -1.55), (0.85, -1.45), (1.2, -0.7), (1.15, 0.45), (0.8, 1.25), (0.0, 1.5)]
    face = smooth([(hc[0] + x, hc[1] + y) for x, y in fr + [(-x, y) for x, y in fr[-2:0:-1]]], n=8)
    collar = Point(bx, by - 9.3).buffer(3.05, 64).difference(Point(bx, by - 9.3).buffer(1.6, 64)).intersection(
        box(bx - 4, by - 9.3, bx + 4, by))
    lead_lines = [
        LineString([(bx - 3, by - 3.4), (bx + 3, by - 3.4)]),                                     # the belt
        LineString([(bx - 3, by - 2.5), (bx + 3, by - 2.5)]),
        LineString([(bx - 3.0, by - 6.0), (bx - 1.3, by - 5.55), (bx - 0.85, by - 5.95), (bx + 0.15, by - 4.7),
                    (bx + 0.6, by - 5.0), (bx + 3.0, by - 4.45)]),                               # the crack
    ]
    eyes = [(hc[0] + sg * 0.55, hc[1] - 0.3) for sg in (1, -1)]
    lean = lambda g: affinity.rotate(g, TILT, origin=IDOL_BASE)
    L = lambda pts: np.array(lean(LineString(pts)).coords)
    return {"body": lean(body), "face": lean(face), "nemes": lean(nemes),
            "collar": lean(collar), "leads": [lean(l) for l in lead_lines], "kilt_top": by - 2.5,
            "eyes": [tuple(L([e, e])[0]) for e in eyes], "hc": hc, "bx": bx, "by": by,
            "shoulder_top": L([(bx - 2.25, by - 8.35), (bx, by)])[0],
            "shoulder_low": L([(bx - 2.2, by - 6.9), (bx, by)])[0], "lean": lean, "L": L}


def build(style):
    B = hanging(Pose(GRIP, s=1.0))
    H = B["head"]
    I = idol()

    # its outstretched arm: from its left shoulder across under the collar to Ezekiel, stiff and
    # tapering, a bracelet near the wrist; the hand flat, palm down, the fingers together
    g = np.array(GRIP)
    wx = g[0] - 1.4                                          # the wrist
    top_at = lambda x: ARM_TOP + (x - g[0]) * 0.11
    s0, s1 = I["shoulder_top"], I["shoulder_low"]
    arm = Polygon([tuple(s0 + [0.3, -0.15]), (wx, top_at(wx)), (wx, g[1]), tuple(s1 + [0.3, 0.25])]).buffer(0)
    t0 = top_at(wx)
    hand = smooth([(wx + 0.3, t0 + 0.02), (wx - 0.8, t0 + 0.12), (wx - 1.7, t0 + 0.32), (wx - 2.3, t0 + 0.62),
                   (wx - 2.55, t0 + 1.0), (wx - 2.3, t0 + 1.3), (wx - 1.55, t0 + 1.38),          # fingertips
                   (wx - 1.35, g[1] + 0.22), (wx - 0.7, g[1] + 0.3), (wx + 0.3, g[1] + 0.02)], n=8)  # thumb
    knuckles = wx - 0.75
    fingers = [LineString(catmull([(knuckles, t0 + 0.5), (wx - 1.6, t0 + 0.62), (wx - 2.3, t0 + 0.9)], n=6)),
               LineString(catmull([(knuckles + 0.1, t0 + 1.05), (wx - 1.2, t0 + 1.2), (wx - 1.75, g[1] - 0.25)], n=6))]
    bracelet = [LineString([(wx + 2.3, g[1] - 3), (wx + 2.15, g[1] + 1)]),
                LineString([(wx + 3.35, g[1] - 3), (wx + 3.2, g[1] + 1)])]
    wrist_line = LineString([(wx + 0.05, g[1] - 3), (wx - 0.05, g[1] + 1)])

    # the crescent moon (left)
    moon = Point(*MOON_C).buffer(MOON_R, 96).difference(
        Point(MOON_C[0] + 1.0, MOON_C[1] - 0.65).buffer(MOON_R * 0.84, 96)).buffer(0)

    idol_parts = [I["body"], I["nemes"], I["face"], arm, hand]
    isil = unary_union(idol_parts)
    armhand = unary_union([arm, hand])
    parts = B["parts"] + idol_parts + [moon]
    leads = list(B["leads"])
    leads += [l.intersection(I["body"].buffer(0.02)) for l in I["leads"]]
    leads += [l.intersection(armhand.buffer(0.02)) for l in bracelet + [wrist_line]]
    # where the idol's pieces overlap: the headcloth over the body, the face on the headcloth, the
    # collar on the chest, the arm over the body
    leads += flat(I["nemes"].exterior.intersection(I["body"].buffer(-0.01)))
    leads += flat(I["face"].exterior.intersection(I["nemes"].buffer(-0.01)))
    leads += flat(I["collar"].boundary.intersection(I["body"].difference(I["nemes"]).buffer(-0.01)))
    leads += flat(I["body"].exterior.intersection(arm.buffer(-0.01)))
    # his legs: close their ends so the cloak and the arm stay separate pieces
    legs = unary_union(B["legs"])
    leads += flat(B["cloak"].exterior.intersection(legs.buffer(0.05)))
    leads += flat(arm.exterior.intersection(legs.buffer(0.05)))

    kilt = I["lean"](box(I["bx"] - 4, I["kilt_top"], I["bx"] + 4, I["by"] + 2))

    def role_of(pt, pane):
        if moon.buffer(0.02).contains(pt):
            return "e_moon"
        if isil.buffer(0.02).contains(pt) and not B["cloak"].contains(pt):
            if I["face"].buffer(0.02).contains(pt):
                return "e_face"
            if I["nemes"].buffer(0.02).contains(pt):
                return "e_nemes"
            if I["collar"].buffer(0.02).contains(pt):
                return "e_collar"
            if hand.buffer(0.02).contains(pt) and not arm.contains(pt):
                return "e_hand"
            if kilt.contains(pt):
                return "e_kilt"
            return "e_gold"
        for g_ in B["legs"] + B["thumbs"]:
            if g_.buffer(0.02).contains(pt):
                return "e_claw"
        if H["outline"].buffer(0.02).contains(pt):
            return {"ear": "e_ear", "muzzle": "e_muzzle", "fur": "e_fur"}[H["zone"](pt)]
        return "e_membrane"

    # ---------------- the scene (mm) ----------------
    colA = Polygon([(7.5, Y_FLOOR + 0.3), (7.5, 19.3), (8.1, 18.6), (8.6, 19.1), (9.2, 17.9), (9.9, 18.7),
                    (9.9, Y_FLOOR + 0.3)])
    colB = Polygon([(11.3, Y_FLOOR + 0.3), (11.3, 22.6), (11.9, 22.0), (12.5, 22.7), (13.3, 22.1),
                    (13.3, Y_FLOOR + 0.3)])
    drums = [LineString([(7, y), (10.5, y)]) for y in (21.6, 24.1)] + [LineString([(11, 24.6), (14, 24.6)])]
    pillar = Polygon([(27.6, Y_FLOOR + 0.3), (27.6, 18.2), (28.3, 17.5), (28.9, 18.0), (29.7, 16.9), (30.4, 17.6),
                      (31.4, 16.8), (33, 16.8), (33, Y_FLOOR + 0.3)])
    # the idol's plinth, which went over with it: a stone block still fixed under its broken feet
    bx_, by_ = IDOL_BASE
    plinth = I["lean"](Polygon([(bx_ - 2.5, by_ - 0.1), (bx_ + 2.5, by_ - 0.1), (bx_ + 2.5, by_ + 1.7),
                                (bx_ - 2.5, by_ + 1.7)]))
    plinth_cap = I["lean"](LineString([(bx_ - 3, by_ + 0.55), (bx_ + 3, by_ + 0.55)]))
    # the floor: level courses of big flagstones, the joints staggered
    courses = [Y_FLOOR, 28.55, 31.0, 40.0]
    stones = []
    for j, (y0, y1) in enumerate(zip(courses[:-1], courses[1:])):
        xs = [-5] + ([4.5, 9.8, 25.2, 30.5] if j % 2 == 0 else [7.2, 27.8]) + [40]
        for k_, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
            stones.append((box(x0, y0, x1, y1), "floor_a" if (j + k_) % 2 == 0 else "floor_b"))

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc_ = np.asarray(fr["hole_c"])
        T = ctx.T
        regs = []
        for a0, a1 in zip(SKY_EDGES[:-1], SKY_EDGES[1:]):
            regs.append({"poly": wedge(hc_, a0, a1), "role": "night"})
        for st, role in stones:
            regs.append({"poly": T(st), "role": role})
        regs.append({"poly": T(colA), "role": "column", "leads": [T(d) for d in drums[:2]]})
        regs.append({"poly": T(colB), "role": "column", "leads": [T(drums[2])]})
        regs.append({"poly": T(pillar), "role": "column_shade"})
        regs.append({"poly": T(plinth), "role": "plinth", "leads": [T(plinth_cap)]})
        for r in regs:
            r["poly"] = snap(r["poly"])
        return resolve(regs, fr["avail"], frozen=("night",), sticky=("column", "column_shade", "plinth"),
                       min_r=0.35, min_area=0.6)

    # ---------------- textures (mm) ----------------
    rng = np.random.default_rng(7)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.55)):
        for gx in np.arange(0.3 + (0.27 if j % 2 else 0), 35, 0.55):
            p = np.array([gx, gy]) + rng.uniform(-0.18, 0.18, 2)
            star_field.append((p, rng.choice([0.0, 0.0, 0.4, 0.5, 0.66], p=[0.35, 0.2, 0.22, 0.15, 0.08])))
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    placed = []

    def night(pane, ctx):
        """Dark glass (cross-hatch) with small clear stars."""
        reg = pane.buffer(-0.08)
        inner = pane.buffer(-0.3)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p, r in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            rr = r if r > 0 else 0.24
            if inner.is_empty or not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < 1.3 for q in placed):
                continue
            placed.append(p)
            if r > 0:
                s_ = star_shape(p, r, k=0.34)
                out.append(LineString(s_.exterior.coords))
                holes.append(s_.buffer(0.15, join_style="mitre"))
            else:
                out.append(LineString(Point(*p).buffer(0.09, 10).exterior.coords))
                holes.append(Point(*p).buffer(0.24, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch_lines(reg, 0.32, 45) + hatch_lines(reg, 0.32, -45)

    def membrane(pane, ctx):
        """The wing membrane: dark leathery glass, its grain running along the folded fingers."""
        reg = pane.buffer(-0.08)
        mrr = np.array(pane.minimum_rotated_rectangle.exterior.coords)
        e = [mrr[1] - mrr[0], mrr[2] - mrr[1]]
        v = max(e, key=lambda q: np.hypot(*q))
        return hatch_lines(reg, 0.36, np.degrees(np.arctan2(v[1], v[0])))

    eye_keep = unary_union([__import__("shapely").geometry.Point(*H["P"].p1((sg * 0.9, -0.28))).buffer(0.72)
                            for sg in (1, -1)])

    def fur(pane, ctx):
        """His golden fur: short strokes, combed back from the face (here: down, he is upside down)."""
        return strokes(pane.buffer(-0.12).difference(ctx.T(eye_keep)), (0.0, 1.0), 0.42, 0.4, 0.34, seed=3)

    toe_zone = unary_union(B["toes"]).buffer(0.14)

    def gold(pane, ctx):
        return dots(pane.buffer(-0.15).difference(ctx.T(toe_zone)), 0.5, 0.065)

    def idol_face(pane, ctx):
        """Its face: plain gold, the eyes long almonds lined in kohl, staring."""
        out = []
        hc = I["hc"]
        for sg in (1, -1):
            ex, ey = (sg * 0.55, -0.3)
            loc = lambda pts: ctx.Tp(I["L"]([(hc[0] + x, hc[1] + y) for x, y in pts]))
            almond = [(ex - 0.42, ey), (ex - 0.15, ey - 0.2), (ex + 0.15, ey - 0.2), (ex + 0.42, ey),
                      (ex + 0.15, ey + 0.17), (ex - 0.15, ey + 0.17), (ex - 0.42, ey)]
            out.append(LineString(loc(almond)))
            out.append(LineString(loc([(ex + sg * 0.42, ey), (ex + sg * 0.75, ey + 0.08)])))
        out += flat(ctx.T(LineString(I["L"]([(hc[0], hc[1] - 0.1), (hc[0] - 0.05, hc[1] + 0.55),
                                              (hc[0] + 0.2, hc[1] + 0.62)]))).intersection(pane.buffer(-0.08)))
        return out

    def nemes(pane, ctx):
        """The headcloth: gold and blue stripes (blue = lines square to the idol)."""
        return hatch_lines(pane.buffer(-0.08), 0.3, TILT)

    def collar(pane, ctx):
        """The broad collar: rows of beads radiating from the neck."""
        c = ctx.Tp(I["L"]([(I["bx"], I["by"] - 9.3), (I["bx"], I["by"] - 9.3)]))[0]
        return rays_about(pane.buffer(-0.1), c, 90)

    def kilt_tex(pane, ctx):
        """The pleated kilt: pleats running down the idol."""
        return hatch_lines(pane.buffer(-0.1), 0.34, 90 + TILT)

    def floor_a(pane, ctx):
        """Pale flagstones by moonlight: a sparse grain."""
        return grain(pane, seed=2, pitch=(0.8, 0.7))

    def floor_b(pane, ctx):
        """Dark flagstones (the floor is laid in two colours): close level lines."""
        return hatch_lines(pane.buffer(-0.1), 0.36, 0)

    def column(pane, ctx):
        """A fluted column, lit from the moon on the left: flutes as fine lines down it."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for xx in np.linspace(x0, x1, 5)[1:-1]:
            out += flat(LineString([(xx, y0 - 1), (xx, y1 + 1)]).intersection(reg))
        return out

    def column_shade(pane, ctx):
        return column(pane, ctx) + hatch_lines(pane.buffer(-0.1), 0.3, 90)

    tex = {"night": night, "e_membrane": membrane, "e_fur": fur, "e_muzzle": lambda p, c: [],
           "e_ear": lambda p, c: hatch_lines(p.buffer(-0.07), 0.3, 45) + hatch_lines(p.buffer(-0.07), 0.3, -45),
           "e_claw": lambda p, c: [], "e_moon": lambda p, c: [],
           "e_gold": gold, "e_hand": gold, "e_face": idol_face, "e_nemes": nemes, "e_collar": collar,
           "e_kilt": kilt_tex,
           "floor_a": floor_a, "floor_b": floor_b, "column": column, "column_shade": column_shade,
           "plinth": lambda p, c: grain(p, seed=5) + hatch_lines(p.buffer(-0.1).difference(
               affinity.translate(p, -0.9, 0)), 0.3, 90)}

    details = list(H["details"])
    for t in B["toes"]:
        details += solid(t)
    for f_ in fingers:
        details += flat(f_.intersection(hand.buffer(-0.2)))
    eyes = list(H["eyes"]) + [(e, 0.15) for e in I["eyes"]]

    return Subject(
        name="ezekiel-bat",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=eyes,
        details=details,
        halo=(H["P"].p1((0.0, -0.7)), 3.55),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
