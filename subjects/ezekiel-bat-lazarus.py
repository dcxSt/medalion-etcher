"""Ezekiel the Bat - "Lazarus, come forth" (reverse of ezekiel-bat).

Ezekiel moved on from the ruined temple to a quiet tomb in Bethany, and was asleep upside down in it
on the fourth day when the stone was rolled away and a voice said "Lazarus, come forth" (John 11:43).
Ezekiel came forth first, and has been apologising ever since.

Dawn, close up on the tomb. Ezekiel bursts out of the dark doorway straight at us, startled, his
wings flung wide (the big wing display: the finger bones are the leads, the membrane between them
the glass, a Gothic window on each side), eyes wide, mouth a small O, his halo bright against the
darkness of the tomb behind him, his little feet dangling. A strip of white grave-cloth, snagged on
his foot, flutters out after him across the dark doorway, folding over once, frayed at the end. The
round stone stands rolled aside on the right, half across the doorway; the faceted rock face round
the dressed doorframe is lit from the dawn on the left; the sun comes up out of the hole.

Design units are mm on the medallion; his wingtips touch the ring on both sides, so the builder
lands at about k = 1, offset 0 (see the printed placement). Scenery and textures map design
geometry with ctx.T, so they stay registered with the subject.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ezekiel_bat_common import (Pose, dots, flying, grain, hatch_lines, resolve, snap, solid,  # noqa: E402
                                 strokes)

from medallion_lib import Subject, catmull, flat  # noqa: E402

CHEST = (17.5, 24.65)
Y_GROUND = 31.15                     # the level ground in front of the tomb
ARCH_C, ARCH_R = (17.5, 15.6), 7.35  # the doorway: a round-headed arch, its crown hidden behind the collar
FRAME_W = 1.0                        # the dressed-stone frame round the door
STONE_C, STONE_R = (23.95, 28.15), 2.95     # the round stone's face
STONE_T = 0.95                              # its thickness, seen past its right-hand edge
# the grave-cloth: its centre line from his foot, out under his left wing; it twists twice as it flutters
CLOTH = [(15.3, 29.15), (13.8, 29.25), (12.3, 28.8), (11.0, 28.05), (10.0, 27.2), (9.4, 26.4)]
CLOTH_W, TWISTS = 1.6, (0.5,)        # its width, and where along it (0..1) it folds over


def build(style):
    B = flying(Pose(CHEST, s=1.0))
    H = B["head"]
    leads = list(B["leads"])

    # the strip of grave-cloth: it turns over twice (front, back, front), frayed at the end
    cl = LineString(catmull(CLOTH, n=12))
    samples = np.linspace(0, 1, 120)
    pts = np.array([cl.interpolate(t, normalized=True).coords[0] for t in samples])
    tg = np.gradient(pts, axis=0)
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nr = np.c_[-tg[:, 1], tg[:, 0]]
    w = CLOTH_W * np.interp(samples, [0, 0.1, 1], [0.8, 1, 1.06])
    cloth = Polygon(np.vstack([pts + nr * w[:, None] / 2, (pts - nr * w[:, None] / 2)[::-1]])).buffer(0)
    folds = []
    for tw in TWISTS:
        i = int(round(tw * (len(samples) - 1)))
        folds.append(LineString([pts[i] - nr[i] * 1.3 - tg[i] * 0.75, pts[i] + nr[i] * 1.3 + tg[i] * 0.75]))
    i0 = int(round(TWISTS[0] * (len(samples) - 1)))
    cloth_back = Polygon(np.vstack([pts[i0:] + nr[i0:] * 2, (pts[i0:] - nr[i0:] * 2)[::-1]])).buffer(0)
    end, e_dir, e_n = pts[-1], tg[-1], nr[-1]
    fringe = [LineString([end + e_n * o + e_dir * 0.15, end + e_n * (o * 1.2) + e_dir * (0.9 + 0.3 * (k % 2))])
              for k, o in enumerate(np.linspace(-0.55, 0.55, 6))]
    parts = B["parts"] + [cloth]
    leads += [f.intersection(cloth.buffer(0.02)) for f in folds]
    edge_zone = unary_union(B["bands"]).buffer(0.05)            # the dark border band of each wing

    def role_of(pt, pane):
        for g_ in B["legs"] + B["thumbs"]:
            if g_.buffer(0.02).contains(pt) and not cloth.contains(pt):
                return "e_claw"
        if H["outline"].buffer(0.02).contains(pt):
            return {"ear": "e_ear", "muzzle": "e_muzzle", "fur": "e_face"}[H["zone"](pt)]
        if B["body"].buffer(0.02).contains(pt):
            return "e_fur"
        if cloth.buffer(0.02).contains(pt):
            return "e_cloth_back" if cloth_back.buffer(0.02).contains(pt) else "e_cloth"
        if edge_zone.contains(pt):
            return "e_edge"
        return "e_membrane"

    # ---------------- the tomb (mm) ----------------
    ax, ay = ARCH_C
    door = Point(ax, ay).buffer(ARCH_R, 128).union(box(ax - ARCH_R, ay, ax + ARCH_R, Y_GROUND + 0.3))
    frame = Point(ax, ay).buffer(ARCH_R + FRAME_W, 128).union(
        box(ax - ARCH_R - FRAME_W, ay, ax + ARCH_R + FRAME_W, Y_GROUND + 0.3))
    rock = Polygon([(-5, 40), (-5, 13.6), (2.5, 13.2), (6.0, 11.7), (9.5, 10.4), (12, 8), (23, 8), (25.5, 10.4),
                    (29.0, 11.7), (32.5, 13.2), (40, 13.6), (40, 40)])
    # ridges split the rock into facets: lit toward the dawn on the left, in shadow on the right
    ridges = [LineString([(5.2, 10.0), (6.0, 11.8), (7.1, 15.3), (6.4, 21.5), (7.0, 26.2), (5.9, 34.0), (5.7, 42.0)]),
              LineString([(29.8, 10.0), (29.0, 11.8), (27.9, 15.3), (28.6, 21.5), (29.2, 26.0), (30.5, 34.0), (30.7, 42.0)])]
    facets = [f for f in polygonize(unary_union([rock.exterior] + ridges)) if f.area > 0.05]
    face_e = Point(*STONE_C).buffer(STONE_R, 128)
    back_e = affinity.translate(face_e, STONE_T, 0.0)
    stone_all = unary_union([face_e, back_e]).convex_hull
    stone_face = face_e
    stone_boss = Point(*STONE_C).buffer(STONE_R - 0.75, 128)
    ground = box(-5, Y_GROUND, 40, 40)

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        regs = []
        for f in facets:
            # the rock faces the dawn on the left; beyond the right-hand ridge it turns into shadow
            c = np.array(f.representative_point().coords[0])
            shade = c[0] > 17.5 and ridges[1].distance(Point(*c)) > 0 and \
                np.cross(np.array(ridges[1].coords[-1]) - np.array(ridges[1].coords[0]),
                         c - np.array(ridges[1].interpolate(ridges[1].project(Point(*c))).coords[0])) < 0
            regs.append({"poly": T(f), "role": "rock_shade" if shade else "rock_lit"})
        regs += [{"poly": T(ground), "role": "ground"},
                 {"poly": T(frame), "role": "frame"},
                 {"poly": T(door), "role": "door"},
                 {"poly": T(stone_all), "role": "stone_tread"},
                 {"poly": T(stone_face), "role": "stone_rim"},
                 {"poly": T(stone_boss), "role": "stone_face"}]
        for r in regs:
            r["poly"] = snap(r["poly"])
        return resolve(regs, fr["avail"], sticky=("door", "stone_rim", "stone_face", "stone_tread"),
                       frozen=("stone_face",), min_r=0.35, min_area=0.6)

    # ---------------- textures (mm) ----------------
    def membrane(pane, ctx):
        """The wing membrane: leathery glass, its grain running out from the wrist along the bones."""
        c = np.array(pane.centroid.coords[0])
        w = ctx.Tp([min(B["wrists"], key=lambda q: np.hypot(*(np.asarray(q) - c)))])[0]
        v = c - w
        return hatch_lines(pane.buffer(-0.08), 0.36, np.degrees(np.arctan2(v[1], v[0])))

    def dark(pane, ctx):
        reg = pane.buffer(-0.07)
        return hatch_lines(reg, 0.3, 45) + hatch_lines(reg, 0.3, -45)

    eye_keep = unary_union([Point(*H["P"].p1((sg * 0.9, -0.28))).buffer(0.85 * H["P"].s) for sg in (1, -1)])

    def face(pane, ctx):
        """His golden fur round the face: short strokes combed back from the eyes, the eyes kept clear."""
        return strokes(pane.buffer(-0.12).difference(ctx.T(eye_keep)), (0.0, -1.0), 0.42, 0.4, 0.3, seed=5)

    def fur(pane, ctx):
        return strokes(pane.buffer(-0.12), (0.0, 1.0), 0.42, 0.4, 0.34, seed=4)

    def frame_tex(pane, ctx):
        """The dressed stone of the doorframe: voussoirs round the arch, courses down the jambs."""
        reg = pane.buffer(-0.1)
        c = ctx.Tp([ARCH_C])[0]
        out = []
        for a in np.radians(np.arange(180, 361, 15)):
            out += flat(LineString([c, c + 12 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        for yy in np.arange(ARCH_C[1] + 1.6, Y_GROUND, 1.6):
            out += flat(ctx.T(LineString([(0, yy), (35, yy)])).intersection(reg))
        return [l for l in out if l.length > 0.2]

    def rock_lit(pane, ctx):
        return grain(pane, seed=1)

    def rock_shade(pane, ctx):
        return hatch_lines(pane.buffer(-0.08), 0.5, 125)

    def ground_tex(pane, ctx):
        return dots(pane.buffer(-0.2), 0.6, 0.06, seed=2, jitter=0.12)

    def t_stone_rim(pane, ctx):
        """The bevelled edge of the stone's face, catching the dawn."""
        return grain(pane, seed=5, inset=0.18)

    def t_stone_face(pane, ctx):
        """The dressed face of the stone, shaded a little away from the light."""
        shade = pane.difference(affinity.translate(pane, -0.6, -0.6))
        return grain(pane.difference(shade.buffer(0.12)), seed=6) + hatch_lines(shade.buffer(-0.06), 0.3, 125)

    def t_stone_tread(pane, ctx):
        """The stone's thickness, turned away from the light: in shadow."""
        return hatch_lines(pane.buffer(-0.08), 0.3, 125)

    def t_cloth_back(pane, ctx):
        """The back of the linen, turned over by the twist: in shadow."""
        return hatch_lines(pane.buffer(-0.08), 0.42, 90)

    def cloth_front(pane, ctx):
        """White linen: clear glass."""
        return []

    tex = {"e_membrane": membrane, "e_fur": fur, "e_face": face,
           "e_muzzle": lambda p, c: [], "e_ear": dark, "e_claw": lambda p, c: [], "e_edge": dark,
           "e_cloth": cloth_front, "e_cloth_back": t_cloth_back,
           "rock_lit": rock_lit, "rock_shade": rock_shade, "ground": ground_tex,
           "frame": frame_tex, "door": dark, "stone_rim": t_stone_rim, "stone_face": t_stone_face,
           "stone_tread": t_stone_tread}

    details = list(H["details"]) + fringe
    for f_ in B["feet"]:
        details += solid(f_)

    return Subject(
        name="ezekiel-bat-lazarus",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=H["eyes"],
        details=details,
        halo=(B["halo_c"], 3.85),
        scenery=scenery,
        textures=tex,
    )
