"""Patmos the Eagle - on Patmos (Revelation 1:9-11; 4:1). Front; reverse: patmos-eagle-wings.

Patmos was the eagle who held the inkpot for the old apostle John in his cave on Patmos while he wrote down
the Revelation, which took a very long time and a great deal of ink.

Night over the island. Patmos (the shared figure in _patmos_eagle_common.py: hooked beak with a dark hook,
heavy scowling brow, golden head and hackles, haloed) perches in profile on the island's rock above a calm,
level sea: wing folded (scalloped coverts, long flight feathers with shaft and barbs), barred tail hanging
over the rock, the talons of his far foot gripping it. His near foot, in its shaggy feathered trouser, is
lifted forward and holds a squat inkwell up from below, talons hooked round both sides. Out of a red sleeve
at the right-hand rim comes the old apostle's hand, a fist dipping a long goose quill (curled tip, notched
vane) into the ink; below them a scroll lies unrolled on the rock between its two rolls, its writing only
lines. Above, "a door was opened in heaven" (Rev 4:1): the hole, light streaming out of it in alternate
wedges of streaks and night sky, and the seven stars of Rev 1:16 in an arc round it, one to a wedge. A
small island sits on the horizon to the left.

Design units are mm on the medallion. His crown just clears the collar, his tail reaches the rim at the
bottom and the scroll's right-hand roll touches it at the lower right, which pins the builder's placement at
about k = 1 (K0, OFF0). Scenery goes through ctx.T; the stars and sky wedges are laid out in mm round the
hole. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _patmos_eagle_common import (HeadFrame, blade, curve, dots, eagle_head, hatch, herringbone,  # noqa: E402
                                  lance, round_fringe, scale_rows, shag, smooth, solid, star_shape, strokes, talon,
                                  tidy, unit, wedge)

from medallion_lib import Subject, catmull, flat  # noqa: E402

K0, OFF0 = 1.0085, (0.078, -0.124)   # where the builder places this design (mm per unit, offset in mm)
DX, DY = -0.75, 0.0             # where the whole eagle sits (his outline below is drawn for DX = 0)
HF = HeadFrame((19.3 + DX, 18.25 + DY), 18, 1.15, 1)
GY = 29.0                      # the top of the rock under his feet
Y_H = 21.8                     # sea horizon
POT_C = (24.3, 25.3)           # the inkwell (a squat pot)
NIB = (24.35, 23.75)
Q_ANG = -64.0                  # the quill's heading from the nib


def mv(pts):
    return [(x + DX, y + DY) for x, y in pts]


def eagle():
    """Patmos perched on the rock in profile, facing right: one outline for head, neck and body, the folded
    wing over his side, the tail hanging over the rock, shaggy trousers; the near foot lifted (mm)."""
    hd = eagle_head(HF)
    H = HF
    body = smooth(hd["top"] + hd["low"] + mv(
        [(20.4, 20.5), (21.4, 21.6), (22.0, 23.1), (22.0, 24.7), (21.4, 26.0), (20.3, 27.0), (18.8, 27.5),
         (16.9, 27.5), (15.4, 26.8), (14.3, 25.3), (13.7, 23.3), (13.8, 21.3), (14.5, 19.6), (15.5, 18.0)]), n=12)
    wing = smooth(mv([(16.6, 18.3), (14.9, 19.2), (13.65, 21.2), (13.3, 23.6), (13.35, 26.0), (13.55, 28.5),
                      (13.8, 30.55), (14.6, 30.2), (15.5, 29.3), (16.5, 28.3), (17.6, 27.2), (18.6, 25.8),
                      (19.5, 24.0), (19.9, 22.0), (19.6, 20.3), (18.4, 19.0)]), n=10)
    tail = blade(mv([(15.7, 27.0), (15.1, 29.3), (14.9, 31.35)]), [2.9, 3.1, 3.3], n=10)
    tail = tail.buffer(0.3, join_style=1).buffer(-0.3, join_style=1)
    # trousers: the far leg standing on the rock, the near one reaching forward, cupping the inkwell from below
    far_leg = smooth(mv([(16.9, 26.2), (19.3, 26.0), (19.6, 27.3), (19.25, 28.1), (18.55, 27.85), (17.9, 28.15),
                         (17.3, 27.8), (16.9, 27.3)]), n=8)
    near_leg = smooth(mv([(19.4, 24.2), (21.4, 23.7), (22.6, 24.6), (23.2, 25.7), (23.15, 26.45), (22.65, 26.25),
                          (22.3, 26.75), (21.7, 26.3), (21.0, 26.6), (20.0, 26.3)]), n=8)
    # feet: big toes with hooked talons, painted solid - the far foot gripping the rock, the near one round the pot
    pc = np.array(POT_C)
    far_toes = [blade(mv([(18.75, 28.0), (19.45, 28.5), (20.4, 28.62)]), [0.46, 0.42, 0.38], n=6),
                blade(mv([(18.5, 28.05), (18.85, 28.55), (19.3, 28.8)]), [0.44, 0.4, 0.36], n=6),
                blade(mv([(17.9, 28.05), (17.35, 28.5), (16.8, 28.62)]), [0.46, 0.42, 0.38], n=6)]
    far_claws = [talon(mv([(20.35, 28.62)])[0], (0.8, 0.55), 0.72, 0.38, 1),
                 talon(mv([(19.25, 28.78)])[0], (0.7, 0.7), 0.55, 0.34, 1),
                 talon(mv([(16.85, 28.62)])[0], (-0.8, 0.55), 0.66, 0.36, -1)]
    k0 = np.array([22.5, 25.95])          # the near ankle, at the pot's lower left
    near_toes = [blade([tuple(k0), tuple(pc + (-0.95, 1.45)), tuple(pc + (0.3, 1.58)), tuple(pc + (1.3, 1.22)),
                        tuple(pc + (1.72, 0.55))], [0.46, 0.44, 0.42, 0.4, 0.38], n=6),
                 blade([tuple(k0 + (-0.05, -0.15)), tuple(pc + (-1.82, 0.2)), tuple(pc + (-1.75, -0.4))],
                       [0.46, 0.42, 0.38], n=6)]
    near_claws = [talon(tuple(pc + (1.7, 0.6)), (0.1, -1), 0.8, 0.4, -1),
                  talon(tuple(pc + (-1.76, -0.35)), (0.3, -1), 0.7, 0.38, 1)]
    # the golden hackles: crown and nape, and three lanceolate feathers lying over his shoulder
    base = Polygon([H(1.7, 1.55), H(0.4, 1.95), H(-0.9, 2.0), H(-2.4, 1.9), H(-3.6, 1.35), H(-4.6, 0.4),
                    H(-5, -3), H(2, -3)])
    tongues = [lance(H(-0.6, 1.6), H(-1.15, 3.15), 1.05), lance(H(-1.85, 1.7), H(-2.5, 3.2), 1.1),
               lance(H(-3.1, 1.3), H(-3.85, 2.7), 1.0)]
    gold = unary_union([base] + tongues).buffer(0.05).buffer(-0.05).intersection(unary_union([body, wing]))
    feet = unary_union(far_toes + near_toes + far_claws + near_claws)
    return dict(hd=hd, body=body, wing=wing, tail=tail, far_leg=far_leg, near_leg=near_leg, feet=feet, gold=gold)


def build(style):
    E = eagle()
    hd, body, wing, tail, gold = E["hd"], E["body"], E["wing"], E["tail"], E["gold"]
    sil = unary_union([body, wing, tail, E["far_leg"], E["near_leg"]])

    # ---- the inkwell in his toes: a squat pot with a neck and a rim; the quill dips into it ----
    pc = np.array(POT_C)
    pot = unary_union([smooth([(pc[0] - 1.35, pc[1] + 0.05), (pc[0] - 1.1, pc[1] - 0.7), (pc[0], pc[1] - 0.92),
                               (pc[0] + 1.1, pc[1] - 0.7), (pc[0] + 1.35, pc[1] + 0.05), (pc[0] + 1.05, pc[1] + 0.75),
                               (pc[0], pc[1] + 0.9), (pc[0] - 1.05, pc[1] + 0.75)], n=10),
                       box(pc[0] - 0.55, pc[1] - 1.4, pc[0] + 0.55, pc[1] - 0.7),
                       box(pc[0] - 0.8, pc[1] - 1.72, pc[0] + 0.8, pc[1] - 1.32)]).buffer(0.06).buffer(-0.06)
    # ---- the apostle's hand: a fist holding the quill upright, dipping it; out of his sleeve on the right ----
    nib = np.array(NIB)
    qd = np.array([np.cos(np.radians(Q_ANG)), np.sin(np.radians(Q_ANG))])
    qn = np.array([-qd[1], qd[0]])
    shaft = blade([tuple(nib + qd * 0.3), tuple(nib + qd * 5.6)], [0.22, 0.36], n=4)
    f0, f1 = 5.25, 10.1
    # the vane: broad on the far side of the shaft, narrow on the near side, a notch in its edge, the tip
    # curling over to the far side
    Q = lambda t, o: tuple(nib + qd * t - qn * o)
    feather = Polygon(catmull([Q(f0, 0.0), Q(f0 + 0.7, 0.6), Q(f0 + 1.7, 0.8), Q(f0 + 2.35, 0.78)], n=6).tolist()
                      + [Q(f0 + 2.45, 0.42)]
                      + catmull([Q(f0 + 2.75, 0.8), Q(f0 + 3.6, 0.72), Q(f1 - 0.35, 0.55), Q(f1, 0.62)], n=6).tolist()
                      + catmull([Q(f1, 0.62), Q(f1 - 0.2, 0.1), Q(f1 - 0.9, -0.3), Q(f0 + 1.5, -0.36),
                                 Q(f0 + 0.4, -0.2), Q(f0, 0.0)], n=6).tolist()).buffer(0)
    feather = feather.buffer(0.05).buffer(-0.05)
    barbs = [LineString([Q(t, 0.05), Q(t - 0.42, 0.62)]) for t in np.arange(f0 + 0.85, f1 - 0.3, 0.34)]
    fc = nib + qd * 3.95                      # the middle of the fist, on the quill
    FIST = [(-1.05, -0.75), (-0.2, -1.15), (0.9, -1.15), (1.75, -0.95), (2.1, -0.95), (2.15, 1.05), (1.7, 1.15),
            (0.6, 1.3), (-0.45, 1.2), (-1.05, 0.95), (-1.25, 0.6), (-1.2, -0.3)]
    hand = smooth([tuple(fc + p) for p in FIST], n=6)
    fingers = [curve([tuple(fc + p) for p in pts], n=4) for pts in (
        [(-1.2, -0.05), (-0.55, 0.05), (0.15, -0.05)], [(-1.15, 0.45), (-0.5, 0.55), (0.1, 0.5)])]
    thumb = curve([tuple(fc + p) for p in [(-0.7, -0.75), (0.1, -0.6), (0.9, -0.5)]], n=4)
    # ---- the scroll on the rock below: unrolled between two rolls, tilted, the right roll against the rim ----
    SC, SROT = (23.45, 28.55), -14.0
    SW, SH = 5.7, 2.15
    sheet = box(-SW / 2 + 0.45, -SH / 2 + 0.12, SW / 2 - 0.45, SH / 2 - 0.12)
    rolls0 = [smooth([(x - 0.44, -SH / 2 + 0.25), (x, -SH / 2), (x + 0.44, -SH / 2 + 0.25), (x + 0.44, SH / 2 - 0.25),
                      (x, SH / 2), (x - 0.44, SH / 2 - 0.25)], n=6) for x in (-SW / 2 + 0.44, SW / 2 - 0.44)]
    place_s = lambda g: affinity.translate(affinity.rotate(g, SROT, origin=(0, 0)), *SC)
    rolls = [place_s(r) for r in rolls0]
    scroll = unary_union([place_s(sheet)] + rolls).buffer(0.03).buffer(-0.03)
    writing = []
    rng = np.random.default_rng(5)
    for y in np.arange(-SH / 2 + 0.45, SH / 2 - 0.3, 0.36):
        x = -SW / 2 + 1.1
        while x < SW / 2 - 1.1:
            w = min(rng.uniform(0.35, 0.8), SW / 2 - 1.0 - x)
            if w > 0.2:
                xs = np.linspace(x, x + w, 6)
                writing.append(place_s(LineString(np.c_[xs, y + 0.035 * np.sin(xs * 9)])))
            x += w + 0.2

    parts = [sil, hd["beak"], pot, shaft, feather, hand, scroll]

    # ---- leads that follow the form ----
    wing_v = wing.difference(gold)
    cov = round_fringe(mv([(20.4, 22.75), (18.8, 23.3), (17.55, 23.3), (16.3, 22.85), (15.0, 22.3), (12.8, 21.9)]),
                       0.55, sweep=0.15)
    coverts_zone = Polygon(cov + mv([(12.0, 15.0), (22.0, 15.0)])).buffer(0).intersection(wing_v)
    flights_zone = wing_v.difference(coverts_zone)
    flights = [curve(mv([(18.4, 22.5), (17.0, 25.0), (15.9, 27.0), (15.0, 29.5), (14.4, 31.2)]), n=8),
               curve(mv([(15.9, 22.0), (14.8, 25.0), (14.3, 27.6), (14.1, 31.0)]), n=8)]
    flights = [f.intersection(flights_zone.buffer(0.01)) for f in flights]

    leads = [hd["beak"].exterior, gold.boundary, LineString(cov).intersection(wing_v.buffer(0.01)),
             wing.exterior.difference(gold.buffer(-0.02))] + flights
    leads += [tail.exterior.difference(wing.buffer(-0.02)).difference(body.buffer(-0.02))]
    leads += [E["far_leg"].exterior.difference(wing.buffer(-0.02)),
              E["near_leg"].exterior.difference(wing.buffer(-0.02))]
    leads += [pot.boundary, hand.exterior, feather.exterior.difference(hand.buffer(-0.02)),
              shaft.exterior.difference(pot.buffer(-0.02)).difference(hand.buffer(-0.02))]
    leads += [r.exterior for r in rolls]

    def role_of(pt, pane):
        if hd["beak"].buffer(0.02).contains(pt):
            return "pe_beak"
        if pot.buffer(0.02).contains(pt):
            return "pe_pot"
        if hand.buffer(0.02).contains(pt):
            return "pe_hand"
        if feather.buffer(0.02).contains(pt) or shaft.buffer(0.02).contains(pt):
            return "pe_quill"
        if scroll.buffer(0.02).contains(pt):
            return "pe_roll" if any(r.buffer(0.02).contains(pt) for r in rolls) else "pe_sheet"
        if gold.buffer(0.02).contains(pt):
            return "pe_nape"
        if E["far_leg"].buffer(0.02).contains(pt) or E["near_leg"].buffer(0.02).contains(pt):
            if not wing.buffer(-0.05).contains(pt):
                return "pe_trouser"
        if wing.buffer(0.02).contains(pt):
            return "pe_coverts" if coverts_zone.buffer(0.02).contains(pt) else "pe_flight"
        if tail.buffer(0.02).contains(pt) and not body.buffer(-0.05).contains(pt):
            return "pe_tail"
        return "pe_breast"

    # ---------------- the scene (mm) ----------------
    STARS = []                   # the seven stars round the door (mm), set by scenery()

    def rock_facets():
        """The island's rock under him: faceted, split by ridges, lit and shaded facets alternating."""
        top = [(-5, 30.1), (4.0, 29.9), (9.5, 29.6), (12.2, 29.05), (13.0, GY), (21.4, GY + 0.05), (23.0, 28.75),
               (26.5, 27.95), (30.0, 27.4), (40, 27.2)]
        rock = Polygon(top + [(40, 40), (-5, 40)]).buffer(0)
        ridges = [LineString([(8.6, 29.5), (9.6, 31.5), (9.2, 40)]),
                  LineString([(12.4, 29.0), (10.9, 31.2), (11.2, 40)]),
                  LineString([(22.1, 28.85), (23.4, 31.0), (23.0, 40)]),
                  LineString([(27.6, 27.7), (28.6, 30.0), (29.5, 40)])]
        out = []
        for i, f in enumerate(sorted(polygonize(unary_union([rock.exterior] + [r.intersection(rock.buffer(0.01))
                                                                                  for r in ridges])),
                                     key=lambda g: g.centroid.x)):
            if rock.buffer(0.01).contains(f.representative_point()):
                out.append((f, "pe_rock_lit" if i % 2 == 0 else "pe_rock_shade"))
        return out

    ROCKS = rock_facets()

    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.01 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.3:
            print(f"WARNING: placement moved (k={ctx.k:.4f}, off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})): re-check "
                  "the stars and wedges against the eagle and update K0, OFF0")
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []
        star_ang = [190, 168, 146, 124, -10, 12, 34]
        star_r = [8.85, 9.0, 9.6, 11.0, 8.85, 9.0, 9.6]
        STARS[:] = [hc + r * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) for a, r in zip(star_ang, star_r)]
        edges = [-64, -21, 1, 23, 45, 78, 112, 135, 157, 179, 201, 244]
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append({"poly": wedge(hc, lo, hi), "role": "pe_night" if i % 2 else "pe_light"})
        waves = [LineString([(x, y + 0.12 * np.sin(x * 1.7 + ph)) for x in np.arange(-2, 38, 0.2)])
                 for y, ph in ((24.0, 0.0), (26.6, 1.3))]
        regs.append({"poly": T(box(-5, Y_H, 40, 40)), "role": "pe_sea", "leads": [T(w) for w in waves]})
        regs.append({"poly": T(Polygon([(-5, Y_H), (2.6, Y_H - 0.9), (4.4, Y_H - 1.7), (5.6, Y_H - 1.45),
                                         (7.2, Y_H - 0.5), (8.6, Y_H)])), "role": "pe_isle"})
        for f, role in ROCKS:
            regs.append({"poly": T(f), "role": role})
        w0, w1 = fc + np.array([2.1, -1.0]), fc + np.array([2.15, 1.05])        # the wrist, top and bottom
        c0_, c1_ = w0 + (0.8, -0.2), w1 + (0.8, 0.35)
        sleeve = Polygon([tuple(w0), tuple(c0_), (40, w0[1] - 3.5), (40, w1[1] + 2.6), tuple(c1_), tuple(w1)])
        cuff = Polygon([tuple(w0), tuple(c0_), tuple(c1_), tuple(w1)])
        cm = (c0_ + c1_) / 2
        folds = [T(curve([tuple(cm + (-0.1, -0.2)), tuple(cm + (1.6, -0.45)), (33, cm[1] - 0.2)], n=8))]
        regs.append({"poly": T(sleeve), "role": "pe_sleeve", "leads": folds})
        regs.append({"poly": T(cuff), "role": "pe_cuff"})
        return tidy(regs, fr["avail"], min_w=0.8, min_area=0.8, hard=("pe_cuff", "pe_isle"))

    # ---------------- textures (mm) ----------------
    def with_stars(pane, lines_fn):
        """A sky pane's texture with any of the seven stars that lies wholly inside it: the star drawn as a clear
        five-pointed outline, the texture kept off a margin round it."""
        stars = [star_shape(c, 0.85) for c in STARS if pane.buffer(-0.2).contains(Point(*c).buffer(0.85))]
        keep = pane
        for s in stars:
            keep = keep.difference(s.buffer(0.28, join_style=2))
        return [s.exterior for s in stars] + lines_fn(keep)

    def light(pane, ctx):
        """Light pouring out of the opened door of heaven: fine streaks straight out of the hole."""
        hc = np.asarray(ctx.hole_c)

        def f(reg):
            out, inner = [], reg.buffer(-0.12)
            for a in np.linspace(0, 2 * np.pi, 240, endpoint=False):
                out += flat(LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(inner))
            return [l for l in out if l.length > 0.2]
        return with_stars(pane, f)

    def night(pane, ctx):
        """The night sky between the shafts of light: blue (level hatching)."""
        return with_stars(pane, lambda reg: hatch(reg.buffer(-0.08), 0.42, 0))

    def sea(pane, ctx):
        """A calm sea: rows of shallow wave dashes."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.5)):
            x = x0 - (0.75 if j % 2 else 0.0)
            while x < x1:
                xs = np.linspace(x, x + 1.1, 8)
                out += flat(LineString(np.c_[xs, y - 0.09 * np.sin((xs - x) / 1.1 * np.pi)]).intersection(reg))
                x += 1.55
        return out

    def nape(pane, ctx):
        """His golden head and hackles: short streaks combed down the neck, kept clear of the eye and brow."""
        eye = ctx.T(Point(*HF(0.15, -0.15)).buffer(0.95))
        d = unit(HF.v * 1.0 - HF.u * 0.45)
        return strokes(pane.buffer(-0.12).difference(eye), d, 0.42, 0.4, 0.5, 7, curl=0.08, jitter=0.08)

    tex = {
        "pe_beak": lambda p, c: [],
        "pe_pot": lambda p, c: hatch(p.buffer(-0.1), 0.34, 0),
        "pe_hand": lambda p, c: [],
        "pe_quill": lambda p, c: [],
        "pe_trouser": lambda p, c: shag(p.buffer(-0.12), (0.15, 1.0), seed=3),
        "pe_coverts": lambda p, c: scale_rows(p.buffer(-0.1), 0.55, -10),
        "pe_flight": lambda p, c: herringbone(p, angle=103, pitch=0.46, barb=36.0),
        "pe_tail": lambda p, c: herringbone(p, angle=97, pitch=0.5, barb=40.0),
        "pe_nape": nape,
        "pe_breast": lambda p, c: scale_rows(p.buffer(-0.1), 0.62, 0),
        "pe_light": light, "pe_night": night, "pe_sea": sea,
        "pe_isle": lambda p, c: hatch(p.buffer(-0.08), 0.3, -45),
        "pe_rock_lit": lambda p, c: dots(p.buffer(-0.2), 0.62, 0.055, seed=2, jitter=0.12),
        "pe_rock_shade": lambda p, c: hatch(p.buffer(-0.1), 0.36, 60),
        "pe_sleeve": lambda p, c: hatch(p.buffer(-0.1), 0.36, 90),
        "pe_cuff": lambda p, c: [],
        "pe_sheet": lambda p, c: [],
        "pe_roll": lambda p, c: hatch(p.buffer(-0.1), 0.3, 90),
    }

    details = list(hd["details"])
    details += solid(E["feet"], step=0.04, inset=0.0)
    details += [LineString([tuple(nib + qd * (f0 - 0.1)), tuple(nib + qd * (f1 - 0.3))])]      # the quill's rachis
    details += barbs
    details += fingers + [thumb] + writing
    return Subject(name="patmos-eagle", parts=parts, leads=leads, role_of=role_of, eyes=[hd["eye"]],
                   details=details, scenery=scenery, sky_rays=0, halo=(HF(-1.25, -0.45), 3.4), textures=tex)
