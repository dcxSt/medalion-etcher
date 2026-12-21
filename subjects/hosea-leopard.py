"""Hosea the Leopard - "Can the leopard change his spots?" (Jeremiah 13:23).  Front; the reverse is hosea-leopard-kid.

"Jeremiah asked whether the leopard could change his spots, and Hosea, who was standing within earshot, took it
as a challenge. He spent seven years in the Jordan with a scrubbing brush, and every one of his spots is still
exactly where it was."

Hosea stands knee-deep in the Jordan, side on, facing right, haloed: a lean, long leopard (round domed head, short
deep muzzle, heavy white chin, small round ear, long spotted tail), his coat covered in bold rosettes - broken
rings of black crescents round gold centres, the joke of the coin. His tail curls up over his back and holds a
scrubbing brush by its knob, scrubbing his hips: a wooden block over a deep band of bristles, suds foaming out
at both ends, soap bubbles (clear, each with a bright highlight) drifting up into the sky and caught in the
loop of his tail. Every spot is still there. He rolls his eye back at the brush under a dubious brow, mouth
turned down. A heron stands on one leg in the shallows under his chin, crest streaming, bill cocked up at him,
puzzled; a bulrush grows behind it at the right. The river is level: wavy far water out to the bank, dashed
near water at the bottom with ripples spreading from his legs. The sun is the hole; its rays fill the sky.

The leopard (head, tail, rosettes, textures) is shared with the reverse (_hosea_leopard_common.py). Design units
are mm on the medallion; the builder lands at about 0.97 mm/unit and the scenery goes through ctx.T, so it stays
registered to him. The fit is set by his tail's crown and the bubbles near the collar, his rump and the heron on
the ring. Notes:
  * The brush lies over his back: the body's panel leads are cut where the brush and suds cover them.
  * The heron's bill, crest and leg are thinner than 0.45 mm: they etch as solid black strokes (SKILL.md).
  * The bulrush's stem is a scenery lead (a solid stroke), only its head is a pane.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _hosea_leopard_common as lc  # noqa: E402
import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject  # noqa: E402

WL = 27.0                        # the waterline at his knees (design units ~ mm)
Y_BANK = 19.8                    # the far bank of the Jordan
HC, HTILT = (27.7, 14.3), 6.0    # his eye, and the head's tilt (nose down)
BRUSH_C, BRUSH_A = (10.6, 15.75), -9.0     # the brush on his hips: centre, angle (deg)
BUBBLES = [(8.5, 8.7, 0.9), (7.85, 13.95, 0.62), (26.1, 7.9, 0.8), (5.6, 9.6, 0.5), (28.25, 8.65, 0.52)]
RUSH = ((31.0, 28.0), (31.35, 20.2), (31.5, 17.6))           # the bulrush: foot, neck (top of the stem), tip
HX, HY = 0.55, 0.85                                          # the heron's offset from where it was drawn
RIPPLES = [(9.15, 3.0, 0.95), (9.15, 4.7, 1.9), (21.4, 3.9, 0.95), (21.4, 5.7, 1.9)]   # (centre x, rx, ry)


def Hp(pts):
    return [(x + HX, y + HY) for x, y in pts]


def build(style):
    head = lc.Head(HC, s=1.0, tilt=HTILT, eyes="open", look=(-0.9, -0.4), mouth="frown", brow=0.7)

    # ---------------- Hosea, standing knee-deep, facing right ----------------
    # one outline: the head's top and underside, then throat -> chest -> the near foreleg -> belly -> the near
    # hind leg -> buttock -> rump -> back -> withers -> the top of the neck
    body = lc.smooth(head.top + head.under + [
        (24.6, 17.6), (24.8, 19.6), (24.4, 21.4), (23.4, 22.8), (22.4, 23.8), (22.3, 28.2), (19.7, 28.2), (19.5, 25.0),
        (17.8, 24.4), (15.6, 24.0), (13.6, 23.9), (12.2, 24.2), (11.0, 25.2), (10.7, 28.2), (7.6, 28.2), (7.3, 26.3),
        (6.4, 24.6), (5.6, 22.7), (5.4, 20.6), (5.9, 18.7), (7.1, 17.3), (8.9, 16.6), (11.3, 16.45), (14.0, 16.7),
        (16.6, 16.55), (19.0, 16.0), (21.0, 15.4), (22.6, 14.6)], n=10)
    far_hind = lc.blade([(12.9, 21.0), (13.5, 24.0), (13.4, 28.2)], [2.6, 2.2, 2.05])
    far_fore = lc.blade([(23.0, 21.0), (23.7, 24.5), (23.9, 28.2)], [2.4, 2.1, 2.0])
    # the tail: up from the rump, over in a hook, its dark tip curled round the brush's knob
    tail = lc.Tail([(6.9, 17.6), (5.7, 15.8), (5.6, 13.4), (6.6, 11.6), (8.4, 11.0), (9.9, 11.8), (10.55, 13.1)],
                   [1.85, 1.7, 1.55, 1.42, 1.32, 1.22, 1.12], dark=0.2)
    above = box(-5, -5, 40, WL)
    leopard = unary_union([body, far_hind, far_fore, tail.shape, head.ear]).buffer(0)
    leopard = lc.snap(leopard.intersection(above))

    # ---------------- the scrubbing brush on his hips, and the suds ----------------
    BF = lc.frame(BRUSH_C, BRUSH_A)
    block = lc.smooth(BF([(-2.3, -0.25), (-2.1, -1.05), (0.0, -1.2), (2.1, -1.05), (2.3, -0.25), (0.0, -0.15)]), n=8)
    bristle = Polygon(BF([(-2.1, -0.25), (2.1, -0.25), (2.05, 1.05), (-2.05, 1.05)]))
    knob = lc.blade(BF([(0.0, -1.0), (0.0, -1.95)]), [0.95, 0.95]).union(Point(*BF([(0.0, -2.0)])[0]).buffer(0.55, 24))
    brush = unary_union([block, bristle, knob]).buffer(0)
    suds = unary_union([Point(*BF([(x, y)])[0]).buffer(r, 24) for x, y, r in
                        [(-2.55, 0.75, 0.62), (-1.85, 1.35, 0.5), (2.55, 0.75, 0.62), (1.9, 1.35, 0.5)]])
    suds = suds.buffer(0.1).buffer(-0.1).difference(brush.buffer(0.02))

    # ---------------- the puzzled heron, on one leg in the shallows under his chin, looking up at him ----------
    hb = lc.smooth(Hp([(26.6, 22.3), (27.0, 21.3), (28.3, 20.85), (29.5, 21.25), (30.25, 22.05), (30.5, 22.85),
                       (29.7, 23.3), (28.3, 23.7), (27.2, 23.4)]), n=10)
    hn = lc.blade(Hp([(27.25, 21.6), (26.65, 20.75), (26.8, 19.95), (27.25, 19.35)]), [1.15, 0.95, 0.9, 0.95])
    # the head: an oval held cocked, a solid dagger of a bill pointing up at him, a black crest streaming back
    hh = lc.smooth(Hp([(28.0, 18.75), (27.75, 17.95), (27.0, 17.7), (26.4, 18.05), (26.45, 18.8), (27.2, 19.25)]), n=8)
    bill = Polygon(Hp([(26.7, 18.15), (25.3, 17.35), (26.6, 18.65)])).buffer(0.03)
    plume = lc.blade(Hp([(27.75, 18.0), (28.5, 17.7), (29.25, 17.75)]), [0.4, 0.3, 0.15])
    hleg = lc.blade(Hp([(28.55, 23.4), (28.65, 25.5), (28.7, 27.6)]), [0.4, 0.38, 0.38])
    wing = lc.curve(Hp([(26.4, 21.05), (27.2, 21.5), (28.2, 21.9), (29.4, 22.35), (30.3, 22.95), (31.0, 23.4)]), n=8)
    wing = wing.difference(lc.blade(Hp([(27.25, 21.6), (26.7, 20.8)]), [1.15, 0.92]))      # from the neck's base
    heron_eye = Hp([(27.0, 18.3)])[0]
    heron = unary_union([hb, hn, hh, bill, plume, hleg]).buffer(0.04).buffer(-0.04).intersection(above)

    parts = [leopard, brush, suds, heron]

    # ---------------- leads ----------------
    H = head.regions(leopard)
    leads = head.leads(body)
    leads += [far_hind.exterior.difference(body.buffer(-0.05)), far_fore.exterior.difference(body.buffer(-0.05)),
              body.exterior.intersection(far_hind.buffer(0.05)), body.exterior.intersection(far_fore.buffer(0.05)),
              body.exterior.intersection(tail.shape.buffer(0.05)),       # the rump in front of the tail's root
              tail.shape.exterior.difference(body.buffer(-0.05)), tail.cut.intersection(tail.shape),
              block.exterior, bristle.exterior, knob.exterior.difference(tail.shape.buffer(-0.02)), suds.boundary]
    shoulder = lc.curve([(21.6, 13.6), (20.3, 16.9), (19.6, 19.6), (19.85, 22.4), (19.6, 24.6), (19.3, 25.8)], n=10)
    haunch = lc.curve([(7.8, 15.0), (10.3, 18.2), (11.3, 20.8), (11.6, 23.2), (11.4, 25.6)], n=10)
    fore_z = Polygon(list(shoulder.coords) + [(40, 40), (40, -5)]).buffer(0)
    hind_z = Polygon(list(haunch.coords) + [(-5, 40), (-5, -5)]).buffer(0)
    barrel = body.difference(fore_z).difference(hind_z)
    belly_cl = lc.curve([(10.0, 22.6), (13.6, 22.6), (15.8, 22.7), (18.0, 23.0), (21.0, 23.5)], n=10)
    # the white of the chin runs on down the throat to the chest
    throat = lc.curve([head.p(-1.15, 3.25), head.p(-1.6, 2.4), (24.55, 16.75), (23.8, 17.6), (23.55, 18.8), (23.5, 19.9),
                       (23.1, 21.4), (22.4, 22.5), (22.0, 23.4), (22.15, 24.5), (22.8, 25.4)], n=10)
    on_top = unary_union([brush, suds]).buffer(-0.02)                     # the brush and suds lie over his back
    leads += [g.difference(on_top) for g in (shoulder, haunch, belly_cl.intersection(barrel), throat.intersection(body))]
    leads += [hn.exterior.intersection(hb.buffer(0.1)), hh.exterior.intersection(hn.buffer(0.05)), wing]
    belly = Polygon([(9, 22.6)] + list(belly_cl.coords) + [(21.0, 30), (9, 30)]).buffer(0)
    chest = Polygon(list(throat.coords) + [(21.9, 30), (40, 30), (40, head.p(-1.15, 3.25)[1])]).buffer(0)

    def wing_y(x):
        return 21.4 + HY + (x - 27.0 - HX) * 0.52

    def role_of(pt, pane):
        if brush.buffer(0.02).contains(pt):
            return "bristle" if bristle.buffer(0.02).contains(pt) else "wood"
        if suds.buffer(0.02).contains(pt):
            return "suds"
        if heron.buffer(0.02).contains(pt):
            if hb.buffer(0.02).contains(pt):
                return "h_body" if pt.y > wing_y(pt.x) else "h_breast"
            return "h_neck"
        if head.ear.buffer(0.02).contains(pt) and not body.buffer(-0.05).contains(pt):
            return "lp_ear"
        if tail.shape.buffer(0.02).contains(pt) and not body.buffer(-0.1).contains(pt):
            return "lp_dark" if tail.is_tip(pt) else "lp_tail"
        if (far_hind.contains(pt) or far_fore.contains(pt)) and not body.buffer(-0.1).contains(pt):
            return "lp_far"
        if chest.contains(pt) or H["jaw"].contains(pt):
            return "lp_white"
        if barrel.contains(pt) and belly.contains(pt):
            return "lp_white"
        return "lp_coat"

    # ---------------- the Jordan, the bulrush, the bubbles (design units -> mm through ctx.T) ----------------
    def scenery(ctx, fr):
        T = ctx.T
        th = np.linspace(0, np.pi, 61)
        # ripples spreading from his legs: the near halves of flat rings, ending on the waterline lead
        rings = [T(LineString(np.c_[cx + rx * np.cos(th), WL + ry * np.sin(th)])) for cx, rx, ry in RIPPLES]
        foot, neck, top = RUSH
        regs = [{"poly": T(box(-5, Y_BANK, 40, WL)), "role": "river_far",
                 "leads": [T(LineString([foot, neck]))]},                   # the bulrush's stem: a solid stroke
                {"poly": T(box(-5, WL, 40, 40)), "role": "river", "leads": rings}]
        rush = T(lc.blade([neck, ((neck[0] + top[0]) / 2, (neck[1] + top[1]) / 2), top], [0.95, 1.05, 0.8]))
        regs.append({"poly": rush, "role": "rush", "leads": [T(LineString([top, (top[0] + 0.1, top[1] - 0.9)]))]})
        for x, y, r in BUBBLES:
            regs.append({"poly": T(Point(x, y).buffer(r, 48)), "role": "bubble"})
        return regs

    # ---------------- painted glass (mm) ----------------
    rosettes = lc.rosette_field(box(4, 15, 26, 26), pitch=2.5, r=0.82, seed=5)
    spots = lc.spot_field(box(2, 8, 32, 30), pitch=1.0, r=0.19, seed=3)
    belly_spots = lc.spot_field(box(2, 8, 32, 30), pitch=1.5, r=0.15, seed=4)
    tex = lc.leopard_textures([head], rosettes, spots, belly_spots, tails=[tail])

    def bubble(pane, ctx):
        """A soap bubble: clear glass, with a bright window (a curved highlight) at its upper left."""
        c = pane.centroid
        x0, y0, x1, y1 = pane.bounds
        r = (x1 - x0) / 2
        th = np.linspace(np.radians(195), np.radians(255), 12)
        arc = LineString([(c.x + 0.6 * r * np.cos(t), c.y + 0.6 * r * np.sin(t)) for t in th])
        return [arc.buffer(0.06).exterior] if r > 0.4 else []

    def river(pane, ctx):
        """The near water: long level dashes."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.45)):
            x = x0 - (0.9 if j % 2 else 0.0)
            while x < x1:
                out += ml.flat(LineString([(x, y), (x + 1.5, y)]).intersection(reg))
                x += 1.95
        return out

    def river_far(pane, ctx):
        """The far water, out to the bank: gently wavy lines."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.42)):
            xs = np.arange(x0 - 1, x1 + 1, 0.05)
            out += ml.flat(LineString(np.c_[xs, y + 0.07 * np.sin(xs * 4.2 + j * 1.9)]).intersection(reg))
        return [g for g in out if g.length > 0.2]

    tex.update({
        "wood": lambda p, c: lc.hatch(p.buffer(-0.1), 0.3, BRUSH_A),                 # the brush's wooden block
        "bristle": lambda p, c: lc.hatch(p.buffer(-0.05), 0.24, BRUSH_A + 90),       # close-set bristles
        "suds": lambda p, c: [],                                                      # white foam
        "lp_far": lambda p, c: lc.hatch(p.buffer(-0.1), 0.3, 60),                    # his far legs, in shadow
        "river": river,
        "river_far": river_far,
        "rush": lambda p, c: lc.hatch(p.buffer(-0.08), 0.3, 45) + lc.hatch(p.buffer(-0.08), 0.3, -45),
        "bubble": bubble,
        "h_body": lambda p, c: lc.hatch(p.buffer(-0.1), 0.32, 0),                    # the heron's grey-blue wing
        "h_neck": lambda p, c: [],
        "h_breast": lambda p, c: [],
    })

    return Subject(name="hosea-leopard", parts=parts, leads=leads, role_of=role_of,
                   details=head.details(), eyes=head.eyes() + [(heron_eye, 0.15)],
                   halo=(head.p(-0.9, -0.7), 3.9),
                   scenery=scenery, textures=tex)
