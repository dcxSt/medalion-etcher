"""Zacchaeus the Raccoon - restoring fourfold (Luke 19:8). Reverse of zacchaeus-raccoon.

"If I have taken any thing from any man by false accusation, I restore him fourfold." The morning
after the dinner, Zacchaeus went from door to door in Jericho giving back four times everything he
had ever pocketed.

Morning in a quiet street of Jericho. On the left, the open door of a flat-roofed house: a hand
reaches out of the dark doorway, palm up. On the doorstep, set out in a neat row, four bulging money
bags, tied at the neck (the masked bandit's swag, going back). Zacchaeus (the front's raccoon: same
masked face, same ringed tail, from _zacchaeus_raccoon_common.py) stands up on his hind legs beside
them, haloed, hands clasped in front of him, head on one side, glancing at the door with a small
lopsided smile: a little sheepish. His ringed tail curls up behind him. Behind him the street runs
on to a lower house and a palm; the low sun (the hole) throws its rays across the sky.

(The brief's coins, cups, sandals and goose do not read at this size; four identical bags do.)

Design units are mm on the medallion. Every scenery region goes through ctx.T, so the scene follows
wherever the builder settles (about 1.05 mm per unit; K0, OFF0 below are only a check). `tidy`
folds scenery scraps into their neighbours.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _zacchaeus_raccoon_common import (Head, Tail, blade, hatch, paw, raccoon_textures, smooth,  # noqa: E402
                                       strokes, tidy, unit)

from medallion_lib import Subject, catmull, tex_hatch, tex_rings  # noqa: E402

K0, OFF0 = 1.0524, (-0.617, -1.369)   # where the builder places this design (mm per unit, offset in mm)
C0 = np.array([17.5, 17.5])

Y_STEP = 27.6        # top of the doorstep
Y_STREET = 29.3      # the street (front edge of the step)


def build(style):
    # ================================================================ Zacchaeus, standing
    HX, HY = 20.9, 19.85
    head = Head((HX, HY), 0.92, tilt=-9.0, look=(-0.85, 0.15))
    body = smooth([(HX - 2.5, 21.6), (HX - 3.5, 22.4), (HX - 4.0, 24.3), (HX - 4.35, 26.6), (HX - 3.95, 28.5),
                   (HX - 2.9, 29.45), (HX - 1.4, 29.75), (HX, 29.8), (HX + 1.4, 29.75), (HX + 2.9, 29.45),
                   (HX + 3.95, 28.5), (HX + 4.35, 26.6), (HX + 4.0, 24.3), (HX + 3.4, 22.8), (HX + 2.5, 21.9)], n=12)
    # feet: two soft bumps under him, one outline with the body, the toes painted
    feet = [affinity.rotate(affinity.scale(Point(x, 29.95).buffer(1.0, 48), 1.1, 0.6, origin=(x, 29.95)), a,
                            origin=(x, 29.95)) for x, a in ((HX - 1.5, 10), (HX + 1.5, -10))]
    toes = [LineString([(x + dx, 30.55 - 0.08 * abs(dx)), (x + dx * 0.9, 29.95)]) for x in (HX - 1.5, HX + 1.5)
            for dx in (-0.4, 0.0, 0.4)]
    # arms: flush with his sides down to the elbows, the forearms folded in front to the clasped hands
    def arm(sg):
        pts = [(HX + sg * 5.0, 21.4), (HX + sg * 2.65, 22.3), (HX + sg * 2.55, 23.9), (HX + sg * 1.7, 24.75),
               (HX + sg * 0.3, 24.85), (HX + sg * 0.3, 26.35), (HX + sg * 1.6, 26.55), (HX + sg * 3.1, 26.15),
               (HX + sg * 4.4, 25.4), (HX + sg * 5.0, 25.3)]
        return smooth(pts if sg < 0 else pts[::-1], n=8).intersection(body.buffer(-0.01))
    arm_l, arm_r = arm(-1), arm(1)
    hand_l, fing_hl = paw((HX - 0.8, 24.85), 1.55, 1.45, ang=-18, fingers=2)
    hand_r, fing_hr = paw((HX + 0.8, 24.85), 1.55, 1.45, ang=18, fingers=2)
    tail = Tail([(HX + 2.8, 27.2), (HX + 4.2, 27.45), (HX + 5.6, 26.5), (HX + 6.4, 24.7), (HX + 6.5, 22.7),
                 (HX + 6.0, 21.1)], [2.0, 2.45, 2.6, 2.55, 2.35, 2.1], n=6, start=1.6)

    # ================================================================ the house: door, hand, the fourfold
    DOOR = (4.6, 10.0, 14.0, Y_STEP)                       # x0, x1, y_top, y_bottom of the doorway
    # the hand reaching out of the dark doorway, palm up, from a sleeve
    palm = smooth([(9.9, 21.0), (10.9, 20.55), (12.3, 20.45), (13.7, 20.3), (14.75, 20.45), (14.85, 21.05),
                   (14.0, 21.5), (12.6, 21.95), (11.0, 22.3), (9.9, 22.35)], n=8)
    thumb = smooth([(11.7, 20.7), (12.3, 19.85), (13.0, 19.35), (13.6, 19.3), (13.75, 19.7), (13.2, 20.15),
                    (12.9, 20.55)], n=6)
    hand = unary_union([palm, thumb]).buffer(0.15).buffer(-0.15)
    cuff = Polygon([(8.4, 20.2), (10.4, 20.25), (10.45, 22.7), (8.4, 22.75)])
    hand_details = [LineString(catmull([(13.15, 19.45), (13.35, 19.75), (13.6, 19.6)], n=4)),        # thumbnail
                    LineString(catmull([(11.6, 21.85), (12.8, 21.55), (14.1, 21.15)], n=6)),         # fingers
                    LineString(catmull([(12.0, 21.2), (13.0, 21.0), (14.3, 20.8)], n=6))]

    # four money bags, tied at the neck, set out in a neat row on the doorstep
    BAGS = [8.15, 10.55, 12.95, 15.35]

    def bag(x, y, s=1.0):
        """A sack sitting on its flat bottom, its neck tied with a cord and the top frilled out."""
        pts = [(0, 0), (0.95, 0.0), (1.15, -0.25), (1.2, -0.9), (1.0, -1.55), (0.62, -1.98), (0.42, -2.2),
               (0.7, -2.45), (0.95, -2.85), (0.45, -2.68), (0.0, -2.82), (-0.45, -2.68), (-0.95, -2.85),
               (-0.7, -2.45), (-0.42, -2.2), (-0.62, -1.98), (-1.0, -1.55), (-1.2, -0.9), (-1.15, -0.25),
               (-0.95, 0.0)]
        return smooth([(x + s * px, y + s * py) for px, py in pts], n=6)

    bags = [bag(x, Y_STEP) for x in BAGS]
    bag_lines = []
    for x in BAGS:                                          # the cord round the neck and a fold or two
        bag_lines += [LineString(catmull([(x - 0.15, Y_STEP - 1.8), (x - 0.5, Y_STEP - 1.15), (x - 0.6, Y_STEP - 0.45)], n=5)),
                      LineString(catmull([(x + 0.3, Y_STEP - 1.75), (x + 0.5, Y_STEP - 1.25)], n=4))]

    body = unary_union([body] + feet).buffer(0.25).buffer(-0.25)
    raccoon = unary_union([head.sil, body, arm_l, arm_r, hand_l, hand_r, tail.shape])
    parts = [raccoon, hand] + bags
    leads = head.leads() + [
        body.exterior.difference(head.outline.buffer(-0.05)),
        arm_l.exterior.difference(unary_union([hand_l, hand_r]).buffer(-0.02)),
        arm_r.exterior.difference(unary_union([hand_l, hand_r]).buffer(-0.02)),
        hand_l.exterior, hand_r.exterior.difference(hand_l.buffer(-0.02)),
        tail.shape.exterior.difference(body.buffer(-0.05)),
    ] + [c.intersection(tail.shape).difference(body.buffer(-0.02)) for c in tail.cuts]

    arms = unary_union([arm_l, arm_r])
    hands = unary_union([hand_l, hand_r])

    def role_of(pt, pane):
        r = head.role(pt)
        if r:
            return r
        if hand.buffer(0.02).contains(pt):
            return "hand"
        for i, bg in enumerate(bags):
            if bg.buffer(0.02).contains(pt):
                return "bag_a" if i % 2 == 0 else "bag_b"
        if hands.buffer(0.02).contains(pt):
            return "r_paw"
        if tail.shape.buffer(0.02).contains(pt) and not body.contains(pt):
            return "r_tail_dark" if tail.dark(pt) else "r_tail_light"
        if arms.buffer(0.02).contains(pt):
            return "r_arm"
        if pt.y > 26.0:
            return "r_belly"
        return "r_fur"

    # ================================================================ scenery (mm on the medallion)
    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.01 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.2:
            print("WARNING: placement moved - set K0, OFF0 to the values below")
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.array(fr["hole_c"])
        regs = [{"poly": Point(*C0).buffer(20), "role": "sky_glow"}]
        RAYS = [-55, -28, -4, 20, 44, 68, 92, 116, 140, 164, 188, 212, 236]
        for i, a0 in enumerate(RAYS[:-1]):
            a1 = RAYS[i + 1]
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                 for a in np.linspace(a0, a1, 6)]
            regs.append({"poly": Polygon(pts), "role": "sky_glow" if i % 2 else "sky_plain"})
        # the far side of the street: a lower house and a palm
        palm_trunk = blade([(29.0, 24.0), (28.9, 19.0), (28.3, 13.6)], [1.3, 1.15, 1.0])
        regs.append({"poly": ctx.T(palm_trunk), "role": "palm_trunk"})
        crown = np.array([28.3, 13.2])
        for ang, ln in [(-160, 5.2), (-120, 4.6), (-70, 4.4), (-25, 4.8), (160, 4.6)]:
            d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
            tip = crown + d * ln
            mid = crown + d * ln * 0.55 + np.array([0, -0.5 if abs(ang) > 90 or ang < 0 else 0.4])
            fr_ = blade([tuple(crown), tuple(mid), tuple(tip)], [1.4, 1.5, 0.6])
            regs.append({"poly": ctx.T(fr_), "role": "frond"})
        far = Polygon([(24.5, 20.6), (36, 20.6), (36, Y_STREET), (24.5, Y_STREET)])
        regs.append({"poly": ctx.T(far), "role": "wall_far"})
        regs.append({"poly": ctx.T(box(28.2, 23.6, 29.8, Y_STREET)), "role": "door"})
        # the street
        regs.append({"poly": ctx.T(box(-5, Y_STREET, 40, 40)), "role": "street"})
        # the house on the left: wall up to its flat roof, the open doorway, the doorstep
        x0, x1, yt, yb = DOOR
        regs.append({"poly": ctx.T(box(-5, 11.0, 18.8, Y_STEP)), "role": "wall"})
        regs.append({"poly": ctx.T(box(-5, 10.2, 19.2, 11.0)), "role": "parapet"})
        regs.append({"poly": ctx.T(box(x0 - 0.8, yt - 1.0, x1 + 0.8, yt)), "role": "lintel"})
        regs.append({"poly": ctx.T(box(x0, yt, x1, yb)), "role": "door"})
        regs.append({"poly": ctx.T(Polygon([(x0, yt), (x0 + 1.9, yt + 0.9), (x0 + 1.9, yb - 0.5), (x0, yb)])), "role": "door_leaf"})
        regs.append({"poly": ctx.T(cuff), "role": "sleeve"})
        regs.append({"poly": ctx.T(box(-5, Y_STEP, 18.8, Y_STREET)), "role": "step"})
        return tidy(regs, fr["avail"], min_w=0.7, min_area=0.6, hard=("door", "door_leaf", "lintel", "sleeve"))

    # ================================================================ textures (mm)
    def fur(pane, ctx):
        return strokes(pane.buffer(-0.14), lambda p: unit([0.25 * np.sign(p[0] - ctx.Tp([(HX, 0)])[0][0] + 1e-6), 1.0]),
                       0.6, 0.55, 0.5, 3, curl=0.1, jitter=0.1)

    def belly_tex(pane, ctx):
        return strokes(pane.buffer(-0.2), unit([0.0, 1.0]), 0.9, 0.8, 0.4, 6, curl=0.05, jitter=0.1)

    def arm_tex(pane, ctx):
        """The forelegs: darker fur, close strokes running down the arm."""
        c = pane.centroid.x - ctx.Tp([(HX, 0)])[0][0]
        return hatch(pane.buffer(-0.1), 0.3, 72 if c < 0 else 108)

    def tail_dark(pane, ctx):
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.3, 45) + hatch(reg, 0.3, -45)

    def wall(pane, ctx):
        """Plastered mud brick: a few sparse courses."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.9, y1, 1.1)):
            xx = x0 + (1.3 if j % 2 else 0.2)
            while xx < x1:
                out.append(LineString([(xx, yy), (xx + 1.4, yy)]).intersection(reg))
                xx += 2.6
        return out

    def door(pane, ctx):
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.3, 45) + hatch(reg, 0.3, -45)

    def lintel(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.3, 0)

    def step(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.42, 90)

    def street(pane, ctx):
        """Beaten earth: sparse staggered dashes."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.45, y1, 0.65)):
            xx = x0 + (0.9 if j % 2 else 0.0)
            while xx < x1:
                out.append(LineString([(xx, yy), (xx + 0.7, yy)]).intersection(reg))
                xx += 1.8
        return out

    blank = lambda pane, ctx: []
    tex = raccoon_textures([head])
    tex.update({
        "r_fur": fur, "r_belly": belly_tex, "r_arm": arm_tex, "r_tail_dark": tail_dark, "r_tail_light": blank,
        "r_paw": blank, "hand": blank, "wall": wall,
        "bag_a": blank, "bag_b": blank,
        "door": door, "lintel": lintel, "step": step, "street": street,
        "parapet": lambda p, c: hatch(p.buffer(-0.08), 0.3, 90),
        "door_leaf": lambda p, c: hatch(p.buffer(-0.1), 0.5, 90),
        "sleeve": lambda p, c: hatch(p.buffer(-0.08), 0.3, 60),
        "wall_far": lambda p, c: hatch(p.buffer(-0.1), 0.5, 0),
        "palm_trunk": lambda p, c: hatch(p.buffer(-0.08), 0.3, 90),
        "frond": lambda p, c: hatch(p.buffer(-0.08), 0.36, 45),
        "sky_glow": lambda p, c: tex_rings(p, c.hole_c, 0.45),
        "sky_plain": lambda p, c: tex_hatch(p, 0.45, 0),
    })
    return Subject(
        name="zacchaeus-raccoon-fourfold",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=head.details("sheepish") + fing_hl + fing_hr + hand_details + bag_lines + toes,
        eyes=head.pupils,
        halo=(head.p(0, -0.45), 4.5),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
