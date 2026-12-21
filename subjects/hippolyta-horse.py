"""Hippolyta the Horse - the road to Damascus (Acts 9:3). Front of the pair (reverse: hippolyta-horse-rider).

"And as he journeyed, he came near Damascus: and suddenly there shined round about him a light from heaven:
and he fell to the earth."

Hippolyta, the grey Arabian mare (the shared figure of _hippolyta_horse_common.py), rears up on the road as
the light from heaven bursts out of the hole and strikes down across the whole sky in a fan of shafts. Her
eyes are shut tight (she had the sense to). Her rider is gone: only his crested helmet, rolled away behind
her, and his sword, flung under her forelegs, lie in the dust of the road. Behind her, low on a level
horizon, the crenellated walls and towers of Damascus.

The brief also had his cloak in the dust; at 35 mm every version of it (a fan of folds, a heap with a
zigzag hem, a long drape) read as a shell, a crown, a rock or a blob, so it is left out: the helmet and the
sword tell it.

Design units are mm on the medallion; the scenery is drawn through ctx.T so it follows the builder's
placement, except the shafts of light, which come from the hole itself. The light's fan is chosen by
fan_angles with erode=0.2, so no shaft edge grazes a tip of the mare or a merlon and leaves a crumb.
Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hippolyta_horse_common import (Frame, blade, dots, fan_angles, flat, hatch, horse, horse_textures,  # noqa: E402
                                     tidy, wedge)

from medallion_lib import Subject  # noqa: E402

Y_H = 23.0                       # the horizon: the foot of the walls of Damascus (level)


def helmet(c, k=0.9, face=-1):
    """A Roman helmet, set down on the road: the bronze bowl with its brow and flared neck guard, and the red
    horsehair crest arching over it from front to back. c = the middle of its rim; face = -1 looks left.
    Returns dict(bowl, crest)."""
    F = lambda x, y: (c[0] + face * -x * k, c[1] + y * k)          # x > 0 toward the back of the helmet
    th = np.linspace(np.pi, 0, 30)
    bowl = Polygon([F(-1.6, 0.0)] + [F(1.5 * np.cos(t) * 1.03, -1.75 * np.sin(t)) for t in th] +
                   [F(1.5, 0.0), F(2.4, 0.5), F(2.3, 0.82), F(1.2, 0.5), F(-1.15, 0.5), F(-2.0, 0.42)]).buffer(0)
    crest = blade([F(-1.2, -1.15), F(-0.65, -2.3), F(0.4, -2.85), F(1.45, -2.45), F(2.05, -1.45)],
                  [0.5, 1.05, 1.2, 1.05, 0.4])
    return dict(bowl=bowl, crest=crest)


def gladius(p0, ang_deg, k=1.0):
    """A short sword lying on the road: a round pommel, grip and guard, a broad bright blade to a point.
    p0 = the pommel; ang_deg = direction of the blade (page degrees, y down)."""
    F = Frame(p0, -ang_deg, k)
    pommel = Point(*F(0, 0)).buffer(0.66 * k, 24)
    grip = Polygon(F.pts([(0.5, 0.21), (1.5, 0.21), (1.5, -0.21), (0.5, -0.21)]))
    guard = Polygon(F.pts([(1.45, 0.78), (1.85, 0.78), (1.85, -0.78), (1.45, -0.78)]))
    bl = Polygon(F.pts([(1.8, 0.6), (4.0, 0.52), (5.6, 0.6), (6.6, 0.32), (7.2, 0.0), (6.6, -0.32), (5.6, -0.6),
                        (4.0, -0.52), (1.8, -0.6)])).buffer(0)
    return dict(pommel=pommel, grip=grip, guard=guard, blade=bl, F=F)


def build(style):
    D = horse("rear", eye="shut")

    # ---------------- the rider's things, in the dust ----------------
    # his helmet rolled away behind her, and his sword flung under her forelegs
    HM = helmet((10.2, 28.4), 1.15, face=-1)
    helm = unary_union([HM["bowl"], HM["crest"]]).buffer(0.08).buffer(-0.08)
    SW = gladius((25.15, 29.15), -40.0, 0.82)
    hilt = unary_union([SW["pommel"], SW["grip"], SW["guard"]])
    sword = unary_union([hilt, SW["blade"]])
    parts = [D["sil"], helm, sword]

    leads = list(D["leads"])
    leads += [HM["crest"].exterior]
    # the sword: the blade a pane of bright steel; grip and guard are doubled leads that merge into solid straps
    F = SW["F"]
    leads += [SW["blade"].exterior, SW["pommel"].exterior]
    # the pommel a solid ball (a ring pommel made the sword read as a key): nested closed leads fill it, and a
    # diameter across the innermost ring closes the pinhole a closed ring leaves at its centre
    leads += [LineString(SW["pommel"].buffer(-d).exterior.coords) for d in (0.12, 0.24, 0.36)
              if not SW["pommel"].buffer(-d).is_empty]
    pc = np.array(SW["pommel"].centroid.coords[0])
    r_in = 0.66 * 0.82 - 0.36
    leads += [LineString([tuple(pc - [r_in, 0]), tuple(pc + [r_in, 0])])]
    leads += [LineString(F.pts([(0.64, d), (1.55, d)])) for d in (-0.11, 0.11)]
    leads += [LineString(F.pts([(1.65 + d, -0.72), (1.65 + d, 0.72)])) for d in (-0.1, 0.1)]

    def role_of(pt, pane):
        if helm.buffer(0.05).contains(pt):
            if HM["crest"].buffer(0.02).contains(pt):
                return "hh_crest"
            return "hh_bronze"
        if SW["blade"].buffer(0.02).contains(pt):
            return "hh_blade"
        if hilt.buffer(0.05).contains(pt):
            return "hh_pommel"
        return D["role"](pt)

    # ---------------- the scene (mm, through ctx.T) ----------------
    def city():
        """The walls of Damascus, low on the horizon: a crenellated curtain wall right across and two towers on
        the left (the right is left plain behind her: towers there pinched crumbs of sky against her legs)."""
        top = Y_H - 2.3
        wall = box(-5, top, 40, Y_H + 0.2)
        # (no merlons hard against her: a crenel pinched by her outline would leave a crumb of sky)
        clear = D["sil"].buffer(1.0)
        merl = [m for m in (box(x, top - 0.55, x + 0.55, top + 0.1) for x in np.arange(0.0, 36.0, 1.1))
                if not m.intersects(clear)]
        towers = []
        for x0, w, h in [(3.6, 2.2, 4.4), (8.6, 2.0, 3.6)]:
            t_top = Y_H - h
            towers.append(box(x0, t_top, x0 + w, Y_H + 0.2))
            towers += [m for m in (box(x0 + dx, t_top - 0.6, x0 + dx + 0.6, t_top + 0.1)
                                   for dx in (0.0, (w - 0.6) / 2, w - 0.6)) if not m.intersects(clear)]
        return unary_union([wall] + merl + towers).buffer(0)

    CITY = city()

    def scenery(ctx, fr):
        T = ctx.T
        hc = np.asarray(fr["hole_c"])
        regs = []
        # the light from heaven: a fan of shafts out of the hole over the whole sky, light and blue alternating
        sky = fr["avail"].difference(T(box(-5, Y_H, 40, 40))).difference(T(CITY))
        ANG = fan_angles(sky, hc, -42.0, 222.0, w_min=9.0, w_max=14.0, erode=0.2)
        for i, (a0, a1) in enumerate(zip(ANG[:-1], ANG[1:])):
            regs.append({"poly": wedge(hc, a0, a1), "role": "shaft" if i % 2 == 0 else "heaven"})
        regs.append({"poly": T(CITY), "role": "walls"})
        regs.append({"poly": T(box(-5, Y_H, 40, 40)), "role": "road"})
        return tidy(regs, fr["avail"], min_w=1.1, min_area=1.2, hard=("walls",), pinch=0.75,
                    pinch_near=fr["sil"].boundary)

    # ---------------- painted glass (mm) ----------------
    tex = horse_textures(D, coat="dapple")

    def shaft(pane, ctx):
        """A shaft of the light from heaven: clear glass, a few fine streaks straight out of the hole."""
        reg = pane.buffer(-0.2)
        hc = np.asarray(ctx.hole_c)
        cen = np.array(pane.centroid.coords[0])
        a0 = np.degrees(np.arctan2(cen[1] - hc[1], cen[0] - hc[0]))
        out = []
        for a in (a0 - 3.0, a0, a0 + 3.0):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([hc, hc + d * 40]).intersection(reg))
        return [g for g in out if g.length > 0.5]

    def heaven(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.42, 0)

    def walls(pane, ctx):
        """Dressed stone: courses of blocks, joints staggered."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        h = 0.62
        yb = ctx.Tp([(0, Y_H)])[0][1]
        for j, y in enumerate(np.arange(yb - h, y0 - h, -h)):
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
            for x in np.arange(x0 - 1 + (0.65 if j % 2 else 0), x1 + 1, 1.3):
                out += flat(LineString([(x, y), (x, y + h)]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def road(pane, ctx):
        """The dusty road: rows of short dashes, level."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.5, y1, 0.62)):
            xx = x0 + (0.8 if j % 2 else 0.0)
            while xx < x1:
                out += flat(LineString([(xx, yy), (xx + 0.6, yy)]).intersection(reg))
                xx += 1.6
        return out

    def blade_tex(pane, ctx):
        F = SW["F"]
        return flat(ctx.T(LineString([F(2.2, 0), F(6.3, 0)])).intersection(pane.buffer(-0.18)))

    tex.update({
        "shaft": shaft, "heaven": heaven, "walls": walls, "road": road,
        "hh_crest": lambda p, c: hatch(p.buffer(-0.08), 0.26, 90),
        "hh_bronze": lambda p, c: dots(p, 0.42, 0.065, 0.12),
        "hh_blade": blade_tex, "hh_pommel": lambda p, c: [],
    })
    return Subject(
        name="hippolyta-horse",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=D["details"],
        eyes=D["eyes"],
        halo=None,
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
