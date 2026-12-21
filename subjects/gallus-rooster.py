"""Gallus the Rooster - cockcrow in the courtyard of the high priest (Luke 22:60).

"And immediately, while he yet spake, the cock crew." Gallus crowed at dawn in the
courtyard of the high priest on the morning a frightened fisherman denied three times
that he knew his friend - and was mortified to learn later what his crowing had meant.

First light over the courtyard. Gallus stands on top of the courtyard wall, haloed, neck
stretched and beak wide open, crowing at the sun that is just peeping over the wall on the
right; its rays fan across the dawn half of the sky. The left half still holds the night,
with the morning star ("until the day dawn, and the day star arise", 2 Peter 1:19). His
great sickle tail arches up beside the hole. Below, in the courtyard, the charcoal fire
where Peter warmed himself is still burning in its bronze bowl, and on the bench beside it
lies the mantle he threw down when he went out (Peter himself is gone).

The rooster's geometry lives in _gallus_rooster_common.py (the reverse uses the same bird).
Design units are millimetres on the medallion. The comb comes close to the collar, the beak
to the ring, and the mantle's tassel to the bottom of the ring, which pins the builder's
placement near scale 1, so the wall top lands under his feet. The scenery is drawn
with ctx.T, so it follows the rooster wherever the builder puts him; the dawn rays' angles
are chosen so that none of them cuts a sliver. Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gallus_rooster_common import FEET_Y, blade, curve, fan_angles, gallus, smooth  # noqa: E402

from medallion_lib import Subject, catmull, tex_hatch, tex_scales  # noqa: E402

Y_TOP = FEET_Y                 # top of the courtyard wall (his feet)
Y_COPE = Y_TOP + 0.85          # underside of the coping stones
Y_BASE = 29.35                 # foot of the wall = back edge of the courtyard pavement
SUN = np.array([28.7, 26.55])  # the sun, just peeping over the wall on the right
SUN_R = 2.15
BX = 11.6                     # the brazier's axis
SX = 17.2                     # the stool's axis


def brazier():
    """A bronze fire-bowl on a pedestal: flared foot, slender stem with a knop, a wide shallow pan heaped with
    glowing coals, three flames rising into the dark (mm)."""
    pan = smooth([(BX - 2.7, 25.4), (BX - 2.55, 25.9), (BX - 1.6, 26.35), (BX, 26.45), (BX + 1.6, 26.35),
                  (BX + 2.55, 25.9), (BX + 2.7, 25.4), (BX, 25.35)], n=10)
    stem = blade([(BX, 26.3), (BX, 27.3), (BX, 28.3)], [0.44, 0.42, 0.44], n=4)
    knop = Point(BX, 27.35).buffer(0.2, 24)
    foot = smooth([(BX - 1.75, 29.25), (BX - 1.45, 28.75), (BX - 0.55, 28.3), (BX + 0.55, 28.3), (BX + 1.45, 28.75),
                   (BX + 1.75, 29.25)], n=8)
    coals = smooth([(BX - 2.35, 25.5), (BX - 2.1, 25.0), (BX - 1.4, 24.7), (BX - 0.5, 24.6), (BX + 0.4, 24.58),
                    (BX + 1.3, 24.68), (BX + 2.05, 24.98), (BX + 2.35, 25.5)], n=8)
    flames = [blade([(BX - 0.05, 24.85), (BX + 0.2, 23.9), (BX - 0.2, 22.95), (BX + 0.25, 22.05)], [1.6, 1.35, 0.85, 0.0]),
              blade([(BX - 1.35, 25.0), (BX - 1.45, 24.2), (BX - 1.95, 23.45)], [1.2, 0.9, 0.0]),
              blade([(BX + 1.35, 24.95), (BX + 1.5, 24.15), (BX + 2.0, 23.5)], [1.2, 0.9, 0.0])]
    fire = unary_union(flames)
    shape = unary_union([pan, coals, stem, knop, foot] + flames).buffer(0.08).buffer(-0.08)
    return dict(shape=shape, pan=pan, coals=coals, fire=fire, foot=foot, glow_c=(BX, 24.3))


def stool():
    """The empty stool where Peter sat by the fire: a plank seat on two splayed legs, his mantle thrown over one end
    in a hurry - one corner trailing down to the ground, a tassel at its tip (mm)."""
    Y_SEAT, Y_FLOOR = (Y_COPE + Y_BASE) / 2, 31.4      # the seat's top lines up with a wall joint
    seat = Polygon([(SX - 3.0, Y_SEAT), (SX + 3.0, Y_SEAT), (SX + 3.0, Y_SEAT + 0.95), (SX - 3.0, Y_SEAT + 0.95)])
    legs = [blade([(SX + 2.55, Y_SEAT + 0.8), (SX + 3.0, Y_FLOOR)], [0.42, 0.42], n=4),      # a splayed pair of legs;
            blade([(SX + 1.55, Y_SEAT + 0.8), (SX + 1.1, Y_FLOOR)], [0.42, 0.42], n=4)]      # the far end is behind the cloth
    # the mantle: over the left half of the seat, short in front, its corner falling toward the floor
    cloak = smooth([(SX - 2.45, Y_SEAT - 0.12), (SX - 0.6, Y_SEAT - 0.22), (SX + 0.75, Y_SEAT - 0.08),
                    (SX + 1.0, Y_SEAT + 0.55), (SX + 0.85, 29.55), (SX + 0.2, 29.85), (SX - 0.5, 29.65),
                    (SX - 1.1, 30.1), (SX - 1.3, 30.75), (SX - 1.5, 31.3), (SX - 2.0, 31.15),
                    (SX - 2.4, 30.45), (SX - 2.65, 29.6), (SX - 2.7, Y_SEAT + 0.6)], n=8)
    folds = [curve([(SX - 0.35, 27.4), (SX - 0.35, Y_SEAT + 0.4), (SX - 0.6, 29.3), (SX - 1.05, 30.4)], n=6),
             curve([(SX - 1.6, 27.4), (SX - 1.6, Y_SEAT + 0.5), (SX - 1.75, 29.8), (SX - 1.8, 32.0)], n=6)]
    folds = [f.intersection(cloak) for f in folds]
    tassel = unary_union([blade([(SX - 1.7, 31.15), (SX - 1.7, 31.5)], [0.3, 0.3], n=3),
                          Point(SX - 1.7, 31.6).buffer(0.2, 16)])
    shape = unary_union([seat, cloak, tassel] + legs).buffer(0.05).buffer(-0.05)
    return dict(shape=shape, cloak=cloak, seat=seat, legs=unary_union(legs), folds=folds)


STAR = (6.2, 21.9)             # the morning star, still shining over the night side


def build(style):
    G = gallus()
    P, Z, M = G["parts"], G["zones"], G["marks"]
    B = brazier()
    ST = stool()

    parts = list(P.values()) + [B["shape"], ST["shape"]]
    leads = G["leads"] + [B["pan"].exterior.difference(B["coals"].buffer(-0.02)),
                          B["coals"].exterior.difference(B["fire"].buffer(-0.02)), B["fire"].boundary, B["foot"].exterior,
                          ST["cloak"].exterior, ST["seat"].exterior.difference(ST["cloak"].buffer(-0.02))] + ST["folds"]

    def role_of(pt, pane):
        if B["shape"].buffer(0.05).contains(pt):
            if B["fire"].buffer(0.02).contains(pt):
                return "flame"
            if B["coals"].buffer(0.02).contains(pt):
                return "coals"
            return "bronze"
        if ST["cloak"].buffer(0.03).contains(pt):
            return "cloak"
        if ST["seat"].buffer(0.05).contains(pt):
            return "wood"
        if Z["comb"].contains(pt) or Z["wattle"].contains(pt):
            return "red"
        if Z["beak"].contains(pt):
            return "clear"
        if Z["legs"].contains(pt):
            return "shank"
        for i, s_ in enumerate(Z["sickles"]):
            if s_.buffer(0.03).contains(pt):
                return ["sheen", "dark", "sheen", "dark"][i]
        if Z["hackle"].contains(pt):
            return "gold"
        if Z["wing"].contains(pt):
            return "red"
        if Z["thigh"].contains(pt):
            return "dark"
        if Z["head"].contains(pt):
            return "clear"
        return "plume"

    # ---------------- scenery (mm on the medallion) ----------------
    NIGHT_EDGE = 220.8          # the ray from the sun that splits night (left) from dawn (right)

    def scenery(ctx, fr):
        sun = ctx.Tp([SUN])[0]
        ray = lambda a: tuple(sun + 60 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
        regs = [{"poly": Point(17.5, 17.5).buffer(20), "role": "night"}]
        # dawn: the sun's rays fan across the right of the sky, light streaks alternating with the paling sky;
        # their angles are chosen so that no ray cuts a sliver out of the sky between bird, halo, collar and ring
        y_top = ctx.Tp([(0, Y_TOP)])[0][1]
        dawn = fr["avail"].difference(Polygon([(-50, y_top), (90, y_top), (90, 90), (-50, 90)])).difference(
            Point(*sun).buffer(SUN_R + 1.6, 128))
        RAYS = fan_angles(dawn, sun, NIGHT_EDGE, 360.0)
        for i, (a0, a1) in enumerate(zip(RAYS[:-1], RAYS[1:])):
            pts = [tuple(sun)] + [ray(a) for a in np.linspace(a0, a1, 6)]
            regs.append({"poly": Polygon(pts), "role": "dawnsky" if i % 2 == 0 else "sunbeam"})
        big = 80
        y = lambda v: ctx.Tp([(0, v)])[0][1]
        y = lambda v: ctx.Tp([(0, v)])[0][1]
        regs.append({"poly": Point(*sun).buffer(SUN_R + 1.6, 128), "role": "corona"})
        regs.append({"poly": Point(*sun).buffer(SUN_R, 128), "role": "sun"})
        # the courtyard wall: coping stones on top, two courses of ashlar below
        wall = Polygon([(-big, y(Y_TOP)), (big, y(Y_TOP)), (big, y(Y_BASE)), (-big, y(Y_BASE))])
        cope = Polygon([(-big, y(Y_TOP)), (big, y(Y_TOP)), (big, y(Y_COPE)), (-big, y(Y_COPE))])
        y_mid = (Y_COPE + Y_BASE) / 2
        joints = []
        c0 = np.array(fr["c0"])
        R = fr["ring_r"] - 0.25

        def course(y0, y1, x_first, pitch):
            ym = (y(y0) + y(y1)) / 2
            half = np.sqrt(max(R ** 2 - (ym - c0[1]) ** 2, 0))
            xl, xr = c0[0] - half, c0[0] + half
            for x in np.arange(x_first - 40 * pitch, 40, pitch):
                if xl + 1.4 < x < xr - 1.4:
                    joints.append(LineString([(x, y(y0) - 0.05), (x, y(y1) + 0.05)]))

        y_mid = (Y_COPE + Y_BASE) / 2
        course(Y_TOP, Y_COPE, 1.0, 3.6)
        course(Y_COPE, y_mid, 2.4, 3.8)
        course(y_mid, Y_BASE, 4.3, 3.8)
        joints.append(LineString([(-big, y(y_mid)), (big, y(y_mid))]))
        regs.append({"poly": wall, "role": "wall", "leads": joints})
        regs.append({"poly": cope, "role": "cope"})
        # the courtyard pavement in front of the wall
        pave = Polygon([(-big, y(Y_BASE)), (big, y(Y_BASE)), (big, big), (-big, big)])
        regs.append({"poly": pave, "role": "pave"})
        return regs

    # ---------------- painted textures (mm) ----------------
    def rays_from(c, reg, step_deg, r0=0.0, r1=60):
        out = []
        for a in np.arange(0, 360, step_deg):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out.append(LineString([c + d * r0, c + d * r1]).intersection(reg))
        return out

    def sunbeam(pane, ctx):
        return rays_from(ctx.Tp([SUN])[0], pane.buffer(-0.12), 1.4, SUN_R + 1.8)

    def dawnsky(pane, ctx):
        return tex_hatch(pane, 0.5, 0)

    def star_shape(c, r):
        pts = []
        for i in range(16):
            a = np.radians(-90 + i * 22.5)
            rr = r if i % 4 == 0 else (r * 0.55 if i % 2 == 0 else r * 0.24)
            pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
        return Polygon(pts)

    def night(pane, ctx):
        """The last of the night: close blue hatching, and the morning star."""
        c = ctx.Tp([STAR])[0]
        st = star_shape(c, 1.0)
        if pane.buffer(-0.3).contains(st):
            return [st.exterior] + tex_hatch(pane.difference(st.buffer(0.22, join_style="mitre")), 0.34, 0)
        return tex_hatch(pane, 0.34, 0)

    def plume(pane, ctx):
        """Plumage: rows of scale-shaped feathers (the style's scales), without stray little fragments."""
        return [l for l in tex_scales(pane, 0.6) if l.length > 0.45]

    def sheen(pane, ctx):
        """Long sickle feather: lines running along it, following its edges."""
        out = []
        for i in range(1, 4):
            g = pane.buffer(-0.3 * i, join_style="round")
            if g.is_empty:
                break
            out += [l for l in getattr(g.boundary, "geoms", [g.boundary]) if l.length > 1.5]
        return out

    def corona(pane, ctx):
        c = ctx.Tp([SUN])[0]
        reg = pane.buffer(-0.1)
        return [Point(*c).buffer(r, 128).exterior.intersection(reg) for r in np.arange(SUN_R + 0.45, SUN_R + 1.6, 0.42)]

    def sun(pane, ctx):
        return rays_from(ctx.Tp([SUN])[0], pane.buffer(-0.15), 12.0, 0.4)

    def glow(pane, ctx, reg):
        """Radial glow from the brazier's coals, painted across the stones nearby."""
        c = ctx.Tp([B["glow_c"]])[0]
        return rays_from(c, reg.intersection(Point(*c).buffer(5.2, 64)), 9.0, 0.5)

    def wall(pane, ctx):
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        rng = np.random.default_rng(int(x0 * 10 + y0))
        for k in range(int(pane.area / 1.6) + 1):         # a few pits in the stone
            q = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
            if reg.contains(q.buffer(0.1)):
                out.append(q.buffer(0.06, 6).exterior)
        return out + glow(pane, ctx, reg)

    def cope(pane, ctx):
        return tex_hatch(pane, 0.42, 0) + glow(pane, ctx, pane.buffer(-0.1))

    def pave(pane, ctx):
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.4, y1, 0.65)):
            xx = x0 + (0.8 if j % 2 else 0.0)
            while xx < x1:
                out.append(LineString([(xx, yy), (xx + 0.6, yy)]).intersection(reg))
                xx += 1.6
        return out

    def cloak(pane, ctx):
        """Drapery: lines running down the folds, and a fringe along the hem."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = [LineString([(x, y0 - 1), (x, y1 + 1)]).intersection(reg) for x in np.arange(x0 + 0.22, x1, 0.36)]
        return out

    def wood(pane, ctx):
        return tex_hatch(pane, 0.3, 0)

    def coals(pane, ctx):
        """Glowing coals: bright, a row of little lumps."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for xx in np.arange(x0 + 0.35, x1, 0.5):
            c = Point(xx, (y0 + y1) / 2 + 0.05).buffer(0.16, 10)
            if reg.contains(c):
                out.append(c.exterior)
        return out

    def flame(pane, ctx):
        """Flame: bright glass with one lick of line up the middle."""
        reg = pane.buffer(-0.18)
        x0, y0, x1, y1 = pane.bounds
        xm = (x0 + x1) / 2
        return [LineString(catmull([(xm, y1), (xm - 0.1, (y0 + 2 * y1) / 3), (xm + 0.1, (2 * y0 + y1) / 3), (xm, y0)],
                                   n=8)).intersection(reg)]

    def bronze(pane, ctx):
        return tex_hatch(pane, 0.4, 90)

    def shank(pane, ctx):
        """Scaly shanks: short rings across the leg."""
        reg = pane.buffer(-0.06)
        x0, y0, x1, y1 = pane.bounds
        return [LineString([(x0 - 1, yy), (x1 + 1, yy + 0.1)]).intersection(reg) for yy in np.arange(y0 + 0.3, y1, 0.38)]

    return Subject(
        name="gallus-rooster",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=M["eyes"],
        details=M["details"],
        halo=((M["head_c"][0] - 0.15, M["head_c"][1] - 0.3), 4.95),
        avoid=[],
        scenery=scenery,
        sky_rays=0,
        textures={"sunbeam": sunbeam, "dawnsky": dawnsky, "night": night, "sheen": sheen, "plume": plume, "corona": corona, "sun": sun,
                  "wall": wall, "cope": cope, "pave": pave, "cloak": cloak, "wood": wood,
                  "coals": coals, "flame": flame, "bronze": bronze, "shank": shank},
    )
