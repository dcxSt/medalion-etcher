"""Lucia the Firefly - the lamp under the bushel (reverse of lucia-firefly).

"Neither do men light a candle, and put it under a bushel, but on a candlestick; and it giveth
light unto all that are in the house" (Matthew 5:15). Lucia later made a career of finding lamps
that had been put under bushels and lifting the bushels off. Patron of light, of the blind, of
guides in dark places, and of those who refuse to be hidden.

A dark room (dark glass). An oil lamp stands on its stand on the floor, its flame burning in a disc
of glow rings; Lucia has just lifted the bushel off it, and the light pours out all round the room
in a fan of beams, streaked glass between wedges of the dark; only the wedge behind the bushel stays
in its shadow. Lucia, the same firefly as on the front (_lucia_firefly_common.py), mirrored to face
left and haloed, hovers over the lamp with her own lantern blazing at her tail, holding the bushel
by the rim of its upturned base with her front and middle feet as she swings it aside. The bushel is
a Roman modius, a round wooden measuring tub: staves, two iron hoops, seen a little from below, so
the dark inside of its mouth shows as an ellipse underneath. A level floor runs behind the lamp.

Front to back: Lucia, then the lamp on its stand, then the bushel; each is leaded across what is
behind it. Design units are mm; the builder places the group itself (about k = 0.85) and all the
scenery is drawn through ctx, so it follows. Scenery goes through resolve() and flatten().
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
from _lucia_firefly_common import (LEG_ROOTS, Pose, crosshatch, dots, firefly_role, firefly_textures,  # noqa: E402
                                   flatten, hatch_lines, make_firefly, rays, reach, resolve, smooth, snap)

import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject, flat  # noqa: E402

POS, TILT, SIZE = (16.4, 19.2), 8.0, 0.97     # her wing hinge, nose-up tilt (deg), scale
FLOOR_Y = 31.0                # where the lampstand's foot stands
BACK_Y = 28.6                 # the back of the floor (where it meets the wall), behind the lamp
MOUTH = (13.4, 26.0)          # the centre of the bushel's mouth: lifted off and swung aside
TIP = -25.0                   # its tilt (deg): the mouth still turned down toward the flame
BW0, BW1, BH = 3.2, 2.7, 4.6   # bushel: half-width at the mouth, at the (upturned) base, height
ELL = 0.3                     # its rings seen a little from below: ellipses this flat
HOOP = 1.0                    # the iron hoops round its mouth and its base
LAMP = (20.6, 27.4)           # the lamp's body centre, where the bushel stood
GLOW_R = 3.0                  # the flame's own glow, before the beams begin
FAN = (168.0, 384.0, 15.0)    # the beams' fan: from, to, wedge width (deg, y down)
SHADOW_PAD = 3.0              # the dark either side of the bushel's shadow (deg)


def build(style):
    # ---------------- the bushel
    def B(g):
        return affinity.translate(affinity.rotate(g, TIP, origin=(0, 0)), *MOUTH)

    def half_w(y):                                                 # the tub's half-width at height y (0 = mouth)
        return BW0 + (BW1 - BW0) * (-y / BH)

    def near_arc(y, n=24):                                         # the near half of the ring at height y (bows up)
        a = half_w(y)
        return [(a * np.cos(t), y - ELL * a * np.sin(t)) for t in np.linspace(0, np.pi, n)]

    mouth_ell = Polygon([(BW0 * np.cos(t), ELL * BW0 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 96)])
    tub = unary_union([Polygon(near_arc(-BH) + [(-BW0, 0.0), (BW0, 0.0)]).buffer(0), mouth_ell]).buffer(0)
    bushel = B(tub)
    hoops = [B(LineString(near_arc(-HOOP))), B(LineString(near_arc(-BH + HOOP))),
             B(LineString([(BW0 * np.cos(t), -ELL * BW0 * np.sin(t)) for t in np.linspace(0, np.pi, 48)]))]  # mouth rim
    mouth_face = B(mouth_ell)
    band_lo = B(Polygon(near_arc(-HOOP) + [(-BW0, 0.0), (BW0, 0.0)]).buffer(0)).difference(mouth_face)
    band_hi = B(Polygon(near_arc(-BH) + near_arc(-BH + HOOP)[::-1]).buffer(0))

    def on_top(x):                                                 # a point on the rim of its upturned base
        return np.array(B(Point(x, -BH - ELL * np.sqrt(max(BW1 ** 2 - x ** 2, 0.0)) + 0.05)).coords[0])

    # ---------------- Lucia, facing left, her front and middle feet on the bushel's base rim
    P = Pose(POS, angle=TILT, s=SIZE, mirror=True)
    legs = {"front": reach(LEG_ROOTS["front"], P.inv(on_top(-BW1 * 0.5)), 0.9, 0.5),
            "mid": reach(LEG_ROOTS["mid"], P.inv(on_top(BW1 * 0.42)), 0.9, 0.5)}
    F = make_firefly("lift", P, legs_extra=legs)

    # ---------------- the oil lamp: round body, the spout on the left with the flame, a tab handle
    lx, ly = LAMP
    body = smooth([(lx - 1.9, ly), (lx - 1.4, ly - 0.75), (lx, ly - 0.95), (lx + 1.4, ly - 0.75),
                   (lx + 1.9, ly), (lx + 1.3, ly + 0.7), (lx, ly + 0.85), (lx - 1.3, ly + 0.7)], n=10)
    spout = smooth([(lx - 1.5, ly - 0.5), (lx - 2.7, ly - 0.75), (lx - 3.4, ly - 0.7),
                    (lx - 3.6, ly - 0.3), (lx - 3.2, ly + 0.1), (lx - 1.5, ly + 0.45)], n=8)
    handle = smooth([(lx + 1.5, ly - 0.55), (lx + 2.4, ly - 1.05), (lx + 2.95, ly - 0.85), (lx + 2.85, ly - 0.3),
                     (lx + 1.7, ly + 0.2)], n=8)
    lamp = unary_union([body, spout, handle]).buffer(0.1).buffer(-0.1)
    fx, fy = lx - 3.1, ly - 0.7
    flame = smooth([(fx, fy), (fx - 0.58, fy - 0.45), (fx - 0.52, fy - 1.25), (fx - 0.15, fy - 2.05),
                    (fx + 0.1, fy - 2.6), (fx + 0.33, fy - 1.95), (fx + 0.58, fy - 1.2), (fx + 0.54, fy - 0.45)], n=8)
    flame_c = np.array([fx, fy - 1.1])
    # the lampstand: a small dish, a slender stem with a knop, a round foot on the floor
    dy = ly + 0.8
    dish = Polygon([(lx - 1.5, dy), (lx + 1.5, dy), (lx + 0.6, dy + 0.65), (lx - 0.6, dy + 0.65)])
    sw = 0.48
    shaft = box(lx - sw, dy + 0.5, lx + sw, FLOOR_Y - 0.6)
    knop = Point(lx, dy + 1.45).buffer(0.72, 24)
    foot = smooth([(lx - 2.1, FLOOR_Y), (lx - 1.6, FLOOR_Y - 0.5), (lx - 0.5, FLOOR_Y - 0.95),
                   (lx + 0.5, FLOOR_Y - 0.95), (lx + 1.6, FLOOR_Y - 0.5), (lx + 2.1, FLOOR_Y)], n=6)
    foot = foot.intersection(box(-99, -99, 99, FLOOR_Y))
    stand = unary_union([dish, shaft, knop, foot]).buffer(0.1).buffer(-0.1)

    parts = F["parts"] + [bushel, flame, lamp, stand]
    # front to back: Lucia, then the lamp on its stand, then the bushel. Each one's outline is leaded
    # across what is behind it, and the leads of what is behind stop at it
    lampgrp = unary_union([lamp, flame, stand])
    front = unary_union([F["body_sil"], lampgrp])
    bushel_leads = [h.difference(F["sil"].buffer(0.02)).difference(lampgrp.buffer(0.02)) for h in hoops]
    bushel_leads += flat(front.boundary.intersection(bushel.buffer(0.02)))
    bushel_leads += flat(F["body_sil"].boundary.intersection(lampgrp.buffer(0.02)))
    leads = F["leads"] + bushel_leads + [body.exterior.difference(spout.buffer(-0.02)).difference(handle.buffer(-0.02))]

    def role_of(pt, pane):
        if flame.buffer(0.02).contains(pt):
            return "flame"
        if bushel.buffer(0.02).contains(pt):
            if mouth_face.buffer(-0.02).contains(pt):
                return "tub_mouth"
            if band_lo.contains(pt) or band_hi.contains(pt):
                return "hoop"
            return "staves"
        if lamp.buffer(0.02).contains(pt):
            return "clay"
        if stand.buffer(0.02).contains(pt):
            return "brass"
        return firefly_role(F, pt)

    # ---------------- the room: beams pour out from the flame across the dark, up to the bushel's shadow
    def scenery(ctx, fr):
        fc = ctx.Tp(flame_c)
        regs = [{"poly": Point(17.5, 17.5).buffer(20), "role": "room"}]

        def ang(p):
            d = np.asarray(p, float) - fc
            return np.degrees(np.arctan2(d[1], d[0])) % 360
        # the bushel's shadow: the angles it covers as seen from the flame (no light goes that way)
        sh = [ang(q) for q in ctx.T(bushel).exterior.coords]
        sh0, sh1 = min(sh) - SHADOW_PAD, max(sh) + SHADOW_PAD
        # beams of light (streaked glass) by turns with the dark, all round the upper room and out over the floor
        edges = np.arange(FAN[0], FAN[1] + 1e-6, FAN[2])
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            in_shadow = a1 > sh0 and a0 < sh1
            if i % 2 and not in_shadow:
                continue                                        # the dark between two beams: plain room
            a = np.radians(np.linspace(a0, a1, 10))
            regs.append({"poly": Polygon([tuple(fc + 0.5 * GLOW_R * np.array([np.cos(t), np.sin(t)])) for t in a] +
                                         [tuple(fc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a[::-1]]),
                         "role": ("shade" if i % 2 else "room") if in_shadow else "beam"})
        regs.append({"poly": Point(*fc).buffer(GLOW_R, 64), "role": "glow"})
        regs.append({"poly": ctx.T(box(-99, BACK_Y, 99, 99)), "role": "floor"})
        for r in regs:
            r["poly"] = snap(r["poly"])
        regs = resolve(regs, fr["avail"], min_r=0.42, min_area=0.6)
        return flatten(regs, fr["avail"])

    # ---------------- painted textures (mm)
    def t_staves(pane, ctx):
        """Wooden staves: the joints between them, closer together toward the sides as the tub turns away."""
        reg = pane.buffer(-0.12)
        out = []
        for t in np.linspace(0.12, np.pi - 0.12, 9):
            c = np.cos(t)
            out += flat(ctx.T(B(LineString([(BW0 * c, -ELL * BW0 * np.sin(t) + 0.3),
                                             (BW1 * c, -BH - ELL * BW1 * np.sin(t) - 0.3)]))).intersection(reg))
        return [l for l in out if l.length > 0.3]

    def t_flame(pane, ctx):
        """Bright glass with the inner flame painted in: the flame's own shape, smaller and lower."""
        x0, y0, x1, y1 = pane.bounds
        inner = affinity.scale(pane, 0.5, 0.55, origin=((x0 + x1) / 2, y1 - 0.15)).intersection(pane.buffer(-0.25))
        return [g for g in flat(inner) if g.length > 0.6]

    tex = firefly_textures(F)
    tex.update({
        "room": lambda p, c: crosshatch(p.buffer(-0.07), 0.34),
        "shade": lambda p, c: hatch_lines(p.buffer(-0.07), 0.3, 45) + hatch_lines(p.buffer(-0.07), 0.3, 0),  # deeper shadow
        "beam": lambda p, c: rays(p.buffer(-0.1), c.Tp(flame_c), 2.0),
        "glow": lambda p, c: ml.tex_rings(p, c.Tp(flame_c), 0.42),
        "floor": lambda p, c: hatch_lines(p.buffer(-0.08), 0.4, 0),
        "staves": t_staves,
        "hoop": lambda p, c: hatch_lines(p.buffer(-0.08), 0.3, -TIP),         # iron bands
        "tub_mouth": lambda p, c: crosshatch(p.buffer(-0.07), 0.28),            # the dark inside
        "clay": lambda p, c: hatch_lines(p.buffer(-0.08), 0.32, 90),            # red clay
        "brass": lambda p, c: dots(p.buffer(-0.15), 0.45, 0.065),
        "flame": t_flame,
    })
    return Subject(name="lucia-firefly-bushel", parts=parts, leads=leads, role_of=role_of, eyes=F["eyes"],
                   halo=(F["halo_c"], F["halo_r"]), textures=tex, scenery=scenery, sky_rays=0)
