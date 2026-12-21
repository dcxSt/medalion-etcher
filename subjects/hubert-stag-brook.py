"""Hubert the Stag - as the hart panteth after the water brooks (reverse of hubert-stag).

"As the hart panteth after the water brooks, so panteth my soul after thee, O God" (Psalm 42:1).
Hubert the stag, named in gratitude and never hunted again, grew old by a spring in the mountains,
which he said was the only thing he had ever panted after.

Noon in the mountains, the sunburst pouring from the hole. Hubert (the shared figure in
_hubert_stag_common.py), in profile facing left, stands on a bank thick with ferns and stretches his neck
down to drink, eyes shut in contentment. Same character as the front: the dark shaggy neck mane, the
red-brown coat in fur strokes, the pale face and dark nose, and the same solid-black antlers. Seen side-on
his antler is a "(" beam with forward-sweeping brow, bez and trez tines and a cupped three-point crown,
curving round the collar's lower edge as the front's antlers frame the hole. The spring falls white down
a cleft in a faceted crag straight behind his antler, so its black tines stand out against bright water,
and strikes a pool at his muzzle in a line of foam; ripples spread from his muzzle across the level water.
A snow-capped peak, faceted (lit face, shadowed face), rises behind his back on the right. The pale rump
patch marks him a red deer from behind.

The ripples are a bright ring between plain blue water: a pale lens right under his mouth read as a
tongue. No halo: behind the lowered head it was cramped behind the antler and read as a cart wheel; the
cross on the front is his glory.

Design units are about mm on the medallion; the builder lands at ~1.08 mm/unit, pinned by his back under
the collar, his hind feet on the ring and the antler beside the collar. All scenery is drawn through
ctx.T, so it moves with him if the placement drifts. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hubert_stag_common import (BEAM_W, TINE_W, HeadFrame, antler, blade, clean, curve, fern_sprigs,  # noqa: E402
                                 hatch, smooth, solid, stag_textures, tidy)

from medallion_lib import Subject, catmull, flat  # noqa: E402

Y_H = 17.6                     # horizon (level), just behind his back
W_Y = 23.85                    # the pool's far shore (level): his muzzle dips into the water below it

# ---- the stag, facing left, drinking ----
H = HeadFrame((12.2, 21.1), 46, 1.2)          # the head: poll, nose 46 degrees down
HEAD_TOP = [(-0.7, 0.75), (0.2, 1.15), (1.3, 1.1), (2.6, 0.8), (3.7, 0.52), (4.45, 0.22), (4.62, -0.1)]
HEAD_UNDER = [(4.5, -0.48), (3.9, -0.68), (3.3, -0.82), (2.2, -1.08), (1.0, -1.55), (0.2, -1.95)]
NOSE = [(4.3, 0.12), (4.62, -0.1), (4.52, -0.47), (4.15, -0.38), (4.1, -0.05)]
# the ear lies back along the neck, its root tucked against the antler's burr (no wedge of glass between)
EAR = [(11.8, 20.75), (12.2, 19.4), (13.0, 17.9), (14.15, 16.55), (14.8, 17.2), (14.45, 18.9), (13.3, 20.6)]
EAR_IN = [(12.9, 20.0), (13.35, 18.6), (14.2, 17.2)]
# the neck runs down from the withers; its underside is the shaggy throat
NECK = [(12.14, 19.87), (13.8, 18.3), (16.2, 17.1), (19.3, 16.6), (19.6, 19.0), (18.2, 22.9), (16.6, 21.4),
        (15.9, 22.4), (15.2, 22.75), (14.45, 23.2), (13.72, 22.9)]
# withers high, the back dipping a little, the croup rounding over; a deep chest, the belly tucked up
BODY = [(19.3, 16.6), (21.0, 16.85), (22.8, 17.3), (25.0, 17.25), (27.0, 17.0), (28.6, 17.35), (29.6, 18.6),
        (29.65, 20.2), (28.7, 21.6), (27.0, 21.8), (24.9, 22.0), (22.6, 22.6), (20.4, 23.15), (18.4, 23.1),
        (17.1, 22.5), (16.6, 21.4)]
TAIL = [(28.65, 17.25), (29.75, 17.55), (30.25, 18.5), (29.6, 18.85)]
# forelegs: forearm, knee, slim cannon, small hoof; splayed a little for drinking
LEGS = {
    "fore_near": ([(17.9, 21.9), (17.55, 23.8), (17.05, 25.7), (16.6, 27.6), (16.4, 29.15)], [1.75, 1.3, 0.95, 0.8, 0.9]),
    "fore_far": ([(19.8, 22.4), (19.85, 24.2), (20.0, 25.9), (20.2, 27.8), (20.3, 29.0)], [1.55, 1.2, 0.92, 0.78, 0.88]),
}
# hind legs as outlines (a smoothed centreline made them wobble): thigh, stifle in front, the gaskin running
# back to a sharp hock, the cannon straight down
HIND = {
    "hind_near": [(25.1, 20.4), (24.9, 21.8), (25.4, 23.2), (26.2, 24.9), (26.0, 26.6), (25.85, 28.1), (25.75, 28.95),
                  (26.6, 28.95), (26.6, 28.2), (26.75, 26.4), (27.35, 25.05), (27.55, 23.6), (28.5, 21.8),
                  (28.85, 20.1), (27.5, 18.6)],
    "hind_far": [(23.4, 21.1), (23.2, 22.3), (23.8, 23.5), (24.5, 25.05), (24.3, 26.6), (24.15, 28.0), (24.05, 28.85),
                 (24.9, 28.85), (24.9, 28.15), (25.05, 26.4), (25.6, 25.15), (25.75, 23.7), (25.85, 22.2),
                 (25.2, 20.8)],
}
HOOVES = {"fore_near": (16.4, 29.15), "fore_far": (20.3, 29.0), "hind_near": (26.15, 28.95), "hind_far": (24.45, 28.85)}
SHOULDER = [(19.6, 16.2), (19.4, 18.4), (18.7, 20.6), (18.3, 23.4)]       # the mane ends here
THIGH = [(24.9, 16.9), (25.4, 18.6), (25.4, 20.4), (24.7, 22.4)]          # the haunch begins here
RUMP = [(28.5, 17.0), (28.85, 18.3), (28.95, 19.9), (28.6, 21.6)]          # the pale rump patch
# the antler: the beam rises from the burr, leans back toward the collar, then bends forward into a cupped
# three-point crown; brow, bez and trez reach forward over the falling water. Straight tines (curled ones
# read as a crab's claw), spaced well apart.
BEAM = [(10.83, 20.7), (11.6, 18.9), (12.4, 17.0), (12.75, 15.2), (12.55, 13.5), (11.75, 12.3), (10.9, 11.4),
        (10.4, 10.4), (10.4, 9.4)]
TINES = [[(11.15, 19.75), (9.8, 19.25), (8.45, 18.45), (7.75, 17.45)],
         [(11.75, 18.45), (10.45, 17.8), (9.5, 16.9)],
         [(12.55, 16.2), (11.1, 15.45), (9.95, 14.4), (9.35, 13.3)]]
CROWN = [[(10.95, 11.45), (11.4, 10.6), (11.9, 9.75)],
         [(10.85, 11.35), (9.8, 11.0), (8.7, 10.7)]]


def side(pts, dx, dy, big=40):
    """The region on one side of a marking line (closed far away along (dx, dy))."""
    c = list(curve(pts, n=10).coords)
    return Polygon(c + [(c[-1][0] + dx * big, c[-1][1] + dy * big), (c[0][0] + dx * big, c[0][1] + dy * big)]).buffer(0)


def build(style):
    # ---------------- the stag ----------------
    head = smooth(H.pts(HEAD_TOP + HEAD_UNDER), n=10)
    neck = smooth(NECK, n=8)
    body = smooth(BODY, n=12)
    torso = clean(unary_union([head, neck, body]).buffer(0.35).buffer(-0.35))     # one outline: head, neck, body
    ear = smooth(EAR, n=8)
    legs = {k: blade(c, w) for k, (c, w) in LEGS.items()}
    legs.update({k: smooth(o, n=6) for k, o in HIND.items()})
    # the same antler taper as the front, a touch finer: this coin lands at a slightly larger scale
    an, fill = antler(BEAM, TINES, CROWN, beam_w=[w * 0.92 for w in BEAM_W], tine_w=[w * 0.92 for w in TINE_W])
    tail = smooth(TAIL, n=6)
    stag = clean(unary_union([torso, ear, an, tail] + list(legs.values())))
    parts = [stag]

    # ---------------- leads ----------------
    near = unary_union([legs["fore_near"], legs["hind_near"]])
    far = unary_union([legs["fore_far"], legs["hind_far"]])
    inner = torso.buffer(-0.05)
    body_in = torso.difference(head)
    leads = [head.exterior.intersection(torso.buffer(-0.05)),
             ear.exterior.difference(head.buffer(-0.05)).difference(an.buffer(0.02)), an.exterior] + fill
    leads += [legs[k].exterior.difference(inner) for k in ("fore_near", "hind_near")]
    leads += [legs[k].exterior.difference(inner).difference(near.buffer(0.02)) for k in ("fore_far", "hind_far")]
    leads += [torso.exterior.intersection(legs[k].buffer(0.05)).difference(near) for k in ("fore_far", "hind_far")]
    leads += [torso.exterior.intersection(legs[k].buffer(0.05)) for k in ("fore_near", "hind_near")]   # elbow, stifle
    leads += [curve(SHOULDER, n=10).intersection(body_in), curve(THIGH, n=10).intersection(body_in),
              curve(RUMP, n=10).intersection(body_in)]
    for k, (x, y) in HOOVES.items():                      # solid black hooves: two leads through each, with the outline
        for dy in (0.15, 0.42):
            leads.append(LineString([(x - 1, y - dy), (x + 1, y - dy)]).intersection(legs[k]))

    neck_side = side(SHOULDER, -1, 0)
    rump = side(RUMP, 1, 0)
    haunch = side(THIGH, 1, 0)
    legs_only = unary_union(list(legs.values())).difference(torso.buffer(-0.1))

    def role_of(pt, pane):
        if an.contains(pt):
            return "st_antler"
        if head.contains(pt):
            return "st_face"
        if ear.contains(pt) and not head.contains(pt):
            return "st_ear_in"
        if far.contains(pt) and legs_only.contains(pt):
            return "st_coat_dark"
        if legs_only.contains(pt):
            return "st_leg"
        if neck_side.contains(pt):
            return "st_ruff"
        if rump.contains(pt):
            return "st_rump"
        if haunch.contains(pt):
            return "st_coat_dark"
        return "st_coat"

    # ---------------- the spring (design units, drawn through ctx.T) ----------------
    muzzle = np.array(H(4.62, -0.15))
    pool = Polygon(catmull([(-1, W_Y), (8.0, W_Y), (13.4, W_Y), (14.6, 24.7), (15.3, 26.9), (15.6, 29.4),
                            (15.5, 33.5)], n=10).tolist() + [(-1, 33.5)]).buffer(0)
    ripples = [affinity.scale(Point(*muzzle).buffer(1.0, 96), a, a * 0.3, origin=tuple(muzzle)) for a in (1.7, 2.9, 4.2)]
    peak = (27.6, 9.4)
    mtn = Polygon([(17.5, Y_H + 0.5), (20.6, 15.2), (23.4, 13.4), (25.4, 11.2), peak, (29.3, 11.2), (30.8, 13.0),
                   (33.4, 14.8), (36, 16.0), (36, Y_H + 0.5)]).buffer(0)
    ridge = LineString([peak, (27.2, 12.4), (27.8, 14.8), (27.2, Y_H + 0.5)])
    lit = Polygon(list(ridge.coords) + [(10, Y_H + 1), (10, 5)]).buffer(0).intersection(mtn)
    snowline = Polygon([(20, 13.6), (24.6, 12.3), (26.0, 13.4), (27.3, 12.0), (28.6, 13.2), (30.2, 12.6),
                        (34, 13.4), (34, 5), (20, 5)]).buffer(0)
    # the crag the spring falls from rises behind the collar (tucked behind it: no sliver of sky between);
    # lit on the left, shadowed on the right
    crag = Polygon([(-1, 12.6), (2.6, 11.6), (4.4, 11.9), (6.2, 10.9), (8.0, 11.2), (10.0, 10.6), (13.6, 11.4),
                    (14.2, 13.4), (13.6, 16.0), (14.4, Y_H + 0.3), (12.6, W_Y + 0.4), (-1, W_Y + 0.4)]).buffer(0)
    shade = Polygon([(10.0, 10.6), (13.6, 11.4), (14.2, 13.4), (13.6, 16.0), (14.4, Y_H + 0.3), (12.6, W_Y + 0.4),
                     (10.6, W_Y + 0.4)]).buffer(0)
    crag_ridge = LineString([(4.4, 11.9), (3.9, 15.4), (4.6, 19.2), (4.0, W_Y + 0.4)])
    fall = Polygon([(5.9, 11.1), (9.7, 10.7), (9.5, 14.0), (10.3, 18.0), (10.6, W_Y + 0.4), (5.0, W_Y + 0.4),
                    (5.6, 18.0), (5.4, 14.0)]).buffer(0)

    def scenery(ctx, fr):
        T = ctx.T
        regs = [{"poly": T(mtn), "role": "rock_shadow"},
                {"poly": T(lit), "role": "rock_lit"},
                {"poly": T(mtn.intersection(snowline)), "role": "snow", "leads": [T(ridge.intersection(snowline))]},
                {"poly": T(box(-5, Y_H, 40, 40)), "role": "bank"},
                {"poly": T(crag), "role": "rock_lit", "leads": [T(crag_ridge)]},
                {"poly": T(shade), "role": "rock_shadow"},
                {"poly": T(fall), "role": "fall"},
                {"poly": T(pool), "role": "pool"}]
        # ripples spreading from his muzzle: one bright ring of disturbed water between plain blue water
        for rg, role in zip(ripples[::-1], ("pool", "ripple", "pool")):
            regs.append({"poly": T(rg.intersection(pool)), "role": role})
        return tidy(regs, fr["avail"], hard=("fall",))

    # ---------------- painted glass (mm) ----------------
    tex = stag_textures(-1)

    def fall_tex(pane, ctx):
        """Falling water, bright: a few long broken streaks, and a line of foam where it strikes the pool."""
        reg = pane.buffer(-0.16)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(5)
        out = []
        foam_y = y1 - 0.75
        for x in np.arange(x0 + 0.35, x1, 0.72):
            y = y0 + rng.uniform(0, 1.6)
            while y < foam_y - 0.4:
                ln = rng.uniform(2.0, 3.6)
                out += flat(LineString([(x, y), (x, min(y + ln, foam_y - 0.4))]).intersection(reg))
                y += ln + rng.uniform(0.5, 0.8)
        for j, yy in enumerate((foam_y - 0.12, foam_y + 0.25)):
            for xx in np.arange(x0 + 0.3 + 0.25 * j, x1, 0.5):
                c = Point(xx, yy).buffer(0.1, 8)
                if reg.contains(c):
                    out.append(c.exterior)
        return [g for g in out if g.length > 0.2]

    tex.update({
        "fall": fall_tex,
        "pool": lambda p, c: hatch(p.buffer(-0.08), 0.42, 0),             # clear blue water
        "ripple": lambda p, c: [],
        "bank": fern_sprigs,                                               # the bank, thick with ferns
        "rock_lit": lambda p, c: hatch(p.buffer(-0.1), 0.5, 60),
        "rock_shadow": lambda p, c: hatch(p.buffer(-0.08), 0.36, -45),
        "snow": lambda p, c: [],
    })
    eye_shut = [curve(H.pts([(1.35, 0.5 - d), (1.75, 0.3 - d), (2.15, 0.45 - d)]), n=6) for d in (0.0, 0.04, 0.08)]
    return Subject(
        name="hubert-stag-brook",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=eye_shut + solid(smooth(H.pts(NOSE), n=6)) + [curve(EAR_IN, n=6)],
        scenery=scenery,
        textures=tex,
    )
