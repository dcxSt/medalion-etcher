"""Ursus the Bear - Saint Corbinian's bear on the road to Rome (724). Front; reverse: ursus-bear-firewood.

On the road to Rome Ursus ate Bishop Corbinian's packhorse, and the bishop, rather than complain,
simply loaded the luggage onto him. Ursus carried it over the Alps, past the customs posts and all the
way to the Pope, an experience he described as character-building.

A bright day on the pass. Ursus (the shared figure in _ursus_bear_common.py), a big brown bear in
profile with a shoulder hump and a heavy, low-slung body, plods to the right along the old paved road
with his head hung low: half-shut eyes under a rueful brow, the corner of his mouth turned up, haloed.
The luggage is strapped on his back: a checked blanket roll across his hindquarters, a saddlebag with
a dark flap and a buckle on his flank, and stuck upright under the strap at the back of the roll, rising
high into the sky over the left shoulder of the window, the bishop's crozier (a solid crook curling into
a volute, with a knop) - the joke of the coin. Faceted snowy peaks (lit on the left, hatched on the
right, jagged snow caps) stand behind him on both sides; far away on the right, small on the plain
beyond the last peak, the domes of Rome. An alpine meadow with tufts of grass runs under the peaks, and
the sun is the hole: wedges of glow and plain sky fan from it.

Design units are mm on the medallion (the builder lands at k ~ 1.015); the scenery goes through ctx.T,
so it stays registered to him whatever the exact fit. Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ursus_bear_common import (HeadFrame, bear_head, bear_textures, blade, catmull, claw_hooks, clean,  # noqa: E402
                                curve, hatch, paw, smooth, solid, stipple, strokes, tidy, unit, wedge)

from medallion_lib import Subject, flat, polys  # noqa: E402

GY = 29.4                       # the road under his paws

# the head: hung low, plodding (nose 27 deg below level)
HF = HeadFrame((22.3, 21.5), 27, 1.2, 1)


def limb(joints, widths, n=12):
    c = catmull(joints, n=n)
    m = len(c)
    idx = np.linspace(0, len(joints) - 1, m)
    w = np.interp(idx, np.arange(len(joints)), widths)
    k = np.ones(5) / 5
    w = np.convolve(np.r_[[w[0]] * 2, w, [w[-1]] * 2], k, mode="valid")
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    left, right = c + nrm * w[:, None] / 2, c - nrm * w[:, None] / 2
    return Polygon(np.vstack([left, right[::-1]])).buffer(0)


def zone(line, far_pts):
    """The region on one side of a lead: the line's points closed round through far_pts."""
    return Polygon(list(line.coords) + list(far_pts)).buffer(0)


LEGS = {
    "fore_near": ([(20.2, 19.6), (21.4, 23.4), (22.2, 26.4), (22.7, 28.3)], [4.6, 3.4, 2.8, 2.7], (21.3, 25.5)),
    "fore_far": ([(18.4, 20.5), (18.4, 24.0), (18.3, 26.6), (18.2, 28.3)], [3.8, 2.9, 2.5, 2.4], (17.0, 20.0)),
    "hind_near": ([(9.2, 20.4), (11.0, 23.6), (10.7, 26.6), (10.5, 28.3)], [5.6, 3.8, 2.8, 2.6], (9.5, 13.3)),
    "hind_far": ([(12.4, 21.5), (13.6, 24.4), (14.0, 26.6), (14.1, 28.3)], [3.8, 2.9, 2.4, 2.3], (12.9, 15.8)),
}


def bear():
    """Ursus walking to the right under his load (mm). Returns a dict of shapes, leads and zones."""
    hd = bear_head(HF)
    outline = ([(6.0, 21.8), (6.3, 19.9), (7.3, 18.6), (8.9, 18.0), (10.8, 17.7), (13.2, 17.4),
                (15.6, 16.8), (17.6, 16.25), (19.2, 16.1), (20.7, 16.6), (21.9, 17.7)]
               + hd["outline"]
               + [(19.4, 24.75), (18.3, 25.25), (17.4, 24.9), (16.4, 25.4),
                  (15.4, 25.0), (14.3, 25.35), (13.2, 24.9), (11.6, 24.7), (9.6, 24.4), (7.6, 23.5)])
    body = smooth(outline, n=12)
    ear = hd["ear"]

    legs = {}
    for k, (j, w, (h0, h1)) in LEGS.items():
        legs[k] = unary_union([limb(j, w), paw(h0, h1, GY)]).buffer(0.3).buffer(-0.3)
    near = unary_union([legs["fore_near"], legs["hind_near"]])
    far = unary_union([legs["fore_far"], legs["hind_far"]])
    sil = unary_union([body, ear, near, far])

    def corner(leg, front):
        """Where a near leg's front (or back) edge leaves the belly."""
        x = body.exterior.intersection(legs[leg].exterior)
        pts = [c for g in getattr(x, "geoms", [x]) for c in g.coords]
        pts = [p for p in pts if p[1] > 22.5]
        return np.array(max(pts, key=lambda c: c[0]) if front else min(pts, key=lambda c: c[0]))

    ps = corner("fore_near", False)      # back of the near foreleg, at the belly
    ph = corner("hind_near", True)       # front of the near hind leg, at the belly
    haunch = LineString(np.vstack([catmull([(8.0, 17.4), (9.9, 19.4), (11.0, 21.4), (11.8, 23.4), tuple(ph)], n=10),
                                   [ph + (-0.05, 0.25)]]))
    haunch_zone = zone(haunch, [(ph[0] - 0.3, 30), (0, 30), (0, 10), (8.0, 10)])

    jaw_over_leg = body.exterior.intersection(legs["fore_near"].buffer(0.02))
    leads = [hd["cheek_line"].intersection(body), hd["muzzle_line"], hd["nose"].exterior, jaw_over_leg,
             ear.exterior.difference(body.buffer(-0.02)), body.exterior.intersection(ear.buffer(0.02)),
             haunch]
    inner = body.buffer(-0.05)
    edge = sil.exterior.buffer(0.06)
    for k in ("fore_near", "hind_near"):
        leads.append(legs[k].exterior.difference(inner).difference(edge))
    for k in ("fore_far", "hind_far"):
        leads.append(body.exterior.intersection(legs[k].buffer(0.5)).difference(near))

    head_zone = zone(hd["cheek_line"], [(40, 32), (40, 5)])
    muzzle_zone = zone(hd["muzzle_line"], [(40, 32), (40, 5)])
    return dict(hd=hd, body=body, ear=ear, legs=legs, near=near, far=far, sil=sil, leads=leads, haunch_line=haunch,
                ps=ps, haunch=haunch_zone, head=head_zone, muzzle=muzzle_zone)


def build(style):
    B = bear()
    hd, body, ear, near, far = B["hd"], B["body"], B["ear"], B["near"], B["far"]

    # ---- the load: a blanket roll strapped across his back, a saddlebag on his flank ----
    RY0, RY1 = 15.9, 18.85                  # top and bottom of the roll
    RM = (RY0 + RY1) / 2
    RX0, RX1 = 7.6, 14.0
    roll = smooth([(RX0 + 0.45, RY1 - 0.08), (RX0, RM), (RX0 + 0.45, RY0 + 0.08), (10.8, RY0), (RX1 - 0.45, RY0 + 0.12),
                   (RX1, RM), (RX1 - 0.45, RY1 - 0.08), (10.8, RY1)], n=10)
    roll_end = smooth([(RX0 + 0.45, RY0 + 0.05), (RX0 + 1.15, RY0 + 0.55), (RX0 + 1.3, RM), (RX0 + 1.1, RY1 - 0.5),
                       (RX0 + 0.45, RY1 - 0.05), (RX0, RM)], n=10)
    th = np.linspace(0, 1.5 * 2 * np.pi, 120)
    rr = np.interp(th, [0, th[-1]], [0.78, 0.12])
    ec = np.array([RX0 + 0.66, RM])
    roll_curl = LineString(np.c_[ec[0] + 0.48 * rr * np.cos(-th + 1.2), ec[1] + 1.4 * rr * np.sin(-th + 1.2)])
    strap = curve([(12.55, RY0 - 0.6), (12.65, RM), (12.55, RY1 + 0.6)], n=8)
    bag = smooth([(11.0, 19.2), (15.6, 18.4), (15.95, 21.4), (15.45, 22.8), (11.8, 23.0), (11.0, 22.0)], n=6)
    flap_line = curve([(10.3, 20.3), (13.3, 21.25), (16.4, 20.1)], n=10)
    flap = zone(flap_line, [(16.4, 15.0), (10.3, 15.0)]).intersection(bag)
    # the round of the shoulder, behind the hump, down to the back of the near foreleg
    ps = B["ps"]
    shoulder_line = LineString(np.vstack([catmull([(17.0, 15.0), (17.5, 17.8), (17.8, 20.6), (18.4, 23.0), tuple(ps)], n=10),
                                          [ps + (0.1, 0.25)]]))
    shoulder = zone(shoulder_line, [(35, 26), (35, 10)])
    buckle = Polygon([(13.0, 20.8), (13.6, 20.9), (13.55, 21.7), (12.95, 21.6)])

    # ---- the crozier, stuck upright under the strap at the back of the roll; the crook etches solid ----
    SX0, SX1 = (10.15, 18.7), (9.42, 11.75)          # foot (hidden in the roll) and the top of the staff
    staff = blade([SX0, ((SX0[0] + SX1[0]) / 2, (SX0[1] + SX1[1]) / 2), SX1], [0.42, 0.42, 0.42])
    knop = smooth([(SX1[0] - 0.36, SX1[1] + 0.15), (SX1[0], SX1[1] - 0.3), (SX1[0] + 0.36, SX1[1] + 0.15),
                   (SX1[0], SX1[1] + 0.45)], n=8)
    cc = np.array([8.15, 10.05])
    th = np.linspace(0, -1.72 * np.pi, 120)          # up the right side, over the top, down and in
    rr = np.interp(th, [th[-1], -1.0 * np.pi, 0], [0.5, 1.12, 1.3])
    spiral = np.c_[cc[0] + rr * np.cos(th), cc[1] + rr * np.sin(th)]
    neck = catmull([SX1, (SX1[0] + 0.02, SX1[1] - 0.6), tuple(spiral[0]), tuple(spiral[8])], n=8)
    cl = np.vstack([neck[:-9], spiral])
    crook = blade([tuple(p) for p in cl[::4]], [0.42, 0.62, 0.74, 0.74, 0.68, 0.58, 0.5], n=4)
    curl_end = Point(*spiral[-1]).buffer(0.36, 24)
    crook = unary_union([crook, curl_end])
    crozier = clean(unary_union([staff, knop, crook]).buffer(0.05).buffer(-0.05))
    crozier_fill = [g for d in (0.14, 0.25, 0.36) for g in flat(crook.buffer(-d).boundary)]
    crozier_fill += flat(knop.buffer(-0.16).boundary)

    parts = [body, ear] + list(B["legs"].values()) + [roll, crozier]

    leads = [l.difference(bag).difference(roll) if l is B["haunch_line"] else l for l in B["leads"]]
    leads += [shoulder_line.difference(roll.buffer(0.02)), bag.exterior.difference(roll.buffer(0.02)), flap_line.intersection(bag),
              roll.exterior, roll_end.exterior.intersection(roll.buffer(0.02))]
    leads += [strap.intersection(roll)]
    leads += crozier_fill

    def role_of(pt, pane):
        if crozier.buffer(0.02).contains(pt):
            return "ub_dark"
        if ear.contains(pt) and not body.buffer(-0.05).contains(pt):
            return "ub_ear"
        if roll_end.contains(pt):
            return "ub_blank"
        if roll.buffer(0.02).contains(pt):
            return "ub_blanket"
        if bag.contains(pt):
            return "ub_dark" if flap.contains(pt) else "red"
        if far.contains(pt) and not near.contains(pt) and not body.buffer(-0.2).contains(pt):
            return "ub_coat_dark"
        if near.contains(pt) and not body.buffer(-0.2).contains(pt):
            return "ub_leg"
        if B["head"].contains(pt):
            return "ub_muzzle" if B["muzzle"].contains(pt) else "ub_face"
        if shoulder.contains(pt) or B["haunch"].contains(pt):
            return "ub_haunch"
        return "ub_coat"

    # ---------------- the Alps (mm) ----------------
    Y_H = 15.9                                   # the far horizon, where Rome stands
    Y_R = 27.3                                   # the far edge of the road (left); it climbs away to the right

    def peak(apex, left_foot, right_foot, ridge, snow):
        """A faceted peak: lit face left of the ridge, shaded face right of it, a jagged snow cap."""
        body_ = Polygon([apex, right_foot, (right_foot[0] + 2.6, right_foot[1] + 3.6), (right_foot[0] + 2.6, 40),
                         (left_foot[0], 40), left_foot]).buffer(0)
        lit = Polygon(list(ridge) + [(ridge[-1][0] - 30, ridge[-1][1]), (apex[0] - 30, apex[1])]).buffer(0)
        cap = Polygon(list(snow) + [(snow[-1][0], apex[1] - 5), (snow[0][0], apex[1] - 5)]).buffer(0)
        return body_, lit.intersection(body_), cap.intersection(body_)

    PEAKS = [  # apex, left foot, right foot, ridge (apex -> down), snow line (left -> right)
        ((4.6, 12.6), (-2.0, 22.0), (9.6, 17.8), [(4.6, 12.6), (5.2, 15.4), (4.9, 18.5)],
         [(2.0, 15.2), (3.3, 14.6), (4.2, 15.5), (5.0, 14.4), (5.8, 15.4), (6.8, 14.9), (8.0, 16.2)]),
        ((11.4, 13.4), (8.2, 17.4), (16.0, 19.0), [(11.4, 13.4), (11.9, 16.0), (11.6, 18.5)],
         [(9.4, 15.4), (10.3, 15.0), (11.1, 15.8), (11.8, 14.8), (12.6, 15.7), (13.6, 15.4), (14.6, 16.4)]),
        ((26.4, 9.0), (20.0, 18.0), (28.9, Y_H), [(26.4, 9.0), (25.9, 12.0), (26.5, 15.0), (26.2, 18.0)],
         [(23.4, 12.6), (24.6, 11.8), (25.4, 12.9), (26.3, 11.6), (27.1, 12.7), (28.0, 12.1), (29.0, 13.2)]),
    ]
    ROME = [  # the domes of Rome, tiny on the far horizon (mm): (centre x, radius, drum height)
        (30.35, 0.72, 0.4), (29.05, 0.4, 0.22), (31.6, 0.38, 0.2)]

    def rome():
        g = [box(28.6, Y_H - 0.45, 32.6, Y_H + 0.2)]                     # the roofs of the city
        for cx, r, dh in ROME:
            base = Y_H - 0.45
            g.append(box(cx - r, base - dh, cx + r, base + 0.05))        # drum
            g.append(Point(cx, base - dh).buffer(r, 32).intersection(box(cx - r, base - dh - r, cx + r, base - dh)))
        cx, r, dh = ROME[0]
        top = Y_H - 0.45 - dh - r
        g.append(box(cx - 0.1, top - 0.38, cx + 0.1, top + 0.05))       # lantern
        g.append(box(29.75, Y_H - 1.05, 30.0, Y_H - 0.4))                 # (hidden behind the drum)
        return unary_union(g).buffer(0.04).buffer(-0.04)

    def scenery(ctx, fr):
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []
        # daylight: wedges from the hole (the sun), alternating glow and plain sky (no wedge edge lands on
        # the crozier or the peaks' tips)
        edges = [-62, -46, -31, -16, -2, 12, 120, 135, 150, 186, 202, 218, 234, 250]
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append({"poly": wedge(hc, lo, hi), "role": "sky_a" if i % 2 else "sky_b"})
        # the far plain beyond the pass, and Rome on it
        regs.append({"poly": T(box(26.0, Y_H, 40, 40)), "role": "ub_plain"})
        regs.append({"poly": T(rome()), "role": "ub_rome"})
        for apex, lf, rf, ridge, snow in PEAKS:
            body_, lit, cap = peak(apex, lf, rf, ridge, snow)
            regs.append({"poly": T(body_), "role": "ub_rock_shade"})
            regs.append({"poly": T(lit), "role": "ub_rock_lit"})
            regs.append({"poly": T(cap), "role": "ub_snow"})
        # the alpine meadow below the passes
        meadow = Polygon(list(catmull([(-2, 20.6), (6.0, 20.0), (14.0, 20.5), (24.0, 20.4), (29.0, 18.6), (37, 17.7)], n=8))
                         + [(37, 40), (-2, 40)]).buffer(0)
        regs.append({"poly": T(meadow), "role": "ub_meadow"})
        # the road: under his paws, climbing away round the hillside on the right
        top = catmull([(-2, Y_R + 0.3), (8.0, Y_R), (18.0, Y_R - 0.1), (25.0, Y_R - 0.5), (29.5, 26.2),
                       (34.0, 24.6)], n=10)
        road = Polygon(list(top) + [(37, 40), (-2, 40)]).buffer(0)
        regs.append({"poly": T(road), "role": "ub_road"})
        return tidy(regs, fr["avail"], min_w=0.8, min_area=0.8, hard=("ub_rome",))

    details = list(hd["details"]) + solid(hd["nose"])
    details += solid(buckle, step=0.04, inset=0.0)
    details.append(roll_curl)
    # the claws: three dark hooks curving down over the toes of the near forepaw
    h1 = LEGS["fore_near"][2][1]
    claw_shapes = claw_hooks([(h1 - 1.75, GY - 1.05), (h1 - 1.15, GY - 0.93), (h1 - 0.55, GY - 0.81)], 1)
    for c in claw_shapes:
        details += solid(c, step=0.04, inset=0.0)
    claw_zone = unary_union(claw_shapes).buffer(0.18)

    tex = bear_textures(1, head_angle=27)
    _leg = tex["ub_leg"]
    tex["ub_leg"] = lambda pane, ctx: _leg(pane.difference(ctx.T(claw_zone)), ctx)

    def blanket(pane, ctx):
        """A woollen blanket: a broad check."""
        reg = pane.buffer(-0.1)
        return hatch(reg, 0.62, 0) + hatch(reg, 0.62, 90)

    def road(pane, ctx):
        """The old Roman road over the pass: worn paving stones in staggered courses."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(8)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.1, y1, 0.95)):
            x = x0 - rng.uniform(0, 1.2)
            while x < x1:
                w = rng.uniform(1.1, 1.7)
                st = Polygon([(x + 0.12, y + 0.12), (x + w - 0.12, y + 0.12), (x + w - 0.12, y + 0.83),
                              (x + 0.12, y + 0.83)]).buffer(-0.12).buffer(0.12)
                piece = st.intersection(reg)
                if piece.area > 0.25:
                    out += [LineString(g.exterior.coords) for g in polys(piece) if g.area > 0.2]
                x += w
        return out

    def meadow(pane, ctx):
        """Alpine turf: little tufts of grass."""
        reg = pane.buffer(-0.18)
        out = []
        rng = np.random.default_rng(4)
        x0, y0, x1, y1 = pane.bounds
        for j, y in enumerate(np.arange(y0 + 0.4, y1, 0.75)):
            for x in np.arange(x0 + (0.55 if j % 2 else 0.0), x1, 1.1):
                p = np.array([x, y]) + rng.uniform(-0.15, 0.15, 2)
                for dx in (-0.16, 0.0, 0.16):
                    l = LineString([p + (dx * 0.4, 0), p + (dx, -0.34 + abs(dx))])
                    if reg.contains(l):
                        out.append(l)
        return out

    def plain(pane, ctx):
        """The far plain of Italy: fine stipple."""
        return stipple(pane.buffer(-0.15), 0.5, 0.06, 12)

    def rock_shade(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.36, 60)

    def rock_lit(pane, ctx):
        """Sunlit rock: a few strokes down the fall line."""
        return strokes(pane.buffer(-0.2), unit([0.35, 1.0]), 1.1, 0.9, 0.7, 17, curl=0.05, jitter=0.15)

    tex.update({"ub_road": road, "ub_meadow": meadow, "ub_plain": plain, "ub_rock_shade": rock_shade,
                "ub_rock_lit": rock_lit, "ub_snow": lambda p, c: [], "ub_rome": lambda p, c: [],
                "ub_blanket": blanket})
    return Subject(
        name="ursus-bear",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        halo=(HF(0.9, -3.3), 3.7),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
