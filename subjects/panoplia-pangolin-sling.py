"""Panoplia the Pangolin - the fifth smooth stone (1 Samuel 17:40). Reverse of the pair
(front: panoplia-pangolin).

"And he chose him five smooth stones out of the brook, and put them in a shepherd's bag ... and his sling
was in his hand." Long before Saint Paul, as a very young pangolin asleep in the brook in the valley of
Elah, Panoplia was picked up by a shepherd boy who mistook her for a smooth stone, which explains a good
deal about that famous afternoon.

Panoplia (the same figure as on the front, _panoplia_pangolin_common.py, pose "curl") has rolled herself
into a tight ball and lies in the leather pouch of David's sling as the fifth stone, about to be let fly:
her scales run round the ball in rows, her long tail comes round under her and curls up across her
belly, her forearm is folded against her chest with its three big curved claws across her belly, and
the tip of her snout and one shy eye peek out at the top of the ball. The sling's two bold cords rise
from the pouch and converge into the hole above (David himself is out of the picture). The giant is shown
only by his towering shin in a studded bronze greave, his foot in a strapped sandal on the bank beyond
her, and the studded rim of his huge round shield coming in from the upper right. Below, the brook runs
level across the coin with the other four smooth stones in it; the low hills of the valley of Elah lie
on the horizon, and wedges of light fall from the hole.

Design units are mm on the medallion at about 1:1 (the builder lands at ~1.01); the scenery goes through
ctx.T, so it stays registered to her. y points down.
"""
import os
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _panoplia_pangolin_common import (claw, clean, fill_specks, limb, pane_edges, pangolin, skin_tex,  # noqa: E402
                                       smooth)

from medallion_lib import Subject, catmull, flat, polys  # noqa: E402

BC = np.array([16.6, 22.85])         # the centre of the ball
SCALE = 0.9                          # she is younger here: a little smaller than on the front
Y_W = 28.4                           # the far bank of the brook (the water runs from here to the rim)
Y_F = 28.0                           # the giant's sole, on the bank beyond her
SHC, SHR, SH_RIM = np.array([36.2, 1.6]), 15.0, 1.45    # the giant's huge round shield: centre, radius, rim


def hatch(reg, pitch, angle):
    if reg is None or reg.is_empty:
        return []
    a_ = np.radians(angle)
    dv = np.array([np.cos(a_), np.sin(a_)])
    nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    Rr = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for kk in np.arange(-Rr, Rr, pitch):
        p0 = c + nv * kk - dv * Rr
        out += flat(LineString([p0, p0 + dv * 2 * Rr]).intersection(reg))
    return [l for l in out if l.length > 0.15]


def dots(reg, pitch=0.55, r=0.08, inset=0.18):
    reg = reg.buffer(-inset)
    out = []
    if reg.is_empty:
        return out
    x0, y0, x1, y1 = reg.bounds
    for j, y in enumerate(np.arange(y0, y1, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
            if reg.contains(Point(x, y)):
                out.append(LineString(Point(x, y).buffer(r, 10).exterior.coords))
    return out


def build(style):
    # ---------------- Panoplia, very young, rolled into a ball ----------------
    G0 = pangolin("curl", 1.0)                       # find the ball's centre, then put it at BC
    (ox, oy), _ = G0["rim"]
    G = pangolin("curl", SCALE, origin=(BC[0] - ox * SCALE, BC[1] - oy * SCALE))
    (cx, cy), R = G["rim"]
    Hp = G["Hp"]
    disc = Point(cx, cy).buffer(R, 160)
    belly = max(polys(clean(disc.difference(G["body"]))), key=lambda q: q.area)    # her soft belly, curled in
    ball = clean(unary_union([G["body"], belly]).buffer(0.05).buffer(-0.05))
    # her forearm, folded down against her chest; the paw's three big curved claws lie across her belly
    forearm = clean(unary_union([limb([(17.45, 19.3), (16.95, 21.0), (16.5, 22.7)], [1.45, 1.45, 1.5]),
                                 Point(16.35, 23.35).buffer(0.98, 48)]).buffer(0.2).buffer(-0.2))
    fclaws = []
    for i, by in enumerate((22.7, 23.4, 24.05)):
        c_ = claw((17.05 - 0.1 * i, by), (1.0, -0.3 + 0.1 * i), 1.3 - 0.1 * i, w0=0.42, bend=0.55)
        fclaws.append(clean(c_.difference(forearm.buffer(-0.05))))

    # ---------------- the sling: a leather pouch cradling her, two cords rising into the hole ----------------
    a = np.radians(np.linspace(2, 178, 80))
    outer = [tuple(BC + (R + 1.35 - 0.95 * abs(np.cos(t)) ** 3) * np.array([np.cos(t), np.sin(t)])) for t in a]
    inner = [tuple(BC + (R - 0.3) * np.array([np.cos(t), np.sin(t)])) for t in a[::-1]]
    pouch = max(polys(clean(Polygon(outer + inner).buffer(0).difference(ball.buffer(-0.02)))), key=lambda q: q.area)
    pouch_ends = [BC + (R - 0.6) * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]) for t in (178, 2)]
    cord_tops = [np.array([12.9, 14.2]), np.array([22.1, 14.2])]

    # ---------------- the giant (scenery): his towering shin in a bronze greave, his foot in a sandal ------
    leg = smooth([(21.4, Y_F + 0.35), (21.35, 27.0), (22.3, 26.15), (24.0, 25.3), (25.7, 24.2),       # toes, instep
                  (26.55, 22.6), (26.6, 19.5), (26.8, 15.5), (27.4, 11.0), (28.4, 6.0), (29.6, 1.0),    # ankle, shin
                  (40.0, 1.0), (40.0, 22.0),                                                         # beyond the rim
                  (31.0, 21.6), (30.5, 24.0), (31.1, 26.2), (31.4, Y_F + 0.35)], n=10)             # calf, heel
    greave = smooth([(26.2, 22.0), (26.3, 18.5), (26.5, 14.0), (27.2, 9.0), (28.2, 3.0), (36.0, 3.0),
                     (32.6, 12.0), (31.6, 17.0), (30.8, 21.2), (28.5, 22.9)], n=10).intersection(leg.buffer(0.3))
    ridge = LineString(catmull([(28.5, 22.9), (28.25, 18.5), (28.6, 13.0), (29.8, 4.0)], n=10))
    straps = [LineString(catmull([(22.4, 26.2), (22.9, 27.0), (23.3, Y_F + 0.5)], n=6)),
              LineString(catmull([(24.1, 25.3), (24.7, 26.4), (25.0, Y_F + 0.5)], n=6)),
              LineString(catmull([(25.8, 24.2), (27.9, 24.65), (30.6, 24.0)], n=8))]
    sole = LineString([(21.0, Y_F - 0.3), (32.0, Y_F - 0.3)])

    # ---------------- the other four smooth stones, in the brook ----------------
    stones = [clean(shapely.affinity.rotate(shapely.affinity.scale(Point(x, y).buffer(1.0, 48), w / 2, h / 2), t))
              for (x, y, w, h, t) in [(10.95, 29.3, 2.5, 1.6, -12), (13.65, 30.9, 1.9, 1.25, 8),
                                      (20.1, 31.2, 2.1, 1.3, -6), (23.0, 29.75, 2.35, 1.45, 14)]]

    # ---------------- leads ----------------
    sil = clean(unary_union([ball, pouch, forearm] + stones + fclaws))
    under = forearm.buffer(-0.02)
    leads = pane_edges(G["panes"], sil) + G["outlines"] + [G["skin_line"].intersection(sil)] + flat(belly.boundary)
    leads = [l.difference(under) for l in leads] + [pouch.exterior, forearm.exterior]
    leads += [c.boundary for c in fclaws]
    leads += [st_.exterior for st_ in stones]
    leads += fill_specks(sil, leads, k=1.0)

    def role_of(pt, pane):
        if any(st_.buffer(0.03).contains(pt) for st_ in stones):
            return "stone"
        if pouch.buffer(0.03).contains(pt):
            return "pouch"
        if forearm.buffer(0.03).contains(pt):
            return "bareskin"
        if G["scaled"].buffer(0.03).contains(pt):
            return "scale"
        return "bareskin"

    marks = list(zip(G["panes"], G["marks"]))

    def scale_tex(pane, ctx):
        """Each scale: a painted line just inside its rounded free edge."""
        pt = pane.representative_point()
        for p, m in marks:
            if p.contains(pt):
                reg = pane.buffer(-0.12)
                return [g for l in m for g in flat(l.intersection(reg)) if g.length > 0.4]
        return []

    # ---------------- the scene ----------------
    def scenery(ctx, fr):
        T = ctx.T
        regs = []
        big = 60
        field = fr["field"]
        # the hills of the valley of Elah, low on the horizon
        hill_l = Polygon(catmull([(-5, 18.8), (2.0, 18.5), (6.5, 19.4), (10.5, 21.2), (14.0, 22.8), (20, 23.4)],
                                 n=10).tolist() + [(20, big), (-5, big)]).buffer(0)
        hill_r = Polygon(catmull([(15, 23.6), (20.5, 22.8), (25.0, 21.4), (29.0, 19.8), (40, 19.0)],
                                 n=10).tolist() + [(40, big), (15, big)]).buffer(0)
        regs.append({"poly": T(hill_l), "role": "hill"})
        regs.append({"poly": T(hill_r), "role": "hill"})
        # the brook, level across the bottom
        regs.append({"poly": T(box(-big, Y_W, big, big)), "role": "brook"})
        # the giant's shin and sandalled foot, then his shield in front of his knee
        regs.append({"poly": T(leg), "role": "giant",
                     "leads": [T(s_).intersection(T(leg)).difference(fr["sil"]) for s_ in straps + [sole]]})
        regs.append({"poly": T(greave), "role": "greave", "leads": [T(ridge)]})
        shield = Point(*SHC).buffer(SHR, 240)
        regs.append({"poly": T(shield), "role": "shield_face"})
        regs.append({"poly": T(shield.difference(Point(*SHC).buffer(SHR - SH_RIM, 240))), "role": "shield_rim"})
        # small pockets left between her pouch and the far bank: part of the brook
        brook = regs[2]["poly"]
        taken = unary_union([r_["poly"] for r_ in regs])
        for pk in polys(fr["avail"].intersection(taken).difference(brook)):
            if pk.bounds[3] > T(Point(0, Y_W - 0.2)).y and (pk.area < 3.0 or pk.buffer(-0.45).is_empty):
                brook = brook.union(pk.buffer(0.01))
        regs[2]["poly"] = brook
        for r_ in regs:
            r_["poly"] = shapely.set_precision(shapely.set_precision(r_["poly"].buffer(0), 0.002), 0)
        # the sky: wedges of light from the hole, glow and plain glass in turn
        hc = np.array(fr["hole_c"])
        sky = T(box(-big, -big, big, Y_W)).difference(unary_union([r_["poly"] for r_ in regs]))
        edges = [-15, 15, 40, 93, 148, 172, 195]       # kept clear of the cords (51-71 and 115-140 degrees)
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            a_ = np.radians(np.linspace(lo, hi, 24))
            w_ = Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a_])
            regs.append({"poly": w_.intersection(sky), "role": "sky_glow" if i % 2 == 0 else "sky_plain"})
        rest = sky.difference(unary_union([r_["poly"] for r_ in regs[-len(edges) + 1:]]))
        if not rest.is_empty and rest.area > 0.05:
            regs.append({"poly": rest, "role": "sky_plain"})
        for r_ in regs:
            r_["poly"] = shapely.set_precision(shapely.set_precision(r_["poly"].buffer(0), 0.002), 0)
        # the sling's cords: from the pouch up into the hole (David's hand), three leads side by side so each
        # etches as one bold solid cord
        cords = []
        for p0, p1 in zip(pouch_ends, cord_tops):
            d_ = (p1 - p0) / np.linalg.norm(p1 - p0)
            n_ = np.array([-d_[1], d_[0]])
            for o_ in (-0.2, 0.0, 0.2):
                cords.append(T(LineString([tuple(p0 + n_ * o_), tuple(p1 + (p1 - p0) * 0.6 + n_ * o_)]))
                             .intersection(field).difference(fr["sil"]))
        for r_ in regs:
            r_["leads"] = r_.get("leads", []) + cords
        return regs

    # ---------------- textures (mm) ----------------
    def ripples(pane, ctx):
        """The brook: rows of small waves."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.5)):
            x = x0 - (0.6 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString(catmull([(x, y), (x + 0.3, y - 0.12), (x + 0.6, y), (x + 0.9, y)],
                                               n=6)).intersection(reg))
                x += 1.3
        return out

    def stone(pane, ctx):
        """A smooth stone: a highlight arc on the side toward the light, a little shading on the other."""
        c = np.array(pane.centroid.coords[0])
        g = pane.buffer(-0.32)
        out = []
        if not g.is_empty:
            lit = Polygon([tuple(c + (-4, -4)), tuple(c + (1.2, -4)), tuple(c + (-0.25, -0.25)), tuple(c + (-4, 1.0))])
            out += [l for q in polys(g) for l in flat(q.exterior.intersection(lit)) if l.length > 0.25]
        shade = pane.difference(shapely.affinity.translate(pane, 0.3, 0.38)).buffer(-0.1)
        return out + hatch(shade, 0.3, -45)

    def studs(pane, ctx):
        """The shield's rim: a row of big rivets."""
        c = ctx.Tp([tuple(SHC)])[0]
        rr = (SHR - SH_RIM / 2) * ctx.k
        out = []
        reg = pane.buffer(-0.2)
        for a_ in np.radians(np.arange(90, 271, 6.0)):
            p = Point(*(c + rr * np.array([np.cos(a_), np.sin(a_)])))
            if reg.contains(p.buffer(0.31)):
                out.append(LineString(p.buffer(0.3, 20).exterior.coords))
                out.append(LineString(p.buffer(0.12, 12).exterior.coords))
        return out

    def shield_face(pane, ctx):
        """Bronze: rings round the boss, far off beyond the rim."""
        c = Point(*ctx.Tp([tuple(SHC)])[0])
        reg = pane.buffer(-0.12)
        return [l for r_ in np.arange(1.0, 16.0, 0.42) for l in flat(c.buffer(r_ * ctx.k, 200).exterior.intersection(reg))
                if l.length > 0.2]

    def glow(pane, ctx):
        """Light from the hole: rings round it."""
        reg = pane.buffer(-0.1)
        hc = Point(*ctx.hole_c)
        return [l for r_ in np.arange(7.4, 30, 0.45) for l in flat(hc.buffer(r_, 240).exterior.intersection(reg))
                if l.length > 0.2]

    return Subject(
        name="panoplia-pangolin-sling",
        parts=[sil],
        leads=leads,
        role_of=role_of,
        eyes=[(G["eye"], 0.24), (Hp(5.45, 0.02), 0.3)],                                   # eye, nose pad
        details=[LineString(catmull([Hp(1.65, 0.6), Hp(2.05, 0.68), Hp(2.45, 0.58)], n=6))],   # shy lid
        scenery=scenery,
        sky_rays=0,
        textures={"scale": scale_tex, "bareskin": skin_tex, "pouch": lambda p, c: hatch(p.buffer(-0.1), 0.34, 60),
                  "brook": ripples, "stone": stone, "hill": lambda p, c: hatch(p.buffer(-0.1), 0.42, 45),
                  "giant": lambda p, c: [], "greave": lambda p, c: dots(p),
                  "shield_face": shield_face, "shield_rim": studs, "sky_glow": glow,
                  "sky_plain": lambda p, c: hatch(p.buffer(-0.1), 0.45, 0)},
    )
