"""Panoplia the Pangolin - the whole armour of God (Ephesians 6:11-17). Front of the pair
(reverse: panoplia-pangolin-sling).

"Put on the whole armour of God." Panoplia was born already wearing armour, which she considered a head
start, and Saint Paul had her in mind when he wrote to the Ephesians.

Panoplia (the shared figure of _panoplia_pangolin_common.py) has reared up on her hind legs, very proud
and a little comic, her own scales a second armour: rows of big overlapping scales, every one a leaded
pane, run down her back to the tip of her long tail, which sweeps down to the road behind her. Over them
she wears the rest of it:
  * the helmet of salvation: a Roman galea, a size too big, gold above its rim band, with a red brush crest;
  * the breastplate of righteousness: a gold cuirass over her chest, from under her chin to her hips;
  * the belt of truth: a gold band round her hips;
  * the shield of faith: a round shield with a cross and a boss, held in front of her, the three big
    curved claws of her near forepaw hooked over its rim;
  * the sword of the Spirit: a gladius thrust out before her in her other forepaw, held a little high.
Her long snout points the way, her eye is shy under a heavy lid, and her hind feet show their claws.
Behind her stands a Roman triumphal arch (piers of ashlar, a column at each face, a ring of voussoirs
with a keystone, the cornice and the attic); a level road of big paving stones runs underfoot. The sky
is wedges of light from the hole, and a bright shaft falls on her face.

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
from _panoplia_pangolin_common import (clean, fill_specks, limb, merge_small, pane_edges, pangolin,  # noqa: E402
                                       skin_tex, smooth, wb, wf)

from medallion_lib import Subject, catmull, flat, polys  # noqa: E402

GY = 29.5                       # the road (soles of the feet)

# the arch
AX, AR, ASP = 7.3, 2.75, 21.0   # the archway: centre x, radius, springing line
PX0, PX1 = 2.2, 12.4            # the arch's outer faces
VR = AR + 1.05                  # outer radius of the voussoirs
TOP = 15.4                      # top of the entablature


def hatch(reg, pitch, angle):
    if reg is None or reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for kk in np.arange(-R, R, pitch):
        p0 = c + nv * kk - dv * R
        out += flat(LineString([p0, p0 + dv * 2 * R]).intersection(reg))
    return [l for l in out if l.length > 0.15]


def build(style):
    G = pangolin("stand", 1.0)
    W, Hp = G["W"], G["Hp"]
    body = G["body"]

    # ---------------- hind legs: a heavy thigh, a short shank, a broad rounded foot ----------------
    SINK = 0.3                                   # the feet stand a little into the road: no slivers at the soles
    near_leg = limb([(22.6, 25.2), (23.3, 26.9), (23.2, 28.3)], [3.2, 2.4, 2.2])
    near_foot = smooth([(21.95, GY + SINK), (21.85, GY - 0.8), (22.45, GY - 1.5), (23.6, GY - 1.32), (24.75, GY - 0.9),
                        (25.45, GY - 0.4), (25.5, GY + 0.1)], n=8)
    near = clean(unary_union([near_leg, near_foot]).buffer(0.3).buffer(-0.3))
    far_leg = limb([(20.5, 25.9), (19.6, 27.4), (19.2, 28.3)], [3.0, 2.2, 2.0])
    far_foot = smooth([(17.95, GY + SINK), (17.85, GY - 0.75), (18.45, GY - 1.42), (19.6, GY - 1.28), (20.75, GY - 0.82),
                       (21.4, GY - 0.32), (21.5, GY + SINK)], n=8)
    far = clean(unary_union([far_leg, far_foot]).buffer(0.3).buffer(-0.3).difference(near.buffer(0.02)))

    def nails(x1, n_=3):
        """Stout claws along the front of a hind foot: small arcs on the sole (painted)."""
        out = []
        for i in range(n_):
            x = x1 - 0.42 - i * 0.62
            out.append(LineString(catmull([(x - 0.25, GY - 0.02), (x - 0.2, GY - 0.42), (x + 0.05, GY - 0.55),
                                           (x + 0.27, GY - 0.35), (x + 0.3, GY - 0.02)], n=5)))
        return out

    # ---------------- the shield of faith: round, with a cross and a boss, held in front of her ----------------
    SC, SR = np.array([25.6, 24.3]), 3.45
    shield = Point(*SC).buffer(SR, 96)
    shield_in = Point(*SC).buffer(SR - 0.8, 96)
    boss = Point(*SC).buffer(0.72, 48)
    cw = 0.55
    cross = unary_union([Polygon([(SC[0] - cw, SC[1] - SR), (SC[0] + cw, SC[1] - SR),
                                  (SC[0] + cw, SC[1] + SR), (SC[0] - cw, SC[1] + SR)]),
                         Polygon([(SC[0] - SR, SC[1] - cw), (SC[0] + SR, SC[1] - cw),
                                  (SC[0] + SR, SC[1] + cw), (SC[0] - SR, SC[1] + cw)])]).intersection(shield_in)

    def rim_pt(a_deg, r):
        a_ = np.radians(a_deg)
        return SC + r * np.array([np.cos(a_), np.sin(a_)])

    # her near forepaw grips the shield from behind: three big curved claws hooked over its rim
    shield_claws = []
    for a_ in (-144, -119, -94):
        cc = catmull([rim_pt(a_ - 9, SR + 1.0), rim_pt(a_ - 3, SR + 0.95), rim_pt(a_ + 2, SR + 0.55),
                      rim_pt(a_ + 3, SR + 0.02)], n=8)
        t = np.linspace(0, 1, len(cc))
        seg = np.gradient(cc, axis=0)
        seg /= np.linalg.norm(seg, axis=1)[:, None]
        nn = np.c_[-seg[:, 1], seg[:, 0]]
        w = (0.5 - 0.42 * t ** 1.3) / 2
        shield_claws.append(Polygon(np.vstack([cc + nn * w[:, None], (cc - nn * w[:, None])[::-1]])).buffer(0))

    # ---------------- the sword of the Spirit: a gladius in her far forepaw, thrust forward ----------------
    d = np.array([1.0, -0.24])
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    G0 = np.array([27.85, 19.95])                    # the front of the guard
    blade = Polygon([G0 + n * 0.5, G0 + d * 3.0 + n * 0.5, G0 + d * 4.05, G0 + d * 3.0 - n * 0.5, G0 - n * 0.5])
    guard = Polygon([G0 + n * 1.0, G0 + n * 1.0 - d * 0.5, G0 - n * 1.0 - d * 0.5, G0 - n * 1.0]).buffer(0.08)
    pommel = Point(*(G0 - d * 2.05)).buffer(0.52, 32)
    # her far forepaw, closed round the grip between the guard and the pommel (the arm is behind her chest)
    pc = G0 - d * 1.15
    paw = clean(smooth([tuple(pc + d * u + n * v) for u, v in
                        [(0.72, 0.78), (0.0, 0.92), (-0.72, 0.72), (-0.78, 0.0), (-0.72, -0.72), (0.0, -0.9),
                         (0.72, -0.78)]], n=8))

    # ---------------- the helmet of salvation: a Roman galea, a size too big, with a brush crest ----------------
    helmet = clean(smooth([Hp(2.95, 0.6), Hp(3.0, 0.95), Hp(2.75, 1.45), Hp(2.25, 2.1), Hp(1.5, 2.58), Hp(0.6, 2.75),
                           Hp(-0.3, 2.55), Hp(-0.95, 2.05), Hp(-1.35, 1.6), Hp(-2.0, 1.2), Hp(-2.0, 0.88),
                           Hp(-1.2, 1.0), Hp(-0.5, 0.95), Hp(0.0, 0.85), Hp(0.1, 0.3), Hp(0.25, -0.55), Hp(0.7, -0.98),
                           Hp(1.3, -0.78), Hp(1.48, 0.05), Hp(1.62, 0.62), Hp(2.2, 0.7)], n=6))
    rim_band = LineString(catmull([Hp(-1.3, 2.25), Hp(-0.85, 1.75), Hp(-0.2, 1.48), Hp(0.6, 1.33), Hp(1.7, 1.27),
                                   Hp(3.2, 1.3), Hp(3.8, 1.35)], n=10))
    cheek = LineString(catmull([Hp(-0.5, 1.0), Hp(-0.2, 0.95), Hp(0.6, 0.8), Hp(1.7, 0.75), Hp(2.3, 0.72)], n=6))
    crest = clean(smooth([Hp(-0.75, 1.95), Hp(-0.5, 3.0), Hp(0.05, 3.7), Hp(0.8, 4.0), Hp(1.6, 3.75),
                          Hp(2.25, 3.0), Hp(2.45, 1.85), Hp(1.5, 2.3), Hp(0.6, 2.45), Hp(-0.3, 2.3)], n=8)
                  .difference(helmet.buffer(-0.02)))
    crest_strands = [LineString([Hp(sx, 2.6), Hp(sx * 1.08 - 0.05, 4.4)]) for sx in (0.05, 0.75, 1.45)]
    hel_top = Polygon(list(rim_band.coords) + [Hp(3.5, 6), Hp(-2.5, 6)]).buffer(0)

    # ---------------- the breastplate of righteousness and the belt of truth ----------------
    breast = clean(smooth([(24.2, 16.35), (25.9, 16.5), (26.85, 17.1), (27.4, 18.25), (27.45, 19.65), (27.55, 21.2),
                           (27.4, 23.2), (25.4, 24.0), (23.9, 23.6), (23.45, 22.2), (23.2, 20.5), (23.4, 19.0),
                           (23.9, 17.8)], n=8).difference(helmet))
    neckline = LineString(catmull([(24.0, 17.75), (25.2, 18.15), (26.5, 17.85), (27.2, 17.95)], n=8))
    belt = clean(W(Polygon([(12.3, -wb(12.3) - 0.28), (13.1, -wb(13.1) - 0.28), (13.1, wf(13.1) + 0.3),
                            (12.3, wf(12.3) + 0.3)])))

    # ---------------- assemble: layers from the back to the front ----------------
    # the scale panes left visible between the pieces of armour (slivers folded into their neighbours)
    covers = unary_union([far, near, belt, breast, helmet, crest, shield, blade, guard, pommel, paw] + shield_claws)
    vis_panes = merge_small([q for p_ in G["panes"] for q in polys(clean(p_.difference(covers)))],
                            min_area=0.7, min_inr=0.3)
    layers = [(body, pane_edges(vis_panes, body) + [G["skin_line"]]),
              (far, []), (near, []), (belt, []), (breast, []),
              (helmet, [rim_band, cheek]), (crest, crest_strands),
              (shield, [shield_in.exterior, boss.exterior, cross.exterior.difference(boss)])]
    layers += [(c, []) for c in shield_claws]
    layers += [(blade, []), (paw, []), (guard, []), (pommel, [])]
    sil = clean(unary_union([g for g, _ in layers]).buffer(0.05).buffer(-0.05))
    leads = []
    for i, (g, inner) in enumerate(layers):            # each piece's outline, where nothing lies on top of it
        up = unary_union([h for h, _ in layers[i + 1:]]) if i + 1 < len(layers) else None
        vis = g if up is None else g.difference(up)
        leads += flat(g.boundary if up is None else g.boundary.difference(up.buffer(-0.005)))
        leads += [l.intersection(vis.buffer(0.01)) for l in inner]
    leads += fill_specks(sil, leads, k=1.02)

    over = unary_union([shield, blade, guard, pommel, paw, helmet, crest, breast, belt])
    scale_set = G["scaled"].difference(over)
    marks = list(zip(G["panes"], G["marks"]))

    def role_of(pt, pane):
        if crest.buffer(0.03).contains(pt):
            return "red"
        if helmet.buffer(0.03).contains(pt):
            return "gold" if hel_top.contains(pt) else "clear"
        if shield.contains(pt):
            if boss.contains(pt):
                return "clear"
            if cross.buffer(0.03).contains(pt):
                return "gold"
            return "red" if shield_in.contains(pt) else "clear"
        if blade.buffer(0.03).contains(pt) and not paw.contains(pt) and not guard.contains(pt):
            return "clear"
        if (guard.buffer(0.03).contains(pt) or pommel.buffer(0.03).contains(pt)) and not paw.contains(pt):
            return "dark"
        if paw.contains(pt):
            return "bareskin"
        if belt.buffer(0.03).contains(pt) or breast.buffer(0.03).contains(pt):
            return "gold"
        if scale_set.buffer(0.03).contains(pt):
            return "scale"
        if far.contains(pt) and not body.contains(pt):
            return "leg_far"
        return "bareskin"

    def scale_tex(pane, ctx):
        """Each scale: a painted line just inside its rounded free edge."""
        pt = pane.representative_point()
        for p, m in marks:
            if p.contains(pt):
                reg = pane.buffer(-0.12)
                return [g for l in m for g in flat(l.intersection(reg)) if g.length > 0.4]
        return []

    # ---------------- the scene: a Roman arch behind her, a paved road, light from the hole ----------------
    def scenery(ctx, fr):
        T = ctx.T
        regs = []
        big = 60
        # a triumphal arch: the piers, the attic and the cornice (running on behind the hole's collar),
        # a ring of voussoirs with a keystone, the archway, and a column at each outer face
        regs.append({"poly": T(box(PX0, TOP, PX1, GY)), "role": "ashlar"})
        regs.append({"poly": T(box(PX0 + 0.5, 11.6, 15.5, TOP - 0.55)), "role": "attic"})
        regs.append({"poly": T(box(PX0 - 0.35, TOP - 0.6, 15.5, TOP + 0.35)), "role": "cornice"})
        vous = Point(AX, ASP).buffer(VR, 96).difference(Point(AX, ASP).buffer(AR, 96)).intersection(box(0, 0, 40, ASP))
        regs.append({"poly": T(vous), "role": "voussoir",
                     "leads": [T(LineString([(AX + (AR - 0.3) * np.cos(a), ASP - (AR - 0.3) * np.sin(a)),
                                             (AX + (VR + 0.5) * np.cos(a), ASP - (VR + 0.5) * np.sin(a))]))
                               for a in np.radians([24, 52, 128, 156])]})
        key = Polygon([(AX - 0.55, ASP - AR + 0.05), (AX + 0.55, ASP - AR + 0.05), (AX + 0.75, ASP - VR - 0.25),
                       (AX - 0.75, ASP - VR - 0.25)])
        regs.append({"poly": T(key), "role": "keystone"})
        opening = unary_union([Point(AX, ASP).buffer(AR, 96).intersection(box(0, 0, 40, ASP)),
                               box(AX - AR, ASP, AX + AR, GY)])
        regs.append({"poly": T(opening), "role": "through"})
        for x0, x1 in ((PX0 - 0.3, PX0 + 1.15), (PX1 - 1.15, PX1 + 0.3)):
            regs.append({"poly": T(box(x0, ASP - 2.3, x1, GY - 1.0)), "role": "column"})
            regs.append({"poly": T(box(x0 - 0.25, ASP - 3.25, x1 + 0.25, ASP - 2.3)), "role": "capital"})
            regs.append({"poly": T(box(x0 - 0.25, GY - 1.0, x1 + 0.25, GY)), "role": "capital"})
        # the road: big paving stones, level; small pockets of sky between her feet and tail join it
        joints = [LineString([(x, GY), (x + 0.35, GY + 1.55), (x + 0.1, big)]) for x in (5.0, 10.6, 16.4, 27.6)]
        joints += [LineString([(-big, GY + 1.55), (big, GY + 1.55)])]
        road = T(box(-big, GY, big, big))
        for pk in polys(fr["avail"].difference(road)):
            if pk.bounds[3] > T(Point(0, GY - 0.3)).y and (pk.area < 3.0 or pk.buffer(-0.45).is_empty):
                road = road.union(pk.buffer(0.01))
        regs.append({"poly": road, "role": "road", "leads": [T(j) for j in joints]})
        for r in regs:
            r["poly"] = shapely.set_precision(shapely.set_precision(r["poly"].buffer(0), 0.002), 0)
        # the sky: wedges of light from the hole, under everything else; a bright shaft falls on her face
        hc = np.array(fr["hole_c"])
        taken = unary_union([r["poly"] for r in regs])
        face = np.degrees(np.arctan2(*(np.array(ctx.Tp([Hp(3.0, 0.3)])[0]) - hc)[::-1]))
        edges = [face - 13, face + 15, 64, 92, 120, 150, 360 + face - 13]
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            a_ = np.radians(np.linspace(lo, hi, 24))
            w_ = Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a_])
            role = "sunbeam" if lo <= face <= hi else ("sky_glow" if i % 2 else "sky_plain")
            regs.insert(0, {"poly": shapely.set_precision(shapely.set_precision(w_.difference(taken).buffer(0), 0.002), 0),
                            "role": role})
        return regs

    # ---------------- textures (mm) ----------------
    def sunbeam(pane, ctx):
        """The light falling on her face: fine streaks straight out of the hole."""
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        out = []
        for a_ in np.linspace(0, 2 * np.pi, 170, endpoint=False):
            out += flat(LineString([hc, hc + np.array([np.cos(a_), np.sin(a_)]) * 40]).intersection(reg))
        return [l for l in out if l.length > 0.2]

    def sky_glow(pane, ctx):
        """Glow rings round the hole."""
        reg = pane.buffer(-0.1)
        hc = Point(*ctx.hole_c)
        return [l for r_ in np.arange(7.4, 30, 0.45) for l in flat(hc.buffer(r_, 240).exterior.intersection(reg))
                if l.length > 0.2]

    def ashlar(pane, ctx):
        """Squared stone: courses of blocks with staggered joints."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(GY - 1.0, y0 - 1, -1.0)):
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
            for x in np.arange(PX0 + (0.9 if j % 2 else 0.0), x1 + 1, 1.8):
                out += flat(LineString([(x, y), (x, y - 1.0)]).intersection(reg))
        return [l for l in out if l.length > 0.2]

    def column(pane, ctx):
        """Fluting: two grooves down the shaft."""
        x0, y0, x1, y1 = pane.bounds
        reg = pane.buffer(-0.08)
        out = []
        for f in (0.36, 0.64):
            x = x0 + (x1 - x0) * f
            out += flat(LineString([(x, y0), (x, y1)]).intersection(reg))
        return out

    def road(pane, ctx):
        """Paving stones: a sparse stipple."""
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(x0 * 10) + 3)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.6)):
            for x in np.arange(x0 + 0.3 + (0.35 if j % 2 else 0), x1, 0.7):
                q = Point(x + rng.uniform(-0.15, 0.15), y + rng.uniform(-0.12, 0.12))
                if reg.contains(q):
                    out.append(LineString(q.buffer(0.06, 6).exterior.coords))
        return out

    details = [LineString([Hp(5.45, -0.12), Hp(4.6, -0.27), Hp(3.6, -0.3)]),                 # mouth
               LineString(catmull([Hp(1.65, 0.62), Hp(2.05, 0.7), Hp(2.45, 0.6)], n=6)),     # shy, heavy lid
               neckline.intersection(breast.buffer(-0.25))] + nails(25.5) + nails(21.5)

    blank = lambda p, c: []   # noqa: E731
    return Subject(
        name="panoplia-pangolin",
        parts=[sil],
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=[(Hp(2.05, 0.32), 0.26), (Hp(5.3, 0.16), 0.09)],                               # eye, nostril
        scenery=scenery,
        sky_rays=0,
        textures={"scale": scale_tex, "bareskin": skin_tex, "leg_far": lambda p, c: hatch(p.buffer(-0.1), 0.36, 60),
                  "sunbeam": sunbeam, "sky_glow": sky_glow, "sky_plain": lambda p, c: hatch(p.buffer(-0.1), 0.45, 0),
                  "ashlar": ashlar, "attic": lambda p, c: hatch(p.buffer(-0.12), 0.42, 90),
                  "through": lambda p, c: hatch(p.buffer(-0.12), 0.45, 0), "road": road, "column": column,
                  "cornice": blank, "voussoir": blank, "keystone": blank, "capital": blank},
    )
