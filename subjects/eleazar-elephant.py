"""Eleazar the Elephant - carrying the Queen of Sheba's gifts to Solomon (1 Kings 10:2).
Front of the pair (reverse: eleazar-elephant-peace).

"And she came to Jerusalem with a very great train, with camels that bare spices, and very much gold,
and precious stones." Eleazar walked at the head of the train, and was so struck by the wisdom of the
king that he stayed on in Jerusalem as a palace elephant for some years.

A golden day. Eleazar (the shared Asian elephant of _eleazar_elephant_common.py: high domed head, big
ear, curling trunk, tusk, round feet), haloed, walks to the left and reaches his trunk, tip curled up in
greeting, toward the gate of Jerusalem: a tower of white stone with an arched gateway between two
columns, gold light inside it, battlements on top. On his back rides the Queen's gift in a gilded
howdah: a box set with two cut jewels, and over its rear an open pavilion on two posts under a jewelled
cornice and a red onion dome, sheltering two spice jars and a casket of gold. A red saddle cloth with a
pearled gold border and a scalloped hem hangs beneath it; gold anklets hung with bells ring his feet.
The low wall of the city runs along the horizon behind him, the road in front is strewn with flowers,
and the sky is a sunburst of gold glass and light from the hole.

The howdah needs height, which only the shoulder beside the hole can give: so the elephant stands right
of centre with the howdah's dome in the right shoulder, and the gate fills the left. The halo sits a
little forward of his head, where the open sky in front of the forehead lets it show as a disc.

Design units are mm on the medallion at about 1:1 (the builder lands at ~0.93); everything in the scene
goes through ctx.T, so it stays registered to him whatever the exact fit. y points down.
"""
import os
import sys

import numpy as np
from shapely import set_precision
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _eleazar_elephant_common import elephant, elephant_role, hatch, place, smooth, tidy  # noqa: E402

from medallion_lib import Subject, catmull, flat  # noqa: E402

S, DX, GY = 0.95, 29.9, 28.35         # elephant scale, x of the rump, ground line (mm)
HALO = ((13.9, 18.4), 5.0)            # forward of his head: it shows in the open sky before his forehead


def clean(g):
    return set_precision(g.buffer(0), 0.002)


def onion(cx, base, half, tip, neck=0.72, n=48):
    """An onion dome standing on y = base: a short neck, swelling to `half`, drawn in to a point at y = tip."""
    h = base - tip
    pts = [(-neck * half, 0.0), (-neck * half * 0.98, 0.10), (-half * 0.97, 0.28), (-half, 0.40),
           (-half * 0.9, 0.56), (-half * 0.62, 0.72), (-half * 0.3, 0.86), (-half * 0.1, 0.95), (0.0, 1.0)]
    left = catmull(pts, n=8)
    right = left[::-1] * [-1, 1]
    c = np.vstack([left, right[1:]])
    return Polygon([(cx + x, base - y * h) for x, y in c]).buffer(0)


def build(style):
    E = place(elephant("greet"), S, DX, GY, mirror=True)        # facing left, toward the gate
    body = E["body"]

    # ---------------- the howdah: a gilded pavilion on his back ----------------
    BX0, BX1 = 23.3, 30.15                 # the box
    BT = 15.45                             # its top rim
    BB = 18.9                              # its foot (it sits down into the cushion)
    hbox = Polygon([(BX0, BT), (BX1, BT), (BX1 - 0.3, BB), (BX0 + 0.3, BB)])
    CX, EAVE = 26.75, 12.85                # the canopy
    P_W = 1.15
    PX0, PX1 = BX0 + 0.3 + P_W, BX1 - 0.3 - P_W            # inner faces of the two posts
    post_l = box(BX0 + 0.3, EAVE, PX0, BT + 0.05)
    post_r = box(PX1, EAVE, BX1 - 0.3, BT + 0.05)
    cornice = box(BX0 + 0.05, EAVE - 1.0, BX1 - 0.05, EAVE + 0.05)
    dome = onion(CX, EAVE - 0.95, 2.45, 9.0)
    finial = smooth([(CX - 0.3, 9.2), (CX - 0.13, 8.5), (CX, 8.0), (CX + 0.13, 8.5), (CX + 0.3, 9.2)], n=6)
    interior = box(PX0, EAVE, PX1, BT + 0.05)                  # the shade inside the pavilion, behind the gifts
    frame = clean(unary_union([hbox, post_l, post_r, cornice, dome, finial, interior]).buffer(0.06).buffer(-0.06))
    # the gifts under the canopy, standing in a row between the posts: a spice jar, a casket of gold, a jar
    def jar(xm, w, h):
        """A round-bellied spice jar with a short neck and a knobbed lid, standing on the rim."""
        return smooth([(xm - 0.32 * w, BT + 0.05), (xm - 0.5 * w, BT - 0.35 * h), (xm - 0.42 * w, BT - 0.62 * h),
                       (xm - 0.2 * w, BT - 0.74 * h), (xm - 0.2 * w, BT - 0.86 * h), (xm, BT - h),
                       (xm + 0.2 * w, BT - 0.86 * h), (xm + 0.2 * w, BT - 0.74 * h), (xm + 0.42 * w, BT - 0.62 * h),
                       (xm + 0.5 * w, BT - 0.35 * h), (xm + 0.32 * w, BT + 0.05)], n=6)
    JW = 1.15
    jar_a = jar(PX0 + JW / 2, JW, 1.5)
    jar_b = jar(PX1 - JW / 2, JW, 1.5)
    cx0, cx1 = PX0 + JW - 0.08, PX1 - JW + 0.08              # the casket fills the space between the jars
    casket = Polygon([(cx0, BT), (cx0, BT - 0.8), (cx1, BT - 0.8), (cx1, BT)])
    casket_lid = smooth([(cx0, BT - 0.75), (cx0 + 0.2, BT - 1.2), (CX, BT - 1.42), (cx1 - 0.2, BT - 1.2),
                         (cx1, BT - 0.75)], n=6)
    above_rim = box(0, 0, 40, BT)
    jar_a, jar_b = jar_a.intersection(above_rim), jar_b.intersection(above_rim)
    casket = clean(unary_union([casket, casket_lid]))
    gift_list = [jar_a, casket, jar_b]
    gifts = clean(unary_union(gift_list).buffer(0.02).buffer(-0.02))
    howdah = clean(unary_union([frame, gifts]))
    LID_Y = BT - 0.78
    # the jewel panes on the side of the box
    gems = [Polygon([(cx_ - 1.05, (BT + 18.0) / 2), (cx_, BT + 0.55), (cx_ + 1.05, (BT + 18.0) / 2), (cx_, 18.0 - 0.45)])
            for cx_ in (BX0 + 1.75, BX1 - 1.75)]

    parts = [E["silhouette"], howdah]

    # ---------------- caparison: a saddle cloth with a pearled border, anklets with bells ----------------
    # the cloth hangs from the back between the neck and the rump; its hem hangs in round scallops
    HEM_Y, NS = 22.35, 8
    xs = np.linspace(18.7, 30.6, NS + 1)
    hem = []
    for a, b_ in zip(xs[:-1], xs[1:]):
        th = np.linspace(np.pi, 0, 12)
        r = (b_ - a) / 2
        hem += [((a + b_) / 2 + r * np.cos(t), HEM_Y + 0.62 * np.sin(t)) for t in th]
    cloth_out = Polygon([(18.45, 15.0), (31.6, 15.0), (31.6, HEM_Y)] + hem[::-1] + [(18.45, HEM_Y)]).buffer(0)
    cloth = clean(cloth_out.intersection(body).difference(E["legs"]["fore_near"].buffer(0.02)))
    # a gold border band along its front edge and hem, set with jewels
    BW = 1.0
    band_in = Polygon([(18.45 + BW, 15.0), (31.6, 15.0), (31.6, HEM_Y - BW + 0.35), (18.45 + BW, HEM_Y - BW + 0.35)]).buffer(0)
    cloth_field = clean(cloth.intersection(band_in))
    cloth_border = clean(cloth.difference(band_in))
    border_mid = LineString([(18.45 + BW / 2, 15.8), (18.45 + BW / 2, HEM_Y - 0.1)])
    scallop_pearls = [((a + b_) / 2, HEM_Y + 0.12) for a, b_ in zip(xs[:-1], xs[1:])]

    # gold anklets with bells on the near legs, just above the feet
    anklets = []
    for k in ("fore_near", "hind_near"):
        band = E["legs"][k].intersection(box(0, GY - S * 2.45, 40, GY - S * 1.4))
        anklets.append(clean(band))

    leads = list(E["leads"])
    leads += [hbox.exterior, post_l.exterior, post_r.exterior, cornice.exterior,
              dome.exterior, interior.exterior] + [g.exterior.intersection(above_rim.buffer(-0.01)) for g in gift_list] + [
              cloth.exterior.difference(hbox.buffer(0.02)), band_in.exterior.intersection(cloth).difference(hbox.buffer(0.02)),
              ] + [g.exterior for g in gems] + [a.exterior for a in anklets]

    def role_of(pt, pane):
        if (howdah.buffer(0.02).contains(pt) and not body.buffer(-0.4).contains(pt)) or hbox.contains(pt):
            if dome.buffer(0.02).contains(pt):
                return "dome"
            if gifts.buffer(0.02).contains(pt):
                if jar_a.contains(pt) or jar_b.contains(pt):
                    return "jar"
                return "gold"
            if cornice.buffer(0.02).contains(pt):
                return "cornice"
            if interior.buffer(0.02).contains(pt):
                return "interior"
            if any(g.buffer(0.02).contains(pt) for g in gems):
                return "gem"
            if hbox.buffer(0.02).contains(pt):
                return "box"
            if post_l.contains(pt) or post_r.contains(pt) or finial.buffer(0.02).contains(pt):
                return "gold"
            return "interior"
        if any(a.buffer(0.02).contains(pt) for a in anklets):
            return "anklet"
        if pt.y > GY - S * 1.45 and E["near"].contains(pt):
            return "clear"                                   # the feet: clear glass, so the toenails read
        if cloth_field.buffer(0.02).contains(pt):
            return "cloth"
        if cloth_border.buffer(0.02).contains(pt):
            return "cloth_border"
        r = elephant_role(E, pt)
        return {"hide": "hide", "head": "hide_lit", "trunk": "trunk", "ear": "ear", "tusk": "clear",
                "leg": "hide", "leg_far": "leg_far"}.get(r, "clear")

    # ---------------- the scene ----------------
    GX1 = 7.7                                       # right edge of the gate tower
    WALL_Y = 24.2                                   # top of the low city wall (above his belly line)

    def scenery(ctx, fr):
        T = ctx.T
        regs = []
        hc = np.array(fr["hole_c"])

        def wedge(lo, hi, role):
            a_ = np.radians(np.linspace(lo, hi, 24))
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a_]
            return {"poly": Polygon(pts), "role": role}
        edges = [-32, 6, 52, 84, 116, 152, 192, 232, 272, 312, 328]
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append(wedge(lo, hi, "glory" if i % 2 == 1 else "gold_sky"))
        # the wall of the city, low along the horizon behind him, from the gate to the far edge
        regs.append({"poly": T(box(-5, WALL_Y, 40, GY)), "role": "wall"})
        # the road, strewn with flowers
        regs.append({"poly": T(box(-5, GY, 40, 40)), "role": "road"})
        # the gate of Jerusalem: a tower of white stone with a columned, arched gateway
        tower = T(box(-5, 10.4, GX1, GY))
        regs.append({"poly": tower, "role": "ashlar"})
        for x0 in (1.95, 4.15, GX1 - 1.1):           # battlements; the first is clipped by the ring itself
            m = T(box(x0, 9.3, x0 + 1.1, 10.45))
            if m.intersection(fr["avail"]).area > 0.6 * m.area:
                regs.append({"poly": m, "role": "ashlar"})
        AXC, AR = 4.95, 1.65                         # the arch: centre x, inner radius
        SPR = 19.0                                   # springing line
        arch = T(unary_union([Point(AXC, SPR).buffer(AR + 1.05, 64).intersection(box(0, 0, 40, SPR)),
                              box(AXC - AR - 1.05, SPR, AXC + AR + 1.05, GY)]))
        door = T(unary_union([Point(AXC, SPR).buffer(AR, 64).intersection(box(0, 0, 40, SPR)),
                              box(AXC - AR, SPR, AXC + AR, GY)]))
        regs.append({"poly": arch, "role": "voussoir",
                     "leads": [T(LineString([(AXC, SPR), (AXC + 4 * np.cos(a), SPR - 4 * np.sin(a))]))
                               for a in np.radians([30, 60, 90, 120, 150])]})
        regs.append({"poly": door, "role": "gateway"})
        cols = [T(box(AXC - AR - 1.0, SPR + 0.9, AXC - AR, GY)), T(box(AXC + AR, SPR + 0.9, AXC + AR + 1.0, GY))]
        caps = [T(box(AXC - AR - 1.25, SPR, AXC - AR + 0.15, SPR + 0.95)), T(box(AXC + AR - 0.15, SPR, AXC + AR + 1.25, SPR + 0.95))]
        for c in cols:
            regs.append({"poly": c, "role": "column"})
        for c in caps:
            regs.append({"poly": c, "role": "capital"})
        regs.append({"poly": T(box(-5, 14.6, GX1, 15.5)), "role": "frieze"})
        return tidy(regs, fr["avail"], hard=("column", "capital", "gateway", "voussoir", "frieze", "ashlar"))

    # ---------------- textures (mm) ----------------
    def glory(pane, ctx):
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        out = []
        for a in np.linspace(0, 2 * np.pi, 160, endpoint=False):
            d = np.array([np.cos(a), np.sin(a)])
            out += flat(LineString([hc, hc + d * 40]).intersection(reg))
        return out

    def dots(reg, pitch=0.55, r=0.08, inset=0.18):
        reg = reg.buffer(-inset)
        out = []
        if reg.is_empty:
            return out
        x0, y0, x1, y1 = reg.bounds
        for j, y in enumerate(np.arange(y0, y1, pitch * 0.866)):
            for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
                if reg.contains(Point(x, y)):
                    out.append(Point(x, y).buffer(r, 8).exterior)
        return out

    def ashlar(pane, ctx):
        """White Jerusalem stone: courses of blocks, joints staggered."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        H = 0.95
        for j, y in enumerate(np.arange(y0 + H, y1, H)):
            out += flat(LineString([(x0, y), (x1, y)]).intersection(reg))
        for j, y in enumerate(np.arange(y0, y1, H)):
            off = 0.0 if j % 2 else 1.05
            for x in np.arange(x0 + off, x1, 2.1):
                out += flat(LineString([(x, y + 0.12), (x, y + H - 0.12)]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def wall_tex(pane, ctx):
        """The low city wall: courses of blocks (a scrap too low for blocks gets plain lines)."""
        x0, y0, x1, y1 = pane.bounds
        if y1 - y0 < 1.2:
            return hatch(pane.buffer(-0.1), 0.4, 0)
        return ashlar(pane, ctx)

    def flower(c, r=0.36):
        out = [Point(*c).buffer(0.09, 8).exterior]
        for i in range(5):
            a = np.radians(-90 + 72 * i)
            out.append(Point(c[0] + r * 0.62 * np.cos(a), c[1] + r * 0.62 * np.sin(a)).buffer(r * 0.42, 10).exterior)
        return out

    def road(pane, ctx):
        """The road to the gate: level dashes, flowers strewn for the procession."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out, holes = [], []
        g = np.random.default_rng(7)
        placed = []
        for j, y in enumerate(np.arange(y0 + 0.75, y1, 1.15)):
            for x in np.arange(x0 + (0.9 if j % 2 else 0.1), x1, 1.8):
                c = (x + g.uniform(-0.3, 0.3), y + g.uniform(-0.2, 0.2))
                if pane.buffer(-0.5).contains(Point(*c)) and all(np.hypot(c[0] - a, c[1] - b) > 1.3 for a, b in placed):
                    placed.append(c)
                    out += flower(c, 0.36)
                    holes.append(Point(*c).buffer(0.58))
        ground = reg.difference(unary_union(holes)) if holes else reg
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.45)):
            x = x0 - (0.7 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 1.2, y)]).intersection(ground))
                x += 1.6
        return [l for l in out if l.length > 0.12]

    def cloth_tex(pane, ctx):
        """The saddle cloth: red glass."""
        return hatch(pane.buffer(-0.1), 0.4, 90)

    def cloth_border_tex(pane, ctx):
        """Gold border: a row of pearls down the front edge, a pearl in each scallop of the hem."""
        reg = pane.buffer(-0.12)
        mid = ctx.T(border_mid)
        out = []
        for d in np.arange(0.3, mid.length, 0.55):
            q = mid.interpolate(d)
            if reg.contains(q.buffer(0.15)):
                out.append(q.buffer(0.14, 10).exterior)
        for c in scallop_pearls:
            q = ctx.T(Point(*c))
            if reg.contains(q.buffer(0.15)):
                out.append(q.buffer(0.15, 10).exterior)
        return out

    def anklet_tex(pane, ctx):
        """A gold anklet hung with a row of little bells."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = reg.bounds
        out = []
        for x in np.arange(x0 + 0.25, x1, 0.55):
            q = Point(x, (y0 + y1) / 2)
            if reg.contains(q.buffer(0.13)):
                out.append(q.buffer(0.13, 10).exterior)
        return out

    def gem_tex(pane, ctx):
        """A cut stone: its table and facets."""
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        c = np.array(reg.centroid.coords[0])
        out = []
        x0, y0, x1, y1 = pane.bounds
        tb = Polygon([(c[0] - (x1 - x0) * 0.2, c[1]), (c[0], c[1] - (y1 - y0) * 0.2), (c[0] + (x1 - x0) * 0.2, c[1]),
                      (c[0], c[1] + (y1 - y0) * 0.2)])
        out.append(tb.exterior)
        for q in [(x0, c[1]), (c[0], y0), (x1, c[1]), (c[0], y1)]:
            pq = np.array(q)
            t_ = np.array(tb.exterior.coords)[np.argmin([np.hypot(*(np.array(v) - pq)) for v in tb.exterior.coords])]
            out += flat(LineString([t_, pq]).intersection(reg))
        return out

    def cornice_tex(pane, ctx):
        """A band of small round jewels."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        ym = (y0 + y1) / 2
        out = []
        for x in np.arange(x0 + 0.45, x1 - 0.2, 0.55):
            q = Point(x, ym)
            if reg.contains(q.buffer(0.14)):
                out.append(q.buffer(0.13, 10).exterior)
        return out

    def box_tex(pane, ctx):
        """The howdah box: gold glass."""
        return dots(pane, 0.5, 0.07, 0.2)

    def hide(pane, ctx):
        """Elephant hide: clear glass, a few shading strokes on the side away from the light."""
        away = pane.difference(translate(pane, -0.55, -0.7))
        return hatch(away.buffer(-0.1), 0.32, -35)

    textures = {
        "glory": glory,
        "gold_sky": lambda p, c: dots(p, 0.55, 0.08),
        "road": road,
        "ashlar": ashlar,
        "voussoir": lambda p, c: [],
        "wall": wall_tex,
        "gateway": lambda p, c: dots(p, 0.5, 0.07),
        "column": lambda p, c: hatch(p.buffer(-0.1), 0.3, 90),
        "capital": lambda p, c: [],
        "frieze": lambda p, c: dots(p, 0.45, 0.07, 0.15),
        "dome": lambda p, c: hatch(p.buffer(-0.1), 0.38, 90),
        "jar": lambda p, c: hatch(p.buffer(-0.1), 0.3, 0),
        "cornice": cornice_tex,
        "box": box_tex,
        "interior": lambda p, c: hatch(p.buffer(-0.08), 0.3, 45) + hatch(p.buffer(-0.08), 0.3, -45),
        "gem": gem_tex,
        "cloth": cloth_tex,
        "cloth_border": cloth_border_tex,
        "anklet": anklet_tex,
        "hide": hide,
        "hide_lit": lambda p, c: [],
        "trunk": lambda p, c: [],
        "ear": lambda p, c: [],
        "leg_far": lambda p, c: hatch(p.buffer(-0.1), 0.34, -45),
    }

    return Subject(
        name="eleazar-elephant",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=E["details"] + [LineString([(cx0 + 0.05, LID_Y), (cx1 - 0.05, LID_Y)]),          # the casket's lid
                                Point(CX, BT - 0.45).buffer(0.17, 10).exterior],                # and its lock
        eyes=[E["eye"]],
        halo=HALO,
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
