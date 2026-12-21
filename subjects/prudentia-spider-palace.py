"""Prudentia the Spider - in kings' palaces (reverse of prudentia-spider).

"The spider taketh hold with her hands, and is in kings' palaces" (Proverbs 30:28). In her
old age Prudentia retired to the palace of Solomon, spun the finest web in Jerusalem in a
corner of the throne room, behind the ivory throne, and the king was wise enough to leave it.

Daylight, gold and ivory. The hole is the round window of the throne room; a beam of sunlight
pours from it over Prudentia. On the right stands Solomon's ivory throne overlaid with gold
(1 Kings 10:18-20): a round-topped back, a lion's head on each arm, the king's crown resting on
a red cushion, a stepped dais. On the left Prudentia (the front's spider: same face, halo and
cross) hangs on her own thread, climbing it hand over hand ("the spider taketh hold with her
hands"), below her cobweb in the corner between the border and the window. A marble column on
the right, a checkered marble floor in perspective.

Design units are mm on the medallion. Her thread reaches the collar and the corner of the dais's
bottom step reaches the ring; the builder settles at scale ~1.04 (printed by the build): all
scenery is placed through ctx.T, so it follows.
"""
import os
import sys

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _prudentia_spider_common import HANDS, halves, make_spider  # noqa: E402

from medallion_lib import Subject, catmull, flat, tex_dots, tex_hatch  # noqa: E402

C0 = np.array([17.5, 17.5])
HOLE = np.array([17.5, 8.6])
COLLAR_FIT = 7.69                              # how close a subject part may come to the hole centre
RIM = 14.66
S = 0.86
H = np.array([10.9, 19.3])                     # Prudentia's head-and-thorax
Y_W = 26.3                                     # foot of the back wall (back edge of the floor)
TX, TY, TS = 23.9, 21.0, 1.1                  # the throne: centre line, top of the seat, scale
COL_R = (29.6, 32.4)                           # the column on the right (x range)
WEB_AT = 203.0                                 # where on the border her cobweb is anchored (deg)


def snap(g):
    return shapely.set_precision(g.buffer(0), 0.002)


def smooth(pts, n=12):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def lion_face(c, r):
    """A heraldic lion's face, front on: a scalloped mane round a round face."""
    c = np.asarray(c, float)
    th = np.linspace(0, 2 * np.pi, 361)[:-1]
    rr = r * (0.9 + 0.1 * np.abs(np.cos(4 * (th + np.pi / 2))))
    mane = Polygon(np.c_[c[0] + rr * np.cos(th), c[1] + rr * np.sin(th)]).buffer(0)
    face = smooth([tuple(c + r * np.array(p)) for p in
                   [(0, -0.52), (0.38, -0.44), (0.55, -0.15), (0.5, 0.25), (0.28, 0.52), (0, 0.6), (-0.28, 0.52),
                    (-0.5, 0.25), (-0.55, -0.15), (-0.38, -0.44)]], n=6)
    eyes = [(tuple(c + r * np.array((-0.22, -0.1))), 0.075 * r + 0.03),
            (tuple(c + r * np.array((0.22, -0.1))), 0.075 * r + 0.03)]
    nose = LineString([tuple(c + r * np.array(p)) for p in [(-0.13, 0.12), (0.13, 0.12), (0, 0.27), (-0.13, 0.12)]])
    mouth = LineString(catmull([tuple(c + r * np.array(p)) for p in [(-0.22, 0.42), (0, 0.32), (0.22, 0.42)]], n=5))
    return mane, face, eyes, [nose, mouth, LineString([tuple(c + r * np.array((0, 0.27))), tuple(c + r * np.array((0, 0.33)))])]


def merge_thin(regs, avail, min_w=0.9):
    """Work out what of each scenery region shows (later regions paint over earlier ones), then fold
    every visible piece thinner than min_w (mm) into the neighbour it shares the longest edge with,
    so no sliver is left (as merge_slivers in archimedes-fox). Returns disjoint regions."""
    from medallion_lib import polys
    vis = []
    for i, r in enumerate(regs):
        v = r["poly"].intersection(avail)
        for r2 in regs[i + 1:]:
            v = v.difference(r2["poly"])
        for c in polys(snap(v)):
            if c.area > 0.003:
                vis.append([c, r["role"], r.get("leads", [])])
    changed = True
    while changed:
        changed = False
        for i, (p, role, _) in enumerate(vis):
            if not p.buffer(-min_w / 2).is_empty:
                continue
            shared = [(p.buffer(0.08).intersection(q).area, j) for j, (q, _, _) in enumerate(vis) if j != i]
            if not shared:
                continue
            a, j = max(shared)
            if a <= 1e-4:
                continue
            vis[j][0] = snap(unary_union([vis[j][0], p.buffer(0.01)]))
            del vis[i]
            changed = True
            break
    return [{"poly": p, "role": role, "leads": leads} for p, role, leads in vis]


def build(style):
    sp = make_spider(H, S, pose="hang")
    rim = Point(*C0).buffer(RIM, 256)
    hands = [np.asarray(sp["P"](h)) for h in HANDS]
    hx = hands[0][0]
    top_y = HOLE[1] + np.sqrt(COLLAR_FIT ** 2 - (hx - HOLE[0]) ** 2)     # where her line meets the window frame
    TOPP = np.array([hx, top_y])
    # her thread: from the edge of her web, at the window frame, down through both hands
    thread = LineString([(hx, top_y + 0.25), (hx, hands[1][1])]).buffer(0.17)

    # ------------------------------------------------------------------ the throne (right)
    def tp(x, y):
        return (TX + TS * x, TY + TS * y)

    def tg(g):
        return affinity.affine_transform(g, [TS, 0, 0, TS, TX, TY])

    # the bottom step's lower right corner just touches the ring (that pins the placement)
    yb = TY + TS * 5.0
    STEP_W = (C0[0] + np.sqrt(RIM ** 2 - (yb - C0[1]) ** 2) - TX) / TS
    BR = 2.05                                                  # half-width of the back / radius of its top
    back = tg(unary_union([Point(0, -3.9).buffer(BR, 96).intersection(box(-9, -9, 9, -3.9)),
                           box(-BR, -3.9, BR, 0.0)]))
    sun = tg(Point(0, -4.25).buffer(0.85, 64))                # "the top of the throne was round behind"
    arms = tg(unary_union([box(-3.35, -1.55, -BR + 0.01, 1.05), box(BR - 0.01, -1.55, 3.35, 1.05)]))
    seat = tg(box(-3.9, 0.0, 3.9, 1.05))
    base = tg(box(-3.6, 1.05, 3.6, 1.95))
    steps = [tg(box(-4.0, 1.95, 4.0, 2.95)), tg(box(-4.4, 2.95, 4.4, 3.95)), tg(box(-STEP_W, 3.95, STEP_W, 5.0))]
    dais = unary_union(steps).intersection(rim)
    cushion = tg(smooth([(-2.35, 0.05), (-2.5, -0.65), (-2.0, -1.05), (0, -1.12), (2.0, -1.05), (2.5, -0.65),
                         (2.35, 0.05), (0, 0.15)], n=8))
    crown = tg(Polygon([(-1.15, -1.0), (-1.15, -1.75), (-1.35, -2.6), (-0.6, -2.05), (0, -2.85), (0.6, -2.05),
                        (1.35, -2.6), (1.15, -1.75), (1.15, -1.0)]).buffer(0.1).buffer(-0.1))
    crown_band = LineString([tp(-1.8, -1.8), tp(1.8, -1.8)]).intersection(crown)
    pearls = [(tp(-1.35, -2.72), 0.22 * TS), (tp(0, -2.98), 0.24 * TS), (tp(1.35, -2.72), 0.22 * TS)]
    tassels = [(tp(-2.35, 0.05), 0.16 * TS), (tp(2.35, 0.05), 0.16 * TS)]
    # two lions on the arms of the throne ("two lions stood beside the stays", 1 Kings 10:19)
    lions = [lion_face(tp(sx * 3.1, -2.25), 1.16 * TS) for sx in (-1, 1)]
    lion_sil = unary_union([L[0] for L in lions])
    throne = unary_union([back, arms, seat, base, dais, cushion, crown, lion_sil])
    parts = [snap(throne), snap(thread)] + [snap(p) for p in sp["parts"]]

    fronts = unary_union([cushion, crown, lion_sil]).buffer(0.01)
    leads = list(sp["leads"])
    leads += [l.difference(fronts) for l in flat(back.exterior)]
    leads += [LineString([tp(-6, y), tp(6, y)]).difference(fronts) for y in (0.0, 1.05, 1.95, 2.95, 3.95)]
    leads += halves(cushion.exterior.coords)
    leads += flat(crown.exterior.difference(cushion.buffer(-0.01))) + [crown_band]
    for mane, face, _, _ in lions:
        leads += halves(mane.exterior.coords)
    eyes_disc = unary_union(sp["eye_discs"])

    def role_of(pt, pane):
        if sp["cross"].contains(pt) or eyes_disc.contains(pt):
            return "clear"
        if sp["ceph"].buffer(0.02).contains(pt):
            return "ceph"
        if sp["abdomen"].buffer(0.02).contains(pt):
            return "abdomen"
        for mane, face, _, _ in lions:
            if mane.contains(pt):
                return "mane"
        if crown.buffer(0.02).contains(pt):
            return "gold"
        if cushion.contains(pt):
            return "cushion"
        if back.buffer(0.02).contains(pt) and pt.y < tp(0, 0)[1]:
            return "throne_back"
        if arms.buffer(0.02).contains(pt) and pt.y < tp(0, 0)[1]:
            return "ivory"
        if seat.buffer(0.02).contains(pt):
            return "ivory"
        return "step"

    # ------------------------------------------------------------------ the room (scenery, mm)
    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []
        # sunlight from the round window: broad beams across the back wall
        edges = [-150, 90, 210]
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]))
                                 for t in np.linspace(a0, a1, 12)]
            regs.append({"poly": Polygon(pts), "role": "wall" if i % 2 == 0 else "sun"})
        # the floor: checkered marble in perspective
        V = np.array([17.5, 12.0])
        rows = [Y_W, 28.45, 40]
        xs = np.arange(-28.2, 66, 3.2)

        def at(x, y):
            t = (y - V[1]) / (Y_W - V[1])
            return (V[0] + (x - V[0]) * t, y)

        for j in range(len(rows) - 1):
            for i in range(len(xs) - 1):
                tile = Polygon([at(xs[i], rows[j]), at(xs[i + 1], rows[j]), at(xs[i + 1], rows[j + 1]),
                                at(xs[i], rows[j + 1])])
                regs.append({"poly": T(tile), "role": "tile_dark" if (i + j) % 2 else "tile_light"})
        # columns
        regs.append({"poly": T(box(COL_R[0], 11.0, COL_R[1], Y_W - 1.3)), "role": "column"})
        regs.append({"poly": T(box(COL_R[0] - 0.5, 9.6, COL_R[1] + 0.5, 11.0)), "role": "capital"})
        regs.append({"poly": T(box(COL_R[0] - 0.55, Y_W - 1.3, COL_R[1] + 0.55, Y_W)), "role": "capital"})
        # the cobweb: threads fanning out of a point on the border (the corner of the room); the border
        # is its top thread, its lowest spoke runs to the window frame where her line hangs from it
        c0, R = np.asarray(fr["c0"]), fr["ring_r"]
        Kmm = c0 + R * np.array([np.cos(np.radians(WEB_AT)), np.sin(np.radians(WEB_AT))])
        Tt = ctx.Tp(TOPP)
        a_end = np.degrees(np.arctan2(Tt[1] - Kmm[1], Tt[0] - Kmm[0]))
        angs = [a_end - 64, a_end - 42, a_end - 21, a_end]
        dirs = [np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) for a in angs]
        # the inner spokes start at the first cross thread (no slivers round the anchor point)
        spokes = [LineString([Kmm + d * 2.45, Kmm + d * 14]) for d in dirs[1:-1]] + \
            [LineString([Kmm, Kmm + dirs[-1] * 14])]
        arcs = []
        for r in (2.5, 4.2, 5.9):
            t = np.radians(WEB_AT) + 2 * np.arcsin(r / (2 * R))           # where this thread meets the border
            pts = [c0 + (R + 0.1) * np.array([np.cos(t), np.sin(t)])] + [Kmm + r * d for d in dirs[1:]]
            line = []
            for p0, p1 in zip(pts[:-1], pts[1:]):
                mid = (p0 + p1) / 2
                seg = catmull([tuple(p0), tuple(mid + (Kmm - mid) * 0.14), tuple(p1)], n=8)
                line += [tuple(q) for q in (seg if not line else seg[1:])]
            arcs.append(LineString(line))
        fan = Polygon([tuple(Kmm)] + [tuple(Kmm + 14 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                      for a in np.linspace(a_end - 90, a_end, 16)]).buffer(0)
        regs.append({"poly": fan, "role": "web", "leads": spokes + arcs})
        return merge_thin(regs, fr["avail"])

    # ------------------------------------------------------------------ textures (mm)
    def hatch(reg, pitch, angle):
        return tex_hatch(reg, pitch, angle) if not reg.is_empty else []

    def t_sun(pane, ctx):
        """Sunlight: fine streaks straight out from the window."""
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        out = []
        for a in np.linspace(0, 2 * np.pi, 160, endpoint=False):
            d = np.array([np.cos(a), np.sin(a)])
            out.append(LineString([hc, hc + d * 40]).intersection(reg))
        return out

    def t_sun_disc(pane, ctx):
        """The round sun at the top of the throne's back: rays from its centre."""
        c = np.array(pane.centroid.coords[0])
        reg = pane.buffer(-0.12)
        return [LineString([c, c + 2 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.arange(0, 2 * np.pi, np.radians(30))] + [Point(*c).buffer(0.16, 12).exterior]

    def t_back(pane, ctx):
        """Ivory inlaid with gold: dots, kept clear of the crown."""
        keep = pane.difference(ctx.T(crown).buffer(0.3)).difference(
            unary_union([Point(*ctx.Tp(c)).buffer(r + 0.25) for c, r in pearls]))
        return tex_dots(keep, 0.55, 0.075, inset=0.2) if not keep.is_empty else []

    def t_column(pane, ctx):
        x0, y0, x1, y1 = pane.bounds
        reg = pane.buffer(-0.12)
        return [LineString([(x, y0 - 1), (x, y1 + 1)]).intersection(reg) for x in np.arange(x0 + 0.5, x1, 0.55)]

    def t_mane(pane, ctx):
        """The lion's head in one piece of glass: a painted face ring, the mane as strands round it."""
        L = min(lions, key=lambda L: ctx.T(L[0]).distance(pane.representative_point()))
        face = ctx.T(L[1])
        c = np.array(face.centroid.coords[0])
        reg = pane.buffer(-0.1).difference(face.buffer(0.12))
        return [LineString(face.exterior.coords)]

    return Subject(
        name="prudentia-spider-palace",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=sp["eyes"] + pearls + tassels + [e for L in lions for e in L[2]],
        details=sp["details"] + [d for L in lions for d in L[3]],
        halo=(sp["P"]((0.0, -0.35)), 3.4),
        scenery=scenery,
        sky_rays=0,
        textures={"wall": lambda p, c: hatch(p, 0.45, 0), "sun": t_sun, "column": t_column,
                  "capital": lambda p, c: tex_dots(p, 0.5, 0.07), "web": lambda p, c: [],
                  "ceph": lambda p, c: [], "abdomen": lambda p, c: tex_dots(p, 0.5, 0.08),
                  "cushion": lambda p, c: hatch(p, 0.36, 90), "mane": t_mane,
                  "lion": lambda p, c: tex_dots(p, 0.45, 0.07),
                  "tile_dark": lambda p, c: hatch(p, 0.36, 45) + hatch(p, 0.36, -45),
                  "tile_light": lambda p, c: [], "ivory": lambda p, c: [], "throne_back": t_back,
                  "gold": lambda p, c: tex_dots(p, 0.42, 0.07, inset=0.14), "sun_disc": t_sun_disc,
                  "ivory_gold": lambda p, c: tex_dots(p, 0.5, 0.07), "step": lambda p, c: tex_dots(p, 0.5, 0.07)},
    )
