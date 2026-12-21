"""Bartholomew the Giraffe - Noah's Ark.

Bartholomew, the tallest and most anxious passenger, was put on the bottom deck by
a clerical error, so for forty days he kept his head out of the roof hatch - and
was the first to see the dove come back with the olive branch.

The Ark rides in level, wave-crested water across the bottom of the window.
Bartholomew's long, reticulated neck rises from behind the ridge of the deck house
(the hatch is on the far slope), his head lifted into the left shoulder beside the
hole collar, gazing across at the dove, who comes in over the rainbow in the right
shoulder with an olive sprig in its beak. The rainbow (scenery) arches behind the
Ark and passes behind the collar; each band is a heraldic tincture - red (vertical),
gold (dots), green (diagonal), blue (horizontal). Under it, shafts of light fan
down from the hole onto the Ark. The giraffe's patches are the glass panes themselves.

Design units are millimetres on the medallion (the builder lands at ~1.0 mm/unit).
Y points down.
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union, voronoi_diagram

from medallion_lib import Subject, catmull

Y_W = 29.0                      # waterline = flat bottom of the visible hull
RB_C = (17.5, Y_W)              # rainbow centre (on the water, under the Ark)
RB_R = [13.7, 15.05, 16.4, 17.75, 19.1]          # band edges, inner -> outer
RB_ROLES = ["blue", "green", "gold", "red"]
DOVE = {"center": (27.3, 12.9), "scale": 0.34, "rot_deg": -15.0}


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def frame(P, ang_deg):
    """Local frame at P: s along the axis (ang_deg above +x), t to the right of it (down when level)."""
    a = np.radians(ang_deg)
    u = np.array([np.cos(a), -np.sin(a)]); n = np.array([np.sin(a), np.cos(a)])
    P = np.asarray(P, float)
    return lambda pts: [tuple(P + s * u + t * n) for s, t in pts]


def build(style):
    # ================================================================== the Ark
    # the hull keeps ~2 mm clear of the ring all round, so the gap fills with rainbow and water, not slivers.
    # Its stern post is tucked under the deck-house gable; its keel is hidden in the near water.
    stern = catmull([(11.2, Y_W + 1.0), (8.7, 27.6), (7.45, 25.95), (6.95, 24.55), (6.85, 23.6)], n=12)
    sheer = catmull([(6.85, 23.6), (8.6, 25.05), (12.0, 25.5), (17.5, 25.65), (24.0, 25.45),
                     (27.4, 24.85), (29.6, 22.9)], n=16)
    bow = catmull([(29.6, 22.9), (29.0, 24.5), (27.95, 26.2), (26.6, 27.7), (23.8, Y_W + 1.0)], n=12)
    hull = Polygon(np.vstack([stern, sheer[1:], bow[1:]])).buffer(0)
    hull = hull.buffer(-0.3, join_style="round").buffer(0.3, join_style="round")       # soften the stem post
    sheer_line = LineString(sheer)

    # the near band of water is part of the subject: level, with wave crests along its top, running out to
    # the ring at both sides and lapping over the foot of the hull. It carries the Ark and holds the whole
    # design at the right height (the builder rests subjects as low as they go). Deeper water is scenery.
    xs = np.linspace(0, 35, 700)
    crest_top = Y_W - 0.6 * np.abs(np.sin(np.pi * (xs - 0.6) / 2.4)) ** 0.7
    WAVE_DY = 1.7
    crest_low = Y_W + WAVE_DY - 0.4 * np.abs(np.sin(np.pi * (xs - 0.6 + 1.2 * WAVE_DY) / 2.4)) ** 0.7
    near_water = Polygon(list(zip(xs, crest_top)) + list(zip(xs, crest_low))[::-1]).buffer(0)
    # (cut just past the ring's clearance, nudged 0.08 left, so after placement both ends sit tight on the
    # ring's lead and no hair of glass is left between them)
    near_water = near_water.intersection(Point(17.42, 17.5).buffer(14.74, 256))
    hull = hull.difference(near_water)
    # one plank seam following the sheer: two broad strakes sweeping up into the stem
    planks = [LineString(np.asarray(sheer) + [0, 1.45])]

    # deck house: long and low over the stern, gabled at the left end, hipped at the right.
    # Bartholomew's hatch is on the far slope, so his neck rises from behind the ridge.
    WL, WR, EAVE, RIDGE = 6.9, 25.2, 24.0, 22.2
    right_of_stern = Polygon(list(map(tuple, stern)) + [(6.8, 20.0), (40, 20.0), (40, 40), (11.2, 40)]).buffer(0)
    walls = Polygon([(WL, 26.0), (WL, EAVE), (WR, EAVE), (WR, 26.0)]).intersection(right_of_stern)
    roof = Polygon([(WL - 0.4, EAVE + 0.15), (WL, RIDGE), (WR - 1.7, RIDGE), (WR, EAVE + 0.15)])
    windows = [Polygon([(x - 0.5, 24.4), (x + 0.5, 24.4), (x + 0.5, 25.2), (x - 0.5, 25.2)])
               for x in (12.6, 15.9, 19.2, 22.5)]

    # ================================================================== Bartholomew
    # one outline from the hatch, up the neck, over the crown to the muzzle and back down the throat.
    # The neck rises nearly straight out of the hatch; the head is lifted ~38 deg, gazing across at the dove.
    HEAD_ANG = 38
    H = frame((5.2, 14.0), HEAD_ANG)            # origin at the back of the skull, s toward the muzzle
    head = H([(0.0, -0.95), (0.6, -1.2), (1.3, -1.3), (2.1, -1.15), (2.9, -0.88), (3.7, -0.7),
              (4.5, -0.66), (5.1, -0.6), (5.5, -0.42), (5.72, -0.05), (5.65, 0.38), (5.4, 0.62),
              (5.0, 0.7), (4.55, 0.78), (3.8, 0.85), (2.9, 1.05), (2.1, 1.45), (1.5, 1.78),
              (1.0, 1.8), (0.7, 1.6)])
    neck_back = [(8.6, 25.0), (8.0, 22.6), (6.85, 20.4), (5.25, 17.4), (4.55, 14.6)]
    neck_front = [(6.55, 15.7), (7.55, 17.6), (9.2, 20.4), (10.8, 22.6), (11.6, 25.0)]
    giraffe = smooth(neck_back + head + neck_front, n=14)
    giraffe = giraffe.difference(roof).difference(walls)

    # ossicones: thin enough that their outline lead makes them solid, with knobbed tips
    oss = []
    for s0, ang in ((0.95, 118), (1.6, 100)):
        b = np.array(H([(s0, -1.0)])[0]); d = np.array([np.cos(np.radians(ang)), -np.sin(np.radians(ang))])
        tip = b + d * 1.15
        oss.append(unary_union([LineString([b - d * 0.3, tip]).buffer(0.17, 8), Point(*tip).buffer(0.22, 16)]))
    # ear: a leaf sticking out backward from behind the horns
    E = frame(H([(0.35, -0.7)])[0], 156)
    ear = smooth(E([(-0.2, -0.45), (0.5, -0.55), (1.05, -0.42), (1.55, -0.05), (1.05, 0.34), (0.5, 0.46), (-0.2, 0.4)]), n=8)

    # reticulated patches on the neck: two staggered columns of seeds -> irregular polygon patches
    axis = LineString([(9.4, RIDGE + 0.3), (7.25, 18.5), (5.5, 13.8)])
    seeds = []
    for f, off in ((0.04, 0.0), (0.15, -0.62), (0.24, 0.62), (0.33, -0.62), (0.42, 0.6), (0.51, -0.6),
                   (0.6, 0.58), (0.69, -0.55), (0.78, 0.5), (0.95, -0.1)):
        p = np.array(axis.interpolate(f, normalized=True).coords[0])
        q = np.array(axis.interpolate(f + 0.01, normalized=True).coords[0])
        nv = np.array([q[1] - p[1], p[0] - q[0]]) / np.linalg.norm(q - p)
        seeds.append(tuple(p + nv * off))
    vor = voronoi_diagram(MultiPoint(seeds), envelope=Polygon([(0, 8), (14, 8), (14, 24), (0, 24)]))
    jaw_line = LineString(catmull(H([(0.45, -2.0), (0.85, -0.5), (1.05, 0.6), (1.0, 2.4)]), n=10))
    head_zone = Polygon(list(jaw_line.coords) + H([(8, 3), (8, -3)])).buffer(0)
    neck_zone = giraffe.difference(head_zone.buffer(0.05))
    # clip the cells to the neck and merge any small edge cell into its neighbour (no slivers at the outline)
    cells = [c.intersection(neck_zone) for c in vor.geoms]
    cells = [c for c in cells if not c.is_empty and c.area > 1e-4]
    while True:
        small = [c for c in cells if c.area < 0.7]
        if not small:
            break
        c = min(small, key=lambda g: g.area)
        others = [o for o in cells if o is not c]
        nb = max(others, key=lambda o: c.buffer(0.02).intersection(o).area)
        cells = [o for o in others if o is not nb] + [unary_union([nb, c.buffer(0.01)]).buffer(0)]
    patch_leads = [c.boundary.difference(neck_zone.boundary.buffer(0.05)) for c in cells]
    muzzle_line = LineString(catmull(H([(3.75, -1.4), (3.5, 0.0), (3.65, 1.5)]), n=10))

    # ================================================================== the dove with the olive sprig
    # profile, wings raised, flying in from the right toward Bartholomew (local frame faces -x)
    DC, DS, DR = np.array(DOVE["center"]), DOVE["scale"], np.radians(DOVE["rot_deg"])
    cr, sr = np.cos(DR), np.sin(DR)
    dv = lambda pts: np.array([DC + DS * np.array([x * cr - y * sr, x * sr + y * cr]) for x, y in pts])
    dpoly = lambda pts: Polygon(catmull(dv(pts), closed=True)).buffer(0)
    d_body = dpoly([(-4.8, -1.4), (-2.5, -2.4), (0.5, -2.1), (3.5, -1.1), (6.0, 0.1), (3.5, 1.7),
                    (0.5, 2.4), (-2.6, 2.2), (-4.8, 1.0)])
    d_head = Point(*dv([(-5.5, -1.5)])[0]).buffer(2.0 * DS, 48)
    d_beak = Polygon(dv([(-7.0, -2.3), (-9.4, -1.3), (-7.0, -0.5)]))
    d_tail = dpoly([(3.6, -0.7), (9.4, -1.9), (10.6, 0.3), (9.8, 2.7), (3.6, 1.5)])
    d_wing = dpoly([(-2.2, -1.6), (-2.3, -4.0), (-1.4, -7.0), (0.6, -9.8), (3.4, -11.9), (6.6, -12.8),
                    (5.6, -10.6), (5.8, -8.2), (4.9, -5.4), (3.2, -2.4), (1.6, -1.2)])
    d_wing_far = dpoly([(-3.6, -2.0), (-4.4, -5.2), (-4.0, -8.4), (-2.6, -10.2), (-1.0, -6.0), (-0.6, -2.0)])
    dove = unary_union([d_body, d_head, d_beak, d_tail, d_wing, d_wing_far]).buffer(0.1).buffer(-0.1)
    d_cov_line = LineString(catmull(dv([(0.6, -1.0), (1.0, -4.0), (2.6, -7.8), (5.0, -11.2), (7.4, -14.0)]), n=24))
    d_coverts = Polygon(list(d_cov_line.coords) + [tuple(p) for p in dv([(-8, -16), (-8, 0)])]).buffer(0).intersection(d_wing)
    d_wing_root = dv([(1.0, -1.2)])[0]
    d_axis = LineString(dv([(-9.4, -1.3), (10.6, 0.3)]))
    d_neck = LineString(catmull(dv([(-3.6, 1.8), (-3.9, 0.0), (-3.6, -2.2)]), n=10))

    # olive sprig held in the beak, hanging down and forward: a thin bare stem, then leaves angled
    # along it like a spray. Drawn thin, so the outline lead makes the sprig solid black (no tiny panes).
    SPR = 250
    O = frame(dv([(-8.7, -1.1)])[0], SPR)          # stem runs down and forward from the beak
    sprig = [LineString(catmull(O([(0, 0), (1.5, 0.15), (3.0, 0.0)]), n=10)).buffer(0.07, 8)]
    for s0, ang, ln in ((0.5, 38, 1.15), (1.25, -38, 1.15), (2.0, 38, 1.1), (2.9, -8, 1.1)):
        base = np.array(O([(s0, 0)])[0])
        a_ = np.radians(SPR + ang)
        d_ = np.array([np.cos(a_), -np.sin(a_)])
        leaf = affinity.scale(Point(0, 0).buffer(1.0, 24), ln / 2, 0.16, origin=(0, 0))
        leaf = affinity.rotate(leaf, -(SPR + ang), origin=(0, 0))       # y-down: rotate by -angle
        sprig.append(affinity.translate(leaf, *(base + d_ * (ln / 2 + 0.05))))
    sprig = unary_union(sprig)

    parts = [near_water, hull, walls, roof, giraffe, ear] + oss + [dove, sprig]

    leads = [hull.exterior.difference(roof), roof.exterior, ear.exterior.difference(giraffe.buffer(-0.01))] + planks
    leads += [w.exterior for w in windows]
    leads += [giraffe.exterior] + patch_leads + [jaw_line, muzzle_line]
    leads += [d_wing.exterior, d_wing_far.exterior.difference(d_wing.buffer(0.05)), d_tail.exterior, d_cov_line, d_neck]

    win_u = unary_union(windows)

    def role_of(pt, pane):
        if sprig.buffer(0.05).contains(pt) and not dove.contains(pt):
            return "dark"
        if dove.buffer(0.2).contains(pt):
            if d_coverts.contains(pt):
                return "clear"
            if d_wing.contains(pt) or d_wing_far.contains(pt) or d_tail.contains(pt):
                return "dove_quills"
            return "clear"
        if giraffe.contains(pt) or ear.contains(pt):
            return "clear"               # pale hide: the leads between the patches are the reticulation
        if near_water.contains(pt):
            return "sea"
        if win_u.contains(pt):
            return "solid"
        if roof.contains(pt):
            return "feathers"            # shingles
        if walls.contains(pt) and not hull.contains(pt):
            return "red"                 # upright boards
        return "wood"

    # ================================================================== scenery (mm on the medallion)
    def scenery(ctx, fr):
        c0, R, hc = np.array(fr["c0"]), fr["ring_r"], np.array(fr["hole_c"])
        yw = ctx.Tp([(0, Y_W)])[0][1]
        rc = ctx.Tp([RB_C])[0]
        above = Polygon([(-60, -60), (60, -60), (60, yw), (-60, yw)])
        # blue sky in the shoulders
        regs = [{"poly": Point(*c0).buffer(R + 1, 128), "role": "sky_b"}]
        # under the rainbow: light pouring down from the hole onto the Ark, in alternating shafts
        dome = Point(*rc).buffer(RB_R[0] * ctx.k, 256).intersection(above)
        step = 8.4
        fan = []
        for i in range(-2, 3):
            a0, a1 = np.radians(90 + (i - 0.5) * step), np.radians(90 + (i + 0.5) * step)
            wedge = Polygon([tuple(hc), tuple(hc + 40 * np.array([np.cos(a0), np.sin(a0)])),
                             tuple(hc + 40 * np.array([np.cos(a1), np.sin(a1)]))])
            fan.append(wedge)
            regs.append({"poly": wedge.intersection(dome), "role": "beam_light" if i % 2 == 0 else "radial_hole"})
        regs.insert(1, {"poly": dome.difference(unary_union(fan)), "role": "beam_light"})
        # the rainbow: concentric bands rising behind the Ark
        for r0, r1, role in zip(RB_R[:-1], RB_R[1:], RB_ROLES):
            band = Point(*rc).buffer(r1 * ctx.k, 256).difference(Point(*rc).buffer(r0 * ctx.k, 256)).intersection(above)
            regs.append({"poly": band, "role": role})
        # deeper water below the near (subject) band of water
        regs.append({"poly": Polygon([(-60, yw + 0.9), (60, yw + 0.9), (60, 60), (-60, 60)]), "role": "sea"})
        return regs

    # ================================================================== textures (mm)
    def sea(pane, ctx):
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds; out = []
        for j, y in enumerate(np.arange(y0 + 0.25, y1, 0.42)):
            x = x0 - (0.7 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 1.1, y)]).intersection(reg))
                x += 1.5
        return out

    def wood(pane, ctx):
        """Grain lines that follow the sheer."""
        reg = pane.buffer(-0.09)
        sh = np.asarray(ctx.T(sheer_line).coords)
        return [LineString(sh + [0, d]).intersection(reg) for d in np.arange(0.2, 7.0, 0.42)]

    def beam_light(pane, ctx):
        """Bright shaft: a few fine streaks radiating from the hole."""
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        cx, cy = pane.centroid.coords[0]
        a0 = np.degrees(np.arctan2(cy - hc[1], cx - hc[0]))          # streaks centred on the shaft's axis
        out = []
        for a in np.radians(a0 + np.arange(-40, 40.1, 1.6)):
            out.append(LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        return out

    def solid(pane, ctx):
        """Dark opening: filled solid like a lead."""
        out, g = [], pane.buffer(-0.02)
        while not g.is_empty:
            out += [g.exterior] if g.geom_type == "Polygon" else [p.exterior for p in g.geoms]
            g = g.buffer(-0.045)
        return out

    def dove_quills(pane, ctx):
        reg = pane.buffer(-0.08)
        roots = [dv([(2.6, 0.4)])[0], d_wing_root, dv([(-2.0, -1.0)])[0]]
        src = np.array(ctx.Tp([min(roots, key=lambda q: Point(*q).distance(ctx.Tinv(pane)))])[0])
        far = max(np.hypot(*(np.array(c) - src)) for c in pane.exterior.coords)
        n = int(2 * np.pi * far / 0.38)
        return [LineString([src, src + far * 1.05 * np.array([np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)])]).intersection(reg)
                for i in range(n)]

    return Subject(
        name="bartholomew-giraffe",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[LineString(catmull(H([(4.75, 0.6), (5.15, 0.6), (5.55, 0.48)]), n=6))],      # mouth
        eyes=[(H([(1.9, -0.55)])[0], 0.28), (dv([(-6.0, -2.0)])[0], 0.17)],
        halo=None,
        avoid=[d_axis],
        scenery=scenery,
        sky_rays=0,
        textures={"sea": sea, "wood": wood, "solid": solid, "beam_light": beam_light, "dove_quills": dove_quills},
    )
