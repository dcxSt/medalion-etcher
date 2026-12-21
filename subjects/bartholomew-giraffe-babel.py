"""Bartholomew the Giraffe - the Tower of Babel (reverse of bartholomew-giraffe).

After the flood Bartholomew found work on the plain of Shinar, lifting bricks to the
top of a tower meant to reach heaven. When the Lord confounded the builders' tongues,
Bartholomew - who had never said a word in his life - was the only one unaffected.

The Tower of Babel stands on the level plain under the hole (heaven): a round tower of
five brick courses with a light ramp spiralling up around it (each course's top edge
climbs to the left and curls round the sides, as a helix seen side-on does), rows of
dark arched doorways that narrow toward the edges, the lit side bricked and the far side
in shadow. The spiral is not finished: the last two courses break off in steps on the
right. Bartholomew (the same head, ossicones, ear and reticulated neck as on the front,
mirrored to face left) stands behind a stack of bricks at the tower's foot, his chest
against the tower, and bows his head toward the unbuilt gap with a brick in his teeth.
Two loose bricks lie on the plain; the Euphrates crosses the plain behind. The sunburst
is drawn as wedges from the hole, with edges kept off the head, the brick and the tower.

Design units are millimetres on the medallion. The builder places the design at about
1.03 mm/unit (offset ~(0.14, -1.71) mm): the bottom of the tower and the brick stack rest
on the ring, and the tip of the front ossicone just reaches the collar's clearance, a
point contact like the fox's ear tips on the Syracuse reverse. Y points down.
"""
import numpy as np
from shapely import affinity, set_precision
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union, voronoi_diagram

from medallion_lib import Subject, catmull, polys

Y_G = 29.4              # level ground
Y_HOR = 24.9            # far horizon
RIVER = (26.8, 27.85)   # the Euphrates, crossing the plain behind the tower

# ---- the tower: NB courses on a spiral. Course k runs from boundary k (below) to k + 1 (above).
XC, R0, S = 15.2, 6.7, 0.9      # axis, radius of the bottom course (right side), step in per course
NB, BH = 5, 2.4                 # courses, course height
RS = 0.85                       # the ramp: a light strip along the top of every course
HELIX = 0.7                     # how much the ramp edge steepens toward the sides (helix seen side-on)
BAT = 0.15                      # wall batter
BREAK3 = (15.9, 16.9)           # the last two courses break off in steps here (unfinished)
BREAK4 = (14.6, 15.5)
LOOSE = [((12.6, 30.55), -7.0), ((19.4, 30.75), 9.0)]   # loose bricks on the plain: centre, tilt
STEP = 1.1                      # height of the broken steps
TOP_DY = 0.55                   # the top course is not built to full height

SKY_EDGES = [0, 18, 128, 144, 162, 180, 200, 228, 312, 340]   # sunburst wedge edges (deg, y down)

# ---- Bartholomew
HEAD_P = (24.12, 17.1)           # back of the skull
HEAD_ANG = -16.0                # muzzle direction above the -x axis (negative = bowed)
HEAD_S = 0.95


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def mframe(P, ang_deg, sc=1.0):
    """The front coin's head frame, mirrored to face left: s toward the muzzle, t toward the throat."""
    a = np.radians(ang_deg)
    u = np.array([-np.cos(a), -np.sin(a)]); n = np.array([-np.sin(a), np.cos(a)])
    P = np.asarray(P, float)
    return lambda pts: [tuple(P + sc * (s * u + t * n)) for s, t in pts]


def mdir(ang_deg):
    a = np.radians(ang_deg)
    return np.array([-np.cos(a), -np.sin(a)])


def xl(k):
    """Left edge of course k (half a turn further up the spiral than its right edge, so S/2 further in)."""
    return XC - (R0 - k * S - S / 2)


def xr(k):
    return XC + (R0 - k * S)


def C(k, x):
    """Height of boundary k at x: the top edge of course k-1, climbing to the left round the front."""
    if k == 0:
        return Y_G
    t = np.clip((xr(k) - x) / (xr(k) - xl(k)), 0.0, 1.0)
    e = t + HELIX * np.sin(2 * np.pi * t) / (2 * np.pi)
    return Y_G - k * BH - BH / 2 * e


def path(k, xa, xb, dy=0.0, n=48):
    return [(x, C(k, x) + dy) for x in np.linspace(xa, xb, n)]


def course(k):
    a, b = xl(k), xr(k)
    top = path(k + 1, b - BAT, a + BAT)
    bot = [(a, Y_G), (b, Y_G)] if k == 0 else path(k, a, b)
    return Polygon(bot + top).buffer(0)


def build(style):
    # ================================================================== the tower
    # the upper right of the spiral is not built yet: the top two courses break off in steps
    courses = [course(k) for k in range(NB - 2)]
    for k, (x1, x2), dy in ((NB - 2, BREAK3, 0.0), (NB - 1, BREAK4, TOP_DY)):
        a = xl(k)
        top = path(k + 1, a + BAT, x1, dy=dy)
        top += [(x1, C(k + 1, x1) + dy + STEP)] + path(k + 1, x1, x2, dy=dy + STEP)[1:] + [(x2, C(k, x2) + 0.02)]
        courses.append(Polygon(path(k, a, x2) + top[::-1]).buffer(0))
    right_end = [xr(k) for k in range(NB - 2)] + [BREAK3[1], BREAK4[1]]
    tower = set_precision(unary_union([c.buffer(0.01, join_style="mitre") for c in courses])
                          .buffer(-0.01, join_style="mitre"), 0.002)

    # ================================================================== the stack of bricks
    BRICK_H = 1.4
    stack_rows = [(Y_G - BRICK_H, [19.6, 21.75, 23.9, 26.05]), (Y_G - 2 * BRICK_H, [20.0, 22.7, 25.4])]
    bricks = []
    for y0, xs in stack_rows:
        for xa, xb in zip(xs[:-1], xs[1:]):
            bricks.append(Polygon([(xa, y0), (xb, y0), (xb, y0 + BRICK_H + 0.02), (xa, y0 + BRICK_H + 0.02)]))
    stack = unary_union(bricks)

    # ================================================================== Bartholomew
    H = mframe(HEAD_P, HEAD_ANG, HEAD_S)
    head = H([(0.0, -0.95), (0.6, -1.2), (1.3, -1.3), (2.1, -1.15), (2.9, -0.88), (3.7, -0.7),
              (4.5, -0.66), (5.1, -0.6), (5.5, -0.42), (5.72, -0.05), (5.65, 0.38), (5.4, 0.62),
              (5.0, 0.7), (4.55, 0.78), (3.8, 0.85), (2.9, 1.05), (2.1, 1.45)])
    # the neck leans a little toward the tower and narrows into the head
    neck_back = [(24.75, 27.9), (24.7, 26.0), (24.55, 24.0), (24.5, 22.0), (24.65, 20.0), (24.95, 18.2), (24.95, 17.0)]
    neck_front = [(22.6, 20.2), (22.45, 22.0), (22.3, 23.6), (22.1, 24.75), (21.7, 25.55), (21.0, 26.05), (20.55, 26.55),
                  (20.45, 27.3), (20.6, 27.95)]
    giraffe = smooth(neck_back + head + neck_front, n=14).difference(stack)
    giraffe = max(polys(giraffe), key=lambda g: g.area)

    oss = []
    for s0, rel in ((0.65, 124), (1.4, 96)):
        b = np.array(H([(s0, -1.0)])[0]); d = mdir(HEAD_ANG + rel)
        tip = b + d * 1.4 * HEAD_S
        oss.append(unary_union([LineString([b - d * 0.3 * HEAD_S, tip]).buffer(0.17, 8),
                                Point(*tip).buffer(0.23, 16)]))
    E = mframe(H([(0.1, -0.5)])[0], HEAD_ANG + 160, HEAD_S * 1.15)
    ear = smooth(E([(-0.2, -0.45), (0.5, -0.55), (1.05, -0.42), (1.55, -0.05), (1.05, 0.34), (0.5, 0.46),
                    (-0.2, 0.4)]), n=8)

    # the brick, gripped in his teeth: it sticks out in front of the muzzle, the far end inside the mouth
    BL, BW = 2.65, 1.22
    bc = np.array(H([(5.72 + BL / 2 - 0.9, 0.36)])[0])
    brick = affinity.rotate(Polygon([(-BL / 2, -BW / 2), (BL / 2, -BW / 2), (BL / 2, BW / 2), (-BL / 2, BW / 2)]),
                            HEAD_ANG, origin=(0, 0))
    brick = affinity.translate(brick, *bc)

    # reticulated patches: staggered seeds along the neck -> irregular polygon patches
    axis = LineString([(23.0, 27.3), (23.45, 22.0), (23.8, 18.8)])
    seeds = []
    for f, off in ((0.02, 0.05), (0.16, -0.62), (0.17, 0.62), (0.31, -0.05), (0.45, 0.6), (0.46, -0.6),
                   (0.6, 0.08), (0.74, -0.58), (0.75, 0.58), (0.9, -0.05)):
        p = np.array(axis.interpolate(f, normalized=True).coords[0])
        q = np.array(axis.interpolate(f + 0.01, normalized=True).coords[0])
        nv = np.array([q[1] - p[1], p[0] - q[0]]) / np.linalg.norm(q - p)
        seeds.append(tuple(p + nv * off))
    vor = voronoi_diagram(MultiPoint(seeds), envelope=Polygon([(15, 10), (32, 10), (32, 32), (15, 32)]))
    jaw_line = LineString(catmull(H([(0.0, -1.6), (0.35, -0.6), (1.15, 0.7), (2.0, 1.4), (2.6, 2.4)]), n=10))
    head_zone = Polygon(list(jaw_line.coords) + H([(8, 3), (8, -3)])).buffer(0)
    neck_zone = giraffe.difference(head_zone.buffer(0.05))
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

    head_u = unary_union([giraffe, ear] + oss)
    bart = head_u
    brick_vis = brick.difference(head_u)

    # ================================================================== tower leads
    t_leads = []
    for k in range(1, NB):                           # course edges
        t_leads.append(LineString(path(k, xl(k - 1) - 0.3, xr(k - 1) + 0.3)))
    for k in range(NB - 1):                          # the ramp: lower edge of the light strip
        t_leads.append(LineString(path(k + 1, xl(k) - 0.3, xr(k) + 0.3, dy=RS)))
    shade_x = []
    for k in range(NB):                              # lit / shadow split, course by course
        xs = XC + 0.32 * (R0 - k * S) + 0.15
        if xs > right_end[k] - 1.3:
            shade_x.append(99.0)          # a short broken course stays in the light
            continue
        shade_x.append(xs)
        t_leads.append(LineString([(xs, C(k, xs) + 0.05), (xs, C(k + 1, xs) - 0.05)]))
    front = unary_union([bart, brick, stack])
    t_leads = [l.difference(front) for l in t_leads]

    parts = [tower, stack, giraffe, ear, brick] + oss
    leads = [tower.exterior.difference(front.buffer(-0.01))] + t_leads
    leads += [b.exterior.difference(bart.buffer(-0.01)) for b in bricks]
    leads += [giraffe.exterior, ear.exterior.difference(giraffe.buffer(-0.01)),
              brick.exterior.difference(head_u.buffer(-0.01))]
    leads += patch_leads + [jaw_line]

    # arches: rows of dark doorways round each course, foreshortened toward the sides
    arches = []
    for k in range(NB):
        a_, b_ = xl(k), xr(k)
        xm, rr = (a_ + b_) / 2, (b_ - a_) / 2
        ah, aw = (1.25, 0.85) if k == 0 else (0.95, 0.7)
        ph = 0.0 if k % 2 == 0 else 0.5
        for th in np.radians(np.arange(16 + ph * 17, 165, 34 if k < NB - 1 else 40)):
            w = aw * np.sin(th)
            if w < 0.42:
                continue
            x = xm + rr * np.cos(th)
            if x > right_end[k] - 0.7:
                continue
            ytop = C(k + 1, x) + (RS if k < NB - 1 else 0.0)
            ybot = C(k, x)
            yb0 = 0.5 * (ytop + ybot) + ah / 2 + (0.08 if k == 0 else 0.0)
            rect = Polygon([(x - w / 2, yb0), (x + w / 2, yb0), (x + w / 2, yb0 - ah + w / 2),
                            (x - w / 2, yb0 - ah + w / 2)])
            arch = unary_union([rect, affinity.scale(Point(x, yb0 - ah + w / 2).buffer(w / 2, 24), 1, 1.15,
                                                     origin=(x, yb0 - ah + w / 2))])
            arches.append(arch)

    def course_of(pt):
        for k, c in enumerate(courses):
            if c.buffer(0.03).contains(pt):
                return k
        return None

    def in_ramp(pt, k):
        return k < NB - 1 and pt.y < C(k + 1, pt.x) + RS

    def role_of(pt, pane):
        if brick_vis.buffer(0.02).contains(pt) or stack.buffer(0.02).contains(pt):
            return "brick_red"
        if bart.buffer(0.02).contains(pt):
            return "clear"            # pale hide: the leads between the patches are the reticulation
        k = course_of(pt)
        if k is None:
            return "clear"
        lit = pt.x < shade_x[k]
        if in_ramp(pt, k):
            return "clear" if lit else "ramp_shade"
        return "tower_lit" if lit else "tower_shade"

    # ================================================================== scenery (mm on the medallion)
    def scenery(ctx, fr):
        y = lambda v: ctx.Tp([(0, v)])[0][1]
        band = lambda y0, y1: Polygon([(-60, y(y0)), (60, y(y0)), (60, y(y1)), (-60, y(y1))])
        hc = np.asarray(fr["hole_c"])
        regs = []
        for i, e0 in enumerate(SKY_EDGES):           # the sunburst: wedges from the hole, edges clear of the tower and head
            e1 = SKY_EDGES[(i + 1) % len(SKY_EDGES)] + (360 if i == len(SKY_EDGES) - 1 else 0)
            a0, a1 = np.radians(e0), np.radians(e1)
            regs.append({"poly": Polygon([tuple(hc), tuple(hc + 40 * np.array([np.cos(a0), np.sin(a0)])),
                                          tuple(hc + 40 * np.array([np.cos(a1), np.sin(a1)]))]),
                         "role": "sky_a" if i % 2 else "sky_b"})
        return regs + [
            {"poly": band(Y_HOR, RIVER[0]), "role": "far_plain"},
            {"poly": band(RIVER[0], RIVER[1]), "role": "river"},
            {"poly": band(RIVER[1], 60), "role": "plain"},
        ]

    # ================================================================== textures (mm)
    def arches_in(pane, ctx):
        inner = pane.buffer(-0.1)
        out = [g for g in (ctx.T(a) for a in arches) if inner.contains(g)]
        return out, (pane.difference(unary_union(out).buffer(0.13)) if out else pane)

    def solid(g):
        out = []
        g = g.buffer(-0.03)
        while not g.is_empty:
            out += [LineString(p.exterior.coords) for p in polys(g)]
            g = g.buffer(-0.045)
        return out

    def courses_lines(pane, ctx, pitch):
        """Brick courses that follow the spiral, with stretcher-bond joints spaced round the drum."""
        k = course_of(ctx.Tinv(pane).representative_point())
        if k is None:
            return []
        a_, b_ = xl(k), xr(k)
        xm, rr = (a_ + b_) / 2, (b_ - a_) / 2
        xs = np.linspace(a_ - 0.5, b_ + 0.5, 80)
        ybot = np.array([C(k, x) for x in xs])
        ytop = np.array([C(k + 1, x) + (RS if k < NB - 1 else 0.0) for x in xs])
        n = max(2, int(round(np.median(ybot - ytop) / pitch)))
        out = []
        for j in range(1, n):
            f = j / n
            out.append(LineString(np.c_[xs, ybot + (ytop - ybot) * f]))
        for j in range(n):
            f0, f1 = j / n, (j + 1) / n
            step = 1.15 / rr
            for th in np.arange(0.12 + (step / 2 if j % 2 else 0), np.pi, step):
                x = xm + rr * np.cos(th)
                yy0 = np.interp(x, xs, ybot + (ytop - ybot) * f0)
                yy1 = np.interp(x, xs, ybot + (ytop - ybot) * f1)
                out.append(LineString([(x, yy0), (x, yy1)]))
        return [ctx.T(l) for l in out]

    def tower_lit(pane, ctx):
        arc, rest = arches_in(pane, ctx)
        reg = rest.buffer(-0.09)
        out = [l.intersection(reg) for l in courses_lines(pane, ctx, 0.5)]
        for g in arc:
            out += solid(g)
        return out

    def hatch(reg, pitch, ang=45):
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = reg.bounds
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2]); R = np.hypot(x1 - x0, y1 - y0)
        d = np.array([np.cos(np.radians(ang)), -np.sin(np.radians(ang))]); nv = np.array([-d[1], d[0]])
        return [LineString([c + nv * o - d * R, c + nv * o + d * R]).intersection(reg)
                for o in np.arange(-R, R, pitch)]

    def tower_shade(pane, ctx):
        arc, rest = arches_in(pane, ctx)
        out = hatch(rest.buffer(-0.08), 0.36)
        for g in arc:
            out += solid(g)
        return out

    def brick_red(pane, ctx):
        """Red glass, closely hatched, so a lone brick reads as a red block."""
        return hatch(pane.buffer(-0.08), 0.27, ang=90)

    def ramp_shade(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.5)

    def dashes(pane, pitch_y, dash, gap, inset=0.12, first=0.3):
        reg = pane.buffer(-inset)
        x0, y0, x1, y1 = pane.bounds; out = []
        for j, yy in enumerate(np.arange(y0 + first, y1, pitch_y)):
            xx = x0 - (dash + gap) / 2 * (j % 2)
            while xx < x1:
                out.append(LineString([(xx, yy), (xx + dash, yy)]).intersection(reg))
                xx += dash + gap
        return out

    def plain(pane, ctx):
        loose_mm = unary_union([ctx.T(b) for b in loose]).buffer(0.35)
        return [l.difference(loose_mm) for l in dashes(pane, 0.62, 0.7, 1.1, inset=0.15, first=0.4)]

    def far_plain(pane, ctx):
        return dashes(pane, 0.45, 0.4, 0.8)

    def river(pane, ctx):
        return dashes(pane, 0.34, 1.3, 0.45, inset=0.1, first=0.22)

    # two loose bricks dropped on the plain at the tower's foot (painted, not leaded)
    loose = []
    for (cx, cy), ang in LOOSE:
        loose.append(affinity.rotate(Polygon([(cx - 0.62, cy - 0.3), (cx + 0.62, cy - 0.3), (cx + 0.62, cy + 0.3),
                                              (cx - 0.62, cy + 0.3)]), ang, origin=(cx, cy)))
    loose_paint = []
    for b in loose:
        loose_paint.append(LineString(b.exterior.coords))
        c = np.array(b.exterior.coords[:4])
        for f in (0.36, 0.64):
            loose_paint.append(LineString([c[0] + (c[1] - c[0]) * f + (c[3] - c[0]) * 0.22,
                                           c[0] + (c[1] - c[0]) * f + (c[3] - c[0]) * 0.78]))

    neck_axis = LineString([(23.25, 27.0), (23.85, 18.6)])

    return Subject(
        name="bartholomew-giraffe-babel",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[LineString(catmull(H([(4.3, 0.42), (4.75, 0.36), (5.0, 0.3)]), n=6))] + loose_paint,
        eyes=[(H([(1.9, -0.55)])[0], 0.26)],
        halo=None,
        avoid=[neck_axis],
        scenery=scenery,
        sky_rays=0,
        textures={"tower_lit": tower_lit, "tower_shade": tower_shade, "ramp_shade": ramp_shade, "brick_red": brick_red,
                  "plain": plain, "far_plain": far_plain, "river": river},
    )
