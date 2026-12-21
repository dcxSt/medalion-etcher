"""Bartholomew the Giraffe - the Tower of Babel (reverse of bartholomew-giraffe).

After the flood Bartholomew found work on the plain of Shinar, lifting bricks to the
top of a tower meant to reach heaven. When the Lord confounded the builders' tongues,
Bartholomew - who had never said a word in his life - was the only one unaffected.

The Tower of Babel rises from the level plain toward the hole (heaven): five brick
courses spiralling up (each band's top edge climbs to the left, like the ramp of a
spiral ziggurat), rows of dark arched doorways, the lit side bricked and the far side
in shadow. The top course is unfinished. Bartholomew stands on the first terrace,
hidden behind its parapet; his long reticulated neck rises along the tower's right
side, and his head bows over the top to set the next brick, held in his mouth.

Design units are millimetres on the medallion (the builder lands at ~1.0 mm/unit).
Y points down.
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union, voronoi_diagram

from medallion_lib import Subject, catmull, polys

C0 = (17.5, 17.5)
Y_G = 29.4              # level ground: top of the plain of Shinar
Y_HOR = 25.0            # far horizon
RIVER = (26.3, 27.6)    # the Euphrates, crossing the far plain

# ---- the tower: NB brick bands spiralling up; every band edge climbs G mm per mm to the left
NB = 5
Y_TOP = 18.1            # mean height of the top course
BH = (Y_G - Y_TOP) / NB
G = 0.17
X_MID = 18.0
L0, LSTEP, BATTER = 10.0, 1.3, 0.25     # left edge of the bottom band, step in per band, wall batter
R_BASE = 25.7           # right end of the bottom band (the neck root hides behind it)
R_UP = 24.6             # right end of the upper bands (behind the neck)
X_SHADE = 19.9          # lit / shadow split of the bottom band (moves left as the tower narrows)

# ---- Bartholomew's head: the front coin's head, mirrored to face left and bowed over the tower top
HEAD_P = (26.0, 16.6)   # back of the skull
HEAD_ANG = -5.0        # negative = bowed
HEAD_S = 0.92


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def mframe(P, ang_deg, sc=1.0):
    """Mirrored local frame (facing left): s toward the muzzle (ang_deg above -x), t toward the throat."""
    a = np.radians(ang_deg)
    u = np.array([-np.cos(a), -np.sin(a)]); n = np.array([-np.sin(a), np.cos(a)])
    P = np.asarray(P, float)
    return lambda pts: [tuple(P + sc * (s * u + t * n)) for s, t in pts]


def mdir(ang_deg):
    a = np.radians(ang_deg)
    return np.array([-np.cos(a), -np.sin(a)])


def yb(k, x):
    """Height of band boundary k at x (k = 0 is the ground)."""
    if k == 0:
        return Y_G
    return Y_G - k * BH + G * (x - X_MID)


def band_poly(k, top=None):
    L = L0 + k * LSTEP
    R = R_BASE if k == 0 else R_UP
    y_bot = (lambda x: Y_G) if k == 0 else (lambda x: yb(k, x))
    xl_top = L + BATTER
    top = top or [(xl_top, yb(k + 1, xl_top)), (R, yb(k + 1, R))]
    return Polygon([(L, y_bot(L))] + top + [(R, y_bot(R))]).buffer(0)


def build(style):
    # ================================================================== ground and tower

    bands = []
    for k in range(NB):
        if k < NB - 1:
            bands.append(band_poly(k))
        else:
            # the unfinished top course: full height on the left, two courses missing toward the right
            L = L0 + k * LSTEP + BATTER
            x1, x2 = 18.6, 20.2
            d = BH * 0.3
            top = [(L, yb(k + 1, L)), (x1, yb(k + 1, x1)), (x1, yb(k + 1, x1) + d),
                   (x2, yb(k + 1, x2) + d), (x2, yb(k + 1, x2) + 2 * d), (R_UP, yb(k + 1, R_UP) + 2 * d)]
            bands.append(band_poly(k, top))
    tower = unary_union([b.buffer(0.01, join_style="mitre") for b in bands]).buffer(-0.01, join_style="mitre")

    # ================================================================== Bartholomew
    H = mframe(HEAD_P, HEAD_ANG, HEAD_S)
    head = H([(0.0, -0.95), (0.6, -1.2), (1.3, -1.3), (2.1, -1.15), (2.9, -0.88), (3.7, -0.7),
              (4.5, -0.66), (5.1, -0.6), (5.5, -0.42), (5.72, -0.05), (5.65, 0.38), (5.4, 0.62),
              (5.0, 0.7), (4.55, 0.78), (3.8, 0.85), (2.9, 1.05), (2.1, 1.45)])
    neck_back = [(25.3, 28.4), (25.35, 25.5), (25.55, 22.0), (25.95, 19.4), (26.5, 17.7), (26.65, 17.0)]
    neck_front = [(24.35, 18.6), (23.8, 20.6), (23.35, 23.5), (23.05, 26.0), (23.0, 28.4)]
    giraffe = smooth(neck_back + head + neck_front, n=14)

    # ossicones with knobbed tips, and the ear behind them (as on the front of the coin)
    oss = []
    for s0, rel in ((0.95, 80), (1.6, 62)):
        b = np.array(H([(s0, -1.0)])[0]); d = mdir(HEAD_ANG + rel)
        tip = b + d * 1.15 * HEAD_S
        oss.append(unary_union([LineString([b - d * 0.3 * HEAD_S, tip]).buffer(0.17, 8),
                                Point(*tip).buffer(0.21, 16)]))
    E = mframe(H([(0.35, -0.7)])[0], HEAD_ANG + 145, HEAD_S)
    ear = smooth(E([(-0.2, -0.45), (0.5, -0.55), (1.05, -0.42), (1.55, -0.05), (1.05, 0.34), (0.5, 0.46),
                    (-0.2, 0.4)]), n=8)

    # the brick in his mouth, tilted with the head
    BC = np.array(H([(5.15, 1.05)])[0])
    brick = affinity.rotate(Polygon([(-1.0, -0.52), (1.0, -0.52), (1.0, 0.52), (-1.0, 0.52)]),
                            HEAD_ANG, origin=(0, 0))
    brick = affinity.translate(brick, *BC)

    # reticulated patches: staggered seeds along the neck -> irregular polygon patches
    axis = LineString([(24.15, 27.6), (24.45, 22.0), (25.2, 18.4)])
    seeds = []
    for f, off in ((0.02, 0.0), (0.16, -0.6), (0.27, 0.6), (0.39, -0.6), (0.5, 0.58), (0.62, -0.58),
                   (0.74, 0.55), (0.88, -0.4)):
        p = np.array(axis.interpolate(f, normalized=True).coords[0])
        q = np.array(axis.interpolate(f + 0.01, normalized=True).coords[0])
        nv = np.array([q[1] - p[1], p[0] - q[0]]) / np.linalg.norm(q - p)
        seeds.append(tuple(p + nv * off))
    vor = voronoi_diagram(MultiPoint(seeds), envelope=Polygon([(15, 10), (32, 10), (32, 32), (15, 32)]))
    jaw_line = LineString(catmull(H([(0.45, -2.0), (0.85, -0.5), (1.05, 0.6), (1.0, 2.6)]), n=10))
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
    muzzle_line = LineString(catmull(H([(3.75, -1.4), (3.5, 0.0), (3.65, 1.5)]), n=10))

    bart = unary_union([giraffe, ear] + oss)
    front = unary_union([bart, brick])               # everything in front of the tower

    # ================================================================== tower leads
    tower_leads = []
    for k in range(1, NB):                           # band edges (the spiral ramp)
        xl = L0 + k * LSTEP
        tower_leads.append(LineString([(xl, yb(k, xl)), (R_UP + 1, yb(k, R_UP + 1))]))
    shade_x = []
    for k in range(NB):                              # lit / shadow split, band by band
        xs = X_SHADE - 0.32 * k
        shade_x.append(xs)
        y0 = Y_G if k == 0 else yb(k, xs)
        tower_leads.append(LineString([(xs, y0), (xs, yb(k + 1, xs) - 0.05)]))
    tower_leads = [l.difference(front.buffer(-0.01)) for l in tower_leads]

    parts = [tower, giraffe, ear, brick] + oss
    leads = [tower.exterior.difference(front.buffer(-0.01))] + tower_leads
    leads += [giraffe.exterior.difference(brick.buffer(-0.01)), ear.exterior.difference(giraffe.buffer(-0.01)),
              brick.exterior]
    leads += [l.difference(brick.buffer(0.01)) for l in patch_leads + [jaw_line, muzzle_line]]

    # arches: rows of dark doorways along each band (painted solid inside the brick panes)
    arches = []
    for k in range(NB - 1 if True else NB):
        L = L0 + k * LSTEP + 0.4
        aw, ah = (1.05, 1.5) if k == 0 else (0.8, 1.1)
        x = L + 1.1 + (0.0 if k % 2 == 0 else 0.9)
        while x < R_UP:
            ymid = 0.5 * (yb(k, x) + yb(k + 1, x)) + (0.25 if k == 0 else 0.1)
            yb0 = ymid + ah / 2
            rect = Polygon([(x - aw / 2, yb0), (x + aw / 2, yb0), (x + aw / 2, yb0 - ah + aw / 2),
                            (x - aw / 2, yb0 - ah + aw / 2)])
            arch = unary_union([rect, Point(x, yb0 - ah + aw / 2).buffer(aw / 2, 24)])
            arches.append(arch)
            x += 2.1
    arch_u = unary_union(arches)

    def band_of(pt):
        for k, b in enumerate(bands):
            if b.buffer(0.02).contains(pt):
                return k
        return None

    def role_of(pt, pane):
        if brick.buffer(0.02).contains(pt):
            return "red"
        if bart.buffer(0.02).contains(pt):
            return "clear"            # pale hide: the leads between the patches are the reticulation
        k = band_of(pt)
        if k is not None:
            return "tower_shade" if pt.x > shade_x[k] else "tower_lit"
        return "plain"

    # ================================================================== scenery (mm on the medallion)
    def scenery(ctx, fr):
        y = lambda v: ctx.Tp([(0, v)])[0][1]
        band = lambda y0, y1: Polygon([(-60, y(y0)), (60, y(y0)), (60, y(y1)), (-60, y(y1))])
        return [
            {"poly": band(Y_HOR, Y_G + 1), "role": "far_plain"},
            {"poly": band(RIVER[0], RIVER[1]), "role": "river"},
            {"poly": band(Y_G, 40), "role": "plain"},
        ]

    # ================================================================== textures (mm)
    def arches_in(pane, ctx):
        """Arches that sit wholly inside this pane (mm), and the pane with them cut out."""
        inner = pane.buffer(-0.12)
        out = [a for a in (ctx.T(a) for a in arches) if inner.contains(a)]
        return out, pane.difference(unary_union(out).buffer(0.14)) if out else pane

    def solid(g):
        out = []
        g = g.buffer(-0.03)
        while not g.is_empty:
            out += [LineString(p.exterior.coords) for p in polys(g)]
            g = g.buffer(-0.045)
        return out

    def tower_lit(pane, ctx):
        """Brick coursing along the band (stretcher bond), dark arched doorways."""
        arc, rest = arches_in(pane, ctx)
        reg = rest.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        pitch, blen = 0.5, 1.15
        for j, yy in enumerate(np.arange(y0 - 3, y1 + 3, pitch)):
            out.append(LineString([(x0 - 1, yy + G * (x0 - 1 - x1)), (x1 + 1, yy + G * (x1 + 1 - x1))]).intersection(reg))
            xx = x0 - 1 + (blen / 2 if j % 2 else 0)
            while xx < x1 + 1:
                yy0 = yy + G * (xx - x1)
                out.append(LineString([(xx, yy0), (xx, yy0 + pitch)]).intersection(reg))
                xx += blen
        for a in arc:
            out += solid(a)
        return out

    def tower_shade(pane, ctx):
        """Shadow side: close diagonal hatching, the doorways still dark."""
        arc, rest = arches_in(pane, ctx)
        reg = rest.buffer(-0.08)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for t in np.arange(-(y1 - y0) - 1, x1 - x0 + 1, 0.36):
            out.append(LineString([(x0 + t, y1 + 0.5), (x0 + t + (y1 - y0 + 1), y0 - 0.5)]).intersection(reg))
        for a in arc:
            out += solid(a)
        return out

    def plain(pane, ctx):
        """Sun-baked plain: sparse staggered dashes."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds; out = []
        for j, yy in enumerate(np.arange(y0 + 0.35, y1, 0.6)):
            xx = x0 + (0.9 if j % 2 else 0.0)
            while xx < x1:
                out.append(LineString([(xx, yy), (xx + 0.7, yy)]).intersection(reg))
                xx += 1.8
        return out

    def far_plain(pane, ctx):
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds; out = []
        for j, yy in enumerate(np.arange(y0 + 0.3, y1, 0.5)):
            xx = x0 + (0.6 if j % 2 else 0.0)
            while xx < x1:
                out.append(LineString([(xx, yy), (xx + 0.5, yy)]).intersection(reg))
                xx += 1.2
        return out

    def river(pane, ctx):
        """Water: long horizontal ripples."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds; out = []
        for j, yy in enumerate(np.arange(y0 + 0.25, y1, 0.36)):
            xx = x0 - (0.7 if j % 2 else 0.0)
            while xx < x1:
                out.append(LineString([(xx, yy), (xx + 1.3, yy)]).intersection(reg))
                xx += 1.7
        return out

    neck_axis = LineString([(24.15, 27.6), (25.2, 18.4)])

    return Subject(
        name="bartholomew-giraffe-babel",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[LineString(catmull(H([(4.75, 0.6), (5.15, 0.6), (5.5, 0.5)]), n=6))],      # mouth
        eyes=[(H([(1.9, -0.55)])[0], 0.26)],
        halo=None,
        avoid=[neck_axis],
        scenery=scenery,
        sky_rays=None,
        textures={"tower_lit": tower_lit, "tower_shade": tower_shade, "plain": plain,
                  "far_plain": far_plain, "river": river},
    )
