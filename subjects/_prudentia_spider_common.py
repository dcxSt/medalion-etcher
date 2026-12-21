"""Prudentia the spider: the one character both of her coins share.

A garden orb-weaver seen from above (as you see her sitting in her web), head up:
a round head-and-thorax with two big round eyes looking up, a slim waist, and a plump
round abdomen carrying the white cross (the European garden spider really has one).
Eight jointed legs, drawn thin enough that the outline lead fills them solid: they
etch as bold black legs, like the cames of the window.

Everything is built in a local frame (head-and-thorax centre at the origin, head
toward -y, units ~ mm at S=1) and mapped onto the coin by make_spider(H, S, pose).
Poses: "web" (front: at the hub, every foot on a spoke) and "hang" (reverse: hanging on
her own thread, climbing it hand over hand).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull

# ---------------------------------------------------------------------------
# outline of the body: head-and-thorax + waist + abdomen as ONE outline
# ---------------------------------------------------------------------------
_HALF = [  # right half, from the front of the head round to the tip of the abdomen
    (0.0, -2.0), (0.82, -1.86), (1.46, -1.42), (1.84, -0.76), (1.92, 0.02), (1.76, 0.8),
    (1.38, 1.44), (0.92, 1.9),                                   # back of the thorax -> waist
    (1.02, 2.3), (1.95, 2.62), (2.82, 3.24), (3.32, 4.22), (3.44, 5.32), (3.22, 6.5),
    (2.66, 7.55), (1.84, 8.35), (0.92, 8.84), (0.0, 9.0),
]
BODY_PTS = _HALF + [(-x, y) for x, y in _HALF[-2:0:-1]]
WAIST_Y = 2.08
ABD_C = np.array([0.0, 5.4])           # centre of the abdomen (for textures)
EYE_C = (0.68, -0.62)                  # right eye centre (local); the left mirrors
EYE_R = 0.6                            # radius of the eye's lead ring (local)


def polar(deg, r, c=(0.0, 0.0)):
    """A point r from c, deg measured clockwise from straight up (y points down)."""
    a = np.radians(deg)
    return (c[0] + r * np.sin(a), c[1] - r * np.cos(a))


def halves(ring_coords):
    """A closed ring as two open halves, so neither has a loose end."""
    ring = list(ring_coords)
    m = len(ring) // 2
    return [LineString(ring[:m + 1]), LineString(ring[m:])]


# ---------------------------------------------------------------------------
# legs, right side (the left mirrors): centreline points in the local frame.
# "web": sitting in the hub of her web. Each leg leaves the thorax along its own spoke,
# bends at the knee, and its foot comes back onto the same spoke, so no spoke ever runs
# alongside a leg (the spoke is drawn only beyond the foot).
# ---------------------------------------------------------------------------
LEG_ANGLES = {"I": 22.5, "II": 67.5, "III": 112.5, "IV": 157.5}


def _web_leg(a, r_knee, bulge, r_tip, root=None, r0=1.5):
    """root on the thorax (deg); knee 'bulge' degrees off the spoke at a; foot back on that spoke."""
    return [polar(a if root is None else root, r0), polar(a + bulge, r_knee), polar(a, r_tip)]


POSES = {
    "web": {
        "I": _web_leg(22.5, 4.2, 17.0, 8.0, root=14),
        "II": _web_leg(67.5, 4.6, -8.0, 8.2, root=84),
        "III": _web_leg(112.5, 4.6, -14.0, 7.5, root=114),
        # the hind legs swing out round the abdomen before their feet come back to the spoke
        "IV": [(2.4, 2.95), (4.95, 3.25), (5.35, 5.7), polar(157.5, 10.4)],
    },
    # hanging from her own thread, climbing it hand over hand ("the spider taketh hold with her
    # hands", Proverbs 30:28): right front foot high on the thread, left one lower; the other
    # legs dangle. A pair given as (right, left) is not mirrored.
    "hang": {
        "I": ([polar(26, 1.5), (3.35, -3.35), (0.22, -6.55)],
              [polar(-26, 1.5), (-3.45, -3.0), (-0.22, -5.6)]),
        "II": [polar(84, 1.5), polar(64, 4.8), polar(98, 7.3)],
        "III": [polar(114, 1.5), polar(100, 4.8), polar(121, 7.6)],
        "IV": [(2.4, 2.95), (4.7, 3.5), (5.2, 5.6), (4.6, 7.4)],
    },
}
HANDS = ((0.0, -6.55), (0.0, -5.6))   # where the front feet grip the thread (hang pose)


def jointed(pts, widths):
    """A jointed leg: straight tapered segments with rounded knees (widths at each joint)."""
    pts = [np.asarray(p, float) for p in pts]
    out = []
    for (a, wa), (b, wb) in zip(zip(pts[:-1], widths[:-1]), zip(pts[1:], widths[1:])):
        d = b - a
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        out.append(Polygon([a + n * wa / 2, b + n * wb / 2, b - n * wb / 2, a - n * wa / 2]))
    for p, w in zip(pts, widths):
        out.append(Point(*p).buffer(w / 2, 16))
    return unary_union(out).buffer(0), LineString(pts)


def make_spider(H, S=1.0, pose="web", leg_w=(0.32, 0.30, 0.22)):
    """Prudentia placed with her head-and-thorax centre at H (coin mm), scaled by S.

    leg_w: leg widths in coin mm at the root, knee and foot. Keep them <= ~0.42 so the
    outline lead fills the leg solid (no glass slivers inside a leg).
    """
    H = np.asarray(H, float)

    def P(p):
        return tuple(H + S * np.asarray(p, float))

    def G(g):
        return affinity.affine_transform(g, [S, 0, 0, S, H[0], H[1]])

    body = Polygon(catmull(BODY_PTS, closed=True, n=14)).buffer(0)
    legs, centre_lines, feet = [], [], []
    for name, pts in POSES[pose].items():
        for sgn in (1, -1):
            if isinstance(pts, tuple):
                cl = list(pts[0] if sgn > 0 else pts[1])
            else:
                cl = [(sgn * x, y) for x, y in pts]
            w = list(np.interp(np.linspace(0, 1, len(cl)), [0, 0.4, 1], [leg_w[0], leg_w[1], leg_w[2]]) / S)
            poly, line = jointed(cl, w)
            legs.append(G(poly))
            centre_lines.append(G(line))
            feet.append((name, sgn, P(cl[-1])))
    body_mm = G(body)
    ceph = G(Polygon([(-5, -5), (5, -5), (5, WAIST_Y), (-5, WAIST_Y)])).intersection(body_mm)
    abdomen = body_mm.difference(ceph)
    # the cross on her back: an upright Latin cross, crossbar near the front of the abdomen
    cw = 0.6
    cy0, cy1, cyb, cxa = 3.15, 7.9, 4.55, 2.1
    cross_pts = [(-cw, cy0), (cw, cy0), (cw, cyb - cw), (cxa, cyb - cw), (cxa, cyb + cw), (cw, cyb + cw),
                 (cw, cy1), (-cw, cy1), (-cw, cyb + cw), (-cxa, cyb + cw), (-cxa, cyb - cw), (-cw, cyb - cw)]
    cross = G(Polygon(cross_pts).buffer(0.18, join_style="round").buffer(-0.12, join_style="round"))
    waist = LineString([P((-3, WAIST_Y)), P((3, WAIST_Y))]).intersection(body_mm.buffer(0.01))
    # big round eyes: clear glass in a lead ring, pupils looking up (to heaven)
    eye_rings, eye_discs, pupils = [], [], []
    for sgn in (1, -1):
        c = (sgn * EYE_C[0], EYE_C[1])
        ring = G(Point(*c).buffer(EYE_R, 48))
        eye_discs.append(ring)
        eye_rings += halves(ring.exterior.coords)
        pupils.append((P((c[0] + sgn * 0.03, c[1] - 0.2)), 0.3 * S))
    smile = LineString(catmull([P((-0.55, 0.62)), P((0.0, 0.92)), P((0.55, 0.62))], n=8))
    return {
        "H": H, "S": S, "P": P, "G": G,
        "body": body_mm, "legs": legs, "leg_lines": centre_lines, "feet": feet,
        "ceph": ceph, "abdomen": abdomen, "cross": cross, "waist": waist,
        "eye_discs": eye_discs,
        "parts": [body_mm] + legs,
        "leads": [waist] + halves(cross.exterior.coords) + eye_rings,
        "eyes": pupils,
        "details": [smile],
        "abd_c": P(ABD_C),
    }
