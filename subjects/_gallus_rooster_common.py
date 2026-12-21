"""Gallus the Rooster - the shared bird for both sides of the coin.

Both coins draw the same rooster from here, so he is the same character on each side:
the same big single comb, long wattles, open crowing beak, golden hackle cape, folded
wing, spurred legs and, above all, the great arched sickle tail in big leaded panes.

gallus() returns him in "front" coordinates: millimetres on the front coin, facing
right, y down. place() moves, mirrors and scales every piece of him together, so the
reverse can use the very same bird (mirrored and gilded, on the steeple).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull

def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def curve(pts, n=16):
    return LineString(catmull(pts, n=n))


def blade(cl, widths, n=14):
    """Tapered blade along a smooth centreline; widths interpolated along it (0 = a point)."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def feather_fringe(valleys, depth, sweep, n=12):
    """A line through `valleys` with a rounded feather tongue hanging between each pair (sharp valleys, round tips).
    depth: how far the tongues hang below the valley line; sweep: how far their tips lean along x."""
    pts = []
    for (x0, y0), (x1, y1) in zip(valleys[:-1], valleys[1:]):
        a, b = np.array([x0, y0]), np.array([x1, y1])
        t = np.linspace(0, 1, n)
        bump = np.sin(np.pi * t) ** 0.7
        lean = np.sin(np.pi * t) ** 2
        seg = a + np.outer(t, b - a) + np.outer(bump, [0.0, depth]) + np.outer(lean, [sweep, 0.0])
        pts += [tuple(p) for p in (seg if not pts else seg[1:])]
    return LineString(pts)


class HeadFrame:
    """Local frame of the head: s runs from the back of the skull toward the beak, h toward the throat."""

    def __init__(self, base, tilt_deg, scale=1.0):
        a = np.radians(tilt_deg)
        self.b = np.asarray(base, float)
        self.k = scale
        self.u = np.array([np.cos(a), -np.sin(a)])          # toward the beak, tilted up
        self.n = np.array([-self.u[1], self.u[0]])           # toward the throat

    def p(self, s, h):
        return self.b + self.k * (s * self.u + h * self.n)

    def __call__(self, pts):
        return [tuple(self.p(s, h)) for s, h in pts]


def _rot_about(pts, c, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(c, float)
    return [tuple(c + R @ (np.asarray(p, float) - c)) for p in pts]


FEET_Y = 26.0

# outer edges of the sickles, root -> tip (back to front), and the underside of the last one
TAIL_EDGES = [
    [(16.9, 17.75), (15.4, 17.0), (13.4, 16.0), (11.3, 14.0), (9.85, 11.7), (8.95, 9.6), (8.35, 8.25), (7.5, 7.55),
     (6.65, 7.95), (5.85, 9.35), (5.2, 11.4), (4.75, 13.6), (4.55, 15.6), (4.75, 17.0), (5.25, 17.75)],
    [(16.6, 18.7), (15.4, 18.25), (13.2, 17.45), (11.0, 15.75), (9.5, 13.75), (8.55, 11.85), (7.8, 10.45),
     (7.1, 9.95), (6.45, 10.5), (6.05, 11.9), (5.9, 13.8), (5.95, 15.8), (6.35, 17.45), (7.1, 18.35)],
    [(16.3, 19.6), (15.1, 19.2), (13.0, 18.6), (11.05, 17.25), (9.65, 15.6), (8.7, 14.1), (7.95, 13.35),
     (7.3, 13.75), (7.05, 15.0), (7.15, 16.8), (7.65, 18.3), (8.5, 19.3)],
    [(16.0, 20.45), (14.9, 20.2), (12.9, 19.8), (11.15, 18.95), (9.95, 17.95), (9.2, 17.4), (8.7, 17.8),
     (8.6, 18.8), (9.05, 19.85), (9.8, 20.5)],
]
TAIL_UNDER = [(15.7, 21.4), (14.6, 21.25), (12.9, 21.0), (11.3, 20.7), (10.4, 20.55), (9.8, 20.5)]
TAIL_FORK = [0.78, 0.79, 0.79]          # where each tip's free edge leaves the next sickle (share of its length)
# (TAIL_BOW nudges the middle of each free tip edge, so the tips stay plump)
TAIL_BOW = [np.array([0.15, 0.0]), np.array([0.15, 0.0]), np.array([0.15, 0.0]), np.array([0.05, 0.05])]


def gallus():
    """The rooster, facing right, crowing. Returns a dict of polygons, leads, zones and marks (front mm)."""
    H = HeadFrame((25.6, 14.45), 15.0, 1.25)

    # ---------------- the head, neck and body: ONE continuous outline ----------------
    head_pts = H([(-0.05, -0.6), (0.6, -1.25), (1.6, -1.5), (2.6, -1.25),
                  (3.25, -0.7), (3.45, 0.0), (3.3, 0.55), (2.8, 0.95), (2.0, 1.25)])
    body_pts = [
        (27.7, 16.2), (27.0, 17.45), (26.55, 18.7), (26.35, 19.9),             # throat -> front of the neck
        (25.95, 21.15), (24.75, 22.35), (22.8, 23.15), (20.5, 23.35),          # puffed breast -> belly
        (18.2, 23.3), (16.2, 22.9), (14.75, 22.2), (13.95, 21.1),              # belly -> vent -> rump
        (13.85, 19.75), (14.5, 18.45), (15.8, 17.5), (17.6, 17.0),             # rump -> saddle -> back
        (19.6, 16.85), (21.6, 16.55), (23.3, 16.05), (24.6, 15.4),             # back -> back of the neck
    ]
    body = smooth(head_pts + body_pts, n=18)

    # comb: a big single comb along the crown, four round-tipped points and a blade behind
    # (tips lean back a little, as a single comb's points do; catmull rounds every corner)
    comb = smooth(H([(3.3, -0.85), (3.55, -1.45), (3.45, -2.2), (3.2, -2.6), (2.85, -2.05),              # front point
                     (2.7, -2.95), (2.4, -3.2), (2.1, -2.3),                                              # second
                     (1.65, -3.4), (1.3, -3.45), (1.15, -2.35),                                          # third, tallest
                     (0.65, -3.1), (0.38, -3.0), (0.25, -2.25),                                          # fourth
                     (-0.15, -2.4), (-0.42, -2.1), (-0.38, -1.45),                                       # the blade behind
                     (-0.05, -1.05), (1.1, -1.2), (2.4, -1.15)]), n=8)

    # wattles: a pair of long lobes hanging from under the beak (the near one in front, a lead between them)
    wattle = smooth(H([(3.05, 0.95), (3.2, 1.75), (3.05, 2.55), (2.7, 2.95), (2.42, 2.6), (2.15, 3.05),
                       (1.75, 2.75), (1.6, 1.9), (1.8, 1.05), (2.4, 0.85)]), n=8)
    wat_split = curve(H([(2.35, 3.4), (2.42, 2.6), (2.5, 1.9), (2.6, 0.6)]), n=6).intersection(wattle)

    # the beak, open: upper and lower mandibles hinged at the gape and opened apart
    gape = H([(3.1, 0.15)])[0]
    up_closed = H([(2.95, -0.78), (3.7, -0.8), (4.3, -0.58), (4.7, -0.2), (4.78, 0.12), (4.15, 0.14),
                   (3.5, 0.15), (2.95, 0.15)])
    lo_closed = H([(2.95, 0.22), (3.55, 0.22), (4.15, 0.27), (4.55, 0.36), (4.15, 0.72), (3.5, 0.95), (2.95, 0.98)])
    beak_up = smooth(_rot_about(up_closed, gape, -14.0), n=6)
    beak_lo = smooth(_rot_about(lo_closed, gape, 16.0), n=6)

    # ---------------- the great sickle tail ----------------
    # Each sickle is the band between its own outer edge and the next sickle's outer edge, and ends in a free
    # tip that hangs past the next one. The two great sickles arch over the top; the lesser ones droop.
    O = [catmull(c, n=14) for c in TAIL_EDGES]
    tips = [o[-1] for o in O]
    sickles, tip_edges = [], []
    for i in range(len(O)):
        inner = catmull(TAIL_UNDER, n=14) if i + 1 == len(O) else O[i + 1]
        k = len(inner) if i + 1 == len(O) else int(len(inner) * TAIL_FORK[i])
        fork = inner[k - 1]
        ret = catmull([tuple(tips[i]), tuple((tips[i] * 0.45 + fork * 0.55) + TAIL_BOW[i]), tuple(fork)], n=10)
        if i + 1 < len(O):
            tip_edges.append(LineString(ret))
        poly = Polygon(np.vstack([O[i], ret[1:-1], inner[:k][::-1]])).buffer(0)
        sickles.append(poly)
    tail = unary_union(sickles).buffer(0.04).buffer(-0.04)

    # ---------------- legs: scaly shanks with spurs, toes gripping the perch ----------------
    # the thigh: a fluffy drumstick bulging under the belly; the shanks come out from under it
    thigh = smooth([(15.9, 22.35), (17.3, 22.2), (19.0, 22.3), (20.6, 22.7), (20.85, 23.35), (19.9, 23.95),
                    (18.3, 24.1), (16.8, 23.9), (15.8, 23.4)], n=10)

    def leg(x_top, x_a):
        """Scaly shank, a spur behind, toes along the wall top with the claws curling over its edge."""
        shank = blade([(x_top, 23.3), ((x_top + x_a) / 2, 24.45), (x_a, FEET_Y - 0.4)], [1.15, 1.0, 0.85], n=8)
        spur = blade([(x_a - 0.3, FEET_Y - 1.05), (x_a - 0.8, FEET_Y - 1.1), (x_a - 1.15, FEET_Y - 1.4)],
                     [0.48, 0.36, 0.0], n=6)
        toes = [blade([(x_a - 0.05, FEET_Y - 0.25), (x_a + 0.9, FEET_Y - 0.1), (x_a + 1.6, FEET_Y - 0.02),
                       (x_a + 1.95, FEET_Y + 0.35)], [0.5, 0.45, 0.38, 0.18], n=6),
                blade([(x_a, FEET_Y - 0.25), (x_a + 0.6, FEET_Y + 0.0), (x_a + 0.95, FEET_Y + 0.4)],
                      [0.45, 0.4, 0.18], n=6),
                blade([(x_a + 0.05, FEET_Y - 0.25), (x_a - 0.7, FEET_Y - 0.08), (x_a - 1.1, FEET_Y + 0.25)],
                      [0.45, 0.38, 0.18], n=6)]
        return unary_union([shank, spur] + toes).buffer(0.05).buffer(-0.05)

    leg_far = leg(16.9, 16.45)
    leg_near = leg(19.2, 19.45)

    parts = {"body": body, "thigh": thigh, "comb": comb, "wattle": wattle,
             "beak_up": beak_up, "beak_lo": beak_lo, "tail": tail, "leg_far": leg_far, "leg_near": leg_near}

    # ---------------- leads that follow the form ----------------
    # the golden hackle cape: from behind the eye down over the shoulders; its lower edge is a row of
    # rounded feather tongues, swept back (it drapes over the wing's shoulder)
    hk_top = curve(H([(0.95, -1.9), (0.85, -0.5), (1.2, 0.5), (1.75, 1.6), (1.95, 2.3)]), n=10)
    hk_low = feather_fringe([(19.0, 16.6), (20.3, 17.75), (21.75, 18.65), (23.25, 19.65), (24.75, 20.5), (26.35, 21.15)],
                            depth=0.85, sweep=-0.6)
    hackle = Polygon(list(hk_top.coords) + [(28.0, 17.0), (26.8, 21.4)] + list(hk_low.coords)[::-1]
                     + [(18.6, 15.2), (23.0, 11.0)]).buffer(0).intersection(body)

    # folded wing: a rounded bow at the shoulder, the flight feathers' tips stepping back over the thigh
    wing = smooth([(23.4, 20.3), (22.9, 19.0), (21.6, 17.95), (19.6, 17.6), (17.6, 18.25), (15.9, 19.2),
                   (14.6, 20.25), (13.9, 21.3), (15.0, 21.0), (15.45, 21.6), (16.6, 21.2), (17.2, 21.75),
                   (18.4, 21.35), (19.6, 21.8), (21.4, 21.7), (22.8, 21.1)], n=8)
    wing_bar = curve([(24.0, 19.5), (23.2, 19.9), (22.0, 20.25), (20.3, 20.25), (18.4, 20.15), (16.3, 20.45),
                      (14.5, 21.15)], n=12)
    prim = [curve([(20.3, 20.25), (19.2, 20.75), (18.4, 21.35), (18.2, 21.9)], n=6).intersection(wing),
            curve([(18.4, 20.15), (17.3, 20.65), (16.6, 21.2), (16.4, 21.8)], n=6).intersection(wing)]

    tail_leads = [g.difference(body.buffer(-0.02)) for g in [LineString(o) for o in O[1:]] + tip_edges]
    tail_leads.append(body.exterior.intersection(tail.buffer(0.03)))          # where the tail leaves the rump

    wing = wing.difference(hackle)
    leads = ([hk_top.difference(comb).difference(wattle), hk_low, wing.exterior.difference(hackle.buffer(0.02)),
              wing_bar.difference(hackle)] + prim + [thigh.exterior.difference(wing.buffer(-0.02))]
             + tail_leads
             + [comb.exterior, wattle.exterior.difference(unary_union([beak_up, beak_lo]).buffer(-0.02)),
                wat_split.difference(unary_union([beak_up, beak_lo])),
                beak_up.exterior, beak_lo.exterior,
                leg_far.exterior.difference(unary_union([body, thigh]).buffer(-0.02)),
                leg_near.exterior.difference(unary_union([body, thigh]).buffer(-0.02))])

    zones = {"comb": comb, "wattle": wattle, "beak": unary_union([beak_up, beak_lo]),
             "hackle": hackle, "wing": wing, "thigh": thigh,
             "sickles": [g.difference(body) for g in sickles], "legs": unary_union([leg_far, leg_near]),
             "head": smooth(head_pts + [tuple(H.p(-0.5, 2.0))], n=10)}

    eye = H.p(2.0, -0.4)
    marks = {
        "eyes": [(tuple(eye), 0.3)],
        "details": [],
        "head_c": tuple(H.p(1.6, -0.3)),
        "feet_y": FEET_Y,
        "beak_axis": LineString([tuple(gape), tuple(H.p(5.0, -0.7))]),
        "leg_axes": [LineString([(16.9, 23.3), (16.45, FEET_Y)]), LineString([(19.2, 23.3), (19.45, FEET_Y)])],
    }
    return {"parts": parts, "leads": leads, "zones": zones, "marks": marks, "H": H}


def fan_angles(region, apex, a_start, a_end, w_min=9.0, w_max=16.0, step=1.0):
    """Angles (deg) of the edges of a fan of wedges from `apex` covering `region` from a_start to a_end, chosen to
    keep every piece the wedges cut out of the region fat (no slivers): each piece thinner than GOOD costs
    (GOOD - thinness)^2, and the path with the least total cost wins. Thinness = 2 * area / perimeter (~ width)."""
    GOOD = 0.9
    from shapely.prepared import prep
    region = region.buffer(0).simplify(0.01)
    pr = prep(region)
    grid = list(np.arange(a_start, a_end + 1e-6, step))
    if grid[-1] < a_end - 1e-6:
        grid.append(a_end)

    def wedge(a0, a1):
        pts = [tuple(apex)] + [tuple(apex + 60 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                               for a in np.linspace(a0, a1, 6)]
        return Polygon(pts)

    cache = {}

    def score(i, j):
        if (i, j) not in cache:
            w = wedge(grid[i], grid[j])
            cost = 0.0
            if pr.intersects(w):
                g = region.intersection(w)
                for p in getattr(g, "geoms", [g]):
                    if p.geom_type == "Polygon" and not p.is_empty:
                        cost += max(0.0, GOOD - 2 * p.area / max(p.length, 1e-9)) ** 2
            cache[(i, j)] = cost
        return cache[(i, j)]

    best = {0: (0.0, None)}
    for j in range(1, len(grid)):
        cands = []
        for i in list(best):
            w = grid[j] - grid[i]
            if w_min - 1e-6 <= w <= w_max + 1e-6 or (j == len(grid) - 1 and w <= w_max + 1e-6):
                cands.append((best[i][0] + score(i, j) + 1e-4 * abs(w - (w_min + w_max) / 2), i))
        if cands:
            b_ = min(cands)
            best[j] = (b_[0], b_[1])
    j, path = len(grid) - 1, []
    while j is not None:
        path.append(grid[j])
        j = best[j][1]
    return path[::-1]


def place(g, mirror=False, s=1.0, dx=0.0, dy=0.0, axis_x=17.5):
    """Mirror about x = axis_x (to face left), scale by s about the origin, then translate.
    Works on shapely geometry and on lists / dicts / (centre, radius) pairs / points of it."""
    def tf(geo):
        if mirror:
            geo = affinity.scale(geo, -1, 1, origin=(axis_x, 0))
        return affinity.affine_transform(geo, [s, 0, 0, s, dx, dy])

    def tp(p):
        x, y = p
        if mirror:
            x = 2 * axis_x - x
        return (x * s + dx, y * s + dy)

    if g is None:
        return None
    if isinstance(g, dict):
        return {k: place(v, mirror, s, dx, dy, axis_x) for k, v in g.items()}
    if isinstance(g, list):
        return [place(v, mirror, s, dx, dy, axis_x) for v in g]
    if hasattr(g, "geom_type"):
        return tf(g)
    if isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], tuple):
        return (tp(g[0]), g[1] * s)                       # (centre, radius)
    if isinstance(g, tuple) and len(g) == 2:
        return tp(g)
    return g
