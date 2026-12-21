"""Patmos the Eagle - the shared figure for patmos-eagle (front) and patmos-eagle-wings (reverse).

A golden eagle, drawn once here and posed per coin, so he is the same character on both sides:
  * the HEAD (HeadFrame, eagle_head): in profile - a flat crown sloping to a heavy brow ridge that
    overhangs a dark eye (the scowl, painted solid), a deep hooked beak whose dark hook tip hangs past
    the lower mandible, the gape running back under the eye. eagle_head gives the outline points that
    the body's one outline runs through, so the head is never a separate blob;
  * the GOLDEN HACKLES (lance): his head and nape are gold, and their lower edge hangs in three
    lanceolate feathers over his shoulder (front) or back (reverse);
  * his PLUMAGE: body feathers in rows of scales (scale_rows), the golden head in short combed streaks,
    every flight and tail feather with a shaft and barbs (herringbone), shaggy feathered trousers (shag),
    dark hooked talons (talon, painted solid); the eaglets' down (fluffy).

Also the small shape helpers and painters both coins use, tidy() (folds sliver scenery pieces into a
neighbour) and fan_angles() (a sliver-free fan of light from the hole, as in _gallus_rooster_common.py).
Coordinates are mm on the medallion (both coins are laid out at about 1:1), y down.
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# small shape helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def curve(pts, n=16):
    return LineString(catmull(pts, n=n))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def blade(cl, widths, n=16):
    """A tapered blade along a smooth centreline; widths interpolated along its arc length."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    c = c[np.r_[True, np.linalg.norm(seg, axis=1) > 1e-9]]
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def wedge(c, lo, hi, R=45.0):
    """A wedge from point c between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 32))
    return Polygon([tuple(c)] + [tuple(np.asarray(c) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


# ---------------------------------------------------------------------------------------------
# painters (mm)
# ---------------------------------------------------------------------------------------------
def hatch(reg, pitch, angle, minlen=0.15):
    """Parallel lines across a region at `angle` degrees, `pitch` mm apart."""
    if reg is None or reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for k in np.arange(-R, R, pitch):
        out += flat(LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg))
    return [l for l in out if l.length > minlen]


def solid(g, step=0.045, inset=0.03):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-inset)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return out


def dots(reg, pitch, r, seed=0, jitter=0.0):
    """Tiny rings on a staggered grid (stone grain, gold)."""
    if reg is None or reg.is_empty:
        return []
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = reg.bounds
    out = []
    for j, y in enumerate(np.arange(y0 + pitch * 0.4, y1, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0) + pitch * 0.3, x1, pitch):
            q = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            if reg.contains(Point(*q).buffer(r)):
                out.append(LineString(Point(*q).buffer(r, 8).exterior.coords))
    return out


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12, minlen=0.15):
    """Short strokes on a staggered grid, all lying along d (unit vector)."""
    if reg is None or reg.is_empty:
        return []
    d = unit(d)
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    out = []
    sd = np.array([-d[1], d[0]])
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pb)):
        for x in np.arange(x0 - 0.5 + (pa / 2 if j % 2 else 0), x1 + 0.5, pa):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            ln = length * rng.uniform(0.85, 1.15)
            b = rng.uniform(-curl, curl)
            out += flat(LineString([p + d * ln * t + sd * b * t * t for t in np.linspace(0, 1, 6)]).intersection(reg))
    return [l for l in out if l.length > minlen]


def star_shape(c, r, n=5, inner=0.42, rot=-90.0):
    """An n-pointed star of radius r at c, one point straight up."""
    pts = []
    for i in range(2 * n):
        a = np.radians(rot + i * 180.0 / n)
        rr = r if i % 2 == 0 else r * inner
        pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
    return Polygon(pts)


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbour it shares the longest
    edge with (preferring the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape. Returns [{"poly", "role", "leads"}]."""
    items = []
    covered = None
    for r in reversed(regions):                       # topmost first: each takes what is still free
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = vis.buffer(0)
        covered = r["poly"] if covered is None else unary_union([covered, r["poly"]])
        for p in polys(vis):
            if p.area > 0.005:
                items.append([p, r["role"], r.get("leads", [])])

    def small(p):
        return p.area < min_area or p.buffer(-min_w / 2).is_empty

    changed = True
    while changed:
        changed = False
        for i, (p, role, _) in enumerate(items):
            if role in hard or not small(p):
                continue
            best, bj = 0.0, None
            for j, (q, r2, _) in enumerate(items):
                if j == i or r2 in hard:
                    continue
                shared = p.buffer(0.03).intersection(q.buffer(0.03)).area
                if r2 == role:
                    shared *= 3.0
                if shared > best:
                    best, bj = shared, j
            if bj is None or best < 1e-4:
                continue
            items[bj][0] = unary_union([items[bj][0], p.buffer(0.03)]).intersection(avail).buffer(0)
            items[bj][2] = items[bj][2] + items[i][2]
            del items[i]
            changed = True
            break
    out = []
    for p, role, lds in items:
        for pp in polys(p):
            if pp.area > 0.005:
                out.append({"poly": pp, "role": role, "leads": lds})
    return out


def fan_angles(region, apex, a_start, a_end, w_min=9.0, w_max=16.0, step=1.0):
    """(As in _gallus_rooster_common.py.) Angles (deg) of the edges of a fan of wedges from `apex` covering
    `region` from a_start to a_end, chosen to keep every piece the wedges cut out of the region fat."""
    GOOD = 0.9
    from shapely.prepared import prep
    region = region.buffer(0).simplify(0.01)
    pr = prep(region)
    grid = list(np.arange(a_start, a_end + 1e-6, step))
    if grid[-1] < a_end - 1e-6:
        grid.append(a_end)

    def wdg(a0, a1):
        pts = [tuple(apex)] + [tuple(apex + 60 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                               for a in np.linspace(a0, a1, 6)]
        return Polygon(pts)

    cache = {}

    def score(i, j):
        if (i, j) not in cache:
            w = wdg(grid[i], grid[j])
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


# ---------------------------------------------------------------------------------------------
# the head
# ---------------------------------------------------------------------------------------------
class HeadFrame:
    """Points on the head: u along it (toward the beak), v across it (+ = toward the throat), origin at the
    eye. angle = heading in degrees on the coin (0 = level, + = beak turned down); facing = +1 right, -1 left."""

    def __init__(self, eye, angle, scale=1.0, facing=1):
        self.o = np.asarray(eye, float)
        a = np.radians(angle)
        self.u = np.array([np.cos(a) * facing, np.sin(a)])
        self.v = np.array([-np.sin(a) * facing, np.cos(a)])
        self.s, self.facing = scale, facing

    def __call__(self, u, v):
        return tuple(self.o + self.s * (u * self.u + v * self.v))

    def pts(self, uv):
        return [self(u, v) for u, v in uv]

    def inv(self, p):
        d = (np.asarray(p, float) - self.o) / self.s
        return np.array([d @ self.u, d @ self.v])


# the head's top (nape -> crown -> brow -> cere) and underside (chin -> throat), for the body outline
HEAD_TOP = [(-2.75, -0.2), (-2.4, -0.9), (-1.55, -1.28), (-0.45, -1.32), (0.35, -1.1), (0.95, -0.74)]
HEAD_LOW = [(0.95, 0.6), (1.0, 1.25)]
# the beak, one piece: culmen from the cere over to the hook's tip, then back under the lower mandible
CULMEN = [(0.8, -0.8), (1.45, -0.84), (2.05, -0.74), (2.55, -0.48), (2.92, -0.08), (3.06, 0.36), (2.98, 0.76),
          (2.8, 1.04)]
UNDER = [(2.8, 1.04), (2.7, 0.8), (2.56, 0.58), (2.32, 0.56), (1.85, 0.66), (1.3, 0.7), (0.85, 0.6)]
GAPE = [(2.5, 0.57), (1.95, 0.5), (1.35, 0.4), (0.75, 0.34), (0.3, 0.4)]
HOOK_CUT = [(2.35, -1.2), (2.55, 0.0), (2.45, 0.58), (2.3, 1.4)]
BROW = [(-0.8, -0.22), (-0.4, -0.55), (0.3, -0.7), (0.9, -0.68), (1.15, -0.52), (0.8, -0.32), (0.2, -0.22),
        (-0.35, -0.12)]
EYE_R = 0.27


def eagle_head(H):
    """The head through frame H: outline points (top: nape -> cere, low: chin -> throat) for the body's one
    outline, the beak (one glass piece), the painted marks (solid brow, dark hook tip, gape) and the eye."""
    beak = Polygon(catmull(H.pts(CULMEN), n=10).tolist() + catmull(H.pts(UNDER), n=8).tolist()[1:]).buffer(0)
    beak = beak.buffer(0.03).buffer(-0.03)
    hook = Polygon(catmull(H.pts(HOOK_CUT), n=8).tolist() + [H(6, 2), H(6, -2)]).buffer(0).intersection(beak)
    brow = smooth(H.pts(BROW), n=8)
    details = solid(brow) + solid(hook.buffer(-0.12)) + [curve(H.pts(GAPE), n=8)]
    eye = (H(0.0, 0.02), EYE_R * H.s)
    return dict(top=H.pts(HEAD_TOP), low=H.pts(HEAD_LOW), beak=beak, hook=hook, brow=brow, details=details,
                eye=eye, H=H)


def lance(root, tip, w):
    """A lanceolate hackle feather from root to a pointed tip (w = its width)."""
    root, tip = np.asarray(root, float), np.asarray(tip, float)
    d = tip - root
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    pts = [root + n * w * 0.45, root + d * 0.45 + n * w / 2, root + d * 0.8 + n * w * 0.28, tip,
           root + d * 0.8 - n * w * 0.28, root + d * 0.45 - n * w / 2, root - n * w * 0.45]
    return Polygon(catmull([tuple(p) for p in pts], n=8)).buffer(0)


def round_fringe(pts, depth, n=12, sweep=0.0):
    """A line through `pts` (valleys) with a rounded tongue between each pair, bulging `depth` to the right
    of the direction of travel (y down): a row of feather ends. sweep leans each crest toward the pair's start."""
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        t = np.linspace(0, 1, n)
        tt = t - sweep * np.sin(np.pi * t)
        seg = a + np.outer(tt, d) + np.outer(np.sin(np.pi * t) ** 0.6, nrm * depth)
        out += [tuple(p) for p in (seg if not out else seg[1:])]
    return out


# ---------------------------------------------------------------------------------------------
# his glass: painted textures shared by both coins (all mm)
# ---------------------------------------------------------------------------------------------
def scale_rows(reg, pitch=0.62, angle=0.0, minlen=0.3):
    """Rows of overlapping feather scales (U-shaped arcs, tips pointing along +v of `angle`)."""
    if reg is None or reg.is_empty:
        return []
    a = np.radians(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.array(reg.centroid.coords[0])
    big = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1]) / 2 + pitch
    th = np.linspace(0, np.pi, 14)
    arc = np.c_[pitch / 2 * np.cos(th), pitch / 2 * np.sin(th)]
    out = []
    for row, y in enumerate(np.arange(-big, big, pitch * 0.7)):
        for x in np.arange(-big + (pitch / 2 if row % 2 else 0), big, pitch):
            pts = (arc + [x, y]) @ R.T + c
            out += flat(LineString(pts).intersection(reg))
    return [l for l in out if l.length > minlen]


def shag(reg, d, seed=0):
    """Shaggy feathering (the trousers, the down): short curved strokes lying along d."""
    return strokes(reg, d, 0.42, 0.36, 0.42, seed, curl=0.14, jitter=0.1, minlen=0.15)


def talon(base, d, length=0.75, width=0.36, curl=1.0):
    """A dark hooked talon from `base` along direction d, curling round toward +normal (curl sign)."""
    d = unit(d)
    nrm = np.array([-d[1], d[0]]) * curl
    b = np.asarray(base, float)
    return blade([tuple(b), tuple(b + d * length * 0.55 + nrm * length * 0.12),
                  tuple(b + d * length * 0.9 + nrm * length * 0.45)], [width, width * 0.7, 0.04], n=8)


def fluffy(poly, amp=0.16, wave=0.62, n_per=10):
    """Give a smooth outline soft bumps all round (down, fluff): a scalloped edge of `amp` mm every `wave` mm."""
    ring = poly.exterior
    L = ring.length
    k = max(int(round(L / wave)), 6)
    out = []
    for i in range(k * n_per):
        s = L * i / (k * n_per)
        p = np.array(ring.interpolate(s).coords[0])
        q = np.array(ring.interpolate((s + 0.02) % L).coords[0])
        t = unit(q - p)
        nrm = np.array([t[1], -t[0]])
        if poly.contains(Point(*(p + nrm * 0.05))):
            nrm = -nrm
        ph = (i % n_per) / n_per
        out.append(tuple(p + nrm * amp * (np.sin(np.pi * ph) ** 0.7 - 0.35)))
    return Polygon(out).buffer(0)


def herringbone(pane, angle=None, pitch=0.42, barb=35.0, inset=0.12):
    """A flight feather's glass: a shaft down its middle and barbs slanting back from it toward both edges.
    angle = the feather's direction (degrees); by default its long axis, pointing away from `pane`'s root."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    if angle is None:
        mrr = pane.minimum_rotated_rectangle.exterior.coords
        e = [np.subtract(mrr[i + 1], mrr[i]) for i in range(2)]
        long_ = e[0] if np.linalg.norm(e[0]) > np.linalg.norm(e[1]) else e[1]
        angle = np.degrees(np.arctan2(long_[1], long_[0]))
    d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    n = np.array([-d[1], d[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = flat(LineString([tuple(c - d * R), tuple(c + d * R)]).intersection(reg))
    b1 = d * np.cos(np.radians(barb)) + n * np.sin(np.radians(barb))
    b2 = d * np.cos(np.radians(barb)) - n * np.sin(np.radians(barb))
    for s in np.arange(-R, R, pitch):
        p = c + d * s
        out += flat(LineString([tuple(p), tuple(p - b1 * R)]).intersection(reg))
        out += flat(LineString([tuple(p), tuple(p - b2 * R)]).intersection(reg))
    return [l for l in out if l.length > 0.15]
