"""Polyglot the Parrot - the shared bird for both sides of the coin.

Both coins draw the same scarlet macaw from here, so he is the same character on each side:
the huge pale hooked beak over a dark lower mandible, the bare white face patch with its
round pale eye, the plump red body, the folded wing in bold heraldic bands (red shoulder,
a gold band of coverts with rounded ends, blue flight feathers), the long graduated tail
(red central feathers, blue outer ones) and the dark feet gripping a perch.

macaw() returns him in a canonical frame: millimetres, facing left, the top of the perch
under his feet at the origin, y down, posed by a few parameters: lean (the front leans him out
of the window), head_tilt (the reverse bends his head down over the music), gape (beak open,
the red mouth showing: he never stops talking), tail_bend, sit. The belly over his feet stays
level on the perch whatever the lean, and his toes are solid lead hooked over the perch's
front, their legs vanishing into the belly feathers. place() scales and moves every piece of
him together; bird_role() gives each piece its glass; beak_ridge() paints the culmen.

Also here: fan_angles() (a sliver-free fan of wedges from a point, as on the rooster coin),
solid() and snap() (snap scenery to a grid without keeping the fixed precision model).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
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


def fringe(valleys, depth, n=12, sweep=0.0):
    """A line through `valleys` with a rounded tongue bulging `depth` to the right of the direction of travel
    (as seen on the page, y down) between each pair: sharp valleys, round tips - a row of feather ends."""
    pts = []
    for (x0, y0), (x1, y1) in zip(valleys[:-1], valleys[1:]):
        a, b = np.array([x0, y0]), np.array([x1, y1])
        d = b - a
        out = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        t = np.linspace(0, 1, n)
        tt = t - sweep * np.sin(np.pi * t)
        seg = a + np.outer(tt, d) + np.outer(np.sin(np.pi * t) ** 0.6, out * depth)
        pts += [tuple(p) for p in (seg if not pts else seg[1:])]
    return pts


def _rot_about(pts, c, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(c, float)
    return [tuple(c + R @ (np.asarray(p, float) - c)) for p in pts]


# ---------------------------------------------------------------- the canonical bird (facing left, feet at 0,0)
GAPE = (-2.6, -8.3)              # the hinge of the beak

# ONE outline for head and body: nape -> crown -> forehead -> (the beak sits here) -> chin -> throat -> breast
# -> belly -> between the legs -> vent -> rump -> back -> shoulders -> back of the neck
BODY = [(1.6, -10.2), (0.5, -11.35), (-0.65, -11.65), (-1.85, -11.3), (-2.55, -10.6), (-2.8, -9.4),
        (-2.75, -8.0), (-2.65, -7.2), (-2.95, -6.1), (-3.65, -4.7), (-4.0, -3.0), (-3.75, -1.45), (-2.85, -0.35),
        (-1.2, -0.05), (0.6, -0.15), (2.3, -0.8), (3.25, -2.6), (3.35, -4.8), (2.95, -7.0), (2.35, -8.8)]

# the upper mandible: a deep pale hook from the forehead, curving down and back under itself
BEAK_UP = [(-2.45, -10.75), (-3.65, -11.0), (-4.8, -10.5), (-5.55, -9.35), (-5.8, -7.95), (-5.5, -6.6),
           (-5.1, -6.35), (-4.95, -6.95), (-4.8, -7.65), (-4.1, -8.2), (-3.0, -8.35), (-2.45, -8.4)]
# the lower mandible: deep and rounded, a scoop tucked under the hook
BEAK_LO = [(-2.45, -8.2), (-3.45, -8.15), (-4.25, -7.85), (-4.6, -7.35), (-4.35, -6.85), (-3.6, -6.5),
           (-2.75, -6.65), (-2.4, -7.4)]

# the bare white face patch: from the beak's base back past the eye, down the cheek
FACE = [(-2.6, -10.55), (-1.6, -10.65), (-0.5, -10.35), (0.2, -9.5), (0.15, -8.4), (-0.5, -7.55), (-1.5, -7.1),
        (-2.5, -7.15), (-2.8, -8.8)]
EYE = (-1.3, -9.2)

# the folded wing: shoulder -> wrist (leading edge) -> lower edge -> tip (over the tail) -> back
WING = [(2.2, -8.25), (1.2, -7.55), (0.45, -6.1), (0.05, -4.2), (-0.05, -2.2), (0.0, -0.2), (0.25, 1.6),
        (0.9, 3.0), (1.9, 3.75), (2.85, 3.4), (3.35, 1.8), (3.55, -1.0), (3.55, -4.4), (3.2, -6.7)]
# bands across the wing: red lesser coverts | gold coverts (a row of rounded ends) | blue flight feathers
WING_RED_GOLD = [(-0.2, -6.4), (0.9, -5.65), (2.1, -5.45), (3.2, -5.6), (4.1, -6.0)]
WING_GOLD_VALLEYS = [(-0.9, -3.75), (0.25, -3.05), (1.35, -2.7), (2.5, -2.65), (3.9, -3.0)]
WING_FLIGHTS = [[(2.5, -2.68), (2.4, -0.6), (2.3, 1.4), (2.15, 4.4)]]

# the long graduated tail, root under the wing -> tip: the red central feathers and the shorter blue outer ones
TAIL_RED = ([(2.05, -1.3), (2.25, 2.2), (2.45, 5.8), (2.6, 8.8), (2.7, 11.6)], [2.5, 2.4, 1.95, 1.3, 0.6])
TAIL_BLUE = ([(1.45, -0.9), (1.4, 2.2), (1.4, 5.0), (1.55, 8.2)], [1.6, 1.6, 1.3, 0.6])

PERCH_R = 0.72                   # radius of the perch the feet grip (its top is y = 0)


NECK = (0.35, -7.3)              # the head bends down about this point
HEAD_PTS = 8                     # BODY[:8] is the head (nape .. chin); BODY[8] and BODY[-1] bend half as much


def solid(pane, step=0.04):
    """Fill a shape solid black with nested lines (as a lead is filled)."""
    out, g = [], pane.buffer(0.02)
    while not g.is_empty:
        for p in getattr(g, "geoms", [g]):
            if p.geom_type == "Polygon":
                out.append(LineString(p.exterior.coords))
        g = g.buffer(-step)
    return out


def _map_poly(poly, f):
    return Polygon(f(list(poly.exterior.coords))).buffer(0)


def macaw(lean=0.0, gape_deg=0.0, tail_bend=0.0, feet=(-2.15, -0.45), head_tilt=0.0, sit=0.0, tail_len=1.0):
    """The macaw, facing left, his feet on a perch whose top is y=0 (mm). Returns dict of parts, leads, zones, marks.
    lean tips everything above the feet about them (degrees, + leans the head forward, to the left).
    gape_deg opens the beak (upper mandible up, lower down, about the hinge), so he is talking.
    tail_bend swings the tail about its root (degrees, + swings the tip back/right, - forward/left). feet: the toes' x.
    head_tilt bends the head down about the neck (degrees, + tips the beak down), so he can read.
    sit lowers everything but the feet by that many mm, so a pose's belly settles onto the perch.
    tail_len stretches the tail feathers along their length (1 = as drawn)."""
    def L(pts, f=1.0):
        pts = _rot_about(pts, (0.0, 0.0), -lean * f) if lean else [tuple(p) for p in pts]
        return [(x, y + sit) for x, y in pts] if sit else pts

    def Hd(pts):                                  # the head's own points, bent down about the neck
        return _rot_about(pts, NECK, -head_tilt) if head_tilt else [tuple(p) for p in pts]

    body_pts = (Hd(BODY[:HEAD_PTS]) + _rot_about([BODY[HEAD_PTS]], NECK, -head_tilt * 0.5) + list(BODY[HEAD_PTS + 1:-1])
                + _rot_about([BODY[-1]], NECK, -head_tilt * 0.5))
    # the belly over the feet stays level on the perch whatever the lean (it is where he sits)
    lean_f = {i: 1.0 for i in range(len(body_pts))}
    lean_f.update({11: 0.6, 12: 0.15, 13: 0.0, 14: 0.15, 15: 0.6})
    body = smooth([L([p], lean_f[i])[0] for i, p in enumerate(body_pts)], n=14)
    up, lo = BEAK_UP, BEAK_LO
    if gape_deg:
        up = _rot_about(BEAK_UP, GAPE, gape_deg * 0.3)
        lo = _rot_about(BEAK_LO, GAPE, -gape_deg * 0.7)
    up0, lo0 = smooth(up, n=8), smooth(lo, n=8)
    beak_up = _map_poly(up0, lambda p: L(Hd(p)))
    beak_lo = _map_poly(lo0, lambda p: L(Hd(p)))
    mouth = None
    if gape_deg:
        # the open mouth: the wedge between the mandibles, in front of the hinge
        gap = unary_union([up0, lo0]).convex_hull.difference(unary_union([up0, lo0]).buffer(0.01))
        gap = gap.difference(Point(*GAPE).buffer(0.55))
        pieces = [g for g in getattr(gap, "geoms", [gap]) if g.geom_type == "Polygon"]
        if pieces:
            m0 = max(pieces, key=lambda g: g.area).buffer(0.12).buffer(-0.12)
            mouth = _map_poly(m0, lambda p: L(Hd(p))).difference(unary_union([beak_up, beak_lo]))
    face = smooth(L(Hd(FACE)), n=10).intersection(body.buffer(0.01))

    wing = smooth(L(WING), n=10)
    rg = curve(L(WING_RED_GOLD), n=8)
    gold_edge = LineString(L(fringe(WING_GOLD_VALLEYS, 0.65, n=10, sweep=0.15)))
    flights = [curve(L(c), n=8) for c in WING_FLIGHTS]

    root = np.array([1.6, -0.8])

    def T(cl):
        if tail_len != 1.0:
            cl = [tuple(root + (np.asarray(p) - root) * np.array([1.0, tail_len])) for p in cl]
        cl = _rot_about(cl, root, -tail_bend) if tail_bend else cl
        return L(cl)

    def feather(spec):
        cl, w = spec
        cl = T(cl)
        b = blade(cl, w, n=12)
        tip = np.array(cl[-1])
        return b.union(Point(*tip).buffer(w[-1] / 2, 24))           # a rounded tip, not a cut end

    t_red = feather(TAIL_RED)
    t_blue = feather(TAIL_BLUE)
    tail = unary_union([t_red, t_blue]).buffer(0.05).buffer(-0.05)

    # feet (not leaned: they grip the level perch): each a dark hook of toes curling over its front
    def foot(x):
        """A dark foot: the short leg out of the belly feathers, toes hooked over the front of the perch."""
        return blade([(x + 0.35, -0.9), (x + 0.1, -0.25), (x - 0.35, 0.15), (x - 0.7, 0.6), (x - 0.68, 1.2),
                      (x - 0.4, 1.6)], [0.85, 0.78, 0.68, 0.58, 0.46, 0.32], n=8)

    feet_g = unary_union([foot(x) for x in feet]).buffer(0.03).buffer(-0.03)

    parts = {"body": body, "wing": wing, "beak_up": beak_up, "beak_lo": beak_lo, "tail": tail, "feet": feet_g}
    if mouth is not None and not mouth.is_empty:
        parts["mouth"] = mouth
    sil = unary_union(list(parts.values()))

    red_zone = Polygon(list(rg.coords) + [tuple(L([(6, -14)])[0]), tuple(L([(-4, -14)])[0])]).buffer(0)
    gold_zone = Polygon(list(gold_edge.coords) + [tuple(L([(6, -9)])[0]), tuple(L([(-4, -9)])[0])]).buffer(0)

    beaks = unary_union([beak_up, beak_lo])
    leads = [face.exterior.difference(beaks.buffer(-0.02)), beak_up.exterior, beak_lo.exterior,
             wing.exterior,
             rg.intersection(wing), gold_edge.intersection(wing)] + [f.intersection(wing) for f in flights]
    # the tail: the blue outer feathers' edge where they lie over the red central ones, and the tail's root
    under = unary_union([wing, body]).buffer(-0.02)
    leads += [t_blue.exterior.difference(under), t_red.exterior.difference(under).difference(t_blue.buffer(-0.02))]
    feet_vis = feet_g.difference(body)                                 # the legs vanish into the belly feathers
    leads = [l.difference(feet_vis.buffer(-0.02)) for l in leads]      # the toes are in front of everything
    leads += [feet_vis.boundary]
    g = feet_vis.buffer(-0.12)                                          # the toes are solid lead (dark, no glass)
    while not g.is_empty:
        leads += [g.boundary]
        g = g.buffer(-0.12)

    zones = {"face": face, "beak_up": beak_up, "beak_lo": beak_lo, "wing": wing,
             "wing_red": wing.intersection(red_zone), "wing_gold": wing.intersection(gold_zone).difference(red_zone),
             "tail_red": t_red.difference(t_blue).difference(wing), "tail_blue": t_blue.difference(wing),
             "feet": feet_vis, "body": body, "mouth": parts.get("mouth")}
    hc = L(Hd([(-0.6, -9.0)]))[0]
    marks = {"eye": (L(Hd([EYE]))[0], 0.42), "head_c": hc, "crown": L(Hd([(-0.65, -11.65)]))[0],
             "gape": L(Hd([GAPE]))[0], "lean": lean}
    return {"parts": parts, "leads": leads, "zones": zones, "marks": marks, "sil": sil}


def bird_role(Z, pt):
    """The glass of each piece of him, in heraldic colours: scarlet body (red), bare white face and pale upper
    mandible (clear), black lower mandible (dark), red mouth, wing banded red / gold / blue, the tail's outer
    feathers blue, anything else of him red. (The toes are solid lead, so "claws" panes hardly occur.)"""
    if Z["feet"].buffer(0.02).contains(pt):
        return "claws"
    if Z["mouth"] is not None and Z["mouth"].buffer(0.02).contains(pt):
        return "red"
    if Z["face"].contains(pt) or Z["beak_up"].buffer(0.02).contains(pt):
        return "clear"
    if Z["beak_lo"].buffer(0.02).contains(pt):
        return "dark"
    if Z["wing_red"].contains(pt):
        return "red"
    if Z["wing_gold"].contains(pt):
        return "gold"
    if Z["wing"].contains(pt):
        return "blue"
    if Z["tail_blue"].contains(pt):
        return "blue"
    return "red"


def beak_ridge(Z, M):
    """A painted line along the inside of the upper mandible's curve (the culmen), so the pale beak has form."""
    from medallion_lib import flat
    ridge = Z["beak_up"].buffer(-0.45).exterior.difference(Point(*M["gape"]).buffer(1.6))
    return sorted([g for g in flat(ridge) if g.length > 1.0], key=lambda g: -g.length)[:1]


def place(g, rot=0.0, s=1.0, dx=0.0, dy=0.0, mirror=False):
    """Rotate by rot degrees about the origin (his feet; + tips the head to the left), scale by s, mirror (to face
    right) and translate: every piece of him at once. Works on shapely geometry and on lists / dicts / points."""
    a = np.radians(-rot)
    ca, sa = np.cos(a), np.sin(a)
    m = -1.0 if mirror else 1.0

    def tf(geo):
        g2 = affinity.affine_transform(geo, [ca, -sa, sa, ca, 0, 0])
        return affinity.affine_transform(g2, [m * s, 0, 0, s, dx, dy])

    def tp(p):
        x, y = p
        x, y = ca * x - sa * y, sa * x + ca * y
        return (m * s * x + dx, s * y + dy)

    if g is None:
        return None
    if isinstance(g, dict):
        return {k: place(v, rot, s, dx, dy, mirror) for k, v in g.items()}
    if isinstance(g, list):
        return [place(v, rot, s, dx, dy, mirror) for v in g]
    if hasattr(g, "geom_type"):
        return tf(g)
    if isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], tuple):
        return (tp(g[0]), g[1] * s)
    if isinstance(g, tuple) and len(g) == 2:
        return tp(g)
    return g


def fan_angles(region, apex, a_start, a_end, w_min=9.0, w_max=16.0, step=1.0):
    """Angles (deg) of the edges of a fan of wedges from `apex` covering `region` from a_start to a_end, chosen so
    every piece the wedges cut out of the region stays fat (no slivers): a piece thinner than GOOD costs
    (GOOD - thinness)^2 and the cheapest path wins (thinness = 2 * area / perimeter). The same method as the
    rooster's dawn rays (copied here so this saint does not depend on another's file)."""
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


def snap(g):
    """Snap a scenery polygon to a 0.002 mm grid (keeps GEOS happy with touching curves), then drop the fixed
    precision model again: geometry that keeps it is buffered on that grid too, and the builder's lead buffer of
    a long ring can then come out filled solid (a flooded region with no pane left, which the audit can't see)."""
    import shapely
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)
