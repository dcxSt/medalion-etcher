"""Philomena the Butterfly: the pieces both of her coins share.

Philomena spent the three days between Good Friday and Easter morning as a chrysalis hanging
from an olive twig in the garden near the tomb. The same character on both sides:

  * chrysalis(): Holy Saturday. Her chrysalis drawn like a jewel: a jade drop hanging from its
    black stalk, a band of gold pearls (the "crown" of a real chrysalis) under her sleeping face,
    the folded forewing showing faintly gold through the case, its veins leaded, the rings of
    her abdomen on her back. Halo centre and radius for the side to pass to the builder.
  * empty_chrysalis(): Easter morning. The same case, clear and hollow, split down the front.
  * butterfly(): Philomena on the wing, a swallowtail seen from above (symmetric): one outline
    for head, thorax and abdomen; forewings with a big discal cell, veins as leads and a black
    border band; hindwings with a band of lunules, a red eyespot and long solid tails; clubbed
    antennae (thin: they etch solid); a small smile.
  * olive_twig(), lily(), blade(): the garden's plants. The tomb: rock_facets() (Voronoi facets,
    each split by a ridge into a lit and a shadowed half), door_poly(), stone().
  * textures and helpers: hatching, dots, rings and rays about a point, stars, rock grain, bark,
    and resolve() (from Apollonia's coins: folds scenery slivers into their neighbours before the
    builder leads them).

Everything is in coin mm; both sides pin the builder's placement at about k = 1, offset 0.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import polygonize, unary_union, voronoi_diagram

from medallion_lib import catmull, flat

MID = 17.5
C0 = np.array([17.5, 17.5])
HOLE = np.array([17.5, 8.6])
Y_G = 27.0                      # the garden's level ground line (horizon at the foot of the tomb)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def smooth(pts, n=14):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def snap(g):
    return shapely.set_precision(g.buffer(0), 0.002)


def halves(ring_coords):
    """A closed ring as two open halves (no loose ends for the audit)."""
    ring = list(ring_coords)
    m = len(ring) // 2
    return [LineString(ring[:m + 1]), LineString(ring[m:])]


def polys_of(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [q for h in getattr(g, "geoms", []) for q in polys_of(h)]


class Pose:
    """local frame -> coin mm: optional mirror (x -> -x), turn `angle` degrees (counter-clockwise as
    seen on the coin), scale s, then move the origin to `at`."""

    def __init__(self, at, angle=0.0, s=1.0, mirror=False):
        self.at = np.asarray(at, float)
        self.s, self.mirror = s, mirror
        a = np.radians(angle)
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        M = np.diag([-1.0, 1.0]) if mirror else np.eye(2)
        self.M = (R @ M) * s

    def p(self, pts):
        return np.atleast_2d(np.asarray(pts, float)) @ self.M.T + self.at

    def p1(self, pt):
        return tuple(self.p([pt])[0])

    def g(self, geom):
        M = self.M
        return affinity.affine_transform(geom, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], self.at[0], self.at[1]])


def tapered(pts, w0, w1, n=10):
    """A tapered stem along a smooth centreline (width w0 -> w1), with a rounded tip."""
    c = catmull(pts, n=n)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = seg / seg[-1]
    w = w0 + (w1 - w0) * t
    tg = np.gradient(c, axis=0)
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nr = np.c_[-tg[:, 1], tg[:, 0]]
    left, right = c + nr * w[:, None] / 2, c - nr * w[:, None] / 2
    body = Polygon(np.vstack([left, right[::-1]])).buffer(0)
    return unary_union([body, Point(*c[-1]).buffer(w1 / 2, 16)]).buffer(0)


# ---------------------------------------------------------------------------
# the chrysalis (local frame: origin where the stalk meets the twig, y down, mm at s = 1)
# ---------------------------------------------------------------------------
# right side (her back), from the neck down to the tip; the left side (front, where the folded
# wing lies) bulges a little more. One smooth drop: narrow at the stalk, widest low, a soft point.
CHRY_RIGHT = [(0.42, 1.35), (1.2, 1.62), (2.05, 2.3), (2.74, 3.3), (3.28, 4.5), (3.72, 5.8),
              (4.03, 7.2), (4.12, 8.6), (3.88, 10.0), (3.32, 11.35), (2.52, 12.55), (1.56, 13.6), (0.64, 14.3)]
CHRY_LEFT = [(-0.7, 14.3), (-1.7, 13.6), (-2.72, 12.55), (-3.58, 11.35), (-4.18, 10.0), (-4.38, 8.6),
             (-4.26, 7.2), (-3.88, 5.8), (-3.36, 4.5), (-2.8, 3.3), (-2.08, 2.3), (-1.2, 1.62), (-0.42, 1.35)]
CHRY_TIP = (0.0, 14.55)
STALK = [(-0.22, -0.35), (0.22, -0.35), (0.2, 1.6), (-0.2, 1.6)]      # the cremaster (thin: it etches solid)
# the gold band (the monarch chrysalis's "crown"): bows down, seen from a little above
BAND_TOP = [(-4.6, 4.75), (-2.0, 5.1), (0.0, 5.2), (2.0, 5.1), (4.6, 4.75)]
BAND_BOT = [(-4.6, 5.85), (-2.0, 6.2), (0.0, 6.32), (2.0, 6.2), (4.6, 5.85)]
BAND_MID = [(-4.6, 5.3), (-2.0, 5.65), (0.0, 5.76), (2.0, 5.65), (4.6, 5.3)]
# the folded forewing, seen through the case: its edge, the discal cell and veins fanning from the root
PAD_EDGE = [(1.6, 5.9), (1.55, 7.6), (1.05, 9.4), (0.05, 10.9), (-1.35, 12.0), (-2.9, 12.55), (-4.6, 12.7)]
# the folded wing's veins run lengthwise, following its edge (the abdomen's rings run across)
PAD_VEINS = [
    [(0.25, 6.0), (0.2, 7.6), (-0.2, 9.1), (-1.1, 10.4), (-2.4, 11.3), (-4.8, 11.75)],
    [(-1.1, 6.0), (-1.15, 7.6), (-1.5, 8.8), (-2.35, 9.8), (-3.45, 10.4), (-4.8, 10.6)],
]
SEGMENTS = [
    [(1.0, 7.9), (2.5, 8.25), (4.4, 8.0)],
    [(0.45, 9.85), (2.2, 10.25), (4.3, 9.95)],
    [(-0.7, 11.45), (1.0, 11.85), (3.8, 11.55)],
    [(-3.4, 12.45), (-1.0, 13.1), (0.8, 13.15), (3.0, 12.7)],
]
FACE_C = (0.0, 3.55)
HALO_C, HALO_R = (0.0, 3.6), 3.95


def chrysalis(P):
    """Her chrysalis placed by Pose P. Returns geometry in coin mm."""
    case_l = smooth(CHRY_RIGHT + [CHRY_TIP] + CHRY_LEFT, n=12)
    stalk_l = Polygon(STALK)
    G = P.g
    band_l = Polygon(list(catmull(BAND_TOP, n=8)) + list(catmull(BAND_BOT, n=8))[::-1]).buffer(0).intersection(case_l)
    face_l = Polygon(list(catmull(BAND_TOP, n=8)) + [(4.6, -3), (-4.6, -3)]).buffer(0).intersection(case_l)
    below_l = case_l.difference(face_l).difference(band_l)
    pad_l = Polygon(list(catmull(PAD_EDGE, n=10)) + [(-4.6, 4.0), (1.55, 4.0)]).buffer(0).intersection(below_l)
    back_l = below_l.difference(pad_l)
    leads_l = [LineString(catmull(BAND_TOP, n=8)).intersection(case_l.buffer(0.02)),
               LineString(catmull(BAND_BOT, n=8)).intersection(case_l.buffer(0.02)),
               LineString(catmull(PAD_EDGE, n=10)).intersection(below_l.buffer(0.02))]
    leads_l += [LineString(catmull(v, n=8)).intersection(pad_l.buffer(0.02)) for v in PAD_VEINS]
    leads_l += [LineString(catmull(sg, n=8)).intersection(back_l.buffer(0.02)) for sg in SEGMENTS]
    leads = [g for l in leads_l for g in flat(G(l)) if g.length > 0.05]
    # her sleeping face: closed eyes (two soft arcs) and a small smile
    def arc(cx, cy, w, d):
        return LineString(P.p(catmull([(cx - w / 2, cy - d * 0.2), (cx, cy + d), (cx + w / 2, cy - d * 0.2)], n=8)))
    fx, fy = FACE_C
    details = [arc(fx - 0.85, fy, 0.75, 0.24), arc(fx + 0.85, fy, 0.75, 0.24), arc(fx, fy + 0.8, 0.6, 0.16)]
    return {
        "case": G(case_l), "stalk": G(stalk_l), "band": G(band_l), "face": G(face_l), "pad": G(pad_l),
        "back": G(back_l),
        "parts": [G(case_l), G(stalk_l)], "leads": leads, "details": details, "eyes": [],
        "halo_c": P.p1(HALO_C), "halo_r": HALO_R * P.s,
        "band_mid": LineString(P.p(catmull(BAND_MID, n=8))),
        "P": P,
    }


def chrysalis_role(C, pt):
    if C["band"].buffer(0.02).contains(pt):
        return "chry_band"
    if C["face"].buffer(0.02).contains(pt):
        return "chry_face"
    if C["pad"].buffer(0.02).contains(pt):
        return "chry_pad"
    return "chry_case"


# ---------------------------------------------------------------------------
# the olive twig (coin mm)
# ---------------------------------------------------------------------------
def leaf(base, ang_deg, L=4.0, w=1.3):
    """A narrow olive leaf from `base`, pointing ang_deg (0 = +x, positive = counter-clockwise on the coin)."""
    a = np.radians(ang_deg)
    d = np.array([np.cos(a), -np.sin(a)])
    n = np.array([-d[1], d[0]])
    b = np.asarray(base, float)
    pts = [b + d * u + n * v for u, v in [(-0.15, 0.0), (L * 0.25, w * 0.47), (L * 0.6, w * 0.42),
                                          (L * 0.88, w * 0.18), (L, 0.0), (L * 0.88, -w * 0.18),
                                          (L * 0.6, -w * 0.42), (L * 0.25, -w * 0.47)]]
    return smooth([tuple(p) for p in pts], n=8), LineString([b + d * 0.5, b + d * L * 0.8])


def olive_twig(path, w0, w1, leaves):
    """The twig along `path` (coin mm) with leaves: list of (base, angle, L, w)."""
    stem = tapered(path, w0, w1)
    lv, ribs = [], []
    for spec in leaves:
        p, r = leaf(*spec)
        lv.append(p)
        ribs.append(r)
    return {"stem": stem, "leaves": lv, "ribs": ribs,
            "leads": [g for p in lv for g in halves(p.exterior.coords)]}


# ---------------------------------------------------------------------------
# the tomb: faceted rock, the doorway, the round stone
# ---------------------------------------------------------------------------
ROCK_EDGE = [(-2.0, 13.2), (2.4, 13.0), (5.0, 13.4), (7.6, 14.3), (10.0, 15.6), (11.9, 17.4),
             (13.2, 19.8), (14.0, 22.6), (14.5, 25.0), (14.7, Y_G + 0.5)]
ROCK_SEEDS = [(4.4, 15.6), (10.6, 17.6), (2.6, 21.6), (13.2, 24.2)]
DOOR_C, DOOR_W, DOOR_TOP = 8.3, 8.4, 18.05
STONE_C, STONE_R = (8.1, 23.35), 3.6


def door_poly(only_above=None):
    """The arched doorway; only_above=y keeps just the part above y (where it shows round the stone)."""
    r = DOOR_W / 2
    cy = DOOR_TOP + r
    arc = [(DOOR_C + r * np.cos(t), cy - r * np.sin(t)) for t in np.linspace(0, np.pi, 40)]
    d = Polygon(arc + [(DOOR_C - r, Y_G + 0.6), (DOOR_C + r, Y_G + 0.6)]).buffer(0)
    if only_above is not None:
        d = d.intersection(box(-10, -10, 50, only_above))
    # on the left the doorway runs on behind the stone (and the rim): only its top and right side show,
    # the crescent ending square to the stone's edge
    a = np.radians(118)
    c = np.asarray(STONE_C)
    cut = Polygon([tuple(c), tuple(c + 20 * np.array([np.cos(a), -np.sin(a)])), (60, -40), (60, 60)])
    return d.intersection(cut)


def rock_poly():
    return Polygon(ROCK_EDGE + [(-2.0, Y_G + 0.5)]).buffer(0)


def rock_facets(skip=None):
    """The tomb's rock as facets: Voronoi cells round ROCK_SEEDS, each split by a ridge into a lit
    and a shadowed half. Returns [(poly, role)]."""
    wall = rock_poly()
    if skip is not None:
        wall = wall.difference(skip)
    cells = voronoi_diagram(MultiPoint(ROCK_SEEDS), envelope=box(-20, -20, 50, 50))
    out = []
    cells = sorted([c.intersection(wall) for c in cells.geoms], key=lambda c: (c.centroid.y if not c.is_empty else 0))
    for i, cell in enumerate(cells):
        for cp in polys_of(cell):
            if cp.area < 0.05:
                continue
            c = np.array(cp.centroid.coords[0])
            r = c - HOLE
            r /= np.linalg.norm(r)
            a = np.radians(30 if i % 2 else -26)
            d = np.array([r[0] * np.cos(a) - r[1] * np.sin(a), r[0] * np.sin(a) + r[1] * np.cos(a)])
            ridge = LineString([c - d * 30, c + d * 30])
            net = unary_union([cp.exterior, ridge.intersection(cp)])
            hs = [h for h in polygonize(net) if h.area > 0.01]
            nrm = np.array([-d[1], d[0]])
            for h in hs:
                hc = np.array(h.centroid.coords[0])
                lit = ((hc - c) @ nrm) * (nrm @ np.array([-0.6, -0.8])) > 0
                out.append((h, "rock_lit" if lit else "rock_shade"))
    return out


def stone(centre=STONE_C, r=STONE_R, rim=0.95):
    c = Point(*centre)
    disc = c.buffer(r, 128)
    face = c.buffer(r - rim, 128)
    return {"disc": disc, "face": face, "c": np.asarray(centre, float), "r": r}


# ---------------------------------------------------------------------------
# textures (mm)
# ---------------------------------------------------------------------------
def hatch_lines(reg, pitch, angle, minlen=0.15):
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


def dots(reg, pitch, r, seed=0, jitter=0.0, phase=0.4):
    if reg is None or reg.is_empty:
        return []
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = reg.bounds
    out = []
    for j, y in enumerate(np.arange(y0 + pitch * phase, y1, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0) + pitch * 0.3, x1, pitch):
            q = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            if reg.contains(Point(*q).buffer(r)):
                out.append(LineString(Point(*q).buffer(r, 8).exterior.coords))
    return out


def rings_about(reg, centre, pitch, r0=0.0, minlen=0.2):
    if reg is None or reg.is_empty:
        return []
    c = Point(*centre)
    dmax = max(np.hypot(x - centre[0], y - centre[1]) for g in polys_of(reg) for x, y in g.exterior.coords)
    dmin = max(c.distance(reg), r0)
    out = []
    for r in np.arange(np.ceil(dmin / pitch) * pitch, dmax, pitch):
        out += flat(c.buffer(r, 256).exterior.intersection(reg))
    return [l for l in out if l.length > minlen]


def rays_about(reg, centre, count, minlen=0.2):
    c = np.asarray(centre, float)
    out = []
    for a in np.linspace(0, 2 * np.pi, count, endpoint=False):
        out += flat(LineString([c, c + 45 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
    return [l for l in out if l.length > minlen]


def star_shape(c, r, k=0.32, n=4, rot=-90):
    pts = []
    for i in range(2 * n):
        a = np.radians(rot + i * 180.0 / n)
        rr = r if i % 2 == 0 else r * k
        pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
    return Polygon(pts)


def rock_shade(pane, flip=False, pitch=0.36):
    reg = pane.buffer(-0.08)
    return hatch_lines(reg, pitch, 125 if not flip else 55)


def rock_lit(pane, seed=0):
    reg = pane.buffer(-0.25)
    if reg.is_empty:
        return []
    x0, y0, x1, y1 = pane.bounds
    rng = np.random.default_rng(int(abs(x0 * 100 + y0 * 37)) + seed)
    out = []
    for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.62)):
        for x in np.arange(x0 + 0.3 + (0.36 if j % 2 else 0), x1, 0.72):
            p = Point(*(np.array([x, y]) + rng.uniform(-0.17, 0.17, 2)))
            if reg.contains(p):
                out.append(LineString(p.buffer(0.055, 6).exterior.coords))
    return out


def bark(pane, pitch=0.42, amp=0.12, wl=1.6, seed=2):
    """Olive bark: long wavy grain running up the trunk."""
    reg = pane.buffer(-0.1)
    if reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    out = []
    ys = np.linspace(y0 - 1, y1 + 1, 80)
    for i, x in enumerate(np.arange(x0 - 1, x1 + 1, pitch)):
        ph = i * 1.3
        line = LineString([(x + amp * np.sin(2 * np.pi * y / wl + ph), y) for y in ys])
        out += flat(line.intersection(reg))
    return [l for l in out if l.length > 0.3]


# ---------------------------------------------------------------------------
# scenery clean-up (from Apollonia's coins): fold slivers into their neighbours
# ---------------------------------------------------------------------------
def resolve(regs, avail, min_r=0.32, min_area=0.6, sticky=(), arm=0.36, frozen=(), thin_ok=()):
    """Clean up painter-ordered scenery regions so no sliver gets leaded.

    Works out the pieces that will actually show exactly as the builder will (each region clipped to
    avail, minus the regions painted after it), then hands thin arms and too-small pieces to the
    neighbour they share the longest edge with (same role preferred). Roles in `sticky` never absorb
    another role; roles in `frozen` are left exactly as drawn. Returns the original regions followed
    by a "patch" region on top for every piece that grew."""
    from shapely.strtree import STRtree
    polys_in = [r["poly"] for r in regs]
    tree = STRtree(polys_in)
    pieces = []
    avail_s = None
    for i, r in enumerate(regs):
        try:
            vis = r["poly"].intersection(avail)
        except Exception:
            if avail_s is None:
                avail_s = shapely.set_precision(avail.buffer(0), 0.002)
            vis = shapely.set_precision(r["poly"], 0.002).intersection(avail_s)
        if vis.is_empty:
            continue
        for k in sorted(tree.query(vis)):
            if k > i:
                try:
                    vis = vis.difference(polys_in[k])
                except Exception:
                    vis = shapely.set_precision(vis.buffer(0), 0.002).difference(shapely.set_precision(polys_in[k], 0.002))
        for q in polys_of(vis.buffer(0)):
            if q.area > 0.002:
                pieces.append([q, r, False])

    def neighbour(g, i, role, last_resort=False):
        best = None
        gb = g.buffer(0.05)
        for j, (q, r2, _) in enumerate(pieces):
            if j == i or q.is_empty or r2["role"] in frozen:
                continue
            if r2["role"] in sticky and r2["role"] != role and not last_resort:
                continue
            if not gb.intersects(q):
                continue
            a = gb.intersection(q.buffer(0.05)).area
            if a > 1e-4:
                key = (r2["role"] == role, a)
                if best is None or key > best[0]:
                    best = (key, j)
        return None if best is None else best[1]

    def grow(j, g):
        u = unary_union([pieces[j][0], g])
        if u.geom_type != "Polygon":
            u = unary_union([pieces[j][0], g.buffer(0.004, join_style=2)])
        pieces[j][0] = u
        pieces[j][2] = True

    def sweep():
        for i in range(len(pieces)):
            p, r, _ = pieces[i]
            if (r["role"] in sticky and r["role"] not in thin_ok) or r["role"] in frozen or p.is_empty:
                continue
            a_ = 0.3 if r["role"] in thin_ok else arm
            opened = p.buffer(-a_, join_style=2, mitre_limit=4).buffer(a_, join_style=2, mitre_limit=4).buffer(0)
            try:
                rest = p.difference(opened)
            except Exception:
                continue
            thin = [t for t in polys_of(rest) if t.area > 0.03 and not t.buffer(-0.01).is_empty]
            for t in thin:
                j = neighbour(t, i, r["role"])
                if j is None:
                    j = neighbour(t, i, r["role"], last_resort=True)
                if j is None:
                    continue
                grow(j, t)
                pieces[i][0] = pieces[i][0].difference(t)
        flatp = []
        for p, r, g in pieces:
            for q in polys_of(p):
                if q.area > 0.002:
                    flatp.append([q, r, g])
        pieces[:] = flatp

        def bad(p, role):
            if role in thin_ok:
                return p.area < min_area
            return p.area < min_area or p.buffer(-min_r).is_empty

        flags = [(bad(p, r["role"]) and r["role"] not in frozen) or p.area < 0.3 for p, r, _ in pieces]
        for _ in range(len(pieces)):
            moved = False
            for i in [i for i, f in enumerate(flags) if f]:
                p, r, _ = pieces[i]
                j = neighbour(p, i, r["role"])
                if j is None and p.area < 1.2:
                    j = neighbour(p, i, r["role"], last_resort=True)
                if j is None:
                    flags[i] = False
                    continue
                grow(j, p)
                flags[j] = bad(pieces[j][0], pieces[j][1]["role"])
                del pieces[i]
                del flags[i]
                moved = True
                break
            if not moved:
                break

    sweep()
    sweep()
    out = [dict(r) for r in regs]
    for p, r, g in pieces:
        if g:
            d = dict(r)
            d["poly"] = p
            d["patch"] = True
            out.append(d)
    return out


# ---------------------------------------------------------------------------
# Philomena herself: a swallowtail, seen from above with her wings spread
# (local frame: thorax centre at the origin, head toward -y, right wings at +x, mm at s = 1)
# ---------------------------------------------------------------------------
FORE_EDGE = [(0.7, -1.25), (2.4, -2.75), (4.6, -4.45), (7.0, -6.0), (9.0, -7.1), (10.2, -7.55), (10.75, -7.1),
             (10.7, -6.0), (10.35, -4.6), (9.85, -3.1), (9.25, -1.75), (8.6, -0.6), (8.0, 0.1),
             (6.3, 0.45), (4.2, 0.65), (2.3, 0.65), (0.85, 0.35)]
FORE_CELL = [[(0.3, -1.7), (2.4, -3.3), (4.8, -5.1)],            # the discal cell: its upper edge is the costa,
             [(5.55, -5.4), (5.9, -3.5), (6.4, -1.7)],             # its closing vein,
             [(6.4, -1.7), (4.2, -0.75), (2.0, 0.85)]]             # its lower edge, out to the inner margin
FORE_VEINS = [
    [(5.85, -3.9), (8.3, -5.4), (10.75, -6.95)],         # R: below the apex
    [(6.05, -2.9), (8.4, -3.7), (10.5, -4.75)],          # M
    [(6.3, -1.95), (8.2, -2.0), (9.8, -2.45)],           # Cu
]
FORE_BAND = [(7.45, -7.7), (8.35, -6.2), (8.2, -4.8), (7.85, -3.3), (7.35, -2.0), (6.8, -0.9), (6.2, 0.9)]
HIND_EDGE = [(0.75, -0.2), (2.8, -0.4), (5.0, -0.3), (6.7, 0.2), (7.55, 1.1), (7.4, 1.85), (7.65, 2.6),
             (7.2, 3.4), (7.15, 4.15), (6.55, 4.8), (6.3, 5.45), (5.75, 5.95), (5.3, 6.3),
             (4.85, 6.6), (4.3, 6.85), (3.55, 7.25), (2.75, 7.3), (2.0, 6.95), (1.45, 6.3),
             (1.05, 5.3), (0.8, 3.9), (0.68, 2.4), (0.6, 0.9)]
TAIL = [(5.25, 6.0), (5.6, 7.1), (6.1, 8.05), (6.65, 8.75)]          # the tail's centre line (it etches solid)
HIND_CELL = [[(0.5, -0.2), (2.6, -0.1), (4.5, 0.05)],             # top edge hidden under the forewing
             [(4.5, 0.05), (4.75, 1.4), (4.5, 2.7)],
             [(4.5, 2.7), (2.5, 2.6), (0.5, 2.05)]]
HIND_VEINS = [
    [(4.7, 1.7), (6.2, 2.15), (7.8, 2.6)],
    [(4.5, 2.65), (5.9, 3.45), (7.3, 4.15)],
    [(3.8, 2.65), (4.6, 4.0), (5.2, 5.7), (5.6, 7.1), (6.1, 8.05), (7.2, 9.4)],   # runs on down the (solid) tail

]
HIND_BAND = [(7.1, -0.3), (6.3, 1.2), (6.3, 2.5), (5.85, 3.7), (5.15, 4.7), (4.3, 5.3), (3.35, 5.6), (2.45, 5.35),
             (1.5, 4.6), (0.5, 4.1)]
EYESPOT = (2.25, 6.3, 0.85)
BODY_PTS = [(0.0, -3.3), (0.6, -3.12), (0.86, -2.55), (0.72, -2.05), (0.47, -1.82), (0.85, -1.3), (0.98, -0.45), (0.86, 0.45),
            (0.5, 1.05), (0.64, 1.8), (0.62, 3.2), (0.52, 4.6), (0.38, 5.9), (0.0, 7.1)]
BODY_PTS = BODY_PTS + [(-x, y) for x, y in BODY_PTS[-2:0:-1]]
ANTENNA = [(0.32, -3.15), (0.95, -3.82), (1.75, -4.38), (2.6, -4.8), (3.25, -5.02)]
B_HALO_C, B_HALO_R = (0.0, -2.45), 5.2


def butterfly(P, antenna=None):
    """Philomena on the wing, placed by Pose P. Returns geometry in coin mm.
    antenna: centre line of the right antenna (local), default ANTENNA."""
    ANT = ANTENNA if antenna is None else antenna
    def mir(pts):
        return [(-x, y) for x, y in pts]

    def side_pts(pts, side):
        return pts if side > 0 else mir(pts)

    body_l = smooth(BODY_PTS, n=10)
    wings_l, leads_l, cells_l, bands_l, tails_l = [], [], [], [], []
    for side in (1, -1):
        fw = smooth(side_pts(FORE_EDGE, side), n=10)
        hw = smooth(side_pts(HIND_EDGE, side), n=10)
        tail = tapered(side_pts(TAIL, side), 0.5, 0.5, n=8)
        tail = unary_union([tail, Point(*side_pts(TAIL, side)[-1]).buffer(0.34, 24)])
        hw = unary_union([hw, tail]).buffer(0.15).buffer(-0.15).difference(fw)    # the forewing lies on top
        wings_l += [("fore", side, fw), ("hind", side, hw)]
        tails_l.append(tail.difference(smooth(side_pts(HIND_EDGE, side), n=10)))
        for w, cell, veins, band in ((fw, FORE_CELL, FORE_VEINS, FORE_BAND), (hw, HIND_CELL, HIND_VEINS, HIND_BAND)):
            ls = [LineString(catmull(side_pts(c, side), n=8)) for c in cell]
            ls += [LineString(catmull(side_pts(v, side), n=8)) for v in veins]
            ls += [LineString(catmull(side_pts(band, side), n=10))]
            leads_l += [g for l in ls for g in flat(l.intersection(w.buffer(0.02)))]
            cl = list(catmull(side_pts(cell[0], side), n=8)) + list(catmull(side_pts(cell[1], side), n=8)) + \
                list(catmull(side_pts(cell[2], side), n=8))
            cells_l.append(Polygon(cl).buffer(0))
            bl = LineString(catmull(side_pts(band, side), n=10))
            from shapely.ops import split as _split
            parts_ = [g for g in _split(w, bl).geoms] if not w.is_empty else []
            root = Point(0.8 * side, 0.0)
            outer_ = [g for g in parts_ if g.distance(root) > 1.5]
            bands_l.append((w, unary_union(outer_) if outer_ else Polygon()))
        leads_l += flat(fw.exterior)
    ex, ey, er = EYESPOT
    eyes_l = [Point(ex, ey).buffer(er, 48), Point(-ex, ey).buffer(er, 48)]
    leads_l += [g for e in eyes_l for g in halves(e.exterior.coords)]
    ant_l = [tapered(ANT, 0.3, 0.3), tapered(mir(ANT), 0.3, 0.3)]
    # the clubs: the last stretch of each antenna swells into a solid knob
    tip_d = np.subtract(ANT[-1], ANT[-2])
    tip_a = np.degrees(np.arctan2(-tip_d[1], tip_d[0]))
    clubs_l = [affinity.rotate(affinity.scale(Point(*ANT[-1]).buffer(1, 24), 0.62, 0.235), tip_a, origin=ANT[-1]),
               affinity.rotate(affinity.scale(Point(*mir(ANT)[-1]).buffer(1, 24), 0.62, 0.235), 180 - tip_a,
                               origin=mir(ANT)[-1])]
    body_out = body_l.buffer(0.03)
    leads_l = [g for l in leads_l for g in flat(l.difference(body_out))]
    leads_l += halves(body_l.exterior.coords)
    leads_l += [LineString([(-1.2, -1.82), (1.2, -1.82)]).intersection(body_l),       # head | thorax
                LineString([(-1.2, 1.02), (1.2, 1.02)]).intersection(body_l)]         # thorax | abdomen
    G = P.g
    return {
        "P": P,
        "body": G(body_l), "wings": [(k, sd, G(w)) for k, sd, w in wings_l],
        "cells": [G(c) for c in cells_l], "eyespots": [G(e) for e in eyes_l],
        "eyes_c": [P.p1((ex, ey)), P.p1((-ex, ey))],
        "borders": [G(b) for _, b in bands_l],
        "tails": [G(t) for t in tails_l],
        "ants": [G(a) for a in ant_l] + [G(c) for c in clubs_l],
        "parts": [G(body_l)] + [G(w) for _, _, w in wings_l] + [G(a) for a in ant_l] + [G(c) for c in clubs_l],
        "leads": [G(l) for l in leads_l],
        "head_c": P.p1((0.0, -2.45)),
        "head": G(Polygon([(-2, -1.82), (2, -1.82), (2, -5), (-2, -5)]).intersection(body_l)),
        "thorax": G(Polygon([(-2, -1.82), (2, -1.82), (2, 1.02), (-2, 1.02)]).intersection(body_l)),
        "abdomen": G(Polygon([(-2, 1.02), (2, 1.02), (2, 9), (-2, 9)]).intersection(body_l)),
        "beyes": [(P.p1((0.36, -2.62)), 0.17 * P.s), (P.p1((-0.36, -2.62)), 0.17 * P.s)],
        # she is awake now: a small smile under her eyes
        "bsmile": LineString(P.p(catmull([(-0.3, -2.3), (0.0, -2.12), (0.3, -2.3)], n=6))),
        "halo_c": P.p1(B_HALO_C), "halo_r": B_HALO_R * P.s,
        "avoid": [LineString(P.p(ANT)), LineString(P.p(mir(ANT)))],
    }


# ---------------------------------------------------------------------------
# Easter lilies: a trumpet (open) or a closed bud on a leafy stem
# (local frame: the flower's base at the origin, pointing along +x, mm at s = 1)
# ---------------------------------------------------------------------------
TRUMPET = [(0.0, -0.38), (1.2, -0.43), (2.3, -0.6), (3.2, -1.0), (3.85, -1.55), (4.2, -2.2), (4.12, -2.9),
           (4.6, -2.8), (5.0, -2.35), (5.15, -1.8), (5.02, -1.22), (5.5, -0.95), (6.1, -0.5), (6.7, 0.0),
           (6.1, 0.5), (5.5, 0.95), (5.02, 1.22), (5.15, 1.8), (5.0, 2.35), (4.6, 2.8), (4.12, 2.9),
           (4.2, 2.2), (3.85, 1.55), (3.2, 1.0), (2.3, 0.6), (1.2, 0.43), (0.0, 0.38)]
TRUMPET_LEADS = [[(2.75, -0.05), (4.0, -0.55), (5.02, -1.22)], [(2.75, 0.05), (4.0, 0.55), (5.02, 1.22)]]
BUD = [(0.0, -0.33), (1.1, -0.4), (2.2, -0.62), (3.1, -0.74), (3.75, -0.62), (4.2, -0.32), (4.6, 0.0),
       (4.2, 0.32), (3.75, 0.62), (3.1, 0.74), (2.2, 0.62), (1.1, 0.4), (0.0, 0.33)]


def lily(base, ang_deg, s=1.0, bud=False, tepal_leads=True):
    """A lily flower (or bud) whose base sits at `base` (coin mm), pointing ang_deg (CCW on the coin).
    tepal_leads=False keeps a small trumpet as one pane (its outer tepals would be slivers)."""
    P = Pose(base, angle=ang_deg, s=s)
    if bud:
        poly = P.g(Polygon(catmull(BUD, n=6)).buffer(0))
        return {"poly": poly, "leads": [], "throat": None, "P": P}
    poly = P.g(Polygon(catmull(TRUMPET, n=3)).buffer(0.06).buffer(-0.06))
    leads = [g for l in TRUMPET_LEADS for g in flat(P.g(LineString(catmull(l, n=8))).intersection(poly.buffer(0.02)))] \
        if tepal_leads else []
    stamens = [P.g(LineString(catmull([(5.4, -1.05), (6.2, -1.25), (6.95, -1.55)], n=6))),
               P.g(LineString(catmull([(5.4, 1.05), (6.25, 1.25), (7.0, 1.5)], n=6)))]
    anthers = [(P.p1((7.0, -1.58)), 0.15 * s), (P.p1((7.05, 1.53)), 0.15 * s)]
    tube = None
    return {"poly": poly, "leads": leads, "stamens": stamens, "anthers": anthers, "tube": tube, "P": P}


def blade(base, ang_deg, L, w, bend=0.0):
    """A long narrow leaf (lily leaf) from base, pointing ang_deg, bending by `bend` (deg) along its length."""
    b = np.asarray(base, float)
    # centre line by integrating the bending direction
    c = [b]
    for t in np.linspace(0, 1, 12)[1:]:
        a = np.radians(ang_deg + bend * t)
        c.append(c[-1] + (L / 11) * np.array([np.cos(a), -np.sin(a)]))
    c = np.array(c)
    tg = np.gradient(c, axis=0)
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nr = np.c_[-tg[:, 1], tg[:, 0]]
    ts = np.linspace(0, 1, len(c))
    wid = w * np.sin(np.pi * (0.5 + 0.5 * ts)) ** 0.75 * (0.75 + 0.25 * np.sin(np.pi * np.clip(ts * 1.4, 0, 1)))
    wid[-1] = 0.0
    left, right = c + nr * wid[:, None] / 2, c - nr * wid[:, None] / 2
    return Polygon(np.vstack([left, right[::-1]])).buffer(0), LineString(c)


# ---------------------------------------------------------------------------
# the empty chrysalis (Easter morning): the case split open at the bottom, clear and hollow
# ---------------------------------------------------------------------------
# the split down her front: a dark opening from under the band to the tip, its edges torn
SPLIT_L = [(0.0, 6.6), (-0.55, 7.6), (-1.05, 8.9), (-1.45, 10.3), (-1.7, 11.7), (-1.75, 13.0), (-1.45, 14.7)]
SPLIT_R = [(0.0, 6.6), (0.6, 7.7), (1.1, 9.0), (1.5, 10.4), (1.75, 11.8), (1.8, 13.1), (1.5, 14.7)]


def empty_chrysalis(P):
    """The same case after she has gone: clear and hollow, split open down its front."""
    case_l = smooth(CHRY_RIGHT + [CHRY_TIP] + CHRY_LEFT, n=12)
    gap_l = Polygon(list(catmull(SPLIT_L, n=6)) + list(catmull(SPLIT_R, n=6))[::-1]).buffer(0).intersection(case_l)
    G = P.g
    shell = G(case_l)
    stalk = G(Polygon(STALK))
    band = G(Polygon(list(catmull(BAND_TOP, n=8)) + list(catmull(BAND_BOT, n=8))[::-1]).buffer(0)).intersection(shell)
    leads_l = halves(gap_l.exterior.coords)
    leads_l += [LineString(catmull(sg, n=8)).intersection(case_l.difference(gap_l).buffer(0.02))
                for sg in [[(1.0, 9.2), (2.6, 9.55), (4.6, 9.3)], [(-1.0, 9.2), (-2.6, 9.55), (-4.6, 9.3)]]]
    leads = [g for l in leads_l for g in flat(G(l.intersection(case_l.buffer(0.02))))]
    # the crown band is painted on the empty case (no leads: it is clear, thin, hollow now)
    painted = [G(LineString(catmull(BAND_TOP, n=8)).intersection(case_l.buffer(-0.15))),
               G(LineString(catmull(BAND_BOT, n=8)).intersection(case_l.buffer(-0.15)))]
    return {"shell": shell, "stalk": stalk, "band": band, "parts": [shell, stalk], "leads": leads, "painted": painted,
            "gap": G(gap_l), "band_mid": LineString(P.p(catmull(BAND_MID, n=8))), "P": P}
