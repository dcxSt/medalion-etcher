"""Ezekiel the Bat: the one character both of his coins share.

A fruit bat (flying fox): a fox's face, seen from the front (long muzzle narrowing to a dark nose,
big dark eyes, big pointed ears), golden fur on his head and mantle, and the membranous wings whose
long finger bones are the leads (a bat's wing IS a Gothic window: the bones are the mullions, the
membrane between them the glass). The same head on both sides, only the eyes change:

  * head(P, mood): the head as one outline with its ears; mood "bored" (heavy lids, flat mouth:
    unimpressed) or "startled" (eyes wide open, mouth a small O).
  * hanging(P): front. Hanging upside down by his clawed feet, his wings wrapped round him like a
    cloak, the finger bones running down the cloak as leads, the thumb claws by his chin, his
    (upside-down) face peering out at the bottom.
  * flying(P): reverse. Erupting toward us with his wings spread wide: the arm bones and three
    long fingers fanning from the wrist to the scalloped trailing edge, a thumb claw at each wrist,
    a border band of tracery along the scallops (the wing's darker edge), his feet dangling.
  * textures: fur strokes, stone grain, hatching, dots (each side lays its membrane glass along
    the bones: down the cloak's lancets on the front, out from the wrist on the reverse).
  * helpers: Pose, smooth outlines, tapered blades, snap() (GEOS safety, then the grid dropped),
    solid fills, stars, and resolve() (from Philomena's coins: folds scenery slivers into their
    neighbours before the builder leads them).

Everything is in coin mm; both sides pin the builder's placement at about k = 1, offset 0.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat

MID = 17.5
C0 = np.array([17.5, 17.5])
HOLE = np.array([17.5, 8.6])


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def smooth(pts, n=14):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def snap(g):
    """Snap to a fine grid (GEOS stays happy) and then drop the grid again (see SKILL.md)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def polys_of(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [q for h in getattr(g, "geoms", []) for q in polys_of(h)]


def mirror(pts):
    return [(-x, y) for x, y in pts]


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
        self.Mi = np.linalg.inv(self.M)

    def p(self, pts):
        return np.atleast_2d(np.asarray(pts, float)) @ self.M.T + self.at

    def p1(self, pt):
        return tuple(self.p([pt])[0])

    def inv(self, pt):
        return (np.asarray(pt, float) - self.at) @ self.Mi.T

    def g(self, geom):
        M = self.M
        return affinity.affine_transform(geom, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], self.at[0], self.at[1]])


def blade(cl, widths, n=12):
    """A tapered blade along a smooth centreline; widths interpolated along its arc length."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-0.03)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys_of(g)]
        g = g.buffer(-step)
    return out


def star_shape(c, r, k=0.32, n=4, rot=-90):
    pts = []
    for i in range(2 * n):
        a = np.radians(rot + i * 180.0 / n)
        rr = r if i % 2 == 0 else r * k
        pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
    return Polygon(pts)


def wedge(hc, lo, hi, R=40.0):
    """A sky wedge from a centre between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 32))
    return Polygon([tuple(hc)] + [tuple(np.asarray(hc) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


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


def rays_about(reg, centre, count, minlen=0.2):
    c = np.asarray(centre, float)
    out = []
    for a in np.linspace(0, 2 * np.pi, count, endpoint=False):
        out += flat(LineString([c, c + 45 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
    return [l for l in out if l.length > minlen]


def strokes(reg, d, pa, pb, length, seed, curl=0.12, jitter=0.1, minlen=0.12):
    """Short fur strokes on a staggered grid, all lying along d (unit vector)."""
    if reg is None or reg.is_empty:
        return []
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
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


def grain(pane, seed=0, pitch=(0.72, 0.62), r=0.055, inset=0.25):
    """Sparse stone grain: tiny rings on a jittered grid."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    x0, y0, x1, y1 = pane.bounds
    rng = np.random.default_rng(int(abs(x0 * 100 + y0 * 37)) % 9999 + seed)
    out = []
    for j, y in enumerate(np.arange(y0 + 0.35, y1, pitch[1])):
        for x in np.arange(x0 + 0.3 + (pitch[0] / 2 if j % 2 else 0), x1, pitch[0]):
            p = Point(*(np.array([x, y]) + rng.uniform(-0.17, 0.17, 2)))
            if reg.contains(p):
                out.append(LineString(p.buffer(r, 6).exterior.coords))
    return out


# ---------------------------------------------------------------------------
# scenery clean-up (from Philomena's / Apollonia's coins): fold slivers into their neighbours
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
    for i, r in enumerate(regs):
        vis = r["poly"].intersection(avail)
        if vis.is_empty:
            continue
        for k in sorted(tree.query(vis)):
            if k > i:
                vis = vis.difference(polys_in[k])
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
# Ezekiel's head, seen from the front (local frame: between the eyes at the origin, y down,
# chin toward +y, ears toward -y; mm at s = 1)
# ---------------------------------------------------------------------------
HEAD_R = [
    (0.0, 2.2), (0.42, 2.08), (0.85, 1.7), (1.3, 1.1), (1.78, 0.45), (2.05, -0.3),   # chin, muzzle, cheek
    (2.0, -0.95), (1.9, -1.32),                                                       # temple, ear base (outer)
    (2.3, -1.95), (2.64, -2.75), (2.8, -3.45), (2.66, -3.92), (2.3, -3.78),             # ear: outer edge, tip
    (1.8, -3.1), (1.3, -2.3), (0.88, -1.72),                                          # ear: inner edge
    (0.42, -1.6), (0.0, -1.66),                                                       # crown
]
EAR_BASE = [(2.15, -1.05), (1.4, -1.38), (0.62, -1.92)]          # ear | crown (runs past the outline)
MUZZLE = [(1.55, 1.25), (0.95, 0.78), (0.42, 0.6), (0.0, 0.58)]   # the muzzle's top edge (mirrored)
EYE = (0.9, -0.28)
EYE_R = 0.47
NOSE = [(0.0, 1.12), (0.24, 1.14), (0.3, 1.3), (0.13, 1.45), (0.0, 1.5)]   # mirrored: a soft heart


def head(P, mood="bored"):
    """Ezekiel's head through pose P. Returns parts, leads, zones (named local-frame tests) and marks."""
    outline = smooth(P.p(HEAD_R + mirror(HEAD_R[-2:0:-1])), n=10)
    ear_base = [LineString(catmull(P.p(EAR_BASE), n=8)), LineString(catmull(P.p(mirror(EAR_BASE)), n=8))]
    muzzle = LineString(catmull(P.p(MUZZLE + mirror(MUZZLE[-2::-1])), n=8))
    leads = [l.intersection(outline.buffer(0.02)) for l in ear_base + [muzzle]]

    eyes, details = [], []
    for sg in (1, -1):
        e = np.array([sg * EYE[0], EYE[1]])
        if mood == "bored":
            # heavy lids: the eye's lower half shows under a straight lid; the lid itself a firm line
            cut = 0.06
            half = Point(*e).buffer(EYE_R, 48).intersection(
                Polygon([(e[0] - 2, e[1] + cut), (e[0] + 2, e[1] + cut), (e[0] + 2, e[1] + 2), (e[0] - 2, e[1] + 2)]))
            details += solid(P.g(half))
            lid = LineString([(e[0] - EYE_R - 0.12, e[1] + cut - 0.02), (e[0] + EYE_R + 0.12, e[1] + cut - 0.02)])
            details += solid(P.g(lid.buffer(0.1, cap_style=1)))
        else:
            # startled: the eye wide open, white all round a small pupil, brows raised
            ring = Point(*e).buffer(EYE_R + 0.12, 48)
            details += [LineString(P.g(ring).exterior.coords)]
            eyes.append((P.p1((e[0], e[1])), 0.24 * P.s))
    nose = smooth(NOSE + mirror(NOSE[-2:0:-1]), n=6)
    details += solid(P.g(nose))
    if mood == "bored":
        details += [LineString(P.p([(-0.42, 1.86), (0.42, 1.86)]))]
    else:
        details += [LineString(P.g(Point(0.0, 1.88).buffer(0.17, 16)).exterior.coords)]

    def zone(pt):
        q = P.inv((pt.x, pt.y))
        if q[1] < -1.0 and abs(q[0]) > 0.95 and (q[1] < -1.4 or abs(q[0]) > 1.6):
            return "ear"
        if q[1] > 0.6 and q[1] > 0.58 + 0.5 * max(abs(q[0]) - 0.4, 0) ** 1.4:
            return "muzzle"
        return "fur"

    return {"outline": outline, "leads": leads, "eyes": eyes, "details": details, "zone": zone, "P": P}


# ---------------------------------------------------------------------------
# front: hanging upside down, wrapped in his wings (local frame: the grip point between his feet
# on the underside of the perch at the origin, hanging toward +y; mm at s = 1)
# ---------------------------------------------------------------------------
CLOAK_R = [(0.0, 1.25), (0.75, 1.3), (1.45, 2.0), (2.25, 3.4), (2.9, 5.0), (3.28, 6.6), (3.22, 7.85),
           (2.8, 8.85), (2.05, 9.55), (1.0, 9.85), (0.0, 9.9)]
# one folded finger bone down each side of the cloak, from the top (by his feet) to the wrist on the
# outer edge low down: the cloak becomes four lancets
BONE_R = [(0.0, 1.27), (0.6, 2.2), (1.2, 3.6), (1.7, 5.2), (2.3, 6.6), (3.35, 7.7)]
WRIST = (3.22, 7.75)
HEAD_AT = (0.0, 9.3)


def hanging(P, head_s=1.03):
    cloak = smooth(P.p(CLOAK_R + mirror(CLOAK_R[-2:0:-1])), n=12)
    H = head(Pose(P.p1(HEAD_AT), angle=180, s=P.s * head_s), mood="bored")

    # legs: short and dark (thin: they etch solid), from the top of the cloak up to the perch
    legs = [blade(P.p([(sg * 0.78, 1.6), (sg * 0.76, 0.8), (sg * 0.72, -0.05)]), [0.44, 0.42, 0.4])
            for sg in (1, -1)]
    # toes: curled round the perch (painted solid over it: they are too thin to be glass)
    toes = [blade(P.p([(sg * 0.72, 0.05), (sg * 0.86, -0.55), (sg * 0.82, -1.15), (sg * 0.5, -1.62)]),
                  [0.55, 0.5, 0.4, 0.16]) for sg in (1, -1)]
    # thumbs: a small hooked claw at each wrist, by his cheeks
    thumbs = [blade(P.p([(sg * 3.05, 7.75), (sg * 3.55, 8.2), (sg * 3.7, 8.85)]), [0.44, 0.4, 0.18])
              for sg in (1, -1)]

    cloak_only = cloak.difference(H["outline"])
    leads = list(H["leads"])
    leads += [LineString(P.p([(0, 0.5), (0, 12)])).intersection(cloak_only.buffer(0.02))]
    for sg in (1, -1):
        leads.append(LineString(catmull(P.p([(sg * x, y) for x, y in BONE_R]), n=10)).intersection(cloak_only.buffer(0.02)))
    leads += [l for l in flat(H["outline"].exterior.intersection(cloak.buffer(-0.01)))]

    parts = [cloak, H["outline"]] + legs + thumbs
    return {"parts": parts, "head": H, "cloak": cloak, "cloak_only": cloak_only, "leads": leads,
            "wrists": [P.p1(WRIST), P.p1((-WRIST[0], WRIST[1]))], "legs": legs, "toes": toes, "thumbs": thumbs,
            "halo_c": H["P"].p1((0.0, -0.4)), "P": P}


# ---------------------------------------------------------------------------
# reverse: erupting toward us, wings flung wide (local frame: his chest at the origin, y down;
# mm at s = 1). Right wing given; the left is its mirror.
# ---------------------------------------------------------------------------
BODY_R = [(0.0, -2.55), (0.95, -2.35), (1.75, -1.5), (2.05, -0.2), (1.95, 1.2), (1.6, 2.4), (1.05, 3.25),
          (0.5, 3.6), (0.0, 3.7)]
SHOULDER = (1.75, -1.2)
ELBOW = (5.2, -2.3)
WRIST_F = (9.0, -8.6)
TIPS = {"d2": (10.8, -9.65), "d3": (14.35, -6.3), "d4": (12.7, -2.3), "d5": (8.7, 0.45)}
KNEE = (1.75, 2.35)                  # where the membrane meets his side, at the hip
LEADING = [(1.2, -2.0), (2.6, -3.3), (4.6, -5.2), (6.9, -7.3), WRIST_F]
TIP_EDGE = [WRIST_F, TIPS["d2"], (12.55, -9.15), (13.85, -7.85), TIPS["d3"]]
LEGS_R = [(1.0, 2.9), (1.55, 3.8), (1.95, 4.6)]
HEAD_F = (0.0, -4.55)


def _scallop(p, q, toward, depth, n=10):
    p, q, toward = np.asarray(p, float), np.asarray(q, float), np.asarray(toward, float)
    m = (p + q) / 2
    u = toward - m
    u /= np.linalg.norm(u)
    return catmull([tuple(p), tuple(m + u * depth), tuple(q)], n=n)


def flying(P, head_s=1.12, depths=(1.0, 1.25, 1.45)):
    """Ezekiel with his wings spread wide, startled. P maps the local frame (chest at the origin)."""
    def wing_pts():
        pts = list(LEADING) + TIP_EDGE[1:]
        sc = [_scallop(TIPS["d3"], TIPS["d4"], WRIST_F, depths[0]),
              _scallop(TIPS["d4"], TIPS["d5"], WRIST_F, depths[1]),
              _scallop(TIPS["d5"], KNEE, (4.0, -3.0), depths[2])]
        for s_ in sc:
            pts += [tuple(x) for x in s_[1:]]
        pts += [(1.4, 1.6), (1.6, 0.0)]
        return pts

    wr = wing_pts()
    wing_r = Polygon(catmull(wr[:len(LEADING) + 4], n=6).tolist() + wr[len(LEADING) + 4:]).buffer(0)
    wing_l = affinity.scale(wing_r, -1, 1, origin=(0, 0))
    wings = [P.g(wing_r), P.g(wing_l)]
    body = smooth(P.p(BODY_R + mirror(BODY_R[-2:0:-1])), n=10)
    H = head(Pose(P.p1(HEAD_F), s=P.s * head_s), mood="startled")
    legs = [blade(P.p([(sg * x, y) for x, y in LEGS_R]), [0.44, 0.42, 0.4]) for sg in (1, -1)]
    feet = []
    for sg in (1, -1):
        fx, fy = LEGS_R[-1]
        for k, dx in enumerate((-0.35, 0.0, 0.35)):
            feet.append(blade(P.p([(sg * (fx + dx * 0.4), fy - 0.1), (sg * (fx + dx), fy + 0.45),
                                   (sg * (fx + dx * 1.25 - 0.12), fy + 0.8)]), [0.3, 0.24, 0.1]))
    thumbs = [blade(P.p([(sg * WRIST_F[0], WRIST_F[1] + 0.2), (sg * (WRIST_F[0] - 0.25), WRIST_F[1] - 0.6),
                         (sg * (WRIST_F[0] - 0.75), WRIST_F[1] - 1.0)]), [0.44, 0.38, 0.16]) for sg in (1, -1)]

    leads = list(H["leads"])
    bones = []
    for sg, w in ((1, wings[0]), (-1, wings[1])):
        loc = lambda pts: P.p([(sg * x, y) for x, y in pts])
        for t in ("d3", "d4", "d5"):
            tip = np.asarray(TIPS[t])
            mid = (np.asarray(WRIST_F) + tip) / 2 + np.array([0.25, 0.25]) * (1 if t != "d3" else -1)
            bones.append(LineString(catmull(loc([WRIST_F, tuple(mid), tuple(tip + (tip - WRIST_F) * 0.06)]), n=8)))
        bones.append(LineString(catmull(loc([(0.9, -0.6), SHOULDER, ELBOW, (7.3, -5.6), WRIST_F]), n=8)))
    # tracery: a border band along the scalloped trailing edge of each big pane (the wing's darker edge)
    border, bands = [], []
    for sg in (1, -1):
        loc = lambda pts: P.p([(sg * x, y) for x, y in pts])
        for (a_, b_), d_ in zip((("d3", "d4"), ("d4", "d5"), ("d5", None)), depths):
            pa = np.asarray(TIPS[a_])
            pb = np.asarray(TIPS[b_]) if b_ else np.asarray(KNEE)
            to = np.asarray(WRIST_F) if b_ else np.array([4.0, -3.0])
            outer = _scallop(pa, pb, to, d_)
            inner = _scallop(pa, pb, to, d_ + 1.15)
            ext = np.vstack([inner[0] + (inner[0] - inner[1]) * 3, inner, inner[-1] + (inner[-1] - inner[-2]) * 3])
            border.append(LineString(loc(ext)))
            bands.append(Polygon(loc(np.vstack([outer, inner[::-1]]))).buffer(0))
    for b_ in bones:
        leads.append(b_.difference(H["outline"]).difference(body.buffer(-0.02)))
    leads += border
    # where the wings meet the body, and the head sits on it
    for w in wings:
        leads += flat(body.exterior.intersection(w.buffer(-0.01)).difference(H["outline"]))
    leads += flat(H["outline"].exterior.intersection(unary_union([body] + wings).buffer(-0.01)))
    parts = wings + [body, H["outline"]] + legs + thumbs
    return {"parts": parts, "wings": wings, "body": body, "head": H, "legs": legs, "feet": feet, "thumbs": thumbs,
            "leads": leads, "bones": bones, "border": border, "bands": bands, "wrists": [P.p1(WRIST_F), P.p1((-WRIST_F[0], WRIST_F[1]))],
            "halo_c": H["P"].p1((0.0, -1.2)), "P": P}
