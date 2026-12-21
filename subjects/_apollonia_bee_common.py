"""Apollonia the Honeybee: the one character both of her coins share.

A worker honeybee in profile, in flight, drawn big: one continuous outline for head,
fuzzy thorax and striped abdomen (pinched at the neck and the waist; gold and black bands
split by leads that bow round the body); a black head with one big white eye and its
pupil; elbowed antennae; two raised wings on the near side whose veins are the leads (a
bee's wing IS a stained-glass window: basal cells, submarginals, the lancet marginal cell,
the discoidal cell, open membrane at the tip); three jointed legs thin enough that the
outline lead fills them solid, the hind one with its pollen basket. Her halo is painted by
each side (halo_regions / inside the subject) so its fragments can be tidied.

Everything is built in a local frame (thorax centre at the origin, facing +x, y down,
units ~ mm at s=1) and mapped onto the coin by a Pose (move, turn, scale, mirror).
Poses: "carry" (front: flying up, a drop of honey under her chin) and "buzz" (reverse:
diving at the grapes, legs tucked, wings swept back).

Also here: resolve(), the scenery clean-up both sides use (folds slivers and thin arms of
scenery pieces into their neighbours before the builder leads them).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat


def smooth(pts, n=14):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def halves(ring_coords):
    """A closed ring as two open halves (no loose ends for the audit)."""
    ring = list(ring_coords)
    m = len(ring) // 2
    return [LineString(ring[:m + 1]), LineString(ring[m:])]


class Pose:
    """local bee frame -> coin mm: optional mirror (x -> -x), turn `angle` degrees
    (positive = nose up, as seen on the coin), scale s, then move the origin to `at`."""

    def __init__(self, at, angle=0.0, s=1.0, mirror=False):
        self.at = np.asarray(at, float)
        self.s, self.mirror = s, mirror
        a = np.radians(angle)
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])     # nose-up turn, y down
        M = np.diag([-1.0, 1.0]) if mirror else np.eye(2)
        self.M = (R @ M) * s

    def p(self, pts):
        return np.atleast_2d(np.asarray(pts, float)) @ self.M.T + self.at

    def p1(self, pt):
        return tuple(self.p([pt])[0])

    def g(self, geom):
        M = self.M
        return affinity.affine_transform(geom, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], self.at[0], self.at[1]])


# ---------------------------------------------------------------------------
# the body: head + thorax + abdomen, ONE outline (local frame)
# ---------------------------------------------------------------------------
BODY_PTS = [
    (-2.45, -0.75),                                                        # waist, top
    (-2.05, -1.95), (-1.05, -2.68), (0.3, -2.85), (1.6, -2.4), (2.5, -1.45),  # over the thorax
    (3.0, -1.1),                                                           # neck, top
    (3.45, -1.95), (4.5, -2.6), (5.75, -2.45), (6.65, -1.55), (7.05, -0.25),   # crown -> brow -> face
    (6.95, 1.05), (6.35, 2.1), (5.3, 2.6), (4.15, 2.4), (3.35, 1.75),      # face -> chin -> jaw
    (3.0, 1.3),                                                            # neck, below
    (2.35, 2.1), (1.2, 2.7), (0.0, 2.85), (-1.3, 2.5), (-2.1, 1.7),        # under the thorax
    (-2.55, 0.95),                                                         # waist, below
    (-3.25, 2.35), (-4.8, 3.35), (-6.8, 3.7), (-8.8, 3.3), (-10.45, 2.3),   # belly of the abdomen
    (-11.5, 1.15), (-11.85, 0.35),                                         # tail end
    (-11.45, -0.55), (-10.3, -1.75), (-8.6, -2.7), (-6.6, -3.0), (-4.7, -2.55), (-3.3, -1.65),
]
NECK = [(3.15, -2.6), (2.9, 0.0), (3.2, 2.6)]           # head | thorax lead (runs past the outline)
WAIST = [(-2.2, -2.6), (-2.6, 0.1), (-2.35, 2.6)]        # thorax | abdomen
# abdomen segment boundaries: arcs bowing rearward, each running past the outline
STRIPES = [
    [(-3.9, -3.5), (-4.55, 0.3), (-3.75, 4.2)],
    [(-5.55, -3.6), (-6.25, 0.3), (-5.45, 4.3)],
    [(-7.2, -3.5), (-7.9, 0.3), (-7.1, 4.2)],
    [(-8.75, -3.2), (-9.45, 0.3), (-8.7, 3.9)],
    [(-10.15, -2.6), (-10.75, 0.4), (-10.1, 3.1)],
]
STRIPE_ROLES = ["band_gold", "band_dark", "band_gold", "band_dark", "band_gold", "band_dark"]
EYE_C, EYE_R = (4.85, -0.55), (1.0, 1.32)               # compound eye: centre, radii (an upright oval)
HALO_C, HALO_R = (4.75, -0.3), 4.3      # her halo (painted as scenery by each side, see halo_regions)

# ---------------------------------------------------------------------------
# wings: built in their own frame (u along the wing from the root, v across it,
# leading edge at v > 0, toward the head), then hinged at the root on the thorax
# ---------------------------------------------------------------------------
FORE = {
    "edge": [(0.0, 0.35), (1.2, 0.95), (3.0, 1.6), (5.2, 2.0), (7.4, 2.0), (9.2, 1.5), (10.4, 0.6),
             (10.8, -0.5), (10.4, -1.6), (9.3, -2.4), (7.6, -2.75), (5.7, -2.7), (3.9, -2.25), (2.3, -1.5),
             (1.0, -0.8), (0.2, -0.4)],
    # straight veins with angular cells, as on a real forewing: two long basal cells, a row of
    # submarginal cells under the leading edge ending in the lancet-shaped marginal cell, the
    # discoidal cell below them, and the open membrane round the tip
    "veins": [
        [(-0.6, 0.0), (3.6, 0.15)],                                   # basal vein
        [(3.35, 2.7), (3.6, 0.15), (3.15, -3.2)],                     # basal cross vein
        [(3.6, 0.15), (6.4, 0.55), (8.5, 1.05), (10.1, 2.0)],         # under the submarginal + marginal cells
        [(6.2, 2.8), (6.4, 0.55)],                                    # submarginal | marginal
        [(3.6, 0.15), (5.9, -1.25), (6.4, 0.55)],                     # the discoidal cell
        [(5.9, -1.25), (6.35, -3.5)],                                 # splits the trailing membrane
    ],
}
HIND = {
    "edge": [(0.0, 0.3), (1.4, 0.7), (3.2, 1.05), (5.0, 1.1), (6.4, 0.75), (7.1, -0.05), (6.9, -0.9),
             (6.0, -1.55), (4.5, -1.85), (2.9, -1.7), (1.4, -1.15), (0.3, -0.45)],
    "veins": [
        [(-0.6, 0.0), (3.3, -0.1)],
        [(3.15, 1.7), (3.3, -0.1), (3.0, -2.5)],
        [(3.3, -0.1), (5.2, 0.4), (6.1, 1.6)],
    ],
}


def wing(spec, root, ang_deg, scale=1.0):
    """A wing hinged at `root` (local bee frame), pointing ang_deg (0 = straight back, 90 = straight up)."""
    a = np.radians(ang_deg)
    d = np.array([-np.cos(a), -np.sin(a)])                  # along the wing (back / up)
    n = np.array([-d[1], d[0]])                              # across it, toward the head
    if n[0] < 0:
        n = -n
    r = np.asarray(root, float)

    def W(pts):
        return [tuple(r + scale * (u * d + v * n)) for u, v in pts]

    poly = smooth(W(spec["edge"]), n=10)
    veins = [LineString(catmull(W(v), n=8)) for v in spec["veins"]]
    return poly, veins


# ---------------------------------------------------------------------------
# legs: jointed, thin (they fill solid with lead)
# ---------------------------------------------------------------------------
def jointed(pts, widths):
    pts = [np.asarray(p, float) for p in pts]
    out = []
    for (a, wa), (b, wb) in zip(zip(pts[:-1], widths[:-1]), zip(pts[1:], widths[1:])):
        dd = b - a
        nn = np.array([-dd[1], dd[0]]) / np.linalg.norm(dd)
        out.append(Polygon([a + nn * wa / 2, b + nn * wb / 2, b - nn * wb / 2, a - nn * wa / 2]))
    for p, w in zip(pts, widths):
        out.append(Point(*p).buffer(w / 2, 16))
    return unary_union(out).buffer(0)


POSES = {
    # front: flying up out of the ribcage, a drop of honey held under her chin by a front leg
    "carry": dict(
        fore=(0.05, -2.2, 64.0), hind=(-1.85, -1.55, 31.0),
        legs={
            "front": [(1.9, 1.9), (3.2, 3.45), (5.0, 3.6), (6.1, 3.35)],
            "mid": [(0.2, 2.6), (0.6, 4.0), (-0.35, 5.05), (-0.6, 5.85)],
            "hind": [(-1.4, 2.2), (-2.4, 3.8), (-4.4, 4.9), (-5.6, 5.55)],
        },
        pollen=(-3.4, 4.35, 1.15, 0.72),
        carry=(6.35, 4.75),
    ),
    # reverse: buzzing in at the grapes, legs tucked, wings swept back (they rise into the shoulder)
    "buzz": dict(
        fore=(0.05, -2.2, 44.0), hind=(-1.85, -1.55, 17.0),
        legs={                                                          # folded up for flight
            "front": [(1.9, 1.9), (3.1, 3.7), (4.4, 4.6), (5.75, 4.75)],     # reaching for the grapes
            "mid": [(0.2, 2.6), (0.5, 3.9), (-0.2, 5.0), (-0.4, 5.7)],
            "hind": [(-1.4, 2.2), (-2.4, 4.0), (-4.4, 5.5), (-5.6, 6.1)],
        },
        pollen=(-3.4, 4.75, 1.15, 0.72),
        carry=None,
    ),
}

ANTENNA = [(5.9, -2.2), (6.5, -3.8), (8.3, -4.75), (9.3, -4.85)]


def make_bee(pose, P, leg_w=0.36):
    """Apollonia placed by Pose P. Returns geometry in coin mm.

    leg_w: leg (and antenna) width in local units. Kept so that on the coin a limb is narrower than
    the 0.45 mm outline lead (it etches solid). Where a limb crosses another part of the subject it is
    edged by two 0.3 mm leads instead, so there it must stay under ~0.3 mm on the coin."""
    S = POSES[pose]
    body_l = smooth(BODY_PTS, n=12)
    # the wings (near side): forewing in front of the hindwing
    fw, fv = wing(FORE, S["fore"][:2], S["fore"][2])
    hw, hv = wing(HIND, S["hind"][:2], S["hind"][2])
    hw = hw.difference(fw)
    wings_l = [fw, hw]
    # legs and antenna (thin: they etch as solid strokes)
    legs_l = []
    for k, pts in S["legs"].items():
        w = [leg_w * 1.15] + [leg_w] * (len(pts) - 1)       # even width: the lead fill packs it solid
        legs_l.append(jointed(pts, w))
    ant_l = jointed(ANTENNA, list(np.array([0.38, 0.36, 0.34, 0.36]) * leg_w / 0.36))
    sting_l = Polygon([(-11.6, 0.05), (-12.75, 0.55), (-11.65, 0.75)]).buffer(0)
    px, py, prx, pry = S["pollen"]
    tib = np.subtract(S["legs"]["hind"][2], S["legs"]["hind"][1])
    pollen_l = affinity.rotate(affinity.scale(Point(px, py).buffer(1.0, 40), prx, pry),
                               np.degrees(np.arctan2(tib[1], tib[0])), origin=(px, py))
    carry_l = None
    if S.get("carry"):
        cx, cy = S["carry"]
        carry_l = smooth([(cx, cy - 1.45), (cx + 0.55, cy - 0.35), (cx + 0.95, cy + 0.45), (cx + 0.75, cy + 1.15),
                          (cx, cy + 1.45), (cx - 0.75, cy + 1.15), (cx - 0.95, cy + 0.45), (cx - 0.55, cy - 0.35)],
                         n=10)

    eye_l = affinity.scale(Point(*EYE_C).buffer(1.0, 48), EYE_R[0], EYE_R[1])
    G = P.g
    eye = G(eye_l)
    body = G(body_l)
    wings = [G(w) for w in wings_l]
    legs = [G(l) for l in legs_l]
    ant = G(ant_l)
    sting = G(sting_l)
    pollen = G(pollen_l)
    carry = G(carry_l) if carry_l is not None else None

    # leads (local, then mapped), each clipped to its own part
    wings_u = unary_union(wings_l)
    body_in = body_l.buffer(0.02).difference(wings_u.buffer(-0.02))      # the wings lie in front of the body
    leads_l = [LineString(catmull(NECK, n=8)).intersection(body_in),
               LineString(catmull(WAIST, n=8)).intersection(body_in)]
    abd_l = Polygon([(-2.2, -9.0)] + list(catmull(WAIST, n=8)) + [(-2.35, 9.0), (-20, 9.0), (-20, -9.0)]).buffer(0).intersection(body_l)
    abd_in = abd_l.buffer(0.02).difference(wings_u.buffer(-0.02))
    leads_l += [LineString(catmull(st, n=8)).intersection(abd_in) for st in STRIPES]
    leads_l += halves(eye_l.exterior.coords)
    # the wings lie in front: their outline where they cross the body or each other, and the veins
    leads_l += flat(fw.exterior) + flat(hw.exterior)
    for v in fv:
        leads_l.append(v.intersection(fw.buffer(0.02)))
    for v in hv:
        leads_l.append(v.intersection(hw.buffer(0.02)))
    leads_l += flat(pollen_l.exterior)
    if carry_l is not None:
        leads_l += flat(carry_l.exterior)
    leads = [G(l) for l in leads_l if not l.is_empty]

    parts = [body] + wings + legs + [ant, sting, pollen] + ([carry] if carry is not None else [])
    # zones for role_of (coin mm)
    head = G(Polygon([(3.15, -9.0)] + list(catmull(NECK, n=8)) + [(3.2, 9.0), (12, 9.0), (12, -9.0)]).buffer(0)).intersection(body)
    abdomen = G(Polygon([(-2.2, -9.0)] + list(catmull(WAIST, n=8)) + [(-2.35, 9.0), (-20, 9.0), (-20, -9.0)]).buffer(0)).intersection(body)
    thorax = body.difference(head).difference(abdomen)
    bands = []
    ext = lambda c: np.vstack([[c[0] + (0, -6)], c, [c[-1] + (0, 6)]])
    cuts = [ext(catmull(WAIST, n=8))] + [ext(catmull(s, n=8)) for s in STRIPES] + [np.array([(-20, -9), (-20, 9)])]
    for a_, b_ in zip(cuts[:-1], cuts[1:]):
        bands.append(G(Polygon(list(a_) + list(b_)[::-1]).buffer(0)))
    pupil = P.p1((EYE_C[0] + 0.32, EYE_C[1] - 0.3))
    smile = LineString(P.p(catmull([(5.75, 1.25), (6.2, 1.6), (6.7, 1.4)], n=6)))
    return {
        "P": P, "body": body, "wings": wings, "legs": legs, "ant": ant, "sting": sting, "pollen": pollen,
        "carry": carry, "eye": eye, "head": head, "thorax": thorax, "abdomen": abdomen, "bands": bands,
        "parts": parts, "leads": leads,
        "eyes": [(pupil, 0.5 * P.s)],
        "details": [],
        "halo_c": P.p1(HALO_C),
        "halo_r": HALO_R * P.s,
        "thorax_c": P.p1((0.0, 0.0)),
        "fur_c": P.p1((5.5, -0.6)),            # fur is combed back from here
        "avoid": [LineString(P.p(ANTENNA))] + [LineString(P.p(v)) for v in S["legs"].values()],
    }


def bee_role(B, pt):
    """Role of a glass piece (pt in coin mm)."""
    if B["carry"] is not None and B["carry"].buffer(0.02).contains(pt):
        return "honey"
    if B["pollen"].buffer(0.02).contains(pt):
        return "pollen"
    for w in B["wings"]:
        if w.buffer(0.02).contains(pt):
            return "wing"
    if B["eye"].contains(pt):
        return "eye"
    if B["head"].buffer(0.02).contains(pt):
        return "bee_head"
    for band, role in zip(B["bands"], STRIPE_ROLES):
        if band.contains(pt):
            return role
    return "fuzz"


# ---------------------------------------------------------------------------
# her textures (all in mm), keyed by the roles bee_role() returns
# ---------------------------------------------------------------------------
def hatch_lines(reg, pitch, angle):
    """Parallel lines across a region (mm)."""
    if reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for k in np.arange(-R, R, pitch):
        out += flat(LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg))
    return [l for l in out if l.length > 0.15]


def dots(reg, pitch, r, seed=0, jitter=0.0):
    if reg.is_empty:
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


def fur(reg, centre, pitch=0.5, length=0.34, seed=1):
    """Fuzz: short strokes combed outward from `centre`, on a jittered grid."""
    if reg.is_empty:
        return []
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = reg.bounds
    c = np.asarray(centre, float)
    out = []
    for j, y in enumerate(np.arange(y0 + 0.2, y1, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0) + 0.1, x1, pitch):
            q = np.array([x, y]) + rng.uniform(-0.12, 0.12, 2)
            d = q - c
            nd = np.linalg.norm(d)
            if nd < 0.35:
                continue
            a = np.arctan2(d[1], d[0]) + rng.uniform(-0.35, 0.35)
            u = np.array([np.cos(a), np.sin(a)])
            seg = LineString([q - u * length / 2, q + u * length / 2])
            if reg.contains(seg):
                out.append(seg)
    return out


def bee_textures(B):
    def t_fuzz(pane, ctx):
        return fur(pane.buffer(-0.16), B["fur_c"], 0.46, 0.34)

    def t_head(pane, ctx):
        """Her head is black glass, so the big white eye shines out of it."""
        reg = pane.buffer(-0.07)
        return hatch_lines(reg, 0.32, 45) + hatch_lines(reg, 0.32, -45)

    def t_gold(pane, ctx):
        return dots(pane.buffer(-0.16), 0.5, 0.075)

    def t_dark(pane, ctx):
        reg = pane.buffer(-0.07)
        return hatch_lines(reg, 0.34, 45) + hatch_lines(reg, 0.34, -45)

    def t_honey(pane, ctx):
        return dots(pane.buffer(-0.2), 0.42, 0.075)

    def t_pollen(pane, ctx):
        return dots(pane.buffer(-0.15), 0.38, 0.07)

    return {"fuzz": t_fuzz, "bee_head": t_head, "band_gold": t_gold, "band_dark": t_dark,
            "honey": t_honey, "pollen": t_pollen, "wing": lambda p, c: [], "eye": lambda p, c: []}


# ---------------------------------------------------------------------------
# scenery helpers shared by both sides (mm)
# ---------------------------------------------------------------------------
def polys_of(g):
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [q for h in getattr(g, "geoms", []) for q in polys_of(h)]


def resolve(regs, avail, min_r=0.32, min_area=0.6, sticky=(), arm=0.36, frozen=(), thin_ok=()):
    """Clean up painter-ordered scenery regions so no sliver gets leaded.

    Works out the pieces that will actually show exactly as the builder will (each region clipped to
    avail, minus the regions painted after it), then
      1. hands each thin arm of a piece (narrower than 2 * arm mm) to the neighbour it lies alongside;
      2. folds each piece too thin (inscribed radius < min_r) or too small (< min_area mm^2) into the
         neighbour it shares the longest edge with, preferring one of the same role.
    Roles in `sticky` never absorb anything of another role (they keep their clean shape: ribs, poles);
    roles in `frozen` are left as drawn (they absorb nothing and only give away crumbs < 0.3 mm^2);
    roles in `thin_ok` are thin by design (a halo's rim): judged by area only, and only their pinched bits
    (narrower than 0.6 mm) are stripped.

    Returns the original regions, untouched, followed by a "patch" region on top for every piece that
    grew. Patches are built by exact unions of the builder's own pieces, so their edges coincide with
    the originals' and the builder's re-cut stays clean (snapped copies would zigzag along every
    shared edge). Pass regions already snapped (shapely.set_precision) to keep GEOS happy."""
    from shapely.strtree import STRtree
    polys_in = [r["poly"] for r in regs]
    tree = STRtree(polys_in)
    pieces = []                     # [poly, region, grew]
    import shapely
    avail_s = None
    for i, r in enumerate(regs):
        try:
            vis = r["poly"].intersection(avail)
        except Exception:                                   # GEOS noding trouble: use a snapped copy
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
        if u.geom_type != "Polygon":                 # not touching: close the hairline between them
            u = unary_union([pieces[j][0], g.buffer(0.004, join_style=2)])
        pieces[j][0] = u
        pieces[j][2] = True

    def sweep():
        # 1. thin arms (one sweep)
        for i in range(len(pieces)):
            p, r, _ = pieces[i]
            if (r["role"] in sticky and r["role"] not in thin_ok) or r["role"] in frozen or p.is_empty:
                continue
            a_ = 0.3 if r["role"] in thin_ok else arm
            opened = p.buffer(-a_, join_style=2, mitre_limit=4).buffer(a_, join_style=2, mitre_limit=4).buffer(0)
            try:
                rest = p.difference(opened)
            except Exception:                                   # GEOS robustness: skip this piece's arms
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

        # 2. small or thin whole pieces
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
                if j is None and p.area < 1.2:                  # a crumb: let even a sticky neighbour take it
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


def halo_regions(B, rim_w=0.8):
    """Her nimbus as two scenery regions (mm): the glory disc and the pearled rim on top of it.
    Painted by the sides themselves (not the builder's halo) so resolve() can tidy the fragments
    her legs and antennae cut out of it."""
    c, r = B["halo_c"], B["halo_r"]
    disc = Point(*c).buffer(r, 128)
    return [{"poly": disc, "role": "halo_glory"},
            {"poly": disc.difference(Point(*c).buffer(r - rim_w, 128)), "role": "halo_pearls"}]


def halo_textures(B, rim_w=0.8):
    import medallion_lib as ml
    c, r = np.asarray(B["halo_c"]), B["halo_r"]

    def t_glory(pane, ctx):
        return ml.tex_glory(pane, c, 7.0)

    def t_pearls(pane, ctx):
        return ml.tex_pearls(pane, c, r, rim_w, 9.0, 0.09)

    return {"halo_glory": t_glory, "halo_pearls": t_pearls}
