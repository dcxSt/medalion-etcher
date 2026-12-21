"""Nicodemus the Hermit Crab: the one character both of his coins share, and the helpers they use.

The crab (class Crab): a hermit crab in profile, drawn big. A rounded red shield (vertical hatch with
a shine left clear toward the light); two eyestalks, each ending in a round white eye with a black
pupil (googly, the joke of the series); two long whip antennae thin enough to etch as solid strokes;
one big claw (near side, dotted gold, slightly open) and one small claw (far side, closed); two
jointed walking legs, each a red merus, a pale carpus and a slim pointed dactyl that etches solid.
Each coin gives him a house: a turban shell (front: whelk()) or a pilgrim's scallop (reverse).

He is built in a local frame (his waist at the origin, facing +x, y down, ~mm at s = 1) and put on
the coin by a Pose (mirror, turn, scale, move); each coin poses his limbs. Overlapping pieces are
stacked front to back with stack(): each one's outline is leaded across what lies behind it, and the
leads of what lies behind stop at it.

whelk(): a turban shell - a cone of whorls whose sutures are the front half-turns of the coil (so
they slant and bow, and the whorls read as one spiral), a big round body whorl with a spiral cord, an
oval mouth on the lower right, growth-line cuts staggered like bricks, and lirae (fine spiral lines)
for painting.

Clean-up helpers, so neither coin leaves slivers or loose ends:
  * plug_slivers(): pockets of sky shut in between the figure's parts become part of it, and any glass
    piece of the figure too small to etch is filled with lead (works out the pieces as the builder will);
  * extend_ends(): lead ends that stop just short of the outline are run on to it;
  * tidy(): scenery regions -> disjoint pieces from one shared noding, slivers and pinched crumbs
    merged into their neighbours, dry-run through the builder's own region arithmetic (builder_ok)
    and recomputed on another snapping grid if GEOS trips;
  * nimbus_regions()/nimbus_textures(): the saint's nimbus painted as scenery (the builder's own halo
    fills the gap between his eyestalks with converging glory rays that read as a beak);
  * follower(): ground drawn for a recorded placement follows the figure if the placement drifts;
  * StarField, panes_of() (checkerboard roles for leaded pieces), hatch/dots/rings textures.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring, unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=14):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def snap(g):
    """Snap to a 0.002 mm grid (keeps GEOS happy), then drop the fixed precision model again so
    the builder's lead buffering is not done on that grid (SKILL.md: LEAD BLOB)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def clean(g, min_area=0.02):
    """buffer(0), drop crumbs, snap (then drop the grid): a robust polygon for the builder."""
    g = g.buffer(0)
    keep = [p for p in polys(g) if p.area >= min_area]
    if not keep:
        return Polygon()
    return snap(unary_union(keep))


def follower(ctx, k0, off0):
    """Scenery drawn in mm for the placement the builder made when it was designed (k0, off0) ->
    a function that maps it to where the figure actually is now (identity while the placement holds),
    so the ground the crab stands on stays in register with him if the placement ever drifts."""
    a = ctx.k / k0
    b = np.asarray(ctx.off) - a * np.asarray(off0)
    return lambda g: affinity.affine_transform(g, [a, 0, 0, a, b[0], b[1]])


def hatch(reg, pitch, angle, minlen=0.15):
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


def crosshatch(reg, pitch=0.36):
    return hatch(reg, pitch, 45) + hatch(reg, pitch, -45)


def dots(reg, pitch, r, jitter=0.0, seed=0):
    if reg is None or reg.is_empty:
        return []
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = reg.bounds
    out = []
    for j, y in enumerate(np.arange(y0 + pitch * 0.5, y1, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
            q = Point(x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter))
            if reg.contains(q.buffer(r)):
                out.append(LineString(q.buffer(r, 10).exterior.coords))
    return out


def rings(reg, c, pitch, minlen=0.15):
    """Concentric rings round c, clipped to reg (a glow)."""
    if reg is None or reg.is_empty:
        return []
    cp = Point(*c)
    r0 = max(cp.distance(reg), pitch)
    r1 = max(np.hypot(x - c[0], y - c[1]) for x, y in reg.envelope.exterior.coords)
    out = []
    for r in np.arange(np.ceil(r0 / pitch) * pitch, r1, pitch):
        out += flat(cp.buffer(r, 128).exterior.intersection(reg))
    return [l for l in out if l.length > minlen]


def wedge(hc, lo, hi, R=40.0):
    """A sky wedge from the hole centre between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(hc)] + [tuple(np.asarray(hc) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


def plug_slivers(parts, leads, k=1.0, min_r=0.24, min_area=0.32, style=None):
    """Glass pieces inside the figure too small or thin to etch (where several outlines meet at
    shallow angles) are filled with lead, as a glazier would with solder: returns extra leads
    (rings that pack each such piece solid), and the small pockets of background shut in between parts
    as extra parts to add (they are plugged too). Works out the pieces the way the builder will, from
    the outline lead (0.45 mm) and the inner leads (0.30 mm); k = the expected mm per unit."""
    W = (style or {}).get("leads_mm", {"outline": 0.45, "lead": 0.30})
    extra_parts = []
    o = W["outline"] / 2 / k * 1.04
    c = 0.4 / k
    for _ in range(4):
        sil = unary_union(list(parts) + extra_parts).buffer(0)
        found = []
        # small pockets of background shut in between the parts
        found += [Polygon(r).buffer(0.01) for p in polys(sil) for r in p.interiors if Polygon(r).area * k * k < 1.2]
        # narrow notches (under ~0.8 mm across) between parts, which the outline leads would close off
        found += [q.buffer(0.01) for q in polys(sil.buffer(c, join_style="mitre").buffer(-c, join_style="mitre")
                                                   .difference(sil))
                  if 0.01 < q.area * k * k < 0.8 and not q.buffer(-0.03).is_empty]
        # specks of background that the figure's own outline lead pinches off from the rest
        ring = sil.buffer(1.5 / k).difference(sil.buffer(o, 16))
        outer = sil.buffer(1.5 / k).exterior
        found += [q.buffer(o + 0.02) for q in polys(ring) if q.area * k * k < 0.5 and q.distance(outer) > 0.05]
        if not found:
            break
        extra_parts += found
    sil = unary_union(list(parts) + extra_parts).buffer(0)
    # (leads drawn a touch thinner than the builder's, so that borderline specks are caught too)
    mask = unary_union([sil.boundary.buffer(W["outline"] / 2 / k * 0.92, 16)] +
                       [l.buffer(W["lead"] / 2 / k * 0.92, 16) for l in leads])
    extra = []
    from shapely.ops import polylabel
    for p in polys(sil.difference(mask)):
        if p.area < 1e-6:
            continue
        r = polylabel(p, 0.002).distance(p.exterior)
        if r * k < min_r or p.area * k * k < min_area:
            # nested rings, each split into two open halves (GEOS can buffer a tiny closed ring with a
            # spurious hole in it; the halves meet end to end, so nothing dangles)
            g = p.buffer(0.02)
            while not g.is_empty:
                for ring in flat(g.boundary):
                    if ring.length * k >= 0.3:                # (a smaller ring lies inside the last one's lead)
                        L = ring.length
                        extra += [substring(ring, 0, L / 2), substring(ring, L / 2, L)]
                g = g.buffer(-0.1 / k)
    return extra, extra_parts


def extend_ends(leads, parts, reach=0.6):
    """Lead ends that stop just short of the figure's outline (because plugged pockets moved it) are
    run straight on until they meet it, so no lead dangles."""
    sil = unary_union(parts).buffer(0)
    edge = sil.boundary
    out = []
    for l in leads:
        if l.is_closed or len(l.coords) < 2:
            out.append(l)
            continue
        c = np.array(l.coords)
        for end, nb in ((0, 1), (-1, -2)):
            e, f = c[end], c[nb]
            d = Point(*e).distance(edge)
            if 0.015 < d < reach and sil.buffer(-0.001).contains(Point(*e)):
                v = (e - f) / max(np.linalg.norm(e - f), 1e-9)
                ray = LineString([tuple(e), tuple(e + v * reach * 1.5)])
                hit = ray.intersection(edge)
                if not hit.is_empty:
                    pts = [np.array(g.coords[0]) for g in getattr(hit, "geoms", [hit]) if hasattr(g, "coords")]
                    if pts:
                        q = min(pts, key=lambda p: np.linalg.norm(p - e))
                        c = np.vstack([q[None, :], c]) if end == 0 else np.vstack([c, q[None, :]])
        out.append(LineString(c))
    return out


def nimbus_regions(c, r, rim=0.84):
    """His own nimbus, painted as scenery (mm): the pearl rim and the disc inside it. The builder's halo
    would fill the gap between his eyestalks with glory rays converging to a dark wedge (it reads as a
    beak, an owl's face); this one's rays stop short of the centre."""
    c = np.asarray(c, float)
    disc = Point(*c).buffer(r - rim, 128)
    ring = Point(*c).buffer(r, 128).difference(disc)
    return [{"poly": ring, "role": "nimbus_rim"}, {"poly": disc, "role": "nimbus"}]


def nimbus_textures(get_c, r, rim=0.84, r0=1.6, step_deg=7.0, pearl_step_deg=9.0, pearl_r=0.1):
    """Textures for nimbus_regions: rays from the centre, beginning r0 mm out, and a row of pearls.
    get_c(ctx) gives the centre in mm."""
    def rays(pane, ctx):
        c = np.asarray(get_c(ctx), float)
        reg = pane.buffer(-0.08).difference(Point(*c).buffer(r0, 64))
        out = []
        for a in np.arange(0, 360, step_deg):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([c, c + d * 12]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def pearls(pane, ctx):
        c = np.asarray(get_c(ctx), float)
        reg = pane.buffer(-0.12)
        out = []
        for a in np.arange(0, 360, pearl_step_deg):
            q = c + np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * (r - rim / 2)
            if reg.contains(Point(*q)):
                out.append(LineString(Point(*q).buffer(pearl_r, 10).exterior.coords))
        return out
    return {"nimbus": rays, "nimbus_rim": pearls}


def builder_ok(regs, avail):
    """Dry-run the builder's own arithmetic on scenery regions (each clipped to the free field, minus
    the regions painted after it, then taken out of the sky) and report whether GEOS copes."""
    try:
        sky = avail
        for i, r in enumerate(regs):
            vis = r["poly"].intersection(avail)
            for r2 in regs[i + 1:]:
                vis = vis.difference(r2["poly"])
            vis = vis.buffer(0)
            if vis.is_empty or vis.area < 0.04:
                continue
            sky = sky.difference(vis)
        return True
    except Exception:
        return False


def tidy(regs, avail, min_r=0.45, min_area=1.2, keep=(), kin=(("nimbus", "nimbus_rim"),)):
    """Scenery regions (painter's order, later on top) -> disjoint pieces of the free field, cut from one
    shared noding so that neighbours share identical edges, with every piece too thin (inscribed radius
    < min_r mm) or too small (< min_area mm^2) merged into the neighbour it shares the longest edge with,
    so no sliver of glass is left where the scene meets the figure. The thresholds allow for the leads
    (up to 0.45 mm round the figure) that still eat into every piece. Roles in `keep` are never merged
    away, except into a neighbour of their own kin (a scrap of nimbus into the nimbus rim). Each piece keeps
    its region's role and leads (a region's own leads are not seen here: split such a region into
    separate regions instead). The result is dry-run through the builder's own
    region arithmetic (builder_ok) and recomputed on another snapping grid if GEOS trips over it."""
    for grid in (0.002, 0.003, 0.0015, 0.004, 0.0025, 0.005):
        out = _tidy(regs, avail, min_r, min_area, keep, grid, kin)
        if builder_ok(out, avail):
            return out
    return out


def _tidy(regs, avail, min_r, min_area, keep, grid, kin=()):
    from shapely.ops import polygonize, polylabel
    from shapely.strtree import STRtree

    def sn(g):
        return shapely.set_precision(shapely.set_precision(g.buffer(0), grid), 0)

    av = sn(avail)
    polys_in = [sn(r["poly"]) for r in regs]
    lines = unary_union([av.boundary] + [p.boundary for p in polys_in])
    faces = [f for f in polygonize(lines) if f.area > 1e-5 and av.contains(f.representative_point())]
    tree = STRtree(polys_in)
    owner = []
    for f in faces:
        pt = f.representative_point()
        top = None
        for k in tree.query(pt):
            if polys_in[k].contains(pt) and (top is None or k > top):
                top = k
        owner.append(top)
    # pieces: connected unions of faces with the same owner
    items = []
    by = {}
    for f, k in zip(faces, owner):
        if k is not None:
            by.setdefault(k, []).append(f)
    for k, fs in by.items():
        for q in polys(unary_union(fs)):
            items.append([q, regs[k]])

    def bad(q):
        if q.area < min_area:
            return True
        try:
            return polylabel(q, 0.01).distance(q.exterior) < min_r
        except Exception:
            return True

    # necks: where a piece narrows to less than its leads will leave room for, the far side would be
    # pinched off as a crumb of glass. Cut such crumbs off as pieces of their own (merged away below).
    neck = 0.32
    more = []
    for it in items:
        q, r = it
        if r["role"] in keep:
            continue
        e = polys(q.buffer(-neck))
        if len(e) <= 1:
            continue
        main = max(e, key=lambda g: g.area)
        body = q.intersection(main.buffer(neck + 0.01, join_style=2))
        body = max(polys(body), key=lambda g: g.area) if not body.is_empty else q
        rest = [g for g in polys(q.difference(body)) if g.area > 1e-4]
        if rest:
            it[0] = body
            more += [[g, r] for g in rest]
    items += more

    changed = True
    while changed:
        changed = False
        for i, (q, r) in enumerate(items):
            if not bad(q):
                continue
            family = next((g for g in kin if r["role"] in g), None)
            if r["role"] in keep and family is None:
                continue
            cands = []
            for j, (q2, r2) in enumerate(items):
                if j == i or not q.intersects(q2):
                    continue
                if r["role"] in keep and r2["role"] not in family:
                    continue
                shared = q.boundary.intersection(q2.boundary).length * (2.0 if r2["role"] == r["role"] else 1.0)
                if shared >= 0.02:
                    cands.append((shared, j))
            for shared, j in sorted(cands, reverse=True):
                u = unary_union([items[j][0], q])
                if u.geom_type == "Polygon":
                    items[j][0] = u
                    del items[i]
                    changed = True
                    break
            if changed:
                break
    # each piece reaches a little past the free field where it meets it, so the builder cuts that edge
    # from its own geometry rather than from a snapped near-copy
    outside = av.buffer(1.5).difference(av)
    order = {id(r): k for k, r in enumerate(regs)}
    items.sort(key=lambda it: order[id(it[1])])
    out = []
    for q, r in items:
        d = dict(r)
        try:
            d["poly"] = sn(unary_union([q, q.buffer(0.06, join_style=2).intersection(outside)]))
        except Exception:
            d["poly"] = q
        out.append(d)
    return out


def panes_of(region, lines, bands, cycle, key=lambda pt: pt.x):
    """Split a region by its leads (slightly buffered, so lines that only touch still cut) and give
    the pieces roles in a checker: band by band (the index of the band polygon that holds each piece),
    ordered by key within a band, round the cycle. Returns [(piece, role)]."""
    cut = unary_union(list(lines)).buffer(0.03)
    out = []
    for p in polys(region.difference(cut)):
        if p.area < 0.05:
            continue
        pt = p.representative_point()
        k = next((i for i, w in enumerate(bands) if w.buffer(0.02).contains(pt)), 0)
        out.append([p.buffer(0.04), k, key(pt)])
    roles = []
    for k in sorted({o[1] for o in out}):
        row = sorted([o for o in out if o[1] == k], key=lambda o: o[2])
        for j, o in enumerate(row):
            roles.append((o[0], cycle[(k + j) % len(cycle)]))
    return roles


def role_lookup(pieces, default):
    def f(pt):
        for p, r in pieces:
            if p.contains(pt):
                return r
        return default
    return f


def star_shape(c, r, k=4, inner=0.32):
    pts = []
    for i in range(2 * k):
        a = np.radians(-90 + i * 180.0 / k)
        rr = r if i % 2 == 0 else r * inner
        pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
    return Polygon(pts)


class StarField:
    """Small clear stars scratched out of night glass. Candidates sit on a jittered grid in random
    order; each pane keeps those that fit, never closer than `gap` to one already placed (so they
    scatter evenly across panes)."""

    def __init__(self, seed=11, gap=1.5, sizes=(0.0, 0.42, 0.55), p=(0.45, 0.35, 0.2), y_max=35.0, pitch=0.6):
        rng = np.random.default_rng(seed)
        f = []
        for j, gy in enumerate(np.arange(0.3, y_max, pitch)):
            for gx in np.arange(0.3 + (pitch / 2 if j % 2 else 0), 35, pitch):
                q = np.array([gx, gy]) + rng.uniform(-pitch / 3, pitch / 3, 2)
                f.append((q, rng.choice(list(sizes), p=list(p))))
        self.field = [f[i] for i in rng.permutation(len(f))]
        self.placed, self.gap = [], gap

    def paint(self, pane, base, inset=0.35, dot=0.1, keep=0.28):
        """base(region) -> hatch lines for the glass; returns stars + glass with the stars cut out."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.45).is_empty:
            return base(reg)
        inner = pane.buffer(-inset)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for q, r in self.field:
            if not (x0 < q[0] < x1 and y0 < q[1] < y1):
                continue
            rr = r if r > 0 else keep
            if not inner.contains(Point(*q).buffer(rr)) or any(np.hypot(*(q - o)) < self.gap for o in self.placed):
                continue
            self.placed.append(q)
            if r > 0:
                st = star_shape(q, r)
                out.append(LineString(st.exterior.coords))
                holes.append(st.buffer(0.15, join_style="mitre"))
            else:
                out.append(LineString(Point(*q).buffer(dot, 10).exterior.coords))
                holes.append(Point(*q).buffer(keep, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + base(reg)


def arc3(p0, p1, bow, n=16):
    """A smooth arc from p0 to p1 bulging `bow` to the right of p0 -> p1 as seen on the page (y down)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    nrm = np.array([d[1], -d[0]]) / np.linalg.norm(d)
    t = np.linspace(0, 1, n)
    return p0[None, :] + t[:, None] * d[None, :] + (4 * bow * t * (1 - t))[:, None] * nrm[None, :]


def blade(pts, widths, n=10):
    """A smooth tapered band along a catmull centreline; widths interpolated along its length."""
    c = catmull(pts, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def jointed(pts, widths):
    """Straight segments with round joints (a crab's leg): widths at each joint."""
    pts = [np.asarray(p, float) for p in pts]
    out = []
    for (p0, w0), (p1, w1) in zip(zip(pts[:-1], widths[:-1]), zip(pts[1:], widths[1:])):
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        nn = np.array([-d[1], d[0]])
        out.append(Polygon([tuple(p0 + nn * w0 / 2), tuple(p1 + nn * w1 / 2), tuple(p1 - nn * w1 / 2),
                            tuple(p0 - nn * w0 / 2)]))
    for p, w in zip(pts[1:-1], widths[1:-1]):
        out.append(Point(*p).buffer(w / 2, 24))
    return unary_union(out).buffer(0)


class Pose:
    """local frame -> coin mm: optional mirror (x -> -x), turn `angle` degrees (positive = nose up
    as seen on the coin, whichever way he faces), scale s, then move the origin to `at`."""

    def __init__(self, at, angle=0.0, s=1.0, mirror=False):
        self.at = np.asarray(at, float)
        self.s, self.mirror = s, mirror
        a = np.radians(-angle if mirror else angle)
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        M = np.diag([-1.0, 1.0]) if mirror else np.eye(2)
        self.M = (R @ M) * s

    def p(self, pts):
        return np.atleast_2d(np.asarray(pts, float)) @ self.M.T + self.at

    def p1(self, pt):
        return tuple(self.p([pt])[0])

    def inv(self, pt):
        return tuple(np.linalg.solve(self.M, np.asarray(pt, float) - self.at))

    def g(self, geom):
        M = self.M
        return affinity.affine_transform(geom, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], self.at[0], self.at[1]])


# ---------------------------------------------------------------------------------------------
# stacking overlapping pieces front to back
# ---------------------------------------------------------------------------------------------
def stack(layers):
    """layers: front-to-back list of {"poly", "role" (str or fn(pt) -> str), "leads": [lines]}.
    Returns (parts, leads, role_of(pt) -> str or None)."""
    parts, leads, vis = [], [], []
    front = None
    for L in layers:
        p = clean(L["poly"])
        L["poly"] = p
        v = p if front is None else p.difference(front)
        vis.append(v)
        cut = None if front is None else front.buffer(0.03)
        for i, l in enumerate([p.boundary] + list(L.get("leads", []))):
            g = l if cut is None else l.difference(cut)
            if i > 0:
                g = g.intersection(p.buffer(0.02))
            leads += [x for x in flat(g) if x.length > 0.2]
        parts.append(p)
        front = p if front is None else unary_union([front, p])

    def role_of(pt):
        for L, v in zip(layers, vis):
            if not v.is_empty and v.buffer(0.03).contains(pt):
                r = L["role"]
                return r(pt) if callable(r) else r
        return None

    return parts, leads, role_of


# ---------------------------------------------------------------------------------------------
# the turban shell (canonical frame: axis vertical, apex up, aperture on the lower right)
# ---------------------------------------------------------------------------------------------
def whelk(Hs=5.6, N=4, q=0.7, alpha=35.0, bulge=0.1, slant=0.55, bow=0.32, Wb=5.1, Hb=5.0,
          cords=(0.5,), mouth=(0.74, 0.5, 0.36, 0.42, -12.0), cuts=2, body_cuts=((0.3, 0.62), (0.2, 0.5))):
    """A turban shell (canonical frame: axis vertical, apex up, the mouth on the lower right).

    The spire is a cone whose whorls bulge only a little; each suture is the visible front half of
    one turn of the coil, so it runs from the left edge down to the right edge (half a whorl lower)
    and bows toward us. The body whorl below is a big round belly. Returns a dict: sil, whorls (0 =
    the body whorl), sutures, cords (ridges round the body whorl), cuts (growth-line leads that
    split each whorl into panes, staggered like bricks), aperture, apex, mouth_c."""
    ta = np.tan(np.radians(alpha))
    B = Hs * (1 - q) / (1 - q ** N)
    ys, hs = [0.0], []
    b = B
    for _ in range(N):
        ys.append(ys[-1] - b)
        hs.append(b)
        b *= q

    def c(y):
        return max((y + Hs) * ta, 0.05)

    def suture(k, n=28):
        """Front half-turn of the coil at the foot of spire whorl k (k = 0: the top of the body whorl)."""
        h = hs[min(k, N - 1)]
        th = np.linspace(-np.pi / 2, np.pi / 2, n)
        y0 = ys[k] + h * slant * (th + np.pi / 2) / np.pi
        r = np.array([c(y) for y in y0])
        return np.c_[r * np.sin(th), y0 + bow * h * np.cos(th)]

    apex = np.array([0.0, -Hs - 0.1])
    sut = [suture(k) for k in range(N)]
    whorls, sutures = [None], []
    for k in range(N):
        h = hs[k]
        bot = sut[k]
        top = sut[k + 1] if k + 1 < N else None
        if top is None:
            rside = arc3(bot[-1], apex, -bulge * h)
            lside = arc3(apex, bot[0], -bulge * h)
            poly = np.vstack([bot, rside[1:], lside[1:]])
        else:
            rside = arc3(bot[-1], top[-1], -bulge * h)
            lside = arc3(top[0], bot[0], -bulge * h)
            poly = np.vstack([bot, rside[1:], top[::-1][1:], lside[1:]])
        whorls.append(Polygon(poly).buffer(0))
        sutures.append(LineString(bot))
    # the body whorl, below suture 0: a big round belly
    s0 = sut[0]
    L0, R0 = s0[0], s0[-1]
    body_pts = [tuple(L0), (L0[0] - 0.55, L0[1] + 0.6), (-Wb, Hb * 0.45), (-Wb * 0.86, Hb * 0.8),
                (-Wb * 0.42, Hb * 1.0), (0.4, Hb * 1.04), (Wb * 0.62, Hb * 0.9), (Wb * 0.95, Hb * 0.6),
                (Wb * 1.0, max(R0[1] + 0.9, Hb * 0.3)), (R0[0] + 0.45, R0[1] + 0.35), tuple(R0)]
    body_curve = catmull(body_pts, n=14)
    body = Polygon(np.vstack([body_curve, s0[::-1][1:-1]])).buffer(0)
    whorls[0] = body
    sil = unary_union(whorls).buffer(0.04).buffer(-0.04)
    # the mouth: an oval on the lower right, cut by the outer lip
    mx, my, ma, mb, mrot = mouth
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    r = np.radians(mrot)
    e = np.c_[ma * Wb * np.cos(t), mb * Hb * np.sin(t)] @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])
    aperture = Polygon(e + [mx * Wb, my * Hb]).intersection(body).buffer(0)
    aperture = max(polys(aperture), key=lambda g: g.area)
    # ridges round the body whorl, following the coil
    cord_lines = []
    for f in cords:
        th = np.linspace(-np.pi / 2, np.pi / 2, 40)
        y0 = L0[1] + f * Hb + 0.3 * Hb * (th + np.pi / 2) / np.pi
        cord_lines.append(LineString(np.c_[Wb * 1.25 * np.sin(th), y0 + bow * Hb * 0.4 * np.cos(th)]))
    # growth lines: short leads from one suture to the next, staggered whorl to whorl
    cut_lines = []
    bands = [(sut[k], sut[k + 1], whorls[k + 1]) for k in range(N - 1)]
    for k, (lo, hi, band) in enumerate(bands):
        if k == N - 2:
            continue                                  # merged with the apex whorl: no cut
        n_c = max(1, cuts - (1 if k >= 2 else 0))
        for j in range(n_c):
            f = (j + 0.5 + 0.5 * (k % 2)) / (n_c + 0.5)
            i = int(round(f * (len(lo) - 1)))
            p0, p1 = lo[i], hi[i]
            ln = LineString(arc3(p0 + (p0 - p1) * 0.4, p1 + (p1 - p0) * 0.4, 0.12, n=10))
            cut_lines += [g for g in flat(ln.intersection(band)) if g.length > 0.2]
    # the body whorl: growth lines between the top suture and the cord, and below the cord
    if cord_lines:
        cl = np.array(cord_lines[0].coords)
        upper = Polygon(np.vstack([s0, cl[::-1]])).buffer(0).intersection(body)
        lower = body.difference(upper)
        for reg, fs, lo_c, hi_c in ((upper, body_cuts[0], cl, s0), (lower, body_cuts[1], None, cl)):
            for f in fs:
                if lo_c is not None:
                    i0 = int(round(f * (len(lo_c) - 1)))
                    p0 = lo_c[i0]
                    i1 = int(round(f * (len(hi_c) - 1)))
                    p1 = hi_c[i1]
                else:
                    i1 = int(round(f * (len(hi_c) - 1)))
                    p1 = hi_c[i1]
                    p0 = p1 + np.array([0.25 * (f - 0.5) * Hb, 0.7 * Hb])
                ln = LineString(arc3(p0 + (p0 - p1) * 0.3, p1 + (p1 - p0) * 0.3, 0.15, n=12))
                cut_lines += [g for g in flat(ln.intersection(reg)) if g.length > 0.2]
    mouth_c = np.array([mx * Wb, my * Hb])
    # lirae: fine spiral lines following the coil, between each pair of sutures (painted texture)
    def resample(a, n=60):
        ls = LineString(a)
        return np.array([ls.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n)])
    rails = [resample(x) for x in sut]
    if cord_lines:
        rails = [resample(np.array(cord_lines[0].coords))] + rails
        low = resample(np.array(cord_lines[0].coords)) + [0.0, Hb * 0.62]
        rails = [low] + rails
    rails.append(np.tile(apex, (60, 1)))
    lirae = []
    for lo, hi in zip(rails[:-1], rails[1:]):
        gap = np.median(np.linalg.norm(hi - lo, axis=1))
        n = max(int(gap / 0.32), 1)
        for f in np.linspace(0, 1, n + 1)[1:-1]:
            lirae.append(LineString(lo * (1 - f) + hi * f))
    return {"sil": sil, "whorls": whorls, "sutures": sutures[:-1], "cords": cord_lines, "cuts": cut_lines, "lirae": lirae,
            "aperture": aperture, "apex": apex, "mouth_c": mouth_c, "ys": ys, "hs": hs, "Wb": Wb, "Hb": Hb}


def pose_dict(P, d):
    """Pose every geometry (and point array) of a dict."""
    out = {}
    for k, v in d.items():
        if hasattr(v, "geom_type"):
            out[k] = P.g(v)
        elif isinstance(v, list) and v and hasattr(v[0], "geom_type"):
            out[k] = [P.g(x) for x in v]
        elif isinstance(v, np.ndarray) and v.shape == (2,):
            out[k] = np.array(P.p1(v))
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------------------------
# Nicodemus himself (local frame: his waist at the origin, facing +x, y down)
# ---------------------------------------------------------------------------------------------
CARAPACE = [(-1.5, -1.6), (-0.4, -2.45), (0.9, -2.95), (2.1, -2.95), (3.05, -2.5), (3.65, -1.7), (3.85, -0.8),
            (3.6, 0.15), (2.9, 0.8), (1.7, 1.05), (0.2, 1.05), (-1.5, 0.8)]

# a claw in its own frame: the wrist at the origin, pointing +x
PALM = [(-0.1, -0.75), (0.8, -1.35), (2.2, -1.55), (3.3, -1.35), (3.95, -0.75), (4.05, 0.15), (3.75, 0.95),
        (2.9, 1.35), (1.6, 1.4), (0.5, 1.1), (-0.1, 0.6)]
DACTYL = ([(3.2, -0.95), (4.45, -0.85), (5.55, -0.2), (5.95, 0.25)], [1.15, 0.95, 0.6, 0.32])
POLLEX = ([(3.55, 0.55), (4.6, 0.85), (5.55, 0.95), (6.05, 0.82)], [1.3, 0.95, 0.62, 0.3])


def claw_shape(scale=1.0, gape=0.0):
    """Palm, movable finger (dactyl, on top) and fixed finger, in the claw frame (wrist at 0, +x)."""
    S = lambda pts: [(x * scale, y * scale) for x, y in pts]
    palm = smooth(S(PALM), n=12)
    dpts = DACTYL[0]
    if gape:
        piv = np.array([3.3, -0.9])
        a = np.radians(-gape)
        Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        dpts = [tuple(piv + Rm @ (np.array(p) - piv)) for p in dpts]
    dac = blade(S(dpts), [w * scale for w in DACTYL[1]])
    pol = blade(S(POLLEX[0]), [w * scale for w in POLLEX[1]])
    return palm, dac, pol


class ClawPose:
    """Put a claw-frame geometry at wrist `w` pointing at `ang` degrees (y down, 0 = +x)."""

    def __init__(self, w, ang):
        self.w = np.asarray(w, float)
        a = np.radians(ang)
        self.R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def g(self, geom):
        R = self.R
        return affinity.affine_transform(geom, [R[0, 0], R[0, 1], R[1, 0], R[1, 1], self.w[0], self.w[1]])

    def p1(self, pt):
        return tuple(self.R @ np.asarray(pt, float) + self.w)


def cheliped(shoulder, elbow, wrist, ang, scale, widths, gape=0.0, closed=False):
    """A claw-arm (local frame): merus (shoulder -> elbow), carpus (elbow -> wrist), then the claw.
    closed: the fingers shut (the little claw: its gape would only be a sliver)."""
    arm_m = jointed([shoulder, elbow], [widths[0], widths[1]])
    arm_c = jointed([elbow, wrist], [widths[1] * 1.05, widths[2]])
    CP = ClawPose(wrist, ang)
    palm, dac, pol = (CP.g(g) for g in claw_shape(scale, gape))
    if closed:
        tips = unary_union([dac, pol]).convex_hull.intersection(
            CP.g(Polygon([(3.0 * scale, -2), (9 * scale, -2), (9 * scale, 2), (3.0 * scale, 2)])))
        dac = unary_union([dac, pol, tips]).buffer(0)
        pol = Polygon()
    return {"merus": arm_m, "carpus": arm_c, "palm": palm, "dactyl": dac, "pollex": pol,
            "grip": CP.p1((5.75 * scale, 0.35 * scale)), "CP": CP}


DEFAULT = {
    # eyestalks: near (leans forward) and far (leans back), each a centreline; eyes at the tips
    "stalk_near": [(3.55, -2.7), (4.15, -4.3), (4.75, -5.9)],
    "stalk_far": [(2.6, -2.95), (2.45, -4.55), (2.3, -6.15)],
    "antennae": ([(4.4, -1.6), (5.8, -2.9), (6.9, -5.6), (7.4, -9.0)],
                 [(4.2, -2.0), (5.1, -3.6), (5.7, -6.6), (5.6, -9.8)]),
    # claws: (shoulder, elbow, wrist, claw angle deg, gape deg)
    "big": ((3.4, 0.2), (4.9, 1.5), (6.4, 0.95), -4.0, 0.0),
    "small": ((3.6, -0.6), (4.8, -2.4), (6.6, -3.2), -20.0, 12.0),
    # walking legs, near side: coxa, knee, ankle, tip
    "legs": [[(2.4, 0.8), (4.3, 2.6), (5.3, 4.6), (6.8, 5.8)],
             [(0.8, 0.9), (1.9, 3.0), (2.4, 4.8), (3.8, 5.9)]],
    "far_legs": [],
    "halo": ((3.4, -4.2), 3.3),
    "eye_r": (0.95, 0.88),
    "look": (0.3, -0.12),          # where the pupils sit in the eyes (fraction of the eye radius)
}


class Crab:
    """Nicodemus on the coin (mm). cfg overrides DEFAULT (poses only: the shapes are shared)."""

    def __init__(self, P, **cfg):
        c = dict(DEFAULT)
        c.update(cfg)
        self.cfg = c
        self.P = P
        L = lambda pts: [tuple(p) for p in P.p(pts)]
        g = P.g
        s = P.s
        self.carapace = g(smooth(CARAPACE, n=12))
        # eyestalks (near and far), each ending in a round eye: white glass with a black pupil
        # looking ahead and a little up
        self.stalk_near = g(blade(c["stalk_near"], [1.15, 0.98, 0.95]))
        self.stalk_far = g(blade(c["stalk_far"], [1.1, 0.95, 0.9]))
        tn, tf = np.array(c["stalk_near"][-1]), np.array(c["stalk_far"][-1])
        self.bulb_near = g(Point(*tn).buffer(c["eye_r"][0], 32))
        self.bulb_far = g(Point(*tf).buffer(c["eye_r"][1], 32))
        look = np.array(c["look"])
        self.eyes = [(P.p1(tn + look * c["eye_r"][0]), 0.34 * s), (P.p1(tf + look * c["eye_r"][1]), 0.32 * s)]
        self.stalk_lines = [LineString(L(c["stalk_near"])), LineString(L(c["stalk_far"]))]
        # antennae: long whips, thin enough that the outline lead fills them (solid strokes)
        self.antennae = [g(blade(a, [0.24, 0.2, 0.16, 0.1])) for a in c["antennae"]]
        self.ant_lines = [LineString(L(catmull(a, n=8))) for a in c["antennae"]]
        # the claws: the big one on the near side, the small one on the far side
        b = c["big"]
        sm = c["small"]
        big = cheliped(*b[:3], b[3], 1.0, [1.4, 1.55, 1.5], gape=b[4])
        small = cheliped(*sm[:3], sm[3], 0.62, [1.0, 1.05, 1.0], gape=sm[4], closed=True)
        self.big = {k: (g(v) if hasattr(v, "geom_type") else v) for k, v in big.items()}
        self.small = {k: (g(v) if hasattr(v, "geom_type") else v) for k, v in small.items()}
        self.big["grip"] = P.p1(big["grip"])
        self.small["grip"] = P.p1(small["grip"])
        # walking legs (near: banded; far: plain, behind)
        self.legs = [self._leg(lp) for lp in c["legs"]]
        self.far_legs = [self._leg(lp, w=0.9) for lp in c["far_legs"]]
        hc, hr = c["halo"]
        self.halo = (P.p1(hc), hr * s)

    def _leg(self, lp, w=1.0):
        """A walking leg: the merus (coxa -> knee) and the carpus + propodus (knee -> ankle) as two
        glass pieces, banded (the merus red, the next piece pale), then the long dactyl: a slim,
        curved, pointed claw, thin enough to etch solid."""
        P = self.P
        pts = [np.array(P.p1(p)) for p in lp]
        s = P.s
        upper = jointed([tuple(p) for p in pts[:3]], [1.2 * s * w, 1.12 * s * w, 1.05 * s * w])
        d0, d1 = pts[2], pts[3]
        dd = d1 - d0
        nn = np.array([-dd[1], dd[0]]) / np.linalg.norm(dd)
        side = -1.0 if dd[0] > 0 else 1.0                 # bow the claw-tip outward, like a hook
        mid = d0 + dd * 0.5 + nn * side * 0.08 * np.linalg.norm(dd)
        d00 = d0 - dd / np.linalg.norm(dd) * 0.35
        dact = blade([tuple(d00), tuple(d0), tuple(mid), tuple(d1)], [0.86 * s * w, 0.82 * s * w, 0.5 * s * w, 0.1 * s * w])
        poly = unary_union([upper, dact]).buffer(0.02).buffer(-0.02)
        # joint leads: across the leg at the knee and the ankle (on the bisector of the joint)
        joints = []
        for j in (1, 2):
            q = pts[j]
            t1 = (pts[j] - pts[j - 1]) / np.linalg.norm(pts[j] - pts[j - 1])
            t2 = (pts[j + 1] - pts[j]) / np.linalg.norm(pts[j + 1] - pts[j])
            t = (t1 + t2) / np.linalg.norm(t1 + t2)
            n2 = np.array([-t[1], t[0]])
            joints.append(LineString([tuple(q + n2 * 1.2 * s), tuple(q - n2 * 1.2 * s)]))
        merus = LineString([tuple(pts[0]), tuple(pts[1])])
        carpus = LineString([tuple(pts[1]), tuple(pts[2])])

        def role(pt):
            return "leg" if merus.distance(pt) < carpus.distance(pt) else "leg_band"
        return {"poly": poly, "joints": joints, "pts": pts, "dactyl": dact, "role": role}
