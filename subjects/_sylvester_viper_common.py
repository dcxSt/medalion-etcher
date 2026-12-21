"""Sylvester the Viper - the shared figure for sylvester-viper (front) and sylvester-viper-ireland (reverse).

Sylvester is drawn once here and posed per coin:
  * the HEAD: a viper's broad triangular head in profile - deep at the back where the jaw bulges,
    a flat crown with a raised brow ridge over the eye, tapering to a blunt rounded snout - on a
    neck narrower than the body. His face is painted on clear glass: a big round eye with a
    vertical slit pupil, a worried brow (raised toward the snout), three little blush strokes on
    the cheek, a long mouth line with an awkward upturned corner, a nostril, and the forked tongue
    as a fine line. He is sheepish, never menacing: the expression is the same on both coins.
  * the BODY: one tube with the viper's bold diamond chain down the back. Each diamond is a pane
    of dark glass (cross-hatch) touching both edges of the body, tip to tip along it; the clear
    triangles between them are the pale flanks. The tail tapers to a plain point.
    The body is a chain of short tube pieces in screen space, each with a depth (bigger = nearer),
    so a coiled body draws itself: nearer pieces hide farther ones, and a lead runs only where
    one part of the body passes in front of another, never across the tube.

Coordinates are mm on the medallion (both coins are laid out at ~1:1), y down. A head is placed
with a HeadFrame (base = where the neck meets the back of the skull, angle = heading in degrees,
0 = right, + = turning down on the coin, facing = +1 right / -1 left).
Also here: smooth, blade, clean, hatch, solid, tidy and other small helpers.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def clean(g):
    """Snap to a fine grid (to dodge GEOS noding errors) and then drop the grid again (see SKILL.md)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def snap(g):
    """Snap to a fine grid and keep it: scenery pieces that share edges with each other and with the free
    field then node cleanly in the builder."""
    return shapely.set_precision(g.buffer(0), 0.002)


def blade(cl, widths, n=12):
    """Tapered blade along a smooth centreline; widths are interpolated along its arc length."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def hatch(reg, pitch, angle, minlen=0.15):
    """Parallel lines across a region (mm)."""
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


def solid(g, step=0.045, inset=0.02):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-inset)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return [l for l in out if l.length > 0.05]


def doubled(line, gap=0.055):
    """A painted line and a twin beside it, so a fine feature etches a little bolder."""
    out = [line]
    try:
        o = line.offset_curve(gap)
        if not o.is_empty:
            out += flat(o)
    except Exception:
        pass
    return out


def wedge(c, lo, hi, R=40.0):
    """A wedge from c between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(c)] + [tuple(np.asarray(c) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


def tidy(regions, avail, min_w=1.2, min_area=1.2, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbour it shares the longest
    edge with (preferring the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape: they are never grown or merged away. Returns [{"poly", "role"}]."""
    items = []
    covered = None
    for r in reversed(regions):                       # topmost first: each takes what is still free
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = clean(vis)
        covered = r["poly"] if covered is None else unary_union([covered, r["poly"]])
        for p in polys(vis):
            if p.area > 0.005:
                items.append([p, r["role"], r.get("leads", [])])

    def small(p):
        return p.area < min_area or p.buffer(-min_w / 2).is_empty

    # thin spurs of a piece (a narrow neck the leads would pinch off) become pieces of their own, to be folded in
    spurs = []
    for it in items:
        if it[1] in hard:
            continue
        opened = it[0].buffer(-0.35).buffer(0.35).intersection(it[0])
        if opened.is_empty:
            continue
        rest = it[0].difference(opened.buffer(0.005))
        if rest.area > 1e-4:
            it[0] = clean(opened)
            spurs += [[g, it[1], []] for g in polys(rest) if g.area > 1e-4]
    items += spurs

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
            items[bj][0] = clean(unary_union([items[bj][0], p.buffer(0.02)]))
            del items[i]
            changed = True
            break
    # grow each piece a hair (mitred), so its edges never run exactly along the free field's edges or its
    # neighbours': the builder clips to the field itself, and later pieces win the overlaps
    return [{"poly": clean(p.buffer(0.02, join_style="mitre")), "role": role, "leads": lds} for p, role, lds in items]


# ---------------------------------------------------------------------------------------------
# the head
# ---------------------------------------------------------------------------------------------
class HeadFrame:
    """Points on the head: u along it (neck joint -> snout tip), v across it (+ = toward the jaw).
    angle = heading in degrees on the coin (0 = right, + = snout turning down); facing = +1 / -1."""

    def __init__(self, base, angle, scale=1.0, facing=1):
        a = np.radians(angle)
        f = float(facing)
        self.base = np.asarray(base, float)
        self.U = np.array([f * np.cos(a), np.sin(a)]) * scale
        # V is U turned a quarter toward the jaw: (-sin a, cos a) facing right, mirrored facing left
        self.V = np.array([-np.sin(a) * f, np.cos(a)]) * scale
        self.k, self.f = scale, f

    def __call__(self, u, v):
        return tuple(self.base + self.U * u + self.V * v)

    def pts(self, uv):
        return [self(u, v) for u, v in uv]

    def g(self, geom):
        """Map a geometry drawn in head units onto the coin."""
        U, V = self.U, self.V
        return affinity.affine_transform(geom, [U[0], V[0], U[1], V[1], self.base[0], self.base[1]])


# head outline (u forward, v toward the jaw): neck joint at the top -> crown -> the brow ridge over
# the eye (raised toward the snout: a worried brow) -> the snout's flat top -> blunt round tip ->
# lower jaw -> the jaw angle bulging wide at the back (the viper's triangle) -> throat
HEAD = [(-0.35, -1.08), (0.35, -1.38), (1.15, -1.56), (1.85, -1.74), (2.5, -1.92), (3.0, -1.8),
        (3.55, -1.45), (4.15, -1.15), (4.68, -0.85), (5.0, -0.45), (5.02, -0.02), (4.7, 0.3),
        (3.9, 0.58), (2.9, 0.95), (1.9, 1.38), (1.0, 1.66), (0.25, 1.56), (-0.35, 1.08)]
EYE_C, EYE_R = (2.42, -0.62), 0.74
NOSTRIL = (4.5, -0.62)
MOUTH = [(4.98, 0.0), (4.3, 0.22), (3.3, 0.48), (2.35, 0.7), (1.75, 0.72), (1.42, 0.5)]
BLUSH = [((0.95, 0.55), (1.18, 0.12)), ((1.3, 0.62), (1.53, 0.19)), ((1.65, 0.69), (1.88, 0.26))]
BROW = [(1.75, -1.28), (2.3, -1.5), (2.95, -1.58)]          # painted just under the ridge
TONGUE = [(5.0, -0.06), (5.55, 0.02), (6.1, 0.06), (6.55, 0.02)]
TONGUE_FORK = [[(6.55, 0.02), (6.95, -0.24), (7.2, -0.3)], [(6.55, 0.02), (6.95, 0.3), (7.18, 0.4)]]


def viper_head(H, gaze=(0.12, -0.22), tongue=True):
    """The head for a HeadFrame. gaze: where the slit pupil sits in the eye (head units; -v = up).
    Returns dict: head (polygon), details (painted lines), keep (geometry the scene's textures keep
    clear of: the tongue), eye (centre on the coin)."""
    head = smooth(H.pts(HEAD), n=12)
    k = H.k
    details = []
    ec = np.array(EYE_C)
    # the eye: a bold painted ring, a fat vertical slit pupil (solid), glancing where it is told
    ring = Point(0, 0).buffer(1.0, 48)
    for r in (EYE_R, EYE_R - 0.045, EYE_R - 0.09):
        details.append(LineString(H.pts([tuple(ec + r * np.array([np.cos(t), np.sin(t)]))
                                          for t in np.linspace(0, 2 * np.pi, 49)])))
    pc = ec + np.asarray(gaze)
    pupil_u = affinity.translate(affinity.scale(ring, 0.17, 0.4), *pc)
    pupil = H.g(pupil_u)
    details += solid(pupil, step=0.035, inset=0.0)
    # worried brow, nostril, blush, the awkward grin
    details += doubled(LineString(catmull(H.pts(BROW), n=8)))
    details += solid(Point(*H(*NOSTRIL)).buffer(0.11 * k, 16), step=0.035, inset=0.0)
    for a, b in BLUSH:
        details.append(LineString(H.pts([a, b])))
    details += doubled(LineString(catmull(H.pts(MOUTH), n=8)), 0.05)
    keep = Polygon()
    if tongue:
        t_main = LineString(catmull(H.pts(TONGUE), n=8))
        forks = [LineString(catmull(H.pts(f), n=6)) for f in TONGUE_FORK]
        for l in [t_main] + forks:
            details += doubled(l, 0.06)
        keep = unary_union([t_main] + forks)
    return dict(head=head, details=details, keep=keep, eye=np.array(H(*EYE_C)), pupil=pupil)


# ---------------------------------------------------------------------------------------------
# the body: tube pieces with depth, and the diamond chain
# ---------------------------------------------------------------------------------------------
def inradius(g):
    from shapely.ops import polylabel
    if g.is_empty or g.area < 1e-6:
        return 0.0
    return polylabel(g, 0.005).distance(g.exterior)


def thin(g, r=0.42, area=0.8):
    """Too thin or small to be a pane of glass once its leads are drawn (mm)."""
    return g.area < area or inradius(g) < r


def crumb(g, lead=0.2):
    """A piece whose glass (what is left inside its leads) is too thin or small to etch well."""
    glass = g.buffer(-lead)
    if glass.is_empty:
        return True
    return any(q.area < 0.3 or inradius(q) < 0.22 for q in polys(glass))
def resample(c, step=0.08):
    """Resample a polyline at an even arc-length step."""
    c = np.asarray(c, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    ss = np.arange(0, s[-1], step)
    ss = np.r_[ss, s[-1]]
    return np.c_[np.interp(ss, s, c[:, 0]), np.interp(ss, s, c[:, 1])], ss


class Body:
    """A snake's body in screen space (mm). c: (N, 2) dense centreline from the tail tip to the head,
    w: (N,) widths, d: (N,) depth (bigger = nearer). The head polygon (optional) is nearest of all.

    The body is cut into SEGMENTS: at every turn where the tube doubles back on the coin (the ends of a
    coiled loop, found automatically as the extremes of x), and at any arc lengths given in `cuts`.
    Each segment is one stretch of tube with square-cut ends and one depth (its mean); segments are
    painted far to near, and the leads are the outlines of what stays visible of each. So every lead
    ends on another lead: a cut across the tube where it turns, an edge where one stretch passes in
    front of another, or the outline.
    diamonds: (s_from, s_to) arc-length range carrying the diamond chain; dlen: diamond length / width;
    phase: shift of the chain along the body (in diamond lengths).
    hide: a region in front of the whole body (the water he swims in): what lies under it is not drawn.
    fill_holes: close openings and pockets the coil encloses (as shadowed glass of its far side).
    back: segments with a depth below this are the far side of a coil, mostly hidden: they get no
    diamonds (cut up by what hides them they would only make slivers) and the role "v_back"."""

    def __init__(self, c, w, d, head=None, cuts=(), turns=True, diamonds=None, dlen=1.15, phase=0.0, over=0.4,
                 min_seg=1.5, back=None, fill_holes=False, hide=None):
        c = np.asarray(c, float)
        w = np.asarray(w, float)
        d = np.asarray(d, float)
        seg = np.diff(c, axis=0)
        s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
        t = np.gradient(c, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        n = np.c_[-t[:, 1], t[:, 0]]
        self.c, self.w, self.d, self.s, self.n, self.t = c, w, d, s, n, t
        L, R = c + n * (w / 2)[:, None], c - n * (w / 2)[:, None]

        # ---- where to cut: the turns (x extremes) and the given arc lengths
        cut_s = list(cuts)
        if turns:                                      # True, or the arc length up to which to look (the coil)
            upto = s[-1] if turns is True else float(turns)
            tx = t[:, 0]
            for i in range(1, len(tx)):
                if np.sign(tx[i]) != np.sign(tx[i - 1]) and tx[i] != 0 and s[i] < upto:
                    cut_s.append(s[i])
        cut_s = sorted(x for x in cut_s if min_seg < x < s[-1] - min_seg)
        merged = []
        for x in cut_s:
            if not merged or x - merged[-1] > min_seg:
                merged.append(x)
        self.cut_s = merged
        idx = [0] + [int(np.searchsorted(s, x)) for x in merged] + [len(s) - 1]

        def half(i, forward):
            """The half-plane on one side of the cut square to the body at sample i."""
            p, tt = c[i], t[i]
            nn = np.array([-tt[1], tt[0]])
            k = 1 if forward else -1
            return Polygon([tuple(p + nn * 20), tuple(p + nn * 20 + tt * 20 * k), tuple(p - nn * 20 + tt * 20 * k),
                            tuple(p - nn * 20)])

        segs = []
        for a, b in zip(idx[:-1], idx[1:]):
            poly = unary_union([Polygon(np.vstack([L[j:j + 2], R[j:j + 2][::-1]])).buffer(0) for j in range(a, b)]
                               + [Point(*c[j]).buffer(w[j] / 2, 24) for j in range(a, b + 1)])
            if a > 0:
                poly = poly.intersection(half(a, True))
            if b < len(s) - 1:
                poly = poly.intersection(half(b, False))
            dep = float(d[a:b + 1].mean())
            segs.append(dict(poly=clean(poly), depth=dep, s0=s[a], s1=s[b],
                             kind="back" if back is not None and dep < back else "body"))
        if head is not None:
            segs.append(dict(poly=head, depth=1e9, s0=s[-1], s1=s[-1], kind="head"))
        self.pieces = segs
        cover = Polygon()
        for p in sorted(segs, key=lambda q: -q["depth"]):          # nearest first
            p["vis"] = clean(p["poly"].difference(cover)) if not cover.is_empty else p["poly"]
            cover = unary_union([cover, p["poly"]])
        if hide is not None:                           # what lies in front of the body (the sea he swims in)
            for p in segs:
                p["vis"] = clean(p["vis"].difference(hide))
            cover = cover.difference(hide)
        self.sil = clean(cover.buffer(0.01).buffer(-0.01))     # (no hairlines where segments meet at a cut)
        # gaps between stretches of the body narrower than glass can be (the tip of the wedge where a loop
        # meets the tail, say) are closed into the body, each into the stretch it shares most edge with
        closed = clean(self.sil.buffer(0.42).buffer(-0.42))
        if fill_holes:                                 # openings enclosed by the coil: its shadowed inside,
            closed = clean(unary_union([Polygon(g.exterior.coords) for g in polys(closed)]))
            # and pockets the body almost closes round (the inside of a turn of the coil)
            wide = clean(closed.buffer(0.8).buffer(-0.8))
            for g in polys(wide.difference(closed.buffer(0.002))):
                rim = g.boundary.intersection(closed.buffer(0.03)).length
                if g.area > 0.05 and rim > 0.6 * g.boundary.length:
                    closed = clean(unary_union([closed, g.buffer(0.004)]))
        for g in polys(closed.difference(self.sil.buffer(0.002))):
            if g.area < 1e-4:
                continue
            touching = [q for q in segs if g.buffer(0.03).intersection(q["vis"]).area > 1e-4]
            if fill_holes and g.area > 0.6 and any(q["kind"] == "back" for q in touching):
                q = min([q for q in touching if q["kind"] == "back"], key=lambda q: q["depth"])
            else:
                q = max(segs, key=lambda q: g.buffer(0.03).intersection(q["vis"]).area)
            q["vis"] = clean(unary_union([q["vis"], g.buffer(0.004)]).intersection(closed))
        self.sil = closed
        # what peeks out of a segment too thin to hold glass (a whole piece, or a thin spur of one) joins the
        # neighbour it shares most edge with
        for p in segs:
            if p["kind"] == "head" or p["vis"].is_empty:
                continue
            opened = clean(p["vis"].buffer(-0.4).buffer(0.4).intersection(p["vis"]))
            for g in polys(p["vis"].difference(opened.buffer(0.005))):
                if g.area < 1e-4:
                    continue
                best, bq = 0.0, None
                for q in segs:
                    if q is p or q["kind"] == "head":
                        continue
                    sh = g.buffer(0.03).intersection(q["vis"].buffer(0.03)).area
                    if sh > best:
                        best, bq = sh, q
                if bq is not None:
                    bq["vis"] = clean(unary_union([bq["vis"], g.buffer(0.01)]).intersection(self.sil))
                    p["vis"] = clean(p["vis"].difference(g.buffer(0.01)))
        for _ in range(40):                            # (bounded: a crumb between two crumbs stays put)
            moved = False
            for p in segs:
                if p["kind"] == "head":
                    continue
                for g in polys(p["vis"]):
                    if not thin(g):
                        continue
                    best, bq = 0.0, None
                    for q in segs:
                        if q is p or q["kind"] == "head":
                            continue
                        touching = [h for h in polys(q["vis"]) if h.distance(g) < 0.05]
                        if not touching or all(thin(h) for h in touching):
                            continue                   # never hand a crumb to another crumb
                        sh = g.buffer(0.03).intersection(q["vis"].buffer(0.03)).area
                        if sh > best:
                            best, bq = sh, q
                    if bq is None:
                        continue
                    bq["vis"] = clean(unary_union([bq["vis"], g.buffer(0.01)]).intersection(self.sil))
                    p["vis"] = clean(p["vis"].difference(g.buffer(0.01)))
                    moved = True
            if not moved:
                break
        self.leads = []
        for p in segs:
            self.leads += [g for g in flat(p["vis"].boundary) if g.length > 0.05]
        backs = [p["vis"] for p in segs if p["kind"] == "back"]
        self.back = clean(unary_union(backs)) if backs else Polygon()

        # ---- the diamond chain (dark panes, tip to tip along the back)
        self.diamond_polys, self.diamond_leads = [], []
        self.dark = Polygon()
        if diamonds:
            sa, sb = diamonds
            cands = []

            def diamond(a, D):
                ss = np.linspace(a, a + D, 25)
                cc = np.c_[np.interp(ss, s, c[:, 0]), np.interp(ss, s, c[:, 1])]
                nn = np.c_[np.interp(ss, s, n[:, 0]), np.interp(ss, s, n[:, 1])]
                nn /= np.linalg.norm(nn, axis=1)[:, None]
                ww = np.interp(ss, s, w)
                f = 1 - np.abs(np.linspace(-1, 1, 25))          # 0 at the tips, 1 at the middle
                up = cc + nn * (f * (ww / 2 + over))[:, None]
                lo = cc - nn * (f * (ww / 2 + over))[:, None]
                ring = np.vstack([up, lo[::-1]])
                h = ww.mean() / 2 + over
                # the area it should have, clipped to the tube (its side points cut flat by the edges)
                return Polygon(ring).buffer(0), (LineString(up), LineString(lo)), D * h * (1 - (over / h) ** 2)

            # the chain is laid out stretch by stretch (none straddles a cut, where the body turns sharply
            # and a diamond would buckle), at the phase along each stretch that keeps the most diamonds: a
            # diamond may be partly hidden by a nearer stretch, but never so that it, or the pale flank
            # beside it, is cut down to a crumb
            for p in segs:
                if p["kind"] != "body":
                    continue
                lo_s, hi_s = max(p["s0"], sa), min(p["s1"], sb)
                if hi_s - lo_s < 1.0:
                    continue
                D0 = dlen * np.interp((lo_s + hi_s) / 2, s, w)
                m = 0.12 * np.interp((lo_s + hi_s) / 2, s, w)
                if hi_s - lo_s - 2 * m < 0.8 * D0:
                    continue
                n_fit = max(int(round((hi_s - lo_s - 2 * m) / D0)), 1)
                # first choice: diamonds tiling the stretch end to end; then the same length slid along it
                layouts = [((hi_s - lo_s - 2 * m) / n_fit, 0.0)] + [(D0, ph) for ph in np.linspace(0, 1, 8, endpoint=False)]
                best = []
                for D, ph in layouts:
                    mine = []
                    a0 = lo_s + m + ph * D
                    while a0 + D <= hi_s - m + 1e-6:
                        poly, lines, area0 = diamond(a0, D)
                        tube = poly.intersection(p["poly"])
                        vis = poly.intersection(p["vis"])
                        if 0.75 < tube.area / area0 < 1.25 and vis.area > 0.45 * tube.area:
                            mine.append(dict(poly=poly, lines=lines, V=p["vis"]))
                        a0 += D
                    def crumbs_of(ds):
                        if not ds:
                            return [g for g in polys(p["vis"]) if crumb(g)]
                        D_u = unary_union([k["poly"] for k in ds])
                        return [g for g in polys(p["vis"].intersection(D_u)) + polys(p["vis"].difference(D_u))
                                if crumb(g)]

                    inherent = []                          # crumbs the body has anyway (no diamond to blame)
                    while mine:                            # drop diamonds that leave crumbs
                        todo = [g for g in crumbs_of(mine)
                                if not any(g.representative_point().distance(q) < 0.05 for q in inherent)]
                        if not todo:
                            break
                        g = todo[0]
                        bad = min(mine, key=lambda k: k["poly"].distance(g.representative_point()))
                        rest = [k for k in mine if k is not bad]
                        rp = g.representative_point()
                        if any(h.distance(rp) < 0.02 for h in crumbs_of(rest)):
                            inherent.append(rp)            # removing it would not help
                        else:
                            mine = rest
                    if len(mine) > len(best):
                        best = mine
                cands += best
            dark = []
            for k in cands:
                self.diamond_polys.append(k["poly"])
                for line in k["lines"]:
                    self.diamond_leads += [g for g in flat(line.intersection(k["V"])) if g.length > 0.05]
                dark.append(k["poly"].intersection(k["V"]))
            self.dark = clean(unary_union(dark)) if dark else Polygon()
        self.leads += self.diamond_leads

    def role(self, pt):
        if self.back.buffer(0.02).contains(pt) and not self.dark.buffer(-0.02).contains(pt):
            return "v_back"
        if self.dark.buffer(0.02).contains(pt):
            return "v_diamond"
        return "v_flank"


def body_textures(keep=None):
    """Painted glass for Sylvester's panes (mm). keep: geometry (mm) the textures stay clear of."""

    def diamond(pane, ctx):
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.32, 45) + hatch(reg, 0.32, -45)

    def flank(pane, ctx):
        return []

    def back(pane, ctx):
        """The far side of a coil, in shadow: one direction of hatching."""
        return hatch(pane.buffer(-0.08), 0.38, 45)

    def head(pane, ctx):
        return []

    return {"v_diamond": diamond, "v_flank": flank, "v_head": head, "v_back": back}
