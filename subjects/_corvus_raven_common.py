"""Corvus the Raven - the shared bird for corvus-raven (front) and corvus-raven-flood (reverse).

Both coins draw the same raven from here, so he is the same character on each side:
  * the heavy head: a flat crown sloping into a huge, deep beak with an arched culmen (a raven's
    "Roman nose", only a slight hook - a strong hook read as an eagle), nasal bristles over its base,
    a dark eye in a pale ring under a low, put-upon brow (sheepish, defensive);
  * the shaggy throat: pointed hackle feathers jutting from the throat, the raven's beard, drawn into
    the outline itself and repeated by a zig-zag lead (the "ruff") where they overlap the breast;
  * glossy black plumage in dark glass - cross-hatched head, body and tail, flight feathers in close
    lines along each feather with a bare shaft, the coverts a mid-tone band of small rounded feather
    ends - so he reads as a structured black bird, never a black blob; strong legs and feet painted
    solid black;
  * the long wedge-shaped tail: graduated feathers (the middle one longest) drawn as overlapping blades
    whose outline narrows in rounded steps to a point, split by a lead down the middle to the last step.

The head is drawn once in a head frame (origin at the eye, s toward the beak tip, h toward the throat)
and each pose places that frame and gives its own body, wing, tail and feet:
  fly()   - the front: coming in to land at the prophet's cave with a loaf in his beak; the near wing
            raised, its five fingered primaries spread round the hand (the primary coverts an arc
            round the hand's focus, so every finger is cut at the same depth), the tail fanned down,
            one foot thrust forward;
  perch() - the reverse: standing on a log, head up, hackles hanging fluffed from the chin, the wing
            folded along his side over the tail, both feet gripping. perch(s) scales him about his feet.
raven_role() and raven_textures() give his pane roles (all prefixed rv_, so none collide with the
style's role names) and painted glass.

Also here: small shape helpers and painters, rock_facets (Voronoi rock split into lit and shadowed
facets), tidy (folds sliver pieces of scenery into their neighbours, never snapping to a grid) and
fan_angles (a sliver-free fan of light shafts, as on the rooster).
Coordinates are millimetres on the coin (design units ~ mm), y down.
"""
import numpy as np
from shapely import affinity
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


def blade(cl, widths, n=14):
    """A tapered blade along a smooth centreline; widths interpolated along its arc length (0 = a point)."""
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


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def wedge(c, lo, hi, R=45.0):
    """A wedge from point c between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(c)] + [tuple(np.asarray(c) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


class Frame:
    """A local frame: s along the axis (tilted tilt_deg above +x, so the beak points up for tilt > 0),
    h at right angles (toward the throat). k scales it."""

    def __init__(self, base, tilt_deg, k=1.0):
        a = np.radians(tilt_deg)
        self.b = np.asarray(base, float)
        self.k = k
        self.u = np.array([np.cos(a), -np.sin(a)])
        self.n = np.array([-self.u[1], self.u[0]])

    def _init_from(self, b, u, n, k):
        self.b, self.u, self.n, self.k = np.asarray(b, float), u, n, k
        return self

    def p(self, s, h):
        return tuple(self.b + self.k * (s * self.u + h * self.n))

    def __call__(self, pts):
        return [self.p(s, h) for s, h in pts]


# ---------------------------------------------------------------------------------------------
# painters (mm)
# ---------------------------------------------------------------------------------------------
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
    return [g for g in out if g.length > minlen]


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-0.03)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return out


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbour it shares the longest
    edge with (preferring the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape. Returns [{"poly", "role", "leads"}]. (Never snapped to a grid: see SKILL.md.)"""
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
    """Angles (deg) of the edges of a fan of wedges from `apex` covering `region` from a_start to a_end, chosen to
    keep every piece the wedges cut out of the region fat (no slivers): each piece thinner than GOOD costs
    (GOOD - thinness)^2, and the path with the least total cost wins. Thinness = 2 * area / perimeter (~ width).
    (The same as the rooster's.)"""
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
# the head (head frame: origin at the eye, s toward the beak tip, h toward the throat; mm at k = 1)
# ---------------------------------------------------------------------------------------------
# nape -> crown -> flat forehead -> base of the culmen
CROWN = [(-2.55, -0.45), (-2.05, -1.1), (-1.05, -1.45), (0.1, -1.45), (0.95, -1.2), (1.45, -0.95)]
# the beak: deep at the base, the culmen arching down to a hooked tip over the lower mandible
BEAK = [(0.75, -0.75), (1.15, -1.0), (2.0, -0.95), (2.9, -0.78), (3.7, -0.45), (4.3, -0.02), (4.55, 0.36),
        (4.38, 0.56), (3.7, 0.56), (2.8, 0.56), (1.9, 0.62), (1.15, 0.72), (0.75, 0.55)]
GAPE = [(1.05, 0.2), (1.9, 0.19), (2.9, 0.23), (3.8, 0.33), (4.45, 0.5)]          # the line between the mandibles
BRISTLES = [(1.15, -0.95), (1.7, -0.92), (2.25, -0.86)]                            # nasal bristles over the culmen
CHIN = (0.85, 0.95)
# the shaggy throat: pointed hackles hanging from the throat, tips leaning back (tip, valley, tip, ...)
HACKLES = [(0.55, 1.95), (0.05, 1.5), (-0.45, 2.5), (-0.95, 1.95), (-1.5, 2.8), (-1.95, 2.15)]
EYE_R = 0.3
# where the head meets the throat: from the nape, under the eye, to the chin
NECK = [(-2.75, -0.9), (-2.25, 0.25), (-1.45, 0.95), (-0.4, 1.25), (0.55, 1.15), (1.15, 0.8)]


def head(H, hackles=HACKLES):
    """The head, placed by frame H. Returns the crown points, the throat zigzag, the beak polygon and marks.
    `hackles` lets a pose hang the throat's lancets its own way (back along a flying bird, down a perched one)."""
    return dict(
        crown=H(CROWN),
        throat=[H.p(*CHIN)] + H(hackles),
        beak=smooth(H(BEAK), n=8),
        gape=curve(H(GAPE), n=8),
        bristles=H(BRISTLES),
        eye=H.p(0.0, 0.0),
        eye_r=EYE_R * H.k,
        # the brow: a low, slightly worried line over the eye (sheepish, defensive)
        brow=curve(H([(-0.62, -0.42), (-0.15, -0.6), (0.38, -0.55), (0.62, -0.36)]), n=6),
        neck=curve(H(NECK), n=10),
        head_zone=Polygon(H([(-4.0, -3.0), (3.0, -3.0), (3.0, 0.0)]) + list(curve(H(NECK), n=10).coords)[::-1]
                          + H([(-4.0, -0.9)])).buffer(0),
        H=H,
    )


def outline(smooth_pts, throat, n=14):
    """ONE body outline: a smooth run (breast -> belly -> rump -> back -> nape -> crown -> forehead), then
    straight from the chin through the pointed hackles back to the start of the breast."""
    sm = [tuple(p) for p in catmull(smooth_pts, n=n)]
    return Polygon(sm + list(throat)).buffer(0)


def rounded_tips(edge_pts, tips, notch_depth, n=10):
    """A polyline along `edge_pts` (smooth) broken into rounded feather tips: `tips` tongues between
    sharp notches, each notch cut `notch_depth` in (to the left of travel). Returns the points."""
    base = LineString(catmull(edge_pts, n=20))
    L = base.length
    out = []
    for i in range(tips):
        for t in np.linspace(0, 1, n, endpoint=(i == tips - 1)):
            s = (i + t) / tips * L
            p = np.array(base.interpolate(s).coords[0])
            q = np.array(base.interpolate(min(s + 0.01, L)).coords[0]) - np.array(base.interpolate(max(s - 0.01, 0)).coords[0])
            q = unit(q)
            left = np.array([q[1], -q[0]])
            dent = notch_depth * (1 - np.sin(np.pi * t) ** 0.45)
            out.append(tuple(p + left * dent))
    return out


def wedge_tail(T, body):
    """The raven's wedge-shaped tail: five graduated feathers, the middle one longest and each pair outside it
    shorter, so the outline narrows in rounded steps to a point. Only their outline shows; a lead down the
    middle to the last step and one across it split the tail into two halves and the tip.
    T: base, tip, width (of a feather), outer (length of the outermost pair as a share of the middle one's),
    splay (deg, per pair). Returns (tail, leads, axis)."""
    tb, tt = np.array(T["base"]), np.array(T["tip"])
    ax = unit(tt - tb)
    nx = np.array([-ax[1], ax[0]])
    Lt = np.linalg.norm(tt - tb)
    w = T["width"]
    feathers = []
    for side in (-2, -1, 0, 1, 2):
        a = np.radians(T["splay"] * side)
        d = np.array([ax[0] * np.cos(a) - ax[1] * np.sin(a), ax[0] * np.sin(a) + ax[1] * np.cos(a)])
        share = 1.0 - (1.0 - T["outer"]) * abs(side) / 2
        L = Lt * share + 0.6
        b = tb + nx * side * w * T.get("spread", 0.42) - ax * 0.6
        end = b + d * (L - w * 0.5)
        f = blade([tuple(b), tuple(b + d * L * 0.5), tuple(end)], [w, w * 1.05, w], n=8)
        feathers.append(unary_union([f, Point(*end).buffer(w / 2, 32)]))
    tail = unary_union(feathers).buffer(0.1).buffer(-0.1)
    share1 = 1.0 - (1.0 - T["outer"]) / 2
    step = tb + ax * (Lt * share1 - w * 0.1)
    cross = LineString([tuple(step + nx * 3), tuple(step - nx * 3)]).intersection(tail.buffer(0.05))
    mid = LineString([tuple(tb - ax * 1.0), tuple(step)])
    leads = [cross.difference(body), mid.difference(body)]
    return tail, leads, ax


# ---------------------------------------------------------------------------------------------
# pose "fly" (front): coming in to land at the cave, loaf in beak, wing raised, tail fanned, feet forward
# ---------------------------------------------------------------------------------------------
FLY = dict(
    head=((21.75, 17.75), -10.0, 1.12),
    # breast -> belly -> vent -> rump (then the back up to the nape); the head adds crown and throat
    under=[(19.35, 21.1), (18.5, 22.25), (16.9, 23.2), (14.9, 23.55), (12.9, 23.25), (11.3, 22.6), (10.2, 21.85)],
    back=[(10.3, 20.7), (11.4, 19.7), (13.3, 18.6), (15.4, 17.75), (17.4, 17.1)],
    # the ruff: the hackles' lower edge across the breast, from the throat's last valley back up to the nape
    # (head frame)
    ruff=[(-1.95, 2.15), (-2.45, 2.95), (-2.85, 2.1), (-3.4, 2.75), (-3.65, 1.65), (-3.6, 0.5), (-3.55, -0.9)],
    tail=dict(base=(10.8, 21.6), tip=(4.45, 23.45), width=1.4, outer=0.56, splay=5.0, spread=0.3),
    wing_le=[(17.6, 17.2), (15.6, 16.95), (13.6, 16.35), (12.3, 15.35), (11.45, 13.55)],
    wing_focus=(11.4, 15.0),
    # the primaries graded like a real wingtip (the leading ones longest, the inner ones shorter): five equal
    # fingers read as a hand. The first one's tip pins the placement at the ring.
    finger_tips=[(7.85, 7.9), (6.08, 9.48), (4.91, 11.61), (4.6, 13.87), (5.11, 15.88)],
    finger_r=[13.95, 13.95, 13.9, 13.4, 12.6],        # each tip's distance from the coin's centre (the long ones pin
                                                      # the placement against the ring)
    finger_bend=0.55,
    # the whole wing swung down-and-back about the shoulder (deg; negative = down): clear of the collar, so the
    # builder pins him by the fingertips and tail at the ring and the wing never presses against the collar
    wing_rot=-12.0,
    wing_te=[(4.7, 16.7), (6.4, 17.75), (8.3, 18.6), (10.0, 19.35), (11.3, 20.05), (12.2, 20.55)],
    wing_root=[(14.4, 19.75), (16.6, 18.45)],                   # (inside the body) back to the shoulder
    # the coverts' lower edge: a row of small rounded feather ends from the hand back to the root
    cov_r=3.3,                                                  # the primary coverts: an arc this far round the focus
    coverts=[(10.4, 16.75), (12.6, 17.55), (14.9, 18.1), (16.9, 18.1), (17.6, 18.6)],   # then along the arm to the root
    loaf=dict(c=(4.2, 1.45), rx=1.8, ry=1.4, rot=-10.0),      # in the head frame
    leg=dict(hip=(16.3, 23.1), ank=(17.7, 25.35), toes=[(19.0, 26.95), (19.75, 26.2), (19.95, 25.15)], hind=(16.4, 26.4)),
)


def fringe(pts, tips, depth, n=10):
    """A smooth line through pts broken into `tips` rounded feather ends bulging `depth` to the right of travel."""
    return rounded_tips(pts, tips, -depth, n=n)


def fly(pitch=0.0, pivot=None, **over):
    """The flying raven. `pitch` (deg) tips him nose-up (negative) about `pivot` (default his eye), as he flares to
    land; `over` overrides entries of FLY (e.g. wing_rot)."""
    G = _fly(over)
    return posed(G, pivot or FLY["head"][0], pitch) if pitch else G


def _rot_pts(pts, c, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(c, float)
    return [tuple(c + R @ (np.asarray(p, float) - c)) for p in pts]


def _ring_len(fc, d, r, c0=(17.5, 17.5)):
    """How far from fc along unit d to reach distance r from the coin's centre."""
    q = np.asarray(fc, float) - np.asarray(c0, float)
    b = 2 * d @ q
    return (-b + np.sqrt(b * b - 4 * (q @ q - r * r))) / 2


def _fly(over=None):
    F = dict(FLY)
    F.update(over or {})
    S, wr = F["wing_le"][0], F["wing_rot"]
    for k_ in ("wing_le", "wing_te", "wing_root", "coverts", "finger_tips"):
        F[k_] = _rot_pts(F[k_], S, wr)
    F["wing_focus"] = _rot_pts([F["wing_focus"]], S, wr)[0]
    fc0 = np.asarray(F["wing_focus"], float)
    tips = []
    for t, r in zip(F["finger_tips"], F["finger_r"]):
        d = unit(np.asarray(t) - fc0)
        tips.append(tuple(fc0 + d * _ring_len(fc0, d, r)))
    F["finger_tips"] = tips
    H = Frame(*F["head"])
    hd = head(H)
    th = hd["throat"]
    body = outline([th[-1]] + F["under"] + F["back"] + hd["crown"], th)

    # the tail, fanned for landing: a long wedge of graduated feathers (the middle pair longest)
    tail, tail_leads, ax = wedge_tail(F["tail"], body)
    tail_axis = LineString([F["tail"]["base"], F["tail"]["tip"]])

    # the near wing, raised: arm along the back, the hand up the left shoulder, five fingered primaries
    fc = np.array(F["wing_focus"])
    fingers, partings = [], []
    tips = [np.asarray(t) for t in F["finger_tips"]]
    for tp in tips:
        d = unit(tp - fc)
        nb = np.array([d[1], -d[0]])                             # bend each finger a little toward the trailing edge
        L = np.linalg.norm(tp - fc)
        tip_c = tp - d * 0.46
        cl = [tuple(fc + d * 1.0), tuple(fc + d * L * 0.55), tuple(fc + d * L * 0.8 - nb * F["finger_bend"] * 0.5),
              tuple(tip_c - nb * F["finger_bend"])]
        cl[0] = tuple(fc)
        # a primary tapers to a narrow, rounded tip (broad round ends read as a gloved hand)
        fingers.append(unary_union([blade(cl, [1.7, 1.7, 1.3, 0.9], n=10), Point(*cl[-1]).buffer(0.45, 32)]))
    le = [tuple(p) for p in catmull(F["wing_le"], n=10)]
    te = rounded_tips(F["wing_te"], 6, 0.45)
    hand_edge = [tuple(fc + (t - fc) * 0.52) for t in tips]
    hand = Polygon(le + hand_edge + te + F["wing_root"]).buffer(0)
    wing = unary_union([hand] + fingers).buffer(0.1).buffer(-0.1)
    angs = [np.degrees(np.arctan2(*(t - fc)[::-1])) for t in tips]
    arc = [tuple(fc + F["cov_r"] * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
           for a in np.linspace(angs[0] + 16, (angs[-1] - 360 if angs[-1] > 0 else angs[-1]) - 12, 9)]
    sec_start = np.array(arc[-1])
    cov = fringe(arc + F["coverts"], 9, -0.4)
    d0 = unit(np.array(cov[0]) - fc)
    cov = [tuple(np.array(cov[0]) + d0 * 1.5)] + cov            # start it outside, so it ends on the outline
    cov_line = LineString(cov).intersection(wing.buffer(0.02))
    cov_line = max(flat(cov_line), key=lambda g: g.length)
    cov_zone = Polygon(le + cov[::-1]).buffer(0)
    coverts = cov_zone.intersection(wing)
    # partings: between the fingers in to the coverts; the last primary | the secondaries; the secondaries from
    # the trailing edge's notches up to the coverts (all clipped at the coverts' edge)
    for a, b in zip(tips[:-1], tips[1:]):
        m = (a + b) / 2
        partings.append(LineString([tuple(fc + (m - fc) * 0.15), tuple(fc + (m - fc) * 0.75)]))
    base = LineString(catmull(F["wing_te"], n=20))
    # the last primary | the secondaries: from the trailing edge's first notch in to the coverts; then the
    # secondaries fan from the trailing edge's notches up to points spaced along the coverts' edge
    e0 = np.array(base.coords[0])
    c0_ = cov_line.project(Point(*sec_start))
    c1_ = cov_line.length
    partings.append(LineString([tuple(e0 + np.array([-0.5, 0.25])), tuple(sec_start + (sec_start - e0) * 0.15)]))
    for i in range(1, 6):
        q = np.array(base.interpolate(i / 6 * base.length).coords[0])
        c = np.array(cov_line.interpolate(c0_ + (c1_ - c0_) * i / 6.3).coords[0])
        d = unit(c - q)
        partings.append(LineString([tuple(q - d * 0.6), tuple(c + d * 0.6)]))
    partings = [pp.difference(cov_zone).intersection(wing.buffer(0.02)) for pp in partings]

    lc = np.array(H.p(*F["loaf"]["c"]))
    loaf = affinity.rotate(affinity.scale(Point(*lc).buffer(1.0, 64), F["loaf"]["rx"], F["loaf"]["ry"]),
                           F["loaf"]["rot"], origin=tuple(lc))

    lg = F["leg"]
    shank = blade([lg["hip"], lg["ank"]], [1.2, 1.0], n=4)
    toes = [blade([lg["ank"], t], [0.44, 0.4, 0.16], n=3) for t in lg["toes"] + [lg["hind"]]]
    leg = unary_union([shank, Point(*lg["ank"]).buffer(0.42, 24)] + toes).buffer(0.12).buffer(-0.12)
    leg = Polygon(leg.exterior)                                   # (no pinholes between the toes)

    beak = hd["beak"]
    ruff = LineString(H(F["ruff"]))
    body_in = body.buffer(-0.02)
    parts = {"body": body, "beak": beak, "tail": tail, "wing": wing, "loaf": loaf, "leg": leg}
    leads = [beak.exterior.intersection(loaf.buffer(0.05)), body.exterior.intersection(beak),
             loaf.exterior.difference(beak.buffer(-0.02)),
             ruff.difference(wing.buffer(-0.15)),
             body.exterior.intersection(tail.buffer(0.05)).difference(wing)] + [l.difference(wing) for l in tail_leads] + \
            [wing.exterior.intersection(body_in.union(tail.buffer(0.05))), cov_line] + partings + \
            [body.exterior.intersection(leg.buffer(0.05))]
    throat = Polygon(list(H(F["ruff"])) + list(hd["neck"].coords)[::-1][:-1] + list(th)).buffer(0)
    zones = {"body": body, "beak": beak, "tail": tail, "wing": wing, "loaf": loaf, "leg": leg,
             "head": hd["head_zone"], "throat": throat.buffer(0.3).intersection(body).difference(hd["head_zone"]),
             "coverts": coverts, "fingers": unary_union(fingers),
             "tail_axis": tail_axis, "wing_focus": fc}
    marks = {"eyes": [(hd["eye"], hd["eye_r"])], "head": hd, "head_c": H.p(-0.4, -0.2),
             "body_axis": unit(np.array(F["back"][-1]) - np.array(F["back"][0])), "tail_dir": ax,
             "leg_axis": (lg["hip"], lg["ank"])}
    return {"parts": parts, "leads": leads, "zones": zones, "marks": marks}


# ---------------------------------------------------------------------------------------------
# pose "perch" (reverse): hunched on a drifting log over the flood, wing folded, hackles fluffed
# ---------------------------------------------------------------------------------------------
PERCH = dict(
    head=((22.3, 17.2), -8.0, 1.2),
    # the throat hangs down from the chin (he stands with his head up), the hackles fluffed out
    hackles=[(0.75, 2.0), (0.2, 1.7), (0.25, 2.85), (-0.35, 2.4), (-0.3, 3.6), (-0.95, 3.1), (-0.95, 4.2),
             (-1.55, 3.6)],
    # breast -> belly -> vent -> under the tail (then the back up to the nape)
    under=[(20.35, 22.5), (20.0, 23.8), (18.6, 24.8), (16.6, 25.05), (14.8, 24.5), (13.5, 23.5)],
    back=[(12.75, 22.3), (13.1, 21.0), (14.2, 19.7), (15.9, 18.3), (17.7, 17.1)],
    ruff=[(-1.55, 3.6), (-2.2, 4.1), (-2.9, 4.0), (-3.5, 3.2), (-3.9, 2.5)],
    tail=dict(base=(13.5, 22.4), tip=(7.5, 25.35), width=1.4, outer=0.6, splay=3.0, spread=0.35),
    # the folded wing: along his side from the shoulder to the primaries' tips, lying over the tail
    wing_top=[(19.2, 17.6), (17.4, 17.85), (15.4, 18.95), (13.5, 20.3), (11.5, 21.7), (9.7, 22.95)],
    wing_bot=[(10.3, 23.55), (12.4, 23.25), (14.6, 22.65), (16.8, 21.75), (18.6, 20.6), (19.8, 19.3), (19.85, 18.2)],
    cov=[(20.6, 20.7), (19.0, 21.0), (17.4, 20.45), (16.1, 19.35), (15.5, 18.3)],    # the coverts' lower edge
    feet_y=27.15,
    legs=[dict(hip=(16.6, 24.6), ank=(16.4, 26.95), toes=[(17.9, 27.2), (18.2, 27.75)], hind=(15.15, 27.25)),
          dict(hip=(19.2, 24.2), ank=(19.45, 26.95), toes=[(20.95, 27.2), (21.25, 27.75)], hind=(18.3, 27.25))],
    pupil=(-0.2, 0.0),                       # (head frame) a sidelong glance back toward the Ark
)


def posed(G, org, rot=0.0, s=1.0, dx=0.0, dy=0.0):
    """Move a whole posed bird (parts, leads, zones, marks): rotate by `rot` degrees (screen sense, y down:
    positive turns clockwise) and scale by s about `org`, then translate by (dx, dy)."""
    a = np.radians(rot)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    o = np.asarray(org, float)
    mat = [s * R[0, 0], s * R[0, 1], s * R[1, 0], s * R[1, 1],
           o[0] - s * (R[0] @ o) + dx, o[1] - s * (R[1] @ o) + dy]

    def tp(p):
        return tuple(o + s * (R @ (np.asarray(p, float) - o)) + [dx, dy])

    def tf(g):
        if g is None:
            return None
        if hasattr(g, "geom_type"):
            return affinity.affine_transform(g, mat)
        if isinstance(g, Frame):
            return Frame.__new__(Frame)._init_from(tp(g.b), R @ g.u, R @ g.n, g.k * s)
        if isinstance(g, np.ndarray) and g.shape == (2,):
            return np.array(tp(g))
        if isinstance(g, list):
            return [tf(v) for v in g]
        if isinstance(g, dict):
            return {k: tf(v) for k, v in g.items()}
        if isinstance(g, tuple) and len(g) == 2 and np.isscalar(g[0]):
            return tp(g)
        if isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], tuple):
            return (tp(g[0]), g[1] * s)
        return g

    out = {k: tf(v) for k, v in G.items() if k != "marks"}
    m = dict(G["marks"])
    hd = dict(m["head"])
    for k_ in ("beak", "gape", "neck", "head_zone", "brow", "H"):
        hd[k_] = tf(hd[k_])
    for k_ in ("crown", "throat", "bristles"):
        hd[k_] = [tp(p) for p in hd[k_]]
    hd["eye"] = tp(hd["eye"])
    hd["eye_r"] = hd["eye_r"] * s
    m["head"] = hd
    m["eyes"] = [(tp(c), r * s) for c, r in m["eyes"]]
    m["head_c"] = tp(m["head_c"])
    m["leg_axis"] = tuple(tp(p) for p in m["leg_axis"])
    for k_ in ("body_axis", "tail_dir"):
        m[k_] = R @ np.asarray(m[k_], float)
    out["marks"] = m
    return out


def perch(s=1.0, dx=0.0, dy=0.0):
    """The perched raven, scaled by s about his feet (on the log) and moved by (dx, dy)."""
    return posed(_perch(), (17.9, PERCH["feet_y"]), 0.0, s, dx, dy)


def _perch():
    F = PERCH
    H = Frame(*F["head"])
    hd = head(H, F["hackles"])
    th = hd["throat"]
    body = outline([th[-1]] + F["under"] + F["back"] + hd["crown"], th)

    tail, tail_leads, ax = wedge_tail(F["tail"], body)
    tail_axis = LineString([F["tail"]["base"], F["tail"]["tip"]])

    # the folded wing: coverts up front, then the long flight feathers lying back along it to the tips
    wt = [tuple(p) for p in catmull(F["wing_top"], n=10)]
    wb = [tuple(p) for p in catmull(F["wing_bot"], n=10)]
    wing = Polygon(wt + wb).buffer(0.15).buffer(-0.15)
    cov = fringe(F["cov"], 5, 0.4)
    cov_ext = [tuple(np.array(cov[0]) + unit(np.array(cov[0]) - np.array(cov[2])) * 1.5)] + cov + \
              [tuple(np.array(cov[-1]) + unit(np.array(cov[-1]) - np.array(cov[-3])) * 1.5)]
    cov_line = LineString(cov_ext).intersection(wing.buffer(0.02))
    cov_zone = Polygon(cov_ext + [(30, 5), (5, 5)]).buffer(0).intersection(wing)
    # flight feathers: partings running back along the wing from the coverts, each swinging out to the wing's
    # edge before the tip (so the longest primary makes the tip, and no feathers taper to slivers)
    partings = []
    top, bot = LineString(wt), LineString(wb[::-1])
    for f, t_end, to_top in ((0.36, 0.8, True), (0.68, 0.72, False)):
        pts = []
        for t in np.linspace(0, t_end, 10):
            a = np.array(top.interpolate(t, normalized=True).coords[0])
            b = np.array(bot.interpolate(t, normalized=True).coords[0])
            ff = f + ((0.0 if to_top else 1.0) - f) * max(0.0, (t - t_end * 0.6) / (t_end * 0.4)) ** 1.6
            pts.append(tuple(a + (b - a) * ff))
        end = np.array(pts[-1])
        pts.append(tuple(end + unit(end - np.array(pts[-3])) * 0.8))
        partings.append(curve(pts, n=4).difference(cov_zone).intersection(wing.buffer(0.02)))

    legs = []
    for lg in F["legs"]:
        shank = blade([lg["hip"], lg["ank"]], [1.15, 1.0], n=4)
        toes = [blade([lg["ank"], t], [0.44, 0.4, 0.18], n=3) for t in lg["toes"] + [lg["hind"]]]
        legs.append(unary_union([shank, Point(*lg["ank"]).buffer(0.42, 24)] + toes))
    leg = unary_union([Polygon(q.exterior) for q in polys(unary_union(legs).buffer(0.12).buffer(-0.12))])

    beak = hd["beak"]
    ruff = LineString(H(F["ruff"]))
    parts = {"body": body, "beak": beak, "tail": tail, "wing": wing, "leg": leg}
    leads = [body.exterior.intersection(beak), ruff.difference(wing.buffer(-0.04)),
             body.exterior.intersection(tail.buffer(0.05)).difference(wing)] + [l.difference(wing) for l in tail_leads] + \
            [wing.exterior.intersection(body.buffer(0.05).union(tail.buffer(0.05))), cov_line] + partings + \
            [body.exterior.intersection(leg.buffer(0.05)), leg.boundary.difference(body.buffer(-0.02))]
    throat = Polygon(list(H(F["ruff"])) + list(hd["neck"].coords)[::-1][:-1] + list(th)).buffer(0)
    zones = {"body": body, "beak": beak, "tail": tail, "wing": wing, "loaf": None, "leg": leg,
             "head": hd["head_zone"], "throat": throat.buffer(0.3).intersection(body).difference(hd["head_zone"]),
             "coverts": cov_zone, "tail_axis": tail_axis}
    marks = {"eyes": [(H.p(*F["pupil"]), hd["eye_r"])], "head": hd, "head_c": H.p(-0.4, -0.2),
             "body_axis": unit(np.array(F["back"][-1]) - np.array(F["back"][0])), "tail_dir": ax,
             "leg_axis": (F["legs"][0]["hip"], F["legs"][0]["ank"])}
    return {"parts": parts, "leads": leads, "zones": zones, "marks": marks}


def rock_facets(region, seeds, light=(-0.6, -0.8), tilt=28.0):
    """Faceted rock: Voronoi cells round `seeds` clipped to `region`, each split by a ridge into a facet facing
    the light ("lit") and one turned away ("shade"). Returns [(poly, "lit"|"shade")]. (Like the fox's den.)"""
    from shapely.geometry import MultiPoint
    from shapely.ops import polygonize, voronoi_diagram
    env = region.envelope.buffer(10)
    cells = voronoi_diagram(MultiPoint([tuple(s_) for s_ in seeds]), envelope=env)
    L = unit(light)
    out = []
    for i, cell in enumerate(sorted(cells.geoms, key=lambda c: (c.centroid.y, c.centroid.x))):
        cell = cell.intersection(region)
        for cp in polys(cell):
            if cp.area < 0.05:
                continue
            c = np.array(cp.centroid.coords[0])
            a = np.radians(90 + (tilt if i % 2 else -tilt))       # ridges run roughly downhill, zig-zagging
            d = np.array([np.cos(a), np.sin(a)])
            ridge = LineString([c - d * 30, c + d * 30])
            halves = [h for h in polygonize(unary_union([cp.exterior, ridge]))
                      if h.area > 0.01 and cp.buffer(1e-6).contains(h.representative_point())]
            if len(halves) < 2:
                out.append((cp, "lit"))
                continue
            nrm = np.array([-d[1], d[0]])
            for h in halves:
                hc = np.array(h.centroid.coords[0])
                side = np.sign((hc - c) @ nrm)
                out.append((h, "lit" if side * (nrm @ L) > 0 else "shade"))
    return out


# ---------------------------------------------------------------------------------------------
# his panes and painted glass (shared by both coins)
# ---------------------------------------------------------------------------------------------
def raven_role(G):
    """role_of for his panes (design units). Returns None for points not on him."""
    z = G["zones"]

    def role(pt):
        if z["loaf"] is not None and z["loaf"].buffer(0.02).contains(pt) and not z["beak"].contains(pt):
            return "rv_loaf"
        if z["beak"].buffer(0.02).contains(pt) and not z["body"].buffer(-0.1).contains(pt):
            return "rv_beak"
        if z["leg"].buffer(0.02).contains(pt) and not z["body"].buffer(-0.05).contains(pt):
            return "rv_leg"
        if z["tail"].buffer(0.02).contains(pt) and not z["body"].contains(pt):
            return "rv_tail"
        if z["wing"].buffer(0.02).contains(pt):
            if z["coverts"].buffer(0.02).contains(pt):
                return "rv_covert"
            return "rv_quill"
        if z["head"].contains(pt) or z["throat"].contains(pt):
            return "rv_head"
        return "rv_body"
    return role


def polylabel_pt(g):
    from shapely.ops import polylabel
    big = max(polys(g), key=lambda q: q.area)
    return polylabel(big, 0.01).coords[0]


def raven_textures(G):
    """The painted detail of his panes (mm). G is the posed bird (design units)."""
    z, m = G["zones"], G["marks"]
    hd = m["head"]
    H = hd["H"]

    def head_tex(pane, ctx):
        """Head and throat: black glass (cross-hatched) with a pale ring round the eye; below the line of the
        jaw the shaggy hackles hang in long strokes, each lancet its own little fan."""
        reg = pane.buffer(-0.08)
        e = ctx.Tp([hd["eye"]])[0]
        er = hd["eye_r"] * ctx.k
        neck = ctx.T(hd["head_zone"])
        upper = reg.intersection(neck)
        lower = reg.difference(neck)
        ring = Point(*e).buffer(er + 0.27, 32)
        out = hatch(upper.difference(ring), 0.34, 45) + hatch(upper.difference(ring), 0.34, -45)
        # the hackles: strokes hanging down and back, along the head frame's h axis
        hv = H.n * np.sign(H.k)
        ang = np.degrees(np.arctan2(hv[1], hv[0])) + 12
        out += hatch(lower, 0.3, ang)
        return out

    def beak_tex(pane, ctx):
        """The great beak: lines along it, bunched toward the gape; a bright highlight along the culmen."""
        reg = pane.buffer(-0.09)
        up = ctx.T(hd["gape"])
        out = []
        for o in np.arange(0.14, 1.4, 0.24):
            g = up.offset_curve(o)
            out += flat(g.intersection(reg))
        for o in np.arange(-0.15, -0.6, -0.22):
            g = up.offset_curve(o)
            out += flat(g.intersection(reg))
        # nasal bristles over the base of the culmen
        br = ctx.Tp(hd["bristles"])
        for i, p in enumerate(br):
            d = unit(ctx.Tp([H.p(4.2, 0.3)])[0] - p)
            out += flat(LineString([p, p + d * 0.55 + np.array([0, 0.05])]).intersection(reg))
        return [g for g in out if g.length > 0.15]

    def body_tex(pane, ctx):
        """Glossy black plumage: dark glass (lines along the body, crossed), with a bare streak of sheen
        where the light catches the upper side."""
        reg = pane.buffer(-0.1)
        ax = m["body_axis"]
        a = np.degrees(np.arctan2(ax[1], ax[0]))
        lit = reg.intersection(affinity.translate(reg, -ctx.light[0] * 0.9, -ctx.light[1] * 0.9)).difference(
            affinity.translate(reg, -ctx.light[0] * 0.45, -ctx.light[1] * 0.45))
        out = hatch(reg, 0.32, a)
        out += hatch(reg.difference(lit.buffer(0.05)), 0.36, a + 62)
        return out

    def covert_tex(pane, ctx):
        """Wing coverts: dark glass, painted with rows of small rounded feather ends."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        pit = 0.62
        th = np.linspace(0, np.pi, 12)
        out = []
        for row, y in enumerate(np.arange(y0 - pit, y1 + pit, pit * 0.78)):
            for x in np.arange(x0 - pit + (pit / 2 if row % 2 else 0), x1 + pit, pit):
                out += flat(LineString(np.c_[x + pit / 2 * np.cos(th), y + pit / 2 * np.sin(th)]).intersection(reg))
        out = [g for g in out if g.length > 0.3]
        return out + hatch(reg, 0.42, -30)

    def quill_tex(pane, ctx):
        """Flight feathers: dark glass, lines along the feather crossed by finer ones, a bare shaft down the
        middle so each feather reads on its own."""
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        mrr = pane.minimum_rotated_rectangle
        c = np.array(mrr.exterior.coords)[:4]
        e1, e2 = c[1] - c[0], c[2] - c[1]
        d = unit(e1 if np.linalg.norm(e1) > np.linalg.norm(e2) else e2)
        a = np.degrees(np.arctan2(d[1], d[0]))
        cen = np.array(polylabel_pt(pane))
        # close lines along the feather, the middle one left out: a thin bare shaft
        out = hatch(reg, 0.2, a)
        shaft = LineString([cen - d * 20, cen + d * 20]).buffer(0.09)
        return [g for g in out if not shaft.contains(g.interpolate(0.5, normalized=True))]

    def tail_tex(pane, ctx):
        """Tail feathers: dark glass, lines along the tail crossed by finer ones."""
        reg = pane.buffer(-0.1)
        ta = m["tail_dir"]
        a = np.degrees(np.arctan2(ta[1], ta[0]))
        return hatch(reg, 0.3, a + 38) + hatch(reg, 0.3, a - 38)

    def leg_tex(pane, ctx):
        """Strong black legs: painted solid (a raven's legs and feet are jet black)."""
        return solid(pane.buffer(0.02))

    def loaf_tex(pane, ctx):
        """The loaf: a golden crust (dots), scored across the top with a cross, a line round its foot."""
        reg = pane.buffer(-0.12)
        c = np.array(ctx.T(z["loaf"]).centroid.coords[0])
        r = np.sqrt(ctx.T(z["loaf"]).area / np.pi)
        cross = unary_union([LineString([c + np.array([-r * 0.62, -r * 0.1]), c + np.array([r * 0.62, r * 0.1])]).buffer(0.16),
                             LineString([c + np.array([0.08, -r * 0.62]), c + np.array([-0.08, r * 0.62])]).buffer(0.16)])
        out = [g for g in flat(cross.exterior.intersection(reg))]
        x0, y0, x1, y1 = pane.bounds
        for row, y in enumerate(np.arange(y0 + 0.2, y1, 0.5)):
            for x in np.arange(x0 + (0.25 if row % 2 else 0), x1, 0.5):
                q = Point(x, y)
                if reg.buffer(-0.08).contains(q) and not cross.buffer(0.18).contains(q):
                    out.append(LineString(q.buffer(0.075, 8).exterior.coords))
        return out

    return {"rv_head": head_tex, "rv_beak": beak_tex, "rv_body": body_tex, "rv_covert": covert_tex,
            "rv_quill": quill_tex, "rv_tail": tail_tex, "rv_leg": leg_tex, "rv_loaf": loaf_tex}
