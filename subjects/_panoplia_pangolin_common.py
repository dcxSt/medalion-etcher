"""Panoplia the Pangolin - the shared figure for both sides of the coin
(panoplia-pangolin: standing in the whole armour of God; panoplia-pangolin-sling: curled up in David's sling).

Both coins draw the same pangolin from here, so she is the same character on each side:
  * ONE continuous body outline, drawn STRAIGHT in a local frame (x along the body from the tip of the
    snout, x = -1.2, to the tip of the tail, x = L; y across it, y < 0 = the back, y > 0 = the belly;
    units are mm at scale 1): a long, slim, tubular snout, a small pointed head, the back rising to its
    deepest at the hips, and a long tail tapering to a point;
  * her SCALES, the coin's main texture: rows of big overlapping scales, each one a leaded pane with a
    painted line just inside its rounded free edge (a living stained-glass window). The rows hang one
    from the scalloped front of the next (scale_rows), two scales across, so the scales follow the body
    wherever it bends;
  * a SKIN LINE where the scales stop: over the eye, behind the jaw, along the bare belly;
  * a small eye, a shy heavy lid, and curved claws (claw()).

The straight figure is then BENT into a pose along a spine (Spine: the screen heading of the backbone at
a few stations) and placed (scale, origin). Two poses:
  * "stand" (front): reared up on her hind legs, leaning forward, head level, tail down on the ground;
  * "curl" (reverse): rolled into a ball - the back runs round a circle (curl_spine), the soft belly
    folds in, the head is held rigid and tucked in at the top of the ball, the tail comes round under
    her and curls up across her belly. The body is cut into segments along two rows of scales (head,
    body, tail) that are drawn in layers, so the tail lies over the body and the head over the tail.

pangolin(pose, scale, origin) returns her geometry in medallion mm (the panes, their painted marks, the
outline, the skin line, the eye, the head frame Hp(...) for helmets and faces). Also here: tessellate /
merge_small (no sliver panes), fill_specks (flood glass specks too small to etch), claw, limb, skin_tex.
"""
import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, polylabel, unary_union

from medallion_lib import catmull, flat, polys


def clean(g):
    """Snap to a grid and drop the grid again (SKILL.md: GEOS errors / lead blobs)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def inradius(p):
    p = max(polys(p), key=lambda q: q.area)
    return polylabel(p, 0.01).distance(p.exterior)


# ---------------------------------------------------------------------------
# the straight figure
# ---------------------------------------------------------------------------
L = 26.6                         # the tip of the tail
BACK = [(-1.0, -0.42), (-0.6, -0.56), (0.2, -0.64), (1.1, -0.76), (2.0, -1.02), (3.0, -1.42), (3.9, -1.72),
        (4.8, -2.05), (5.8, -2.45), (6.9, -2.9), (8.3, -3.35), (9.8, -3.72), (11.4, -3.98), (12.9, -4.02),
        (14.3, -3.8), (15.8, -3.42), (17.4, -2.98), (19.2, -2.5), (21.0, -2.02), (22.8, -1.55),
        (24.4, -1.1), (25.6, -0.7), (26.4, -0.32)]
BELLY = [(26.3, 0.3), (25.5, 0.55), (24.3, 0.85), (22.7, 1.2), (21.0, 1.55), (19.2, 1.92), (17.4, 2.35),
         (15.9, 2.85), (14.6, 3.3), (13.1, 3.55), (11.6, 3.5), (10.0, 3.3), (8.5, 2.98), (7.0, 2.58),
         (5.6, 2.15), (4.5, 1.7), (3.4, 1.28), (2.3, 0.88), (1.3, 0.6), (0.4, 0.5), (-0.55, 0.46), (-0.98, 0.36)]
NOSE = [(-1.22, -0.03)]
EYE = (2.95, -0.32)
HEAD_BACK = 4.6                  # the back of the skull (x); the head frame Hp(s, h) measures s from here
# where the scales stop: the forehead, over the eye, down behind the jaw, then along the bare belly
SKIN_LINE = [(1.9, -1.25), (2.5, -0.92), (3.4, -0.85), (4.3, -0.62), (4.95, 0.25), (5.7, 1.0), (7.0, 1.5),
             (8.7, 1.75), (10.5, 2.0), (12.3, 2.15), (13.8, 2.1), (14.9, 2.05), (16.0, 2.6)]
_SK = catmull(SKIN_LINE, n=10)


def body_local():
    return smooth(BACK + [(L, 0.0)] + BELLY + NOSE, n=10)


_XS = np.linspace(-1.2, L + 0.2, 640)


def _edges():
    b = body_local()
    top, bot = [], []
    for x in _XS:
        seg = LineString([(x, -10), (x, 10)]).intersection(b)
        ys = [c[1] for g in flat(seg) for c in g.coords] if not seg.is_empty else [0.0]
        top.append(min(ys))
        bot.append(max(ys))
    return np.array(top), np.array(bot)


_TOP, _BOT = _edges()


def wb(x):
    """Half-width of the body on the back's side at x."""
    return -np.interp(x, _XS, _TOP)


def wf(x):
    """Half-width of the body on the belly's side at x."""
    return np.interp(x, _XS, _BOT)


def skin_line():
    return LineString(_SK)


def band_bot(x):
    """Bottom of the scaled band at x: the skin line where it runs, else the belly edge."""
    x = np.asarray(x, float)
    b = np.interp(x, _SK[:, 0], _SK[:, 1])
    return np.where((x >= _SK[0, 0]) & (x <= _SK[-1, 0]), np.minimum(b, wf(x)), wf(x))


def band_y(x, v):
    """The point v of the way across the scaled band at x (v = 0: the back; v = 1: the skin line)."""
    top = -wb(x)
    return top + v * (band_bot(x) - top)


def scaled_region():
    """The part of the straight body covered in scales."""
    b = body_local()
    below = Polygon(list(_SK) + [(_SK[-1, 0] + 0.5, 8), (-1, 8), (-1, _SK[0, 1])]).buffer(0)
    return clean(b.difference(below))


# ---------------------------------------------------------------------------
# bending the figure into a pose
# ---------------------------------------------------------------------------
class Spine:
    """Bends the straight figure: the point at arc length x along a curve whose screen heading (degrees,
    y down; 0 = right, 90 = down) is interpolated between stations, pushed y along the belly-side normal.
    belly_k < 1 squeezes the belly side (a curled-up belly folds in)."""

    def __init__(self, st, hd, x0=-2.0, x1=L + 2.0, smooth_n=41, belly_k=1.0):
        self.belly_k = belly_k
        self.xs = np.linspace(x0, x1, 1500)
        h = np.radians(np.interp(self.xs, st, hd))
        k = np.ones(smooth_n) / smooth_n
        h = np.convolve(np.r_[[h[0]] * (smooth_n // 2), h, [h[-1]] * (smooth_n // 2)], k, mode="valid")
        self.h = h
        t = np.c_[np.cos(h), np.sin(h)]
        dx = np.diff(self.xs)
        p = np.vstack([[0.0, 0.0], np.cumsum((t[:-1] + t[1:]) / 2 * dx[:, None], axis=0)])
        self.p = p - p[np.searchsorted(self.xs, 0.0)]

    def __call__(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        x = np.clip(pts[:, 0], self.xs[0], self.xs[-1])
        px = np.interp(x, self.xs, self.p[:, 0])
        py = np.interp(x, self.xs, self.p[:, 1])
        a = np.interp(x, self.xs, self.h)
        y = np.where(pts[:, 1] > 0, pts[:, 1] * self.belly_k, pts[:, 1])
        return np.c_[px + y * np.sin(a), py - y * np.cos(a)]

    def geom(self, g):
        g = shapely.segmentize(g, 0.1)
        return shapely.transform(g, lambda c: self(c))


def curl_spine(Rb, th_neck=0.0, x_neck=6.0, head_in=0.0, tail_in=0.0, tail_from=23.0, n=700):
    """Stations for a ball: the spine runs at r = Rb - wb(x) round a fixed centre, so the back lies on the
    circle of radius Rb. head_in tucks the head that much inside the rim (fading out by x_neck); tail_in
    curls the end of the tail that much inward (from tail_from on). th_neck: the polar angle (screen
    degrees) of the spine at x_neck; the curl runs counter-clockwise from the snout to the tail.
    Returns (st, hd) for a Spine."""
    xs = np.linspace(-1.2, L + 0.1, n)
    f = np.clip((x_neck - xs) / x_neck, 0, 1)
    g = np.clip((xs - tail_from) / (L - tail_from), 0, 1)
    r = Rb - wb(xs) - head_in * f * f * (3 - 2 * f) - tail_in * g * g * (3 - 2 * g)
    phi = np.concatenate([[0], np.cumsum(np.diff(xs) / ((r[1:] + r[:-1]) / 2))])
    for _ in range(3):
        drdphi = np.gradient(r, phi)
        phi = np.concatenate([[0], np.cumsum(np.diff(xs) / np.sqrt(((r[1:] + r[:-1]) / 2) ** 2
                                                                    + ((drdphi[1:] + drdphi[:-1]) / 2) ** 2))])
    phi = -(phi - float(np.interp(x_neck, xs, phi))) + np.radians(th_neck)
    pts = np.c_[r * np.cos(phi), r * np.sin(phi)]
    d = np.gradient(pts, axis=0)
    hd = np.degrees(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
    return list(xs), list(hd)


_CURL_ST, _CURL_HD = curl_spine(Rb=7.0, th_neck=-85, head_in=0.6, tail_in=4.8, tail_from=20.0)

POSES = {
    # front: reared up on her hind legs, leaning forward, head level, the tail sweeping down to the ground
    "stand": dict(st=[0.0, 2.6, 6.5, 9.0, 12.5, 16.0, 19.0, 22.0, 24.6, 26.6],
                  hd=[170.0, 168.0, 134.0, 126.0, 130.0, 136.0, 144.0, 158.0, 180.0, 215.0],
                  origin=(29.7, 15.4)),
    # reverse: rolled into a ball. The body is cut along rows 0 and 6 into head | body | tail, drawn in the
    # order body, head, tail (the tail lies on top); the head is held rigid (head_pose: the back of the
    # skull at that posed point, the snout pointing that many degrees), tucked in at the top of the ball;
    # the scale tips stand proud of the back (serrate)
    "curl": dict(st=_CURL_ST, hd=_CURL_HD, origin=(0.0, 0.0), smooth_n=5, belly_k=0.6,
                 cut_rows=[0, 6], order=[1, 0, 2], head_pose=((-3.62, -2.51), 33.0), round_head=(1.9, 0.0, 2.3),
                 serrate=0.6),
}


# ---------------------------------------------------------------------------
# the scales
# ---------------------------------------------------------------------------
def scale_rows(x_start, x_end, a_target=2.6, aspect=0.62, nmax=2, h_min=1.0, power=0.75):
    """Rows of overlapping scales in (x, v), v across the scaled band. Each row hangs from the scalloped
    front of the row before it; each scale's free edge bulges toward the tail. Returns (arcs, fronts):
    arcs are local LineStrings (the scales' free edges); fronts[i] is (vs, xs), row i's scalloped front."""
    vs = np.linspace(-3.0, 4.0, 1401)
    front = np.full_like(vs, x_start)
    arcs, fronts = [], [(vs, front.copy())]
    i, prev_n = 0, None
    while True:
        xm = float(np.interp(0.5, vs, front))
        band = float(band_y(xm, 1.0) + wb(xm))
        n = int(np.clip(round(band / a_target), 1, nmax))
        h = max(aspect * band / n, h_min)
        if xm + h > x_end:
            break
        off = 0.5 if (i % 2) else 0.0
        if prev_n is not None and prev_n != n:
            off = 0.0 if n % 2 else 0.5
        ends = (np.arange(-3 * n - 1, 4 * n + 2) + off) / n
        new = np.full_like(vs, np.nan)
        for e0, e1 in zip(ends[:-1], ends[1:]):
            m = (vs >= e0 - 1e-9) & (vs <= e1 + 1e-9)
            x0, x1 = np.interp(e0, vs, front), np.interp(e1, vs, front)
            fr = (vs[m] - e0) / (e1 - e0)
            new[m] = x0 + (x1 - x0) * fr + h * np.sin(np.pi * fr) ** power
            vv = np.linspace(e0, e1, 21)
            ff = (vv - e0) / (e1 - e0)
            xx = x0 + (x1 - x0) * ff + h * np.sin(np.pi * ff) ** power
            c = np.array([(x_, float(band_y(x_, v_))) for x_, v_ in zip(xx, vv)])
            c = np.vstack([c[0] + (c[0] - c[1]) / np.linalg.norm(c[0] - c[1]) * 0.06, c,       # overshoot a
                           c[-1] + (c[-1] - c[-2]) / np.linalg.norm(c[-1] - c[-2]) * 0.06])   # little: clean nodes
            arcs.append(LineString(c))
        front = new
        fronts.append((vs, front.copy()))
        prev_n = n
        i += 1
    return arcs, fronts


def scale_marks(pane, inset=0.36):
    """Painted detail on one scale (straight local frame, free edge toward +x): a line just inside its
    rounded free edge, like the lip of a real pangolin scale."""
    x0, y0, x1, y1 = pane.bounds
    g = pane.buffer(-inset)
    if g.is_empty or pane.buffer(-(inset + 0.25)).is_empty:
        return []
    keep = Polygon([(x0 + 0.42 * (x1 - x0), -9), (x1 + 1, -9), (x1 + 1, 9), (x0 + 0.42 * (x1 - x0), 9)])
    return [l for q in polys(g) for l in flat(q.exterior.intersection(keep)) if l.length > 0.5]


def front_cut(front):
    """The local polygon on the head's side of a row's scalloped front, extended past the back and belly."""
    vs, xs = front
    m = (vs >= 0) & (vs <= 1)
    pts = [(float(x), float(band_y(x, v))) for v, x in zip(vs[m], xs[m])]
    pts = [(pts[0][0], -12.0)] + pts + [(pts[-1][0], 12.0)]
    return Polygon(pts + [(-5.0, 12.0), (-5.0, -12.0)]).buffer(0)


def serrate(body, fronts, x_from, x_to, depth):
    """Scale tips along the back: between the points where consecutive rows reach the back, the edge
    rises slowly and drops sharply (a saw edge pointing toward the tail). Returns body + teeth."""
    teeth = []
    xs = sorted(float(np.interp(0.0, f[0], f[1])) for f in fronts)
    xs = [x for x in xs if x_from <= x <= x_to]
    for x0, x1 in zip(xs[:-1], xs[1:]):
        if x1 - x0 < 0.4:
            continue
        tt = np.linspace(0, 1, 12)
        pts = [(x0 + (x1 - x0) * t, -wb(x0 + (x1 - x0) * t) - depth * np.sin(np.pi / 2 * t) ** 1.6) for t in tt]
        teeth.append(Polygon(pts + [(x1, -wb(x1) + 0.6), (x0, -wb(x0) + 0.6)]).buffer(0))
    return clean(unary_union([body] + teeth))


# ---------------------------------------------------------------------------
# glass-cutting helpers
# ---------------------------------------------------------------------------
def merge_small(panes, min_area=0.8, min_inr=0.33):
    """Fold every pane that is too small or too thin into the neighbour it shares the longest edge with."""
    panes = [p for p in panes if p.area > 1e-4]

    def bad(p):
        return p.area < min_area or inradius(p) < min_inr

    changed = True
    while changed:
        changed = False
        for i in sorted(range(len(panes)), key=lambda i: panes[i].area):
            p = panes[i]
            if not bad(p):
                continue
            best, bj = 0.0, None
            for j, q in enumerate(panes):
                if j != i:
                    sh = p.boundary.intersection(q.buffer(0.02)).length
                    if sh > best:
                        best, bj = sh, j
            if bj is None or best < 0.05:
                continue
            m = None
            for eps in (0.01, 0.03, 0.06):
                m = clean(unary_union([panes[bj], p.buffer(eps)]).buffer(-eps))
                if m.geom_type == "Polygon":
                    break
            if m.geom_type != "Polygon":
                continue
            panes[bj] = m
            del panes[i]
            changed = True
            break
    return panes


def tessellate(region, lines, min_area=0.9, min_inr=0.36):
    """Split `region` by `lines` into panes, with no sliver panes (see merge_small)."""
    net = unary_union([region.boundary] + [l.intersection(region.buffer(0.01)) for l in lines])
    panes = [clean(p) for p in polygonize(net) if region.buffer(0.01).contains(p.representative_point())]
    return merge_small(panes, min_area, min_inr)


def pane_edges(panes, sil=None):
    """Lead lines between panes (their boundaries), without the silhouette's own outline."""
    out = []
    for p in panes:
        b = p.exterior
        if sil is not None:
            b = b.difference(sil.boundary.buffer(0.03))
        out += [l for l in flat(b) if l.length > 0.05]
    return out


def fill_specks(sil, leads, w_inner=0.30, w_out=0.45, min_inr=0.24, min_area=0.32, k=1.0):
    """Where several leads meet at shallow angles (a claw on a rim, an outline over a seam) they can leave
    a speck of glass too small or thin to etch. This predicts the panes the builder will cut from `sil` with
    `leads` (design units, mapped to mm by k) and returns extra lead lines that flood every such speck, so
    it etches as part of the lead joint instead of a stray sliver."""
    lead = unary_union([l.buffer(w_inner / 2 / k, 8) for l in leads if l is not None and not l.is_empty]
                       + [sil.boundary.buffer(w_out / 2 / k, 8)])
    extra = []
    for p in polys(sil.difference(lead)):
        if p.area * k * k > 2.0 or not (p.area * k * k < min_area or inradius(p) * k < min_inr):
            continue
        x0, y0, x1, y1 = p.bounds
        extra.append(p.exterior)
        g = p.buffer(-0.1 / k)
        if not g.is_empty:
            extra += flat(g.boundary)
        for t in np.arange(-3, 3, 0.18 / k):                 # a fine cross-hatch: nothing is left open
            extra += flat(LineString([(x0 - 1, (y0 + y1) / 2 + t), (x1 + 1, (y0 + y1) / 2 + t)]).intersection(p))
        for t in np.arange(-3, 3, 0.18 / k):
            extra += flat(LineString([((x0 + x1) / 2 + t, y0 - 1), ((x0 + x1) / 2 + t, y1 + 1)]).intersection(p))
    return [e for e in extra if e.length > 0.01]


# ---------------------------------------------------------------------------
# claws, limbs, skin
# ---------------------------------------------------------------------------
def claw(base, direction, length, w0=0.42, bend=0.45, tip_w=0.06):
    """A curved, tapering claw from base along direction, hooking toward the right of travel by `bend`."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    t = np.linspace(0, 1, 16)
    c = np.asarray(base, float)[None, :] + np.outer(t * length, d) + np.outer(bend * length * t ** 2, n)
    seg = np.diff(c, axis=0)
    tg = np.vstack([seg, seg[-1:]])
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nn = np.c_[-tg[:, 1], tg[:, 0]]
    w = (w0 + (tip_w - w0) * t ** 1.2) / 2
    return Polygon(np.vstack([c + nn * w[:, None], (c - nn * w[:, None])[::-1]])).buffer(0)


def limb(joints, widths, n=10):
    """A tapered limb along a smooth centreline; widths given at each joint."""
    c = catmull(joints, n=n)
    idx = np.linspace(0, len(joints) - 1, len(c))
    w = np.interp(idx, np.arange(len(joints)), widths)
    w = np.convolve(np.r_[[w[0]] * 2, w, [w[-1]] * 2], np.ones(5) / 5, mode="valid")
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    return Polygon(np.vstack([c + nrm * w[:, None] / 2, (c - nrm * w[:, None] / 2)[::-1]])).buffer(0)


def skin_tex(pane, ctx=None, pitch=0.48, r=0.06, inset=0.22, seed=7):
    """Bare skin (face, belly, paws): a fine, even stipple, so it stands apart from the clear scales."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed + int(abs(x0) * 7 + abs(y0) * 3))
    out = []
    for j, y in enumerate(np.arange(y0, y1 + pitch, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1 + pitch, pitch):
            q = Point(x + rng.uniform(-0.08, 0.08), y + rng.uniform(-0.08, 0.08))
            if reg.contains(q):
                out.append(LineString(q.buffer(r, 8).exterior.coords))
    return out


# ---------------------------------------------------------------------------
# the figure
# ---------------------------------------------------------------------------
def pangolin(pose="stand", scale=1.0, origin=None):
    """Panoplia in a pose, scaled and placed (medallion mm). Returns a dict:
    body (outline), scaled (the scaled part), panes + marks (the scale panes and their painted lines),
    skin_line, outlines (each layered segment's visible outline), vis (each segment's visible part),
    eye, rim ((centre, radius) of the circle her back follows), W / Wp (map local geometry / points),
    Hp(s, h) (the head frame: s from the back of the skull toward the snout, h up toward the crown)."""
    P = POSES[pose]
    o = np.asarray(origin if origin is not None else P["origin"], float)
    S = Spine(P["st"], P["hd"], smooth_n=P.get("smooth_n", 41), belly_k=P.get("belly_k", 1.0))
    body_l = body_local()
    sc_l = scaled_region()
    arcs, fronts = scale_rows(4.6, L - 0.6)
    first = LineString([(fronts[0][1][0], -5), (fronts[0][1][0], 5)])      # the first row's top, across the crown
    if P.get("serrate"):
        body_l = serrate(body_l, fronts, 5.0, L - 1.0, P["serrate"])
        sc_l = clean(sc_l.union(body_l.difference(body_local().buffer(0.01))))

    def W(g):
        return shapely.affinity.affine_transform(S.geom(g), [scale, 0, 0, scale, o[0], o[1]])

    def Wp(p):
        q = S([p])[0] * scale + o
        return (float(q[0]), float(q[1]))

    hp = P.get("head_pose")
    cut_rows = P.get("cut_rows", [])
    if hp is not None:
        (nx, ny), psi = hp
        c_, s_ = np.cos(np.radians(psi)), np.sin(np.radians(psi))

        def Wh(g):                                     # the head, rigid: back of the skull at (nx, ny)
            g = shapely.affinity.affine_transform(g, [-c_, -s_, -s_, c_, nx + c_ * HEAD_BACK, ny + s_ * HEAD_BACK])
            return shapely.affinity.affine_transform(g, [scale, 0, 0, scale, o[0], o[1]])
    else:
        Wh = W

    def Whp(p):
        q = Wh(Point(p))
        return (float(q.x), float(q.y))

    def Wk(k):                                         # the map for segment k (0 is the head)
        return Wh if (k == 0 and hp is not None and cut_rows) else W

    lp = tessellate(sc_l, [a.intersection(sc_l.buffer(0.3)) for a in arcs] + [first], min_area=1.0, min_inr=0.38)
    typical = np.median([p.area for p in lp])

    # ---- segments cut along row fronts, drawn in layers: later in P["order"] lies on top ----
    segs_l, prev = [], None
    for c in [front_cut(fronts[i]) for i in cut_rows] + [None]:
        g = body_l if c is None else body_l.intersection(c)
        if prev is not None:
            g = g.difference(prev)
        segs_l.append(clean(g))
        prev = c if c is not None else prev
    if hp is not None and cut_rows and P.get("round_head"):
        # a rigid head meets the bent neck at an angle, and the back of its skull would stand out as a sharp
        # corner (it reads as an ear): round the back of the head off, and run the neck on under it
        cs, ch, cr = P["round_head"]
        keep = unary_union([Point(HEAD_BACK - cs, -ch).buffer(cr, 64),
                            Polygon([(-9, -9), (HEAD_BACK - cs, -9), (HEAD_BACK - cs, 9), (-9, 9)])])
        segs_l[0] = clean(segs_l[0].intersection(keep))
        segs_l[1] = clean(segs_l[1].union(body_l.intersection(
            Polygon([(HEAD_BACK - cs, -9), (HEAD_BACK + 0.2, -9), (HEAD_BACK + 0.2, 9), (HEAD_BACK - cs, 9)]))))
    order = P.get("order", list(range(len(segs_l))))
    segs = [clean(Wk(k)(g)) for k, g in enumerate(segs_l)]
    above = {}
    for k in range(len(segs)):
        up = [segs[j] for j in order[order.index(k) + 1:]]
        above[k] = unary_union(up) if up else None
    vis = [clean(segs[k].difference(above[k])) if above[k] is not None else segs[k] for k in range(len(segs))]

    panes, marks = [], []
    for p in lp:
        k = next((i for i, g in enumerate(segs_l) if g.buffer(0.02).contains(p.representative_point())), 0)
        wp = clean(Wk(k)(p))
        if cut_rows:
            wp = clean(wp.intersection(segs[k]))
        mk = [Wk(k)(l) for l in scale_marks(p)] if p.area > 0.55 * typical else []
        if above[k] is not None:
            wp = clean(wp.difference(above[k]))
            mk = [l.difference(above[k].buffer(0.15)) for l in mk]
            if wp.area < 0.75 * Wk(k)(p).area:
                mk = []
        for q in polys(wp):
            if q.area > 1e-3:
                panes.append(q)
                marks.append(mk)
    if cut_rows:                                       # the layering can leave slivers: fold them away
        kept = merge_small(panes, 1.0 * scale ** 2, 0.36)
        newm = []
        for q in kept:
            best = max(range(len(panes)), key=lambda i: panes[i].intersection(q).area)
            newm.append(marks[best] if panes[best].area > 0.8 * q.area else [])
        panes, marks = kept, newm

    body = clean(unary_union(segs))
    scaled = clean(unary_union([clean(Wk(k)(sc_l.intersection(segs_l[k].buffer(0.01)))).intersection(v)
                                for k, v in enumerate(vis)]))
    outlines, skin_lines = [], []
    for k in range(len(segs)):
        b = segs[k].boundary
        sl = Wk(k)(skin_line().intersection(segs_l[k].buffer(0.01)))
        if above[k] is not None:
            b = b.difference(above[k].buffer(-0.01))
            sl = sl.difference(above[k])
        outlines.append(b)
        skin_lines.append(sl)

    # the circle her back runs along (the rim of the ball when curled), fitted to the back's edge
    bk = np.array([Wp((x, -float(wb(x)))) for x in np.linspace(7.0, 24.0, 30)])
    A = np.c_[2 * bk, np.ones(len(bk))]
    cx, cy, cc = np.linalg.lstsq(A, (bk ** 2).sum(1), rcond=None)[0]
    rim = ((float(cx), float(cy)), float(np.sqrt(cc + cx * cx + cy * cy)))

    def Hp(s_, h_):
        return Whp((HEAD_BACK - s_, -h_))

    return dict(W=W, Wp=Wp, Hp=Hp, body=body, scaled=scaled, panes=panes, marks=marks, rim=rim,
                skin_line=unary_union(skin_lines), eye=Whp(EYE), vis=vis, outlines=outlines)
