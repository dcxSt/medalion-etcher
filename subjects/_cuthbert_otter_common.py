"""Cuthbert the Otter - the shared figure for cuthbert-otter (front) and cuthbert-otter-nets (reverse).

One otter, drawn once and posed per coin. His head is the same on both sides (otter_head): a broad flat
skull, a small round ear set far back, a blunt muzzle with a whisker pad and a solid dark nose pad at its
tip, long whiskers, a closed eye (a lid curving down in prayer on the front, curving up with joy on the
reverse) and a small smile. His head, neck and body are ONE outline on each coin (a tapered blade along a
smooth spine, unioned with the head and filleted), so he reads as one sleek animal.

His markings are the same on both coins:
  * glossy fur: close dashed strokes that flow along his spine and on up his head to the nose (flow_lines),
    with a bright gleam left clear along the crown and the top of the body: wet fur catching the light;
  * a pale bib: his throat is clear glass, split from the fur by a lead running down from under the jaw;
  * pale webbed paws.

Coordinates are design units = mm on the medallion (both coins are laid out at ~1:1), y down. The head is
placed with a HeadFrame (base = the nape, theta = the direction the nose points, degrees counter-clockwise
from +x on screen, mirror = which side the crown is on), so the same head can lie back on the front and
look up and left on the reverse.

Also here: clean (snap to a grid and drop it again), blade, offset_curve, hatch, solid, wedge, tidy
(folds sliver scenery pieces into their neighbours), webbed_foot (a hind foot seen sole-on, with its toe
beans), fish (a small fish in profile with a slim forked tail) and net_mesh (the cords of a net as leads,
merged round the fish so no sliver is left).
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# small shape helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def clean(g, grid=0.002):
    """Snap to a fine grid (heals GEOS noding trouble) and then drop the grid again (see SKILL.md)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), grid), 0)


def _frame(cl, widths, n):
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return c, nrm, w


def blade(cl, widths, n=16, round_tip=True):
    """A tapered blade along a smooth centreline; widths interpolated along its arc length.
    round_tip closes the far end with a half disc (a soft point instead of a square cut)."""
    c, nrm, w = _frame(cl, widths, n)
    poly = Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)
    if round_tip and w[-1] > 0.02:
        poly = unary_union([poly, Point(*c[-1]).buffer(w[-1], 24)])
    return poly


def offset_curve(cl, widths, frac, n=16):
    """Points of the line running along a blade at `frac` of its half-width (+1 = the +normal edge)."""
    c, nrm, w = _frame(cl, widths, n)
    return c + nrm * (w * frac)[:, None]


def hatch(reg, pitch, angle):
    """Straight hatching at an angle (degrees, y down), clipped to reg (mm)."""
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-dv[1], dv[0]])
    if reg.is_empty:
        return []
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for k in np.arange(-R, R, pitch):
        out += flat(LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg))
    return [l for l in out if l.length > 0.15]


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-0.03)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return out


def wedge(hc, lo, hi, R=40.0):
    """A sky wedge from the hole centre between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(hc)] + [tuple(np.asarray(hc) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=(), grow=0.03):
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
                items.append([p, r["role"]])

    def small(p):
        return p.area < min_area or p.buffer(-min_w / 2).is_empty

    changed = True
    while changed:
        changed = False
        for i, (p, role) in enumerate(items):
            if role in hard or not small(p):
                continue
            best, bj = 0.0, None
            for j, (q, r2) in enumerate(items):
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
    # grow each piece a hair past its edges, so none of them runs exactly along the free field's boundary
    # (coincident edges make GEOS fail with "non-noded intersection" in the builder); overlaps between
    # neighbours are settled by paint order and the builder clips everything to the field
    return [{"poly": p.buffer(grow, join_style="mitre"), "role": role} for p, role in items[::-1]]


def hash01(x):
    """A fixed pseudo-random number in [0, 1) for a position (textures never change between builds)."""
    return (np.sin(x * 12.9898 + 78.233) * 43758.5453) % 1.0


def strokes(line, width=0.1, n=3):
    """A painted stroke a little heavier than one laser line: n parallel copies of a line (design units)."""
    out = []
    for k in np.linspace(-width / 2, width / 2, n):
        g = line.offset_curve(k) if abs(k) > 1e-9 else line
        out += flat(g)
    return out


# ---------------------------------------------------------------------------------------------
# the head
# ---------------------------------------------------------------------------------------------
class HeadFrame:
    """Points on the head: s along it (nape -> nose tip), h toward the crown.
    theta = the direction the nose points (degrees counter-clockwise from +x on screen, y down);
    mirror=False puts the crown on the left of the nose direction (a right-facing otter with theta=0 has
    its crown up), mirror=True on the right (a left-facing otter, theta=180, has its crown up)."""

    def __init__(self, base, theta_deg, scale=1.0, mirror=False):
        a = np.radians(theta_deg)
        u = np.array([np.cos(a), -np.sin(a)])
        n = np.array([u[1], -u[0]]) if not mirror else np.array([-u[1], u[0]])
        self.base, self.u, self.n, self.k = np.asarray(base, float), u * scale, n * scale, scale

    def __call__(self, s, h):
        return tuple(self.base + self.u * s + self.n * h)

    def pts(self, sh):
        return [self(s, h) for s, h in sh]


# The head in head units (s along it from the nape, h toward the crown), about 5.5 long and 3.8 deep:
# nape -> flat crown -> forehead -> the bridge of the muzzle -> the nose pad -> the bulging whisker pad
# -> the lips -> chin -> throat. The back of the head is open: it runs straight into the neck.
HEAD = [(0.0, 1.55), (0.9, 1.88), (1.9, 1.98), (2.9, 1.86), (3.7, 1.58), (4.4, 1.27), (5.0, 1.02),
        (5.42, 0.74), (5.62, 0.36), (5.58, -0.02), (5.5, -0.36), (5.28, -0.7), (4.85, -0.9),
        (4.3, -0.98), (3.7, -1.12), (2.9, -1.38), (1.9, -1.62), (0.9, -1.8), (0.0, -1.9)]
EAR = ((0.95, 1.85), 0.62)          # a small round ear far back on the head: a bump on the crown line
EYE = (3.35, 0.92)
NOSE = [(5.0, 1.04), (5.42, 0.8), (5.64, 0.42), (5.52, 0.2), (5.16, 0.32), (4.98, 0.62)]
PAD = [(5.18, 0.2), (5.05, -0.15), (4.82, -0.48), (4.5, -0.7)]          # the edge of the whisker pad
MOUTH = [(5.0, -0.84), (4.6, -0.74), (4.15, -0.66), (3.85, -0.5)]        # lips: ends in a little upturn
# the bib: pale chin and throat below this lead (it starts on the chin outline and runs back down the neck)
BIB = [(4.35, -1.05), (3.95, -0.78), (3.2, -0.66), (2.3, -0.72), (1.3, -0.92), (0.3, -1.16), (-0.6, -1.4)]
# whiskers: from the whisker pad, fanning forward and down
WHISKERS = [((5.05, -0.1), (6.95, 0.42)), ((5.0, -0.3), (7.05, -0.28)), ((4.9, -0.48), (6.8, -0.98)),
            ((4.75, -0.6), (6.3, -1.55))]


def otter_head(H, eye="closed", mouth="smile", whiskers=1.0):
    """Head pieces for a HeadFrame. Returns dict(poly (head + ear, design units), ear, eye (dot or None),
    details (painted lines: eye, mouth, whisker pad, whiskers, nose pad), bib (the bib line, head pts),
    nose (polygon))."""
    head = smooth(H.pts(HEAD + [(-0.3, -1.75), (-0.45, -0.2), (-0.3, 1.3)]), n=12)
    ear = Point(*H(*EAR[0])).buffer(EAR[1] * H.k, 32)
    poly = unary_union([head, ear]).buffer(0.08, join_style="round").buffer(-0.08, join_style="round")
    nose = smooth(H.pts(NOSE), n=8)
    details = []
    eyes = []
    es, eh = EYE
    if eye == "closed":                         # closed in prayer: a lid curving gently down, with lashes
        lid = LineString(catmull(H.pts([(es - 0.5, eh + 0.1), (es - 0.25, eh - 0.08), (es + 0.05, eh - 0.15),
                                        (es + 0.35, eh - 0.06), (es + 0.55, eh + 0.12)]), n=8))
        details += strokes(lid, 0.1 * H.k, 3)
    elif eye == "joy":                          # laughing: closed, curving up
        lid = LineString(catmull(H.pts([(es - 0.5, eh - 0.12), (es - 0.25, eh + 0.1), (es + 0.05, eh + 0.18),
                                        (es + 0.35, eh + 0.1), (es + 0.55, eh - 0.1)]), n=8))
        details += strokes(lid, 0.1 * H.k, 3)
    else:                                       # open: a bright round eye
        eyes.append((H(es, eh), 0.3 * H.k))
    m = MOUTH if mouth == "smile" else [(5.05, -0.86), (4.6, -0.8), (4.1, -0.7), (3.8, -0.42)]
    for d in (0.0, 0.05):
        details.append(LineString(catmull(H.pts([(s, h + d) for s, h in m]), n=6)))
    for d in (0.0, 0.045):
        details.append(LineString(catmull(H.pts([(s - d, h) for s, h in PAD]), n=6)))
    if whiskers:
        for a, b in WHISKERS:
            b = (a[0] + (b[0] - a[0]) * whiskers, a[1] + (b[1] - a[1]) * whiskers)
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12 * whiskers)
            w = LineString(catmull(H.pts([a, mid, b]), n=8))
            details += strokes(w, 0.06, 2)
    # the nose pad, painted solid
    details += solid(nose)
    return dict(poly=poly, head=head, ear=ear, eyes=eyes, details=details, nose=nose,
                bib=[H(s, h) for s, h in BIB])


# ---------------------------------------------------------------------------------------------
# paws and feet
# ---------------------------------------------------------------------------------------------
def webbed_foot(heel, toward, length, width, spread=58.0):
    """A webbed hind foot seen sole-on: a broad paddle from a narrow heel to five short rounded toes joined
    by webbing almost to their tips. Returns (polygon, pads) in design units: pads = [(centre, radius)] of
    the bare pads on the sole (four toe beans and the big sole pad), painted solid like a paw print."""
    heel = np.asarray(heel, float)
    d = np.asarray(toward, float)
    d /= np.linalg.norm(d)
    nv = np.array([-d[1], d[0]])
    sole_c = heel + d * length * 0.52
    sole = Point(*sole_c).buffer(width * 0.36, 32)
    toes, tips, pads = [], [], []
    for i in range(5):
        f = i / 4 * 2 - 1                                       # -1 .. 1 across the foot
        a = np.radians(f * spread / 2)
        dv = d * np.cos(a) + nv * np.sin(a)
        reach = length * (0.4 - 0.05 * f * f)                   # the middle toes are the longest
        tip = sole_c + dv * reach
        tw = width * 0.25
        toes.append(LineString([tuple(sole_c), tuple(tip)]).buffer(tw / 2, 16))
        tips.append(tip)
        if abs(f) < 0.9 or i == 0:
            pass
        pads.append((tuple(sole_c + dv * reach * 0.86), width * 0.075))
    web = Polygon([tuple(sole_c)] + [tuple(sole_c + (t - sole_c) * 0.9) for t in tips]).buffer(0)
    heel_c = Point(*heel).buffer(width * 0.26, 24)
    foot = unary_union(toes + [web, sole, heel_c, LineString([tuple(heel), tuple(sole_c)]).buffer(width * 0.28)])
    foot = foot.buffer(0.08, join_style="round").buffer(-0.08, join_style="round")
    pads.append((tuple(sole_c - d * length * 0.06), width * 0.15))
    return foot, pads


# ---------------------------------------------------------------------------------------------
# a fish (the reverse's catch)
# ---------------------------------------------------------------------------------------------
FISH = [(2.15, 0.0), (1.85, -0.42), (1.2, -0.7), (0.2, -0.74), (-0.8, -0.55), (-1.45, -0.22),
        (-1.75, 0.0), (-1.45, 0.22), (-0.8, 0.52), (0.2, 0.7), (1.2, 0.64), (1.85, 0.38)]
# the tail: two slim lobes, narrow enough that the outline's lead fills them (a crisp black fork)
TAIL = [(-1.55, -0.1), (-2.3, -0.78), (-2.48, -0.7), (-1.9, -0.05), (-1.9, 0.05), (-2.48, 0.7), (-2.3, 0.78),
        (-1.55, 0.1)]


def fish(center, angle_deg, size=1.0, flip=False):
    """A fish in profile, nose toward angle_deg (degrees counter-clockwise from +x, y down). size 1 = about
    4.9 long and 1.5 deep. Returns dict(poly, eye (center, r), gill (line), body (behind the gill))."""
    body = smooth(FISH, n=8)
    tail = Polygon(TAIL).buffer(0)
    shape = unary_union([body, tail]).buffer(0.04, join_style="round").buffer(-0.04, join_style="round")
    gill = LineString(catmull([(0.55, -0.85), (0.38, -0.25), (0.38, 0.25), (0.55, 0.85)], n=6))
    eye = Point(1.55, -0.12)

    def M(g):
        if flip:
            g = affinity.scale(g, 1, -1, origin=(0, 0))
        g = affinity.scale(g, size, size, origin=(0, 0))
        g = affinity.rotate(g, -angle_deg, origin=(0, 0))
        return affinity.translate(g, *center)
    poly = M(shape)
    return dict(poly=poly, eye=(M(eye).coords[0], 0.17 * size), gill=M(gill).intersection(poly.buffer(-0.01)),
                head=M(Polygon([(0.38, -2), (5, -2), (5, 2), (0.38, 2)])).intersection(poly))


# ---------------------------------------------------------------------------------------------
# his glass (mm)
# ---------------------------------------------------------------------------------------------
def flow_lines(pane, guide, pitch=0.32, inset=0.1, gap=None, dash=None):
    """Glossy fur: close lines running parallel to a guide line (the spine of the part, in mm).
    dash = (on, off) breaks each line into strokes; gap = (o0, o1) leaves out the lines at those offsets
    from the guide (+ = left of the guide's direction, y down): a bright gleam along the fur."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    c = np.asarray(guide.coords)
    a0, a1 = c[0] - c[1], c[-1] - c[-2]
    guide = LineString([tuple(c[0] + a0 / np.linalg.norm(a0) * 12)] + [tuple(p) for p in c]
                       + [tuple(c[-1] + a1 / np.linalg.norm(a1) * 12)])
    d = guide.distance(reg.centroid)
    R = d + np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for o in np.arange(-R, R + 1e-9, pitch):
        if gap is not None and gap[0] <= o <= gap[1]:
            continue
        if abs(o) < 1e-9:
            g = guide
        else:
            try:
                g = guide.offset_curve(o, join_style="round")
            except Exception:
                continue
        for seg in flat(g.intersection(reg)):
            if dash is None:
                out.append(seg)
            else:
                on, off = dash
                L = seg.length
                ph = (0.5 * (on + off) if round(o / pitch) % 2 else 0.0) + 0.15 * hash01(round(o * 7.0, 3)) * (on + off)
                s = -ph
                while s < L:
                    a, b = max(s, 0), min(s + on, L)
                    if b - a > 0.12:
                        out.append(shapely.ops.substring(seg, a, b))
                    s += on + off
    return [l for l in out if l.length > 0.15]


def toe_lines(pane, ctx, lines):
    """Painted toe lines on a pale paw (mm)."""
    reg = pane.buffer(-0.12)
    out = []
    for l in lines:
        out += flat(ctx.T(l).intersection(reg))
    return [l for l in out if l.length > 0.15]


# ---------------------------------------------------------------------------------------------
# the net (reverse)
# ---------------------------------------------------------------------------------------------
def net_mesh(bag, holes, pitch=1.55, angle=38.0, min_w=1.05, min_area=0.55, phase=(0.0, 0.0)):
    """The mesh of a net as leads: a diamond lattice over `bag`, kept out of `holes` (the fish in it). Cells
    cut too small by the fish or the bag's edge are merged into a neighbour (their shared cord is dropped),
    so no sliver of glass is left. Returns a list of LineStrings (design units): the cords only, each ending
    on another cord, on the bag's outline or on a fish's outline."""
    room = clean(bag.difference(holes))
    x0, y0, x1, y1 = bag.bounds
    c = np.array([(x0 + x1) / 2 + phase[0], (y0 + y1) / 2 + phase[1]])
    R = np.hypot(x1 - x0, y1 - y0)
    cells = []
    a, b = np.radians(angle), np.radians(180 - angle)
    u = np.array([np.cos(a), np.sin(a)])
    v = np.array([np.cos(b), np.sin(b)])
    n = int(R / pitch) + 2
    # one table of lattice points, so neighbouring cells share their corners exactly
    V = {(i, j): tuple(np.round(c + u * i * pitch + v * j * pitch, 6)) for i in range(-n, n + 1) for j in range(-n, n + 1)}
    for i in range(-n, n):
        for j in range(-n, n):
            cell = Polygon([V[i, j], V[i + 1, j], V[i + 1, j + 1], V[i, j + 1]])
            if cell.intersects(room):
                cells.append(cell)
    pieces = [g for cl in cells for g in polys(cl.intersection(room)) if g.area > 1e-4]

    def small(p):
        """Too small once the leads round it take their share (cords 0.15 mm in from each side, more at the
        bag's outline): judged on the glass that would be left."""
        glass = p.buffer(-0.2)
        return glass.area < min_area or p.buffer(-min_w / 2).is_empty
    changed = True
    while changed:
        changed = False
        for i, p in enumerate(pieces):
            if not small(p):
                continue
            best, bj = 0.0, None
            for j, q in enumerate(pieces):
                if j != i:
                    shared = p.boundary.buffer(0.005).intersection(q.boundary).length
                    if shared > best:
                        best, bj = shared, j
            if bj is None or best < 0.05:
                continue
            pieces[bj] = unary_union([pieces[bj], p])
            del pieces[i]
            changed = True
            break
    pieces = [{"poly": p} for p in pieces]
    edges = unary_union([p["poly"].boundary for p in pieces])
    outline = unary_union([bag.exterior] + [g.exterior for g in polys(holes)])
    keep = edges.difference(outline.buffer(0.02))
    # each cord runs on to the outline it stopped short of (the bag's or a fish's)
    out = []
    for g in flat(keep):
        if g.length < 0.2:
            continue
        cs = list(g.coords)
        for end in (0, -1):
            p = Point(cs[end])
            if p.distance(outline) < 0.3:
                q = outline.interpolate(outline.project(p)) if outline.geom_type == "LineString" else \
                    min((ln.interpolate(ln.project(p)) for ln in flat(outline)), key=lambda z: z.distance(p))
                if end == 0:
                    cs.insert(0, (q.x, q.y))
                else:
                    cs.append((q.x, q.y))
        out.append(LineString(cs))
    return out
