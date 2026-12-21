"""Ruth the Field Mouse - the shared figure for ruth-mouse (front) and ruth-mouse-threshing (reverse).

One field mouse, drawn once and posed per coin:
  * the HEAD in profile (Head): a round cranium tapering to a long pointed snout with a dark nose tip, a large dark
    eye with a glint (open) or a lowered lid with lashes (asleep), three whiskers fanning from the muzzle, a small
    mouth, and the big round EAR standing up behind the crown, its pink inner ear painted on;
  * helpers for her BODY (smooth outlines, tapered blades for arms and legs, solid fills);
  * her TEXTURES (mouse_textures): tawny back (short fur strokes that follow the body), pale belly (clear glass),
    the head (fur strokes, the eye and nose painted solid, the muzzle left clear so the whiskers read), the ear
    (pink inner ear), small pink paws;
  * BARLEY (Ear, kernel): a nodding ear of barley, two staggered rows of plump kernels in a scalloped outline,
    with its beard of awns; the front's armful and standing barley, and the reverse's heap of kernels, use it;
  * scenery helpers: `snap`, `wedge`, `star_shape`, and `tidy` (disjoint scenery pieces, slivers folded into
    their neighbours).

Coordinates are mm on the medallion (both coins are laid out at about 1:1), y down. Each coin builds her body
around this head.
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# small geometry helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def curve(pts, n=16):
    return LineString(catmull(pts, n=n))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def ellipse(c, r, tdeg=0.0, n=64):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a = np.radians(tdeg)
    x, y = r[0] * np.cos(t), r[1] * np.sin(t)
    return Polygon(np.c_[c[0] + x * np.cos(a) - y * np.sin(a), c[1] + x * np.sin(a) + y * np.cos(a)])


def blade(cl, widths, n=14, cap=True):
    """Tapered blade along a smooth centreline; widths interpolated along it (rounded tip if cap)."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    g = Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)
    if cap:
        g = g.union(Point(*c[-1]).buffer(w[-1], 16)).buffer(0)
    return g


def solid(g, step=0.045, grow=0.02):
    """Fill a shape (holes allowed) with nested lines so it etches solid black (mm)."""
    out, g = [], g.buffer(grow)
    while not g.is_empty:
        for p in polys(g):
            out.append(LineString(p.exterior.coords))
            out += [LineString(r.coords) for r in p.interiors]
        g = g.buffer(-step)
    return out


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


def strokes(reg, d, pa, pb, length, seed, curl=0.12, jitter=0.1):
    """Short fur strokes on a staggered grid, all lying along d (or d(p) if callable)."""
    if reg is None or reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    out = []
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pb)):
        for x in np.arange(x0 - 0.5 + (pa / 2 if j % 2 else 0), x1 + 0.5, pa):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            dd = unit(d(p) if callable(d) else d)
            sd = np.array([-dd[1], dd[0]])
            ln = length * rng.uniform(0.85, 1.15)
            b = rng.uniform(-curl, curl)
            out += flat(LineString([p + dd * ln * t + sd * b * t * t for t in np.linspace(0, 1, 6)]).intersection(reg))
    return [l for l in out if l.length > 0.12]


def snap(g):
    """Snap to a 0.002 mm grid (keeps GEOS happy with touching curves), then drop the fixed precision model
    again so the builder's lead buffering does not inherit it (SKILL.md, GEOS errors)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def wedge(c, a0, a1, r=40.0, n=24):
    a = np.radians(np.linspace(a0, a1, n))
    return Polygon([tuple(c)] + [tuple(np.asarray(c) + r * np.array([np.cos(t), np.sin(t)])) for t in a])


def star_shape(c, r, inner=0.3):
    pts = []
    for i in range(8):
        a = np.radians(-90 + i * 45)
        rr = r if i % 2 == 0 else r * inner
        pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
    return Polygon(pts)


# ---------------------------------------------------------------------------------------------
# the head in profile (local units: the eye at the origin, facing +x, y down)
# ---------------------------------------------------------------------------------------------
HEAD = [(-2.45, 0.05), (-2.25, -1.25), (-1.45, -2.1), (-0.2, -2.4), (1.15, -2.1), (2.35, -1.4),
        (3.55, -0.6), (4.5, 0.0), (4.85, 0.38), (4.62, 0.74), (3.75, 0.98), (2.55, 1.42),
        (1.15, 1.9), (-0.35, 2.1), (-1.65, 1.75), (-2.35, 1.0)]
EAR_C, EAR_R, EAR_T = (-1.5, -2.6), (1.8, 2.1), -18.0          # the big round ear: centre, radii, lean back
EAR_IN_C, EAR_IN_R = (-1.32, -2.38), (1.08, 1.42)              # the pink inner ear (painted)
EYE_C, EYE_R = (0.8, -0.5), 0.78
GLINT = ((-0.26, -0.27), 0.2)                                   # the eye's glint: offset from its centre, radius
NOSE_C, NOSE_R = (4.55, 0.38), 0.33
WHISKERS = [[(3.55, 0.42), (5.1, -0.22), (6.7, -0.62)],
            [(3.65, 0.62), (5.35, 0.58), (6.95, 0.72)],
            [(3.55, 0.8), (5.05, 1.25), (6.45, 1.85)]]
MOUTH = [(4.3, 0.85), (3.95, 1.08), (3.55, 1.1)]
LID = [(-0.05, -0.62), (0.55, -0.32), (1.2, -0.3), (1.7, -0.6)]   # the shut eye: a lowered lid, bowed down


class Head:
    """Her head placed at `at` (the eye) with scale s, turned by tilt (deg, + = nose down), mirrored (facing -x)
    if asked. eyes = "open" (large dark eye with a glint) or "shut" (asleep: a lowered lid and lashes)."""

    def __init__(self, at, s=1.0, tilt=0.0, mirror=False, eyes="open"):
        self.at, self.s, self.tilt, self.mirror, self.eyes_mode = np.asarray(at, float), s, tilt, mirror, eyes
        a = np.radians(tilt)
        self.R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        self.M = np.diag([-1.0, 1.0]) if mirror else np.eye(2)
        P = self.P
        self.head = smooth(P(HEAD), n=12)
        self.ear = Polygon(P(np.array(ellipse(EAR_C, EAR_R, EAR_T, 72).exterior.coords))).buffer(0)
        self.ear_in = Polygon(P(np.array(ellipse(EAR_IN_C, EAR_IN_R, EAR_T, 48).exterior.coords))).buffer(0)
        self.eye_c = np.array(P([EYE_C])[0])
        self.eye_r = EYE_R * s
        self.eye = Point(*self.eye_c).buffer(self.eye_r, 48)
        # the glint sits toward the light (upper left on the coin) whichever way she faces
        self.glint = Point(*(self.eye_c + np.array(GLINT[0]) * s)).buffer(GLINT[1] * s, 16)
        self.nose = Point(*P([NOSE_C])[0]).buffer(NOSE_R * s, 24)
        self.muzzle = Polygon(P([(2.6, -3.0), (6.0, -3.0), (6.0, 3.0), (2.6, 3.0)]))
        self.sil = unary_union([self.head, self.ear]).buffer(0.12 * s).buffer(-0.12 * s)

    def P(self, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        return [tuple(self.at + self.s * (self.M @ (self.R @ p))) for p in pts]

    def p(self, x, y):
        return np.array(self.P([(x, y)])[0])

    def leads(self):
        """The ear's outline where it lies over the head; the head's outline is the silhouette's."""
        return [self.ear.exterior]

    def details(self):
        P = self.P
        d = [curve(P(w), n=8) for w in WHISKERS]
        d.append(curve(P(MOUTH), n=6))
        if self.eyes_mode == "shut":
            for dd in (0.0, 0.05, 0.1):
                d.append(curve(P([(x, y + dd) for x, y in LID]), n=8))
            for x0, y0, x1, y1 in [(0.15, -0.38, -0.05, 0.0), (0.65, -0.22, 0.55, 0.2), (1.2, -0.22, 1.25, 0.2)]:
                d.append(LineString(P([(x0, y0), (x1, y1)])))
        return d

    def paint(self, pane, T=lambda g: g):
        """Solid paint on the face pane (mm; T maps design units -> mm): the nose tip, and the open eye with its
        glint left clear."""
        out = []
        if self.eyes_mode == "open":
            e = T(self.eye.difference(self.glint)).intersection(pane.buffer(-0.05))
            out += solid(e, grow=0.0)
        out += solid(T(self.nose).intersection(pane.buffer(-0.04)), grow=0.0)
        return out

    def role(self, pt):
        if self.ear.buffer(0.02).contains(pt):
            return "m_ear"
        if self.head.buffer(0.02).contains(pt):
            return "m_face"
        return None


# ---------------------------------------------------------------------------------------------
# barley
# ---------------------------------------------------------------------------------------------
def kernel(c, d, L, W):
    """A barley kernel: a plump teardrop pointing along d (mm)."""
    d = unit(d)
    n = np.array([-d[1], d[0]])
    pts = [(-0.5, 0.0), (-0.3, 0.42), (0.1, 0.5), (0.42, 0.3), (0.55, 0.0), (0.42, -0.3), (0.1, -0.5), (-0.3, -0.42)]
    return smooth([tuple(np.asarray(c) + d * x * L + n * y * W) for x, y in pts], n=6)


class Ear:
    """An ear of barley hanging from `neck` along direction d (mm): two staggered rows of plump kernels angled out
    from the stem toward the tip (nk a row, smaller toward the tip), and its long BEARD of awns, one from each
    kernel's tip, running on past the ear and fanning a little. bend (deg) curls the ear toward its left (+) or
    right (-).
      outline : the ear's envelope (one pane), scalloped by the kernels: the scallops are what read as grain
      kernels : the kernels, painted inside it (paint)
      awns    : the beard (painted lines, awn_lines clips them to outside the ear)
      cl      : the ear's centreline"""

    def __init__(self, neck, d, L=5.2, W=2.0, nk=5, bend=0.0, tilt=32.0, awn=2.6):
        d = unit(d)
        nrm = np.array([-d[1], d[0]])
        a = np.radians(bend)
        cl = [np.asarray(neck, float)]
        for i in range(16):
            ang = a * i / 15
            cl.append(cl[-1] + (d * np.cos(ang) + nrm * np.sin(ang)) * L / 16)
        self.cl = LineString(cl)
        self.L, self.W = L, W
        self.kernels, hull, self.awns = [], [], []
        kl, kw = L / (nk + 0.6) * 1.55, W * 0.46
        for i in range(nk * 2):
            side = 1 if i % 2 else -1
            f = i / (nk * 2 - 1)
            s = (0.1 + 0.8 * f) * L
            p = np.array(self.cl.interpolate(s).coords[0])
            q = np.array(self.cl.interpolate(min(s + 0.05, self.cl.length)).coords[0])
            t = unit(q - p)
            nn = np.array([-t[1], t[0]])
            sc = 1.0 - 0.4 * f ** 2
            ang = np.radians(side * tilt)
            kd = t * np.cos(ang) + nn * np.sin(ang)
            c = p + nn * side * kw * 0.5 * sc + kd * kl * 0.1
            self.kernels.append(kernel(c, kd, kl * sc * 0.82, kw * sc * 0.82))
            hull.append(kernel(c, kd, kl * sc * 1.05, kw * sc * 1.1))
            tip = c + kd * kl * 0.5 * sc
            self.awns.append(LineString(catmull([tuple(tip), tuple(tip + kd * 0.5 + t * 0.3),
                                                 tuple(tip + kd * 0.6 + t * awn)], n=8)))
        env = unary_union(hull + [self.cl.buffer(0.3)]).buffer(0.35).buffer(-0.35)
        self.outline = env.buffer(-0.08).buffer(0.08).simplify(0.01)

    def paint(self, pane, gap=0.1):
        """The kernels (closed outlines) where they fall in this pane (mm)."""
        reg = pane.buffer(-gap)
        out = []
        for k in self.kernels:
            g = k.intersection(reg)
            for q in polys(g):
                if q.area > 0.03:
                    out.append(LineString(q.exterior.coords))
        return out

    def awn_lines(self, clear=0.1, tip=3):
        """The beard: the awns of the `tip` kernels a row nearest the tip, where they run outside the ear (a neat
        brush past the tip rather than a fringe all down its sides)."""
        out = []
        for a in self.awns[-2 * tip:]:
            out += [l for l in flat(a.difference(self.outline.buffer(clear))) if l.length > 0.25]
        return out


# ---------------------------------------------------------------------------------------------
# scenery clean-up
# ---------------------------------------------------------------------------------------------
def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=(), grow=0.3):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares the
    longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role is in
    `hard` keep their exact shape (and are never merged into). Regions are snapped to a 0.002 grid while they
    are merged, and the grid is dropped again at the end (SKILL.md).

    The pieces come back in paint order, each with a skirt `grow` mm wide that lies only OUTSIDE the free field:
    the builder clips them to the free field itself, so no returned edge lies on, or runs close beside, the field's
    own edge (nearly identical edges there made GEOS fail with a non-noded intersection). Inside the field the
    pieces keep their exact, disjoint shapes."""
    def grid(g):
        return shapely.set_precision(g.buffer(0), 0.002)

    items = []
    covered = None
    for r in reversed(regions):
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = grid(vis)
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
            items[bj][0] = grid(unary_union([items[bj][0], p.buffer(0.02)]))
            del items[i]
            changed = True
            break
    out = []
    outside = None if not grow else snap(avail.buffer(-1e-3))
    for p, role, lds in reversed(items):
        g = snap(p)
        if grow:
            skirt = g.buffer(grow, join_style="mitre", mitre_limit=2.0).difference(outside)
            g = snap(unary_union([g, skirt]))
        out.append({"poly": g, "role": role, "leads": lds})
    return out


# ---------------------------------------------------------------------------------------------
# her textures (mm)
# ---------------------------------------------------------------------------------------------
def mouse_textures(heads, flow, paw_shapes=()):
    """Painted glass for her panes. heads: the Head objects on this coin. flow(p) -> the direction her fur lies
    at point p (mm). paw_shapes: polygons (mm) of the small pink paws, painted where they fall."""

    def fur(pane, ctx):
        """Tawny back: short fur strokes following the body."""
        return strokes(pane.buffer(-0.15), flow, 0.42, 0.4, 0.5, 3, curl=0.07, jitter=0.08)

    def belly(pane, ctx):
        """Pale belly: clear glass, a few soft strokes near its edge."""
        return []

    def face(pane, ctx):
        """The head: sparse fur strokes on the crown and back of the head, the eye and nose painted solid."""
        T = ctx.T
        out = []
        for h in heads:
            if pane.intersects(T(h.eye)) or pane.intersects(T(h.nose)):
                out += h.paint(pane, T)
        keep = pane.buffer(-0.15)
        for h in heads:
            keep = keep.difference(T(h.eye).buffer(0.3)).difference(T(h.nose).buffer(0.25))
            keep = keep.difference(T(h.muzzle))
        return out + strokes(keep, flow, 0.5, 0.45, 0.38, 7, curl=0.05, jitter=0.08)

    def ear(pane, ctx):
        """The ear: its pink inner ear (fine vertical lines inside a painted rim), the rim clear."""
        out = []
        for h in heads:
            ein = ctx.T(h.ear_in)
            if pane.buffer(0.02).intersects(ein):
                inner = ein.intersection(pane.buffer(-0.12))
                out += [LineString(g.exterior.coords) for g in polys(inner)]
                out += hatch(inner.buffer(-0.12), 0.3, 90)
        return out

    def paw(pane, ctx):
        """Small pink paws: fine vertical lines."""
        return hatch(pane.buffer(-0.1), 0.3, 90)

    return {"m_fur": fur, "m_belly": belly, "m_face": face, "m_ear": ear, "m_paw": paw}
