"""Theodora the Cat - the shared figure for theodora-cat (front) and theodora-cat-manger (reverse).

One tabby cat, drawn once and posed per coin:
  * the HEAD, face-on, so she always shows the story's point, the tabby "M" on her forehead: a round face with
    full cheeks and two tall pointed ears in ONE outline (each ear cut off by a lead where it meets the face,
    its inner ear painted as a pink triangle), almond eyes (open with round pupils that `look` where she
    looks, or shut in contentment), a small solid nose, three whiskers a side, a little "w" mouth, the tabby
    "mascara" line from each outer eye corner, and the M itself: a bold solid mark painted on the pale face;
  * the TAIL: a tapering tail along any centreline, cut by bowed ring leads into alternating light and dark
    bands, the tip dark (the ringed tabby tail);
  * the TEXTURES: pale face with the M and nose, light coat (sparse fur strokes), dark stripe (close fur
    strokes), white bib/paws, inner ears;
  * helpers both coins use: smooth/blade outlines, `solid`, `strokes`, `hatch`, `snap` and `tidy`.

Coordinates are mm on the medallion (both coins land at about 1:1), y down. Each coin draws her body and
stripes itself (sitting in profile on the front, curled up on the reverse) around this head and tail.
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, polys


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def curve(pts, n=16):
    return LineString(catmull(pts, n=n))


def blade(cl, widths, n=14):
    """Tapered blade along a smooth centreline; widths interpolated along it."""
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
    """Fill a shape (holes allowed) with nested lines so it etches solid black (mm)."""
    out, g = [], g.buffer(0.02)
    while not g.is_empty:
        for p in polys(g):
            out.append(LineString(p.exterior.coords))
            out += [LineString(r.coords) for r in p.interiors]
        g = g.buffer(-step)
    return out


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def snap(g):
    """Snap to a 0.002 mm grid (keeps GEOS happy with touching curves), then drop the fixed precision model
    again so the builder's lead buffering does not inherit it (SKILL.md, GEOS errors)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12):
    """Short fur strokes on a staggered grid, all lying along d (or d(p) if callable)."""
    if reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    out = []
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pb)):
        for x in np.arange(x0 - 0.5 + (pa / 2 if j % 2 else 0), x1 + 0.5, pa):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            dd = d(p) if callable(d) else d
            sd = np.array([-dd[1], dd[0]])
            ln = length * rng.uniform(0.85, 1.15)
            b = rng.uniform(-curl, curl)
            out.append(LineString([p + dd * ln * t + sd * b * t * t for t in np.linspace(0, 1, 6)]).intersection(reg))
    return out


def hatch(reg, pitch, angle):
    if reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    return [LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg) for k in np.arange(-R, R, pitch)]


# ---------------------------------------------------------------------------------------------
# the head, face-on (local units: centre of the face between the eyes at the origin, y down)
# ---------------------------------------------------------------------------------------------
# right half of the round face (no ears), from the top of the head round to the chin
FACE_R = [(0.0, -2.72), (1.55, -2.52), (2.7, -1.92), (3.55, -0.92), (4.02, 0.3), (3.88, 1.32), (3.15, 2.18),
          (1.95, 2.72), (0.0, 2.92)]
# the right ear: a broad triangle standing on the head (base inner, tip, base outer); its tip is rounded
EAR_R = [(0.72, -2.2), (2.62, -5.05), (3.75, -0.95)]
EAR_TIP_R = 0.28
# the painted inner ear: a smaller triangle inside the ear
EAR_IN_R = [(1.45, -2.75), (2.52, -4.42), (3.08, -2.25)]
EYE_C = (1.45, -0.28)            # eye centre (right eye; the left mirrors it)
EYE_W, EYE_H, EYE_SLANT = 1.72, 1.32, 9.0     # almond: width, height, outer corner raised by this many degrees
PUPIL_R = 0.42
NOSE_R = [(0.0, 0.66), (0.48, 0.62), (0.52, 0.8), (0.22, 1.1), (0.0, 1.18)]
# the M: a bold mark on the forehead (centreline), and its stroke half-width
M_LINE_R = [(1.3, -1.2), (0.92, -2.25), (0.0, -1.28)]
M_HALF = 0.2
# the tabby "mascara" line from the outer corner of the eye
MASCARA_R = [(2.3, -0.12), (2.85, 0.05), (3.3, 0.4), (3.62, 0.82)]
MOUTH_R = [(0.0, 1.45), (0.32, 1.72), (0.68, 1.7), (0.92, 1.5)]
WHISKERS_R = [[(1.05, 1.42), (2.6, 1.12), (4.0, 1.0), (5.1, 0.98)],
              [(1.12, 1.66), (2.7, 1.66), (4.1, 1.8), (5.2, 1.96)],
              [(1.05, 1.9), (2.5, 2.2), (3.8, 2.6), (4.75, 2.95)]]


def mirror_pts(pts):
    """Right half (x >= 0) of a symmetric outline -> the full closed outline, from the top round clockwise."""
    right = list(pts)
    left = [(-x, y) for x, y in reversed(right) if x > 1e-9]
    return right + left


def mx(pts):
    return [(-x, y) for x, y in pts]


class Head:
    """The face-on head, placed at centre c with scale s, rolled by tilt (deg, + = clockwise on the coin, y down:
    the left ear rises). look = (dx, dy) moves the pupils in the eyes (-1..1); eyes="open" or "shut"."""

    def __init__(self, c, s=1.0, tilt=0.0, look=(0.0, 0.0), eyes="open"):
        self.c, self.s, self.tilt = np.asarray(c, float), s, tilt
        a = np.radians(tilt)
        self.R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        self.eyes_mode = eyes
        P = self.P
        self.face = smooth(P(mirror_pts(FACE_R)), n=12)
        r = EAR_TIP_R * s
        ears = [Polygon(P(pts)).buffer(-r, join_style="mitre").buffer(r) for pts in (EAR_R, mx(EAR_R))]  # soft tips
        self.outline = unary_union([self.face] + ears).buffer(0.18 * s).buffer(-0.18 * s)  # fillet ear to head
        self.ears = [max(polys(self.outline.difference(self.face)
                               .intersection(Polygon(P(pts)).buffer(0.4 * s))), key=lambda g: g.area)
                     for pts in (EAR_R, mx(EAR_R))]
        self.ear_in = [smooth(P(EAR_IN_R), n=6), smooth(P(mx(EAR_IN_R)), n=6)]
        self.eye_c = [np.array(P([EYE_C])[0]), np.array(P([(-EYE_C[0], EYE_C[1])])[0])]
        self.eye = [self._almond(EYE_C, 1), self._almond((-EYE_C[0], EYE_C[1]), -1)]
        look = np.asarray(look, float)
        dl = self.R @ (look * np.array([EYE_W / 2 - PUPIL_R - 0.16, EYE_H / 2 - PUPIL_R - 0.12]))
        self.pupils = [(tuple(e + dl * s), PUPIL_R * s) for e in self.eye_c]
        self.nose = smooth(P(mirror_pts(NOSE_R)), n=8)
        ml = M_LINE_R + [(-x, y) for x, y in reversed(M_LINE_R[:-1])]
        self.M = LineString(P(ml)).buffer(M_HALF * s, cap_style="round", join_style="mitre", mitre_limit=2.2)
        self.sil = self.outline

    # --- placement ---
    def P(self, pts):
        pts = np.asarray(pts, float)
        return [tuple(self.c + self.s * (self.R @ p)) for p in pts]

    def p(self, x, y):
        return self.P([(x, y)])[0]

    def _almond(self, c, sgn):
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        x = EYE_W / 2 * np.cos(t)
        y = EYE_H / 2 * np.sin(t)
        y = np.where(np.sin(t) > 0, y * 0.9, y)                       # a slightly flatter lower lid
        x = x * (1 + 0.08 * np.sin(t))
        a = np.radians(-EYE_SLANT * sgn)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pts = (R @ np.vstack([x, y])).T + np.asarray(c)
        return Polygon(self.P(pts)).buffer(0)

    # --- leads, details, roles ---
    def leads(self):
        out = [self.outline.exterior, self.face.exterior.intersection(self.outline.buffer(-0.05))]
        if self.eyes_mode == "open":
            out += [e.exterior for e in self.eye]
        return out

    def details(self):
        """Painted lines: whiskers, the mouth, the mascara lines, and the shut eyes (three nested arcs each)."""
        P = self.P
        d = []
        for w in WHISKERS_R:
            d.append(curve(P(w), n=8))
            d.append(curve(P(mx(w)), n=8))
        d.append(LineString(P([(0.0, 1.18), (0.0, 1.45)])))                       # the philtrum
        d.append(curve(P(MOUTH_R), n=6))
        d.append(curve(P(mx(MOUTH_R)), n=6))
        d.append(curve(P(MASCARA_R), n=8))
        d.append(curve(P(mx(MASCARA_R)), n=8))
        if self.eyes_mode == "shut":
            for sgn in (1, -1):
                cx, cy = EYE_C[0] * sgn, EYE_C[1] + 0.05
                arc = [(cx - 0.75, cy - 0.08), (cx - 0.3, cy + 0.22), (cx + 0.3, cy + 0.22), (cx + 0.75, cy - 0.08)]
                for dd in (0.0, 0.05, 0.1):
                    d.append(curve(P([(x, y + dd) for x, y in arc]), n=8))
        return d

    def eyes(self):
        """Solid dots: the pupils (open eyes only; the nose is painted solid by the face texture)."""
        return [(p, r) for p, r in self.pupils] if self.eyes_mode == "open" else []

    def role(self, pt):
        for e in self.ears:
            if e.buffer(0.02).contains(pt) and not self.face.buffer(-0.02).contains(pt):
                return "c_ear"
        if self.eyes_mode == "open" and any(e.buffer(0.02).contains(pt) for e in self.eye):
            return "c_eye"
        if self.outline.contains(pt):
            return "c_face"
        return None


# ---------------------------------------------------------------------------------------------
# the ringed tail
# ---------------------------------------------------------------------------------------------
class Tail:
    """A tail along a centreline (root -> tip), width profile `widths`, cut into `n` bands by ring leads
    bowed toward the tip; the bands alternate light/dark (the first one dark if `first_dark`), the tip band
    always dark. `start`: arc length hidden behind the body, so the bands share out only the visible length."""

    def __init__(self, cl, widths, n=7, bow=0.3, start=0.0, first_dark=False):
        self.cl = LineString(catmull(cl, n=16))
        self.shape = blade(cl, widths, n=16)
        tip = np.array(self.cl.coords[-1])
        self.shape = unary_union([self.shape, Point(*tip).buffer(widths[-1] / 2, 24)]).buffer(0.15).buffer(-0.15)
        L = self.cl.length
        self.cuts = []
        ss = start + np.linspace(0, 1, n + 1)[1:-1] * (L - start)
        self.ss = ss
        for s in ss:
            p = np.array(self.cl.interpolate(s).coords[0])
            q = np.array(self.cl.interpolate(min(s + 0.05, L)).coords[0])
            t = unit(q - p)
            nv = np.array([-t[1], t[0]])
            w = 3.0
            ring = [p - nv * w - t * bow * 2.0, p - nv * w * 0.4 - t * bow * 0.3, p + t * bow,
                    p + nv * w * 0.4 - t * bow * 0.3, p + nv * w - t * bow * 2.0]
            self.cuts.append(LineString(catmull([tuple(q) for q in ring], n=8)))
        self.n = n
        self.first_dark = first_dark

    def band_of(self, pt):
        return int(np.searchsorted(self.ss, self.cl.project(pt)))

    def dark(self, pt):
        k = self.band_of(pt)
        return k == self.n - 1 or (k % 2 == 1) != self.first_dark


# ---------------------------------------------------------------------------------------------
# textures (mm)
# ---------------------------------------------------------------------------------------------
def cat_textures(heads, flow=(0.0, 1.0)):
    """Painted glass for the cat's panes. heads: the Head objects on this coin (mm, k ~ 1).
    flow: the direction the coat's fur lies (unit vector, mm)."""
    flow = unit(flow)

    def face(pane, ctx):
        """Plain pale face; the M painted bold and black on the forehead."""
        out = []
        for h in heads:
            for mark in (h.M, h.nose):
                M = ctx.T(mark)
                if pane.buffer(0.05).intersects(M):
                    out += solid(M.intersection(pane.buffer(-0.06)))
        return out

    def coat(pane, ctx):
        """Light tabby coat: sparse short fur strokes."""
        return strokes(pane.buffer(-0.16), flow, 0.66, 0.56, 0.42, 3, curl=0.08, jitter=0.1)

    def stripe(pane, ctx):
        """A dark tabby stripe: close fur strokes."""
        return strokes(pane.buffer(-0.1), flow, 0.3, 0.3, 0.55, 5, curl=0.06, jitter=0.05)

    def white(pane, ctx):
        return []

    def ear(pane, ctx):
        """The inner ear: a painted triangle with a few hairs, pink (vertical lines) inside."""
        out = []
        for h in heads:
            for e in h.ear_in:
                E = ctx.T(e)
                if pane.contains(E.centroid):
                    inner = E.intersection(pane.buffer(-0.12))
                    out += [LineString(g.exterior.coords) for g in polys(inner)]
                    out += hatch(inner.buffer(-0.14), 0.26, 90)
        return out

    return {"c_face": face, "c_coat": coat, "c_stripe": stripe, "c_white": white, "c_ear": ear,
            "c_eye": white}                                     # clear eyes, so the round pupils read


# ---------------------------------------------------------------------------------------------
# scenery clean-up
# ---------------------------------------------------------------------------------------------
def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares the
    longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role is in
    `hard` keep their exact shape. The pieces are snapped to a 0.002 grid while they are merged, and the grid
    is dropped again at the end (SKILL.md: a kept grid can turn a long lead into a solid blob)."""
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
    return [{"poly": snap(p), "role": role, "leads": lds} for p, role, lds in items]
