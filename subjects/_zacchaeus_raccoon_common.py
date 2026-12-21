"""Zacchaeus the raccoon - the shared figure for zacchaeus-raccoon (front) and
zacchaeus-raccoon-fourfold (reverse).

Drawn once and posed per coin:
  * the HEAD, face-on: a pale face with the black bandit mask across both eyes (one solid
    piece with the eye-whites left clear in it), the dark stripe up the forehead, small
    rounded ears, cheek ruffs that flare out and down, a black nose on a pale muzzle.
    `look` moves the pupils (peering down on the front, glancing sideways on the reverse);
  * the TAIL: a thick bushy tail along any centreline, cut by ring leads into alternating
    dark and light glass, the tip dark;
  * the PAWS: little hand-like paws with painted fingers;
  * the TEXTURES: the solid mask with its eye-whites, the nose, pale face, dark inner ears;
  * helpers both coins use: the sycamore-fig `leaf`, fur `strokes`, `hatch`, and `tidy` (folds
    scenery scraps into their neighbours; copied from _lupo_wolf_common so the pair stands alone).

Coordinates are design units (about mm on the medallion), y down.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, polys


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def mirror_pts(pts):
    """Right half (x >= 0) of a symmetric outline -> the full closed outline, clockwise from the top."""
    right = list(pts)
    left = [(-x, y) for x, y in reversed(right) if x > 1e-9]
    return right + left


def blade(cl, widths, n=12):
    """Tapered blade along a smooth centreline; widths are interpolated along it."""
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
    out, g = [], g.buffer(0.03)
    while not g.is_empty:
        for p in polys(g):
            out.append(LineString(p.exterior.coords))
            out += [LineString(r.coords) for r in p.interiors]
        g = g.buffer(-step)
    return out


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# the head, face-on (local units, centre of the face at the origin)
# ---------------------------------------------------------------------------------------------
HEAD_R = [(0.0, -2.75), (1.05, -2.66), (2.0, -2.25), (2.7, -1.45), (3.1, -0.6), (3.42, 0.2), (3.75, 0.72),
          (4.2, 1.18),                                      # the cheek ruff flares out and down to a point
          (3.4, 1.28), (2.6, 1.55), (1.8, 1.95), (1.1, 2.42), (0.5, 2.78), (0.0, 2.88)]
EAR_R = [(0.95, -2.4), (1.0, -3.05), (1.45, -3.62), (2.05, -3.78), (2.6, -3.45), (2.82, -2.8), (2.7, -2.0)]
# the mask: from the bridge out over the eye to the cheek, and back under the eye (right half)
MASK_TOP_R = [(0.0, -1.05), (0.45, -1.2), (1.1, -1.38), (1.85, -1.36), (2.55, -1.08), (3.05, -0.55), (3.35, 0.0)]
MASK_LOW_R = [(3.45, 0.55), (2.8, 0.55), (2.05, 0.42), (1.35, 0.28), (0.75, 0.12), (0.3, 0.12), (0.0, 0.3)]
STRIPE_HALF = (0.32, 0.22)                                  # half-width of the forehead stripe at the bridge, at the top
EYE = (1.38, -0.5)
EYE_R, PUPIL_R = 0.48, 0.25
NOSE = [(0.0, 1.05), (0.55, 1.12), (0.7, 1.42), (0.35, 1.78), (0.0, 1.85)]


class Head:
    """The face-on head, placed at centre c with scale s and rotated by tilt (deg, + = clockwise on
    the coin, y down). look = (dx, dy) moves the pupils inside the eye-whites (-1..1)."""

    def __init__(self, c, s=1.0, tilt=0.0, look=(0.0, 0.6), stripe=True):
        self.c, self.s, self.tilt = np.asarray(c, float), s, tilt
        a = np.radians(tilt)
        self.R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        P = self.P
        self.outline = smooth(P(mirror_pts(HEAD_R)), n=14)
        self.ears = [smooth(P(EAR_R), n=10), smooth(P([(-x, y) for x, y in EAR_R]), n=10)]
        mask = smooth(P(MASK_TOP_R[1:] + MASK_LOW_R[:-1]), n=8)
        mask_l = smooth(P([(-x, y) for x, y in MASK_TOP_R[1:] + MASK_LOW_R[:-1]]), n=8)
        bridge = Polygon(P([(-0.5, -1.22), (0.5, -1.22), (0.6, 0.1), (0.0, 0.35), (-0.6, 0.1)]))
        parts = [mask, mask_l, bridge]
        if stripe:
            w0, w1 = STRIPE_HALF
            parts.append(Polygon(P([(-w0, -1.0), (-w1, -2.4), (-w1 * 0.8, -3.2), (w1 * 0.8, -3.2), (w1, -2.4),
                                    (w0, -1.0)])))
        self.mask = unary_union(parts).buffer(0.06).buffer(-0.06).intersection(self.outline.buffer(-0.02))
        self.eye_c = [np.array(P([(x, EYE[1])])[0]) for x in (EYE[0], -EYE[0])]
        self.eye_white = unary_union([Point(*e).buffer(EYE_R * s, 32) for e in self.eye_c])
        look = np.asarray(look, float)
        dl = self.R @ (look * (EYE_R - PUPIL_R - 0.02))
        self.pupils = [(tuple(e + dl * s), PUPIL_R * s) for e in self.eye_c]
        self.nose = smooth(P(mirror_pts(NOSE)), n=8)
        self.sil = unary_union([self.outline] + self.ears)

    def P(self, pts):
        pts = np.asarray(pts, float)
        return [tuple(self.c + self.s * (self.R @ p)) for p in pts]

    def p(self, x, y):
        return self.P([(x, y)])[0]

    def leads(self):
        out = [self.outline.exterior, self.mask.exterior, self.nose.exterior]
        for e in self.ears:
            out.append(self.outline.exterior.intersection(e.buffer(0.05)))
        return out

    def details(self, mouth="smile"):
        """Painted lines under the nose: the philtrum and a mouth ("smile" or "sheepish")."""
        P = self.P
        d = [LineString(P([(0.0, 1.85), (0.0, 2.12)]))]
        if mouth == "smile":
            d.append(LineString(catmull(P([(-0.75, 2.0), (-0.35, 2.2), (0.0, 2.12), (0.35, 2.2), (0.75, 2.0)]), n=6)))
        elif mouth == "sheepish":                         # a small lopsided, apologetic smile
            d.append(LineString(catmull(P([(-0.6, 2.18), (-0.25, 2.22), (0.0, 2.12), (0.35, 2.12), (0.75, 1.92)]), n=6)))
        return d

    def role(self, pt):
        if self.nose.buffer(0.02).contains(pt):
            return "r_solid"
        if self.mask.buffer(0.02).contains(pt):
            return "r_mask"
        for e in self.ears:
            if e.buffer(0.02).contains(pt) and not self.outline.contains(pt):
                return "r_ear"
        if self.outline.contains(pt):
            return "r_face"
        return None


# ---------------------------------------------------------------------------------------------
# the ringed tail
# ---------------------------------------------------------------------------------------------
class Tail:
    """A bushy tail along a centreline (root -> tip), width profile `widths`, cut into `n` bands by
    ring leads bowed toward the tip; the bands alternate light/dark from the root, the tip band is dark.
    `start`: arc length hidden inside the body, so the bands share out only the visible length."""

    def __init__(self, cl, widths, n=6, bow=0.35, tip_round=True, start=0.0):
        self.cl = LineString(catmull(cl, n=16))
        self.shape = blade(cl, widths, n=16)
        tip = np.array(self.cl.coords[-1])
        if tip_round:
            self.shape = unary_union([self.shape, Point(*tip).buffer(widths[-1] / 2, 24)])
        self.shape = self.shape.buffer(0.2).buffer(-0.2)
        L = self.cl.length
        self.cuts, self.bands = [], []
        # the rings are spaced over the visible length, from `start` (where the tail leaves the body)
        ss = start + np.linspace(0, 1, n + 1)[1:-1] * (L - start)
        self.ss = ss
        for s in ss:
            p = np.array(self.cl.interpolate(s).coords[0])
            q = np.array(self.cl.interpolate(min(s + 0.05, L)).coords[0])
            t = unit(q - p)
            nv = np.array([-t[1], t[0]])
            w = 4.0
            self.cuts.append(LineString(catmull([tuple(p - nv * w - t * bow * 2.2), tuple(p - nv * w * 0.5 - t * bow * 0.6),
                                                 tuple(p + t * bow * 0.0 + t * bow), tuple(p + nv * w * 0.5 - t * bow * 0.6),
                                                 tuple(p + nv * w - t * bow * 2.2)], n=8)))
        self.n = n

    def band_of(self, pt):
        """Index of the band a point lies in (by its distance along the centreline)."""
        return int(np.searchsorted(self.ss, self.cl.project(pt)))

    def dark(self, pt):
        """True if the point lies in a dark band (odd bands from the root; the tip band always)."""
        k = self.band_of(pt)
        return k % 2 == 1 or k == self.n - 1


# ---------------------------------------------------------------------------------------------
# textures (mm)
# ---------------------------------------------------------------------------------------------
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


def raccoon_textures(heads):
    """Painted glass for the raccoon's panes. heads: the Head objects drawn on this coin (design units)."""

    def mask(pane, ctx):
        """The bandit mask: solid black, the eye-whites left clear."""
        whites = unary_union([ctx.T(h.eye_white) for h in heads])
        return solid(pane.difference(whites))

    def solid_tex(pane, ctx):
        return solid(pane)

    def face(pane, ctx):
        return []

    def ear(pane, ctx):
        """Dark inner ear inside a pale rim, as a raccoon's."""
        inner = pane.buffer(-0.24, join_style="round")
        if inner.is_empty or inner.area < 0.05:
            return []
        return solid(inner.buffer(-0.02))

    return {"r_mask": mask, "r_solid": solid_tex, "r_face": face, "r_ear": ear}


# ---------------------------------------------------------------------------------------------
# paws and leaves
# ---------------------------------------------------------------------------------------------
def paw(c, w=1.8, h=1.6, ang=0.0, fingers=3):
    """A raccoon's hand curled over an edge, seen from the back: narrow at the wrist (top, at c),
    widening over the knuckles, the fingers hanging down by h with painted lines between them.
    ang tilts it (deg). Returns (polygon, finger lines)."""
    c = np.asarray(c, float)
    hw = w / 2
    g = smooth([(-0.62 * hw, -0.05), (0.62 * hw, -0.05), (0.98 * hw, 0.42 * h), (1.04 * hw, 0.74 * h),
                (0.8 * hw, 0.98 * h), (0.0, 1.04 * h), (-0.8 * hw, 0.98 * h), (-1.04 * hw, 0.74 * h),
                (-0.98 * hw, 0.42 * h)], n=8)
    lines = []
    for i in range(fingers):
        x = -hw + w * (i + 1) / (fingers + 1)
        lines.append(LineString([(x * 1.02, h * 1.1), (x * 0.95, h * 0.55)]))
    g = affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), *c)
    lines = [affinity.translate(affinity.rotate(l, ang, origin=(0, 0)), *c) for l in lines]
    return g, lines


def leaf(base, tip, width, n=40, a=0.72, b=0.78):
    """A broad sycamore-fig leaf from base to tip: ovate, rounded at the stalk, widest about 40% of the
    way up, tapering to a soft point. Returns (polygon, midrib LineString, (unit axis, unit normal))."""
    bb, t = np.asarray(base, float), np.asarray(tip, float)
    L = np.linalg.norm(t - bb)
    u = (t - bb) / L
    nv = np.array([-u[1], u[0]])
    s = np.linspace(0, 1, n)
    w = width / 2 * np.sin(np.pi * s ** a) ** b
    right = bb + np.outer(s * L, u) + np.outer(w, nv)
    left = (bb + np.outer(s * L, u) - np.outer(w, nv))[::-1]
    g = Polygon(np.vstack([right, left])).buffer(0)
    mid = LineString([tuple(bb - u * 0.6), tuple(t + u * 0.6)])
    return g, mid, (u, nv)


# ---------------------------------------------------------------------------------------------
# scenery clean-up (copied from _lupo_wolf_common.tidy, so this pair stands on its own)
# ---------------------------------------------------------------------------------------------
def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares
    the longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role
    is in `hard` keep their exact shape: they are never grown or merged away.
    regions: [{"poly", "role"}]. Returns the same form (order no longer matters)."""
    items = []
    covered = None
    for r in reversed(regions):                       # topmost first: each takes what is still free
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = shapely.set_precision(vis.buffer(0), 0.002)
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
            items[bj][0] = shapely.set_precision(unary_union([items[bj][0], p.buffer(0.02)]).buffer(0), 0.002)
            del items[i]
            changed = True
            break
    return [{"poly": p, "role": role} for p, role in items]
