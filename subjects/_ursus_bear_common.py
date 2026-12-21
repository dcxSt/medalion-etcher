"""Ursus the Bear - the shared figure for ursus-bear (front) and ursus-bear-firewood (reverse).

A big brown bear, drawn once here and posed per coin. What makes him the same character on both:
  * the HEAD (bear_head): a brown bear's head in profile - round ear on the back of the crown, a
    domed brow, the dished face running down to a long, deep muzzle, a big black nose pad (solid),
    a heavy jaw and a shaggy cheek ruff. His face is the same on both coins: a small eye under a
    heavy, half-shut lid and a raised brow (resigned), and a mouth line whose corner turns up
    (good humour).
  * his COAT (bear_textures): brown glass painted with shaggy fur - short tufts of two or three
    curved strokes lying back along the body; denser, darker strokes on the shaded side and the far
    legs; a lighter muzzle with fine short hairs; the ear dark.
  * his PAWS (paw, claws): broad paws, flat underneath, with four long curved claws painted solid
    in front of each near paw.

Also the small shape helpers both coins use (smooth, blade, limb, clean, hatch, solid, strokes,
tidy, wedge). Coordinates are mm on the medallion (both coins are laid out at about 1:1), y down.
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


def curve(pts, n=16):
    return LineString(catmull(pts, n=n))


def clean(g, grid=0.002):
    """Snap to a grid to cure GEOS noding errors, then drop the grid again (see SKILL.md)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), grid), 0)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def blade(cl, widths, n=16):
    """A tapered blade along a smooth centreline; widths interpolated along its arc length."""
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


def wedge(c, lo, hi, R=45.0):
    """A wedge from point c between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 32))
    return Polygon([tuple(c)] + [tuple(np.asarray(c) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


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


def solid(g, step=0.045, inset=0.03):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-inset)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return [l for l in out if l.length > 0.05]


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12, minlen=0.15):
    """Short strokes on a staggered grid, all lying along d (mm)."""
    if reg is None or reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    out = []
    d = unit(d)
    sd = np.array([-d[1], d[0]])
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pb)):
        for x in np.arange(x0 - 0.5 + (pa / 2 if j % 2 else 0), x1 + 0.5, pa):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            ln = length * rng.uniform(0.85, 1.15)
            b = rng.uniform(-curl, curl)
            out += flat(LineString([p + d * ln * t + sd * b * t * t for t in np.linspace(0, 1, 6)]).intersection(reg))
    return [g for g in out if g.length > minlen]


def stipple(reg, pitch, r, seed, jitter=0.3):
    """Loosely scattered dots (mm)."""
    if reg is None or reg.is_empty:
        return []
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = reg.bounds
    out = []
    for j, y in enumerate(np.arange(y0, y1, pitch * 0.87)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
            q = Point(x + rng.uniform(-jitter, jitter) * pitch, y + rng.uniform(-jitter, jitter) * pitch)
            if reg.contains(q.buffer(r)):
                out.append(LineString(q.buffer(r, 8).exterior.coords))
    return out


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbour it shares the longest
    edge with (preferring the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape. Returns [{"poly", "role", "leads"}]. Not snapped to a grid (see SKILL.md)."""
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


# ---------------------------------------------------------------------------------------------
# the head
# ---------------------------------------------------------------------------------------------
class HeadFrame:
    """Points on the head: u along it (back of the skull -> nose tip), v across it (+ = toward the jaw).
    angle = heading in degrees on the coin (0 = level, + = nose turning down); facing = +1 right / -1 left."""

    def __init__(self, base, angle, scale=1.0, facing=1):
        a = np.radians(angle)
        f = float(facing)
        self.base = np.asarray(base, float)
        self.U = np.array([f * np.cos(a), np.sin(a)]) * scale
        self.V = np.array([-np.sin(a) * f, np.cos(a)]) * scale
        self.k, self.f = scale, f

    def __call__(self, u, v):
        return tuple(self.base + self.U * u + self.V * v)

    def pts(self, uv):
        return [self(u, v) for u, v in uv]

    def g(self, geom):
        U, V = self.U, self.V
        return affinity.affine_transform(geom, [U[0], V[0], U[1], V[1], self.base[0], self.base[1]])


# the head outline (u forward, v toward the jaw), from the top of the neck over the crown, the domed
# brow, the dished face and the long muzzle to the nose, then back under the jaw to the throat
HEAD_TOP = [(-0.5, -1.95), (0.4, -2.5), (1.4, -2.7), (2.4, -2.55), (3.05, -2.2), (3.45, -1.75),
            (4.05, -1.55), (4.75, -1.45), (5.25, -1.38)]
HEAD_NOSE = [(5.7, -1.25), (6.0, -0.85), (5.98, -0.3)]
HEAD_JAW = [(5.75, 0.1), (5.25, 0.38), (4.7, 0.62), (4.2, 0.88), (3.85, 1.2), (3.35, 1.5), (2.7, 1.86),
            (1.95, 2.3), (1.15, 2.66), (0.35, 2.86), (-0.4, 2.9)]
EAR_C, EAR_R = (0.6, -2.6), 0.95
EYE_C = (2.78, -1.22)
NOSE_PAD = [(5.12, -1.32), (5.68, -1.3), (6.03, -0.86), (6.0, -0.34), (5.6, -0.24), (5.25, -0.6)]
MOUTH = [(5.55, -0.2), (5.05, -0.02), (4.5, 0.14), (4.05, 0.2), (3.8, 0.08), (3.7, -0.12)]


def bear_head(H):
    """The head in a HeadFrame. Returns dict: outline (points of the profile, top of the neck -> throat),
    ear (polygon), nose (polygon, solid), details (painted lines), eye (centre, radius on the coin),
    muzzle_line (the lead between the brown face and the lighter muzzle), cheek_line (lead: face | ruff)."""
    k = H.k
    outline = H.pts(HEAD_TOP + HEAD_NOSE + HEAD_JAW)
    ear = Point(*H(*EAR_C)).buffer(EAR_R * k, 48)
    nose = smooth(H.pts(NOSE_PAD), n=8)
    details = []
    ec = np.array(EYE_C)
    er = 0.31
    # the eye, half shut: the lower half of a dark disc under a heavy lid (painted solid)
    th = np.linspace(-0.15, np.pi + 0.15, 24)
    lower = Polygon(H.pts([tuple(ec + er * np.array([np.cos(t), np.sin(t)])) for t in th])).buffer(0)
    details += solid(lower, step=0.04, inset=0.0)
    # the lid: a thick arc lying across the top of the eye, ends tucked to the eye's corners
    lid_th = np.linspace(np.pi + 0.05, 2 * np.pi - 0.05, 16)
    for dr in (0.0, 0.05, 0.1):
        rr_ = er + 0.06 - dr
        details.append(LineString(H.pts([tuple(ec + (rr_ * np.cos(t), 0.55 * rr_ * np.sin(t) + 0.02)) for t in lid_th])))
    # a raised, rueful brow above the lid (resigned), doubled so it etches bold
    for dv in (0.0, 0.05):
        details.append(LineString(catmull(H.pts([(2.25, -1.76 - dv), (2.7, -1.98 - dv), (3.2, -1.9 - dv)]), n=8)))
    # the mouth, its corner turned up (good humour), doubled so it etches a little bolder
    m = LineString(catmull(H.pts(MOUTH), n=8))
    details.append(m)
    try:
        details += flat(m.offset_curve(0.05 * k))
    except Exception:
        pass
    eye = (H(*ec), er * k)
    # the lighter muzzle: from the dish of the face down to the corner of the mouth
    muzzle_line = LineString(catmull(H.pts([(3.85, -2.4), (3.58, -1.5), (3.5, -0.7), (3.62, 0.1), (3.95, 0.75), (4.2, 1.6)]),
                                     n=10))
    # the cheek ruff: from behind the ear down round the back of the jaw
    cheek_line = LineString(catmull(H.pts([(-0.75, -2.6), (-0.2, -1.2), (0.45, 0.3), (0.9, 1.5), (1.05, 3.3)]),
                                    n=10))
    return dict(outline=outline, ear=ear, nose=nose, details=details, eye=eye, muzzle_line=muzzle_line,
                cheek_line=cheek_line, H=H)


# ---------------------------------------------------------------------------------------------
# paws
# ---------------------------------------------------------------------------------------------
def paw(heel, toe, ground, h=1.3):
    """A broad paw resting flat on the ground from heel (x) to toe (x): flat underneath, rounded on top,
    the toes a little higher than the heel."""
    f = 1.0 if toe > heel else -1.0
    L = abs(toe - heel)
    x = lambda t: heel + f * L * t
    return smooth([(x(0.0), ground - 0.05), (x(-0.04), ground - h * 0.6), (x(0.15), ground - h),
                   (x(0.55), ground - h * 1.02), (x(0.9), ground - h * 0.8), (x(1.03), ground - h * 0.35),
                   (x(0.98), ground - 0.02), (x(0.5), ground + 0.02)], n=10)


def claw_hooks(roots, facing=1, reach=0.55, drop=0.7, width=0.26):
    """Long dark claws, painted over the toes: from each root a hook curving forward (facing +1 = right)
    and down. Returns the claw shapes (fill them with solid() as details; keep fur texture clear of them)."""
    f = float(facing)
    out = []
    for x, y in roots:
        cl = [(x - 0.05 * f, y), (x + 0.3 * f, y + 0.05), (x + (reach - 0.05) * f, y + drop * 0.5),
              (x + reach * f, y + drop)]
        out.append(blade(cl, [width, width * 0.92, width * 0.6, 0.05], n=8))
    return out


# ---------------------------------------------------------------------------------------------
# his painted glass (mm)
# ---------------------------------------------------------------------------------------------
def bear_textures(facing=1, seed=0, head_angle=0.0):
    """Painted glass for the bear's panes. facing: +1 head to the right (fur lies back to the left);
    head_angle: the head's heading (deg, + = nose down), so the face fur lies back along the head.
    Roles are prefixed ub_ so they never collide with the style's role names."""
    back = np.array([-float(facing), 0.0])
    ha = np.radians(head_angle)
    head_back = np.array([-float(facing) * np.cos(ha), -np.sin(ha)])

    def coat(pane, ctx):
        """Brown coat: shaggy strokes lying back along the body and a little down."""
        return strokes(pane.buffer(-0.15), unit(back + [0, 0.35]), 0.5, 0.46, 0.62, 3 + seed, curl=0.2,
                       jitter=0.1)

    def haunch(pane, ctx):
        """The round of the haunch and shoulder: strokes running down and back over the muscle."""
        return strokes(pane.buffer(-0.15), unit(back * 0.45 + [0, 1.0]), 0.5, 0.46, 0.62, 4 + seed, curl=0.2,
                       jitter=0.1)

    def coat_dark(pane, ctx):
        """The shaded side (far legs, under the belly): close strokes."""
        return strokes(pane.buffer(-0.12), unit(back * 0.25 + [0, 1.0]), 0.28, 0.34, 0.62, 5 + seed, curl=0.1,
                       jitter=0.05)

    def leg(pane, ctx):
        """Near legs: strokes running down the leg."""
        return strokes(pane.buffer(-0.15), unit([0.12 * facing, 1.0]), 0.5, 0.5, 0.58, 13 + seed, curl=0.15,
                       jitter=0.08)

    def ruff(pane, ctx):
        """The shaggy cheek ruff and neck: long strokes hanging down and back."""
        return strokes(pane.buffer(-0.13), unit(back * 0.55 + [0, 1.0]), 0.42, 0.42, 0.75, 7 + seed, curl=0.22,
                       jitter=0.08)

    def face(pane, ctx):
        """The brow, cheek and jaw: fine short hair lying back along the head from the nose."""
        return strokes(pane.buffer(-0.16), unit(head_back + [0, 0.12]), 0.5, 0.44, 0.4, 9 + seed, curl=0.14,
                       jitter=0.08)

    def muzzle(pane, ctx):
        """The lighter muzzle: sparse, fine short hairs lying back from the nose."""
        return strokes(pane.buffer(-0.2), unit(head_back), 0.62, 0.55, 0.3, 21 + seed, curl=0.04,
                       jitter=0.08)

    def dark(pane, ctx):
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.32, 45) + hatch(reg, 0.32, -45)

    def ear(pane, ctx):
        reg = pane.buffer(-0.09)
        return hatch(reg, 0.3, 45) + hatch(reg, 0.3, -45)

    return {"ub_coat": coat, "ub_haunch": haunch, "ub_coat_dark": coat_dark, "ub_leg": leg, "ub_ruff": ruff,
            "ub_face": face, "ub_muzzle": muzzle, "ub_dark": dark, "ub_ear": ear, "ub_blank": lambda p, c: []}
