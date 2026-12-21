"""Hubert the Stag - the shared figure for hubert-stag (front) and hubert-stag-brook (reverse).

One red-deer stag in two views (head-on with his body at three-quarters on the front, in profile
drinking on the reverse). What makes him the same character on both coins lives here:
  * the antlers: built by `antler` from a beam plus brow, bez and trez tines and a cupped crown,
    with one shared taper (BEAM_W, TINE_W). They etch as solid lead - dark tracery - because nested
    closed fill leads cover them completely (a 0.8 mm part would otherwise keep a sliver of glass
    inside its outline and read as a hollow pipe);
  * his painted glass (`stag_textures`): a red-brown coat in short strokes lying back along the body,
    a shaded far side, a shaggy dark neck mane in long hanging strokes, a pale face in fine hair
    lying toward the dark nose;
  * the bracken he stands in (`fern_sprigs`): little fern fronds painted on green glass.

Also the small shape helpers both coins use, and `tidy`, which folds sliver pieces of scenery into
their neighbours. Coordinates are design units (about mm on the medallion), y down.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Polygon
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


def mirror(g, x0=17.5):
    return affinity.scale(g, -1, 1, origin=(x0, 0))


def mirror_pts(pts, x0=17.5):
    return [(2 * x0 - x, y) for x, y in pts]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def leaf(c, ang_deg, L, W):
    """A slim pointed leaf (lens), centred at c, pointing along ang_deg."""
    a = np.radians(ang_deg)
    v = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-v[1], v[0]])
    t = np.linspace(-1, 1, 21)
    up = [tuple(np.asarray(c) + v * L / 2 * tt + nv * W / 2 * (1 - tt * tt)) for tt in t]
    dn = [tuple(np.asarray(c) + v * L / 2 * tt - nv * W / 2 * (1 - tt * tt)) for tt in t[::-1]]
    return Polygon(up + dn[1:-1]).buffer(0)


def lobed(cx, cy, r, k, n=7, amp=0.1):
    """A clump of foliage: a round with a softly scalloped edge."""
    th = np.linspace(0, 2 * np.pi, 241)
    rr = r * (1 - amp + amp * np.abs(np.sin(n / 2 * th + k)) ** 0.6)
    return Polygon(np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)]).buffer(0)


def wedge(c, lo, hi, R=45.0):
    """A wedge from point c between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(c)] + [tuple(np.asarray(c) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


class HeadFrame:
    """Points on a head seen in profile, facing left: s along it (back of the skull -> nose), h above its
    axis (toward the crown). tilt = how far the nose points below the horizontal (degrees); k = scale."""

    def __init__(self, poll, tilt_deg, k=1.0):
        a = np.radians(tilt_deg)
        self.p = np.asarray(poll, float)
        self.u = np.array([-np.cos(a), np.sin(a)]) * k
        self.n = np.array([-self.u[1], self.u[0]])

    def __call__(self, s, h):
        return tuple(self.p + self.u * s + self.n * h)

    def pts(self, sh):
        return [self(s, h) for s, h in sh]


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


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12):
    """Short fur strokes on a staggered grid, all lying along d (mm)."""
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
    return [g for g in out if g.length > 0.15]


def fern_sprigs(pane, ctx):
    """Bracken: green glass painted with little fern fronds, each a curved rachis with its pinnae swept
    toward the tip, leaning alternately left and right in staggered rows."""
    reg = pane.buffer(-0.18)
    x0, y0, x1, y1 = pane.bounds
    rng = np.random.default_rng(31)
    out = []
    for j, yy in enumerate(np.arange(y0 + 1.35, y1 + 1.0, 1.15)):
        for i, xx in enumerate(np.arange(x0 - 0.6 + (0.85 if j % 2 else 0), x1 + 0.5, 1.7)):
            sg = 1 if (i + j) % 2 else -1
            base = np.array([xx, yy]) + rng.uniform(-0.1, 0.1, 2)
            t = np.linspace(0, 1, 12)
            rach = np.c_[base[0] + sg * (0.35 * t + 0.35 * t * t), base[1] - 1.25 * t]
            out += flat(LineString(rach).intersection(reg))
            for tt in (0.25, 0.45, 0.65, 0.82):
                k = int(tt * 11)
                p = rach[k]
                d = unit(rach[min(k + 1, 11)] - rach[k])
                nrm = np.array([-d[1], d[0]])
                ln = 0.42 * (1.05 - tt)
                for side in (-1, 1):
                    out += flat(LineString([p, p + nrm * side * ln + d * ln * 0.6]).intersection(reg))
    return [g for g in out if g.length > 0.1]


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbour it shares the longest
    edge with (preferring the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape. Returns [{"poly", "role", "leads"}].

    The pieces are cut straight from `avail` and never snapped to a grid: the builder re-cuts them by the
    same field, so their edges along the subject come out identical. (Snapped pieces next to the thin antler
    tines gave GEOS noding errors in the builder's sky overlay, and keeping the grid turned a tree trunk into
    a solid lead blob.)"""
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
# the antlers
# ---------------------------------------------------------------------------------------------
# taper of the main beam (burr -> crown) and of a tine (root -> point); the same on both coins
BEAM_W = [0.98, 0.9, 0.84, 0.78, 0.72, 0.62, 0.5, 0.2]
TINE_W = [0.8, 0.66, 0.5, 0.3, 0.12]
CROWN_W = [0.7, 0.55, 0.4, 0.25, 0.12]


def antler(beam, tines, crown, fillet=0.3, beam_w=BEAM_W, tine_w=TINE_W, crown_w=CROWN_W):
    """One antler. beam: centreline from the burr to the beam's own point; tines: centrelines (root on the
    beam -> point) of brow, bez and trez; crown: centrelines of the other crown points.
    Returns (shape, fill leads). The fill leads are nested closed rings inside the shape; with the outline
    lead they cover it completely, so the antler etches as solid lead (closed rings: no loose lead ends)."""
    parts = [blade(beam, beam_w)] + [blade(t, tine_w) for t in tines] + [blade(t, crown_w) for t in crown]
    g = unary_union(parts).buffer(fillet, 24).buffer(-fillet, 24)      # fillet the crotches between tines
    g = clean(g)
    fill = []
    for d in (0.12, 0.26, 0.4, 0.54):
        fill += flat(g.buffer(-d, join_style="round").boundary)
    return g, [f.intersection(g) for f in fill]


# ---------------------------------------------------------------------------------------------
# the stag's painted glass (mm)
# ---------------------------------------------------------------------------------------------
def stag_textures(facing=0, seed=0):
    """Painted glass for the stag's panes. facing: +1 body toward the right (fur lies to the left), -1 the
    other way. Roles are prefixed st_ so they never collide with the style's role names (the style maps
    "face" to its own shading)."""
    back = np.array([-float(facing), 0.0])

    def coat(pane, ctx):
        """Red-brown coat: short fur strokes lying back along the body."""
        return strokes(pane.buffer(-0.14), unit(back + [0, 0.3]), 0.62, 0.55, 0.48, 3 + seed, curl=0.1, jitter=0.1)

    def coat_dark(pane, ctx):
        """The shaded side of the coat (and the haunch): close strokes."""
        return strokes(pane.buffer(-0.12), unit(back + [0, 0.3]), 0.34, 0.32, 0.55, 5 + seed, curl=0.1, jitter=0.07)

    def leg(pane, ctx):
        """Legs: a few strokes running down the leg."""
        return strokes(pane.buffer(-0.16), unit([0.1 * facing, 1.0]), 0.6, 0.62, 0.42, 13 + seed, curl=0.04,
                       jitter=0.05)

    def ruff(pane, ctx):
        """The shaggy dark neck mane: long close strokes hanging down."""
        return strokes(pane.buffer(-0.1), unit(back * 0.2 + [0, 1.0]), 0.28, 0.4, 0.75, 7 + seed, curl=0.2,
                       jitter=0.06)

    def face(pane, ctx):
        """The face: fine short hair lying down the face toward the nose."""
        return strokes(pane.buffer(-0.16), unit([-0.25 * facing, 1.0]), 0.6, 0.5, 0.34, 9 + seed, curl=0.05,
                       jitter=0.08)

    def dark(pane, ctx):
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.32, 45) + hatch(reg, 0.32, -45)

    blank = lambda pane, ctx: []

    return {"st_coat": coat, "st_coat_dark": coat_dark, "st_leg": leg, "st_ruff": ruff, "st_face": face,
            "st_antler": blank, "st_ear_in": blank, "st_rump": blank, "st_dark": dark,
            "st_ear": lambda p, c: hatch(p.buffer(-0.09), 0.32, 90)}
