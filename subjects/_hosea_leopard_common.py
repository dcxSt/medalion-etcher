"""Hosea the Leopard - the shared figure for hosea-leopard (front) and hosea-leopard-kid (reverse).

One leopard, drawn once and posed per coin:
  * the HEAD in profile (`Head`), a big cat's and not a dog's: a round domed skull, a short deep muzzle ending in a
    solid dark nose, a heavy white chin under a mouth line that runs back and down behind it, a small round ear
    set low at the back of the skull (its back edge dark). The eye is an almond with a round pupil that `look`s
    where he looks (an optional dubious `brow` over it), or shut in sleep. Small solid spots on the brow and
    cheek, the whisker pad's edge, whisker-root dots and long whiskers. `poly()` is the head alone, for overlaps;
  * the TAIL (`Tail`): long, thick, tapering, spotted along its length, the last stretch a dark tip;
  * his ROSETTES (`rosette`): the joke of the front coin, so they are bold - each a broken ring of three to five
    solid black crescents round a dotted (gold) centre, laid on a jittered grid over his coat, small solid
    spots filling the gaps. His face and tail carry solid spots instead (as a real leopard's do);
  * the TEXTURES (`leopard_textures`): coat (rosettes on clear glass), white chin, throat and belly (a few small
    spots), the ear, the spotted tail, its dark tip;
  * the KID of the reverse (`KidHead`): a young goat's head after Gregory the Goat's, the series' goat;
  * helpers both coins use: `smooth`, `curve`, `blade`, `solid`, `hatch`, `dots`, `strokes`, `snap`, `frame`,
    `tidy`.

Coordinates are mm on the medallion (both coins land at about 1:1), y down. Each coin draws his body itself
(standing in the river on the front, lying couchant on the reverse) round this head and tail.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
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


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def solid(g, step=0.045):
    """Fill a shape (holes allowed) with nested lines so it etches solid black (mm)."""
    out, g = [], g.buffer(0.02)
    while not g.is_empty:
        for p in polys(g):
            out.append(LineString(p.exterior.coords))
            out += [LineString(r.coords) for r in p.interiors]
        g = g.buffer(-step)
    return out


def hatch(reg, pitch, angle):
    if reg is None or reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    return [LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg) for k in np.arange(-R, R, pitch)]


def dots(reg, pitch, r, jitter=0.0, seed=1):
    """Small round dots (outlines) on a staggered grid inside reg: gold glass."""
    if reg is None or reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    out = []
    for j, y in enumerate(np.arange(y0 + pitch / 2, y1, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
            p = Point(x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter))
            if reg.contains(p.buffer(r)):
                out.append(LineString(p.buffer(r, 10).exterior.coords))
    return out


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12):
    """Short fur strokes on a staggered grid, all lying along d (or d(p) if callable)."""
    if reg is None or reg.is_empty:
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


def snap(g):
    """Snap to a 0.002 mm grid (keeps GEOS happy with touching curves), then drop the fixed precision model
    again so the builder's lead buffering does not inherit it (SKILL.md, GEOS errors)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def frame(origin, ang_deg=0.0, scale=1.0, mirror=False):
    """Local -> design: scale, mirror x if asked, rotate by ang_deg (clockwise on the coin, y down), then move."""
    a = np.radians(ang_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    o = np.asarray(origin, float)

    def f(pts):
        P = np.asarray(pts, float) * ([-scale, scale] if mirror else [scale, scale])
        return [tuple(o + R @ p) for p in P]
    return f


# ---------------------------------------------------------------------------------------------
# the head, in profile, facing +x (local units ~ mm; the eye's centre at the origin, y down)
# ---------------------------------------------------------------------------------------------
# the top of the head: back of the skull -> crown -> brow -> nose bridge -> the nose
HEAD_TOP = [(-3.5, 0.2), (-3.15, -0.85), (-2.2, -1.6), (-0.8, -1.95), (0.3, -1.75), (1.1, -1.25), (1.7, -0.65),
            (2.2, -0.1), (2.45, 0.3), (2.55, 0.68)]
# under the nose -> the whisker pad -> the heavy chin -> along the jaw -> the throat
HEAD_UNDER = [(2.4, 0.98), (2.62, 1.38), (2.47, 1.8), (2.0, 1.95), (2.1, 2.3), (1.88, 2.78), (0.9, 3.08),
              (-0.3, 3.08), (-1.5, 2.78), (-2.6, 2.2)]
EAR = [(-2.95, -0.95), (-3.25, -1.7), (-2.95, -2.35), (-2.3, -2.45), (-1.85, -1.95), (-1.75, -1.35)]
EYE = [(-0.75, -0.33), (-0.12, -0.76), (0.6, -0.68), (0.98, -0.2), (0.36, 0.04), (-0.3, -0.08)]
EYE_C = (0.1, -0.3)
PUPIL_R = 0.27
NOSE = [(1.95, -0.32), (2.42, 0.22), (2.55, 0.66), (2.38, 0.98), (2.0, 0.68), (1.82, 0.15)]
# leads: the mouth line, running back from under the whisker pad and down behind the heavy white chin to the
# throat. The cheek line is not a lead: it only bounds the zone where the face gets small spots (not rosettes).
JAW_LINE = [(3.1, 1.92), (2.2, 1.98), (1.4, 2.04), (0.7, 2.16), (0.35, 2.45), (0.25, 2.85), (0.25, 3.6)]
PAD_LINE = [(1.75, -0.45), (1.4, 0.3), (1.3, 1.05), (1.5, 1.75), (1.85, 2.02)]     # painted: the whisker pad's edge
CHEEK_LINE = [(-1.35, -3.2), (-1.3, -1.45), (-2.05, -0.3), (-2.25, 1.0), (-1.95, 2.3), (-1.7, 3.8)]
# painted: the mouth corner, whisker-root dots, whiskers, head spots
MOUTHS = {"flat": [(0.95, 2.12), (0.6, 2.16), (0.35, 2.12)],
          "frown": [(0.95, 2.12), (0.6, 2.2), (0.35, 2.38)],
          "smile": [(0.95, 2.12), (0.6, 2.1), (0.3, 1.88)]}
WHISKER_DOTS = [(1.6, 0.95), (2.05, 1.0), (1.5, 1.32), (1.95, 1.38), (1.75, 1.68)]
WHISKERS = [[(2.15, 1.15), (3.3, 0.85), (4.4, 0.75)],
            [(2.2, 1.4), (3.4, 1.42), (4.6, 1.6)],
            [(2.1, 1.65), (3.1, 1.98), (4.1, 2.4)]]
HEAD_SPOTS = [(-1.25, -1.45, 0.15), (-1.8, -0.75, 0.16), (-0.6, -1.65, 0.12), (-0.75, 0.8, 0.15), (0.15, 0.95, 0.12),
              (-1.45, 0.25, 0.16), (-1.2, 1.5, 0.14), (0.6, 0.5, 0.11), (-0.3, 1.55, 0.11), (1.2, -0.55, 0.1)]


class Head:
    """The leopard's head in profile, placed at the eye centre c with scale s, rotated by tilt (deg, + = nose
    down, clockwise on the coin), mirrored to face left if `mirror`. eyes = "open" (look = -1 back .. +1 forward,
    and up/down) or "shut" (asleep: a curved lid with lashes). mouth = "flat", "frown" or "smile"."""

    def __init__(self, c, s=1.0, tilt=0.0, mirror=False, eyes="open", look=(0.0, 0.0), mouth="flat", brow=0.0):
        self.c, self.s, self.tilt, self.mirror = np.asarray(c, float), s, tilt, mirror
        self.P = frame(c, tilt if not mirror else -tilt, s, mirror)
        self.eyes_mode, self.look, self.mouth, self.brow = eyes, np.asarray(look, float), mouth, brow
        P = self.P
        self.top = P(HEAD_TOP)
        self.under = P(HEAD_UNDER)
        self.ear = smooth(P(EAR), n=10)
        self.eye = smooth(P(EYE), n=10)
        self.nose = smooth(P(NOSE), n=6)

    def p(self, x, y):
        return self.P([(x, y)])[0]

    def poly(self):
        """The head alone (no neck), as a polygon: for overlaps (what the head covers, what covers it)."""
        return smooth(self.top + self.under + self.P([(-3.0, 1.6), (-3.75, 0.9)]), n=10)

    def zone(self, line_pts, side_pts):
        """A region bounded by a polyline (local) closed through far-off local points."""
        return Polygon(self.P(line_pts + side_pts)).buffer(0)

    def regions(self, sil):
        """Named head regions (design units): jaw (the white chin under the mouth line), face (the head in front of
        the cheek line, above the mouth line: small spots, not rosettes)."""
        B = 60
        back = self.zone(CHEEK_LINE, [(CHEEK_LINE[-1][0], B), (-B, B), (-B, -B), (CHEEK_LINE[0][0], -B)])
        below = self.zone(JAW_LINE, [(JAW_LINE[-1][0], B), (B, B), (B, JAW_LINE[0][1])])
        front = sil.difference(back)
        jaw = sil.intersection(below).intersection(self.zone([(-6, -B), (-6, B)], [(B, B), (B, -B)]))
        face = front.difference(below)
        return dict(face=face, jaw=jaw, back=back, below=below)

    def leads(self, body):
        """Lead lines inside the head (the caller clips them to the silhouette). body: the outline the ear stands
        on (the ear's lead runs just past its edge, onto the outline lead)."""
        ear = self.ear.exterior.intersection(body.buffer(0.3))
        ear = linemerge(flat(ear)) if not ear.is_empty else ear              # (one piece: the ring's seam joined)
        out = [ear, curve(self.P(JAW_LINE), n=10).intersection(self.poly().buffer(0.03))]
        if self.eyes_mode == "open":
            out.append(self.eye.exterior)
        return out

    def details(self):
        P = self.P
        d = [curve(P(MOUTHS[self.mouth]), n=6), curve(P(PAD_LINE), n=8)]
        for w in WHISKERS:
            d.append(curve(P(w), n=8))
        if self.eyes_mode == "shut":
            # a sleeping eye: a curved lid line, drawn bold (three close strokes)
            lid = [(-0.7, -0.35), (-0.2, -0.12), (0.45, -0.1), (0.95, -0.28)]
            for dd in (-0.05, 0.0, 0.05):
                d.append(curve(P([(x, y + dd) for x, y in lid]), n=8))
        if self.brow:
            # a raised (dubious) brow over the eye
            b = [(-0.55, -1.0 - 0.2 * self.brow), (0.05, -1.12 - 0.3 * self.brow), (0.7, -1.0 - 0.1 * self.brow)]
            d.append(curve(P(b), n=6))
        return d

    def eyes(self):
        if self.eyes_mode != "open":
            return []
        e = np.array(EYE_C) + self.look * np.array([0.33, 0.1])
        return [(self.p(*e), PUPIL_R * self.s)]

    def solids(self):
        """Shapes painted solid black inside the head: the nose, spots, whisker dots (design units)."""
        P = self.P
        sp = [Point(*P([(x, y)])[0]).buffer(r * self.s, 12) for x, y, r in HEAD_SPOTS]
        wd = [Point(*P([(x, y)])[0]).buffer(0.075 * self.s, 8) for x, y in WHISKER_DOTS]
        return dict(nose=self.nose, spots=unary_union(sp), wdots=unary_union(wd))


# ---------------------------------------------------------------------------------------------
# the tail
# ---------------------------------------------------------------------------------------------
class Tail:
    """A long tail along a centreline (root -> tip), widths along it; the tip end is rounded. The last `dark`
    fraction of its length is the dark tip band (a lead cuts it off)."""

    def __init__(self, cl, widths, dark=0.18, n=16):
        self.cl = LineString(catmull(cl, n=n))
        self.shape = blade(cl, widths, n=n)
        tip = np.array(self.cl.coords[-1])
        self.shape = unary_union([self.shape, Point(*tip).buffer(widths[-1] / 2, 24)]).buffer(0.12).buffer(-0.12)
        L = self.cl.length
        s = L * (1 - dark)
        p = np.array(self.cl.interpolate(s).coords[0])
        t = unit(np.array(self.cl.interpolate(s + 0.05).coords[0]) - p)
        nv = np.array([-t[1], t[0]])
        bow = 0.25
        ring = [p - nv * 2.5 - t * bow * 2, p - nv * 1.0 - t * bow * 0.4, p + t * bow, p + nv * 1.0 - t * bow * 0.4,
                p + nv * 2.5 - t * bow * 2]
        self.cut = LineString(catmull([tuple(q) for q in ring], n=8))
        self.s_cut = s

    def is_tip(self, pt):
        return self.cl.project(pt) > self.s_cut


# ---------------------------------------------------------------------------------------------
# the kid (reverse): a young goat's head, after Gregory the Goat's (the series' goat), smaller and softer
# ---------------------------------------------------------------------------------------------
# head-frame units: s along the head (back of the skull -> nose), h above its axis (toward the crown)
KID_TOP = [(-0.5, 0.6), (0.15, 1.1), (1.0, 1.25), (1.8, 1.08), (2.5, 0.78), (3.1, 0.5), (3.5, 0.28)]
KID_UNDER = [(3.72, -0.02), (3.75, -0.45), (3.5, -0.78), (3.0, -0.98), (2.3, -1.15), (1.45, -1.4), (0.7, -1.6)]
KID_HORN = [(0.9, 0.95), (0.75, 1.65), (0.35, 2.2), (-0.2, 2.45)]        # a short horn, swept back
KID_HORN_W = [0.6, 0.55, 0.45, 0.3]                  # thin enough that its leads fill it: a solid dark horn
KID_EYE = (1.45, 0.38)


class KidHead:
    """The kid's head in profile at `base` (the back of the skull), facing left (dir=-1) or right (dir=+1),
    the nose tilted down by `tilt` degrees, `scale` design units per head unit."""

    def __init__(self, base, tilt=0.0, scale=1.0, dir=-1):
        a = np.radians(tilt)
        self.base, self.k = np.asarray(base, float), scale
        self.u = np.array([dir * np.cos(a), np.sin(a)])                  # along the head, toward the nose
        self.n = np.array([dir * np.sin(a), -np.cos(a)])                # toward the crown
        P = self.P
        self.head = smooth(P(KID_TOP + KID_UNDER + [(0.2, -1.3), (-0.5, -0.4)]), n=10)
        self.horn = blade(P(KID_HORN), [w * scale for w in KID_HORN_W], n=8).difference(self.head.buffer(-0.25 * scale))
        far = [(s_ + 0.28, h_ + 0.02) for s_, h_ in KID_HORN]                 # the far horn, just showing in front
        self.horn_far = blade(P(far), [w * scale for w in KID_HORN_W], n=8).difference(self.head.buffer(-0.25 * scale))
        self.horn_far_cl = curve(P(far), n=8)
        self.horn_cl = curve(P(KID_HORN), n=8)
        # a goat's ear, drooping down the side of the head from behind the eye (held up and back it read as a hare's)
        R = np.asarray(P([(0.75, 0.1)])[0])
        v = unit(-self.u * 0.55 + self.n * -0.83)                       # drooping, down the side of the head
        w = np.array([-v[1], v[0]])
        L, W = 1.75 * scale, 0.95 * scale
        self.ear = Polygon(catmull([tuple(p) for p in [R + w * 0.42 * W, R + v * 0.35 * L + w * 0.5 * W,
                                                       R + v * 0.75 * L + w * 0.32 * W, R + v * L,
                                                       R + v * 0.72 * L - w * 0.3 * W, R + v * 0.3 * L - w * 0.45 * W,
                                                       R - w * 0.42 * W]], closed=True, n=10)).buffer(0)
        # a wisp of a beard under the chin
        self.beard = smooth(P([(3.3, -0.85), (2.95, -1.7), (2.75, -2.55), (2.45, -1.7), (2.05, -1.05)]), n=8)
        self.eye_c = P([KID_EYE])[0]

    def P(self, pts):
        return [tuple(self.base + self.k * (self.u * s_ + self.n * h_)) for s_, h_ in pts]

    def details(self):
        """Painted: the shut eye (a smiling lid with lashes), the nostril, the little mouth."""
        P = self.P
        ex, eh = KID_EYE
        d = []
        for dd in (-0.04, 0.0, 0.04):
            d.append(curve(P([(ex - 0.42, eh + 0.06 + dd), (ex, eh - 0.16 + dd), (ex + 0.42, eh + 0.04 + dd)]), n=6))
        d.append(curve(P([(3.3, 0.05), (3.5, -0.08), (3.55, -0.25)]), n=5))             # nostril
        d.append(curve(P([(3.65, -0.62), (3.3, -0.6), (3.05, -0.48)]), n=5))            # mouth, a little smile
        return d


# ---------------------------------------------------------------------------------------------
# rosettes and spots
# ---------------------------------------------------------------------------------------------
def rosette(c, r, rot, seed=0, w=0.34, n=None):
    """One rosette (mm): a broken ring of n bold crescents (solid when painted), each `w` wide in its middle and
    tapering to round ends, round radius r; the gaps between them a little irregular. Returns (list of crescent
    polygons, the centre disc)."""
    rng = np.random.default_rng(seed)
    n = n or int(rng.choice([3, 4, 4, 5]))
    c = np.asarray(c, float)
    gap = 0.55 if n <= 3 else 0.48
    starts = rot + np.arange(n) * 2 * np.pi / n + rng.uniform(-0.15, 0.15, n)
    out = []
    for i in range(n):
        a0 = starts[i] + gap / 2
        a1 = starts[i] + 2 * np.pi / n - gap / 2 + rng.uniform(-0.1, 0.1)
        th = np.linspace(a0, a1, 16)
        prof = np.sin(np.linspace(0, np.pi, 16)) ** 0.6
        ww = w * (0.35 + 0.65 * prof)
        outer = [tuple(c + (r + wi / 2) * np.array([np.cos(t), np.sin(t)])) for t, wi in zip(th, ww)]
        inner = [tuple(c + (r - wi / 2) * np.array([np.cos(t), np.sin(t)])) for t, wi in zip(th[::-1], ww[::-1])]
        out.append(Polygon(outer + inner).buffer(0))
    centre = Point(*c).buffer(max(r - w / 2 - 0.1, 0.05), 24)
    return out, centre


def rosette_field(region, pitch=2.6, r=0.82, seed=7, jitter=0.2, gap=0.5):
    """Rosette centres (design units) on a jittered staggered grid covering region. Returns [(x, y, r, rot)].
    A rosette that would come within `gap` of one already placed is dropped: two rosettes touching run their
    crescents together into a zigzag that reads as a letter (a W)."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = region.bounds
    out = []
    for j, y in enumerate(np.arange(y0 - pitch, y1 + pitch, pitch * 0.87)):
        for x in np.arange(x0 - pitch + (pitch / 2 if j % 2 else 0), x1 + pitch, pitch):
            p = (x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter))
            rr, rot = r * rng.uniform(0.88, 1.12), rng.uniform(0, 2 * np.pi)
            if all(np.hypot(p[0] - q[0], p[1] - q[1]) >= rr + q[2] + gap for q in out):
                out.append((p[0], p[1], rr, rot))
    return out


def paint_rosettes(pane, ctx, field, inset=0.14, min_frac=0.32):
    """The rosettes of `field` (design units) that fall in this pane, painted solid (mm). A rosette is drawn only
    if enough of it lies inside the pane (min_frac of its disc), and is clipped to the pane. Returns (lines, [(the
    centre to dot, the rosette's disc)], [the crescents painted])."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return [], [], []
    out, holes, blots = [], [], []
    for i, (x, y, r, rot) in enumerate(field):
        c = ctx.Tp([(x, y)])[0]
        rr = r * ctx.k
        disc = Point(*c).buffer(rr + 0.2, 24)
        if not disc.intersects(reg):
            continue
        if disc.intersection(reg).area < min_frac * disc.area:
            continue
        cres, centre = rosette(c, rr, rot, seed=i)
        for g in cres:
            gi = g.intersection(reg)
            if gi.area > 0.03:
                out += solid(gi.buffer(-0.02))
                blots.append(gi)
        cc = centre.intersection(reg.buffer(-0.08))
        if cc.area > 0.08:
            holes.append((cc, disc))
    return out, holes, blots


def spot_field(region, pitch=1.15, r=0.2, seed=3, jitter=0.25):
    """Small spot centres and radii (design units) on a jittered staggered grid covering region."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = region.bounds
    out = []
    for j, y in enumerate(np.arange(y0 - pitch, y1 + pitch, pitch * 0.87)):
        for x in np.arange(x0 - pitch + (pitch / 2 if j % 2 else 0), x1 + pitch, pitch):
            out.append((x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter), r * rng.uniform(0.75, 1.2)))
    return out


def paint_spots(pane, ctx, field, inset=0.16):
    """The spots of `field` that lie wholly inside this pane, painted solid (mm)."""
    reg = pane.buffer(-inset)
    out = []
    for x, y, r in field:
        c = ctx.Tp([(x, y)])[0]
        d = Point(*c).buffer(r * ctx.k, 12)
        if reg.contains(d):
            out += solid(d.buffer(-0.02))
    return out


# ---------------------------------------------------------------------------------------------
# textures
# ---------------------------------------------------------------------------------------------
def leopard_textures(heads, rosettes, spots, belly_spots, tails=()):
    """Painted glass for his panes (mm). heads: the Head objects on this coin; rosettes / spots / belly_spots:
    the fields (design units) for the coat's rosettes, the small spots between them, and the white underside's
    spots; tails: Tail objects (spotted along their length)."""

    def head_solids(pane, ctx, keys):
        out = []
        for h in heads:
            S = h.solids()
            for k in keys:
                g = ctx.T(S[k]).intersection(pane.buffer(-0.1))
                for p in polys(g):
                    if p.area > 0.02:
                        out += solid(p.buffer(-0.02))
        return out

    def coat(pane, ctx):
        """Tawny coat: bold black rosettes on clear glass, each with a gold (dotted) centre. Where the pane runs
        up into a face (in front of a head's cheek line) the face gets its own small spots instead."""
        faces = unary_union([ctx.T(h.zone(CHEEK_LINE, [(CHEEK_LINE[-1][0], 60), (60, 60), (60, -60),
                                                       (CHEEK_LINE[0][0], -60)]).intersection(h.poly().buffer(0.2)))
                             for h in heads])
        body = pane.difference(faces.buffer(0.3))
        out, holes, blots = paint_rosettes(body, ctx, rosettes)
        for cc, disc in holes:
            out += dots(cc, 0.3, 0.05, seed=3)
        # small solid spots in the gaps the rosettes leave (a leopard's neck, the edges of his flanks, his legs)
        taken = unary_union([d.buffer(0.25 + 0.15) for _, d in holes] + [b.buffer(0.2) for b in blots])
        inside = body.buffer(-0.2)
        for x, y, r in spots:
            d = Point(*ctx.Tp([(x, y)])[0]).buffer(r * ctx.k, 12)
            if inside.contains(d) and not d.intersects(taken):
                out += solid(d.buffer(-0.02))
        if pane.intersects(faces):
            out += head_solids(pane, ctx, ("spots", "nose", "wdots"))
        return out

    def white(pane, ctx):
        """Chin, throat, belly: white glass with a few small spots."""
        return paint_spots(pane, ctx, belly_spots, inset=0.2)

    def ear(pane, ctx):
        """The ear: pale inside, its back edge dark (a solid crescent along the back of the pane)."""
        reg = pane.buffer(-0.08)
        h = min(heads, key=lambda h_: ctx.T(h_.ear).distance(pane.centroid))
        sh = reg.difference(affinity.translate(reg, -0.35 if h.mirror else 0.35, 0.12))
        return [g for p in polys(sh) if p.area > 0.03 for g in solid(p.buffer(-0.02))]

    def tail_tex(pane, ctx):
        """The tail: solid spots strung along it, bigger toward the root."""
        out = []
        reg = pane.buffer(-0.12)
        for t in tails:
            cl = ctx.T(t.cl)
            L = cl.length
            k = 0
            rng = np.random.default_rng(int(L * 100) % 997)
            for d in np.arange(1.0, L, 1.15):
                p = np.array(cl.interpolate(d).coords[0])
                q = np.array(cl.interpolate(min(d + 0.05, L)).coords[0]) - p
                q /= np.linalg.norm(q)
                nv = np.array([-q[1], q[0]])
                side = (0.12 if k % 2 else -0.12) + rng.uniform(-0.05, 0.05)
                r = (0.27 if d < L * 0.5 else 0.21) * rng.uniform(0.85, 1.1)
                # an irregular blotch (an ellipse along the tail), not a perfect bead
                sp = affinity.scale(Point(0, 0).buffer(1.0, 16), r * 1.35, r * 0.85)
                sp = affinity.rotate(sp, np.degrees(np.arctan2(q[1], q[0])) + rng.uniform(-20, 20), origin=(0, 0))
                sp = affinity.translate(sp, *(p + nv * side * ctx.k))
                sp = sp.intersection(reg)
                if sp.area > 0.05:
                    out += solid(sp.buffer(-0.02))
                k += 1
        return out

    def dark(pane, ctx):
        """The tail's dark tip."""
        return hatch(pane.buffer(-0.1), 0.3, 45) + hatch(pane.buffer(-0.1), 0.3, -45)

    return {"lp_coat": coat, "lp_white": white, "lp_ear": ear, "lp_dark": dark, "lp_tail": tail_tex}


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
