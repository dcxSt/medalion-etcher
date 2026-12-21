"""Nehemiah the Meerkat - the shared figure for nehemiah-meerkat (front) and nehemiah-meerkat-walls (reverse).

One meerkat, drawn once and posed per coin (and, on the reverse, per member of his family):

  * bolt upright, in profile: ONE continuous outline from the nape over the round crown, down the
    tapering muzzle to the nose, under the chin, down the throat and the round pot-belly, over the
    hind foot and up the haunch and the straight back;
  * the big dark eye patch (solid black: nested leads) with a clear glint for the eye, the black nose
    tip (no ear: every ear mark tried read as a second eye, a nose or a moon at this size);
  * a pale belly split from the fur of the back by one lead from under the jaw to the thigh;
  * forelegs as tapered blades in front of the chest (each coin poses them), paws held up;
  * the thin pointed tail propped on the ground behind him, its last part black.

The figure is built in a local frame: facing +x, feet on y = 0, body axis x = 0, y down, units = mm
for a meerkat about 12 mm tall (s = 1). Mk.P maps local points onto the coin (scale, mirror, move),
and the head can be tilted about the neck (head_tilt, degrees, + = nose up).

Also here: small helpers both coins use (smooth, clean, blade, hatch, dashes, solid, wedge, tidy,
fan_angles).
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


def clean(g, grid=0.002):
    """Snap to a fine grid (heals GEOS noding trouble), then drop the grid again (see SKILL.md)."""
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


def blade(cl, widths, n=12, round_tip=True, round_root=False):
    """A tapered blade along a smooth centreline; widths interpolated along its length."""
    c, nrm, w = _frame(cl, widths, n)
    poly = Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)
    extra = []
    if round_tip and w[-1] > 0.02:
        extra.append(Point(*c[-1]).buffer(w[-1], 24))
    if round_root and w[0] > 0.02:
        extra.append(Point(*c[0]).buffer(w[0], 24))
    return unary_union([poly] + extra) if extra else poly


def blade_cut(cl, widths, frac, n=12):
    """A short line straight across a blade at `frac` of its length (a lead that splits it)."""
    c, nrm, w = _frame(cl, widths, n)
    i = int(round(frac * (len(c) - 1)))
    return LineString([c[i] + nrm[i] * (w[i] + 0.3), c[i] - nrm[i] * (w[i] + 0.3)])


def hatch(reg, pitch, angle, minlen=0.15):
    """Straight hatching at an angle (degrees, y down), clipped to reg (mm)."""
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


def dashes(reg, pitch_y, dash, gap, first=0.3, stagger=0.5, minlen=0.15):
    """Rows of level dashes (sand, water, pavement), staggered row to row (mm)."""
    if reg is None or reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    out = []
    for j, yy in enumerate(np.arange(y0 + first, y1, pitch_y)):
        xx = x0 - (dash + gap) * stagger * (j % 2)
        while xx < x1:
            out += flat(LineString([(xx, yy), (xx + dash, yy)]).intersection(reg))
            xx += dash + gap
    return [l for l in out if l.length > minlen]


def solid(g, step=0.045, grow=0.03):
    """Fill a shape with nested lines so it etches solid black (mm)."""
    out, g = [], g.buffer(grow)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return out


def solid_leads(g, step=0.16, inset=0.05):
    """Closed lead rings nested inside a shape, so it etches solid black however small (no pane left)."""
    out, d = [], 0.0
    g = g.buffer(-inset)
    while not g.buffer(-d).is_empty:
        out += flat(g.buffer(-d).boundary)
        d += step
    return out


def wedge(hc, lo, hi, R=45.0):
    """A wedge from hc between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(hc)] + [tuple(np.asarray(hc) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbour it shares the longest
    edge with (preferring the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape. (After the same helper in _lupo_wolf_common.py.)"""
    items, covered = [], None
    for r in reversed(regions):
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = clean(vis)
        covered = r["poly"] if covered is None else unary_union([covered, r["poly"]])
        for p in polys(vis):
            if p.area > 0.005:
                items.append([p, r["role"], r.get("leads", []), r.get("lead_mm")])

    def small(p):
        return p.area < min_area or p.buffer(-min_w / 2).is_empty

    changed = True
    while changed:
        changed = False
        for i, (p, role, _, _) in enumerate(items):
            if role in hard or not small(p):
                continue
            best, bj = 0.0, None
            for j, (q, r2, _, _) in enumerate(items):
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
    out = []
    for p, role, lds, lw in items[::-1]:
        r = {"poly": p.buffer(0.02, join_style="mitre"), "role": role, "leads": lds}
        if lw:
            r["lead_mm"] = lw
        out.append(r)
    return out


def fan_angles(region, apex, a_start, a_end, w_min=9.0, w_max=16.0, step=1.0, keep_off=()):
    """Angles (deg) of the edges of a fan of wedges from `apex` over `region` from a_start to a_end, chosen
    so every piece the wedges cut out of the region stays fat (after _gallus_rooster_common.fan_angles).
    keep_off: [(point, radius)] spots no edge may pass through (tight notches between figures)."""
    GOOD = 0.9
    from shapely.prepared import prep
    region = region.buffer(0).simplify(0.01)
    pr = prep(region)
    grid = list(np.arange(a_start, a_end + 1e-6, step))
    if grid[-1] < a_end - 1e-6:
        grid.append(a_end)

    def clear(a):
        d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        ray = LineString([tuple(apex), tuple(np.asarray(apex) + 60 * d)])
        return all(ray.distance(Point(*p)) > r for p, r in keep_off)

    grid = [a for i, a in enumerate(grid) if i in (0, len(grid) - 1) or clear(a)]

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
            best[j] = min(cands)
    j, path = len(grid) - 1, []
    while j is not None:
        path.append(grid[j])
        j = best[j][1]
    return path[::-1]


def rot_pts(pts, deg, origin):
    """Turn points by deg about origin; + = counter-clockwise as seen on the coin (y down)."""
    a = np.radians(deg)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    o = np.asarray(origin, float)
    return (np.atleast_2d(np.asarray(pts, float)) - o) @ R.T + o


# ---------------------------------------------------------------------------------------------
# the meerkat, local frame: facing +x, feet on y = 0, body axis x = 0, ~12 mm tall at s = 1
# ---------------------------------------------------------------------------------------------
NECK = (0.0, -9.3)                    # the head turns about this point
HEAD_K = 1.14                         # head size relative to the body (a touch big: he reads as a meerkat)

# the head, nape -> back of the skull -> crown -> forehead -> muzzle -> nose -> chin -> throat
# (the muzzle ends in a rounded nose pad, not a point: a pointed one reads as a beak)
_HEAD = [(-1.0, -9.45), (-1.2, -10.25), (-0.95, -11.0), (-0.3, -11.5), (0.55, -11.7), (1.35, -11.55),
         (2.0, -11.2), (2.6, -10.92), (3.12, -10.72), (3.45, -10.56), (3.62, -10.35), (3.58, -10.12),
         (3.35, -9.98), (2.8, -9.92), (2.05, -9.78), (1.35, -9.56), (0.85, -9.1)]
# the dark eye patch, round the eye and drawn out toward the back of the head. No ear: in profile every
# ear mark tried (a black lobe, a crescent inside the head, a painted crescent) read as a second eye, a
# nose or a moon.
_PATCH = [(2.12, -10.86), (1.82, -11.22), (1.2, -11.32), (0.6, -11.05), (0.2, -10.6), (0.3, -10.32), (0.75, -10.22),
          (1.4, -10.26), (1.9, -10.46)]
_GLINT = (1.32, -10.8)
# the ear: a small clear bump on the back of the skull, behind and a little above the eye (dark ear marks
# inside the head read as a second eye; a bump on the outline reads as an ear, and says "mammal, not bird")
_EAR = [(-0.55, -11.2), (-0.95, -11.55), (-1.35, -11.45), (-1.45, -11.05), (-1.2, -10.65)]
_NOSE_CUT = [(3.12, -11.0), (3.2, -10.4), (3.12, -9.8)]   # the black nose pad lies beyond this
_MOUTH = [(3.3, -10.02), (2.9, -10.1), (2.45, -10.14)]
_JAW = [(-1.35, -9.8), (-0.4, -9.45), (0.45, -9.25), (1.25, -9.25)]   # head | neck
_HEAD_C = (0.95, -10.55)


def _hk(pts):
    """Scale head points about the neck by HEAD_K."""
    a = np.atleast_2d(np.asarray(pts, float))
    return [tuple(p) for p in (a - NECK) * HEAD_K + NECK]


HEAD, PATCH, NOSE_CUT, MOUTH, JAW, EAR = (_hk(v) for v in (_HEAD, _PATCH, _NOSE_CUT, _MOUTH, _JAW, _EAR))
GLINT = (_hk([_GLINT])[0], 0.46)          # mm at s = 1: leaves a white glint of ~0.3 mm radius inside the lead
HEAD_C = _hk([_HEAD_C])[0]
# the body: throat -> chest -> pot belly -> groin -> shin -> hind foot -> heel -> haunch -> back -> nape
BODY = [(0.88, -8.4), (1.05, -7.4), (1.45, -6.1), (1.8, -4.7), (1.82, -3.45), (1.48, -2.4),
        (1.2, -1.4), (1.15, -0.62), (1.9, -0.45), (2.75, -0.3), (3.08, -0.1), (2.75, 0.0), (0.3, 0.0),
        (-0.6, -0.06), (-1.0, -0.5), (-1.55, -1.35), (-1.98, -2.6), (-1.98, -4.1), (-1.72, -5.8),
        (-1.4, -7.4), (-1.15, -8.6)]
# pale belly: one lead from under the jaw down the front of the body to the thigh
BELLY = [(1.05, -9.25), (0.15, -8.6), (-0.15, -7.2), (0.05, -5.4), (0.3, -4.0), (0.7, -3.15), (1.3, -2.55),
         (2.0, -2.35)]
# the haunch: from the rump round the thigh to the knee
THIGH = [(-2.4, -3.65), (-1.2, -3.6), (-0.1, -3.25), (0.6, -2.65), (1.0, -1.95), (1.25, -1.1), (1.6, -0.55),
         (2.0, -0.2), (2.3, 0.4)]
# the tail: out of the rump, arching back and down to the ground behind him (the tripod), then along it
TAIL = ([(-1.6, -2.55), (-2.55, -2.15), (-3.25, -1.3), (-3.55, -0.35), (-3.95, 0.02), (-4.8, 0.05), (-5.75, 0.0)],
        [1.2, 1.02, 0.86, 0.66, 0.5, 0.36, 0.18])
# a shorter prop for small figures (their tails are all black, solid lead)
TAIL_SHORT = ([(-1.6, -2.55), (-2.45, -2.05), (-2.95, -1.1), (-3.2, -0.25), (-3.8, 0.02), (-4.6, 0.02)],
              [1.25, 1.1, 0.95, 0.75, 0.55, 0.32])
TAIL_TIP = 0.26                        # the black tip starts here (share of the tail's length): every part of
#                                        the tail thinner than ~0.95 mm is in the black tip, which is solid lead
# forelegs, sentinel default: from the chest -> wrist -> paw hanging down
FORE = ([(0.35, -8.0), (1.2, -7.2), (1.95, -6.95), (2.15, -6.3)], [1.1, 1.0, 0.92, 0.8])


class Mk:
    """One meerkat on the coin. x, y: where the body axis meets the ground (mm); s: scale (1 = ~12 mm
    tall); mirror: face left. head_tilt: degrees, + = nose up. fore: list of (centreline, widths) in local
    coords for the forelegs, front (near) one LAST. tail: (centreline, widths) or None for the default."""

    def __init__(self, x, y, s=1.0, mirror=False, head_tilt=0.0, fore=None, tail=None, bib_top=None,
                 tail_tip=None, thigh=True, belly=True, ear=True, jaw=True):
        self.x, self.y, self.s, self.mirror, self.tilt = x, y, s, mirror, head_tilt
        self.bib_top = bib_top                # local y where the pale belly starts (None: right under the jaw)
        self.tail_tip = TAIL_TIP if tail_tip is None else tail_tip   # 0 = the whole tail black (small figures)
        self.thigh = thigh                    # the haunch lead (too fussy on small figures)
        self.belly = belly                    # the pale belly (on small figures a white front reads as a penguin)
        self.ear = ear
        self.jaw = jaw                        # the head | neck lead (on small figures it leaves a sliver)
        self.fore = fore if fore is not None else [FORE]
        self.tail = tail if tail is not None else TAIL
        self._build()

    # ---- frames ----
    def P(self, pts):
        """Local (body) points -> coin mm."""
        a = np.atleast_2d(np.asarray(pts, float)).copy()
        if self.mirror:
            a[:, 0] = -a[:, 0]
        return [tuple(p) for p in a * self.s + np.array([self.x, self.y])]

    def H(self, pts):
        """Local head points (turned by head_tilt about the neck) -> coin mm."""
        return self.P(rot_pts(pts, self.tilt, NECK))

    def p(self, pt):
        return self.P([pt])[0]

    def h(self, pt):
        return self.H([pt])[0]

    def local(self, pt):
        """Coin mm -> local (body) coordinates (to pose a paw on something drawn on the coin)."""
        x, y = (np.asarray(pt, float) - np.array([self.x, self.y])) / self.s
        return (-x if self.mirror else x, y)

    def G(self, g):
        """Local geometry -> coin mm."""
        if self.mirror:
            g = affinity.scale(g, -1, 1, origin=(0, 0))
        return affinity.affine_transform(g, [self.s, 0, 0, self.s, self.x, self.y])

    # ---- the figure ----
    def _build(self):
        H, P = self.H, self.P
        head_pts = H(HEAD)
        body_pts = P(BODY)
        body = smooth(head_pts + body_pts, n=12)
        if self.ear:
            body = unary_union([body, smooth(H(EAR) + H([(-0.6, -10.7)]), n=8)]).buffer(0.04).buffer(-0.04)
        tail_cl, tail_w = self.tail
        tail = blade(P(tail_cl), [w * self.s for w in tail_w], n=10)
        forelegs = [blade(P(cl), [w * self.s for w in ws], n=8, round_root=True) for cl, ws in self.fore]
        sil = clean(unary_union([body, tail] + forelegs).buffer(0.03).buffer(-0.03))
        self.body, self.tail_poly, self.forelegs, self.sil = body, tail, forelegs, sil

        patch = smooth(H(PATCH), n=8)
        gc, gr = GLINT
        # the glint only where it can stay a real pane (big meerkats); on small ones the patch is all black
        glint = Point(*self.h(gc)).buffer(gr * self.s, 32) if gr * self.s >= 0.4 else Point(*self.h(gc)).buffer(1e-4)
        nose_cut = LineString(catmull(H(NOSE_CUT), n=6))
        head_zone = Polygon(H(HEAD[:-1]) + H(JAW[::-1])).buffer(0)
        jaw = LineString(catmull(H(JAW), n=8))
        # what is in front of the body: the near foreleg; the tail is behind the haunch
        front = unary_union(forelegs)
        belly_line = LineString(catmull(P(BELLY), n=10))
        if self.bib_top is not None:          # start the pale front lower down (e.g. under a raised arm)
            cut = Polygon(P([(-5, self.bib_top), (5, self.bib_top), (5, 2), (-5, 2)])).buffer(0)
            belly_line = max(flat(belly_line.intersection(cut)), key=lambda l: l.length)
        thigh_line = LineString(catmull(P(THIGH), n=10))
        tip_cut = blade_cut(P(tail_cl), [w * self.s for w in tail_w], max(self.tail_tip, 0.02), n=10)
        # the pale belly lies between the belly lead and the front outline, above the thigh
        belly_poly = Polygon(list(belly_line.coords) + P([(5.0, -2.1), (5.0, -9.6)])).buffer(0)
        thigh_poly = Polygon(list(thigh_line.coords) + P([(2.5, 0.5), (-2.6, 0.5)])).buffer(0)
        nose_poly = Polygon(list(nose_cut.coords) + H([(4.5, -9.6), (4.5, -11.2)])).buffer(0)

        # leads: forelegs in front of everything; tail behind the body
        leads = []
        leads += [fl.exterior for fl in forelegs]
        hide_front = front.buffer(-0.02)
        if self.belly:
            leads += flat(belly_line.difference(hide_front))
        if self.thigh:
            leads += flat(thigh_line.difference(hide_front))
        if self.jaw:
            leads += flat(jaw.difference(hide_front))
        if self.tail_tip > 0:            # (an all-black tail is bounded by its own solid rings)
            leads += flat(body.exterior.intersection(tail.buffer(0.05)).difference(hide_front))   # tail root
        # the patch is filled with nested closed leads, so it etches solid black round the clear glint
        ring = patch.difference(glint) if glint.area > 1e-6 else patch
        d = 0.0
        while not ring.buffer(-d).is_empty:
            leads += flat(ring.buffer(-d).boundary)
            d += 0.16
        leads += flat(nose_cut)
        if self.tail_tip > 0:
            leads.append(tip_cut)
        self.leads = leads

        self.zones = {
            "foreleg": front, "patch": patch.difference(glint), "glint": glint,
            "nose": nose_poly.intersection(body), "head": head_zone,
            "belly": belly_poly.intersection(body).difference(thigh_poly) if self.belly else Point(0, 0).buffer(1e-4),
            "thigh": thigh_poly.intersection(body) if self.thigh else Point(0, 0).buffer(1e-4),
            "tail": tail.difference(body),
        }
        # the black tip: the part of the tail beyond the cut, toward the tip
        tc = np.array(tip_cut.coords)
        tip_end = np.array(self.P([tail_cl[-1]])[0])
        mid = tc.mean(axis=0)
        d = tip_end - mid
        d /= np.linalg.norm(d)
        n_ = np.array([-d[1], d[0]])
        far_box = Polygon([tuple(mid + n_ * 4), tuple(mid + n_ * 4 + d * 20), tuple(mid - n_ * 4 + d * 20),
                           tuple(mid - n_ * 4)])
        self.zones["tail_tip"] = tail.intersection(far_box).difference(body)
        # the nose pad, like the eye patch, is solid lead
        d = 0.0
        nz = self.zones["nose"].buffer(-0.05)
        while not nz.buffer(-d).is_empty:
            self.leads += flat(nz.buffer(-d).boundary)
            d += 0.16
        # the black tip is filled with nested closed leads, so it etches solid however thin it gets
        d = 0.0
        tipz = self.zones["tail_tip"].buffer(-0.05)
        while not tipz.buffer(-d).is_empty:
            self.leads += flat(tipz.buffer(-d).boundary)
            d += 0.16
        self.mouth = LineString(catmull(H(MOUTH), n=6))
        self.details = [self.mouth]
        self.eye_c = self.h(gc)
        self.head_c = self.h(HEAD_C)
        self.mouth_pt = self.h(MOUTH[0])
        self.mouth_corner = self.h(MOUTH[1])

    def role(self, pt):
        """Pane role inside the meerkat (unique names, so the style never swaps the texture)."""
        z = self.zones
        if z["glint"].buffer(0.02).contains(pt):
            return "mk_glint"
        if z["patch"].buffer(0.02).contains(pt):
            return "mk_black"
        if z["nose"].buffer(0.02).contains(pt):
            return "mk_black"
        if z["foreleg"].buffer(0.02).contains(pt):
            return "mk_paw"
        if z["tail_tip"].buffer(0.02).contains(pt):
            return "mk_black"
        if z["tail"].buffer(0.02).contains(pt):
            return "mk_tail"
        if z["head"].contains(pt):
            return "mk_head"
        if z["thigh"].contains(pt):
            return "mk_thigh"
        if z["belly"].contains(pt):
            return "mk_belly"
        return "mk_fur"
