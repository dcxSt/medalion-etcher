"""Euphemia the Owl - the shared figure for euphemia-owl (front) and euphemia-owl-desert (reverse).

One eagle-owl, drawn once, facing us, so she is the same character on both coins:
  * head and barrel body are ONE outline (an owl has no neck to speak of);
  * two long ear tufts rising from the corners of a broad, flat-topped head, a streaked crown;
  * the facial disc: a brow lead dipping in a soft V between the eyes and a chin lead in two round
    lobes, fine feathers radiating from each eye;
  * HUGE round eyes: a clear iris ringed in lead with fine iris lines, a big black pupil with a
    catchlight (she is the one who stayed awake);
  * a small dark hooked beak between the eyes (painted solid), a pale throat bib under the disc;
  * the breast in staggered rows of rounded feather panes, each barred with a dark shaft streak;
    the lower belly barred only;
  * folded wings down both sides: scalloped coverts, then long barred flight feathers;
  * feathered toes over the front of the perch, dark hooked talons (painted solid over the perch).

Coordinates: her own design units = mm at s=1, y down, origin on the top of the perch between her
feet. euphemia() returns her geometry; place() moves and scales every piece of her together;
owl_role() and owl_textures() give her pane roles and painted detail; claw_lines() paints her talons
onto whatever pane she grips; glory_rings() is her halo's inside. Also here: small shape helpers,
hatch/solid painters, wedge (a sky wedge from the hole) and tidy (folds sliver scenery pieces into
their neighbours).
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
    return shapely.set_precision(g.buffer(0), grid)


def blade(cl, widths, n=16):
    """A tapered blade along a smooth centreline; widths interpolated along its arc length."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def peaked(pts, sharp, r=0.16, n=10):
    """Closed smooth outline through pts, except at index `sharp`, which stays a point (a hood's peak)."""
    seq = pts[sharp:] + pts[:sharp] + [pts[sharp]]
    return Polygon(catmull(seq, n=n)).buffer(r).buffer(-r).buffer(0)


def leaf(c, ang_deg, L, W):
    """A slim pointed leaf (lens), centred at c, pointing along ang_deg, length L, width W."""
    a = np.radians(ang_deg)
    v = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-v[1], v[0]])
    t = np.linspace(-1, 1, 21)
    up = [tuple(np.asarray(c) + v * L / 2 * tt + nv * W / 2 * (1 - tt * tt)) for tt in t]
    dn = [tuple(np.asarray(c) + v * L / 2 * tt - nv * W / 2 * (1 - tt * tt)) for tt in t[::-1]]
    return Polygon(up + dn[1:-1]).buffer(0)


def mirror_pts(pts):
    return [(-x, y) for x, y in pts]


def hatch(reg, pitch, angle):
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
    return out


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


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbour it shares the longest
    edge with (preferring the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape. Returns [{"poly", "role"}] (each region's extra "leads" are carried over)."""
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
            items[bj][0] = clean(unary_union([items[bj][0], p.buffer(0.02)]))
            del items[i]
            changed = True
            break
    return [{"poly": p, "role": role, "leads": lds} for p, role, lds in items]


def star_shape(c, r, k=4, inner=0.36, rot=-90.0):
    pts = []
    for i in range(2 * k):
        a = np.radians(rot + i * 180.0 / k)
        rr = r if i % 2 == 0 else r * inner
        pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
    return Polygon(pts)


# ---------------------------------------------------------------------------------------------
# Euphemia
# ---------------------------------------------------------------------------------------------
EYE_X, EYE_Y = 1.92, -10.5       # eye centres (+-x)
IRIS_R = 1.3                     # the iris: huge
PUPIL_R = 0.68
HEAD_C = (0.0, -10.7)
ROWS = [-6.75, -4.95, -3.15]          # breast feather rows (y of the valleys)
ROW_W, ROW_DEPTH = 2.0, 0.72          # feather width, how far each rounded tip hangs below its valleys


def fringe(y, x0, x1, phase, w=ROW_W, depth=ROW_DEPTH):
    """A row of rounded feather tips: valleys at y (x = phase + k*w), tips hanging `depth` below."""
    xs = np.arange(phase - 20 * w, x1 + w, w)
    xs = xs[xs > x0 - w]
    pts = []
    for a, b in zip(xs[:-1], xs[1:]):
        t = np.linspace(0, 1, 14)
        seg = np.c_[a + (b - a) * t, y + depth * np.sin(np.pi * t) ** 0.75]
        pts += [tuple(p) for p in (seg if not pts else seg[1:])]
    return LineString(pts)


def euphemia():
    """The owl facing us, perched (origin = top of the perch between her feet). Returns a dict:
    parts (polygons), leads (lines), zones (named polygons for role lookups), marks."""
    # ---------------- the head and body: ONE outline (no neck: an owl is a barrel with a face) ----------------
    right = [
        (0.0, -13.75), (1.3, -13.9), (2.75, -13.65), (3.75, -12.85), (4.35, -11.4), (4.55, -9.8),  # crown -> cheek
        (4.65, -8.3), (5.0, -6.6), (5.25, -4.7), (5.15, -2.7), (4.65, -1.05), (3.75, -0.2),          # shoulder -> flank
        (2.5, 0.05), (1.2, 0.16), (0.0, 0.18),                                                     # belly, on the perch
    ]
    body = smooth(right + mirror_pts(right[-2:0:-1]), n=14)

    # ear tufts: a long feather tuft on each side of the crown, rising and flaring out, slightly curved
    def tuft(sg):
        return blade([(sg * 2.0, -13.0), (sg * 2.35, -14.75), (sg * 2.85, -16.2), (sg * 3.3, -17.1)],
                     [1.7, 1.2, 0.62, 0.16], n=10).buffer(0.08).buffer(-0.08)

    tufts = [tuft(1), tuft(-1)]

    # feet: feathered, three plump toes each, coming out from under the belly over the front of the perch
    # (their talons are painted, see marks)
    def foot(cx):
        return smooth([(cx - 1.1, -0.2), (cx + 1.1, -0.2), (cx + 1.25, 0.7), (cx + 1.08, 1.5),
                       (cx + 0.72, 1.72), (cx + 0.36, 1.5), (cx, 1.7), (cx - 0.36, 1.5), (cx - 0.72, 1.72),
                       (cx - 1.08, 1.5), (cx - 1.25, 0.7)], n=8)

    feet = [foot(-1.25), foot(1.25)]

    parts = {"body": body, "tufts": unary_union(tufts), "feet": unary_union(feet)}
    sil = unary_union(list(parts.values())).buffer(0)

    # ---------------- the face ----------------
    # facial disc: from the brow (its top edge, a soft V between the eyes) round each eye to the head's
    # outline, and below in two round lobes meeting under the beak. The sides are the head's own outline.
    top_r = [(0.0, -11.95), (0.85, -12.5), (1.95, -12.72), (3.05, -12.45), (3.85, -11.75), (4.7, -10.9)]
    low_r = [(4.7, -9.9), (3.95, -8.75), (2.95, -8.15), (1.85, -7.98), (0.85, -8.15), (0.0, -8.6)]
    brow = curve(mirror_pts(top_r[::-1]) + top_r[1:], n=10)
    chin = curve(mirror_pts(low_r) + low_r[::-1][1:], n=10)
    disc = clean(Polygon(list(brow.coords) + list(chin.coords)[::-1]).buffer(0).intersection(body))
    irises = [Point(EYE_X, EYE_Y).buffer(IRIS_R, 64), Point(-EYE_X, EYE_Y).buffer(IRIS_R, 64)]

    # the beak: a small hooked shield between the eyes (painted solid: too small to be glass)
    beak = smooth([(0.0, -10.55), (0.4, -10.4), (0.5, -9.8), (0.33, -9.15), (0.0, -8.7),
                   (-0.33, -9.15), (-0.5, -9.8), (-0.4, -10.4)], n=8)

    # ---------------- the body ----------------
    # wings folded down both sides: inner edge from under the disc to the wing tips at the bottom
    wing_in_r = [(3.45, -8.4), (3.2, -6.6), (3.05, -4.6), (2.95, -2.6), (2.7, -0.9), (2.15, 0.4), (1.5, 1.05)]
    wz = Polygon(list(catmull(wing_in_r, n=10)) + [(7, 1.2), (7, -9.6)]).buffer(0)
    wing_r = clean(wz.intersection(body).difference(disc))
    wing_l = clean(affinity.scale(wing_r, -1, 1, origin=(0, 0)))
    wing_in = [curve(wing_in_r, n=10), curve(mirror_pts(wing_in_r), n=10)]
    # across each wing: coverts | secondaries | primaries, the leads sloping down to the outside
    cuts_r = [curve([(2.6, -4.55), (3.4, -4.6), (4.3, -4.35), (5.4, -3.85)], n=8),
              curve([(2.4, -1.7), (3.2, -1.85), (4.0, -1.6), (4.9, -1.1)], n=8)]
    wing_cuts = []
    for c in cuts_r:
        wing_cuts.append(c.intersection(wing_r.buffer(0.03)))
        wing_cuts.append(affinity.scale(c, -1, 1, origin=(0, 0)).intersection(wing_l.buffer(0.03)))

    # the breast between the wings: a white throat bib, then rows of rounded feathers, staggered row to row
    chest = clean(body.difference(unary_union([wing_r, wing_l, disc])))
    rows = [fringe(y, -4, 4, 0.0 if i % 2 else ROW_W / 2) for i, y in enumerate(ROWS)]
    row_leads = [r.intersection(chest.buffer(0.02)) for r in rows]
    # each band splits into single feathers: a short lead from each valley up to the row above
    splits = []
    for i in range(1, len(ROWS)):
        ph = 0.0 if i % 2 else ROW_W / 2
        for x in np.arange(ph - 4 * ROW_W, 4.0, ROW_W):
            v = LineString([(x, ROWS[i] + 0.01), (x, ROWS[i - 1] - 0.3)])
            above = v.intersection(rows[i - 1])
            if above.is_empty:
                continue
            ytop = max(pt.y for pt in getattr(above, "geoms", [above]))
            seg = LineString([(x, ROWS[i]), (x, ytop)])
            if not chest.buffer(-0.75).intersects(seg):        # too near a wing: merge with the neighbour
                continue
            splits.append(seg)
    bib = clean(chest.intersection(Polygon(list(rows[0].coords) + [(5, -12), (-5, -12)]).buffer(0)))

    leads = ([brow.intersection(body.buffer(-0.02)), chin.intersection(body.buffer(-0.02)),
              irises[0].exterior, irises[1].exterior]
             + [w.intersection(body.buffer(-0.02)).difference(disc.buffer(-0.02)) for w in wing_in]
             + wing_cuts + row_leads + splits
             + [t.exterior.difference(body.buffer(-0.02)) for t in tufts]
             + [f.exterior.difference(body.buffer(-0.02)) for f in feet]
             + [body.exterior.intersection(f.buffer(0.04)) for f in feet])     # the belly's edge over the toes

    zones = {"disc": disc, "irises": irises, "beak": beak, "tufts": unary_union(tufts),
             "wings": [wing_l, wing_r], "chest": chest, "bib": bib, "feet": unary_union(feet).difference(body),
             "body": body, "head": Polygon(list(brow.coords) + [(5, -18), (-5, -18)]).buffer(0)}

    # claws: three dark hooked talons per foot, curling down over the front of the perch (painted solid)
    claws = []
    for cx in (-1.25, 1.25):
        for k in (-1, 0, 1):
            x0 = cx + k * 0.68
            claws.append(blade([(x0 + 0.02 * k, 1.45), (x0 + 0.08 * k, 1.95), (x0 + 0.12 * k - 0.04, 2.4),
                                (x0 + 0.12 * k - 0.34, 2.68)], [0.56, 0.5, 0.34, 0.08], n=8))

    marks = {
        "eyes": [((EYE_X, EYE_Y), IRIS_R), ((-EYE_X, EYE_Y), IRIS_R)],
        "beak": beak,
        "claws": claws,
        "head_c": HEAD_C,
        "wing_cut": (0.0, -3.0),                   # points (so place() moves them with her)
        "belly": (0.0, ROWS[-1] + ROW_DEPTH),
    }
    return {"parts": parts, "leads": leads, "zones": zones, "marks": marks, "sil": sil}


def place(g, s=1.0, dx=0.0, dy=0.0):
    """Scale by s about her origin, then translate. Works on shapely geometry and on lists / dicts /
    (centre, radius) pairs / points of it."""
    if g is None:
        return None
    if isinstance(g, dict):
        return {k: place(v, s, dx, dy) for k, v in g.items()}
    if isinstance(g, list):
        return [place(v, s, dx, dy) for v in g]
    if hasattr(g, "geom_type"):
        return affinity.affine_transform(g, [s, 0, 0, s, dx, dy])
    if isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], tuple):
        return ((g[0][0] * s + dx, g[0][1] * s + dy), g[1] * s)
    if isinstance(g, tuple) and len(g) == 2:
        return (g[0] * s + dx, g[1] * s + dy)
    return g


# ---------------------------------------------------------------------------------------------
# her roles and painted textures (shared by both coins)
# ---------------------------------------------------------------------------------------------
def owl_role(P):
    """role_of for her panes; P is the placed figure (design units). Returns None for points not on her."""
    z = P["zones"]

    def role(pt):
        if any(i.buffer(0.02).contains(pt) for i in z["irises"]):
            return "owl_iris"
        if z["disc"].buffer(0.02).contains(pt):
            return "owl_face"
        if z["head"].contains(pt) and z["body"].buffer(0.6).contains(pt):
            return "owl_crown"
        if z["tufts"].buffer(0.02).contains(pt) and not z["body"].contains(pt):
            return "owl_crown"
        if z["feet"].buffer(0.02).contains(pt):
            return "owl_foot"
        if any(w.buffer(0.02).contains(pt) for w in z["wings"]):
            return "owl_wing"
        if z["bib"].buffer(0.02).contains(pt):
            return "owl_bib"
        if z["body"].buffer(0.02).contains(pt):
            return "owl_breast"
        return None
    return role


def _strokes_along(reg, base_dir, pitch, seg, gap, stagger=0.5):
    """Broken strokes in rows along base_dir (unit vector), rows `pitch` apart (mm)."""
    if reg.is_empty:
        return []
    d = np.asarray(base_dir, float)
    d /= np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1]) / 2 + 1
    out = []
    for j, k in enumerate(np.arange(-R, R, pitch)):
        s = -R - (seg + gap) * (stagger if j % 2 else 0.0)
        while s < R:
            p0 = c + nrm * k + d * s
            out += flat(LineString([p0, p0 + d * seg]).intersection(reg))
            s += seg + gap
    return out


def owl_textures(P):
    """The painted detail of her panes (mm). P is the placed figure (design units)."""
    z, m = P["zones"], P["marks"]

    def face(pane, ctx):
        """Facial disc: fine feathers radiating from each eye (each eye's fan on its own side of the
        face); the hooked beak painted solid between them."""
        reg = pane.buffer(-0.1)
        beak = ctx.T(m["beak"])
        reg = reg.difference(beak.buffer(0.22))
        hx = ctx.Tp([m["head_c"]])[0][0]
        out = []
        for (c, r) in m["eyes"]:
            cm = ctx.Tp([c])[0]
            rm = r * ctx.k
            sg = np.sign(cm[0] - hx)
            side = Polygon([(hx, -50), (hx + sg * 50, -50), (hx + sg * 50, 80), (hx, 80)]).buffer(0)
            sreg = reg.intersection(side.buffer(-0.12))
            for a_ in np.arange(0, 360, 13):
                v = np.array([np.cos(np.radians(a_)), np.sin(np.radians(a_))])
                out += flat(LineString([cm + v * (rm + 0.3), cm + v * (rm + 3.2)]).intersection(sreg))
        out = [ln for ln in out if ln.length > 0.18]
        return out + solid(beak)

    def iris(pane, ctx):
        """The eye: a big black pupil with a catchlight, and a ring of fine iris lines."""
        c = np.array(pane.centroid.coords[0])
        rp = PUPIL_R * ctx.k
        ri = IRIS_R * ctx.k
        glint = Point(*(c + np.array([-0.42, -0.42]) * rp)).buffer(0.2 * max(rp / 0.5, 0.8), 24)
        pupil = Point(*c).buffer(rp, 48).difference(glint)
        out = solid(pupil)
        reg = pane.buffer(-0.08).difference(Point(*c).buffer(rp + 0.14))
        for a in np.arange(0, 360, 15):
            v = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([c + v * (rp + 0.16), c + v * ri]).intersection(reg))
        return out

    def crown(pane, ctx):
        """Forehead and ear tufts: dark streaked feathers running up into the tufts."""
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        hc = ctx.Tp([m["head_c"]])[0]
        out = []
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(abs(x0 * 1000)) % 999)
        for j, y in enumerate(np.arange(y0 + 0.2, y1, 0.34)):
            for x in np.arange(x0 - 0.3 + (0.25 if j % 2 else 0), x1 + 0.3, 0.5):
                p = np.array([x, y]) + rng.uniform(-0.05, 0.05, 2)
                dirx = np.clip((p[0] - hc[0]) / 6.0, -0.7, 0.7)       # streaks lean out toward the tufts
                v = np.array([dirx, -1.0]); v /= np.linalg.norm(v)
                out += flat(LineString([p, p + v * 0.32]).intersection(reg))
        return out

    def breast(pane, ctx):
        """A breast feather: fine cross bars and a dark shaft streak down its middle."""
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = pane.bounds
        cx = pane.centroid.x
        # the streak: a slim teardrop from the top of the feather two-thirds of the way down (the upper
        # breast is streaked; the lower belly, below the last row of feather tips, is only barred)
        h = y1 - y0
        top, bot = y0 + 0.05, y0 + h * 0.78
        streak = Polygon(np.c_[np.r_[cx + 0.12 * np.sin(np.linspace(0, np.pi, 12)) ** 0.5,
                                     cx - 0.12 * np.sin(np.linspace(np.pi, 0, 12)) ** 0.5],
                               np.r_[np.linspace(top, bot, 12), np.linspace(bot, top, 12)]]).buffer(0)
        streak = streak.intersection(pane.buffer(-0.15))
        lowest = pane.centroid.y > ctx.Tp([m["belly"]])[0][1]
        narrow = (x1 - x0) < 1.0                    # a half feather tucked under the wing: bars only
        out = solid(streak) if (not lowest and not narrow and not streak.is_empty and streak.area > 0.02) else []
        bars = reg.difference(streak.buffer(0.13))
        for y in np.arange(y0 + 0.45, y1, 0.4):
            xs = np.linspace(x0 - 0.2, x1 + 0.2, 20)
            out += flat(LineString(np.c_[xs, y + 0.06 * ((xs - cx) / 1.0) ** 2]).intersection(bars))
        return [l for l in out if l.length > 0.12]

    def wing(pane, ctx):
        """Folded wing: covert feathers as small scallops up top, long barred flight feathers below."""
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = pane.bounds
        out = []
        if pane.centroid.y < ctx.Tp([m["wing_cut"]])[0][1]:
            th = np.linspace(0, np.pi, 10)
            pit = 0.52
            for row, y in enumerate(np.arange(y0 - 0.2, y1 + 0.3, pit * 0.72)):
                for x in np.arange(x0 - 0.5 + (pit / 2 if row % 2 else 0), x1 + 0.5, pit):
                    out += flat(LineString(np.c_[x + pit / 2 * np.cos(th), y + pit / 2 * np.sin(th)]).intersection(reg))
        else:
            # flight feathers: lines along the feathers, broken by pale bars
            hx = ctx.Tp([m["head_c"]])[0][0]
            sgn = np.sign(pane.centroid.x - hx)
            bars = unary_union([LineString([(x0 - 1, y), (x1 + 1, y)]).buffer(0.17)
                                for y in np.arange(y0 + 0.55, y1, 0.85)])
            out += _strokes_along(reg.difference(bars), (-0.18 * sgn, 1.0), 0.33, 9.0, 0.1)
        return [l for l in out if l.length > 0.12]

    def foot(pane, ctx):
        """Feathered toes: two short lines part the three toes."""
        reg = pane.buffer(-0.08)
        x0, y0, x1, y1 = pane.bounds
        cx = (x0 + x1) / 2
        w = x1 - x0
        out = []
        for f in (-1, 1):
            x = cx + f * w * 0.18
            out += flat(LineString([(x, y1 - 0.05), (x + f * 0.03, y1 - (y1 - y0) * 0.5)]).intersection(reg))
        return out

    return {"owl_face": face, "owl_iris": iris, "owl_crown": crown, "owl_breast": breast, "owl_wing": wing,
            "owl_foot": foot, "owl_bib": lambda pane, ctx: []}


def glory_rings(halo_c, halo_r):
    """Texture for inside her halo: rings of light round her head instead of the style's rays (rays
    fanning out between the ear tufts read as a spiky crown). halo_c, halo_r in design units."""
    def tex(pane, ctx):
        reg = pane.buffer(-0.1)
        c = Point(*ctx.Tp([halo_c])[0])
        out = []
        for r in np.arange(0.6, halo_r * ctx.k, 0.42):
            out += flat(c.buffer(r, 128).exterior.intersection(reg))
        return [l for l in out if l.length > 0.15]
    return tex


def claw_lines(P, pane, ctx):
    """Her talons, painted solid wherever they lie on this pane (the perch under her feet)."""
    out = []
    for cl in P["marks"]["claws"]:
        cm = ctx.T(cl)
        if pane.buffer(0.3).intersects(cm):
            out += solid(cm.intersection(pane.buffer(0.2)))
    return out
