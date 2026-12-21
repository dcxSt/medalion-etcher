"""Gabriel the Hummingbird - the shared bird (and his lilies) for both sides of the coin.

Both coins draw the same ruby-throated hummingbird from here, so he is the same character on each side: ONE
outline for a round head and a plump body hanging below it at a hover's slant; a big dark eye in a clear ring
on the green head; the long needle beak (it etches solid: its outline plus nested lines inside it); the ruby
gorget, a bold pane with flared corners at the sides of the neck and a four-pointed glint of iridescence; a white
collar, a buff dotted belly and a green back; two narrow scimitar wings raised high over his back mid-beat, each
split into a green covert pane and long flight-feather panes; the blur of the beat painted as arcs about his
shoulder (on the near wing only toward the tip, which moves fastest; all over the far wing); a short forked
"fishtail" tail with dark vanes, parted down the middle; and a tiny dark foot tucked up under the belly.

hummingbird() returns him in a canonical frame (mm, facing right, the centre of his head at the origin, y down;
the wing angles are parameters, so each side can show a different moment of the beat); place() moves every piece
of him through a Pose (mirror to face left, turn, scale, move); bird_role() names each piece of glass and
bird_textures() paints it. trumpet() draws a lily's trumpet (or a bud) in profile, leaf_blade() a narrow leaf.

Also here: smooth/curve/blade outlines, solid() (fill a shape with nested lines), snap() (snap to a grid and
drop the grid again: SKILL.md, GEOS errors), tidy() (fold scenery slivers into their neighbours, as on the
cat's and the leopard's coins), hatch(), dots(), rings_about(), rays_about().
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------- helpers
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def curve(pts, n=16):
    return LineString(catmull(pts, n=n))


def blade(cl, widths, n=14):
    """Tapered blade along a smooth centreline; widths interpolated along it (0 = a point)."""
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


def snap(g):
    """Snap to a 0.002 mm grid (keeps GEOS happy with touching curves), then drop the fixed precision model again
    so the builder's lead buffering does not inherit it (SKILL.md, GEOS errors)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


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


def dots(reg, pitch, r, phase=0.4):
    if reg is None or reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    out = []
    for j, y in enumerate(np.arange(y0 + pitch * phase, y1, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0) + pitch * 0.3, x1, pitch):
            if reg.contains(Point(x, y).buffer(r)):
                out.append(LineString(Point(x, y).buffer(r, 8).exterior.coords))
    return out


def rings_about(reg, centre, pitch, minlen=0.2):
    if reg is None or reg.is_empty:
        return []
    c = Point(*centre)
    dmax = max(np.hypot(x - centre[0], y - centre[1]) for g in polys(reg) for x, y in g.exterior.coords)
    dmin = c.distance(reg)
    out = []
    for r in np.arange(np.ceil(dmin / pitch) * pitch, dmax, pitch):
        out += flat(c.buffer(r, 256).exterior.intersection(reg))
    return [l for l in out if l.length > minlen]


def rays_about(reg, centre, step_deg, minlen=0.2):
    if reg is None or reg.is_empty:
        return []
    c = np.asarray(centre, float)
    out = []
    for a in np.radians(np.arange(0, 360, step_deg)):
        out += flat(LineString([c, c + 45 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
    return [l for l in out if l.length > minlen]


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares the
    longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role is in
    `hard` keep their exact shape. (As on the cat's and the leopard's coins.)"""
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


class Pose:
    """local frame -> coin mm: optional mirror (x -> -x), turn `angle` degrees (counter-clockwise as seen on the
    coin), scale s, then move the origin to `at`."""

    def __init__(self, at, angle=0.0, s=1.0, mirror=False):
        self.at = np.asarray(at, float)
        self.s, self.mirror, self.angle = s, mirror, angle
        a = np.radians(angle)
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        M = np.diag([-1.0, 1.0]) if mirror else np.eye(2)
        self.M = (R @ M) * s

    def p(self, pts):
        return np.atleast_2d(np.asarray(pts, float)) @ self.M.T + self.at

    def p1(self, pt):
        return tuple(self.p([pt])[0])

    def g(self, geom):
        M = self.M
        return affinity.affine_transform(geom, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], self.at[0], self.at[1]])


def _dir(deg):
    """Unit vector pointing `deg` degrees counter-clockwise from +x as seen on the coin (y down)."""
    a = np.radians(deg)
    return np.array([np.cos(a), -np.sin(a)])


# ---------------------------------------------------------------------------------------------- the bird
# Canonical frame: facing right, centre of the head at the origin, y down, mm.
# ONE outline for head and body: crown -> forehead -> (the beak sits here) -> chin -> throat -> breast -> belly
# -> vent -> rump -> back -> shoulders -> nape. The body hangs below the head at a hover's slant.
BODY = [(-0.2, -1.85), (0.95, -1.5), (1.62, -0.8), (1.85, 0.02), (1.6, 0.85), (1.35, 1.75), (1.4, 2.8),
        (1.25, 3.95), (0.75, 5.1), (0.0, 6.05), (-0.95, 6.7), (-1.9, 6.95), (-2.85, 6.55), (-3.45, 5.4),
        (-3.55, 3.9), (-3.15, 2.4), (-2.45, 1.1), (-1.8, -0.1), (-1.3, -1.25)]
EYE = (0.5, -0.45)
EYE_R = 0.42
BEAK = ([(1.2, 0.05), (3.0, 0.14), (5.0, 0.32), (7.0, 0.58)], [0.8, 0.62, 0.44, 0.24])
# the ruby gorget: its upper edge from the gape back under the eye to the flared corner at the side of the neck,
# its lower edge from the corner round to the front of the breast
GORGET_TOP = [(2.1, 0.3), (1.0, 0.52), (-0.3, 0.68), (-1.6, 1.15)]
GORGET_BOT = [(-1.6, 1.15), (-0.85, 2.3), (0.3, 3.05), (1.8, 3.2)]
# the white collar under the gorget, then the pale buff flank and belly
COLLAR_BOT = [(-2.5, 2.7), (-1.2, 3.85), (0.3, 4.35), (1.7, 4.25)]
# back | front: the green of the back meets the pale underside
SIDE = [(-1.6, 1.15), (-2.2, 2.4), (-2.45, 3.9), (-2.35, 5.4), (-1.7, 7.2)]
SHOULDER = (-2.0, 1.0)              # the wings' root
TAIL_ROOT = (-2.0, 6.1)
TAIL_AXIS = 252.0                   # the tail hangs down and back
FOOT = [(0.1, 5.55), (0.55, 6.1), (1.1, 6.3)]


def wing_shape(root, deg, L, chord):
    """A narrow scimitar wing from `root` pointing `deg` (CCW on the coin), its leading edge on the side the bird
    faces. Returns (outline, local->coin function): u runs along the wing 0..1, v across it (0 at the leading
    edge, 1 at the trailing edge at the widest)."""
    d = _dir(deg)
    n = np.array([d[1], -d[0]])            # perpendicular, toward the back (the trailing edge)
    if n[0] > 0:                           # keep the trailing edge on the side away from the beak (bird faces +x)
        n = -n
    r = np.asarray(root, float)

    def F(u, v):
        return tuple(r + d * (u * L) + n * (v * chord))

    lead = [(0.0, -0.28), (0.22, -0.2), (0.5, -0.12), (0.76, -0.02), (0.92, 0.1), (1.0, 0.3)]
    trail = [(0.97, 0.55), (0.88, 0.82), (0.72, 1.0), (0.5, 1.06), (0.28, 0.98), (0.1, 0.8), (0.0, 0.55)]
    pts = [F(u, v) for u, v in lead + trail]
    return smooth(pts, n=10), F


def hummingbird(near_deg=103.0, far_deg=126.0, wing_len=9.0, chord=3.0):
    """Gabriel in the canonical frame (facing right, head centre at the origin, mm), his near and far wings raised
    at near_deg / far_deg (CCW from +x on the coin). Returns a dict: parts (shapes), leads, zones (for roles),
    marks (eye, head centre, beak tip, shoulder, tail axis, wing frames Fn / Ff)."""
    body = smooth(BODY, n=12)
    beak = blade(BEAK[0], BEAK[1], n=10)
    beak = unary_union([beak, Point(*BEAK[0][-1]).buffer(BEAK[1][-1] / 2, 12)]).buffer(0)

    near, Fn = wing_shape(SHOULDER, near_deg, wing_len, chord)
    far, Ff = wing_shape((SHOULDER[0] - 0.45, SHOULDER[1] + 0.3), far_deg, wing_len * 0.95, chord * 0.92)
    far_vis = far.difference(near).difference(body)

    # the forked tail: a short fan that splits at the end into two pointed prongs (a fishtail), parted down
    # the middle by a lead from the root to the notch
    tr = np.asarray(TAIL_ROOT)
    td = _dir(TAIL_AXIS)
    tn = np.array([td[1], -td[0]])

    def TF(u, v):
        return tuple(tr + td * u + tn * v)

    tail_pts = [TF(-0.6, -0.85), TF(1.2, -0.95), TF(2.6, -1.2), TF(3.7, -1.55), TF(4.15, -1.62), TF(3.55, -0.85),
                TF(2.85, 0.0), TF(3.55, 0.85), TF(4.15, 1.62), TF(3.7, 1.55), TF(2.6, 1.2), TF(1.2, 0.95),
                TF(-0.6, 0.85)]
    tail = Polygon(catmull(tail_pts, closed=True, n=6)).buffer(0.12).buffer(-0.12)
    notch = TF(2.85, 0.0)
    foot = blade(FOOT, [0.38, 0.36, 0.28], n=6)

    parts = {"body": body, "beak": beak, "near": near, "far": far, "tail": tail, "foot": foot}
    sil = unary_union(list(parts.values())).buffer(0)

    # ---- leads
    inside = body.buffer(0.02)
    leads = [body.exterior]                                                  # the body in front of tail and far wing
    leads += [far.exterior.difference(near.buffer(-0.02)).difference(body.buffer(-0.02))]
    leads += [tail.exterior.difference(body.buffer(-0.02))]
    leads += [LineString([TF(0.0, 0.0), TF(1.5, 0.02), (notch[0] + td[0] * 0.3, notch[1] + td[1] * 0.3)])
              .intersection(tail.difference(body.buffer(-0.02)))]       # the parting between the two prongs
    # the needle beak etches solid: its outline and nested lines inside it
    leads += [beak.exterior.difference(body.buffer(-0.02))]
    g = beak.difference(body).buffer(-0.13)
    while not g.is_empty:
        leads += [g.boundary]
        g = g.buffer(-0.13)
    front = body.difference(Polygon(list(catmull(SIDE, n=8)) + [(-30, SIDE[-1][1]), (-30, -30), (SIDE[0][0], -30)])
                            .buffer(0)).buffer(0.02)
    leads += [curve(GORGET_TOP, n=8).intersection(inside), curve(GORGET_BOT, n=8).intersection(inside),
              curve(COLLAR_BOT, n=8).intersection(front), curve(SIDE, n=8).intersection(inside)]
    leads = [l.difference(near.buffer(-0.02)) for l in leads] + [near.exterior]   # the near wing is in front

    # wing feathers: a covert line across the root, then long flight-feather panes that start on it
    def covert_line(F):
        return [F(0.3, -0.6), F(0.27, 0.3), F(0.2, 0.75), F(0.12, 1.3)]

    def covert_zone(F, shape):
        return shape.intersection(Polygon(list(catmull(covert_line(F), n=8)) + [F(-0.6, 1.3), F(-0.6, -0.6)]).buffer(0))

    def wing_leads(F, shape, skip=None):
        flight = shape.difference(covert_zone(F, shape).buffer(0.01))
        out = [LineString(catmull(covert_line(F), n=8)).intersection(shape.buffer(0.02)),
               LineString(catmull([F(0.2, 0.36), F(0.55, 0.36), F(0.82, 0.42), F(1.05, 0.66)], n=8))
               .intersection(flight.buffer(0.02)),
               LineString(catmull([F(0.15, 0.74), F(0.45, 0.78), F(0.66, 0.92), F(0.76, 1.25)], n=8))
               .intersection(flight.buffer(0.02))]
        if skip is not None:
            out = [g.difference(skip) for g in out]
        return out

    leads += wing_leads(Fn, near)
    leads += wing_leads(Ff, far, skip=unary_union([near, body]).buffer(-0.02))

    # ---- zones (canonical frame) for roles
    big = 30

    def side_of(pts, close):
        """Polygon bounded by the smooth curve through pts and then the corner points `close`."""
        return Polygon(list(catmull(pts, n=8)) + close).buffer(0)

    gt, gb, cb, sd = GORGET_TOP, GORGET_BOT, COLLAR_BOT, SIDE
    top_poly = side_of(gt, [(-big, gt[-1][1]), (-big, -big), (big, -big), (big, gt[0][1])])
    gorget = Polygon(list(catmull(gt, n=8)) + list(catmull(gb, n=8))[1:] + [(big, gb[-1][1]), (big, gt[0][1])]).buffer(0)
    collar = side_of(cb, [(big, cb[-1][1]), (big, -big), (-big, -big), (-big, cb[0][1])])
    back = side_of(sd, [(-big, sd[-1][1]), (-big, -big), (sd[0][0], -big)])
    zones = {"body": body, "beak": beak, "near": near, "far": far_vis, "tail": tail, "foot": foot,
             "head": body.intersection(top_poly), "gorget": body.intersection(gorget),
             "collar": body.intersection(collar), "back": body.intersection(back),
             "near_cov": covert_zone(Fn, near), "far_cov": covert_zone(Ff, far)}
    marks = {"eye": EYE, "head_c": (0.0, 0.0), "beak_tip": BEAK[0][-1],
             "tail_root": TF(0.0, 0.0), "tail_tip": TF(4.0, 0.0),
             "near_tip": Fn(1.0, 0.3), "far_tip": Ff(1.0, 0.3), "shoulder": SHOULDER,
             "Fn": Fn, "Ff": Ff}
    return {"parts": parts, "leads": leads, "zones": zones, "marks": marks, "sil": sil}


def place(B, P):
    """Every piece of the bird through Pose P (coin mm)."""
    out = {"parts": {k: P.g(v) for k, v in B["parts"].items()},
           "leads": [P.g(l) for l in B["leads"] if not l.is_empty],
           "zones": {k: P.g(v) for k, v in B["zones"].items()},
           "sil": P.g(B["sil"]), "P": P}
    m = B["marks"]
    out["marks"] = {k: (P.p1(v) if isinstance(v, tuple) else v) for k, v in m.items()}
    out["marks"]["Fn"] = lambda u, v: P.p1(m["Fn"](u, v))
    out["marks"]["Ff"] = lambda u, v: P.p1(m["Ff"](u, v))
    out["eye"] = (P.p1(EYE), EYE_R * P.s)
    return out


def bird_role(G, pt):
    Z = G["zones"]
    for key, role in (("foot", "hb_foot"), ("beak", "hb_foot")):
        if Z[key].buffer(0.02).contains(pt):
            return role
    if Z["near"].buffer(0.02).contains(pt):
        return "hb_cov" if Z["near_cov"].buffer(0.02).contains(pt) else "hb_wing"
    if Z["far"].buffer(0.02).contains(pt):
        return "hb_cov" if Z["far_cov"].buffer(0.02).contains(pt) else "hb_wing_far"
    if Z["tail"].buffer(0.02).contains(pt) and not Z["body"].buffer(-0.05).contains(pt):
        return "hb_tail"
    if Z["gorget"].buffer(0.02).contains(pt):
        return "hb_gorget"
    if Z["head"].buffer(0.02).contains(pt):
        return "hb_head"
    if Z["back"].buffer(0.02).contains(pt):
        return "hb_green"
    if Z["collar"].buffer(0.02).contains(pt):
        return "hb_white"
    return "hb_buff"


# ---------------------------------------------------------------------------------------------- lilies
# a lily trumpet in profile (local frame: the flower's base at the origin, pointing along +x, mm at s = 1): a
# narrow tube flaring to three recurved petal tips (upper, centre, lower)
TRUMPET = [(0.0, -0.34), (1.3, -0.44), (2.4, -0.72), (3.2, -1.18), (3.72, -1.78), (3.98, -2.38), (4.42, -1.9),
           (4.62, -1.2), (5.1, -0.58), (5.4, 0.0), (5.1, 0.58), (4.62, 1.2), (4.42, 1.9), (3.98, 2.38),
           (3.72, 1.78), (3.2, 1.18), (2.4, 0.72), (1.3, 0.44), (0.0, 0.34)]
TRUMPET_LEADS = [[(2.1, 0.0), (3.5, -0.48), (4.62, -1.2)], [(2.1, 0.0), (3.5, 0.48), (4.62, 1.2)]]
BUD = [(0.0, -0.36), (1.2, -0.46), (2.3, -0.66), (3.2, -0.72), (3.85, -0.5), (4.3, 0.0), (3.85, 0.5),
       (3.2, 0.72), (2.3, 0.66), (1.2, 0.46), (0.0, 0.36)]


def trumpet(base, ang_deg, s=1.0, bud=False):
    """A lily trumpet (or a closed bud) whose base sits at `base` (coin mm), pointing ang_deg (CCW on the coin).
    Returns dict: poly, leads (the two edges of the front petal, meeting in the throat), P (its Pose)."""
    P = Pose(base, angle=ang_deg, s=s)
    if bud:
        return {"poly": P.g(smooth(BUD, n=6)), "leads": [], "P": P}
    poly = P.g(Polygon(catmull(TRUMPET, closed=True, n=4)).buffer(0.08).buffer(-0.08))
    lds = [P.g(LineString(catmull(l, n=8))).intersection(poly.buffer(0.05)) for l in TRUMPET_LEADS]
    return {"poly": poly, "leads": lds, "P": P}


def leaf_blade(base, ang_deg, L, w, bend=0.0):
    """A long narrow leaf from base, pointing ang_deg (CCW on the coin), bending by `bend` deg along its length."""
    b = np.asarray(base, float)
    c = [b]
    for t in np.linspace(0, 1, 12)[1:]:
        c.append(c[-1] + (L / 11) * _dir(ang_deg + bend * t))
    c = np.array(c)
    tg = np.gradient(c, axis=0)
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nr = np.c_[-tg[:, 1], tg[:, 0]]
    ts = np.linspace(0, 1, len(c))
    wid = w * np.sin(np.pi * np.clip(0.12 + 0.88 * ts, 0, 1)) ** 0.7
    wid[-1] = 0.0
    return Polygon(np.vstack([c + nr * wid[:, None] / 2, (c - nr * wid[:, None] / 2)[::-1]])).buffer(0), LineString(c)


# ---------------------------------------------------------------------------------------------- his glass
def sparkle(c, r, k=0.3):
    """A four-pointed glint (mm): the iridescence catching the light."""
    pts = []
    for i in range(8):
        a = np.radians(-90 + i * 45)
        rr = r if i % 2 == 0 else r * k
        pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
    return Polygon(pts)


def bird_textures(G):
    """Painted glass for his panes (mm): green head (clear round the eye) and back, the ruby gorget with its glint,
    white collar, buff belly, clear near wing blurred toward the tip, the far wing blurred all over, a dark tail."""
    M = G["marks"]

    def head(pane, ctx):
        eye_c, eye_r = G["eye"]
        return hatch(pane.buffer(-0.1).difference(Point(*eye_c).buffer(eye_r + 0.2)), 0.36, 45)

    def gorget(pane, ctx):
        reg = pane.buffer(-0.08)
        core = pane.buffer(-0.6)
        out = []
        if not core.is_empty:
            c = core.centroid
            g = sparkle((c.x, c.y), 0.48)
            if reg.buffer(-0.05).contains(g):
                out.append(LineString(g.exterior.coords))
                reg = reg.difference(g.buffer(0.14))
        return out + hatch(reg, 0.27, 90)

    def beat(pane, pitch, inset, r_min=0.0):
        """Arcs about his shoulder: the path the feathers sweep through, the blur of the beat (only beyond r_min,
        as the tips move fastest)."""
        reg = pane.buffer(-inset)
        if r_min:
            reg = reg.difference(Point(*M["shoulder"]).buffer(r_min, 128))
        return rings_about(reg, M["shoulder"], pitch, minlen=0.4)

    def wing(pane, ctx):
        sh = np.array(M["shoulder"])
        L = np.hypot(*(np.array(M["Fn"](1.0, 0.3)) - sh))
        return beat(pane, 0.5, 0.2, r_min=0.55 * L)

    def far_wing(pane, ctx):
        return beat(pane, 0.34, 0.1)

    def tail(pane, ctx):
        """The dark forked tail: close vanes along its length."""
        a = np.degrees(np.arctan2(*(np.array(M["tail_tip"]) - np.array(M["tail_root"]))[::-1]))
        return hatch(pane.buffer(-0.08), 0.24, a)

    return {
        "hb_foot": lambda p, c: solid(p),
        "hb_head": head,
        "hb_green": lambda p, c: hatch(p.buffer(-0.1), 0.36, 45),
        "hb_gorget": gorget,
        "hb_white": lambda p, c: [],
        "hb_buff": lambda p, c: dots(p.buffer(-0.15), 0.55, 0.07),
        "hb_cov": lambda p, c: hatch(p.buffer(-0.1), 0.36, 45),
        "hb_wing": wing,
        "hb_wing_far": far_wing,
        "hb_tail": tail,
    }

