"""Frater Lupo the wolf - the shared figure for lupo-wolf (front) and lupo-wolf-sheepskin (reverse).

One grey wolf, drawn once: long muzzle, upright pointed ears, a ruff at the cheeks and throat,
deep chest and tucked-up belly, lean long legs, a low bushy tail with a dark tip; a dark saddle,
grey sides and a pale belly. The head is built along its own axis (so each coin can tilt it) and
joined to the torso in ONE continuous outline; legs are organic outlines ending in compact paws;
ears and tail are separate blades.

Coordinates are design units (about mm on the medallion), facing RIGHT, y down. `transform` places
the finished figure and can mirror it (the reverse faces left). Also here: the shared fur textures
(`wolf_textures`) and `tidy`, which folds sliver pieces of scenery into their neighbours.
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, curve, polys


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def limb(joints, widths, n=12):
    """A tapered limb along a smooth centreline; widths given at each joint."""
    c = catmull(joints, n=n)
    m = len(c)
    idx = np.linspace(0, len(joints) - 1, m)
    w = np.interp(idx, np.arange(len(joints)), widths)
    k = np.ones(5) / 5
    w = np.convolve(np.r_[[w[0]] * 2, w, [w[-1]] * 2], k, mode="valid")
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    left, right = c + nrm * w[:, None] / 2, c - nrm * w[:, None] / 2
    return Polygon(np.vstack([left, right[::-1]])).buffer(0)


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-0.03)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return out


class HeadFrame:
    """Points on the head: s along the head (back of skull -> nose), h above its axis (toward the crown)."""

    def __init__(self, base, tilt_deg, scale=1.0):
        a = np.radians(tilt_deg)
        self.base = np.asarray(base, float)
        self.u = np.array([np.cos(a), -np.sin(a)])
        self.n = np.array([-np.sin(a), -np.cos(a)])
        self.k = scale

    def __call__(self, s, h):
        return tuple(self.base + self.k * (self.u * s + self.n * h))

    def pts(self, sh):
        return [self(s, h) for s, h in sh]


# ---- the head, in head-frame units ------------------------------------------------------------
# top line: nape -> occiput -> crown -> forehead -> stop -> long straight bridge -> nose
HEAD_TOP = [(-0.9, 0.2), (0.1, 1.0), (1.4, 1.45), (2.75, 1.32), (3.75, 0.72), (4.9, 0.5), (6.0, 0.36),
            (6.52, 0.16)]
# under line: nose -> upper lip -> chin -> a deep jaw -> the cheek ruff flaring back under the ear
HEAD_UNDER = [(6.6, -0.32), (6.3, -0.78), (5.45, -0.95), (5.35, -1.3), (4.35, -1.75), (3.3, -2.15),
              (2.3, -2.6), (1.55, -3.05), (1.05, -3.1)]
EAR_NEAR = [(-0.05, 0.9), (0.05, 1.95), (0.42, 2.95), (0.68, 3.1), (1.15, 2.35), (1.85, 1.35)]
EAR_FAR = [(1.3, 1.33), (1.55, 2.2), (2.0, 2.85), (2.25, 2.9), (2.65, 2.0), (2.95, 1.2)]
EYE = (3.05, 0.36)
NOSE = (6.4, -0.1)
# the back of the head: from the nape, behind the cheek, to the cheek ruff ("(" shape)
FACE_LINE = [(-0.8, 0.7), (-0.25, -0.6), (0.3, -1.7), (0.9, -2.6), (1.45, -3.4)]
MOUTH = [(6.25, -0.78), (5.4, -0.85), (4.5, -0.86), (4.05, -0.68)]
# the pale muzzle and cheek; above and behind it the crown is grey fur
MASK = [(7.4, 0.4), (5.0, 0.15), (3.7, -0.05), (3.0, -0.25), (2.2, -0.9), (1.4, -1.9), (0.6, -3.6), (8, -4)]

# ---- the torso (facing right), shared by both coins ------------------------------------------
TORSO_FRONT = [(24.5, 19.5), (24.4, 19.98), (24.72, 20.45), (24.5, 20.95), (24.62, 21.5),
               (24.0, 22.35), (22.9, 23.05), (21.3, 23.4)]               # throat ruff (tufted) -> chest -> brisket
TORSO_BELLY = [(19.0, 23.3), (16.4, 22.6), (14.4, 22.2)]                 # the belly tucks up
TORSO_REAR = [(11.8, 22.0), (9.9, 21.9), (9.1, 20.6)]                    # haunch -> buttock
TORSO_BACK = [(9.4, 18.6), (11.2, 17.7), (14.0, 17.75), (17.0, 17.6), (19.2, 17.15), (21.4, 16.55)]


def paw(x, y, length=1.6, ang=0.0):
    """A compact, rounded paw seen from the side: heel at (x, y) on the ground line, toes toward +x."""
    L = length
    g = smooth([(0.05, 0.0), (-0.05, -0.4), (0.2, -0.78), (0.65, -0.9), (L - 0.45, -0.72), (L - 0.05, -0.38),
                (L, -0.05), (L - 0.3, 0.02)], n=8)
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, y)


def toe_line(x, y, length=1.6, ang=0.0):
    """A short painted line between the toes, at the front of a paw."""
    L = length
    g = LineString([(L - 0.42, -0.05), (L - 0.5, -0.42)])
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, y)


def wolf(pose):
    """Build the wolf in a pose (facing right). pose keys:
         head=(base_xy, tilt_deg[, scale])   back of the skull and tilt (deg, + = nose up)
         legs={name: {"outline": pts} or {"joints": pts, "widths": ws}, optional "paw": (x, y, len, ang)}
              for fore_near, fore_far, hind_near, hind_far
         tail=pts, tail_tip=pts of the dark-tip cut, tail_tip_close=pts closing the tip region
         saddle_line, shoulder_line, thigh_line, hock_line, belly_line (optional): LineStrings of the
              markings; they are clipped so they always end on the outline or on another marking
         eyes_closed: bool
    Returns shapes (design units), leads, eyes, details and role(pt) -> one of
    w_head, w_ruff, w_saddle, w_flank, w_belly, w_haunch, w_leg, w_leg_far, w_tail, w_tail_tip, w_ear,
    w_ear_far."""
    H = HeadFrame(*pose["head"])
    top = H.pts(HEAD_TOP)
    under = H.pts(HEAD_UNDER)
    outline = (under + TORSO_FRONT + TORSO_BELLY + TORSO_REAR + TORSO_BACK + top[:-1])
    body = smooth(outline, n=14)

    ear_near = smooth(H.pts(EAR_NEAR), n=8)
    ear_far = smooth(H.pts(EAR_FAR), n=8).difference(ear_near)

    legs = {}
    for name, spec in pose["legs"].items():
        g = smooth(spec["outline"], n=8) if "outline" in spec else limb(spec["joints"], spec["widths"])
        if "paw" in spec:
            g = unary_union([g, paw(*spec["paw"])]).buffer(0.25).buffer(-0.25)
        legs[name] = g
    toes = [toe_line(*spec["paw"]) for spec in pose["legs"].values() if "paw" in spec]

    tail = smooth(pose["tail"], n=12)
    tip_cut = curve(pose["tail_tip"], n=10)

    near = unary_union([legs["fore_near"], legs["hind_near"]])
    far = unary_union([legs["fore_far"], legs["hind_far"]])
    sil = unary_union([body, ear_near, ear_far, tail] + list(legs.values()))

    # ---------------- leads that follow the form ----------------
    inner = body.buffer(-0.05)
    hn = legs["hind_near"]
    face_line = curve(H.pts(FACE_LINE), n=12).intersection(body)
    big = 80
    sl = list(pose["saddle_line"].coords)
    saddle = Polygon(sl + [(sl[-1][0], -big), (sl[0][0], -big)]).buffer(0)
    shoulder_line = pose["shoulder_line"].intersection(body)
    shl = list(pose["shoulder_line"].coords)
    fore_side = Polygon(shl + [(shl[-1][0] + big, shl[-1][1] + big), (shl[0][0] + big, shl[0][1] - big)]).buffer(0)
    saddle_line = pose["saddle_line"].difference(fore_side).intersection(body)
    thigh_line = pose["thigh_line"].difference(saddle).intersection(body)
    thl0 = list(pose["thigh_line"].coords)
    rear_side = Polygon(thl0 + [(thl0[-1][0] - big, thl0[-1][1] + big), (thl0[0][0] - big, thl0[0][1] - big)]).buffer(0)
    belly_line = LineString()
    belly = Polygon()
    if "belly_line" in pose:                           # pale belly under the grey flank (countershading)
        belly_line = pose["belly_line"].difference(fore_side).difference(rear_side).intersection(body)
        bl = list(pose["belly_line"].coords)
        belly = Polygon(bl + [(bl[-1][0], bl[-1][1] + big), (bl[0][0], bl[0][1] + big)]).buffer(0)
    leads = [face_line, saddle_line, shoulder_line, thigh_line, belly_line,
             pose["hock_line"].intersection(hn),
             ear_near.exterior, ear_far.exterior.difference(ear_near.buffer(0.02)),
             tail.exterior.difference(inner).difference(hn.buffer(-0.05)),
             tip_cut.difference(hn.buffer(-0.05)).difference(inner),
             body.exterior.intersection(tail.buffer(0.05)).difference(hn.buffer(-0.05)),   # buttock over the tail
             body.exterior.intersection(legs["fore_near"].buffer(0.05))]                   # chest over the lifted arm
    for k in ("fore_near", "hind_near"):
        leads.append(legs[k].exterior.difference(inner))
    for k in ("fore_far", "hind_far"):
        leads.append(legs[k].exterior.difference(inner).difference(near.buffer(0.02)))
        leads.append(body.exterior.intersection(legs[k].buffer(0.05)).difference(near))
    leads += pose.get("extra_leads", [])

    def side(line, dx, dy):
        """The half-plane-ish region on one side of a marking line (closed far away along (dx, dy))."""
        c = list(line.coords)
        return Polygon(c + [(c[-1][0] + dx * big, c[-1][1] + dy * big), (c[0][0] + dx * big, c[0][1] + dy * big)]).buffer(0)

    tail_tip = Polygon(list(tip_cut.coords) + pose["tail_tip_close"]).buffer(0).intersection(tail).difference(hn)
    head = side(curve(H.pts(FACE_LINE), n=12), 1, 0)
    neck = side(pose["shoulder_line"], 1, 0).difference(head)
    rear = side(pose["thigh_line"], -1, 0)
    hl = list(pose["hock_line"].coords)
    below_hock = Polygon(hl + [(hl[-1][0], hl[-1][1] + big), (hl[0][0], hl[0][1] + big)]).buffer(0)
    body_in = body.buffer(-0.1)

    def role(pt):
        if tail_tip.buffer(0.02).contains(pt):
            return "w_tail_tip"
        if tail.buffer(0.02).contains(pt) and not body.contains(pt) and not hn.contains(pt):
            return "w_tail"
        if ear_far.buffer(0.02).contains(pt) and not body.contains(pt):
            return "w_ear_far"
        if ear_near.buffer(0.02).contains(pt) and not body.contains(pt):
            return "w_ear"
        if far.contains(pt) and not body_in.contains(pt) and not near.contains(pt):
            return "w_leg_far"
        if legs["fore_near"].contains(pt) and not body_in.contains(pt):
            return "w_leg"
        if hn.contains(pt) and below_hock.contains(pt):
            return "w_leg"
        if head.contains(pt):
            return "w_head"
        if neck.contains(pt):
            return "w_ruff"
        if saddle.contains(pt):
            return "w_saddle"
        if rear.contains(pt) or hn.contains(pt):
            return "w_haunch"
        if belly.contains(pt):
            return "w_belly"
        return "w_flank"

    if pose.get("eyes_closed"):
        eyes = []                                              # a bold, contented closed eye
        details = [curve(H.pts([(2.5, 0.46 - d), (3.05, 0.22 - d), (3.6, 0.46 - d)]), n=6) for d in (0.0, 0.05, 0.1)]
    else:
        eyes = [(H(*EYE), 0.27)]
        details = [curve(H.pts([(3.35, 0.42), (3.75, 0.55)]), n=4)]       # the eye's slant toward the stop
    eyes.append((H(*NOSE), 0.3))                                          # the dark nose
    details.append(curve(H.pts([(1.3, 1.55), (0.95, 2.1), (0.68, 2.65)]), n=6))     # inside of the near ear
    details.append(curve(H.pts(MOUTH), n=8))
    details += toes

    mask = unary_union([Polygon(H.pts(MASK)).buffer(0), Point(H(*EYE)).buffer(0.55 * H.k)])
    return dict(H=H, body=body, sil=sil, mask=mask, ear_near=ear_near, ear_far=ear_far, legs=legs, near=near, far=far,
                tail=tail, tail_tip=tail_tip, saddle=saddle, head=head, neck=neck, rear=rear, leads=leads, eyes=eyes,
                details=details, role=role)


# ---------------------------------------------------------------------------------------------
# painted textures shared by both coins (mm). `flow` is the direction the fur lies (toward the tail).
# ---------------------------------------------------------------------------------------------
def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12):
    """Short fur strokes on a staggered grid, all lying along d."""
    if reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    out = []
    sd = np.array([-d[1], d[0]])
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pb)):
        for x in np.arange(x0 - 0.5 + (pa / 2 if j % 2 else 0), x1 + 0.5, pa):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            ln = length * rng.uniform(0.85, 1.15)
            b = rng.uniform(-curl, curl)
            out.append(LineString([p + d * ln * t + sd * b * t * t for t in np.linspace(0, 1, 6)]).intersection(reg))
    return out


def hatch(reg, pitch, angle):
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    if reg.is_empty:
        return []
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    return [LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg) for k in np.arange(-R, R, pitch)]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def wolf_textures(facing=1, mask=None):
    """Painted glass for the wolf's panes (mm). facing = +1 (head to the right) or -1 (head to the left):
    the fur lies back toward the tail."""
    back = np.array([-float(facing), 0.0])

    def flank(pane, ctx):
        return strokes(pane.buffer(-0.14), unit(back + [0, 0.28]), 0.62, 0.58, 0.5, 3, curl=0.1, jitter=0.1)

    def haunch(pane, ctx):
        return strokes(pane.buffer(-0.14), unit(back * 0.35 + [0, 1.0]), 0.62, 0.58, 0.5, 4, curl=0.1, jitter=0.1)

    def ruff(pane, ctx):
        return strokes(pane.buffer(-0.12), unit(back * 0.45 + [0, 1.0]), 0.42, 0.46, 0.6, 5, curl=0.15, jitter=0.08)

    def dark(pane, ctx):
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.34, 45) + hatch(reg, 0.34, -45)

    def saddle(pane, ctx):
        """The dark saddle: close, long fur strokes lying back along the spine."""
        return strokes(pane.buffer(-0.1), unit(back + [0, 0.18]), 0.36, 0.3, 0.75, 9, curl=0.08, jitter=0.06)

    def tail(pane, ctx):
        return strokes(pane.buffer(-0.12), unit(back * 0.3 + [0, 1.0]), 0.42, 0.46, 0.6, 7, curl=0.12, jitter=0.08)

    def leg_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.32, 90 - 15 * facing)

    def ear_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.3, 90 + 30 * facing)

    blank = lambda pane, ctx: []

    def head(pane, ctx):
        """Grey fur on the crown and behind the eye; the muzzle and cheek stay pale."""
        reg = pane.buffer(-0.14)
        if mask is not None:
            reg = reg.difference(ctx.T(mask).buffer(0.1))
        return strokes(reg, unit(back * 0.8 + [0, -0.35]), 0.5, 0.42, 0.45, 11, curl=0.08, jitter=0.06)
    def belly(pane, ctx):
        """Pale underside: a few short strokes along the lower edge only."""
        return strokes(pane.buffer(-0.16), unit(back + [0, 0.15]), 0.9, 0.7, 0.4, 17, curl=0.05, jitter=0.1)

    return {"w_belly": belly, "w_head": head, "w_ruff": ruff, "w_saddle": saddle, "w_flank": flank, "w_haunch": haunch,
            "w_leg": blank, "w_leg_far": leg_far, "w_tail": tail, "w_tail_tip": dark, "w_ear": blank,
            "w_ear_far": ear_far}


def transform(W, k=1.0, off=(0.0, 0.0), mirror_x=None):
    """Place a built wolf: scale by k about the origin, then shift by off; optionally mirror about the
    vertical line x = mirror_x (after placing), so he faces left. Returns a new dict; its role(pt) takes
    points in the new frame."""
    a = [k, 0, 0, k, off[0], off[1]]
    if mirror_x is not None:
        a = [-k, 0, 0, k, 2 * mirror_x - off[0], off[1]]
    f = lambda g: affinity.affine_transform(g, a)
    fp = lambda p: (a[0] * p[0] + a[4], a[3] * p[1] + a[5])
    inv = lambda p: Point((p.x - a[4]) / a[0], (p.y - a[5]) / a[3])
    R = {}
    for key, v in W.items():
        if key in ("leads", "details"):
            R[key] = [f(g) for g in v]
        elif key == "eyes":
            R[key] = [(fp(c), r * k) for c, r in v]
        elif key == "legs":
            R[key] = {n: f(g) for n, g in v.items()}
        elif key == "role":
            R[key] = (lambda role: (lambda pt: role(inv(pt))))(v)
        elif key == "H":
            R["Hp"] = lambda s, h, H=v: fp(H(s, h))
        elif hasattr(v, "geom_type"):
            R[key] = f(v)
    R["k"] = k
    return R


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares
    the longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role
    is in `hard` (architecture, figures) keep their exact shape: they are never grown or merged away.
    regions: [{"poly", "role"}]. Returns the same form (order no longer matters)."""
    import shapely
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
                    shared *= 3.0                       # prefer to merge into the same kind of glass
                if shared > best:
                    best, bj = shared, j
            if bj is None or best < 1e-4:
                continue
            items[bj][0] = shapely.set_precision(unary_union([items[bj][0], p.buffer(0.02)]).buffer(0), 0.002)
            del items[i]
            changed = True
            break
    return [{"poly": p, "role": role} for p, role in items]
