"""Thomas the Platypus - the shared figure for thomas-platypus (front) and thomas-platypus-doubt (reverse).

One platypus, drawn once and posed per coin:
  * the BODY: one continuous outline, nape -> long low back -> rump -> belly -> chest -> throat, with the head
    built along its own axis (so each coin can tilt it) and joined into the same outline. Dark sleek fur above,
    a pale underside (one lead from the chin to the haunch);
  * the BILL: a long, flat duck's bill on a wide base (the leathery frontal shield wraps the face), rounded and a
    little spatulate at the tip, with two nostrils near the tip and the gape painted along it;
  * the EYE: small and set high behind the shield, with a heavy, half-lowered lid: patient, slightly affronted;
  * the TAIL: a broad, flat, rounded beaver's paddle, cross-hatched like a beaver's;
  * the FEET: short sprawling legs on webbed fans with scalloped toe tips.

Coordinates are design units, facing RIGHT, y down, the ground under his feet at y = 0. `place` scales, shifts
and can mirror the finished figure. Also here: the eye (`eye_lines`), his painted textures and the helpers both
coins use (smooth/blade outlines, `solid`, `strokes`, `hatch`, `snap`, `tidy`).
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, polys


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def curve(pts, n=16):
    return LineString(catmull(pts, n=n))


def blade(cl, widths, n=12):
    """Tapered blade along a smooth centreline; widths interpolated along it (by arc length)."""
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
    """Fill a shape with nested lines so it etches solid black (mm)."""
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


def hatch(reg, pitch, angle):
    """Straight parallel lines across a region (mm), at `angle` degrees."""
    if reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    return [LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg) for k in np.arange(-R, R, pitch)]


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


def snap(g):
    """Snap to a 0.002 grid (keeps GEOS happy with touching curves), then drop the fixed precision model again so
    the builder's lead buffering does not inherit it (SKILL.md, GEOS errors)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


class HeadFrame:
    """Points on the head: s along the head (back of the skull -> bill tip), h above its axis (toward the crown)."""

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


# ---------------------------------------------------------------------------------------------
# the head, in head-frame units
# ---------------------------------------------------------------------------------------------
# top line: nape -> round crown -> low forehead -> where the shield of the bill begins
HEAD_TOP = [(0.2, 1.4), (1.3, 1.5), (2.4, 1.22), (3.1, 0.85)]
# under line: under the bill's base -> chin -> throat
HEAD_UNDER = [(3.1, -0.85), (2.3, -1.3), (1.2, -1.6), (0.0, -1.85)]
# the bill: a wide leathery shield on the face, then the long flat bill, a touch spatulate at the rounded tip
BILL = [(2.45, 1.35), (3.15, 1.12), (4.2, 0.78), (5.4, 0.62), (6.5, 0.66), (7.25, 0.62), (7.65, 0.3), (7.7, -0.15),
        (7.45, -0.5), (6.7, -0.62), (5.5, -0.62), (4.3, -0.78), (3.4, -1.02), (2.75, -1.3), (2.4, -1.45),
        (2.15, -0.6), (2.15, 0.6)]
# the shield's back edge (lead): it runs past the bill's top and bottom, and is clipped to the bill, so it ends on
# the outline at both ends (the bill's lower edge runs smoothly into the throat, so no knot of leads at the chin)
BILL_BASE = [(2.55, 1.6), (2.2, 0.6), (2.18, -0.4), (2.45, -1.75)]
GAPE = [(7.45, -0.18), (6.6, -0.2), (5.4, -0.16), (4.3, -0.3), (3.4, -0.55)]   # the line of the mouth
NOSTRILS = [(6.75, 0.42), (6.35, 0.44)]
EYE = (1.45, 0.5)
EYE_R = 0.46


# ---------------------------------------------------------------------------------------------
# the feet
# ---------------------------------------------------------------------------------------------
def foot(x, y, length=3.0, ang=0.0, rise=1.8, flip=1):
    """A webbed fan, seen a little from above: narrow at the ankle, spreading forward to a broad front edge of three
    rounded toe tips (the web runs out past the claws, in soft scallops), its sole on the ground at y. flip = -1
    points it toward -x. Returns (polygon, toe lines): the toes are painted, running from the ankle to the tips."""
    L, R = length, rise
    pts = [(0.0, -0.1 * R), (-0.02, -0.5 * R), (0.3 * L, -0.78 * R),
           (0.9 * L, -1.0 * R), (1.0 * L, -0.86 * R), (0.93 * L, -0.66 * R),          # top toe, scallop
           (1.06 * L, -0.5 * R), (0.97 * L, -0.31 * R),                                # middle toe, scallop
           (1.08 * L, -0.08 * R), (0.98 * L, 0.04), (0.5 * L, 0.04), (0.15 * L, 0.03)]  # bottom toe, sole
    g = Polygon(catmull(pts, closed=True, n=6)).buffer(0)
    lines = [LineString([(0.22 * L, -0.45 * R), (0.86 * L, -0.86 * R)]),
             LineString([(0.25 * L, -0.4 * R), (0.95 * L, -0.48 * R)]),
             LineString([(0.25 * L, -0.33 * R), (0.95 * L, -0.12 * R)])]
    T = lambda geo: affinity.translate(affinity.rotate(affinity.scale(geo, flip, 1, origin=(0, 0)), ang, origin=(0, 0)),
                                       x, y)
    return T(g), [T(t) for t in lines]


# ---------------------------------------------------------------------------------------------
# the whole platypus
# ---------------------------------------------------------------------------------------------
TORSO_UNDER = [(9.9, -2.35), (8.5, -1.95), (6.5, -1.7), (4.4, -1.7), (2.5, -1.9), (1.0, -2.45), (0.2, -3.4)]
TORSO_BACK = [(0.45, -4.45), (1.7, -5.4), (3.6, -5.95), (5.7, -6.05), (7.6, -5.7), (9.0, -5.1)]
TAIL = [(1.4, -4.4), (-0.5, -4.55), (-2.6, -4.3), (-4.3, -3.6), (-5.2, -2.55), (-5.1, -1.45), (-4.1, -0.85),
        (-2.3, -0.95), (-0.4, -1.65), (1.0, -2.4)]


def platypus(pose):
    """Build Thomas in a pose (facing right, ground y = 0). pose keys:
         head=(base_xy, tilt_deg[, scale])   back of the skull and tilt (deg, + = bill up)
         torso=pts (optional): the body's outline from the throat round the belly and back to the nape
              (default: standing on all fours, TORSO_UNDER + TORSO_BACK)
         under_n (optional): how many points of the head's underline to use before the torso takes over (an
              upright body must leave the chin straight down the chest, not run back along the jaw first)
         tail_lift=deg, tail_pivot=xy, tail_shift=dxy (optional): swing the paddle about its root
         belly_side, head_side, haunch_side=(dx, dy) (optional): which side of each marking line is the pale
              belly, the head and the haunch (defaults: below, right, left)
         belly_stops_at_face (optional): end the pale front's lead at the face line
         overlays=[(polygon, role)] (optional): shapes lying over the body (an arm folded across him), outlined
              in lead and given their own role
         legs={name: {"joints": pts, "widths": ws, "foot": (x, y, len, ang[, rise])}} for fore_near, fore_far,
              hind_near, hind_far
         tail=pts (optional; default TAIL), belly_line, thigh_line, shoulder_line, face_line (LineStrings)
         look=(dx, dy): where the eye looks (pupil offset, -1..1), lid=0..1 how far the lid is lowered
    Returns shapes (design units), leads, eyes, details and role(pt) -> one of
    p_head, p_back, p_belly, p_haunch, p_leg, p_leg_far, p_foot, p_foot_far, p_bill, p_tail."""
    H = HeadFrame(*pose["head"])
    top = H.pts(HEAD_TOP)
    under = H.pts(HEAD_UNDER[:pose.get("under_n", len(HEAD_UNDER))])
    outline = under + pose.get("torso", TORSO_UNDER + TORSO_BACK) + top
    body = smooth(outline, n=12)
    bill = smooth(H.pts(BILL), n=10)
    tail = smooth(pose.get("tail", TAIL), n=12)
    if pose.get("tail_lift"):                        # lift the paddle about its root (deg, + = up)
        tail = affinity.rotate(tail, pose["tail_lift"], origin=pose.get("tail_pivot", (0.9, -3.0)))
    if pose.get("tail_shift"):
        tail = affinity.translate(tail, *pose["tail_shift"])

    legs, feet, toes = {}, {}, []
    for name, spec in pose["legs"].items():
        legs[name] = blade(spec["joints"], spec["widths"])
        f, t = foot(*spec["foot"])
        feet[name] = f
        toes += t if not name.endswith("far") else []
    near = unary_union([legs["fore_near"], legs["hind_near"], feet["fore_near"], feet["hind_near"]])
    far_names = [k for k in ("fore_far", "hind_far") if k in legs]
    far_all = unary_union([legs[k] for k in far_names] + [feet[k] for k in far_names])
    far = far_all.difference(near).difference(body)
    sil = unary_union([body, bill, tail, near, far_all]).buffer(0.02).buffer(-0.02)

    # ---------------- leads that follow the form ----------------
    inner = body.buffer(-0.05)
    big = 60
    leads = [curve(H.pts(BILL_BASE), n=8).intersection(bill.buffer(0.05)),
             tail.exterior.difference(inner),
             body.exterior.intersection(tail.buffer(0.05))]               # the rump over the tail's root
    for k in ("fore_near", "hind_near"):
        leads.append(legs[k].exterior.difference(inner).difference(feet[k].buffer(-0.02)))   # the web is in front
        leads.append(feet[k].exterior)
    for k in far_names:
        leads.append(legs[k].exterior.difference(inner).difference(near.buffer(0.02)))
        leads.append(feet[k].exterior.difference(near.buffer(0.02)))
    leads.append(body.exterior.intersection(near.buffer(0.05)))
    near_out = near.difference(body)
    belly_line = pose["belly_line"].intersection(body).difference(bill).difference(near_out.buffer(-0.02))
    leads.append(belly_line)
    for key in ("thigh_line", "shoulder_line", "face_line"):
        if key in pose:
            leads.append(pose[key].intersection(body).difference(near_out.buffer(-0.02)).difference(bill))
    leads += pose.get("extra_leads", [])

    def side(line, dx, dy):
        c = list(line.coords)
        far = [(c[-1][0] + dx * big, c[-1][1] + dy * big), (c[0][0] + dx * big, c[0][1] + dy * big)]
        return Polygon(c + far).buffer(0)

    belly = side(pose["belly_line"], *pose.get("belly_side", (0, 1)))
    head = side(pose["face_line"], *pose.get("head_side", (1, 0))) if "face_line" in pose else Polygon()
    haunch = side(pose["thigh_line"], *pose.get("haunch_side", (-1, 0))) if "thigh_line" in pose else Polygon()
    if pose.get("belly_stops_at_face") and not head.is_empty:      # the pale front ends at the jaw
        leads[leads.index(belly_line)] = belly_line.difference(head.buffer(-0.02))
    overlays = pose.get("overlays", [])                            # (polygon, role): e.g. an arm folded across him
    for g, _ in overlays:
        leads.append(g.exterior.intersection(body))
    feet_near = unary_union([feet["fore_near"], feet["hind_near"]])
    feet_far = unary_union([feet[k] for k in far_names]).difference(near)
    body_in = body.buffer(-0.1)

    def role(pt):
        if bill.buffer(0.02).contains(pt):
            return "p_bill"
        for g, r in overlays:
            if g.buffer(0.02).contains(pt) and body.contains(pt):
                return r
        if tail.buffer(0.02).contains(pt) and not body.contains(pt) and not near.contains(pt):
            return "p_tail"
        if feet_near.buffer(0.02).contains(pt) and not body_in.contains(pt):
            return "p_foot"
        if far.buffer(0.02).contains(pt) and not body_in.contains(pt):
            return "p_foot_far" if feet_far.buffer(0.02).contains(pt) else "p_leg_far"
        if near.contains(pt) and not body_in.contains(pt):
            return "p_leg"
        if head.contains(pt):
            return "p_head"
        if belly.contains(pt):
            return "p_belly"
        if haunch.contains(pt):
            return "p_haunch"
        return "p_back"

    look = np.asarray(pose.get("look", (0.0, 0.0)), float)
    eye_c = np.asarray(H(*EYE))
    details = [curve(H.pts(GAPE), n=8)] + toes
    nostrils = [(H(*p), 0.13 * H.k) for p in NOSTRILS]
    return dict(H=H, body=body, bill=bill, tail=tail, legs=legs, feet=feet, near=near, far=far, sil=sil,
                head=head, belly=belly, leads=leads, details=details, role=role, eye_c=eye_c,
                eye_r=EYE_R * H.k, look=look, lid=pose.get("lid", 0.45), nostrils=nostrils,
                parts=[body, bill, tail, near, far_all])


def eye_lines(c, r, look=(0.0, 0.0), lid=0.4, facing=1, tilt=0.0, brow=False):
    """The eye, as painted lines (mm or units, as given): a small round dark eye cut flat across the top by a heavy,
    half-lowered lid (patient, slightly affronted); the lid's edge runs a little past the eye on both sides.
    look = (dx, dy) moves the pupil (-1..1, facing-relative); lid = how much of the eye the lid covers (0..1);
    tilt (deg) tilts the lid with the head; brow adds a short line above, raised at the inner end."""
    c = np.asarray(c, float)
    a = np.radians(-tilt * facing)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pc = c + r * 0.18 * np.array([look[0] * facing, look[1]])
    eyeball = Point(*pc).buffer(r, 32)
    yl = -r + 2 * r * lid
    at = lambda pts: [tuple(c + rot @ np.array(p)) for p in pts]
    lid_band = Polygon(at([(-3 * r, yl), (3 * r, yl), (3 * r, -3 * r), (-3 * r, -3 * r)]))
    out = solid(eyeball.difference(lid_band), step=0.04)
    lid_edge = at([(-1.45 * r, yl - 0.12 * r), (0.0, yl - 0.22 * r), (1.45 * r, yl - 0.12 * r)])
    out += [LineString(lid_edge), LineString([(x, y - 0.04) for x, y in lid_edge])]
    if brow:
        b = [(-1.0 * r * facing, -1.6 * r), (0.1 * r * facing, -1.85 * r), (1.1 * r * facing, -2.2 * r)]
        out.append(LineString(at(b)))
    return out


def place(P, k=1.0, off=(0.0, 0.0), mirror_x=None):
    """Place a built platypus: scale by k, then shift by off; optionally mirror about the vertical line x = mirror_x
    (after placing), so he faces left. Returns a new dict; role(pt) takes points in the new frame."""
    a = [k, 0, 0, k, off[0], off[1]]
    if mirror_x is not None:
        a = [-k, 0, 0, k, 2 * mirror_x - off[0], off[1]]
    f = lambda g: affinity.affine_transform(g, a)
    fp = lambda p: (a[0] * p[0] + a[4], a[3] * p[1] + a[5])
    inv = lambda p: Point((p.x - a[4]) / a[0], (p.y - a[5]) / a[3])
    R = {}
    for key, v in P.items():
        if key in ("leads", "details", "parts"):
            R[key] = [f(g) for g in v]
        elif key == "nostrils":
            R[key] = [(fp(c), r * k) for c, r in v]
        elif key in ("legs", "feet"):
            R[key] = {n: f(g) for n, g in v.items()}
        elif key == "role":
            R[key] = (lambda role: (lambda pt: role(inv(pt))))(v)
        elif key == "H":
            R["Hp"] = lambda s, h, H=v: fp(H(s, h))
        elif key == "eye_c":
            R[key] = np.asarray(fp(v))
        elif key == "eye_r":
            R[key] = v * k
        elif hasattr(v, "geom_type"):
            R[key] = f(v)
        else:
            R[key] = v
    R["k"] = k
    R["fp"] = fp
    R["f"] = f
    R["facing"] = -1 if mirror_x is not None else 1
    return R


# ---------------------------------------------------------------------------------------------
# painted textures (mm)
# ---------------------------------------------------------------------------------------------
def beaver(pane, axis_deg, pitch=0.62, inset=0.12):
    """A beaver's tail: a lattice of crossing lines at +-38 deg to the tail's axis (the scaly cross-hatch)."""
    reg = pane.buffer(-inset)
    return hatch(reg, pitch, axis_deg + 38) + hatch(reg, pitch, axis_deg - 38)


def platypus_textures(P, facing=1, tail_axis_deg=None):
    """Painted glass for Thomas's panes (mm). P is the placed platypus. facing = +1 (bill to the right) or -1: his
    sleek fur lies back toward the tail."""
    back = np.array([-float(facing), 0.0])
    if tail_axis_deg is None:
        tail_axis_deg = 8.0 * facing

    def fur(seed, d, pa=0.55, pb=0.42, ln=0.6):
        return lambda pane, ctx: strokes(pane.buffer(-0.14), unit(d), pa, pb, ln, seed, curl=0.06, jitter=0.06)

    def belly(pane, ctx):
        """The pale underside: a few short strokes, sparse."""
        return strokes(pane.buffer(-0.16), unit(back + [0, 0.1]), 0.95, 0.6, 0.4, 17, curl=0.05, jitter=0.1)

    def bill(pane, ctx):
        """The leathery bill: fine stipple."""
        reg = pane.buffer(-0.16)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = reg.bounds
        out = []
        for j, y in enumerate(np.arange(y0, y1 + 0.01, 0.4)):
            for x in np.arange(x0 + (0.22 if j % 2 else 0.0), x1 + 0.01, 0.44):
                if reg.contains(Point(x, y)):
                    out.append(Point(x, y).buffer(0.065, 8).exterior)
        return out

    def tail(pane, ctx):
        return beaver(pane, tail_axis_deg)

    def leg_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.32, 90 - 20 * facing)

    blank = lambda pane, ctx: []
    return {"p_head": fur(3, back * 1.0 + [0, 0.05], 0.48, 0.38, 0.45),
            "p_back": fur(4, back + [0, 0.12]),
            "p_haunch": fur(5, back * 0.5 + [0, 0.8]),
            "p_belly": belly, "p_bill": bill, "p_tail": tail,
            "p_leg": fur(6, [0.0, 1.0], 0.5, 0.45, 0.45), "p_leg_far": leg_far,
            "p_foot": blank, "p_foot_far": leg_far}


# ---------------------------------------------------------------------------------------------
# scenery clean-up
# ---------------------------------------------------------------------------------------------
def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold every
    piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares the longest
    edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape. Pieces are snapped to a 0.002 grid while merged, and the grid is dropped at the end."""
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
                items.append([p, r["role"], {k: v for k, v in r.items() if k in ("leads", "lead_mm")}])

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
    # each piece grows by a hair, so the builder (which cuts every region by the ones painted after it) cuts along
    # a clean edge of the later piece instead of two coincident edges (GEOS "non-noded intersection")
    return [dict({"poly": snap(p).buffer(0.015, 4), "role": role}, **extra) for p, role, extra in items]
