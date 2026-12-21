"""Prudence the Pig - the shared figure for prudence-pig (front) and prudence-pig-anthony (reverse).

One plump sow, drawn once: a round barrel of a body in ONE outline (high round ham, a gently arched back,
the belly slung low, a big head with no neck to speak of), a dished face running down to the snout, which
ends in a big upright snout disc with two dark nostrils (turned a little toward us so it reads), a heavy
jowl, a wide triangular ear standing up and forward with its tip flopped over, a calm heavy-lidded eye
with two lashes and a small content smile, short tapered legs on neat dark trotters (solid lead), and the
curly tail, a deliberately solid stroke of lead curling up off the rump. Her hide is clear glass painted
with short bristle strokes, thicker on the side away from the light; the ear is pink (red: vertical lines).
Options per coin: a mouthful of grass, lying down (legs tucked), and a leather collar with a little bell.

Coordinates are design units (about mm on the medallion), facing RIGHT, y down, the ground under her
trotters at y = 0, the back of her ham at x ~ 0. `pig(pose)` builds her; `place` scales, shifts and can
mirror the finished figure; `pig_eye` paints her eye; `pig_textures` paints her glass. `piglet` is a
simplified piglet of the same family for the herd (bright glass, a big disc, an ear, solid stroke legs,
an open curly tail). Also here: the small helpers the other saints' common files carry (`smooth`, `blade`,
`limb`, `clean`, `hatch`, `solid`, `lead_fill`, `tidy`, `seal_field`, `seal_slivers`, `lighten`, `wedge`).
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


def curve(pts, n=16):
    return LineString(catmull(pts, n=n))


def clean(g):
    """Snap to a fine grid (to dodge GEOS noding errors) and then drop the grid again (see SKILL.md)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def blade(cl, widths, n=12):
    """Tapered blade along a smooth centreline; widths are interpolated along its arc length."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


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


def hatch(reg, pitch, angle, minlen=0.15):
    """Parallel lines across a region (mm)."""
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


def solid(g, step=0.045, inset=0.02):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-inset)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return [l for l in out if l.length > 0.05]


def lead_fill(g, pitch=0.16):
    """Lines across a small shape, close enough that their leads merge: the shape etches as solid lead (no glass).
    For trotters, knots and other bits too small to be a pane of glass."""
    if g.is_empty:
        return []
    x0, y0, x1, y1 = g.bounds
    out = []
    for y in np.arange(y0 + pitch / 2, y1, pitch):
        seg = LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(g)
        if not seg.is_empty:
            out += flat(seg)
    return out + flat(g.boundary)


def wedge(c, lo, hi, R=40.0):
    """A wedge from c between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(c)] + [tuple(np.asarray(c) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12):
    """Short strokes on a staggered grid, all lying along d (bristles)."""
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
            seg = LineString([p + d * ln * t + sd * b * t * t for t in np.linspace(0, 1, 5)])
            if reg.contains(seg):                  # whole strokes only: no clipped crumbs at the edges
                out.append(seg)
    return out


# ---------------------------------------------------------------------------------------------
# Prudence, in her own frame (facing right, ground y = 0)
# ---------------------------------------------------------------------------------------------
NECK_PIVOT = (10.4, -6.4)          # the head turns about here (+ tilt = snout up)

# ONE outline: (x, y, w) with w = how much the head's tilt moves the point
OUTLINE = [
    (10.0, -9.55, 0.4), (11.2, -9.35, 0.9), (12.5, -8.85, 1), (13.65, -8.05, 1),         # poll, brow
    (14.65, -7.25, 1), (15.5, -6.8, 1), (16.15, -6.65, 1),                               # the dished face, snout
    (16.65, -6.6, 1), (17.05, -6.15, 1), (17.2, -5.5, 1), (17.05, -4.85, 1), (16.7, -4.5, 1),    # the disc
    (16.05, -4.45, 1), (15.2, -4.3, 1), (14.4, -4.0, 1),                                 # under the snout, lips
    (13.6, -3.55, 1), (12.6, -3.15, 0.8), (11.6, -2.95, 0.35),                           # chin, heavy jowl
    (10.6, -2.75, 0), (9.3, -2.35, 0), (7.6, -2.0, 0), (5.8, -1.95, 0), (4.1, -2.2, 0),  # chest, the belly slung low
    (2.6, -2.85, 0), (1.35, -3.8, 0), (0.55, -5.05, 0),                                  # the round ham
    (0.3, -6.4, 0), (0.6, -7.75, 0), (1.5, -8.85, 0), (2.9, -9.6, 0),                    # rump, croup
    (4.7, -10.0, 0), (6.6, -10.1, 0), (8.5, -9.9, 0),                                    # the gently arched back
]
DISC_C, DISC_A, DISC_B = (16.52, -5.52), 0.72, 1.1       # the snout disc: an upright oval (half-axes)
NOSTRILS = [(16.33, -5.5), (16.75, -5.5)]                # side by side on the disc (solid dots)
EYE_C, EYE_R = (13.3, -6.65), 0.4
# the ear: a wide triangle on the crown, up and forward, its tip flopped forward (the far ear is hidden behind
# it: drawn as well, it only cluttered the crown)
EAR_POLY = [(10.75, -8.8), (11.2, -9.75), (11.95, -10.55), (12.85, -10.95), (13.75, -10.75), (14.35, -10.2),
            (13.75, -10.05), (13.2, -9.55), (12.85, -8.75)]
# the back of the head: from behind the ear, down behind the jowl to the throat
FACE_LINE = [(10.1, -10.2), (10.0, -8.4), (10.2, -6.6), (10.7, -5.0), (11.3, -3.7), (11.7, -2.4)]
SNOUT_LINE = [(15.1, -7.6), (14.95, -6.3), (14.9, -5.0), (15.05, -3.9)]         # a wrinkle where the snout starts
MOUTH = [(16.35, -4.78), (15.6, -4.72), (14.85, -4.76), (14.3, -4.98), (14.0, -5.3)]   # a small content smile
JOWL = [(11.45, -4.45), (12.2, -3.9), (13.05, -3.8)]        # painted: the fold of the jowl


def hoof_shape(x, y, w=1.1, h=0.62, ang=0.0):
    """A neat trotter: flat sole on y, a sloped front toe, a rounded heel (toward -x)."""
    g = Polygon([(-w * 0.5, 0.0), (-w * 0.52, -h * 0.7), (-w * 0.36, -h), (w * 0.26, -h), (w * 0.55, 0.0)])
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, y)


def _rot(p, ang, origin):
    a = np.radians(ang)
    dx, dy = p[0] - origin[0], p[1] - origin[1]
    return (origin[0] + dx * np.cos(a) + dy * np.sin(a), origin[1] - dx * np.sin(a) + dy * np.cos(a))


def pig(pose):
    """Build Prudence in a pose (facing right, ground at y = 0). pose keys:
         tilt=deg           the head's tilt about NECK_PIVOT (+ = snout up)
         lean=deg           the whole body leans back (+) about hind_pivot (her trotters stay planted)
         drop=units         lying down: the whole body lowered onto the ground by this much
         legs={name: {"joints": pts, "widths": ws, "hoof": (x, y, ang)[, "raw": True]}} for any of fore_near,
                            fore_far, hind_near, hind_far (the leg roots lean with the body unless raw)
         tail=[pts]         centreline of the curly tail (a solid stroke, tail_w wide), from inside the rump
         shoulder_line, ham_line: lists of points for the coat's panel leads (clipped to the body)
         tuft=[[pts], ...]  a mouthful of grass: blades of solid lead from the corner of her mouth (head frame)
         collar=(width, bell_xy[, bell_size]) a leather collar round her neck, just behind the face line, width
                            wide, with a little bell hanging from it, its top at bell_xy (her own frame)
    Returns shapes (design units), leads, details, and role(pt)."""
    tilt = pose.get("tilt", 0.0)
    lean = pose.get("lean", 0.0)
    hp = pose.get("hind_pivot", (3.5, 0.0))
    drop = pose.get("drop", 0.0)                 # lying down: the whole body lowered onto the ground

    def H(pts, w=1.0):
        """Head points: tilted about the neck pivot, then the whole body leaned (and lowered, lying down)."""
        out = []
        for p in pts:
            ww = p[2] if len(p) > 2 else w
            q = _rot(p[:2], tilt * ww, NECK_PIVOT)
            q = _rot(q, lean, hp)
            out.append((q[0], q[1] + drop))
        return out

    def B(pts):
        return H(pts, 0.0)

    body = smooth(H(OUTLINE), n=14)
    ear = Polygon(catmull(H(EAR_POLY), closed=True, n=6)).buffer(0)
    disc = affinity.scale(Point(0, 0).buffer(1.0, 48), DISC_A, DISC_B, origin=(0, 0))
    dc = H([DISC_C])[0]
    disc = affinity.translate(affinity.rotate(disc, -(tilt + lean), origin=(0, 0)), *dc)
    disc = disc.intersection(body.buffer(-0.02))

    legs, hooves = {}, {}
    for name, spec in pose["legs"].items():
        if spec.get("raw"):                     # (folded legs, lying down: given as they lie)
            j = [tuple(p) for p in spec["joints"]]
        else:
            j = B(spec["joints"][:-1]) + [tuple(spec["joints"][-1])]     # the roots lean with the body; the feet stay
        g = limb(j, spec["widths"])
        hx, hy, ha = spec["hoof"]
        hoof = hoof_shape(hx, hy, w=spec.get("hoof_w", 1.15), ang=ha)
        g = unary_union([g, hoof.buffer(0.02)]).buffer(0.12).buffer(-0.12)
        legs[name] = g
        hooves[name] = hoof
    tail = blade(B(pose["tail"]), [pose.get("tail_w", 0.22)] * 3, n=16) if pose.get("tail") else Polygon()

    near = unary_union([legs[k] for k in ("fore_near", "hind_near") if k in legs])
    far = unary_union([legs[k] for k in ("fore_far", "hind_far") if k in legs])
    straw = Polygon()
    if pose.get("tuft"):                    # a mouthful of grass: blades of solid lead from the corner of her mouth
        straw = unary_union([blade(H(b), [0.14, 0.12, 0.03], n=8) for b in pose["tuft"]])
    if not tail.is_empty:                  # a smooth root where the tail leaves the rump
        body_tail = unary_union([body, tail]).buffer(0.18, 16).buffer(-0.18, 16)
    else:
        body_tail = body
    head_parts = [body_tail, ear]
    sil = unary_union(head_parts + [straw] + list(legs.values())).buffer(0.04).buffer(-0.04)

    # ---------------- leads that follow the form ----------------
    face_line = curve(H(FACE_LINE, 0.7), n=12)
    leads = [face_line.intersection(body).difference(ear.buffer(0.02)),
             curve(B(pose["shoulder_line"]), n=12).intersection(body),
             curve(B(pose["ham_line"]), n=12).intersection(body),
             ear.exterior.difference(sil.exterior.buffer(0.03)),
             disc.exterior.difference(sil.exterior.buffer(0.03))]
    snout = curve(H(SNOUT_LINE), n=10).intersection(body).difference(ear.buffer(0.02))
    leads.append(snout)
    inner = body.buffer(-0.05)
    for k in [k for k in ("fore_near", "hind_near") if k in legs]:
        ol = legs[k].exterior.difference(body.buffer(-0.02)).difference(sil.exterior.buffer(0.03))
        leads += [g for g in getattr(ol, "geoms", [ol]) if g.length > 0.4]
        top = body.exterior.intersection(legs[k].buffer(0.05))
        leads += [g for g in getattr(top, "geoms", [top]) if g.length > 0.5]
    for k in [k for k in ("fore_far", "hind_far") if k in legs]:
        top = body.exterior.intersection(legs[k].buffer(0.05)).difference(near)
        leads += [g for g in getattr(top, "geoms", [top]) if g.length > 0.5]
        leads.append(legs[k].exterior.difference(inner).difference(near.buffer(0.02)).difference(sil.exterior.buffer(0.03)))
    for k, hoof in hooves.items():
        top = hoof.exterior.intersection(legs[k].buffer(-0.01))
        if k in ("fore_far", "hind_far"):
            top = top.difference(near.buffer(0.03))
        leads.append(top)
        h = hoof.intersection(legs[k]).buffer(-0.02)
        if k in ("fore_far", "hind_far"):
            h = h.difference(near.buffer(0.03))
        leads += lead_fill(h)

    collar = bell = Polygon()
    clapper = None
    if pose.get("collar"):
        cw, (bx, by) = pose["collar"][:2]
        bs = pose["collar"][2] if len(pose["collar"]) > 2 else 1.0     # the bell's size
        fl = H(FACE_LINE, 0.7)
        back = [(x - cw, y - 0.05 * cw) for x, y in fl]
        c_b = curve(back, n=12)
        collar = Polygon(list(curve(fl, n=12).coords) + list(c_b.coords)[::-1]).buffer(0)
        collar = collar.intersection(body).difference(ear.buffer(0.02))
        leads.append(c_b.intersection(body).difference(ear.buffer(0.02)))
        # the bell: a small dome flaring to a rim, hung by a knob from the collar, the clapper showing below
        prof = [(0.0, -0.1), (0.36, 0.05), (0.5, 0.35), (0.56, 0.75), (0.7, 1.15), (0.92, 1.42), (0.9, 1.62),
                (0.0, 1.55)]
        pts = [(bx + x * bs, by + y * bs) for x, y in prof] + [(bx - x * bs, by + y * bs) for x, y in prof[::-1]]
        bell = Polygon(catmull(pts, closed=True, n=6)).buffer(0)
        knob = Point(bx, by - 0.05 * bs).buffer(0.32 * bs, 16)
        bell = unary_union([bell, knob]).buffer(0.05).buffer(-0.05)
        clapper = ((bx, by + 1.88 * bs), 0.24 * bs)
        # the bell hangs in front of her: leads behind it go
        leads = [l.difference(bell.buffer(0.02)) for l in leads]
        leads.append(bell.exterior)
        leads.append(LineString([(bx - 0.8 * bs, by + 1.3 * bs), (bx, by + 1.24 * bs),
                                 (bx + 0.8 * bs, by + 1.3 * bs)]).intersection(bell))
    if not bell.is_empty:
        sil = unary_union([sil, bell]).buffer(0.04).buffer(-0.04)

    # ---------------- panes ----------------
    big = 80

    def side(line, dx):
        c = list(line.coords)
        if c[0][1] > c[-1][1]:
            c = c[::-1]
        return Polygon([(c[0][0], -big)] + c + [(c[-1][0], big), (c[-1][0] + dx * big, big),
                                                 (c[0][0] + dx * big, -big)]).buffer(0)

    head = side(curve(H(FACE_LINE, 0.7), n=12), 1)
    fore = side(curve(B(pose["shoulder_line"]), n=12), 1).difference(head)
    rear = side(curve(B(pose["ham_line"]), n=12), -1)
    hoof_all = unary_union(list(hooves.values()))
    body_in = body.buffer(-0.1)
    snout_zone = side(curve(H(SNOUT_LINE), n=10), 1)

    def role(pt):
        if hoof_all.buffer(0.02).contains(pt) and not body.contains(pt):
            return "pg_hoof"
        if ear.buffer(0.02).contains(pt):
            return "pg_ear"
        if disc.buffer(0.02).contains(pt):
            return "pg_disc"
        if not bell.is_empty and bell.buffer(0.02).contains(pt):
            return "pg_bell_rim" if pt.y > bell.bounds[3] - 0.45 else "pg_bell"
        if not collar.is_empty and collar.buffer(0.02).contains(pt):
            return "pg_collar"
        if far.contains(pt) and not body_in.contains(pt) and not near.contains(pt):
            return "pg_leg_far"
        if near.contains(pt) and not body_in.contains(pt):
            return "pg_leg"
        if head.contains(pt):
            return "pg_snout" if snout_zone.contains(pt) else "pg_head"
        if fore.contains(pt):
            return "pg_shoulder"
        if rear.contains(pt):
            return "pg_ham"
        return "pg_barrel"

    eye_c = np.asarray(H([EYE_C])[0])
    details = [curve(H(MOUTH), n=8), curve(H(JOWL), n=6)]
    return dict(body=body, sil=sil, ear=ear, disc=disc, legs=legs, hooves=hooves, near=near,
                far=far, tail=tail, straw=straw, head=head, collar=collar, bell=bell, clapper=clapper,
                leads=leads, details=details,
                role=role, eye_c=eye_c, tilt=tilt + lean,
                mouth_corner=np.asarray(H([MOUTH[-1]])[0]), nostrils=[np.asarray(p) for p in H(NOSTRILS)],
                halo_c=np.asarray(H([(12.0, -8.6)], 0.7)[0]),
                parts=[body_tail, ear, straw, bell] + list(legs.values()))


def pig_eye(c, r, tilt=0.0, facing=1, lashes=True):
    """Prudence's eye (mm): calm and heavy-lidded. A solid dark iris under a heavy upper lid (the lid's edge a
    bold arc), the lower rim a fine arc, two lashes flicking up and back from the lid. Returns painted lines."""
    c = np.asarray(c, float)
    a = np.radians(tilt * facing)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])

    def T(pts):
        p = np.asarray(pts, float)
        p[:, 0] *= facing
        return p @ R.T + c

    out = []
    th = np.linspace(np.radians(15), np.radians(165), 18)              # the lower half: a solid iris
    iris = Polygon(T(np.c_[r * 0.82 * np.cos(th) * 1.0, r * 0.82 * np.sin(th) - r * 0.05]))
    lid_y = -r * 0.12
    lid = np.c_[np.linspace(-r * 1.15, r * 1.1, 12), lid_y - r * 0.32 * np.sin(np.linspace(0, np.pi, 12))]
    out += solid(Polygon(T(np.vstack([lid, lid[::-1] + [0, 0.12]]))).buffer(0.02), step=0.04)
    out += solid(iris.buffer(0), step=0.04)
    lower = np.c_[r * np.cos(th), r * np.sin(th) * 0.95]
    out.append(LineString(T(lower)))
    if lashes:
        for x0, dx, dy in [(-r * 0.75, -0.3, -0.3), (-r * 0.25, -0.12, -0.38)]:
            y0 = lid_y - r * 0.32 * np.sin(np.pi * (x0 + r * 1.15) / (r * 2.25))
            ln = LineString(T(np.array([[x0, y0], [x0 + dx * 0.5, y0 + dy * 0.6], [x0 + dx, y0 + dy]])))
            out += [ln, ln.parallel_offset(0.04, "left")]
    return out


def place(P, k=1.0, off=(0.0, 0.0), mirror_x=None):
    """Place a built pig: scale by k, then shift by off; optionally mirror about the vertical line x = mirror_x
    (after placing), so she faces left. Returns a new dict; role(pt) takes points in the new frame."""
    a = [k, 0, 0, k, off[0], off[1]]
    if mirror_x is not None:
        a = [-k, 0, 0, k, 2 * mirror_x - off[0], off[1]]
    f = lambda g: affinity.affine_transform(g, a)
    fp = lambda p: np.array([a[0] * p[0] + a[4], a[3] * p[1] + a[5]])
    inv = lambda p: Point((p.x - a[4]) / a[0], (p.y - a[5]) / a[3])
    R = {}
    for key, v in P.items():
        if key in ("leads", "details", "parts"):
            R[key] = [f(g) for g in v]
        elif key in ("legs", "hooves"):
            R[key] = {n: f(g) for n, g in v.items()}
        elif key == "role":
            R[key] = (lambda role: (lambda pt: role(inv(pt))))(v)
        elif key in ("eye_c", "mouth_corner", "halo_c"):
            R[key] = fp(v)
        elif key == "nostrils":
            R[key] = [fp(p) for p in v]
        elif key == "clapper":
            R[key] = None if v is None else (tuple(fp(v[0])), v[1] * k)
        elif v is not None and hasattr(v, "geom_type"):
            R[key] = f(v)
        else:
            R[key] = v
    R["k"] = k
    R["fp"] = fp
    R["f"] = f
    R["facing"] = -1 if mirror_x is not None else 1
    return R


# ---------------------------------------------------------------------------------------------
# a piglet of the herd: the same family, simplified for ~5 mm (outline, ear, disc, eye, tail, trotters)
# ---------------------------------------------------------------------------------------------
PIGLET = [(-2.55, 0.05), (-2.4, -0.75), (-1.85, -1.3), (-0.5, -1.6), (0.85, -1.55), (1.75, -1.3),
          (2.3, -1.02), (2.75, -1.02), (3.3, -1.08), (3.78, -0.78), (3.95, -0.12), (3.78, 0.56), (3.3, 0.82), (2.85, 0.76),
          (2.25, 0.8), (1.25, 1.2), (-0.15, 1.35), (-1.4, 1.25), (-2.2, 0.85)]
PIGLET_EAR = [(1.15, -1.3), (1.5, -1.95), (2.05, -2.35), (2.55, -2.3), (2.25, -1.85), (2.05, -1.2)]
PIGLET_LEGS = {          # (root, foot) in the piglet's frame
    "leap": [((1.55, 0.8), (3.0, 1.55)), ((0.85, 1.05), (2.0, 2.2)),       # forelegs reaching forward
             ((-1.6, 0.85), (-3.1, 1.3)), ((-0.95, 1.1), (-2.25, 2.1))],  # hind legs kicking back
    "dive": [((1.7, 0.55), (3.15, 1.05)), ((1.1, 0.85), (2.6, 1.55)),       # forelegs stretched ahead, like a diver
             ((-1.7, 0.8), (-3.1, 1.15)), ((-1.05, 1.05), (-2.5, 1.6))],
    "kick": [((-1.8, 0.75), (-3.6, 1.55)), ((-1.05, 1.1), (-2.35, 2.55))],  # upside down: hind legs up in a V
}


def piglet(c, ang, s=1.0, legs="leap", mirror=False, tail=True, leg_w=0.22):
    """A piglet centred at c (mm), heading ang degrees (0 = facing right, + = nose turning down on the coin),
    scaled by s; mirror = facing left. Its legs are short strokes of solid lead: leg_w wide (mm), so the
    outline lead fills them and they etch ~leg_w + 0.45 mm thick, ending in a slightly broader trotter. Returns dict(sil, body, ear, disc, legs, tail,
    leads, eye, nostrils, Tp)."""
    def T(g):
        if mirror:
            g = affinity.scale(g, -1, 1, origin=(0, 0))
        g = affinity.rotate(affinity.scale(g, s, s, origin=(0, 0)), ang * (-1 if mirror else 1), origin=(0, 0))
        return affinity.translate(g, *c)

    def Tp(p):
        return np.array(T(Point(*p)).coords[0])

    w = leg_w / s
    body = smooth(PIGLET, n=10)
    ear = Polygon(catmull(PIGLET_EAR, closed=True, n=6)).buffer(0)
    disc = affinity.scale(Point(3.33, -0.13).buffer(1.0, 32), 0.62, 0.92, origin=(3.33, -0.13)).intersection(body.buffer(-0.02))
    lg = []
    for (r, f) in PIGLET_LEGS[legs]:
        r, f = np.array(r, float), np.array(f, float)
        d = unit(f - r)
        lg.append(blade([tuple(r - d * 0.3), tuple((r + f) / 2), tuple(f)], [w, w, w * 1.6], n=3).buffer(0.02))
    tl = Polygon()
    if tail:                                     # an open curl: up off the rump, over, and back down toward it
        th = np.radians(np.linspace(80, 325, 30))
        cx, cy, rr = -3.3, -1.6, 0.74
        pts = [(-2.3, -0.4), (-2.85, -0.8)] + [(cx + rr * np.cos(t), cy + rr * np.sin(t)) for t in th]
        tl = blade(pts, [w] * 3, n=4)
    sil = unary_union([body, ear, tl] + lg).buffer(0.03).buffer(-0.03)
    out = dict(body=T(body), ear=T(ear), disc=T(disc), legs=[T(g) for g in lg], tail=T(tl), sil=T(sil),
               eye=(Tp((1.95, -0.62)), 0.19), nostrils=[Tp((3.15, -0.13)), Tp((3.55, -0.13))], Tp=Tp)
    out["leads"] = [T(disc).exterior]          # (the ear reads from the silhouette; a lead round it left a speck)
    return out


# ---------------------------------------------------------------------------------------------
# painted textures (mm)
# ---------------------------------------------------------------------------------------------
def pig_textures(P, light=(-0.6, -0.8)):
    """Painted glass for Prudence's panes (mm). P is the placed pig. Her hide is clear glass: short bristles
    lying back along the body, thicker on the side away from the light; the inside of the ear and the disc
    are pink (red: vertical lines); the far legs and far ear in shadow."""
    facing = P["facing"]
    back = np.array([-float(facing), 0.0])
    L = unit(light)

    def away(pane, depth=1.1):
        return pane.difference(affinity.translate(pane, L[0] * depth, L[1] * depth))

    def bristles(seed, d, pa=0.95, pb=0.75, ln=0.36, depth=None):
        def f(pane, ctx):
            reg = pane.buffer(-0.2)
            if depth is not None:
                reg = away(pane, depth).buffer(-0.2)
            return strokes(reg, unit(d), pa, pb, ln, seed, curl=0.05, jitter=0.1)
        return f

    def head(pane, ctx):
        return hatch(away(pane, 0.75).buffer(-0.12), 0.32, -35 * facing)

    def ear(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.34, 90)

    def disc(pane, ctx):
        return []

    def leg_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.3, 90 - 20 * facing)

    def hoof(pane, ctx):
        return solid(pane.buffer(0.02))

    def dots(pane, pitch=0.42, r=0.07):
        reg = pane.buffer(-0.17)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.1, y1, pitch * 0.87)):
            for x in np.arange(x0 + (pitch / 2 if j % 2 else 0.0), x1, pitch):
                if reg.contains(Point(x, y)):
                    out.append(LineString(Point(x, y).buffer(r, 8).exterior.coords))
        return out

    blank = lambda pane, ctx: []
    return {"pg_head": head, "pg_snout": blank, "pg_disc": disc, "pg_ear": ear,
            "pg_shoulder": bristles(3, back * 0.5 + [0, 1.0], depth=1.6),
            "pg_barrel": bristles(4, back * 0.6 + [0, 1.0]),
            "pg_ham": bristles(5, back * 0.3 + [0, 1.0], depth=1.6),
            "pg_leg": blank, "pg_leg_far": leg_far, "pg_hoof": hoof,
            "pg_collar": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.3, 90),
            "pg_bell": lambda pane, ctx: dots(pane),
            "pg_bell_rim": lambda pane, ctx: []}


# ---------------------------------------------------------------------------------------------
# the helpers every coin here uses (same as the other saints' common files)
# ---------------------------------------------------------------------------------------------
def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=(), grow=0.0):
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
        vis = clean(vis)
        covered = r["poly"] if covered is None else unary_union([covered, r["poly"]])
        for p in polys(vis):
            if p.area > 1e-5:
                items.append([p, r["role"], {k: v for k, v in r.items() if k in ("leads", "lead_mm")}])

    def small(p):
        return p.area < min_area or p.buffer(-min_w / 2).is_empty

    changed = True
    while changed:
        changed = False
        for i, (p, role, _) in enumerate(items):
            if not small(p) or (role in hard and p.area > 0.25):
                continue
            best, bj = 0.0, None
            for allow_hard in (False, True):
                for j, (q, r2, _) in enumerate(items):
                    if j == i or (r2 in hard and not allow_hard):
                        continue
                    shared = p.buffer(0.03).intersection(q.buffer(0.03)).area
                    if r2 == role:
                        shared *= 3.0
                    if shared > best:
                        best, bj = shared, j
                if bj is not None and best >= 1e-4:
                    break
                if p.area > 1.0:
                    break
            if bj is None or best < 1e-4:
                continue
            items[bj][0] = clean(unary_union([items[bj][0], p.buffer(0.02)]))
            del items[i]
            changed = True
            break
    return [dict({"poly": p.buffer(grow, 4) if grow else p, "role": role}, **extra) for p, role, extra in items]


def seal_field(avail, r=0.3):
    """The free field's hairlines: where the figure comes within ~2r of the frame (or of itself) - a contact with the
    ring or the collar, a sharp notch - the glass left between the leads would be a speck. Returns a scenery region
    that fills those places with solid lead (put it last, on top)."""
    a = shapely.set_precision(avail.buffer(0), 0.001)
    fat = a.buffer(-r, 8).buffer(r + 0.02, 8)
    thin = a.difference(fat).buffer(0)
    thin = unary_union([p for p in polys(thin) if p.area > 0.002]) if not thin.is_empty else thin
    if thin.is_empty:
        return []
    return [{"poly": thin.buffer(0.03, 4), "role": "seal", "leads": lead_fill(thin.buffer(0.01, 4), 0.1)}]


def seal_slivers(sil, leads, lead_w=0.3, outline_w=0.45, min_w=0.3, scale=1.0, regrow=0.1, min_area=2e-3):
    """Extra leads that fill every hairline of glass inside the silhouette: wedge tips where leads meet at
    shallow angles, and slits between leads that nearly touch (they etch as noise)."""
    lw, ow, mw = lead_w / scale, outline_w / scale, min_w / scale
    U = unary_union([sil.boundary.buffer(ow / 2, 8)] +
                    [g.buffer(lw / 2, 8) for l in leads for g in [l.intersection(sil)] if not g.is_empty])
    glass = sil.buffer(-1e-4).difference(U)
    fat = glass.buffer(-mw / 2, 8).buffer(mw / 2 + regrow / scale, 8)
    thin = glass.difference(fat)
    return [LineString(p.exterior.coords) for p in polys(thin) if p.area > min_area]


def lighten(subject, tol=0.006, scenery=True):
    """Thin out the vertices of a finished Subject's parts, leads and scenery (tol ~mm): dense curves otherwise
    give the builder's nested-lead fill so many near-collinear vertices that GEOS can flood a pane solid."""
    sil = unary_union(subject.parts).buffer(0.02, 16).buffer(-0.02, 16)
    subject.parts = [sil.simplify(tol)]
    subject.leads = [l.simplify(tol) for l in subject.leads]
    if subject.scenery is not None and scenery:
        inner = subject.scenery

        def scenery(ctx, fr):
            out = []
            for r in inner(ctx, fr):
                r = dict(r)
                r["poly"] = r["poly"].simplify(tol).buffer(0)
                if "leads" in r:
                    r["leads"] = [l.simplify(tol) for l in r["leads"]]
                out.append(r)
            return out
        subject.scenery = scenery
    return subject
