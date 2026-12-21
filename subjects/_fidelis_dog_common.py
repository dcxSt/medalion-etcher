"""Fidelis the Dog - the shared figure for fidelis-dog (front) and fidelis-dog-tobias (reverse).

One scruffy, medium-sized brown-and-white hound (a springer-ish spaniel), drawn once and posed per coin.
What makes him the same character on both coins lives here:
  * the HEAD (built along its own axis, so a coin can tilt it): a domed brow with a clear stop, a square
    muzzle with soft hanging flews, a big round dark nose, an earnest round eye under a raised brow, and the
    long, broad, floppy liver ear hanging from the crown to below the jaw, its tip feathered in soft scallops;
  * the TORSO: a deep chest with a tufted frill, a level back, a gently tucked belly with a tufted fringe
    (`frill`), a round rump with feathered "trousers"; the liver SADDLE patch over his back; the studded
    COLLAR round his neck, half hidden by the ear;
  * the TAIL: a feathered sickle tail carried high (wagging), liver with a white tip;
  * the TEXTURES (`dog_textures`): plain white coat with a fringe of soft fur hanging along the belly,
    liver patches in dense wavy strokes (scruffy), the ear in long wavy hanging feathering, the collar's
    studs, the far legs shaded. Roles are prefixed fd_ so they never collide with the style's role names.

Coordinates are design units (about mm on the medallion), facing RIGHT, y down; `transform` places and can
mirror the finished figure. Also here: small shape helpers, the round loaf the front's dog carries, the
leafy-crown and studs painters, `rim_wing` (an angel's wing along the rim, after
_barnabas_donkey_common.rim_wing, here working on either rim) and `tidy` (folds sliver pieces of scenery
into their neighbours, never snapping to a grid).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# small shape helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    """Closed smooth outline through pts."""
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def curve(pts, n=16):
    """Smooth open line through pts."""
    return LineString(catmull(pts, n=n))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def blade(cl, widths, n=14):
    """A tapered blade along a smooth centreline; widths interpolated along its arc length."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    keep = np.r_[True, np.linalg.norm(seg, axis=1) > 1e-9]
    c = c[keep]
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
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(c)] + [tuple(np.asarray(c) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-0.03)
    while not g.is_empty:
        for p in polys(g):
            out.append(LineString(p.exterior.coords))
            out += [LineString(r.coords) for r in p.interiors]
        g = g.buffer(-step)
    return out


class HeadFrame:
    """Points on the head in profile facing right: s along it (back of the skull -> nose), h above its axis
    (toward the crown). tilt = degrees the nose is raised above the horizontal; k = scale."""

    def __init__(self, base, tilt_deg=0.0, k=1.0):
        a = np.radians(tilt_deg)
        self.base = np.asarray(base, float)
        self.u = np.array([np.cos(a), -np.sin(a)])
        self.n = np.array([-np.sin(a), -np.cos(a)])
        self.k = k

    def __call__(self, s, h):
        return tuple(self.base + self.k * (self.u * s + self.n * h))

    def pts(self, sh):
        return [self(s, h) for s, h in sh]


# ---------------------------------------------------------------------------------------------
# the head (head-frame units)
# ---------------------------------------------------------------------------------------------
# top line: nape -> occiput -> domed crown -> brow -> the stop -> bridge -> the top of the nose
HEAD_TOP = [(-0.9, 0.1), (-0.45, 1.15), (0.45, 1.95), (1.55, 2.3), (2.6, 2.25), (3.3, 1.9), (3.7, 1.3),
            (4.4, 1.02), (5.25, 0.92), (5.9, 0.8)]
# under line: the nose -> a square muzzle -> soft hanging flews -> the lip corner -> the jaw -> the throat
HEAD_UNDER = [(6.35, 0.32), (6.35, -0.3), (6.15, -0.95), (5.75, -1.55), (5.05, -1.8), (4.3, -1.7),
              (3.65, -1.95), (2.75, -2.45), (1.7, -2.95), (0.8, -3.3)]
NOSE = [(5.6, 0.75), (6.1, 0.84), (6.48, 0.55), (6.5, 0.0), (6.18, -0.25), (5.72, -0.1), (5.5, 0.32)]
EYE = (3.0, 0.78)
EYE_R = 0.4
BROW = [(2.3, 1.36), (2.85, 1.58), (3.35, 1.52)]             # the brow, raised toward the stop (earnest)
MOUTH = [(6.1, -1.0), (5.4, -1.2), (4.7, -1.25), (4.15, -1.2)]
EAR_SET = (1.0, 1.15)                 # where the ear hangs from (head frame)
# the long floppy ear in its own frame (x forward, y DOWN, from the ear set; it hangs under gravity, whatever
# the head's tilt): broad, rounded at the top, its tip feathered in soft scallops
EAR = [(0.2, -0.62), (0.95, -0.38), (1.3, 0.6), (1.42, 1.9), (1.4, 3.05), (1.15, 4.0), (0.72, 4.42),
       (0.32, 4.22), (-0.12, 4.55), (-0.58, 4.3), (-1.02, 4.5), (-1.38, 3.95), (-1.55, 2.8), (-1.5, 1.4),
       (-1.15, 0.2), (-0.55, -0.45)]


def frill(pts, amp=0.22, n=4, side=1, sharp=0.6, samples=10):
    """Points along a polyline with n soft rounded tufts bulging to one side (side=+1: to the left of the
    direction of travel in y-down coordinates, i.e. outward for a clockwise outline). For scruffy edges."""
    c = catmull(pts, n=samples)
    seg = np.diff(c, axis=0)
    L = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    t = L / L[-1]
    tang = np.vstack([seg, seg[-1:]])
    tang /= np.linalg.norm(tang, axis=1)[:, None]
    nrm = np.c_[tang[:, 1], -tang[:, 0]] * side
    bump = np.abs(np.sin(np.pi * n * t)) ** sharp
    out = c + nrm * (amp * bump)[:, None]
    return [tuple(p) for p in out[::2]]


def loaf_shape(c, w=3.5, h=2.5, rot=0.0):
    """A round country loaf: a flat-ish base and a high domed crust. c = centre of the base line."""
    pts = [(-w / 2, -0.05), (-w / 2 - 0.08, -h * 0.4), (-w * 0.36, -h * 0.82), (-w * 0.08, -h), (w * 0.2, -h * 0.96),
           (w * 0.4, -h * 0.72), (w / 2 + 0.06, -h * 0.35), (w / 2 - 0.05, -0.02), (w * 0.2, h * 0.08),
           (-w * 0.2, h * 0.08)]
    g = smooth(pts, n=8)
    g = affinity.rotate(g, rot, origin=(0, 0))
    return affinity.translate(g, *c)


def loaf_scores(c, w=3.5, h=2.5, rot=0.0):
    """Three bold diagonal slashes across the crust (thin lenses, etched solid)."""
    out = []
    for x in (-0.95, 0.0, 0.95):
        x0 = x * w / 3.6
        a, b = np.array([x0 - 0.28, -h * 0.3]), np.array([x0 + 0.3, -h * 0.8])
        d = unit(b - a)
        nn = np.array([-d[1], d[0]])
        m = (a + b) / 2
        lens = Polygon([tuple(a), tuple(m + nn * 0.16), tuple(b), tuple(m - nn * 0.16)]).buffer(0.04)
        out.append(lens)
    return [affinity.translate(affinity.rotate(l, rot, origin=(0, 0)), *c) for l in out]


def paw(x, y, length=1.55, ang=0.0):
    """A compact round paw from the side: heel at (x, y) on the ground, toes toward +x."""
    L = length
    g = smooth([(0.0, 0.0), (-0.12, -0.5), (0.15, -0.95), (0.7, -1.08), (L - 0.4, -0.88), (L - 0.02, -0.45),
                (L + 0.02, -0.05), (L - 0.35, 0.03)], n=8)
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, y)


def toe_lines(x, y, length=1.55, ang=0.0):
    L = length
    gs = [LineString([(L - 0.42, 0.0), (L - 0.5, -0.42)]), LineString([(L - 0.85, 0.0), (L - 0.9, -0.38)])]
    return [affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, y) for g in gs]


def dog(pose):
    """Build Fidelis in a pose (facing right). pose keys:
         head=(base_xy, tilt_deg[, scale]);  ear_swing=deg (the ear swings back while he trots)
         torso=dict(front=[...], belly=[...], rear=[...], back=[...]): outline points (design units) from the
               throat round the chest, belly and rump to the withers (frill() makes scruffy edges)
         legs={name: {"joints": pts, "widths": ws[, "paw": (x, y, len, ang)]}} for fore_near, fore_far,
               hind_near, hind_far
         tail=dict(cl=centreline pts, widths=ws, tip=fraction of its length that is white)
         saddle=pts (closed outline of the liver patch on his back; clipped to the body)
         collar=(top_pt, bottom_pt, width): the band across the neck, nape side to throat side
         mouth: "loaf" (carrying bread) / "closed"
    Returns a dict of shapes (design units), leads, eyes, details and role(pt)."""
    H = HeadFrame(*pose["head"])
    top = H.pts(HEAD_TOP)
    under = H.pts(HEAD_UNDER)
    T = pose["torso"]
    outline = under + T["front"] + T["belly"] + T["rear"] + T["back"] + top
    body = smooth(outline, n=10)

    a = np.radians(pose.get("ear_swing", 0.0))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    A = np.array(H(*EAR_SET))
    ear = smooth([tuple(A + H.k * (R @ np.array(p))) for p in EAR], n=10)

    legs = {}
    for name, spec in pose["legs"].items():
        g = blade(spec["joints"], spec["widths"])
        if "paw" in spec:
            g = unary_union([g, paw(*spec["paw"])]).buffer(0.25).buffer(-0.25)
        legs[name] = g
    toes = [t for spec in pose["legs"].values() if "paw" in spec for t in toe_lines(*spec["paw"])]

    tl = pose["tail"]
    tail = blade(tl["cl"], tl["widths"], n=16)
    if tl.get("frill"):
        tail = unary_union([tail, smooth(tl["frill"], n=8)])
    tail = tail.buffer(0.15).buffer(-0.15)
    tail_line = LineString(catmull(tl["cl"], n=16))

    near = unary_union([legs["fore_near"], legs["hind_near"]])
    far = unary_union([legs["fore_far"], legs["hind_far"]])
    sil = unary_union([body, ear, tail] + list(legs.values()))

    # ---------------- leads that follow the form ----------------
    inner = body.buffer(-0.05)
    saddle = smooth(pose["saddle"], n=10).intersection(body).buffer(0)
    col_a, col_b, col_w = pose["collar"]
    ca, cb = np.array(col_a, float), np.array(col_b, float)
    cd = unit(cb - ca)
    cn = np.array([-cd[1], cd[0]])
    collar_mid = LineString([tuple(ca - cd * 2), tuple(cb + cd * 2)])
    collar = Polygon([tuple(ca - cd * 2 + cn * col_w / 2), tuple(cb + cd * 2 + cn * col_w / 2),
                      tuple(cb + cd * 2 - cn * col_w / 2), tuple(ca - cd * 2 - cn * col_w / 2)]
                     ).intersection(body).difference(ear).buffer(0)
    leads = [ear.exterior,
             saddle.exterior.difference(body.exterior.buffer(0.03)).difference(ear.buffer(-0.02)),
             collar.exterior.difference(body.exterior.buffer(0.03)).difference(ear.buffer(0.02))]
    for k in ("fore_near", "hind_near"):
        leads.append(legs[k].exterior.difference(inner))
    for k in ("fore_far", "hind_far"):
        leads.append(legs[k].exterior.difference(inner).difference(near.buffer(0.02)))
        leads.append(body.exterior.intersection(legs[k].buffer(0.05)).difference(near))
    leads.append(body.exterior.intersection(legs["fore_near"].buffer(0.05)))
    leads.append(tail.exterior.difference(inner))
    leads.append(body.exterior.intersection(tail.buffer(0.05)))
    tail_tip = Polygon()
    if tl.get("tip"):
        p = np.array(tail_line.interpolate(1 - tl["tip"], normalized=True).coords[0])
        q = np.array(tail_line.interpolate(1 - tl["tip"] + 0.02, normalized=True).coords[0])
        d = unit(q - p)
        nn = np.array([-d[1], d[0]])
        cut = curve([tuple(p - nn * 2.2 - d * 0.35), tuple(p), tuple(p + nn * 2.2 - d * 0.35)], n=8)
        leads.append(cut.intersection(tail))
        tail_tip = Polygon([tuple(p - nn * 2.2 - d * 0.35), tuple(p), tuple(p + nn * 2.2 - d * 0.35),
                            tuple(p + nn * 2.2 + d * 9), tuple(p - nn * 2.2 + d * 9)]).buffer(0).intersection(tail)
    for key in ("thigh_line", "shoulder_line"):
        if key in pose:
            leads.append(pose[key].intersection(body).difference(saddle.buffer(-0.05)))
    leads += pose.get("extra_leads", [])

    head_zone = Polygon(H.pts([(-0.95, 3), (-0.95, -3.6), (8, -3.6), (8, 3)])).buffer(0)
    legs_only = unary_union(list(legs.values())).difference(body.buffer(-0.1))

    def role(pt):
        if ear.buffer(0.02).contains(pt):
            return "fd_ear"
        if tail.buffer(0.02).contains(pt) and not inner.contains(pt):
            return "fd_tail_tip" if tail_tip.buffer(0.02).contains(pt) else "fd_tail"
        if collar.buffer(0.02).contains(pt):
            return "fd_collar"
        if far.contains(pt) and legs_only.contains(pt) and not near.contains(pt):
            return "fd_leg_far"
        if legs_only.contains(pt):
            return "fd_leg"
        if saddle.contains(pt):
            return "fd_patch"
        if head_zone.contains(pt):
            return "fd_face"
        return "fd_coat"

    nose = smooth(H.pts(NOSE), n=6)
    eyes = [(H(*EYE), EYE_R * H.k)]
    brow = curve(H.pts(BROW), n=8)
    brow_g = brow.buffer(0.1 * H.k, cap_style="round")                  # a bold, raised brow (earnest)
    details = solid(brow_g) + solid(nose)
    if pose.get("mouth", "closed") == "closed":
        details.append(curve(H.pts(MOUTH), n=8))
    details += toes

    return dict(H=H, body=body, sil=sil, ear=ear, legs=legs, near=near, far=far, tail=tail, tail_tip=tail_tip,
                saddle=saddle, collar=collar, collar_mid=collar_mid, leads=leads, eyes=eyes, details=details,
                nose=nose, role=role, head_zone=head_zone)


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


def dots(reg, pitch=0.55, r=0.08, inset=0.18):
    reg = reg.buffer(-inset)
    out = []
    if reg.is_empty:
        return out
    x0, y0, x1, y1 = reg.bounds
    for j, y in enumerate(np.arange(y0, y1, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
            if reg.contains(Point(x, y)):
                out.append(LineString(Point(x, y).buffer(r, 8).exterior.coords))
    return out


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12):
    """Short, gently curved fur strokes on a staggered grid, all lying along d (mm)."""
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


def waves(reg, d, pa, pb, length, seed, amp=0.08, jitter=0.1):
    """Short wavy strokes (scruffy fur) on a staggered grid, lying along d (or d(p) if callable)."""
    if reg is None or reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    out = []
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pb)):
        for x in np.arange(x0 - 0.5 + (pa / 2 if j % 2 else 0), x1 + 0.5, pa):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            dd = unit(d(p) if callable(d) else d)
            sd = np.array([-dd[1], dd[0]])
            ln = length * rng.uniform(0.85, 1.15)
            ph = rng.uniform(0, 2 * np.pi)
            t = np.linspace(0, 1, 9)
            pts = [p + dd * ln * tt + sd * amp * np.sin(2 * np.pi * tt + ph) for tt in t]
            out += flat(LineString(pts).intersection(reg))
    return [g for g in out if g.length > 0.15]


def leaf(c, ang_deg, L, W):
    """A slim pointed leaf (lens), centred at c, pointing along ang_deg."""
    a = np.radians(ang_deg)
    v = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-v[1], v[0]])
    t = np.linspace(-1, 1, 21)
    up = [tuple(np.asarray(c) + v * L / 2 * tt + nv * W / 2 * (1 - tt * tt)) for tt in t]
    dn = [tuple(np.asarray(c) + v * L / 2 * tt - nv * W / 2 * (1 - tt * tt)) for tt in t[::-1]]
    return Polygon(up + dn[1:-1]).buffer(0)


def leaf_crown(pane, seed=0, size=0.95):
    """A dark leafy crown: dark glass crowded with small leaves left clear."""
    reg = pane.buffer(-0.14)
    if reg.is_empty:
        return []
    x0, y0, x1, y1 = pane.bounds
    r2 = np.random.default_rng(seed + int(abs(x0 * 977 + y0 * 31)) % 9999)
    lvs = []
    for i, x in enumerate(np.arange(x0 + 0.2, x1, 0.9 * size)):
        for j, y in enumerate(np.arange(y0 + 0.1 + (0.35 * size if i % 2 else 0), y1, 0.7 * size)):
            cc = np.array([x, y]) + r2.uniform(-0.08, 0.08, 2)
            lf = leaf(cc, (-50 if j % 2 else -130) + r2.uniform(-10, 10), 0.95 * size, 0.5 * size)
            if reg.contains(lf) and not any(lf.buffer(0.1).intersects(o) for o in lvs):
                lvs.append(lf)
    bg = reg.difference(unary_union([l.buffer(0.12) for l in lvs])) if lvs else reg
    return [l.exterior for l in lvs] + hatch(bg, 0.34, 45) + hatch(bg, 0.34, -45)


def studs(pane, pitch=0.62, r=0.13):
    """A row of small round studs along the long axis of a band-shaped pane."""
    reg = pane.buffer(-0.12)
    if reg.is_empty:
        return []
    mrr = np.array(pane.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = mrr[1] - mrr[0], mrr[2] - mrr[1]
    if np.linalg.norm(e1) < np.linalg.norm(e2):
        a, b = (mrr[0] + mrr[1]) / 2, (mrr[2] + mrr[3]) / 2
    else:
        a, b = (mrr[1] + mrr[2]) / 2, (mrr[3] + mrr[0]) / 2
    axis = LineString([tuple(a), tuple(b)])
    out = []
    for d in np.arange(pitch / 2, axis.length, pitch):
        q = axis.interpolate(d)
        if reg.contains(q.buffer(r)):
            out.append(LineString(q.buffer(r, 10).exterior.coords))
    return out


def dog_textures(facing=1):
    """Painted glass for Fidelis's panes. facing = +1 (head to the right) or -1: the fur lies back toward
    the tail. Roles are prefixed fd_ so they never collide with the style's role names."""
    back = np.array([-float(facing), 0.0])

    def coat(pane, ctx):
        """White coat: plain glass, with a fringe of soft fur strokes hanging along the lower edge only."""
        low = pane.difference(affinity.translate(pane, 0.0, -1.15)).buffer(-0.16)
        return [l for l in strokes(low, unit(back * 0.45 + [0, 1.0]), 0.5, 0.55, 0.5, 3, curl=0.14, jitter=0.06)
                if l.length > 0.3]

    def face(pane, ctx):
        return []

    def patch(pane, ctx):
        """The liver patches: dense wavy fur lying back."""
        return waves(pane.buffer(-0.12), unit(back + [0, 0.25]), 0.42, 0.3, 0.62, 5, amp=0.07, jitter=0.06)

    def ear(pane, ctx):
        """The long ear: wavy feathering hanging down it."""
        return waves(pane.buffer(-0.12), unit([0.12 * facing, 1.0]), 0.36, 0.55, 0.9, 7, amp=0.08, jitter=0.05)

    def tail(pane, ctx):
        return waves(pane.buffer(-0.12), unit(back * 0.4 + [0, 1.0]), 0.36, 0.42, 0.7, 11, amp=0.07, jitter=0.05)

    def leg(pane, ctx):
        return []

    def leg_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.32, 90 - 20 * facing)

    def collar(pane, ctx):
        """The red collar, studded."""
        return studs(pane)

    blank = lambda pane, ctx: []
    return {"fd_coat": coat, "fd_face": face, "fd_patch": patch, "fd_ear": ear, "fd_tail": tail,
            "fd_tail_tip": blank, "fd_leg": leg, "fd_leg_far": leg_far, "fd_collar": collar}


# ---------------------------------------------------------------------------------------------
# an angel's great wing along the rim of the window (after _barnabas_donkey_common.rim_wing)
# ---------------------------------------------------------------------------------------------
def fringe(valleys, depth, n=12, sweep=0.0):
    """A line through `valleys` with a rounded tongue bulging `depth` to the right of the direction of travel
    (y down) between each pair: sharp valleys, round tips - a row of feather ends."""
    pts = []
    for (x0, y0), (x1, y1) in zip(valleys[:-1], valleys[1:]):
        a, b = np.array([x0, y0]), np.array([x1, y1])
        d = b - a
        out = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        t = np.linspace(0, 1, n)
        tt = t - sweep * np.sin(np.pi * t)
        seg = a + np.outer(tt, d) + np.outer(np.sin(np.pi * t) ** 0.6, out * depth)
        pts += [tuple(p) for p in (seg if not pts else seg[1:])]
    return pts


def rim_wing(a_root, a_tip, lead=15.4, cov=13.4, r_tips=None, n=7, depth=0.9, cov_depth=0.42, rake=-3.0,
             c0=(17.5, 17.5), root_da=0.0):
    """A great wing arching along the rim: its leading edge on an arc round c0 just outside the ring (the frame
    clips it), small round coverts along it, and long flight feathers whose rounded ends face into the picture.
    a_root -> a_tip in page degrees; r_tips(t) gives the radius of the feather valleys from root (t=0) to tip
    (t=1). Returns dict(wing, coverts, partings, cov_edge) in mm."""
    c0 = np.asarray(c0, float)

    def arc_pt(a_deg, r):
        a = np.radians(a_deg)
        return tuple(c0 + r * np.array([np.cos(a), np.sin(a)]))

    sg = np.sign(a_tip - a_root)
    le = [arc_pt(a, lead) for a in np.linspace(a_root, a_tip, 14)]
    tt = np.linspace(1.0, 0.0, n + 1)
    valleys = [arc_pt(a_root + (a_tip - a_root) * t, r_tips(t)) for t in tt]
    valleys[0] = arc_pt(a_tip + 0.5 * sg, lead - 0.2)
    tc = np.linspace(0.93, 0.0, n + 2)
    cv = [arc_pt(a_root + (a_tip - a_root) * t, cov + (lead - cov) * 0.45 * t ** 2) for t in tc]
    lec = [tuple(p) for p in catmull(le, n=14)]
    L = LineString(lec)
    te = fringe(valleys, -sg * depth, sweep=0.2)        # the feather ends bulge inward, on either rim
    root = [arc_pt(a_root - root_da * sg, lead)]
    wing = Polygon(lec + te + root).buffer(0).buffer(0.12).buffer(-0.12)
    ce = fringe(cv, -sg * cov_depth, n=10, sweep=0.2)
    coverts = Polygon(lec + ce).buffer(0).intersection(wing)
    coverts = max(polys(coverts), key=lambda g: g.area)
    partings = []
    ext = wing.exterior
    for v in valleys[1:-1]:
        v = np.asarray(v, float)
        v = np.array(ext.interpolate(ext.project(Point(*v))).coords[0])
        q = np.array(L.interpolate(max(L.project(Point(*v)) + rake, 0.0)).coords[0])
        mid = (v + q) / 2
        d = q - v
        bow = np.array([d[1], -d[0]]) / np.linalg.norm(d) * 0.25 * -sg
        ln = LineString(catmull([tuple(v - d / np.linalg.norm(d) * 0.12), tuple(mid + bow), tuple(q)], n=8))
        partings.append(ln.difference(coverts.buffer(-0.05)))
    return dict(wing=wing, coverts=coverts, partings=partings, cov_edge=LineString(ce), valleys=valleys)


def transform(D, k=1.0, off=(0.0, 0.0), mirror_x=None):
    """Place a built dog: scale by k about the origin, shift by off; optionally mirror about x = mirror_x
    (after placing), so he faces left. Returns a new dict whose role(pt) takes points in the new frame."""
    a = [k, 0, 0, k, off[0], off[1]]
    if mirror_x is not None:
        a = [-k, 0, 0, k, 2 * mirror_x - off[0], off[1]]
    f = lambda g: affinity.affine_transform(g, a)
    fp = lambda p: (a[0] * p[0] + a[4], a[3] * p[1] + a[5])
    inv = lambda p: Point((p.x - a[4]) / a[0], (p.y - a[5]) / a[3])
    R = {}
    for key, v in D.items():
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
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbour it shares the longest
    edge with (preferring the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape. Never snaps to a grid (see _hubert_stag_common.tidy). Returns [{"poly","role","leads"}]."""
    items = []
    covered = None
    for r in reversed(regions):
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = vis.buffer(0)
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
            items[bj][0] = unary_union([items[bj][0], p.buffer(0.03)]).intersection(avail).buffer(0)
            items[bj][2] = items[bj][2] + items[i][2]
            del items[i]
            changed = True
            break
    out = []
    for p, role, lds, lw in items:
        for pp in polys(p):
            if pp.area > 0.005:
                r = {"poly": pp, "role": role, "leads": lds}
                if lw:
                    r["lead_mm"] = lw
                out.append(r)
    return out
