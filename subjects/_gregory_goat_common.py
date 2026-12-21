"""Gregory the Goat - the shared figure for gregory-goat (front) and gregory-goat-judgement (reverse).

One billy goat, drawn once: a long wedge of a head with a straight nose, a smile and a round eye with a
goat's bar-shaped (rectangular) pupil; a ridged horn sweeping up and back over the neck, drawn in
segments; a pointed beard; a deep shaggy body with a shaggy breech at the back of the thigh; a short
tail held straight up; slim legs with knobbly knees and neat dark cloven hooves (solid lead). The head
is built along its own axis (so each coin can tilt it) and joined to the neck and torso in ONE
continuous outline; horn, ear (optional; both coins leave it off), beard and tail are separate blades.

Coordinates are design units (about mm on the medallion), facing RIGHT, y down, the ground under his
hooves at y = 0. `place` scales, shifts and can mirror the finished figure. Also here: his painted
textures, `ribbon` (a streamer, for the scapegoat's cord), `lead_fill` (small solid-lead shapes), and
the helpers the other saints' common files carry too (`tidy`, `seal_slivers`, `lighten`, `solid`,
`hatch`).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, curve, polys


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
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


def hatch(reg, pitch, angle):
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    if reg.is_empty:
        return []
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    return [LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg) for k in np.arange(-R, R, pitch)]


def lead_fill(g, pitch=0.16):
    """Lines across a small shape, close enough that their leads merge: the shape etches as solid lead (no glass).
    For hooves, knots and other bits too small to be a pane of glass."""
    if g.is_empty:
        return []
    x0, y0, x1, y1 = g.bounds
    out = []
    for y in np.arange(y0 + pitch / 2, y1, pitch):
        seg = LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(g)
        if not seg.is_empty:
            out.append(seg)
    return out + [g.boundary]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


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


# ---------------------------------------------------------------------------------------------
# the head, in head-frame units: a long wedge, flat skull, straight nose, a soft muzzle
# ---------------------------------------------------------------------------------------------
HEAD_TOP = [(-0.6, 0.5), (0.1, 1.0), (1.1, 1.2), (2.15, 1.02), (3.25, 0.62), (4.3, 0.22), (4.9, -0.05)]
HEAD_UNDER = [(5.08, -0.35), (5.0, -0.62), (4.72, -0.74), (4.5, -0.76), (4.32, -0.86), (4.05, -1.02),
              (3.5, -1.08), (2.6, -1.2), (1.6, -1.45), (0.75, -1.65)]
EYE = (1.9, 0.4)                 # the eye's centre (s, h) and radius
EYE_R = 0.52
EAR_ROOT = (0.85, 0.05)
# the near horn's centreline (s, h): up off the crown, then sweeping back over the neck
HORN = [(0.8, 0.85), (0.6, 1.8), (-0.05, 2.62), (-1.0, 3.18), (-2.1, 3.42), (-3.2, 3.3), (-4.05, 2.9)]
HORN_W = [1.42, 1.36, 1.25, 1.14, 1.02, 0.9, 0.78]
FAR_OFF = (1.12, 0.85)           # how far the far horn shows beyond the near one, at its root and its tip
MOUTH = [(4.85, -0.36), (4.45, -0.4), (4.05, -0.34), (3.7, -0.15), (3.5, 0.12)]   # a wide smile, up at the corner
NOSTRIL = [(4.6, 0.1), (4.76, -0.02), (4.75, -0.16)]
BROW = [(1.35, 0.98), (1.9, 1.1), (2.45, 0.96)]
# the back of the head: from behind the horn, behind the jaw, down to the throat
FACE_LINE = [(-0.35, 0.95), (-0.05, 0.0), (0.3, -0.9), (0.6, -1.45), (0.75, -1.65), (1.6, -1.9)]
BEARD_ROOT = ((4.05, -1.0), (2.75, -1.2))    # where the beard hangs from, chin -> jaw (s, h)


def horn_shape(H, far=False, length=1.0, rot=0.0):
    """A horn blade along HORN (head frame). The far horn is the near one moved out to its convex side (up and
    forward), so in profile it shows as a second ridged band along the outer edge of the near horn, a little
    shorter. Returns (polygon, centreline) in design units."""
    c = np.array(HORN, float)
    w = np.array(HORN_W, float)
    if length != 1.0:                                           # a shorter horn: the same curl, scaled about its root
        c = c[0] + (c - c[0]) * length
        w = w[0] + (w - w[0]) * min(1.0, length ** 0.5)
    if rot:                                                      # lean the whole horn back (deg) about its root
        a = np.radians(rot)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        c = c[0] + (c - c[0]) @ R.T
    if far:
        t = np.gradient(c, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        n_out = np.c_[t[:, 1], -t[:, 0]]                       # the convex side of a horn that curls back
        off = np.linspace(FAR_OFF[0], FAR_OFF[1], len(c))
        c = c + n_out * off[:, None]
        m = max(int(round(len(c) * 0.86)), 3)
        c, w = c[:m], w[:m] * 0.92
    pts = [tuple(p) for p in c]
    return limb(H.pts(pts), [x * H.k for x in w], n=10), curve(H.pts(pts), n=10)


def hoof_shape(x, y, w=1.25, h=0.85, ang=0.0):
    """A neat cloven hoof: flat sole on y, a sloped front toe, a rounded heel (toward -x)."""
    g = Polygon([(-w * 0.5, 0.0), (-w * 0.5, -h * 0.7), (-w * 0.36, -h), (w * 0.22, -h), (w * 0.55, 0.0)])
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, y)


def ribbon(pts, w0, w1=None, fork=0.55, n=10, twists=0, pinch=0.5):
    """A streaming ribbon along pts (design units): a band w0 wide (tapering to w1), its free end cut into a
    swallowtail fork `fork` deep. With twists > 0 the band pinches to `pinch` of its width at that many points
    along its length (where it turns over in the wind). Returns (polygon, [cut lines at the twists])."""
    w1 = w0 if w1 is None else w1
    c = catmull(pts, n=n)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    u = seg / seg[-1]
    w = w0 + (w1 - w0) * u
    cuts = []
    if twists:
        at = np.linspace(0, 1, twists + 2)[1:-1]
        for a in at:
            w = w * (1 - (1 - pinch) * np.exp(-((u - a) / 0.07) ** 2))
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    left, right = c + nrm * w[:, None] / 2, c - nrm * w[:, None] / 2
    g = Polygon(np.vstack([left, right[::-1]])).buffer(0)
    if twists:
        for a in at:
            i = int(np.argmin(abs(u - a)))
            cuts.append(LineString([tuple(c[i] + nrm[i] * 2), tuple(c[i] - nrm[i] * 2)]).intersection(g))
    end, d = c[-1], t[-1]
    if fork > 0:
        notch = Polygon([tuple(end + d * 0.3 + nrm[-1] * 0.05), tuple(end - d * fork), tuple(end + d * 0.3 - nrm[-1] * 0.05)])
    elif fork < 0:                                           # an oblique cut across the end
        notch = Polygon([tuple(end + d * 0.4 + nrm[-1] * 3), tuple(end - d * -fork + nrm[-1] * 3 * 0),
                         tuple(end + d * 0.4 - nrm[-1] * 3)])
        notch = Polygon([tuple(end - nrm[-1] * w[-1] * 0.6 + d * 0.05), tuple(end + nrm[-1] * w[-1] * 0.6 - d * -fork),
                         tuple(end + nrm[-1] * w[-1] * 0.6 + d * 2), tuple(end - nrm[-1] * w[-1] * 0.6 + d * 2)])
    else:
        notch = Polygon()
    return g.difference(notch).buffer(0), cuts


def horn_band(horn, axis, d0, d1):
    """The part of a horn between distances d0 and d1 along its axis (a ring of cord wound round it)."""
    def cut(d):
        p = np.array(axis.interpolate(d).coords[0])
        q = np.array(axis.interpolate(d + 0.05).coords[0]) - np.array(axis.interpolate(max(d - 0.05, 0)).coords[0])
        t = q / np.linalg.norm(q)
        nn = np.array([-t[1], t[0]])
        return p, t, nn
    p0, t0, n0 = cut(d0)
    p1, t1, n1 = cut(d1)
    quad = Polygon([tuple(p0 + n0 * 3), tuple(p1 + n1 * 3), tuple(p1 - n1 * 3), tuple(p0 - n0 * 3)]).buffer(0)
    return horn.intersection(quad)


def goat(pose):
    """Build Gregory in a pose (facing right, ground at y = 0). pose keys:
         head=(base_xy, tilt_deg[, scale])     back of the skull and tilt (deg, + = nose up)
         neck=[pts]  the top of the neck, nape -> withers;  throat=[pts]  the front of the neck, down to the chest
         torso=[pts] withers -> back -> croup -> buttock -> thigh -> belly -> brisket (clockwise, facing right)
         fringe=[(x, y, w, h, lean)]  shaggy tufts hanging under the belly/breeches (point down)
         legs={name: {"joints": pts, "widths": ws, "hoof": (x, y, ang)}} for fore_near, fore_far, hind_near, hind_far
         tail=pts of the tail outline (upright flag)
         beard=(tip_xy)     the beard hangs from the chin to this point (screen coordinates)
         ear=(screen angle deg, length, width)
         shoulder_line, thigh_line: LineStrings of the coat's panel leads (clipped to the body)
    Returns shapes (design units), leads, eyes, details and role(pt)."""
    H = HeadFrame(*pose["head"])
    top = H.pts(HEAD_TOP)
    under = H.pts(HEAD_UNDER)
    outline = under + pose["throat"] + pose["torso"] + pose["neck"] + top[:-1]
    body = smooth(outline, n=14)
    tufts = []
    for (x, y, w, ang, ln) in pose.get("fringe", []):
        # a shaggy tuft rooted at (x, y), w wide, pointing at screen angle ang (deg), ln long
        a = np.radians(ang)
        v = np.array([np.cos(a), np.sin(a)]); nn = np.array([-v[1], v[0]])
        b = np.array([x, y])
        tufts.append(Polygon([tuple(b - v * 0.6 + nn * w / 2), tuple(b + v * ln * 0.55 + nn * w * 0.3),
                              tuple(b + v * ln), tuple(b + v * ln * 0.45 - nn * w * 0.32), tuple(b - v * 0.6 - nn * w / 2)]))
    if tufts:
        body = unary_union([body] + tufts).buffer(0.12, 16).buffer(-0.12, 16)

    hl = pose.get("horn_len", 1.0)
    hr = pose.get("horn_rot", 0.0)
    horn_near, horn_axis = horn_shape(H, length=hl, rot=hr)
    if pose.get("far_horn", True):
        horn_far, horn_far_axis = horn_shape(H, far=True, length=hl, rot=hr)
        horn_far = horn_far.difference(horn_near.buffer(0.02))
    else:
        horn_far, horn_far_axis = Polygon(), LineString()

    if pose.get("ear", (165.0, 2.2, 0.95)) is None:
        ear = Polygon()
    else:
        ea, el, ew = pose.get("ear", (165.0, 2.2, 0.95))
        a = np.radians(ea)
        v = np.array([np.cos(a), np.sin(a)]); w = np.array([-v[1], v[0]])
        R = np.asarray(H(*EAR_ROOT))
        L, W = el * H.k, ew * H.k
        ear = Polygon(catmull([tuple(p) for p in [R + w * 0.42 * W, R + v * 0.35 * L + w * 0.5 * W,
                                                   R + v * 0.75 * L + w * 0.35 * W, R + v * L,
                                                   R + v * 0.72 * L - w * 0.3 * W, R + v * 0.3 * L - w * 0.45 * W,
                                                   R - w * 0.42 * W, R - v * 0.2 * L]], closed=True, n=10)).buffer(0)
        head_zone = Polygon(H.pts([(FACE_LINE[0][0], 6)] + FACE_LINE + [(FACE_LINE[-1][0], -6), (9, -6), (9, 6)])).buffer(0)
        ear = ear.difference(head_zone.buffer(0.02))                     # it comes out from behind the cheek

    # the beard: from under the chin, hanging (screen down) to a soft point
    bt = np.asarray(pose["beard"], float)
    c0, c1 = np.asarray(H(*BEARD_ROOT[0])), np.asarray(H(*BEARD_ROOT[1]))
    mid = (c0 + c1) / 2
    up = np.asarray(H(0, 1)) - np.asarray(H(0, 0))
    beard = smooth([tuple(c0 + up * 0.25), tuple(c0 + (bt - c0) * 0.4 + [0.05, 0.0]), tuple(bt + [0.05, -0.15]),
                    tuple(bt), tuple(c1 + (bt - c1) * 0.55 + [-0.05, 0.0]), tuple(c1 + up * 0.1),
                    tuple(mid + up * 0.45)], n=10)

    legs, hooves = {}, {}
    for name, spec in pose["legs"].items():
        g = limb(spec["joints"], spec["widths"])
        if spec.get("hoof", "auto") == "auto":
            # a lifted hoof: hangs off the end of the leg, its sole square to the last stretch of the leg
            j1, j2 = np.asarray(spec["joints"][-2], float), np.asarray(spec["joints"][-1], float)
            d = unit(j2 - j1)
            ha = np.degrees(np.arctan2(-d[0], d[1]))
            hx, hy = j2 + d * 0.55
        else:
            hx, hy, ha = spec["hoof"]
        hoof = hoof_shape(hx, hy, ang=ha)
        g = unary_union([g, hoof.buffer(0.02)]).buffer(0.12).buffer(-0.12)
        legs[name] = g
        hooves[name] = hoof
    tail = smooth(pose["tail"], n=10)

    near = unary_union([legs["fore_near"], legs["hind_near"]])
    far = unary_union([legs["fore_far"], legs["hind_far"]])
    horns = unary_union([horn_near, horn_far])
    sil = unary_union([body, horns, ear, beard, tail] + list(legs.values())).buffer(0.04).buffer(-0.04)

    # ---------------- leads that follow the form ----------------
    inner = body.buffer(-0.05)
    face_line = curve(H.pts(FACE_LINE), n=12).intersection(body)
    leads = [face_line,
             pose["shoulder_line"].intersection(body),
             pose["thigh_line"].intersection(body),
             horn_near.exterior.difference(sil.exterior.buffer(0.03)),
             horn_far.boundary.difference(horn_near.buffer(0.02)).difference(sil.exterior.buffer(0.03)),
             ear.exterior.difference(sil.exterior.buffer(0.03)),
             beard.exterior.difference(sil.exterior.buffer(0.03)),
             tail.exterior.difference(sil.exterior.buffer(0.03))]
    hs = pose.get("horn_ridges", 0.0)
    if hs:                                            # the horn's ridges as leads: a ringed, segmented horn
        L = horn_axis.length
        for d in np.arange(hs, min(L - 0.6 * hs, pose.get("horn_ridge_stop", L)), hs):
            p = np.array(horn_axis.interpolate(d).coords[0])
            q = np.array(horn_axis.interpolate(min(d + 0.05, L)).coords[0]) - np.array(horn_axis.interpolate(d - 0.05).coords[0])
            t = q / np.linalg.norm(q)
            nn = np.array([-t[1], t[0]])
            arc = LineString([tuple(p + nn * x - t * 0.12 * (1 - (x / 1.2) ** 2)) for x in np.linspace(-1.2, 1.2, 9)])
            leads.append(arc.intersection(horn_near).difference(body.buffer(0.02)))
    for k in ("fore_near", "hind_near"):
        ol = legs[k].exterior.difference(inner.difference(legs[k])).difference(sil.exterior.buffer(0.03))
        leads += [g for g in getattr(ol, "geoms", [ol]) if g.length > 0.4]          # (no stubs)
        if pose.get("near_tops", True):          # the belly line carries on across the top of the near legs
            top = body.exterior.intersection(legs[k].buffer(0.05))
            leads += [g for g in getattr(top, "geoms", [top]) if g.length > 0.5]     # (no stubs)
    for k in ("fore_far", "hind_far"):
        top = body.exterior.intersection(legs[k].buffer(0.05)).difference(near)
        leads += [g for g in getattr(top, "geoms", [top]) if g.length > 0.5]          # (no stubs)
        leads.append(legs[k].exterior.difference(inner).difference(near.buffer(0.02)).difference(sil.exterior.buffer(0.03)))
    for k, hoof in hooves.items():
        top = hoof.exterior.intersection(legs[k].buffer(-0.01))
        if k in ("fore_far", "hind_far"):
            top = top.difference(near.buffer(0.03))
        leads.append(top)
        # the hoof itself is solid lead: dark horn, and too small to be a pane of glass
        h = hoof.intersection(legs[k]).buffer(-0.02)
        if k in ("fore_far", "hind_far"):
            h = h.difference(near.buffer(0.03))
        leads += lead_fill(h)
    leads += pose.get("extra_leads", [])

    big = 80

    def side(line, dx, dy):
        """The region on one side (dx = +1 right, -1 left) of a roughly vertical line, its ends run on
        straight up (from the top end) and down (from the bottom end)."""
        c = list(line.coords)
        if c[0][1] > c[-1][1]:
            c = c[::-1]
        return Polygon([(c[0][0], -big)] + c + [(c[-1][0], big), (c[-1][0] + dx * big, big),
                                                 (c[0][0] + dx * big, -big)]).buffer(0)

    head = side(curve(H.pts(FACE_LINE), n=12), 1, 0)
    fore = side(pose["shoulder_line"], 1, 0).difference(head)
    rear = side(pose["thigh_line"], -1, 0)
    hoof_all = unary_union(list(hooves.values()))
    body_in = body.buffer(-0.1)

    def role(pt):
        if hoof_all.buffer(0.02).contains(pt) and not body.contains(pt):
            return "g_hoof"
        if horn_near.buffer(0.02).contains(pt) and not body.contains(pt):
            return "g_horn"
        if horn_far.buffer(0.02).contains(pt) and not body.contains(pt):
            return "g_horn_far"
        if ear.buffer(0.02).contains(pt):
            return "g_ear"
        if beard.buffer(0.02).contains(pt) and not body_in.contains(pt):
            return "g_beard"
        if tail.buffer(0.02).contains(pt) and not body_in.contains(pt):
            return "g_tail"
        if far.contains(pt) and not body_in.contains(pt) and not near.contains(pt):
            return "g_leg_far"
        if near.contains(pt) and not body_in.contains(pt):
            return "g_leg"
        if head.contains(pt):
            return "g_head"
        if fore.contains(pt):
            return "g_neck"
        if rear.contains(pt):
            return "g_haunch"
        if near.contains(pt):
            return "g_leg"
        return "g_flank"

    eye_c = np.asarray(H(*EYE))
    eyes = []
    # a bold smile (three strokes side by side) and a nostril
    details = [curve(H.pts([(s_, h_ + d) for s_, h_ in MOUTH]), n=8) for d in (-0.05, 0.0, 0.05)]
    details += [curve(H.pts(NOSTRIL), n=6)]
    return dict(H=H, body=body, sil=sil, head=head, horn_near=horn_near, horn_far=horn_far, horns=horns,
                horn_axis=horn_axis, horn_far_axis=horn_far_axis, ear=ear, beard=beard, legs=legs, hooves=hooves,
                near=near, far=far, tail=tail, leads=leads, eyes=eyes, details=details, role=role,
                eye_c=eye_c, parts=[body, horns, ear, beard, tail] + list(legs.values()))


def goat_eye(c, r, look=0.0, facing=1, cheer=True):
    """The goat's eye (mm or units, as given): a round eye, a bold horizontal bar pupil (rectangular), and a
    smiling lower lid. look shifts the pupil along the eye (-1 back .. +1 forward), facing = +1 right / -1 left.
    Returns painted lines (the pupil is solid)."""
    c = np.asarray(c, float)
    th = np.linspace(0, 2 * np.pi, 40)
    ring = LineString(np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th)])
    px = c[0] + facing * look * r * 0.32
    pw, ph = r * 1.15, r * 0.5
    pupil = Polygon([(px - pw / 2, c[1] - ph / 2), (px + pw / 2, c[1] - ph / 2), (px + pw / 2, c[1] + ph / 2),
                     (px - pw / 2, c[1] + ph / 2)]).buffer(0.04, join_style=1).intersection(Point(*c).buffer(r * 0.9))
    out = [ring] + solid(pupil, step=0.04)
    if cheer:          # a happy, smiling eye: the lower lid pushed up into a solid crescent under the pupil
        th = np.linspace(np.radians(25), np.radians(155), 16)
        outer = [(c[0] + r * np.cos(t), c[1] + r * np.sin(t)) for t in th]
        inner = [(c[0] + r * np.cos(t), c[1] + r * 0.55 + r * 0.12 * np.sin(t)) for t in th[::-1]]
        out += solid(Polygon(outer + inner).buffer(0), step=0.04)
    return out


def place(G, k=1.0, off=(0.0, 0.0), mirror_x=None):
    """Place a built goat: scale by k, then shift by off; optionally mirror about the vertical line x = mirror_x
    (after placing), so he faces left. Returns a new dict; role(pt) takes points in the new frame."""
    a = [k, 0, 0, k, off[0], off[1]]
    if mirror_x is not None:
        a = [-k, 0, 0, k, 2 * mirror_x - off[0], off[1]]
    f = lambda g: affinity.affine_transform(g, a)
    fp = lambda p: (a[0] * p[0] + a[4], a[3] * p[1] + a[5])
    inv = lambda p: Point((p.x - a[4]) / a[0], (p.y - a[5]) / a[3])
    R = {}
    for key, v in G.items():
        if key in ("leads", "details", "parts"):
            R[key] = [f(g) for g in v]
        elif key == "eyes":
            R[key] = [(fp(c), r * k) for c, r in v]
        elif key in ("legs", "hooves"):
            R[key] = {n: f(g) for n, g in v.items()}
        elif key == "role":
            R[key] = (lambda role: (lambda pt: role(inv(pt))))(v)
        elif key == "H":
            R["Hp"] = lambda s, h, H=v: fp(H(s, h))
        elif key == "eye_c":
            R[key] = np.asarray(fp(v))
        elif hasattr(v, "geom_type"):
            R[key] = f(v)
    R["k"] = k
    R["fp"] = fp
    R["f"] = f
    R["facing"] = -1 if mirror_x is not None else 1
    return R


# ---------------------------------------------------------------------------------------------
# painted textures (mm)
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


def ridges(pane, axis_mm, pitch=0.42, inset=0.1):
    """Horn ridges: short arcs across the horn, square to its axis, every `pitch` mm."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    out = []
    L = axis_mm.length
    for d in np.arange(0.35, L, pitch):
        p = np.array(axis_mm.interpolate(d).coords[0])
        q = np.array(axis_mm.interpolate(min(d + 0.05, L)).coords[0]) - np.array(axis_mm.interpolate(max(d - 0.05, 0)).coords[0])
        if np.linalg.norm(q) < 1e-9:
            continue
        t = q / np.linalg.norm(q)
        n = np.array([-t[1], t[0]])
        # a slight bow toward the root, like the growth rings of a horn
        seg = LineString([p + n * s - t * 0.08 * (1 - (s / 0.8) ** 2) for s in np.linspace(-0.8, 0.8, 7)])
        out.append(seg.intersection(reg))
    return out


def goat_textures(G, facing=1):
    """Painted glass for Gregory's panes (mm). G is the placed goat (for the horn axes). facing = +1 (head to the
    right) or -1 (head to the left): his shaggy coat hangs down and back toward the tail."""
    back = np.array([-float(facing), 0.0])

    def coat(seed, d, pa=0.62, pb=0.6, ln=0.62):
        return lambda pane, ctx: strokes(pane.buffer(-0.16), unit(d), pa, pb, ln, seed, curl=0.14, jitter=0.1)

    def head(pane, ctx):
        """Pale face: a few short strokes along the top of the skull only."""
        return []

    def horn(axis_key):
        def f(pane, ctx):
            return ridges(pane, ctx.T(G[axis_key]))
        return f

    def hoof(pane, ctx):
        return solid(pane.buffer(0.02))

    def beard(pane, ctx):
        return strokes(pane.buffer(-0.1), unit(back * 0.25 + [0, 1.0]), 0.3, 0.42, 0.75, 21, curl=0.1, jitter=0.05)

    def leg_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.32, 90 - 18 * facing)

    def ear(pane, ctx):
        return hatch(pane.buffer(-0.09), 0.3, 0)

    blank = lambda pane, ctx: []
    return {"g_head": head,
            "g_neck": coat(3, back * 0.35 + [0, 1.0]),
            "g_flank": coat(4, back * 0.5 + [0, 1.0]),
            "g_haunch": coat(5, back * 0.25 + [0, 1.0]),
            "g_tail": coat(6, [0, -1.0], 0.4, 0.45, 0.5),
            "g_beard": beard, "g_hoof": hoof, "g_leg": blank, "g_leg_far": leg_far, "g_ear": ear,
            "g_horn": horn("horn_axis"), "g_horn_far": horn("horn_far_axis")}


# ---------------------------------------------------------------------------------------------
# the helpers every coin here uses (same as the other saints' common files)
# ---------------------------------------------------------------------------------------------
def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares
    the longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role
    is in `hard` keep their exact shape: they are never grown or merged away.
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
            items[bj][0] = shapely.set_precision(unary_union([items[bj][0], p.buffer(0.02)]).buffer(0), 0.002)
            del items[i]
            changed = True
            break
    return [dict({"poly": p, "role": role}, **extra) for p, role, extra in items]


def seal_slivers(sil, leads, lead_w=0.3, outline_w=0.45, min_w=0.3, scale=1.0, regrow=0.1):
    """Extra leads that fill every hairline of glass inside the silhouette: wedge tips where leads meet at
    shallow angles, and slits between leads that nearly touch. Such hairlines etch as noise, and they
    trip the builder's nested-lead fill, so they are sealed with lead.
    All in design units; scale = expected mm per unit (to size the lead widths)."""
    lw, ow, mw = lead_w / scale, outline_w / scale, min_w / scale
    U = unary_union([sil.boundary.buffer(ow / 2, 8)] +
                    [g.buffer(lw / 2, 8) for l in leads for g in [l.intersection(sil)] if not g.is_empty])
    glass = sil.buffer(-1e-4).difference(U)
    fat = glass.buffer(-mw / 2, 8).buffer(mw / 2 + regrow / scale, 8)
    thin = glass.difference(fat)
    out = []
    for p in polys(thin):
        if p.area > 2e-3:
            out.append(LineString(p.exterior.coords))
    return out


def lighten(subject, tol=0.006):
    """Thin out the vertices of a finished Subject's parts, leads and scenery (tol in design units, ~mm), so the
    builder's nested-lead fill stays reliable (dense near-collinear vertices can make GEOS flood a pane)."""
    sil = unary_union(subject.parts).buffer(0.02, 16).buffer(-0.02, 16)
    subject.parts = [sil.simplify(tol)]
    subject.leads = [l.simplify(tol) for l in subject.leads]
    if subject.scenery is not None:
        inner = subject.scenery

        def scenery(ctx, fr):
            regs = inner(ctx, fr)
            out = []
            for r in regs:
                r = dict(r)
                r["poly"] = r["poly"].simplify(tol).buffer(0)
                if "leads" in r:
                    r["leads"] = [l.simplify(tol) for l in r["leads"]]
                out.append(r)
            return out
        subject.scenery = scenery
    return subject
