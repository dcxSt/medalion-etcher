"""Barnabas the Donkey - the shared figure for barnabas-donkey (front) and barnabas-donkey-palms (reverse).

One grey donkey, drawn once: a long head with a big round cheek and a broad pale muzzle, a pale ring
round the eye, very long lancet ears (dark-edged, pale inside), a short upright dark mane, a straight
back, a round rump, slim legs with small dark upright hooves, and a cow's tail with a dark tuft. On his
shoulders the donkey's cross: a dark stripe along the spine crossed by a dark stripe down the shoulder.

Coordinates are design units (about mm on the medallion), facing RIGHT, y down, the ground at y = 0.
The head is built along its own axis (HeadFrame), so each pose can tilt it, and joined to the torso in
ONE continuous outline; legs are tapered limbs ending in hooves; ears, mane and tail are separate
blades. Two poses: "couched" (front: lying down in the road, forelegs stretched out, head raised to
look up) and "walk" (reverse: walking proudly, head high, near foreleg lifted).

`place` maps a built donkey (scale, offset, optional mirror); `donkey_textures` holds the painted glass
(mm) both coins share; `tidy` folds sliver pieces of scenery into their neighbours.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# small geometry helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def cl(pts, n=12):
    """Smooth open line through points."""
    return LineString(catmull(pts, n=n))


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


def clean(g, grid=0.002):
    """Snap to a grid to cure GEOS noding errors, then drop the grid again (SKILL.md gotcha)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), grid), 0)


def side_of(line, dx, dy, big=80):
    """The region on one side of an open line, closed far away along (dx, dy)."""
    c = list(line.coords)
    return Polygon(c + [(c[-1][0] + dx * big, c[-1][1] + dy * big), (c[0][0] + dx * big, c[0][1] + dy * big)]).buffer(0)


class HeadFrame:
    """Points on the head: s along the head (back of the skull -> nose), h above its axis (toward the forehead)."""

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


# ---- the head, in head-frame units -----------------------------------------------------------
# top line: nape -> poll -> a flat forehead -> the long straight nose -> the front of the muzzle
HEAD_TOP = [(-0.75, 0.25), (0.15, 0.95), (1.2, 1.25), (2.4, 1.2), (3.6, 0.98), (4.75, 0.72), (5.65, 0.42),
            (6.25, 0.02)]
# under line: the soft upper lip -> mouth -> chin -> the jaw -> the big round cheek -> throat
HEAD_UNDER = [(6.42, -0.5), (6.3, -1.0), (5.95, -1.3), (5.95, -1.52), (5.5, -1.72), (4.6, -1.74), (3.6, -1.98),
              (2.7, -2.5), (1.85, -2.98), (0.95, -3.12), (0.25, -2.85)]
EYE = (2.15, 0.32)
EYE_RING = 0.72                      # the pale ring round the eye (radius)
NOSTRIL = [(5.25, 0.05), (5.55, -0.12), (5.72, -0.42), (5.55, -0.62)]
MOUTH = [(6.12, -1.32), (5.55, -1.3), (5.05, -1.2)]
# the pale muzzle: everything in front of this line (top line -> chin)
MUZZLE_LINE = [(4.55, 1.6), (4.3, 0.75), (4.05, -0.2), (4.0, -1.1), (4.2, -2.4)]
# the back of the head: from behind the ears, down behind the cheek, to the throat
FACE_LINE = [(-0.65, 2.0), (-0.55, 1.4), (-0.35, 0.4), (-0.15, -0.8), (0.25, -2.0), (0.75, -3.05), (1.1, -3.9)]
EAR_ROOTS = {"near": (0.45, 0.9), "far": (0.95, 1.05)}       # where each ear springs from (head frame)


def ear_shape(root, ang_deg, length, width, bend=0.0, n=28):
    """A long donkey ear: narrow at the root, broadest a third of the way up, drawn to a point.
    root: global point; ang_deg: direction of the ear in page degrees (90 = straight up); bend > 0 curves
    the ear's tip toward the left of its direction of growth (as seen on the page)."""
    a = np.radians(ang_deg)
    d = np.array([np.cos(a), -np.sin(a)])
    nv = np.array([-d[1], d[0]])                    # left of the growth direction on the page (y down)
    t = np.linspace(0, 1, n)
    c = np.asarray(root, float) + np.outer(t * length, d) - np.outer(bend * length * t * t, nv)
    w = width * np.interp(t, [0, 0.12, 0.38, 0.66, 0.86, 1.0], [0.7, 0.88, 1.0, 0.82, 0.45, 0.0])
    tan = np.gradient(c, axis=0)
    tan /= np.linalg.norm(tan, axis=1)[:, None]
    nn = np.c_[-tan[:, 1], tan[:, 0]]
    left, right = c + nn * w[:, None] / 2, c - nn * w[:, None] / 2
    pts = np.vstack([left, right[::-1]])
    ear = Polygon(pts).buffer(0.08).buffer(-0.08)
    # the pale inside of the ear: a lancet down its middle
    wi = w * 0.42
    inner = Polygon(np.vstack([c[2:-4] + nn[2:-4] * wi[2:-4, None] / 2, (c[2:-4] - nn[2:-4] * wi[2:-4, None] / 2)[::-1]]))
    return ear, inner.buffer(0), LineString(c)


def mane_shape(crest, height, tufts):
    """The short upright brush mane along the crest of the neck: crest is a line (poll -> withers) on the
    outline; the mane stands `height` above it in a row of blunt tufts and dips into the neck a little."""
    c = np.asarray(cl(crest, n=10).coords)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    L = s[-1]
    tan = np.gradient(c, axis=0)
    tan /= np.linalg.norm(tan, axis=1)[:, None]
    up = np.c_[-tan[:, 1], tan[:, 0]]               # left-hand normal of poll -> withers (y down) = away from the neck
    ss = np.linspace(0, L, 120)
    cx = np.interp(ss, s, c[:, 0]); cy = np.interp(ss, s, c[:, 1])
    ux = np.interp(ss, s, up[:, 0]); uy = np.interp(ss, s, up[:, 1])
    # height: tapers in at both ends, rippled into tufts
    env = np.clip(np.minimum(ss / 2.0, (L - ss) / 1.4), 0, 1) ** 0.6
    rip = 0.86 + 0.14 * np.cos(2 * np.pi * ss / (L / tufts))
    hgt = height * env * rip
    top = np.c_[cx + ux * hgt, cy + uy * hgt]
    base = np.c_[cx - ux * 0.35, cy - uy * 0.35]
    return Polygon(np.vstack([top, base[::-1]])).buffer(0.05).buffer(-0.05)


def hoof(x, ground, w=1.4, h=0.95, ang=0.0):
    """A small upright donkey hoof standing on y = ground (centre x), tilted by ang (deg, + = toe forward)."""
    g = Polygon([(-w / 2, 0.0), (w / 2 + 0.12, 0.0), (w / 2 - 0.08, -h), (-w / 2 + 0.08, -h)])
    g = affinity.rotate(g, -ang, origin=(0, 0))
    return affinity.translate(g, x, ground)


# ---------------------------------------------------------------------------------------------
# poses (facing right, ground y = 0)
# ---------------------------------------------------------------------------------------------
def fore_leg(x, top, lift=None):
    """Joints and widths of a standing foreleg whose elbow is at (x, top): forearm, bony knee, slim cannon,
    fetlock, short pastern. lift = (dx, dy) moves the knee and everything below it (a lifted leg is given
    explicitly instead)."""
    j = [(x, top), (x + 0.1, top + 0.45 * (-3.4 - top)), (x + 0.15, -3.45), (x + 0.15, -2.95), (x + 0.2, -1.95),
         (x + 0.27, -1.2), (x + 0.38, -0.85)]
    w = [2.45, 1.9, 1.5, 1.08, 0.98, 1.22, 1.02]
    return j, w


def hind_leg(x, top):
    """Joints and widths of a standing hind leg from the stifle at (x, top): gaskin, the hock pointing back,
    cannon, fetlock, pastern."""
    j = [(x, top), (x - 0.55, top + 0.5 * (-3.7 - top)), (x - 1.05, -3.65), (x - 0.95, -3.1), (x - 0.7, -1.95),
         (x - 0.5, -1.2), (x - 0.38, -0.85)]
    w = [3.3, 2.05, 1.5, 1.08, 0.98, 1.22, 1.02]
    return j, w


_ff_j, _ff_w = fore_leg(11.0, -7.2)
_hn_j, _hn_w = hind_leg(2.9, -8.2)
_hf_j, _hf_w = hind_leg(5.0, -7.9)

POSES = {
    # FRONT: Balaam's donkey, lying down in the road and refusing; head raised to look up at the angel,
    # ears pricked toward it, the near foreleg stretched out in front, the far one folded, the near hind
    # folded under the round haunch.
    "couched": dict(
        head=((16.1, -8.88), -3.0),
        # throat -> under the neck -> chest -> forelegs' root -> belly on the ground -> rump
        front=[(16.4, -5.75), (15.85, -4.4), (14.85, -3.1), (13.6, -2.1), (12.3, -1.55)],
        belly=[(10.4, -1.2), (7.6, -1.05), (4.6, -1.1)],
        rear=[(2.2, -1.45), (0.5, -2.25), (-0.3, -3.75), (-0.05, -5.3), (1.0, -6.45)],
        back=[(2.8, -7.1), (5.4, -7.0), (8.0, -7.05), (10.3, -7.55)],
        crest=[(11.95, -8.25), (13.35, -9.0), (14.7, -9.58)],
        ears={"near": (50.0, 4.75, 1.62, -0.02), "far": (38.5, 4.5, 1.5, -0.02)},
        mane=dict(height=1.3, tufts=7),
        eye_look=(0.12, 0.14),
        legs={
            # the near foreleg stretched forward on the ground, hoof upright at the front
            "fore_near": dict(joints=[(12.8, -2.9), (14.5, -1.35), (16.2, -0.72), (16.8, -0.55), (18.2, -0.47),
                                      (19.0, -0.55)],
                              widths=[2.4, 1.75, 1.45, 1.06, 0.98, 1.15], hoof=(19.6, 0.0, 1.3, 0.92, 6.0)),
            # the hind leg folded under him: the hock on the ground below the rump, the cannon lying forward
            # along the ground under the belly to a small upright hoof
            "hind_near": dict(joints=[(2.4, -2.9), (1.35, -1.6), (1.3, -0.62), (2.8, -0.52), (4.8, -0.52),
                                      (6.1, -0.55)],
                              widths=[2.4, 1.6, 1.15, 1.0, 0.98, 1.1], hoof=(6.75, 0.0, 1.2, 0.9, 0.0)),
        },
        haunch=[(5.6, -6.9), (5.75, -4.9), (5.1, -3.2), (4.0, -1.9), (2.9, -0.7)],
        # the tail falls over the haunch (drawn in front of it)
        tail=dict(pts=[(0.75, -6.35), (0.6, -5.3), (0.95, -4.1), (1.65, -3.2)], widths=[1.1, 0.98, 0.92, 0.9],
                  tuft=((1.6, -3.3), 2.0, 1.5, -58.0), front=True),
        shoulder=dict(top=(11.15, -7.8), bottom=(12.3, -3.1), w_top=1.75, w_bot=1.1),
        dorsal=dict(width=1.1),
        belly_line=[(15.3, -3.4), (13.9, -3.05), (11.0, -2.7), (8.0, -2.5), (5.0, -2.6), (3.6, -2.8)],
    ),
    # REVERSE: Palm Sunday, walking proudly into Jerusalem: head high, ears up, near foreleg lifted.
    "walk": dict(
        head=((17.1, -15.3), -50.0),
        under_n=10,                    # (the throat point would double back above the jaw at this tilt)
        face_line=[(-0.65, 2.0), (-0.55, 1.4), (-0.35, 0.4), (-0.15, -0.8), (0.25, -2.0), (0.75, -2.9), (1.6, -3.35)],
        front=[(15.15, -11.85), (15.05, -10.4), (14.45, -8.9), (13.4, -7.45), (12.2, -6.6)],
        belly=[(9.8, -5.75), (7.0, -5.55), (4.6, -5.8)],
        rear=[(2.4, -6.4), (0.6, -7.4), (-0.25, -8.8), (-0.15, -10.3), (0.9, -11.45)],
        back=[(2.8, -11.75), (5.4, -11.45), (8.0, -11.35), (10.3, -11.75)],
        crest=[(12.0, -12.85), (13.6, -14.35), (15.25, -15.55)],
        ears={"near": (82.0, 5.0, 1.62, 0.05), "far": (68.0, 4.75, 1.5, 0.07)},
        mane=dict(height=1.3, tufts=7),
        eye_look=(0.0, 0.0),
        legs={
            # the near foreleg lifted high in a proud step: forearm forward, cannon hanging from the knee
            "fore_near": dict(joints=[(12.3, -7.3), (13.3, -5.8), (14.55, -4.75), (14.6, -4.25), (14.4, -3.2),
                                      (14.2, -2.45), (14.0, -2.1)],
                              widths=[2.5, 1.9, 1.5, 1.08, 0.98, 1.22, 1.02], hoof=(13.85, -1.3, 1.25, 0.9, -28.0)),
            "fore_far": dict(joints=_ff_j, widths=_ff_w, hoof=(_ff_j[-1][0] + 0.1, 0.0, 1.3, 0.9, 0.0)),
            "hind_near": dict(joints=_hn_j, widths=_hn_w, hoof=(_hn_j[-1][0] + 0.1, 0.0, 1.3, 0.9, 0.0)),
            "hind_far": dict(joints=_hf_j, widths=_hf_w, hoof=(_hf_j[-1][0] + 0.1, 0.0, 1.25, 0.9, 0.0)),
        },
        haunch=[(4.6, -11.6), (5.2, -9.4), (4.7, -7.2), (3.8, -5.9)],
        tail=dict(pts=[(0.95, -11.15), (-0.35, -9.85), (-0.75, -8.3), (-0.85, -6.7), (-0.8, -5.4)], widths=[1.1, 0.95, 0.9, 0.88],
                  tuft=((-0.8, -5.2), 2.1, 1.6, -90.0)),
        shoulder=dict(top=(11.2, -11.95), bottom=(12.4, -7.2), w_top=1.75, w_bot=1.1),
        dorsal=dict(width=1.1),
        belly_line=[(12.6, -6.9), (10.4, -6.95), (7.6, -6.75), (5.2, -6.95)],
    ),
}


def tuft_shape(root, length, width, ang_deg):
    """The dark brush at the end of the tail: a teardrop hanging from root along ang_deg (page degrees)."""
    a = np.radians(ang_deg)
    d = np.array([np.cos(a), -np.sin(a)]); nv = np.array([-d[1], d[0]])
    r = np.asarray(root, float)
    P = lambda s, h: tuple(r + d * s + nv * h)
    return smooth([P(-0.1, 0.0), P(0.25, 0.42 * width), P(0.9, 0.5 * width), P(1.55, 0.38 * width),
                   P(length, 0.08 * width), P(length - 0.15, -0.12 * width), P(1.6, -0.42 * width),
                   P(0.9, -0.5 * width), P(0.25, -0.42 * width)], n=8)


def donkey(pose_name, ears=None, head=None, head_scale=1.1):
    """Build the donkey in a pose (facing right). ears/head override the pose's ear angles or head placement.
    Returns a dict of shapes (design units), leads, eyes, details and role(pt) -> one of
    d_head, d_muzzle, d_ear, d_ear_far, d_mane, d_cross, d_neck, d_body, d_haunch, d_belly, d_leg, d_leg_far,
    d_tail, d_tuft."""
    P = POSES[pose_name]
    hb, tilt = head or P["head"]
    H = HeadFrame(hb, tilt, head_scale)
    top = H.pts(HEAD_TOP)
    under = H.pts(HEAD_UNDER[:P.get("under_n", len(HEAD_UNDER))])
    outline = under + P["front"] + P["belly"] + P["rear"] + P["back"] + P["crest"] + top[:-1]
    body = smooth(outline, n=12)

    # ---- ears: the far one behind the near one ----
    E = dict(P["ears"]); E.update(ears or {})
    ear_near, inner_near, axis_near = ear_shape(H(*EAR_ROOTS["near"]), *E["near"])
    ear_far, inner_far, _ = ear_shape(H(*EAR_ROOTS["far"]), *E["far"])
    ear_far = ear_far.difference(ear_near.buffer(0.02))
    ear_far = max(polys(ear_far), key=lambda g: g.area)
    inner_near = inner_near.intersection(ear_near.buffer(-0.25))

    # ---- the mane, along the crest from the poll to the withers ----
    crest_pts = [H(-0.75, 0.25)] + P["crest"][::-1] + [P["back"][-1]]
    mane = mane_shape(crest_pts, P["mane"]["height"], P["mane"]["tufts"]).difference(body.buffer(-0.02))
    mane = max(polys(mane), key=lambda g: g.area)
    mane = mane.difference(ear_near.buffer(0.03)).difference(ear_far.buffer(0.03))
    mane = max(polys(mane), key=lambda g: g.area)

    # ---- legs ----
    legs, hooves = {}, {}
    for name, spec in P["legs"].items():
        g = limb(spec["joints"], spec["widths"])
        hx, hy, hw, hh, ha = spec["hoof"]
        hf = hoof(hx, hy, hw, hh, ha)
        g = unary_union([g, hf]).buffer(0.2).buffer(-0.2)
        legs[name] = g
        hooves[name] = hf.buffer(0.05).intersection(g)
    near_names = [k for k in legs if k.endswith("near")]
    far_names = [k for k in legs if k.endswith("far")]
    near = unary_union([legs[k] for k in near_names])
    far = unary_union([legs[k] for k in far_names]) if far_names else Polygon()

    # ---- tail and tuft ----
    T = P["tail"]
    tail = limb(T["pts"], T["widths"] + [T["widths"][-1]] * (len(T["pts"]) - len(T["widths"])))
    tuft = tuft_shape(*T["tuft"])
    tail = unary_union([tail, tuft]).buffer(0.1).buffer(-0.1)

    sil = unary_union([body, mane, ear_near, ear_far, tail, near, far]).buffer(0.05).buffer(-0.05)
    sil = unary_union([Polygon(p.exterior) for p in polys(sil)]).buffer(0)

    # ---------------- the marking lines ----------------
    edge = sil.exterior.buffer(0.04)
    face_line = cl(H.pts(P.get("face_line", FACE_LINE)), n=12)
    muzzle_line = cl(H.pts(MUZZLE_LINE), n=10)
    # the shoulder stripe: a band from the withers down the shoulder, tapering to a round end
    S = P["shoulder"]
    t0, b0 = np.array(S["top"]), np.array(S["bottom"])
    dv = (b0 - t0) / np.linalg.norm(b0 - t0); nv = np.array([-dv[1], dv[0]])
    over = t0 - dv * 1.2                                        # start above the topline so it ends on the outline
    stripe = smooth([tuple(over + nv * S["w_top"] / 2), tuple(t0 + (b0 - t0) * 0.5 + nv * (S["w_top"] + S["w_bot"]) / 4),
                     tuple(b0 + nv * S["w_bot"] / 2 - dv * 0.25), tuple(b0 + dv * 0.35),
                     tuple(b0 - nv * S["w_bot"] / 2 - dv * 0.25),
                     tuple(t0 + (b0 - t0) * 0.5 - nv * (S["w_top"] + S["w_bot"]) / 4), tuple(over - nv * S["w_top"] / 2)], n=8)
    stripe = stripe.intersection(body)
    # the dorsal stripe: a band under the topline from the withers back to the root of the tail
    back_line = LineString(catmull([tuple(P["tail"]["pts"][0])] + P["rear"][-1:] + P["back"] + [P["crest"][0]], n=12))
    dorsal = back_line.buffer(P["dorsal"]["width"], cap_style="flat").intersection(body)
    dorsal = dorsal.intersection(side_of(LineString([tuple(t0 - dv * 3), tuple(b0 + dv * 3)]), -1, 0))
    cross = clean(unary_union([stripe, dorsal]).intersection(body))
    # the haunch (thigh) line and the pale belly
    haunch_line = cl(P["haunch"], n=10)
    belly_line = cl(P["belly_line"], n=10)

    inner = body.buffer(-0.05)
    leads = [face_line.intersection(body).difference(unary_union([ear_near, ear_far]).buffer(-0.03))
             .difference(mane.buffer(-0.03)),
             muzzle_line.intersection(body),
             cross.exterior.difference(edge),
             haunch_line.intersection(sil).difference(cross.buffer(-0.02)).difference(near.buffer(-0.03)),
             belly_line.intersection(body).difference(side_of(haunch_line, -1, 0)),
             ear_near.exterior, ear_far.exterior.difference(ear_near.buffer(0.02)).difference(body.buffer(-0.03)),
             body.exterior.intersection(ear_far.buffer(0.05)).difference(ear_near.buffer(0.02)),   # head over far ear
             mane.exterior.difference(edge)]
    tail_leads = [tail.exterior.difference(edge), tuft.exterior.intersection(tail).difference(edge)]
    tail_front = P["tail"].get("front", False)
    for k in near_names:
        leads.append(legs[k].exterior.difference(inner).difference(edge))
    for k in far_names:
        leads.append(legs[k].exterior.difference(inner).difference(near.buffer(0.02)).difference(edge))
        leads.append(body.exterior.intersection(legs[k].buffer(0.05)).difference(near).difference(edge))
    leads.append(body.exterior.intersection(near.buffer(0.05)).difference(edge))
    if tail_front:                                   # the tail lies over the body: nothing of the body shows through it
        leads = [l.difference(tail.buffer(-0.03)) for l in leads]
    else:                                            # the tail hangs behind the rump: the rump hides its root
        leads.append(body.exterior.intersection(tail.buffer(0.05)).difference(edge))
        tail_leads = [l.difference(body.buffer(-0.03)) for l in tail_leads]
    leads += tail_leads

    head_zone = side_of(face_line, 1, 0)
    ears = unary_union([ear_near, ear_far])
    muzzle_zone = side_of(muzzle_line, 1, 0)
    neck_zone = side_of(LineString([tuple(t0 - dv * 10), tuple(b0 + dv * 10)]), 1, 0).difference(head_zone)
    hz = side_of(haunch_line, -1, 0)
    belly_zone = side_of(belly_line, 0, 1)

    def role(pt):
        if tuft.buffer(0.02).contains(pt) and (tail_front or not body.contains(pt)):
            return "d_tuft"
        if tail.buffer(0.02).contains(pt) and (tail_front or not body.contains(pt)):
            return "d_tail"
        if ear_far.buffer(0.02).contains(pt) and not body.contains(pt):
            return "d_ear_far"
        if ear_near.buffer(0.02).contains(pt) and not body.contains(pt):
            return "d_ear"
        if mane.buffer(0.02).contains(pt) and not body.buffer(-0.1).contains(pt):
            return "d_mane"
        if far.contains(pt) and not body.buffer(-0.1).contains(pt) and not near.contains(pt):
            return "d_leg_far"
        if near.contains(pt) and not body.buffer(-0.1).contains(pt):
            return "d_leg"
        if cross.buffer(0.02).contains(pt):
            return "d_cross"
        if muzzle_zone.contains(pt):
            return "d_muzzle"
        if head_zone.contains(pt):
            return "d_head"
        if neck_zone.contains(pt):
            return "d_neck"
        if hz.contains(pt):
            return "d_haunch"
        if belly_zone.contains(pt):
            return "d_belly"
        return "d_body"

    lk = P.get("eye_look", (0.0, 0.0))
    eyes = [(H(EYE[0] + lk[0], EYE[1] + lk[1]), 0.27)]
    details = [cl(H.pts(NOSTRIL), n=6), cl(H.pts(MOUTH), n=6)]
    return dict(H=H, body=body, sil=sil, ear_near=ear_near, ear_far=ear_far, ear_inner=inner_near, ear_axis=axis_near,
                mane=mane, legs=legs, hooves=hooves, near=near, far=far, tail=tail, tuft=tuft, cross=cross,
                stripe=stripe, eye_ring=Point(*H(*EYE)).buffer(EYE_RING),
                head_zone=head_zone, muzzle_zone=muzzle_zone, leads=leads, eyes=eyes, details=details, role=role)


def place(D, k=1.0, off=(0.0, 0.0), mirror=False):
    """Map a built donkey: scale by k about the origin (mirror flips x), then shift by off.
    Returns a new dict; its role(pt) takes points in the new frame."""
    sx = -k if mirror else k
    a = [sx, 0, 0, k, off[0], off[1]]
    f = lambda g: affinity.affine_transform(g, a)
    fp = lambda p: (sx * p[0] + off[0], k * p[1] + off[1])
    inv = lambda p: Point((p.x - off[0]) / sx, (p.y - off[1]) / k)
    R = {}
    for key, v in D.items():
        if key in ("leads", "details"):
            R[key] = [f(g) for g in v if not g.is_empty]
        elif key == "eyes":
            R[key] = [(fp(c), r * k) for c, r in v]
        elif key in ("legs", "hooves"):
            R[key] = {n: f(g) for n, g in v.items()}
        elif key == "role":
            R[key] = (lambda role: (lambda pt: role(inv(pt))))(v)
        elif key == "H":
            R["Hp"] = lambda s, h, H=v: fp(H(s, h))
        elif hasattr(v, "geom_type"):
            R[key] = f(v)
    R["k"], R["mirror"], R["fp"], R["f"] = k, mirror, fp, f
    return R


# ---------------------------------------------------------------------------------------------
# angel's wings (after _sergius_dodo_common.py, copied so these coins stand alone)
# ---------------------------------------------------------------------------------------------
def fringe(valleys, depth, n=12, sweep=0.0):
    """A line through `valleys` with a rounded tongue bulging `depth` to the right of the direction of travel
    (as seen on the page, y down) between each pair: sharp valleys, round tips - a row of feather ends.
    sweep (0..0.4) leans each tongue's tip back toward the pair's first valley."""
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


def angel_wing(le, valleys, root, cov, depth=1.0, cov_depth=0.5, sweep=0.25, rake=1.3, skip=1):
    """A great wing: a leading edge `le` (shoulder -> tip), then the trailing edge - flight feathers whose round
    ends bulge out between the `valleys` (tip -> shoulder) - then back along `root`. The coverts are a band along
    the leading edge edged by a row of small round feathers between the `cov` valleys (tip -> shoulder). The flight
    feathers are parted by leads from each valley of the trailing edge up to the coverts, raked toward the tip.
    Returns dict(wing, coverts, partings, cov_edge)."""
    lec = [tuple(p) for p in catmull(le, n=14)]
    L = LineString(lec)
    te = fringe(valleys, depth, sweep=sweep)
    wing = Polygon(lec + te + [tuple(p) for p in root]).buffer(0).buffer(0.12).buffer(-0.12)
    ce = fringe(cov, cov_depth, n=10, sweep=0.2)
    coverts = Polygon(lec + ce).buffer(0).intersection(wing)
    coverts = max(polys(coverts), key=lambda g: g.area)
    partings = []
    ext = wing.exterior
    for v in valleys[skip:-1]:
        v = np.asarray(v, float)
        v = np.array(ext.interpolate(ext.project(Point(*v))).coords[0])
        q = np.array(L.interpolate(max(L.project(Point(*v)) + rake, 0.0)).coords[0])
        mid = (v + q) / 2
        d = q - v
        bow = np.array([d[1], -d[0]]) / np.linalg.norm(d) * 0.25
        ln = LineString(catmull([tuple(v - d / np.linalg.norm(d) * 0.12), tuple(mid + bow), tuple(q)], n=8))
        partings.append(ln.difference(coverts.buffer(-0.05)))
    return dict(wing=wing, coverts=coverts, partings=partings, cov_edge=LineString(ce))


def rim_wing(a_root, a_tip, lead=15.4, cov=13.4, tips=10.6, tip_taper=0.6, n=6, depth=1.0, cov_depth=0.42,
             rake=-5.0, c0=(17.5, 17.5), r_tips=None, root_da=3.0):
    """A great wing arching along the rim of the window (after bovina-ox.py): its leading edge runs on an arc round
    the coin's centre just outside the ring (the frame clips it), gold coverts along it, and long flight feathers
    whose rounded ends face into the picture. a_root -> a_tip in page degrees round c0; the feather ends taper out
    toward the tip (the wing narrows to a point by the collar). mm on the coin. Returns angel_wing's dict."""
    c0 = np.asarray(c0, float)

    def arc_pt(a_deg, r):
        a = np.radians(a_deg)
        return tuple(c0 + r * np.array([np.cos(a), np.sin(a)]))

    def r_tip(t):
        return tips + (lead - tips) * tip_taper * t ** 2.2

    def r_cov(t):
        return cov + (lead - cov) * 0.45 * t ** 2
    sg = np.sign(a_tip - a_root)
    le = [arc_pt(a, lead) for a in np.linspace(a_root, a_tip, 14)]
    tt = np.linspace(1.0, 0.0, n + 1)                          # tip -> root
    rt = r_tips or r_tip
    valleys = [arc_pt(a_root + (a_tip - a_root) * t, rt(t)) for t in tt]
    valleys[0] = arc_pt(a_tip + 0.5 * sg, lead - 0.2)
    tc = np.linspace(0.93, 0.0, n + 2)
    cv = [arc_pt(a_root + (a_tip - a_root) * t, r_cov(t)) for t in tc]
    return angel_wing(le=le, valleys=valleys, root=[arc_pt(a_root - root_da * sg, lead)], cov=cv,
                      depth=depth, cov_depth=cov_depth, sweep=0.2, rake=rake, skip=1)


# ---------------------------------------------------------------------------------------------
# painted glass (mm)
# ---------------------------------------------------------------------------------------------
def hatch(reg, pitch, angle, minlen=0.15):
    if reg is None or reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for kk in np.arange(-R, R, pitch):
        p0 = c + nv * kk - dv * R
        out += flat(LineString([p0, p0 + dv * 2 * R]).intersection(reg))
    return [l for l in out if l.length > minlen]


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


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-0.03)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return out


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12):
    """Short fur strokes on a staggered grid, all lying along d."""
    if reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    out = []
    d = np.asarray(d, float) / np.linalg.norm(d)
    sd = np.array([-d[1], d[0]])
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pb)):
        for x in np.arange(x0 - 0.5 + (pa / 2 if j % 2 else 0), x1 + 0.5, pa):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            ln = length * rng.uniform(0.85, 1.15)
            b = rng.uniform(-curl, curl)
            out += flat(LineString([p + d * ln * t + sd * b * t * t for t in np.linspace(0, 1, 6)]).intersection(reg))
    return [l for l in out if l.length > 0.15]


def donkey_textures(D, facing=1):
    """Painted glass for the donkey's panes (mm), for a placed donkey D (design units = mm on the coin).
    facing = +1 (head to the right) or -1 (head to the left): the coat lies back toward the tail.
    Grey coat = short fur strokes; the cross, mane, tuft and far ear = dark glass (cross-hatch); muzzle,
    eye ring, belly and the inside of the ear = clear; hooves painted solid."""
    back = np.array([-float(facing), 0.0])

    def T(ctx, g):
        return ctx.T(g)

    def with_hooves(lines, pane, ctx):
        hv = unary_union([T(ctx, h) for h in D["hooves"].values()])
        if not pane.buffer(0.02).intersects(hv):
            return lines
        keep = hv.buffer(0.1)
        out = [g for l in lines for g in flat(l.difference(keep))]
        return out + solid(hv.intersection(pane.buffer(0.05)))

    def coat(pane, ctx, d, seed, pa=0.62, pb=0.56, ln=0.48):
        return strokes(pane.buffer(-0.15), d, pa, pb, ln, seed, curl=0.08, jitter=0.1)

    def head(pane, ctx):
        """Grey head: fine strokes back along the face; the pale ring round the eye stays clear."""
        reg = pane.buffer(-0.15).difference(T(ctx, D["eye_ring"]).buffer(0.12))
        out = strokes(reg, back * 0.9 + [0, 0.25], 0.52, 0.46, 0.42, 11, curl=0.06, jitter=0.06)
        out.append(T(ctx, D["eye_ring"]).exterior.intersection(pane.buffer(-0.12)))
        return out

    def neck(pane, ctx):
        return coat(pane, ctx, back * 0.5 + [0, 1.0], 5)

    def body(pane, ctx):
        return coat(pane, ctx, back + [0, 0.3], 3)

    def haunch(pane, ctx):
        return coat(pane, ctx, back * 0.4 + [0, 1.0], 4)

    def belly(pane, ctx):
        return []

    def dark(pane, ctx):
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.27, 45) + hatch(reg, 0.27, -45)

    def leg(pane, ctx):
        return with_hooves(strokes(pane.buffer(-0.15), [0.1 * facing, 1.0], 0.55, 0.62, 0.42, 7, curl=0.04,
                                   jitter=0.06), pane, ctx)

    def leg_far(pane, ctx):
        return with_hooves(hatch(pane.buffer(-0.08), 0.32, 90 - 20 * facing), pane, ctx)

    def ear(pane, ctx):
        """The near ear: grey back, the pale lancet of its inside outlined with a painted line."""
        inner = T(ctx, D["ear_inner"])
        reg = pane.buffer(-0.13).difference(inner.buffer(0.1))
        ax = np.asarray(T(ctx, D["ear_axis"]).coords)
        d = ax[-1] - ax[0]
        out = strokes(reg, d, 0.42, 0.5, 0.4, 13, curl=0.03, jitter=0.05)
        out += flat(inner.exterior.intersection(pane.buffer(-0.1)))
        return out

    def ear_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.3, 90 + 30 * facing)

    def tail(pane, ctx):
        return strokes(pane.buffer(-0.12), [0.0, 1.0], 0.42, 0.46, 0.45, 9, curl=0.05, jitter=0.05)

    blank = lambda pane, ctx: []
    return {"d_head": head, "d_muzzle": blank, "d_ear": ear, "d_ear_far": ear_far, "d_mane": dark, "d_cross": dark,
            "d_neck": neck, "d_body": body, "d_haunch": haunch, "d_belly": belly, "d_leg": leg, "d_leg_far": leg_far,
            "d_tail": tail, "d_tuft": dark}


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares the
    longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role is in
    `hard` keep their exact shape. regions: [{"poly", "role", "leads"?, "lead_mm"?}]. Returns the same form.
    (After the helper in _lupo_wolf_common.py; geometry is snapped and the grid dropped again, per SKILL.md.)"""
    items, covered = [], None
    avail = avail.buffer(0)
    for r in reversed(regions):                       # topmost first: each takes what is still free
        vis = r["poly"].buffer(0).intersection(avail)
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
            items[bj][0] = unary_union([items[bj][0], p.buffer(0.02)]).buffer(0)
            del items[i]
            changed = True
            break
    out = []
    for p, role, lds, lw in items:
        r = {"poly": p, "role": role, "leads": lds}
        if lw:
            r["lead_mm"] = lw
        out.append(r)
    return out
