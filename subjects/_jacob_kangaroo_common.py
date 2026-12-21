"""Jacob the Kangaroo - the shared kangaroo for both sides of the coin.

Both coins draw the same red kangaroo from here, so he is the same character on each side: the
deer-like head with its long blunt muzzle, big dark eye and two long upright ears; the slender
neck and narrow chest; the pale front with its pouch; the huge round haunch; the long hind foot;
the short forearms; and the long, thick tail he leans on like a third leg.

kangaroo(pose, at, s) returns him in millimetres on the coin, facing right, y down.
The torso (one continuous outline: crown, muzzle, throat, chest, belly, haunch, rump, back) is
drawn once, upright, in a body frame; each pose leans it about the hip, nods the head, and gives
its own arms, hind leg and tail. The head is drawn in a head frame (origin at the back of the
skull, s toward the nose, h toward the throat).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, unary_union

from medallion_lib import catmull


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


def merged(g):
    """Join touching line pieces into as few lines as possible."""
    g = unary_union(g)
    return g if g.geom_type == "LineString" or g.is_empty else linemerge(g)


def biggest(g):
    return max(getattr(g, "geoms", [g]), key=lambda q: q.area)


class Frame:
    """Local frame: s along the axis (tilted tilt_deg above +x), h at right angles to it (down when level)."""

    def __init__(self, base, tilt_deg, scale=1.0):
        a = np.radians(tilt_deg)
        self.b = np.asarray(base, float)
        self.k = scale
        self.u = np.array([np.cos(a), -np.sin(a)])
        self.n = np.array([-self.u[1], self.u[0]])

    def p(self, s, h):
        return self.b + self.k * (s * self.u + h * self.n)

    def __call__(self, pts):
        return [tuple(self.p(s, h)) for s, h in pts]


def rot(pts, c, deg):
    """Turn points about c by deg; positive turns clockwise on the page (y down): a forward lean."""
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(c, float)
    return [tuple(c + R @ (np.asarray(p, float) - c)) for p in pts]


# ---------------------------------------------------------------- the head (head frame)
# origin at the back of the skull between the ears; s toward the nose, h toward the throat.
# Domed crown, a long muzzle tapering to a blunt, rounded nose, a soft chin and jaw.
HEAD_OUT = [(-0.6, -0.65), (0.25, -1.18), (1.25, -1.33), (2.2, -1.12), (3.1, -0.9), (3.9, -0.74), (4.5, -0.55),
            (4.78, -0.15), (4.75, 0.38), (4.45, 0.8), (3.8, 0.98), (2.9, 1.08), (1.95, 1.27), (1.1, 1.45)]
NAPE = (-1.05, 0.5)
EYE = (1.55, -0.38)
NOSE = (4.42, -0.12)
MOUTH = [(4.45, 0.68), (3.95, 0.78), (3.45, 0.74)]
HALO_C, HALO_R = (-1.1, -0.55), 3.35          # his halo, in the head frame
# ears: centreline from the root on the crown to the tip, and the widths along it
EAR_NEAR = dict(cl=[(0.05, -0.95), (-0.08, -2.45), (-0.52, -3.9), (-1.12, -5.0)], w=[1.45, 1.95, 1.5, 0.42])
EAR_FAR = dict(cl=[(-0.7, -0.6), (-1.3, -1.95), (-2.05, -3.2), (-2.9, -4.15)], w=[1.3, 1.7, 1.3, 0.36])

# ---------------------------------------------------------------- the torso (body frame, upright)
# Standing tall, the sole of his foot on y = 0. HIP is the centre of the haunch, the point he leans about.
HIP = (0.2, -3.9)
HEAD_AT, HEAD_TILT = (1.1, -13.0), -8.0
HEAD_S = 1.15                 # the head (and ears) a little large, so the face reads at 35 mm
# where the head meets the neck: a soft line from behind the ears round under the jaw (head frame)
NECK = [(-1.7, -0.95), (-1.15, -0.35), (-0.55, 0.45), (0.3, 1.05), (1.05, 1.75), (1.3, 2.4)]
# throat -> neck -> chest -> belly -> groin -> knee -> under the haunch -> back of the haunch -> rump -> back
# -> shoulders (the head's outline closes it, nape to throat)
TORSO = [(2.15, -10.85), (2.45, -9.75), (2.85, -8.4), (3.3, -6.8), (3.7, -5.05), (3.8, -3.45), (3.4, -2.15),
         (2.45, -1.25), (1.0, -0.9), (-0.6, -1.05), (-2.0, -1.65), (-2.9, -2.85), (-3.2, -4.35), (-3.0, -6.1),
         (-2.35, -7.9), (-1.4, -9.55), (-0.55, -10.85)]
# the pale front: from under the jaw down the throat and chest to the groin
FRONT = [(1.05, -13.0), (1.15, -11.9), (1.3, -10.35), (1.6, -8.55), (1.9, -6.65), (2.1, -4.95), (2.3, -3.6),
         (2.7, -2.6)]
# the pouch's opening, a smile across the lower belly
POUCH = [(2.0, -5.15), (2.85, -4.75), (4.3, -4.6)]
# the haunch: an arc from the groin up round the thigh and out through the rump
HAUNCH = [(3.75, -1.85), (3.35, -2.35), (2.55, -3.95), (1.05, -5.0), (-0.85, -5.25), (-2.5, -4.65), (-3.8, -3.75)]


POSES = {
    # on the ladder (the front): standing tall on a rung (y = 0) with his long foot along it, leaning back a
    # little and looking up the ladder, forepaws reaching for the rail, tail down behind him
    "climb": dict(
        lean=-8.0, hip=(0.0, -3.9), nod=8.0, ears=-18.0,
        leg=[(2.7, -1.9), (2.4, -1.1), (3.0, -0.85), (4.4, -0.75), (5.15, -0.55), (5.2, -0.1), (4.6, 0.0),
             (2.6, 0.0), (0.3, 0.0), (-1.45, -0.05), (-1.75, -0.55), (-1.0, -1.5)],
        # the tail sweeps down behind his heel and plants its tip on the ground below: a third leg
        tail=dict(cl=[(-2.5, -2.9), (-3.2, -1.5), (-3.05, 0.2), (-2.35, 1.55), (-1.05, 2.3)],
                  w=[2.75, 2.5, 2.25, 1.95, 1.5]),
        arms=[dict(cl=[(1.35, -9.0), (2.75, -9.9), (3.65, -11.35)], w=[1.25, 0.95, 0.8]),
              dict(cl=[(1.85, -8.0), (3.45, -8.65), (4.5, -9.9)], w=[1.25, 0.95, 0.8])],
    ),
    # boxing (the reverse): standing tall, leaning back a little on his tail, gloves up - a jab out in front at
    # chin height and the other glove guarding his chest
    "box": dict(
        lean=-5.0, hip=HIP, nod=-4.0, ears=20.0, ear_far=7.0, halo=((-1.3, 0.1), 2.7),
        leg=[(2.7, -1.9), (2.4, -1.1), (3.0, -0.85), (4.4, -0.75), (5.15, -0.55), (5.2, -0.1), (4.6, 0.0),
             (2.6, 0.0), (0.3, 0.0), (-1.45, -0.05), (-1.75, -0.55), (-1.0, -1.5)],
        # his tail swings down behind him and its tip rests on the stone behind his heel: a third leg
        tail=dict(cl=[(-2.5, -2.9), (-3.15, -1.75), (-3.0, -0.45), (-2.3, 0.5), (-1.25, 0.85)],
                  w=[2.75, 2.35, 2.0, 1.55, 1.1]),
        arms=[dict(cl=[(1.5, -9.7), (3.3, -9.95), (5.2, -10.0)], w=[1.25, 1.0, 0.85]),
              dict(cl=[(2.25, -7.85), (3.35, -7.55), (4.05, -8.15)], w=[1.25, 1.0, 0.85])],
        # boxing gloves (centre, radius) on the ends of the arms, the jab first
        gloves=[((6.05, -10.05), 1.0), ((4.55, -8.05), 0.95)],
    ),
}


def kangaroo(pose="box", at=(0.0, 0.0), s=1.0, flip=False):
    """Jacob in medallion mm: parts, leads, zones (for role_of) and marks (eye, nose, mouth).
    The pose's local frame (the foot's contact at y = 0, hero ~16 tall) is scaled by s and moved to `at`."""
    P = POSES[pose]
    lean, hip = P["lean"], np.asarray(P["hip"], float)
    shift = hip - np.asarray(HIP)

    def place(pts):                                   # upright body frame -> pose frame
        return [tuple(np.asarray(q) + shift) for q in rot(pts, HIP, lean)]

    hb = place([HEAD_AT])[0]
    # the head is scaled and nodded about the top of the neck (between nape and throat), so it stays on the neck
    H0 = Frame(hb, HEAD_TILT - lean)
    neck_top0 = np.mean([H0.p(*NAPE), H0.p(0.85, 1.4)], axis=0)
    H = Frame(hb, HEAD_TILT - lean + P["nod"], HEAD_S)
    neck_top = np.mean([H.p(*NAPE), H.p(0.85, 1.4)], axis=0)
    H = Frame(np.asarray(hb) + (neck_top0 - neck_top), HEAD_TILT - lean + P["nod"], HEAD_S)

    body = smooth(H(HEAD_OUT) + place(TORSO) + H([NAPE]), n=16)
    leg = smooth(P["leg"], n=8)
    tail = unary_union([blade(P["tail"]["cl"], P["tail"]["w"], n=14),
                        Point(*P["tail"]["cl"][-1]).buffer(P["tail"]["w"][-1] / 2, 16)])
    def ear(E, extra=0.0):                            # swept back by the pose's `ears` (deg) about its root
        cl = rot(H(E["cl"]), H(E["cl"])[0], -P.get("ears", 0.0) - extra)
        w = [x * HEAD_S for x in E["w"]]
        return unary_union([blade(cl, w, n=10), Point(*cl[-1]).buffer(w[-1] / 2, 12)]).buffer(0.1).buffer(-0.1)

    ear_n = ear(EAR_NEAR)
    ear_f = ear(EAR_FAR, P.get("ear_far", 0.0))      # the far ear can splay further back, so the two make a V
    neck = curve(H(NECK), n=8)
    arms = [unary_union([blade(a["cl"], a["w"], n=8), Point(*a["cl"][0]).buffer(a["w"][0] / 2, 20),
                         Point(*a["cl"][-1]).buffer(a["w"][-1] / 2 + 0.05, 20)]).buffer(0.12).buffer(-0.12)
            for a in P["arms"]]

    # body + tail + leg as one piece, with soft fillets where the tail and the leg leave the haunch
    trunk = unary_union([body, tail, leg]).buffer(0.25).buffer(-0.25)
    trunk = unary_union([Polygon(g.exterior) for g in getattr(trunk, "geoms", [trunk])])   # no pinholes
    parts = {"trunk": trunk, "ear_n": ear_n, "ear_f": biggest(ear_f.difference(ear_n.buffer(0.02)))}
    for i, a in enumerate(arms):
        parts[f"arm{i}"] = a
    gloves = []
    for i, (gc, gr) in enumerate(P.get("gloves", [])):
        # a round mitt, a little squared off toward the wrist, with a cuff band
        g = smooth([(gc[0] + gr * np.cos(t), gc[1] + gr * 0.92 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 13)[:-1]], n=6)
        gloves.append(g)
        parts[f"glove{i}"] = g

    nk0 = list(curve(H(NECK), n=8).coords)
    head_cut = Polygon(nk0 + [tuple(H.p(6, 3)), tuple(H.p(6, -6)), tuple(H.p(-3, -6))]).buffer(0)
    haunch = curve(place(HAUNCH), n=10)
    hz = list(haunch.coords)
    below_haunch = Polygon(hz + [(hz[-1][0], 9), (hz[0][0] + 3, 9)]).buffer(0)
    # the pale front starts on the jaw line and ends on the haunch arc
    front = curve(place(FRONT), n=10).difference(head_cut).difference(below_haunch)
    front = max(getattr(front, "geoms", [front]), key=lambda g: g.length)
    pouch = curve(place(POUCH), n=8)
    inner = body.buffer(-0.05)
    over = unary_union(arms + gloves).buffer(0.01) if arms else Polygon()
    leads = [merged(front.difference(over)), pouch, haunch, merged(neck.intersection(trunk).difference(over)),
             # the rump and the underside of the haunch, where the tail and the leg tuck in under it
             merged(body.exterior.intersection(trunk.buffer(-0.03)).intersection(unary_union([tail, leg]).buffer(1.0))),
             ear_n.exterior.difference(inner), body.exterior.intersection(ear_n.buffer(0.05)),   # crown under the ear
             ear_f.exterior.difference(ear_n.buffer(0.02)).difference(inner),
             body.exterior.intersection(ear_f.buffer(0.05)).difference(ear_n.buffer(-0.02))]   # crown under it
    leads += [a.exterior.difference(unary_union(gloves).buffer(0.02)) if gloves else a.exterior for a in arms]
    leads += [g.exterior for g in gloves]

    # zones (for role_of)
    fr = list(front.coords)
    away = np.array([np.cos(np.radians(-lean)), np.sin(np.radians(lean))]) * 12
    pale = Polygon(fr + [tuple(np.asarray(fr[-1]) + away), tuple(np.asarray(fr[0]) + away)]).buffer(0).intersection(body)
    nk = list(neck.coords)
    head = Polygon(nk + [tuple(H.p(6, 3)), tuple(H.p(6, -6)), tuple(H.p(-3, -6))]).buffer(0).intersection(body)
    thigh = below_haunch.intersection(body)
    zones = {"pale": pale.difference(head), "head": head, "thigh": thigh, "tail": tail.difference(body),
             "leg": leg.difference(body), "ear_n": ear_n, "ear_f": ear_f.difference(ear_n),
             "arms": unary_union(arms).difference(unary_union(gloves)) if gloves else unary_union(arms),
             "gloves": unary_union(gloves) if gloves else Polygon(), "body": body}
    marks = {"eye": (tuple(H.p(*EYE)), 0.36 * HEAD_S), "nose": (tuple(H.p(*NOSE)), 0.33 * HEAD_S),
             "mouth": curve(H(MOUTH), n=6)}
    hc_, hr_ = P.get("halo", (HALO_C, HALO_R))
    marks["halo"] = (tuple(H.p(*hc_)), hr_ * HEAD_S)

    # place: local -> mm
    def T(g):
        g = affinity.scale(g, -1 if flip else 1, 1, origin=(0, 0))
        return affinity.affine_transform(g, [s, 0, 0, s, at[0], at[1]])

    def Tp(p):
        return (at[0] + s * (-p[0] if flip else p[0]), at[1] + s * p[1])

    return {"parts": {k: T(v) for k, v in parts.items()},
            "leads": [T(l) for l in leads if not l.is_empty],
            "zones": {k: T(v) for k, v in zones.items()},
            "facing": -1 if flip else 1,
            "marks": {"eye": (Tp(marks["eye"][0]), marks["eye"][1] * s), "nose": (Tp(marks["nose"][0]), marks["nose"][1] * s),
                      "mouth": T(marks["mouth"]), "halo": (Tp(marks["halo"][0]), marks["halo"][1] * s)},
            "T": T, "Tp": Tp, "H": H}


# ---------------------------------------------------------------------------------------------
# his glass: the same on both coins. role(K, pt) names a pane; textures(K) paints it (mm).
# A red kangaroo: pale glass with short painted fur strokes lying down his back, haunch and tail;
# the chest, belly and face are pale; the near ear is pale, the far one (behind) darker.
# ---------------------------------------------------------------------------------------------
def role(K, pt):
    """Texture name for a pane of Jacob (pt in the same units as K), or None if pt is not his."""
    Z = K["zones"]
    for name in ("gloves", "arms", "ear_n", "ear_f", "head", "pale", "leg", "tail", "thigh", "body"):
        if Z[name].buffer(0.02).contains(pt):
            return "k_" + name
    return None


def strokes(reg, d, pa, pb, length, seed, curl=0.12, jitter=0.1):
    """Short fur strokes on a staggered grid, all lying along d (mm)."""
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
    if reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    return [LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg) for k in np.arange(-R, R, pitch)]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def textures(K):
    """Painted glass for Jacob's panes (mm), keyed by the names role() returns."""
    back = np.array([-float(K["facing"]), 0.0])
    eye_c, eye_r = K["marks"]["eye"]

    def body(pane, ctx):
        return strokes(pane.buffer(-0.14), unit(back * 0.3 + [0, 1.0]), 0.6, 0.56, 0.5, 3)

    def thigh(pane, ctx):
        return strokes(pane.buffer(-0.14), unit(back * 0.55 + [0, 1.0]), 0.6, 0.56, 0.5, 4)

    def tail(pane, ctx):
        return strokes(pane.buffer(-0.12), unit(back * 0.4 + [0, 1.0]), 0.5, 0.5, 0.5, 7)

    def leg(pane, ctx):
        return strokes(pane.buffer(-0.12), unit(-back * 1.0 + [0, 0.3]), 0.55, 0.45, 0.45, 8)

    def head(pane, ctx):
        """Fur on the crown and behind the eye; a clear ring round the eye; the muzzle stays pale."""
        reg = pane.buffer(-0.14).difference(Point(*ctx.Tp([eye_c])[0]).buffer(eye_r * ctx.k + 0.35))
        return strokes(reg, unit(back + [0, 0.45]), 0.55, 0.45, 0.42, 11, curl=0.06)

    def pale(pane, ctx):
        return []

    def ear_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.3, 90 + 30 * K["facing"])

    def gloves(pane, ctx):
        """Red boxing gloves: heraldic red, upright lines (no glint: a dot in a round glove reads as an eye)."""
        return hatch(pane.buffer(-0.08), 0.34, 90)

    blank = lambda pane, ctx: []
    return {"k_body": body, "k_thigh": thigh, "k_tail": tail, "k_leg": leg, "k_head": head, "k_pale": pale,
            "k_arms": blank, "k_ear_n": blank, "k_ear_f": ear_far, "k_gloves": gloves}
