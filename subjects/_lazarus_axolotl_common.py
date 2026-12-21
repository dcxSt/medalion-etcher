"""Lazarus the Axolotl - the shared figure for lazarus-axolotl (front) and lazarus-axolotl-naaman (reverse).

One leucistic (pale pink) axolotl, drawn once, so he is the same character on both coins:
  * the head turned to face us, the axolotl's famous face: broad and flat, wider than it is tall, the wide
    permanent smile running cheek to cheek (a lead whose corners turn up and run out to the cheeks), and two
    small dark eyes set wide apart near the top, their lids level and half down (pleased with himself);
  * three gill fronds on each side of the head, fanned out like a crown and drawn bold: each frond one pane of
    deep red glass (vertical hatch), a bare stalk then a blade whose outline is fringed with rounded tufts (the
    filaments). On each side the three spring from one base: the narrow crotch between neighbours is filled,
    so no thin wedge of background is left between them;
  * the body in profile behind the head: ONE continuous outline from the nape along the back, the dorsal fin
    rising over the hips and running into the long tail fin, the pointed tail tip, back along the ventral fin to
    the vent and along the belly to the chest. One lead splits the fin off; the fin is painted with fin rays,
    the pale body with a few dark freckles;
  * little tapered limbs (two near, one far; the other is hidden behind his chest), each ending in a hand of
    four short splayed fingers thin enough to etch solid.

The body is drawn STRAIGHT in a local frame (x along it: the tail tip at x = 0, the shoulder at x = L_BODY;
y across it, y > 0 = belly side; mm at scale 1) and BENT along a spine whose heading is given at a few stations
(POSES), so the same body bends into each pose (after _unicornus_narwhal_common.py). The head is rigid and
frontal and sits on the front of the body.

axolotl(pose) returns a dict of shapely geometries (unplaced, the head on the right); place() maps the whole
dict (scale, mirror, translation); halo_of() gives his nimbus; axolotl_role() / axolotl_textures() paint his
glass. cut_score() helps a coin's scenery choose lines that cut cleanly past his fronds.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polylabel, unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def clean(g, grid=0.002):
    """Snap to a grid to cure GEOS noding errors, then drop the grid again (SKILL.md gotcha)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), grid), 0)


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


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm). The innermost ring is followed by a stroke
    along its long axis, so no seam is left down the middle."""
    out, g = [], g.buffer(-0.03)
    last = None
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        last = g
        g = g.buffer(-step)
    if last is not None:
        for p in polys(last):
            mn = p.minimum_rotated_rectangle.exterior.coords
            a, b, c = np.asarray(mn[0]), np.asarray(mn[1]), np.asarray(mn[2])
            if np.linalg.norm(b - a) < np.linalg.norm(c - b):
                a, b, c = b, c, np.asarray(mn[3])
            ln = LineString([tuple((a + c) / 2 - (b - a) / 2), tuple((a + c) / 2 + (b - a) / 2)]).intersection(p)
            out += [l for l in flat(ln) if l.length > 0.02]
    return out


def hash01(i):
    """A fixed pseudo-random number in [0, 1) (so painted detail never changes between builds)."""
    return (np.sin(i * 12.9898 + 78.233) * 43758.5453) % 1.0


def fringe(valleys, depth, n=12, sweep=0.0):
    """A line through `valleys` with a rounded tongue bulging `depth` to the right of the direction of travel
    (as seen on the page, y down) between each pair: sharp valleys, round tips - a row of feather ends.
    (After _barnabas_donkey_common.py.)"""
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


def limb_shape(joints, widths, n=10):
    """A tapered limb along a smooth centreline; widths given at each joint."""
    c = catmull(joints, n=n)
    idx = np.linspace(0, len(joints) - 1, len(c))
    w = np.interp(idx, np.arange(len(joints)), widths)
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    return Polygon(np.vstack([c + nrm * w[:, None] / 2, (c - nrm * w[:, None] / 2)[::-1]])).buffer(0)


# ---------------------------------------------------------------------------------------------
# the spine: heading in degrees at stations along local x (+ = up when facing right)
# ---------------------------------------------------------------------------------------------
L_BODY = 22.0                         # the shoulder (local x); the tail tip is at x = 0


class Spine:
    """Maps local (x, y) -> posed page coordinates: x laid along a spine whose heading follows the pose, y pushed
    along the spine's normal (toward the belly). The shoulder lands at (0, 0)."""

    def __init__(self, st, hd, x0=-3.0, x1=26.0):
        self.xs = np.linspace(x0, x1, 1161)
        h = np.radians(np.interp(self.xs, st, hd))
        k = np.ones(25) / 25                                        # smooth the bends
        h = np.convolve(np.r_[[h[0]] * 12, h, [h[-1]] * 12], k, mode="valid")
        self.h = h
        dx = np.diff(self.xs)
        t = np.c_[np.cos(h), -np.sin(h)]
        p = np.vstack([[0.0, 0.0], np.cumsum((t[:-1] + t[1:]) / 2 * dx[:, None], axis=0)])
        p -= p[np.searchsorted(self.xs, L_BODY)]
        self.p = p

    def __call__(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        x = np.clip(pts[:, 0], self.xs[0], self.xs[-1])
        px = np.interp(x, self.xs, self.p[:, 0])
        py = np.interp(x, self.xs, self.p[:, 1])
        a = np.interp(x, self.xs, self.h)
        return np.c_[px + pts[:, 1] * np.sin(a), py + pts[:, 1] * np.cos(a)]

    def geom(self, g):
        """Bend any geometry (densified first, so straight edges follow the curve)."""
        return shapely.transform(shapely.segmentize(g, 0.12), lambda c: self(c))


# ---------------------------------------------------------------------------------------------
# the figure
# ---------------------------------------------------------------------------------------------
# body + tail + fins: ONE outline (local, straight): nape -> along the back and the dorsal fin -> tail tip ->
# along the ventral fin -> vent -> belly -> chest
BODY = [
    (L_BODY + 0.6, -1.65), (L_BODY - 1.5, -1.9), (L_BODY - 3.5, -1.95), (L_BODY - 5.5, -1.95),   # nape, back
    (L_BODY - 7.8, -2.1), (L_BODY - 10.0, -2.55), (L_BODY - 12.3, -2.95),                        # the fin rises
    (L_BODY - 14.8, -3.05), (L_BODY - 17.3, -2.7), (L_BODY - 19.5, -1.85), (L_BODY - 21.0, -0.95),  # over the tail
    (L_BODY - 22.0, 0.05),                                                                       # the tail tip
    (L_BODY - 21.0, 0.75), (L_BODY - 19.0, 1.5), (L_BODY - 16.5, 2.05), (L_BODY - 13.8, 2.25),   # the ventral fin
    (L_BODY - 12.2, 2.05), (L_BODY - 11.3, 2.25),                                                # the vent
    (L_BODY - 10.0, 2.65), (L_BODY - 7.5, 2.85), (L_BODY - 4.5, 2.8), (L_BODY - 2.0, 2.5),       # belly
    (L_BODY + 0.3, 1.9), (L_BODY + 1.1, 0.2),                                                    # chest
]
# the fin's inner edge: along the back from where the fin starts, to the tail tip, and back under the tail to the vent
FIN_TOP = [(L_BODY - 6.0, -2.05), (L_BODY - 8.5, -1.95), (L_BODY - 11.5, -1.7), (L_BODY - 14.5, -1.3),
           (L_BODY - 17.5, -0.8), (L_BODY - 20.0, -0.3), (L_BODY - 22.6, 0.15)]
FIN_BOT = [(L_BODY - 22.6, 0.1), (L_BODY - 20.0, 0.45), (L_BODY - 17.0, 0.9), (L_BODY - 14.0, 1.35),
           (L_BODY - 12.4, 1.7), (L_BODY - 11.6, 2.6)]

# the head, frontal, in head units: centre (0, 0), y down. Outline from the crown round the right cheek.
HEAD_R = [(0.0, -2.75), (1.6, -2.7), (3.0, -2.45), (4.05, -1.85), (4.7, -0.85), (4.95, 0.3),
          (4.8, 1.4), (4.25, 2.4), (3.25, 3.1), (1.8, 3.55), (0.0, 3.68)]
HEAD = HEAD_R + [(-x, y) for x, y in HEAD_R[-2:0:-1]]
# the wide smile: cheek to cheek, its corners turned up and run out to the cheeks
SMILE_R = [(0.0, 2.3), (1.45, 2.15), (2.7, 1.72), (3.6, 1.05), (4.05, 0.5), (4.35, 0.05), (4.75, -0.3), (5.4, -0.55)]
SMILE = [(-x, y) for x, y in SMILE_R[::-1]] + SMILE_R[1:]
EYES = [(-2.55, -0.85), (2.55, -0.85)]
EYE_R = 0.56
LID = 0.3                    # how far the level lid comes down below the top of each eye (head units)

# gill fronds (right side; mirrored for the left): root on the side of the head, angle (deg, up = +),
# length, greatest width, curl (degrees the tip bends further up)
FRONDS = [((3.3, -2.0), 65.0, 5.1, 1.9, 18.0),
          ((4.05, -0.95), 32.0, 5.7, 2.0, 16.0),
          ((4.3, 0.35), -1.0, 5.1, 1.85, 14.0)]
FROND_LOBES, FROND_DEPTH = 5, 0.45   # tufts of filaments along each edge, and how deep the scallops between them
FROND_WEB = 0.55             # gaps narrower than twice this between neighbouring fronds, by the head, are filled
FROND_SINK = 1.0             # each frond starts this far inside the head, so neighbours have fanned apart where they emerge


def frond_shape(root, ang, length, width, curl, side=1):
    """A gill frond: a short bare stalk from the head, then a feathery blade fringed along both edges with
    rounded tufts of filaments (deep scallops), drawn to a soft point. side = +1 (right of the head) or -1.
    The stalk is carried FROND_SINK further back into the head (hidden behind it). Returns (polygon, axis)."""
    a0 = np.radians(ang)
    t = np.linspace(0, 1, 160)
    a = a0 + np.radians(curl) * t ** 1.5
    d = np.c_[np.cos(a), -np.sin(a)]
    ds = length / (len(t) - 1)
    c = np.asarray(root, float) + np.vstack([[0, 0], np.cumsum(d[:-1] * ds, axis=0)])
    back = c[0] - d[0] * np.linspace(FROND_SINK, 0, 12)[:, None]          # the hidden part of the stalk
    c = np.vstack([back[:-1], c])
    t = np.r_[np.zeros(11), t]
    d = np.vstack([np.repeat(d[:1], 11, axis=0), d])
    nrm = np.c_[-d[:, 1], d[:, 0]]
    T0 = 0.24                                                              # the bare stalk
    env = np.interp(t, [0, T0, 0.4, 0.64, 0.87, 1.0], [0.4, 0.44, 0.95, 1.0, 0.72, 0.12]) * width / 2
    u = np.clip((t - T0) / (1 - T0), 0, 1)
    tuft = np.where(t > T0, 1 - FROND_DEPTH + FROND_DEPTH * np.abs(np.sin(np.pi * FROND_LOBES * u)) ** 0.55, 1.0)
    w = np.maximum(np.where(t > T0, env * tuft, env), 0.2)
    poly = Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0.02).buffer(-0.02)
    if side < 0:
        poly = affinity.scale(poly, -1, 1, origin=(0, 0))
        c = c * [-1, 1]
    return poly, LineString(c)


def hand_shape(wrist, ang, size=1.0, spread=(-58, -20, 18, 56), flen=1.0):
    """A little hand: a small palm and four short splayed fingers, each a tapered stroke thin enough to etch
    solid, pointing along ang (page degrees)."""
    wrist = np.asarray(wrist, float)
    a = np.radians(ang)
    d = np.array([np.cos(a), -np.sin(a)])
    palm_c = wrist + d * 0.3 * size
    palm = Point(*palm_c).buffer(0.5 * size, 24)
    fingers = []
    for s in spread:
        b = a + np.radians(s)
        e = np.array([np.cos(b), -np.sin(b)])
        p0 = palm_c + e * 0.25 * size
        p1 = p0 + e * flen * size
        nv = np.array([-e[1], e[0]])
        fingers.append(Polygon([tuple(p0 + nv * 0.22 * size), tuple(p1 + nv * 0.1 * size), tuple(p1 + e * 0.08 * size),
                                tuple(p1 - nv * 0.1 * size), tuple(p0 - nv * 0.22 * size)]))
    return unary_union([palm] + fingers).buffer(0.03).buffer(-0.03)


# limbs (local body coords: they bend with him): joints and widths; layer "far" = behind the body
SIDE_LIMBS = [
    # far hind leg, reaching forward under the belly (the far fore leg is hidden behind his chest)
    dict(joints=[(L_BODY - 10.0, 1.6), (L_BODY - 9.4, 3.1), (L_BODY - 8.5, 3.95)], widths=[1.3, 0.95, 0.85], layer="far"),
    # near fore leg, reaching forward under the chin
    dict(joints=[(L_BODY - 1.6, 1.0), (L_BODY - 0.6, 2.9), (L_BODY + 0.3, 4.1)], widths=[1.5, 1.05, 0.95]),
    # near hind leg, reaching back
    dict(joints=[(L_BODY - 11.2, 1.2), (L_BODY - 12.0, 3.0), (L_BODY - 13.3, 3.9)], widths=[1.6, 1.1, 0.95]),
]

POSES = {
    # front: swimming up through the troubled water, first in: the body level, the tail lifting behind him
    "rise": dict(st=[-3.0, 3.0, 8.0, 12.0, 16.0, 26.0], hd=[-32.0, -22.0, -2.0, 8.0, 10.0, 10.0],
                 head=(L_BODY + 1.6, -1.6)),
    # reverse: coming up from a dip in the Jordan, the body sloping up from the deep, the tail trailing below;
    # the legs trail back along the body, the near fore leg paddling forward
    "dip": dict(st=[-3.0, 3.0, 8.0, 12.0, 16.0, 26.0], hd=[16.0, 13.0, 10.0, 8.0, 7.0, 7.0],
                head=(L_BODY + 1.6, -1.6),
                limbs=[dict(joints=[(L_BODY - 9.0, 1.6), (L_BODY - 8.3, 3.1), (L_BODY - 7.2, 3.95)],
                            widths=[1.45, 1.1, 1.0], layer="far"),
                       dict(joints=[(L_BODY - 2.4, 1.2), (L_BODY - 2.0, 3.0), (L_BODY - 1.2, 4.3)],
                            widths=[1.65, 1.2, 1.1]),
                       dict(joints=[(L_BODY - 12.2, 1.2), (L_BODY - 13.3, 2.9), (L_BODY - 14.8, 3.7)],
                            widths=[1.75, 1.25, 1.1])]),
}


def axolotl(pose="rise"):
    """The posed figure (unplaced, the head on the right). Keys: body, fin, head, fronds, fr_axes, limbs, sil
    (the silhouette), smile, eye_shapes, lids, leads, spine, head_c."""
    P = POSES[pose]
    S = Spine(P["st"], P["hd"])
    G = S.geom

    body_l = smooth(BODY, n=12)
    body = clean(G(body_l))
    fin_line_l = LineString(catmull(FIN_TOP, n=10).tolist() + catmull(FIN_BOT, n=10).tolist())
    # the fleshy part: inside the fin's inner edge, from where the fin starts forward to the chest
    flesh_l = Polygon(catmull(FIN_TOP, n=10).tolist() + catmull(FIN_BOT, n=10).tolist()
                      + [(L_BODY + 3, 4.0), (L_BODY + 3, -4.0), (L_BODY - 4.6, -4.0)]).buffer(0)
    flesh = clean(G(flesh_l.intersection(body_l)))
    fin = clean(body.difference(flesh))

    # ---- the head: frontal and rigid, on the front of the body ----
    hc = S([P["head"]])[0]

    def H(pts):
        return np.asarray(pts, float) + hc

    def Hg(g):
        return affinity.translate(g, *hc)

    head = clean(Polygon(catmull(H(HEAD), closed=True, n=14)).buffer(0))
    smile = LineString(catmull(H(SMILE), n=10))
    eye_shapes, lids = [], []
    for e in EYES:
        disc = Point(*e).buffer(EYE_R, 32)
        below_lid = Polygon([(e[0] - 2, e[1] - EYE_R + LID), (e[0] + 2, e[1] - EYE_R + LID),
                             (e[0] + 2, e[1] + 2), (e[0] - 2, e[1] + 2)])
        eye_shapes.append(Hg(disc.intersection(below_lid)))
        lids.append(LineString(H([(e[0] - EYE_R * 1.12, e[1] - EYE_R + LID + 0.03),
                                  (e[0] + EYE_R * 1.12, e[1] - EYE_R + LID + 0.03)])))

    fronds, fr_axes = [], []
    for side in (1, -1):
        for root, ang, ln, w, curl in FRONDS:
            poly, ax = frond_shape(root, ang, ln, w, curl, side=side)
            fronds.append(clean(Hg(poly)))
            fr_axes.append(Hg(ax))
    # on each side the fronds spring from one base: the narrow crotch between neighbours, by the head, is filled
    webs = []
    for i, j in ((0, 1), (1, 2), (3, 4), (4, 5)):
        pair = unary_union([fronds[i], fronds[j]])
        fill = pair.buffer(FROND_WEB, join_style="round").buffer(-FROND_WEB, join_style="round")
        for g in polys(fill.difference(pair).difference(head)):
            if g.distance(head) < 0.05 and g.area > 1e-4:
                webs.append(g)
    web = clean(unary_union(webs)) if webs else Polygon()

    # ---- limbs ----
    near, far = [], []
    for lp in P.get("limbs", SIDE_LIMBS):
        j = S(lp["joints"])
        v = j[-1] - j[-2]
        lb = clean(unary_union([limb_shape(j, lp["widths"]), hand_shape(j[-1], np.degrees(np.arctan2(-v[1], v[0])))]))
        if lp.get("layer") == "far":
            far.append(clean(lb.difference(body.buffer(0.02))))
        else:
            near.append(lb)

    sil = clean(unary_union([body, head, web] + fronds + near + far).buffer(0.08).buffer(-0.08))

    # ---- leads: the head in front of everything, then the fronds, the near limbs, the body, the far limbs ----
    leads = [head.exterior, smile.intersection(head.buffer(0.15))]
    for f in fronds:
        leads.append(f.exterior.difference(head.buffer(-0.02)).difference(web.buffer(-0.02)))
    under = unary_union([head, web] + fronds)
    for lb in near:
        leads.append(lb.exterior.difference(unary_union([under, body]).buffer(-0.02)))
    leads.append(G(fin_line_l).intersection(body).difference(under.buffer(-0.02)))
    leads.append(body.exterior.difference(under.buffer(-0.02)))
    for lb in far:
        for g in polys(lb):
            leads.append(g.exterior.difference(unary_union([under, body] + near).buffer(-0.02)))

    return dict(body=body, fin=fin, head=head, fronds=fronds, fr_axes=fr_axes, limbs=near + far, sil=sil,
                smile=smile, eye_shapes=eye_shapes, lids=lids, leads=leads, spine=S, head_c=tuple(hc))


def place(A, s=1.0, dx=0.0, dy=0.0, mirror=False):
    """Map the whole figure: scale s (mirror flips x), then translate. Adds "s" and "G" (the map)."""
    sx = -s if mirror else s
    M = [sx, 0, 0, s, dx, dy]

    def Gm(g):
        return affinity.affine_transform(g, M)

    out = {"s": s, "mirror": mirror, "G": Gm}
    for k, v in A.items():
        if k in ("fronds", "fr_axes", "limbs", "leads", "eye_shapes", "lids"):
            out[k] = [Gm(g) for g in v]
        elif k == "head_c":
            out[k] = (sx * v[0] + dx, s * v[1] + dy)
        elif k == "spine":
            out[k] = v
        else:
            out[k] = Gm(v)
    return out


HALO_UP, HALO_R = 1.17, 4.37      # the nimbus: its centre above the centre of the head, and its radius (head units)


def halo_of(A):
    """The nimbus behind his head, for a placed figure: (centre, radius) in design units. It shows between the
    fronds above the head; its lower half is hidden behind the head."""
    s = A.get("s", 1.0)
    hc = A["head_c"]
    return (hc[0], hc[1] - HALO_UP * s), HALO_R * s


def cut_score(avail, lines, near, lead=0.16, edge=0.21):
    """How cleanly scenery lines (mm) would cut the free field next to the figure: the smallest inscribed radius of
    the glass pieces they leave within `near` (after the outline and the new leads take their share). Higher is
    better; pieces wider than 2 mm count as 1."""
    glass = avail.buffer(-edge).difference(unary_union([l.buffer(lead) for l in lines]))
    worst = 1.0
    for g in polys(glass.intersection(near)):
        if g.area < 1e-4:
            continue
        worst = min(worst, polylabel(g, 0.01).distance(g.exterior))
    return worst


def axolotl_role(A, pt):
    """Role of a glass piece of the placed figure at point pt (design units), or None if it is not his."""
    if A["head"].buffer(0.02).contains(pt):
        above_smile = Polygon(list(A["smile"].coords) + [(A["head_c"][0], A["head_c"][1] - 20)]).buffer(0)
        return "ax_chin" if (pt.y > A["head_c"][1] and not above_smile.contains(pt)) else "ax_face"
    if any(f.buffer(0.02).contains(pt) for f in A["fronds"]):
        return "ax_frond"
    if any(lb.buffer(0.02).contains(pt) and not A["body"].buffer(-0.05).contains(pt) for lb in A["limbs"]):
        return "ax_limb"
    if A["fin"].buffer(0.02).contains(pt):
        return "ax_fin"
    if A["body"].buffer(0.02).contains(pt):
        return "ax_body"
    return None


def axolotl_textures(A):
    """His painted glass (mm): red fronds, a clear face with the dark lidded eyes, a clear chin, clear limbs,
    pale freckled skin, the fin with its rays."""

    def face(pane, ctx):
        """Pale face: clear glass; the two small dark eyes, half-lidded, painted solid, each with its level lid."""
        out = []
        for e, lid in zip(A["eye_shapes"], A["lids"]):
            out += solid(ctx.T(e), 0.03)
            g = ctx.T(lid)
            out += [g.offset_curve(d) for d in (-0.04, 0.0, 0.04)]
        return out

    def body(pane, ctx):
        """Pale pink skin: clear glass with a few small dark freckles."""
        reg = pane.buffer(-0.3)
        out = []
        x0, y0, x1, y1 = reg.bounds
        i = 0
        for y in np.arange(y0, y1, 0.95):
            for x in np.arange(x0, x1, 1.05):
                i += 1
                h1, h2 = hash01(i), hash01(i + 77)
                if h1 < 0.5:
                    continue
                c = (x + h2 * 0.55, y + h1 * 0.35)
                if reg.contains(Point(c)):
                    out += solid(Point(c).buffer(0.1 + 0.04 * h2, 12), 0.04)
        return out

    def fin(pane, ctx):
        """The fin: fine rays across it, square to the body."""
        reg = pane.buffer(-0.1)
        S = A["spine"]
        out = []
        for x in np.arange(-1.0, L_BODY - 3.5, 0.5):
            out += flat(ctx.T(A["G"](LineString(S([(x, -6.0), (x, 6.0)])))).intersection(reg))
        return [g for g in out if g.length > 0.15]

    return {"ax_frond": lambda p, c: hatch(p.buffer(-0.1), 0.36, 90),     # deep red gills
            "ax_face": face, "ax_chin": lambda p, c: [], "ax_body": body, "ax_fin": fin,
            "ax_limb": lambda p, c: []}
