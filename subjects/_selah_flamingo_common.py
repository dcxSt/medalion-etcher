"""Selah the Flamingo - the shared bird for both sides of the coin.

Both coins draw the same flamingo from here, so she is the same character on each side:
ONE outline from the tail over the back, up a long S-curved neck, round a small head and the
bent beak (its black tip filled solid with lead) and back down the throat; a teardrop body whose
folded wing ends in a row of rounded feather tips with the black flight feathers behind; a pale
bare face; long thin legs (they fill solid with lead) with the backward "knee", one leg lifted.
Plumage is pink (red: vertical hatch).

Pose options (for the dancers on the reverse): the near wing flung up in a "wing salute" with its
black flight feathers spread as fingers, and a timbrel held up by its rim in the beak.

selah(pose) returns her in local units (about mm at s=1): facing right, y down, origin where
her standing foot rests. place() moves, mirrors and scales every piece of her together.
selah_role() and selah_textures() give her pane roles and painted detail.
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


def clean(g):
    """Snap to a fine grid (robust booleans) and then drop the grid again (SKILL: lead blobs)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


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


def feather_fringe(valleys, depth, sweep, n=12):
    """A line through `valleys` with a rounded feather tongue hanging between each pair (sharp valleys, round
    tips). depth: how far the tongues hang below the valley line; sweep: how far their tips lean along x."""
    pts = []
    for (x0, y0), (x1, y1) in zip(valleys[:-1], valleys[1:]):
        a, b = np.array([x0, y0]), np.array([x1, y1])
        t = np.linspace(0, 1, n)
        bump = np.sin(np.pi * t) ** 0.7
        lean = np.sin(np.pi * t) ** 2
        seg = a + np.outer(t, b - a) + np.outer(bump, [0.0, depth]) + np.outer(lean, [sweep, 0.0])
        pts += [tuple(p) for p in (seg if not pts else seg[1:])]
    return LineString(pts)


def wedge(hc, lo, hi, R=40.0):
    """A sky wedge from the hole centre between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(hc)] + [tuple(np.asarray(hc) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


def rot(pts, c, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(c, float)
    return [tuple(c + R @ (np.asarray(p, float) - c)) for p in pts]


# ---------------------------------------------------------------------------------------------
# Selah
# ---------------------------------------------------------------------------------------------
HIP = (0.0, -7.0)            # where the standing leg leaves the belly

# the body, facing right, level: breast -> belly -> tail -> back -> shoulder
BODY = [(3.2, -11.0), (4.1, -9.9), (4.1, -8.5), (3.25, -7.4), (1.7, -6.85), (-0.4, -6.7),
        (-2.4, -6.95), (-3.95, -7.55), (-5.45, -8.35), (-5.35, -9.05), (-3.9, -10.0),
        (-1.7, -10.95), (0.5, -11.4), (2.0, -11.45)]

# the S of the neck: forward out of the breast, back, then forward again to the head (centreline)
NECK_UP = [(2.2, -10.0), (3.1, -11.5), (3.85, -12.85), (3.8, -14.25), (3.0, -15.45), (2.35, -16.6),
           (2.35, -17.8), (2.85, -18.7)]
NECK_W = [3.1, 2.35, 2.0, 1.85, 1.75, 1.7, 1.7, 1.75]


class Pose:
    """How she stands. neck / neck_w: centreline points of the neck (body -> head) and its widths;
    head_tilt: tilt of the head's axis (deg, + = beak down); body_tilt: degrees about the hip (+ = breast
    down); stand / raised: the standing and the lifted leg as (hip, joint, foot) points; wing: "folded" or
    "up" (wing_angle: the direction it points, deg, y down; wing_len: its length); timbrel: None, or
    (radius, direction from the beak tip to its centre) - a tambourine held by its rim in the beak."""

    def __init__(self, neck=None, neck_w=None, head_tilt=8.0, body_tilt=0.0, raised=None, stand=None,
                 timbrel=None, wing="folded", wing_angle=-120.0, wing_len=8.5):
        self.neck = neck or NECK_UP
        self.neck_w = neck_w or NECK_W
        self.head_tilt = head_tilt
        self.body_tilt = body_tilt
        self.raised = raised or [(-1.0, -6.9), (-3.3, -4.4), (-0.7, -4.95)]
        self.stand = stand or [HIP, (0.0, -3.4), (0.0, 0.0)]
        self.timbrel = timbrel
        self.wing = wing
        self.wing_angle = wing_angle
        self.wing_len = wing_len


def selah(pose=None):
    """The flamingo. Returns a dict of parts (polygons), leads (lines), zones (named polygons), marks."""
    P = pose or Pose()

    body = smooth(rot(BODY, HIP, P.body_tilt), n=14)
    neck = blade(P.neck, P.neck_w, n=12)

    # head: a small round skull on the end of the neck, its axis tilted (beak end down)
    hc = np.array(P.neck[-1], float) + np.array([0.55, -0.35])
    a = np.radians(P.head_tilt)
    u = np.array([np.cos(a), np.sin(a)])                 # toward the beak
    n = np.array([-u[1], u[0]])                           # toward the throat

    def H(pts):
        return [tuple(hc + s * u + h * n) for s, h in pts]

    head = smooth(H([(-1.45, 0.2), (-1.2, -0.8), (-0.3, -1.25), (0.75, -1.15), (1.45, -0.65),
                     (1.65, 0.2), (1.2, 0.95), (0.15, 1.15), (-0.95, 0.95)]), n=10)
    # beak: deep at the base, running forward, then bent sharply down; the far half black
    beak_cl = H([(1.0, 0.2), (2.2, 0.05), (3.15, 0.3), (3.65, 0.95), (3.7, 1.75), (3.4, 2.45)])
    beak = blade(beak_cl, [1.9, 1.55, 1.3, 1.1, 0.8, 0.3], n=10).buffer(0.08).buffer(-0.08)
    bend = LineString(H([(3.75, -1.0), (3.05, 0.45), (2.4, 1.6)]))       # where the black tip starts
    tip_zone = Polygon(H([(3.75, -1.0), (2.4, 1.6), (6, 4), (7, -3)])).buffer(0)

    # ONE outline from the tail over the back, up the neck, round the head and the beak, down the throat
    chin = smooth(H([(-0.3, 0.5), (1.7, 0.5), (1.6, 1.05), (0.9, 1.45), (0.0, 1.6), (-0.4, 1.3)]), n=6)
    upper = clean(unary_union([body, neck, head, beak, chin]).buffer(0.35).buffer(-0.35))
    # the bare pale face: from just in front of the eye forward over the base of the beak
    face = curve(H([(0.55, -1.9), (0.3, -0.75), (0.22, 0.45), (0.0, 1.7)]), n=8)

    # legs: thin (they fill solid with lead), the backward "knee" a small swelling
    def leg(pts, widths):
        return blade(pts, widths, n=8)

    st = P.stand
    stand_leg = unary_union([leg([st[0], st[1], st[2]], [0.42, 0.16, 0.14]),
                             Point(*st[1]).buffer(0.2, 16)])
    foot = Polygon([(st[2][0] - 0.35, st[2][1] + 0.0), (st[2][0] + 1.45, st[2][1] + 0.0),
                    (st[2][0] + 1.2, st[2][1] - 0.22), (st[2][0] + 0.1, st[2][1] - 0.42)]).buffer(0)
    rh, rj, rf = P.raised
    raised_leg = unary_union([leg([rh, rj], [0.42, 0.16]), leg([rj, rf], [0.14, 0.12]),
                              Point(*rj).buffer(0.2, 16)])
    legs = unary_union([stand_leg, foot, raised_leg])

    parts = {"upper": upper, "legs": legs}

    # the wing salute: the near wing flung up and back off the shoulder, its black flight feathers spread
    wing_up = prim_up = None
    if P.wing == "up":
        root = np.array(rot([(1.0, -10.4)], HIP, P.body_tilt)[0])
        wa = np.radians(P.wing_angle)                       # direction the wing points (deg, y down)
        d = np.array([np.cos(wa), np.sin(wa)])
        q = np.array([-d[1], d[0]])                          # its leading edge side
        L = P.wing_len

        def W(pts):
            return [tuple(root + d * a * L + q * b) for a, b in pts]

        # heraldic "wing elevated": an arched leading edge (the pink coverts), and from it the black flight
        # feathers hanging back as long round-tipped fingers (a = along the wing, root -> tip; b = across it,
        # + toward the leading edge)
        def fingers(a_pts, b0, depth, n=10):
            pts = []
            for a0, a1 in zip(a_pts[:-1], a_pts[1:]):
                t = np.linspace(0, 1, n)
                aa = a0 + (a1 - a0) * t - 0.06 * np.sin(np.pi * t) ** 2
                bb = b0 - depth * np.sin(np.pi * t) ** 0.6
                pts += [(x, y) for x, y in zip(aa, bb)][(1 if pts else 0):]
            return pts
        lead_edge = [(-0.05, 2.15), (0.25, 2.3), (0.55, 2.05), (0.8, 1.5), (0.99, 0.75)]
        trail = fingers([1.02, 0.78, 0.55, 0.32, 0.08], -0.45, 1.15)
        base = [(-0.12, -0.75), (-0.3, -0.2), (-0.32, 0.7), (-0.22, 1.6)]     # rounded, down into the back
        wing_up = Polygon(catmull(W(lead_edge), n=6).tolist() + W(trail) + catmull(W(base), n=6).tolist()).buffer(0)
        wing_up = wing_up.buffer(0.12, join_style="round").buffer(-0.12, join_style="round")
        prim_cut = LineString(catmull(W([(-0.3, -0.5), (0.3, -0.6), (0.6, -0.65), (0.85, -0.5), (1.15, -0.3)]), n=6))
        prim_up = Polygon(list(prim_cut.coords) + W([(1.3, -4.0), (-0.3, -4.0)])).buffer(0).intersection(wing_up)
        parts["wing"] = wing_up

    # ---------------- leads that follow the form ----------------
    # the folded wing: its lower edge runs from the shoulder back to the tail as a row of rounded feather tips
    valleys = rot([(5.0, -10.05), (2.3, -9.3), (-0.4, -8.95), (-3.1, -8.6), (-5.8, -8.2), (-7.2, -8.0)],
                  HIP, P.body_tilt)
    wing_edge = feather_fringe(valleys, 0.85, -0.55)
    # the black flight feathers at the back of the wing: the last two tips
    prim_edge = curve(rot([(-1.0, -11.6), (-1.35, -10.6), (-1.75, -9.6), (-2.2, -8.3), (-2.7, -7.2)], HIP, P.body_tilt), n=8)
    # where the neck leaves the breast: straight across the neck, ending on its outline both sides
    c0, c1 = np.array(P.neck[1], float), np.array(P.neck[2], float)
    m = (c0 + c1) / 2
    t = (c1 - c0) / np.linalg.norm(c1 - c0)
    nn = np.array([-t[1], t[0]])
    neck_base = LineString([tuple(m - nn * 3), tuple(m + nn * 3)])

    # the timbrel: a frame drum held by its rim in the beak, pairs of jingles set round the frame
    timbrel = skin = None
    if P.timbrel:
        tr, tdir = P.timbrel
        grip = np.array(H([(3.45, 2.15)])[0])
        tdir = np.asarray(tdir, float) / np.linalg.norm(tdir)
        tc = grip + tdir * (tr - 0.1)
        timbrel = Point(*tc).buffer(tr, 64)
        skin = Point(*tc).buffer(tr * 0.5, 64)
        parts["timbrel"] = timbrel

    sil = unary_union(list(parts.values()))
    inner = upper.buffer(-0.02)
    wing_z = Polygon(list(wing_edge.coords) + [(-9, -16), (7, -16)]).buffer(0).intersection(body)
    # the black tip is too slim to hold glass: nested rings of lead inside it fill it solid
    tip_reg = upper.intersection(tip_zone)
    tip_fill = [r for d in (0.12, 0.26, 0.4, 0.54) for r in flat(tip_reg.buffer(-d, join_style="round"))]
    leads = [neck_base.intersection(inner),
             face.intersection(inner),
             bend.intersection(inner)] + tip_fill
    if timbrel is not None:
        leads += [skin.exterior]
    if wing_up is None:
        leads += [wing_edge.intersection(inner), prim_edge.intersection(wing_z.buffer(0.03))]
        prim_z = Polygon(list(prim_edge.coords) + [(-9, -6), (-9, -16)]).buffer(0).intersection(wing_z)
        wing_z = wing_z.difference(prim_z)
    else:
        # the raised wing's root lies over the back: outline it there, split off the black flight feathers
        # and fill each of their fingers solid with nested rings of lead
        fill = [r for d in np.arange(0.12, 1.2, 0.17) for r in flat(prim_up.buffer(-d, join_style="round"))]
        leads += [wing_up.exterior.intersection(upper.buffer(0.02)), prim_cut.intersection(wing_up.buffer(-0.02))] + fill
        wing_z, prim_z = wing_up.difference(prim_up), prim_up

    zones = {"body": body, "wing": wing_z, "prim": prim_z, "head": head,
             "neck": neck, "beak_tip": upper.intersection(tip_zone), "legs": legs,
             "face": Polygon(list(face.coords) + H([(4.5, 3.0), (4.5, -3.0)])).buffer(0).intersection(upper)
             .difference(tip_zone), "timbrel": timbrel, "skin": skin}
    marks = {"eye": (tuple(hc - 0.3 * u - 0.15 * n), 0.28), "head_c": tuple(hc), "beak_cl": LineString(beak_cl),
             "legs_cl": [LineString(st), LineString([rh, rj, rf])]}
    return {"parts": parts, "leads": leads, "zones": zones, "marks": marks, "sil": sil}


def place(g, mirror=False, s=1.0, dx=0.0, dy=0.0):
    """Mirror about x = 0 (to face left), scale by s about her origin, then translate. Works on shapely
    geometry and on lists / dicts / (centre, radius) pairs / points of it."""
    def tf(geo):
        if mirror:
            geo = affinity.scale(geo, -1, 1, origin=(0, 0))
        return affinity.affine_transform(geo, [s, 0, 0, s, dx, dy])

    def tp(p):
        x, y = p
        if mirror:
            x = -x
        return (x * s + dx, y * s + dy)

    if g is None:
        return None
    if isinstance(g, dict):
        return {k: place(v, mirror, s, dx, dy) for k, v in g.items()}
    if isinstance(g, list):
        return [place(v, mirror, s, dx, dy) for v in g]
    if hasattr(g, "geom_type"):
        return tf(g)
    if isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], tuple):
        return (tp(g[0]), g[1] * s)
    if isinstance(g, tuple) and len(g) == 2:
        return tp(g)
    return g


# ---------------------------------------------------------------------------------------------
# her roles and painted textures (shared by both coins)
# ---------------------------------------------------------------------------------------------
def selah_role(B):
    """role_of for her panes; B is the placed figure (design units). None for points not on her."""
    z = B["zones"]

    def role(pt):
        if not B["sil"].buffer(0.05).contains(pt):
            return None
        if z["beak_tip"].buffer(0.05).contains(pt):
            return "beak_tip"
        if z["face"].buffer(0.05).contains(pt):
            return "clear"
        if z["prim"].buffer(0.02).contains(pt):
            return "dark"
        if z["wing"].buffer(0.02).contains(pt):
            return "pink_wing"
        return "pink"

    return role


def selah_textures(B):
    """Painted detail for her panes (mm)."""

    def pink(pane, ctx):
        """Pink plumage: red (vertical) hatch."""
        return hatch(pane.buffer(-0.09), 0.42, 90)

    def pink_wing(pane, ctx):
        """The wing coverts: red hatch under rows of rounded feather tips."""
        reg = pane.buffer(-0.1)
        out = hatch(pane.buffer(-0.09), 0.42, 90)
        x0, y0, x1, y1 = reg.bounds
        th = np.linspace(0, np.pi, 12)
        p = 0.75
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.55)):
            for x in np.arange(x0 + (p / 2 if j % 2 else 0.0), x1 + p, p):
                arc = LineString(np.c_[x + p / 2 * np.cos(th), y + p / 2 * 0.8 * np.sin(th)])
                out += [g for g in flat(arc.intersection(reg.buffer(-0.05))) if g.length > 0.3]
        return out

    def beak_tip(pane, ctx):
        return solid(pane)

    return {"pink": pink, "pink_wing": pink_wing, "beak_tip": beak_tip}
