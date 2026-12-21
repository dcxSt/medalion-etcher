"""Mandible the Ant: the one character both of her coins share.

A harvester ant (Messor, the ant of Proverbs 6:6-8 that lays up grain at harvest) in profile,
drawn big: three clear body segments joined by thin solid waists - the big head with its
white eye, the humped thorax, the round glossy gaster banded by leads - and the black
petiole knot between thorax and gaster. Elbowed antennae, toothed jaws, six jointed legs
thin enough that the outline lead fills them solid. Head and thorax are red glass
(vertical lines), the gaster black glass (cross-hatched) with a glint scratched out of it.

Everything is built in a local frame (the petiole knot at the origin, facing +x, y down,
units ~ mm at s=1) and mapped onto the coin by a Pose (move, turn, scale, mirror).
Each side poses the body (thorax and head can be lifted about the waist and the neck),
the legs, the antennae and what she carries.

Also here: small helpers both sides use (hatching, dots, a solid fill, a wheat grain).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def smooth(pts, n=14):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def halves(ring_coords):
    """A closed ring as two open halves (no loose ends for the audit)."""
    ring = list(ring_coords)
    m = len(ring) // 2
    return [LineString(ring[:m + 1]), LineString(ring[m:])]


def rot(pts, ang_deg, origin=(0.0, 0.0)):
    """Turn points by ang_deg, positive = counter-clockwise as seen on the coin (y down)."""
    a = np.radians(ang_deg)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    o = np.asarray(origin, float)
    return (np.atleast_2d(np.asarray(pts, float)) - o) @ R.T + o


def hatch_lines(reg, pitch, angle, minlen=0.15):
    """Parallel lines across a region (mm)."""
    if reg is None or reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for k in np.arange(-R, R, pitch):
        out += flat(LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg))
    return [l for l in out if l.length > minlen]


def dots(reg, pitch, r, seed=0, jitter=0.0):
    if reg is None or reg.is_empty:
        return []
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = reg.bounds
    out = []
    for j, y in enumerate(np.arange(y0 + pitch * 0.4, y1, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0) + pitch * 0.3, x1, pitch):
            q = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            if reg.contains(Point(*q).buffer(r)):
                out.append(LineString(Point(*q).buffer(r, 8).exterior.coords))
    return out


def solid(pane, step=0.045, grow=0.03):
    """Fill a pane solid black with nested lines (like a lead)."""
    out, g = [], pane.buffer(grow)
    while not g.is_empty:
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            if p.geom_type == "Polygon":
                out.append(LineString(p.exterior.coords))
                out += [LineString(i.coords) for i in p.interiors]
        g = g.buffer(-step)
    return out


def jointed(pts, widths):
    """An insect limb: straight segments with sharp joints, widths at each joint."""
    pts = [np.asarray(p, float) for p in pts]
    out = []
    for (a, wa), (b, wb) in zip(zip(pts[:-1], widths[:-1]), zip(pts[1:], widths[1:])):
        dd = b - a
        nn = np.array([-dd[1], dd[0]]) / np.linalg.norm(dd)
        out.append(Polygon([a + nn * wa / 2, b + nn * wb / 2, b - nn * wb / 2, a - nn * wa / 2]))
    for p, w in zip(pts[1:-1], widths[1:-1]):
        out.append(Point(*p).buffer(w / 2, 16))
    out.append(Point(*pts[-1]).buffer(widths[-1] / 2, 16))
    return unary_union(out).buffer(0)


def grain_shape(c, length, width, ang_deg):
    """A grain of wheat: a plump oval, a little blunter at the germ end (the -x end before turning)."""
    L, W = length / 2, width / 2
    pts = [(-L, 0.0), (-0.86 * L, -0.62 * W), (-0.45 * L, -0.96 * W), (0.1 * L, -W), (0.6 * L, -0.82 * W),
           (0.93 * L, -0.42 * W), (L, 0.0), (0.93 * L, 0.42 * W), (0.6 * L, 0.82 * W), (0.1 * L, W),
           (-0.45 * L, 0.96 * W), (-0.86 * L, 0.62 * W)]
    g = smooth(pts, n=10)
    g = affinity.rotate(g, -ang_deg, origin=(0, 0))
    return affinity.translate(g, c[0], c[1])


def grain_crease(c, length, width, ang_deg, side=1.0):
    """The furrow down one side of a wheat grain (a curve along it, off-centre)."""
    L, W = length / 2, width / 2
    pts = [(-0.92 * L, 0.05 * W * side), (-0.4 * L, 0.2 * W * side), (0.3 * L, 0.2 * W * side),
           (0.92 * L, 0.02 * W * side)]
    p = rot(catmull(pts, n=8), ang_deg)
    return LineString(p + np.asarray(c, float))


# ---------------------------------------------------------------------------
# the Pose: ant frame -> coin mm
# ---------------------------------------------------------------------------
class Pose:
    """local ant frame -> coin mm: optional mirror (x -> -x), turn `angle` degrees
    (positive = nose up, as seen on the coin), scale s, then move the origin to `at`."""

    def __init__(self, at, angle=0.0, s=1.0, mirror=False):
        self.at = np.asarray(at, float)
        self.s, self.mirror = s, mirror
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


# ---------------------------------------------------------------------------
# the body, neutral pose (ant frame): the petiole knot at the origin, facing +x
# ---------------------------------------------------------------------------
GASTER = [(-1.75, -0.3), (-2.3, -2.05), (-3.7, -3.1), (-5.45, -3.35), (-7.2, -2.85), (-8.5, -1.65),
          (-8.95, -0.05), (-8.55, 1.55), (-7.35, 2.7), (-5.6, 3.1), (-3.85, 2.7), (-2.5, 1.7), (-1.85, 0.5)]
# tergite seams: arcs bowing toward the tail, each running past the outline
GASTER_SEAMS = [[(-3.35, -3.9), (-4.2, -0.1), (-3.45, 3.7)],
                [(-5.6, -4.2), (-6.45, 0.0), (-5.7, 4.0)]]
MESO = [(1.5, 0.3), (1.6, -0.95), (2.25, -1.85), (3.15, -1.85), (3.85, -1.6), (4.6, -2.45), (5.65, -3.25),
        (6.95, -3.35), (7.95, -2.7), (8.4, -1.5), (8.3, -0.15), (7.4, 0.85), (5.6, 1.25), (3.6, 1.2), (2.2, 0.95)]
PRONOTUM_SEAM = [(4.75, -4.2), (5.05, -1.0), (5.65, 2.0)]
NECK = (8.25, -0.75)                 # thorax -> head joint
HEAD = [(8.75, -0.45), (8.85, -2.35), (9.75, -3.55), (11.3, -3.95), (12.85, -3.45), (13.75, -2.2),
        (13.95, -0.7), (13.55, 0.55), (12.3, 1.15), (10.6, 1.1), (9.35, 0.6)]
EYE_C, EYE_R = (11.75, -1.75), (1.05, 0.88)
ANT_SOCKET = [(12.85, -2.6), (13.25, -2.4)]    # where the antennae leave the head (near, far)
# the near mandible (head frame): a blade from the front of the head with three teeth on its cutting
# edge; it lies over whatever she carries, so it is painted solid
MANDIBLE = [(12.9, -0.45), (14.4, -0.85), (15.9, -0.7), (17.1, -0.15), (17.75, 0.5), (16.95, 0.45),
            (16.65, 1.05), (16.2, 0.62), (15.75, 1.2), (15.3, 0.72), (14.8, 1.25), (14.4, 0.8), (13.05, 0.95)]
COXA = {"front": (7.2, 0.75), "mid": (5.1, 1.1), "hind": (3.2, 1.0)}
WAIST = [(1.75, -0.1), (0.5, -0.12), (-0.5, -0.1), (-1.95, 0.0)]     # thorax -> petiole -> gaster
NODES = [(0.35, -1.25), (-0.95, -0.75)]       # petiole, postpetiole: knobs rising from the waist (x, top)    # petiole, postpetiole: centre, width, height
HALO_C, HALO_R = (11.2, -1.6), 4.6


class Ant:
    """Mandible placed by Pose P.

    body: dict(meso=deg, head=deg, gaster=deg) - lift of the thorax about the waist, of the head about the
          neck (on top of the thorax's), and of the gaster about the petiole (positive tips its tail down).
    legs: {name: [joint, joint, ...]} in the ant frame, AFTER the body is posed; the coxa is prepended.
          names: front/mid/hind (near side) and front_f/mid_f/hind_f (far side).
    antennae: [[elbow, ..., tip], [...]] (near, far), in the HEAD's frame (they turn with the head);
              the socket is prepended. Each is a scape up to the elbow, then the funiculus.
    jaws: True to draw the near mandible (solid, toothed), over what she carries; a number below 1 draws
          it shorter (closed, when she carries nothing).
    carry: (centre, length, width, angle) of a grain in the jaws, in the HEAD's frame (it turns with the
           head; angle in degrees, nose-up positive), or None.
    leg_w, ant_w, far_w: widths on the coin (mm) of a near leg, a near antenna and the far limbs - narrow
          enough that the outline lead fills them solid. The builder fills leads with nested lines 0.045 mm
          apart; 0.36 and 0.27 mm (plus the 0.45 mm outline) land the innermost lines on the centre, so no
          hairline of glass shows down the middle."""

    def __init__(self, P, body=None, legs=None, antennae=None, jaws=True, carry=None, leg_w=0.36, ant_w=0.36,
                 far_w=0.27):
        self.P = P
        body = body or {}
        a_m, a_h, a_g = body.get("meso", 0.0), body.get("head", 0.0), body.get("gaster", 0.0)
        s = P.s
        lw, aw = leg_w / s, ant_w / s

        def meso_pt(p):
            return rot(p, a_m)

        neck = rot([NECK], a_m)[0]

        def head_pt(p):
            q = rot(p, a_m)
            return rot(q, a_h, origin=neck)

        self.head_pt = head_pt
        self.meso_pt = meso_pt
        def gas_pt(p):
            return rot(p, a_g)

        gaster_l = smooth(gas_pt(GASTER), n=12)
        meso_l = smooth(meso_pt(MESO), n=12)
        head_l = smooth(head_pt(HEAD), n=12)
        waist_l = jointed(meso_pt(WAIST[:2]).tolist() + gas_pt(WAIST[2:]).tolist(), [lw] * 4)
        pet_l = unary_union([jointed(gas_pt([(x, -0.1), (x, top)]) if x < 0 else [(x, -0.1), (x, top)], [lw, lw])
                             for x, top in NODES])
        neck_l = jointed([meso_pt([(7.9, -0.75)])[0], head_pt([(9.2, -0.6)])[0]], [lw, lw])
        eye_c = head_pt([EYE_C])[0]
        eye_l = affinity.rotate(affinity.scale(Point(*eye_c).buffer(1.0, 48), EYE_R[0], EYE_R[1]),
                                -(a_m + a_h), origin=tuple(eye_c))
        coxa = {k: meso_pt([v])[0] for k, v in COXA.items()}
        legs_l = []
        for name, pts in (legs or {}).items():
            base = coxa[name.replace("_f", "")]
            far = name.endswith("_f")
            w = far_w / s if far else lw
            legs_l.append((name, jointed([tuple(base)] + list(pts), [w] * (len(pts) + 1))))
        sockets = head_pt(ANT_SOCKET)
        ants_l = []
        ant_pts = []
        for i, pts in enumerate(antennae or []):
            w = aw if i == 0 else far_w / s
            q = [tuple(sockets[i])] + [tuple(v) for v in head_pt(pts)]
            ant_pts.append(q)
            ants_l.append(jointed(q, [w] * len(q)))
        grain_l = crease_l = None
        if carry is not None:
            c, L, Wd, ang = carry
            c = head_pt([c])[0]
            grain_l = grain_shape(c, L, Wd, ang + a_m + a_h)
            crease_l = grain_crease(c, L, Wd, ang + a_m + a_h)
        if jaws:
            # jaws=True: the full mandible (open on a grain); a number < 1: closed, folded in toward the face
            js = 1.0 if jaws is True else float(jaws)
            root = np.array([12.9, 0.25])
            jaws_l = [smooth(head_pt(root + (np.array(MANDIBLE) - root) * js), n=6)]
        else:
            jaws_l = []

        G = P.g
        self.gaster, self.meso, self.head = G(gaster_l), G(meso_l), G(head_l)
        self.waist, self.petiole, self.neck = G(waist_l), G(pet_l), G(neck_l)
        self.eye = G(eye_l)
        self.legs = [(n, G(l)) for n, l in legs_l]
        self.antennae = [G(a) for a in ants_l]
        self.jaws = [G(j) for j in jaws_l]
        self.grain = G(grain_l) if grain_l is not None else None
        self.crease = G(crease_l) if crease_l is not None else None
        rim = gaster_l.buffer(-0.5 / s).difference(gaster_l.buffer(-0.95 / s))
        gc = gas_pt([(-5.4, -0.1)])[0]
        # the glint sits on the side toward the light (upper left on the coin), mirrored or not
        ga = np.linspace(278, 344, 12) if P.mirror else np.linspace(196, 262, 12)
        wedge = Polygon([tuple(gc)] + [tuple(gc + 12 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                        for a in ga])
        gl = rim.intersection(wedge).buffer(0.12 / s).buffer(-0.12 / s)
        self.glint = G(gl)

        # leads (ant frame -> coin)
        lead_l = []
        lead_l += halves(eye_l.exterior.coords)
        lead_l += [LineString(catmull(gas_pt(s_), n=8)).intersection(gaster_l.buffer(0.02)) for s_ in GASTER_SEAMS]
        # the seam may run on into a leg where one crosses the thorax's edge (the builder clips it to the
        # silhouette), so it never stops short inside the outline
        legs_u = unary_union([l for _, l in legs_l]) if legs_l else Polygon()
        lead_l += [LineString(catmull(meso_pt(PRONOTUM_SEAM), n=8)).intersection(meso_l.union(legs_u).buffer(0.02))]
        lead_l += [LineString(j.exterior.coords) for j in jaws_l]
        self.leads = [G(l) for l in lead_l if not l.is_empty]
        if self.grain is not None:
            jaw_cut = unary_union(self.jaws).buffer(0.02) if self.jaws else Polygon()
            self.leads += flat(self.grain.exterior.difference(jaw_cut))
            self.crease = self.crease.difference(jaw_cut.buffer(0.2))

        body_parts = [self.gaster, self.meso, self.head, self.waist, self.petiole, self.neck]
        self.body = unary_union(body_parts)
        self.parts = body_parts + [l for _, l in self.legs] + self.antennae + self.jaws
        if self.grain is not None:
            self.parts.append(self.grain)
        # gaster bands for roles (coin mm)
        ext = lambda c: np.vstack([[c[0] + (0, -6)], c, [c[-1] + (0, 6)]])
        cuts = [np.array([(2.0, -9), (2.0, 9)])] + [ext(catmull(gas_pt(s_), n=8)) for s_ in GASTER_SEAMS] + \
               [np.array([(-14, -9), (-14, 9)])]
        self.bands = [G(Polygon(list(a_) + list(b_)[::-1]).buffer(0)).intersection(self.gaster)
                      for a_, b_ in zip(cuts[:-1], cuts[1:])]
        self.pupil = P.p1(head_pt([(EYE_C[0] + 0.38, EYE_C[1] + 0.05)])[0])
        self.halo_c = P.p1(head_pt([HALO_C])[0])
        self.halo_r = HALO_R * s
        self.avoid = [LineString(P.p(a)) for a in ant_pts] + \
                     [LineString(P.p(pts)) for pts in (legs or {}).values()]

    def role(self, pt):
        if any(j.buffer(0.02).contains(pt) for j in self.jaws):
            return "ant_jaw"
        if self.grain is not None and self.grain.buffer(0.02).contains(pt):
            return "grain"
        if self.eye.contains(pt):
            return "ant_eye"
        if self.head.buffer(0.02).contains(pt):
            return "ant_head"
        if self.meso.buffer(0.02).contains(pt):
            return "ant_thorax"
        for i, b in enumerate(self.bands):
            if b.buffer(0.02).contains(pt):
                return "ant_gaster"
        return "ant_thorax"

    def textures(self):
        G = self

        def t_red(pane, ctx):
            return hatch_lines(pane.buffer(-0.08), 0.4, 90)

        def t_gaster(pane, ctx):
            """Black glossy glass (cross-hatch), a glint scratched out of it along the lit edge."""
            reg = pane.buffer(-0.07)
            gl = ctx.T(G.glint)
            reg2 = reg.difference(gl.buffer(0.1))
            out = hatch_lines(reg2, 0.36, 45) + hatch_lines(reg2, 0.36, -45)
            if gl.intersection(reg).area > 0.05:
                out += flat(gl.exterior.intersection(reg))
            return out

        def t_grain(pane, ctx):
            """Gold glass (dots), and the furrow down the grain painted on."""
            if G.crease is None:
                return dots(pane.buffer(-0.18), 0.5, 0.075)
            cr = ctx.T(G.crease)
            out = dots(pane.buffer(-0.18).difference(cr.buffer(0.2)), 0.5, 0.075)
            return out + flat(cr.intersection(pane.buffer(-0.15)))

        return {"ant_head": t_red, "ant_thorax": t_red, "ant_gaster": t_gaster, "grain": t_grain,
                "ant_eye": lambda p, c: [], "ant_jaw": lambda p, c: solid(p)}
