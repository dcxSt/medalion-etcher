"""Microbus the Tardigrade: the water bear himself, shared by both sides of the coin.

A tardigrade in profile, facing right, drawn big and plump like a little bear:
  * one continuous outline for the barrel body: a domed head drawn down to a short tube mouth,
    four trunk segments whose puffy rolls show as bumps along the back and creases along the
    belly, and a round rump;
  * the round tube mouth: a ring of lip round a dark "o" at the tip of the head;
  * a small eye spot under a heavy, contented lid: serene;
  * eight stubby legs, one pair under each trunk segment, the last pair at the rump pointing
    back. The near four are clear glass with two soft wrinkles; the far four are in shadow (dark
    glass). Walking, each far leg shows as a dark strip just ahead of its near partner; floating,
    the far legs are foreshortened stubs hanging between the near ones. The near feet carry three
    tiny hooked claws, thin enough that the outline lead fills them: they etch as solid hooks.

Each segment is one pane of glass, split from the next by a curved lead that wraps round the
barrel, and shaded with a little hatching where the roll turns away from the light.

Gaps between neighbouring claws and feet too narrow to hold glass (under ~0.36 mm, or enclosed
pockets under 0.8 mm^2) are closed in the silhouette, so they etch solid instead of leaving crumbs.

The figure is drawn once in a local frame (x forward, y down, origin mid-body, ~23 mm from rump
to mouth at s=1). A Pose turns, scales and moves it onto the medallion (mm); each side picks a
leg pose from LEG_POSES and places him.
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def blade(cl, widths, n=12):
    """Tapered blade along a smooth centreline; widths are interpolated along it."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]]); t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]; s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def hatch(reg, pitch, angle, minlen=0.15):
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


def solid(shape, step=0.04):
    """Fill a shape solid with nested lines (it etches black, like a lead)."""
    out, g = [], shape.buffer(-0.02)
    while not g.is_empty:
        out += flat(g.boundary)
        g = g.buffer(-step)
    return [l for l in out if l.length > 0.05]


def rot(v, deg):
    a = np.radians(deg)
    return np.array([v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a)])


class Pose:
    """local frame -> medallion mm: turn `angle` degrees counter-clockwise as seen on the coin
    (y points down), scale by s, then move the local origin to `at`."""

    def __init__(self, at, angle=0.0, s=1.0):
        self.at = np.asarray(at, float)
        a = np.radians(-angle)
        self.R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
        self.s = s
        self.angle = angle

    def p(self, pts):
        return np.atleast_2d(np.asarray(pts, float)) @ self.R.T + self.at

    def p1(self, pt):
        return np.asarray(self.p([pt])[0])

    def v(self, vec):
        return np.asarray(vec, float) @ self.R.T

    def g(self, geom):
        M = self.R
        return affinity.affine_transform(geom, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], self.at[0], self.at[1]])


# ---------------------------------------------------------------- the body, local frame (mm at s=1)
# segment joints along the body (x): head | s1 | s2 | s3 | s4 (the rump segment)
SEG_X = [5.7, 2.0, -1.8, -5.6]
# the outline: from the mouth over the head and the back to the rump, then along the belly
OUTLINE = [
    (11.95, -0.3), (11.75, -1.05), (10.85, -1.45), (10.2, -2.0), (9.65, -3.3),   # tube mouth, the stop, forehead
    (8.5, -4.85), (7.0, -5.5),                                        # crown
    (5.7, -5.05),                                                     # neck crease
    (3.85, -6.45), (2.0, -5.8),                                       # s1 roll, crease
    (0.1, -6.85), (-1.8, -6.15),                                      # s2 roll, crease
    (-3.7, -6.8), (-5.6, -6.05),                                      # s3 roll, crease
    (-7.6, -5.85), (-9.6, -4.35), (-10.85, -1.6),                     # s4 roll, rump
    (-10.75, 1.45), (-9.55, 3.4),
    (-7.6, 4.4), (-5.6, 3.85),                                        # belly: s4, crease
    (-3.7, 4.8), (-1.8, 4.1),                                         # s3, crease
    (0.1, 4.8), (2.0, 4.05),                                          # s2, crease
    (3.85, 4.4), (5.7, 3.4),                                          # s1, crease
    (7.6, 2.95), (9.3, 2.1), (10.35, 1.25), (10.95, 0.85), (11.8, 0.55),   # throat, chin, under the tube
]
# the round tube mouth at the front of the head: its lip (a ring) round a wide dark "o", seen a
# little from the front
MOUTH_C = (11.42, -0.25)
MOUTH_LIP = (0.5, 0.74)
EYE_C, EYE_R = (8.75, -2.6), 0.48
HALO_C, HALO_R = (7.2, -2.9), 5.0

# where the legs leave the belly (near side), under the middle of each trunk segment
LEG_ROOT = {"l1": (3.85, 3.2), "l2": (0.1, 3.5), "l3": (-3.7, 3.5), "l4": (-8.3, 2.8)}
FAR_SHIFT = np.array([0.5, -0.45])              # default offset of the far legs: a little forward and higher

# leg poses: (angle from straight down, + = toward the head; bend at the foot; length) per leg,
# for the near side and the far side. A length > 5 is a ground line (local y) the claw tips must
# reach. far_shift moves the far legs' roots; claws fans the near claws (degrees round the foot).
LEG_POSES = {
    # walking calmly on a level floor: the far legs parallel to the near ones, each showing as a
    # dark strip that runs into the next near leg (no thin gaps); the rump legs held back
    "walk": {
        "near": {"l1": (-3, 10, 7.85), "l2": (-3, 10, 7.85), "l3": (-3, 10, 7.85), "l4": (-60, 18, 2.6)},
        "far": {"l1": (-3, 10, 7.6), "l2": (-3, 10, 7.6), "l3": (-3, 10, 7.6), "l4": (-60, 18, 2.5)},
        "far_shift": (1.95, -0.4),
        "far_shift_l4": (0.3, -0.25),                  # the far rump leg hides behind the near one
    },
    # floating: legs hang loose and splayed, the far ones foreshortened between them, claws relaxed
    "float": {
        "near": {"l1": (30, 22, 3.4), "l2": (10, 18, 3.35), "l3": (-10, 16, 3.35), "l4": (-50, 14, 3.2)},
        "far": {"l1": (30, 22, 2.3), "l2": (10, 18, 2.3), "l3": (-10, 16, 2.3), "l4": (-50, 14, 3.0)},
        "far_shift": (1.95, -0.4),
        "claws": (-60, -18, 20),
        "claws_l4": (-40, 0, 40),                     # the rump feet: one claw meets the ring
        "far_shift_l4": (0.3, -0.25),                  # the far rump leg hides behind the near one
    },
}
LEG_W = (2.75, 2.35, 2.0)                         # root, middle, foot


def _leg(root, ang, bend, L, scale, claw_spread):
    d0 = rot(np.array([0.0, 1.0]), -ang)                 # down, turned toward +x for ang > 0
    d1 = rot(d0, -bend)                                  # the foot bends a little further forward
    w0, w1, w2 = (w * scale for w in LEG_W)
    p1 = root + d0 * L * 0.55
    end = p1 + d1 * L * 0.45
    col = blade([tuple(root - d0 * 0.8), tuple(root), tuple(p1), tuple(end)], [w0, w0, w1, w2], n=10)
    foot = Point(*end).buffer(w2 / 2, 32)
    leg = unary_union([col, foot]).buffer(0.25).buffer(-0.25)
    claws = []
    for phi in claw_spread:
        u = rot(d1, -phi)                                # spread round the foot's tip
        b = end + u * (w2 / 2 - 0.2 * scale)
        m = b + u * 0.5 * scale
        tip_dir = rot(u, -70) if u[0] >= -0.15 else rot(u, 70)    # each hook curls down toward the ground
        t = m + (u * 0.25 + tip_dir * 0.4) * scale
        claws.append(blade([tuple(b), tuple(m), tuple(t)], [0.24 * scale, 0.17 * scale, 0.04 * scale], n=8))
    return leg, unary_union(claws), LineString([tuple(root), tuple(p1), tuple(end)])


def leg_local(root, ang, bend, length, scale=1.0, claw_spread=(-62, -4, 50)):
    """A stubby leg: a soft tapered column from the belly, the foot rounded, three hooked claws.
    ang: degrees from straight down, + toward the head (+x). length > 5 means: a ground line
    (local y) that the claw tips must just reach. Returns (leg, claws, centreline)."""
    root = np.asarray(root, float)
    if length > 5:
        ground, L = length, (length - root[1]) * 0.75
        for _ in range(8):
            _, cl, _ = _leg(root, ang, bend, L, scale, claw_spread)
            L += (ground - cl.bounds[3]) / max(np.cos(np.radians(ang)), 0.3)
    else:
        L = length * scale
    return _leg(root, ang, bend, L, scale, claw_spread)


class Microbus:
    """Microbus placed on the medallion by a Pose (mm). legs: a key of LEG_POSES."""

    def __init__(self, pose, legs="walk"):
        self.pose = P = pose
        body = smooth(OUTLINE, n=14)

        LP = LEG_POSES[legs]
        near, far, claws_n, cls = {}, {}, [], []
        for k, (ang, bend, ln) in LP["near"].items():
            lg, cl, c = leg_local(LEG_ROOT[k], ang, bend, ln,
                                  claw_spread=LP.get("claws_" + k, LP.get("claws", (-62, -4, 50))))
            near[k] = lg
            claws_n.append(cl)
            cls.append(c)
        for k, (ang, bend, ln) in LP["far"].items():
            shift = LP.get("far_shift_" + k, LP.get("far_shift", FAR_SHIFT))
            lg, _, c = leg_local(np.asarray(LEG_ROOT[k]) + np.asarray(shift), ang, bend, ln, scale=0.93)
            far[k] = lg                                  # (in shadow: no claws drawn on the far feet)
            cls.append(c)
        near_u = unary_union(list(near.values()))
        far_u = unary_union(list(far.values()))
        claws = unary_union(claws_n)

        # ---- local geometry -> mm
        G = P.g
        self.body = G(body)
        self.near_u, self.far_u = G(near_u), G(far_u)
        self.claws = G(claws)
        self.figure = G(unary_union([body, near_u, far_u]).buffer(0))
        # close gaps too narrow to hold glass (between neighbouring claws and feet): they fill solid
        whole = unary_union([self.figure, self.claws]).buffer(0.18, 16).buffer(-0.18, 16)
        # and pockets enclosed by claws and feet, too small for glass, fill solid as well
        whole = unary_union([Polygon(g.exterior.coords, [h.coords for h in g.interiors if Polygon(h).area > 0.8])
                             for g in getattr(whole, "geoms", [whole])])
        self.parts = [whole]
        self.leg_lines = [G(c) for c in cls]

        # ---- leads: segment joints wrapping round the barrel (bowed toward the rump); the near legs'
        # outlines below the belly and the belly line across them; the far legs' visible outlines
        seg_leads = []
        for i, x in enumerate(SEG_X):
            bow = 0.85
            c = catmull([(x + 0.5, -8.5), (x - bow * 0.7, -3.2), (x - bow, 0.2), (x - bow * 0.7, 3.0),
                         (x + 0.5, 7.5)], n=14)
            seg_leads.append(LineString(c).intersection(body))
        leads = list(seg_leads)
        for k, lg in near.items():
            leads.append(lg.exterior.difference(body.buffer(-0.02)))
            leads.append(body.exterior.intersection(lg.buffer(0.03)))            # the belly line over it
        for k, lg in far.items():
            leads.append(lg.exterior.difference(body.buffer(-0.02)).difference(near_u.buffer(-0.02)))
            leads.append(body.exterior.intersection(lg.buffer(0.03)).difference(near_u.buffer(-0.02)))
        self.leads = [G(l) for l in leads if not l.is_empty]

        # ---- zones for roles (mm)
        head_zone = Polygon(list(seg_leads[0].coords) + [(20, 9), (20, -9)]).buffer(0)
        self.head_zone = G(head_zone)
        self.belly_dir = P.v((0.0, 1.0)) / P.s           # "down" for the figure, in mm

        # ---- face: the eye spot under a heavy lid; the mouth's lip and dark "o"
        e = np.asarray(EYE_C)
        lid_y = e[1] - EYE_R * 0.1
        eye_shape = Point(*e).buffer(EYE_R, 32).intersection(
            Polygon([(e[0] - 2, lid_y), (e[0] + 2, lid_y), (e[0] + 2, e[1] + 2), (e[0] - 2, e[1] + 2)]))
        lid = LineString(catmull([(e[0] - EYE_R - 0.3, lid_y + 0.14), (e[0], lid_y - 0.1),
                                  (e[0] + EYE_R + 0.28, lid_y + 0.16)], n=8))
        mc = np.asarray(MOUTH_C)
        lip = affinity.scale(Point(*mc).buffer(1.0, 40), *MOUTH_LIP)
        hole = affinity.scale(Point(*(mc + (0.04, 0.0))).buffer(1.0, 40), MOUTH_LIP[0] * 0.56, MOUTH_LIP[1] * 0.64)
        self.lip, self.mouth = G(lip), G(hole)
        self.leads.append(G(LineString(lip.exterior.coords)))
        self.details = [G(lid)] + [G(l) for l in solid(eye_shape)] + [G(l) for l in solid(hole)]
        self.eyes = []
        self.halo = (tuple(P.p1(HALO_C)), HALO_R * P.s)
        self.avoid = list(self.leg_lines)

    def role(self, pt):
        """Role of a glass piece inside the figure; pt in design units (mm on the medallion)."""
        if self.lip.buffer(0.02).contains(pt):
            return "tg_lip"
        if self.near_u.contains(pt) and not self.body.buffer(-0.1).contains(pt):
            return "tg_leg"
        if self.far_u.contains(pt) and not self.body.buffer(-0.1).contains(pt):
            return "tg_leg_far"
        if self.head_zone.contains(pt):
            return "tg_head"
        return "tg_seg"

    # ------------------------------------------------------------ textures (mm)
    def textures(self):
        down = self.belly_dir / np.linalg.norm(self.belly_dir)
        light = np.array([-0.6, -0.8])

        def shade_side(pane, depth, pitch, angle):
            """Hatch the side of a pane away from the light (and toward the belly)."""
            sh = pane.difference(affinity.translate(pane, -down[0] * depth + light[0] * 0.3,
                                                    -down[1] * depth + light[1] * 0.3))
            return hatch(sh.buffer(-0.12), pitch, angle, 0.25)

        def seg(pane, ctx):
            """A puffy roll: shaded where it turns away from the light (its lower and front edges)."""
            lx, ly = light
            away = pane.difference(affinity.translate(pane, -lx * 1.0, -ly * 1.0))
            return hatch(away.buffer(-0.14), 0.34, -35, 0.3)

        def head(pane, ctx):
            return shade_side(pane, 1.2, 0.36, -35)

        def leg(pane, ctx):
            """Two soft wrinkles round the stubby leg."""
            out = []
            c = min(self.leg_lines, key=lambda l: l.distance(pane.representative_point()))
            for f in (0.42, 0.68):
                p = np.array(c.interpolate(f, normalized=True).coords[0])
                q = np.array(c.interpolate(min(f + 0.05, 1), normalized=True).coords[0])
                t = (q - p) / np.linalg.norm(q - p)
                n = np.array([-t[1], t[0]])
                arc = LineString(catmull([p - n * 1.6 - t * 0.05, p + t * 0.22, p + n * 1.6 - t * 0.05], n=10))
                out += flat(arc.intersection(pane.buffer(-0.2)))
            return [l for l in out if l.length > 0.4]

        def leg_far(pane, ctx):
            reg = pane.buffer(-0.08)
            return hatch(reg, 0.34, 60) + hatch(reg, 0.34, -30)

        def blank(pane, ctx):
            return []

        return {"tg_seg": seg, "tg_head": head, "tg_leg": leg, "tg_leg_far": leg_far, "tg_lip": blank}
