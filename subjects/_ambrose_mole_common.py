"""Ambrose the Mole: the one character both of his coins share.

A European mole in profile, facing right, drawn big:
  * the BODY is one continuous outline, rump -> long round back -> head -> the long pointed snout -> chin -> chest
    -> belly: a plump velvet loaf with no neck. Dark glass (cross-hatch), split by a few leads that follow the form
    (the head) and lit along the back with a sparser hatch: the sheen on velvet. The head can be lifted;
  * the SNOUT: long, pink and pointed, a little upturned, on a wide base, ringed across like a real mole's;
  * the EYE: tiny, nearly lost in the fur (a pin-point with a scratch of light round it), or shut (a lid);
    the mouth can be a smirk;
  * the HANDS (the signature): huge spades, a broad pink palm and four long pale claws side by side, fanning a
    little and hooked at the tips; leads across the knuckles and between the claws (more claw than palm);
  * a small pink hind foot and a short stubby tail growing out of the rump.

Coordinates are design units ~ mm at s = 1, facing +x, y down, the origin in the middle of the body. A `Pose`
moves, turns, scales and (optionally) mirrors the finished figure; each hand has its own pose (wrist position and
the direction the claws point), so each coin can give him his own gesture.

Also here: helpers both coins use (smooth/blade outlines, hatching, `solid`, `snap`, `tidy`).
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


def hatch(reg, pitch, angle, minlen=0.15):
    """Straight parallel lines across a region (mm), at `angle` degrees (y down)."""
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


def solid(g, step=0.045, grow=0.02):
    """Fill a shape with nested lines so it etches solid black (mm)."""
    out, g = [], g.buffer(grow)
    while not g.is_empty:
        for p in polys(g):
            out.append(LineString(p.exterior.coords))
            out += [LineString(r.coords) for r in p.interiors]
        g = g.buffer(-step)
    return out


def snap(g):
    """Snap to a 0.002 grid (keeps GEOS happy with touching curves), then drop the fixed precision model again so
    the builder's lead buffering does not inherit it (SKILL.md, GEOS errors)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def rot(pts, ang_deg, origin=(0.0, 0.0)):
    """Turn points by ang_deg, positive = counter-clockwise as seen on the coin (y down)."""
    a = np.radians(ang_deg)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    o = np.asarray(origin, float)
    return (np.atleast_2d(np.asarray(pts, float)) - o) @ R.T + o


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold every
    piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares the longest
    edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape. (After thomas-platypus.)"""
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
    return [dict({"poly": snap(p).buffer(0.015, 4), "role": role}, **extra) for p, role, extra in items]


# ---------------------------------------------------------------------------------------------
# the Pose: mole frame -> coin mm
# ---------------------------------------------------------------------------------------------
class Pose:
    """local mole frame -> coin mm: optional mirror (x -> -x), turn `angle` degrees (positive = nose up, as seen
    on the coin), scale s, then move the origin to `at`."""

    def __init__(self, at, angle=0.0, s=1.0, mirror=False):
        self.at = np.asarray(at, float)
        self.s, self.mirror, self.angle = s, mirror, angle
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


# ---------------------------------------------------------------------------------------------
# the body, in the mole frame (facing +x, y down, origin mid-body); `bend` lifts or lowers the head
# ---------------------------------------------------------------------------------------------
BODY = [(-7.0, 0.9), (-7.05, -1.0), (-6.2, -2.75), (-4.5, -3.95), (-2.0, -4.5), (0.8, -4.4), (3.2, -3.75),
        (5.2, -2.75), (6.7, -1.95), (7.8, -1.45),                       # round back -> crown -> forehead
        (9.2, -1.12), (10.5, -0.86), (11.35, -0.58), (11.7, -0.12),     # the long snout, a touch upturned
        (11.55, 0.34), (11.05, 0.6), (9.8, 0.8), (8.3, 1.1),            # the nose pad and the snout's underside
        (7.0, 1.65), (5.4, 2.6), (3.4, 3.45), (0.5, 3.85), (-2.6, 3.85), (-5.0, 3.35), (-6.5, 2.35)]
# where the fur ends and the pink snout begins: a curve bowing back, run past the outline top and bottom
SNOUT_BASE = [(7.95, -2.15), (7.5, -0.6), (7.55, 0.85), (8.0, 1.75)]
EYE = (6.35, -1.2)
EYE_R = 0.17
MOUTH = [(9.3, 0.62), (8.4, 0.95), (7.75, 0.9)]
SMIRK = [(9.4, 0.62), (8.5, 0.98), (7.75, 0.95), (7.35, 0.62)]      # the mouth's back end turned up: smug
LID = [(5.8, -1.05), (6.35, -1.3), (6.95, -1.05)]                  # a shut eye: the lid, curved down
NOSTRIL = [(11.15, -0.2), (11.22, 0.1)]
# the head: its back edge runs from the crown down behind the cheek to the chest
HEAD_LINE = [(4.0, -4.6), (3.9, -2.4), (4.3, -0.4), (5.0, 1.4), (5.7, 3.3)]
# the sheen: a crescent of light along the round of the back, both ends on the outline
SHEEN = [(-7.5, -0.3), (-5.6, -2.0), (-3.0, -3.0), (0.0, -3.15), (2.3, -2.85), (3.7, -3.95)]
HALO_C, HALO_R = (5.7, -1.9), 3.35


def bend(pts, tilt, x0=2.0, x1=4.8, pivot=(3.4, -0.4)):
    """Lift the head: points ahead of x0 turn about the neck by up to `tilt` degrees (positive = nose up),
    blending in smoothly between x0 and x1, so the outline stays one smooth curve."""
    pts = np.atleast_2d(np.asarray(pts, float))
    out = pts.copy()
    for i, (x, y) in enumerate(pts):
        t = np.clip((x - x0) / (x1 - x0), 0.0, 1.0)
        w = t * t * (3 - 2 * t)
        if w > 0:
            out[i] = rot([(x, y)], tilt * w, origin=pivot)[0]
    return out


def hand_shape(n_claws=4, w=1.05, claw_len=3.0, tip_w=0.12, fan=12.0, palm_len=1.7, hook=0.45):
    """The spade hand in its own frame: the wrist at the origin, the claws pointing +x, the palm across y.
    Broad pale claws, side by side, fanning a little and hooked at the tips (more claw than palm, as in a mole).
    Returns (outline, palm, [knuckle line, claw separators...], claw centre lines)."""
    half = n_claws * w / 2
    palm = smooth([(-0.55, 0.0), (-0.32, -half * 0.58), (0.4, -half * 0.9), (1.2, -half), (palm_len + 0.3, -half),
                   (palm_len + 0.3, half), (1.2, half), (0.4, half * 0.9), (-0.32, half * 0.58)], n=10)
    claws, cls = [], []
    ys = (np.arange(n_claws) - (n_claws - 1) / 2) * w
    for y0 in ys:
        f = y0 / max(half - w / 2, 1e-6)
        a = np.radians(fan * f)
        d = np.array([np.cos(a), np.sin(a)])
        nv = np.array([-d[1], d[0]])
        L = claw_len * (1 - 0.12 * f * f)
        b = np.array([palm_len, y0])
        cl = [b, b + d * L * 0.5, b + d * L * 0.85 + nv * hook * 0.4, b + d * L + nv * hook]
        cls.append(cl)
        claws.append(blade(cl, [w, w * 0.96, w * 0.62, tip_w], n=12))
    out = unary_union([palm] + claws).buffer(0.04).buffer(-0.04)
    lines = [LineString([(palm_len, -half - 1.0), (palm_len, half + 1.0)])]       # the knuckles
    for i in range(n_claws - 1):                                                  # between the claws
        y = (ys[i] + ys[i + 1]) / 2
        f = y / max(half - w / 2, 1e-6)
        a = np.radians(fan * f)
        lines.append(LineString([(palm_len, y), (palm_len + np.cos(a) * claw_len * 1.2,
                                                 y + np.sin(a) * claw_len * 1.2)]))
    return out, palm, lines, cls


class HandPose:
    """Hand frame -> mole frame: wrist at `at`, the claws pointing `ang` degrees (y down, 0 = forward +x),
    `flip` mirrors across the hand's axis, scale s."""

    def __init__(self, at, ang, s=1.0, flip=False):
        self.at, self.ang, self.s, self.flip = np.asarray(at, float), ang, s, flip

    def p(self, pts):
        a = np.radians(self.ang)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = np.atleast_2d(np.asarray(pts, float)) * [1, -1 if self.flip else 1]
        return (q @ R.T) * self.s + self.at

    def g(self, geom):
        a = np.radians(self.ang)
        c, s_ = np.cos(a) * self.s, np.sin(a) * self.s
        fy = -1 if self.flip else 1
        return affinity.affine_transform(geom, [c, -s_ * fy, s_, c * fy, self.at[0], self.at[1]])


class Mole:
    """Ambrose placed by Pose P.

    hands: [(HandPose, near?), ...] in the mole frame. A near hand lies over the body; a far hand behind it.
    feet:  [(heel, toe), ...] in the mole frame (small pink hind feet).
    tail:  centreline of the short tail (mole frame), or None.
    clip:  a polygon in COIN mm; the body is cut by it (e.g. the molehill he comes up out of), or None.
    """

    def __init__(self, P, hands, feet=None, tail=None, clip=None, eye_shut=False, head_tilt=0.0, smirk=False):
        self.P = P
        G = P.g
        B = lambda pts: [tuple(q) for q in bend(pts, head_tilt)]
        body_l = smooth(B(BODY), n=14)
        right_of = lambda pts: Polygon(list(catmull(pts, n=10)) + [(16, pts[-1][1] + 6), (16, pts[0][1] - 6)]).buffer(0)
        snout_base, head_line = B(SNOUT_BASE), B(HEAD_LINE)
        snout_l = body_l.intersection(right_of(snout_base))
        head_l = body_l.intersection(right_of(head_line)).difference(snout_l)
        sheen_cut = Polygon(list(catmull(SHEEN, n=10)) + [(SHEEN[-1][0], -9), (SHEEN[0][0], -9)]).buffer(0)
        sheen_l = body_l.intersection(sheen_cut).difference(head_l.buffer(0.01))

        hand_l, palm_l, line_l, claw_cl = [], [], [], []
        for hp, near in hands:
            o, pm, lines, cls = hand_shape()
            hand_l.append((hp.g(o), near))
            palm_l.append(hp.g(pm))
            line_l.append([hp.g(l) for l in lines])
            claw_cl.append([hp.p(c) for c in cls])
        foot_l = []
        for heel, toe in (feet or []):
            heel, toe = np.asarray(heel, float), np.asarray(toe, float)
            d = (toe - heel) / np.linalg.norm(toe - heel)
            nv = np.array([-d[1], d[0]])
            L = np.linalg.norm(toe - heel)
            # a little pink hind foot: narrow at the heel (tucked under him), broad and round at the toes
            foot_l.append(smooth([tuple(p) for p in [heel - nv * 0.32, heel + d * L * 0.5 - nv * 0.55,
                                                     toe - nv * 0.5 + d * 0.15, toe + d * 0.45, toe + nv * 0.5 + d * 0.15,
                                                     heel + d * L * 0.5 + nv * 0.5, heel + nv * 0.32,
                                                     heel - d * 0.22]], n=8))
        tail_l = None
        if tail:
            # a short tail, thick at the root and blunt at the tip, growing out of the rump with a fillet
            t = blade(tail, [1.5, 1.3, 1.15], n=8).union(Point(*tail[-1]).buffer(0.58, 16))
            tail_l = unary_union([body_l, t]).buffer(0.3).buffer(-0.3).difference(body_l)
            tail_l = max(polys(tail_l), key=lambda g: g.area)

        # ---- coin mm
        def cut(g):
            return g if clip is None else g.difference(clip)

        self.clip = clip
        self.body = cut(G(body_l))
        self.snout = cut(G(snout_l))
        self.head = cut(G(head_l))
        self.sheen = cut(G(sheen_l))
        self.hands = [(G(h), near) for h, near in hand_l]
        self.palms = [G(p) for p in palm_l]
        self.hand_lines = [[G(l) for l in ls] for ls in line_l]
        self.claw_cl = [[P.p(c) for c in cls] for cls in claw_cl]
        self.feet = [cut(G(f)) for f in foot_l]
        self.tail = cut(G(tail_l)) if tail_l is not None else None

        near_hands = unary_union([h for h, near in self.hands if near] or [Polygon()])
        far_hands = unary_union([h for h, near in self.hands if not near] or [Polygon()])
        self.near_hands, self.far_hands = near_hands, far_hands

        # ---- leads: each piece's outline wherever it lies over another
        inside = self.body.buffer(0.02)
        leads = [cut(G(curve(snout_base, n=8))).intersection(inside),
                 cut(G(curve(head_line, n=10))).intersection(inside),
                 cut(G(curve(SHEEN, n=10))).intersection(inside)]
        leads = [l.difference(near_hands.buffer(-0.01)) for l in leads]
        for (h, near), ls in zip(self.hands, self.hand_lines):
            if near:
                vis = h
                leads.append(h.exterior)
            else:
                cover = unary_union([self.body, near_hands])
                vis = h.difference(cover)
                leads.append(h.exterior.difference(cover.buffer(-0.01)))
            for l in ls:
                leads.append(l.intersection(vis.buffer(0.02)))
        for f in self.feet:
            if not f.is_empty:
                leads.append(f.boundary.difference(near_hands.buffer(-0.01)))
        if self.tail is not None and not self.tail.is_empty:
            leads.append(self.body.exterior.intersection(self.tail.buffer(0.05)))   # where it leaves the rump
        self.leads = [l for l in leads if not l.is_empty]

        self.parts = [p for p in [self.body] + [h for h, _ in self.hands] + self.feet +
                      ([self.tail] if self.tail is not None else []) if not p.is_empty]

        self.eye = P.p1(B([EYE])[0])
        self.eye_r = EYE_R * P.s
        self.eye_shut = eye_shut
        self.lid = G(curve(B(LID), n=6)) if eye_shut else None
        self.mouth = G(curve(B(SMIRK if smirk else MOUTH), n=6))
        self.nostril = G(LineString(B(NOSTRIL)))
        self.halo_c = P.p1(B([HALO_C])[0])
        self.snout_axis = [P.p1(q) for q in B([(7.4, -0.2), (11.7, 0.1)])]
        self.halo_r = HALO_R * P.s
        self.all = unary_union(self.parts)

    # ------------------------------------------------------------------ roles
    def role(self, pt):
        for (h, near), pm in list(zip(self.hands, self.palms))[::-1]:
            if near and h.buffer(0.02).contains(pt):
                return "mole_pink" if pm.buffer(0.02).contains(pt) else "mole_claw"
        if self.snout.buffer(0.02).contains(pt):
            return "mole_pink"
        if any(f.buffer(0.02).contains(pt) for f in self.feet):
            return "mole_pink"
        if self.tail is not None and self.tail.buffer(0.02).contains(pt):
            return "mole_pink"
        if self.body.buffer(0.02).contains(pt):
            if self.sheen.buffer(0.02).contains(pt):
                return "mole_sheen"
            if self.head.buffer(0.02).contains(pt):
                return "mole_head"
            return "mole_velvet"
        for (h, near), pm in zip(self.hands, self.palms):
            if h.buffer(0.02).contains(pt):
                return "mole_pink" if pm.buffer(0.02).contains(pt) else "mole_claw"
        return "mole_velvet"

    # ------------------------------------------------------------------ textures (mm)
    def textures(self):
        M = self

        def eye_free(pane, ctx):
            if M.eye_shut:
                e = ctx.T(M.lid).buffer(0.26)
            else:
                e = Point(*ctx.Tp([M.eye])[0]).buffer(max(M.eye_r * ctx.k, 0.15) + 0.24)
            return pane.buffer(-0.07).difference(e)

        def velvet(pane, ctx):
            """Black velvet: close cross-hatch."""
            reg = eye_free(pane, ctx)
            return hatch(reg, 0.3, 45) + hatch(reg, 0.3, -45)

        def head(pane, ctx):
            """The head: velvet, the eye scratched out of it (or, shut, its lid drawn in the scratch)."""
            reg = eye_free(pane, ctx)
            out = hatch(reg, 0.34, 45) + hatch(reg, 0.34, -45)
            if M.eye_shut:
                out += flat(ctx.T(M.lid).intersection(pane.buffer(-0.05)))
            return out

        def sheen(pane, ctx):
            """Light on the round of the back: the velvet opened right up."""
            reg = eye_free(pane, ctx)
            return hatch(reg, 0.55, 45) + hatch(reg, 0.55, -45)

        def pink(pane, ctx):
            """Pink: pale red, so vertical lines, spaced wide. The snout instead is ringed across, like a
            mole's (a soft, wrinkled, bendy nose)."""
            a, b = [np.asarray(ctx.Tp([q])[0]) for q in M.snout_axis]
            if pane.buffer(0.05).contains(Point(*((a + b) / 2))) or pane.distance(Point(*((a + b) / 2))) < 0.3:
                d = (b - a) / np.linalg.norm(b - a)
                n = np.array([-d[1], d[0]])
                reg = pane.buffer(-0.12)
                out = []
                L = np.linalg.norm(b - a)
                for t in np.arange(0.45, L + 0.5, 0.42):
                    c = a + d * t
                    out += flat(LineString(catmull([c - n * 1.6 - d * 0.12, c, c + n * 1.6 - d * 0.12], n=8))
                                .intersection(reg))
                return [l for l in out if l.length > 0.15]
            return hatch(pane.buffer(-0.1), 0.6, 90)

        def claw(pane, ctx):
            """Pale horn: clear glass, the line of each claw painted down its middle."""
            reg = pane.buffer(-0.2)
            out = []
            for cls in M.claw_cl:
                for c in cls:
                    out += flat(ctx.T(LineString(catmull(c[:-1], n=6))).intersection(reg))
            return [l for l in out if l.length > 0.3]

        return {"mole_velvet": velvet, "mole_head": head, "mole_sheen": sheen, "mole_pink": pink, "mole_claw": claw}
