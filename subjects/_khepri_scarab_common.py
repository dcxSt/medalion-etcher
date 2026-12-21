"""Khepri the Scarab: the beetle himself, shared by both sides of the coin.

He is seen from behind, as on a scarab amulet: the toothed head shield (a fan of six
teeth, the middle pair longest), the broad pronotum, the two domed wing cases with the
suture between them. On both sides he stands on his head the way a dung beetle pushes its
ball, rear up, his long hind legs reaching back to the sun (the medallion's hole), so we
look at his back. He is black glass (cross-hatched) with a glint scratched out of each
wing case and the pronotum, as a glass painter would; his legs are solid lead strokes,
jointed and spined, the front tibiae toothed for digging.

The body is drawn once in a local frame: the midline is x = 0, the head points down (+y),
the joint between pronotum and wing cases is y = 0; about 14 mm long. A Pose turns,
scales and moves it onto the medallion (mm). Each side poses his legs with jointed() and
spines(); the feet that press on the sun are arcs on its rim, drawn by each side.
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import DEFAULT_MEDALLION, catmull, load_json


def limits(style):
    """Where the builder lets a subject go (mm): hole centre, medallion centre, the keep-clear
    radius round the hole's collar and the subject's limit inside the ring. Same sums as the builder."""
    med = load_json(DEFAULT_MEDALLION)
    F, W = style["frame"], style["leads_mm"]
    D = med["diameter_mm"]
    hc = np.array([med["hole"].get("center_from_left_mm", D / 2), med["hole"]["center_from_top_mm"]])
    col_out = med["hole"]["diameter_mm"] / 2 + med["clearance"]["min_gap_hole_edge_mm"] + W["border"] / 2 + 0.02 \
        + F["collar_band_mm"]
    r_ring = D / 2 - med["clearance"]["min_gap_rim_mm"] - W["border"] / 2 - 0.02 - F["ring_band_mm"]
    return {"hc": hc, "c0": np.array([D / 2, D / 2]),
            "r_keep": col_out + W["ring"] / 2 + F["subject_gap_to_collar_mm"],
            "r_ok": r_ring - W["ring"] / 2 - F["subject_gap_to_ring_mm"]}


def on_sun(lim, a_deg, dr=0.19):
    """A point just outside the sun's keep-clear ring, at angle a_deg (y down)."""
    a = np.radians(a_deg)
    return tuple(lim["hc"] + (lim["r_keep"] + dr) * np.array([np.cos(a), np.sin(a)]))


def rim_foot(lim, a0, a1, w0=0.3, w1=0.22):
    """A tarsus pressed flat along the sun's rim from angle a0 to a1 (deg): an arc concentric with the
    hole, its inner edge on the keep-clear ring, so the foot lies against the collar with only the
    builder's minimum gap between them."""
    a = np.radians(np.linspace(a0, a1, 24))
    w = np.linspace(w0, w1, 24)
    r_in = lim["r_keep"] + 0.01
    inner = [lim["hc"] + r_in * np.array([np.cos(t), np.sin(t)]) for t in a]
    outer = [lim["hc"] + (r_in + ww) * np.array([np.cos(t), np.sin(t)]) for t, ww in zip(a, w)]
    return Polygon(inner + outer[::-1]).buffer(0)


def check_pin(ctx, name, tol_k=0.02, tol_off=0.25):
    """The feet on the sun are drawn in mm for a 1:1 placement; warn if the builder drifted from it."""
    import warnings
    if abs(ctx.k - 1) > tol_k or np.hypot(*ctx.off) > tol_off:
        warnings.warn(f"{name}: placement drifted to k={ctx.k:.4f}, off=({ctx.off[0]:.2f}, {ctx.off[1]:.2f}); "
                      f"the feet may no longer sit on the sun - re-check the contacts")


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def mirror_pts(pts):
    return [(-x, y) for x, y in pts]


def both(pts):
    """Right half (x >= 0, listed from the midline round) -> the whole symmetric ring."""
    return list(pts) + mirror_pts(pts[::-1])


class Pose:
    """local beetle frame -> medallion mm: turn `angle` degrees counter-clockwise as seen on
    the coin (y points down), scale by s, then move the local origin to `at`."""

    def __init__(self, at, angle=0.0, s=1.0):
        self.at = np.asarray(at, float)
        a = np.radians(-angle)
        self.R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
        self.s = s

    def p(self, pts):
        return np.atleast_2d(np.asarray(pts, float)) @ self.R.T + self.at

    def p1(self, pt):
        return np.asarray(self.p([pt])[0])

    def v(self, vec):
        return np.asarray(vec, float) @ self.R.T

    def g(self, geom):
        M = self.R
        return affinity.affine_transform(geom, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], self.at[0], self.at[1]])


# ---------------------------------------------------------------- the body, local frame (mm)
# right halves, from the midline round to the midline; mirrored for the left
ELYTRA_R = [(0.0, 0.35), (2.1, 0.3), (3.75, 0.1), (4.35, -0.8), (4.55, -2.1), (4.45, -3.6), (4.0, -5.0),
            (3.1, -6.2), (1.75, -6.95), (0.0, -7.2)]
PRONOTUM_R = [(0.0, -0.25), (2.5, -0.2), (3.95, 0.05), (4.45, 1.15), (4.4, 2.45), (3.95, 3.55), (3.45, 4.2),
              (2.7, 4.0), (1.5, 3.7), (0.0, 3.6)]
HEAD_C = (0.0, 3.35)          # centre of the head shield's fan
HEAD_R0 = 2.95                # its radius between the teeth
TEETH = [(14.0, 0.5, 9.0), (46.0, 0.62, 9.0), (77.0, 0.72, 8.5)]   # (angle from +x toward the head, height, half-width deg)


def head_outline():
    """The head shield: a fan whose rim carries six teeth (three a side), the middle pair longest."""
    pts = []
    for a in np.arange(-25.0, 205.01, 1.0):
        aa = a if a <= 90 else 180 - a                 # mirror symmetric
        r = HEAD_R0
        for c, h, w in TEETH:
            d = abs(aa - c)
            if d < w:
                r = max(r, HEAD_R0 + h * (1 - d / w))
        pts.append((HEAD_C[0] + r * np.cos(np.radians(a)), HEAD_C[1] + r * np.sin(np.radians(a))))
    return Polygon(pts).buffer(0)


ELYTRA = both(ELYTRA_R)
PRONOTUM = both(PRONOTUM_R)

# where the legs leave the body (right side; mirror x for the left)
COXA = {"front": (3.3, 3.5), "mid": (3.95, -0.7), "hind": (3.7, -2.5)}

# a glint on each wing case (right one; mirror for the left). It is PAINTED, as glass painters do it:
# the dark trace is scratched away there, so no lead rings it.
SHINE_R = [(2.75, -1.05), (3.45, -1.55), (3.75, -2.75), (3.55, -4.15), (2.95, -5.35), (2.62, -5.25), (3.05, -4.1),
           (3.2, -2.8), (3.0, -1.75)]
# a glint on the pronotum, toward the light (left of the midline), also painted
PRO_SHINE = [(-3.65, 1.35), (-3.3, 0.75), (-2.5, 0.5), (-1.7, 0.55), (-2.45, 0.8), (-3.1, 1.15)]


def hatch_lines(reg, pitch, angle):
    """Parallel lines across a region (mm)."""
    if reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0]); R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    return [LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg) for k in np.arange(-R, R, pitch)]


def jointed(pts, widths):
    """An insect leg: straight segments with sharp joints (mm), widths at each joint.
    Kept under ~0.45 mm wide so the outline lead fills it: it etches as one solid stroke."""
    pts = [np.asarray(p, float) for p in pts]
    out = []
    for (p0, w0), (p1, w1) in zip(zip(pts[:-1], widths[:-1]), zip(pts[1:], widths[1:])):
        d = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([-d[1], d[0]])
        out.append(Polygon([tuple(p0 + n * w0 / 2), tuple(p1 + n * w1 / 2), tuple(p1 - n * w1 / 2), tuple(p0 - n * w0 / 2)]))
    for p, w in zip(pts[1:-1], widths[1:-1]):
        out.append(Point(*p).buffer(w / 2, 16))
    return unary_union(out).buffer(0)


def spines(p0, p1, side, fs, size, width=0.3):
    """Spikes along one side of a straight leg segment p0->p1 (side +1/-1), leaning toward p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([-d[1], d[0]]) * side
    out = []
    for f in fs:
        p = p0 + (p1 - p0) * f
        tip = p + n * size + d * size * 0.55
        out.append(Polygon([tuple(p - d * width / 2 - n * 0.1), tuple(tip), tuple(p + d * width / 2 - n * 0.1)]).buffer(0))
    return out


class Beetle:
    """Khepri's body placed on the medallion by a Pose (mm)."""

    def __init__(self, pose):
        self.pose = P = pose
        self.elytra = P.g(smooth(ELYTRA, n=14))
        self.pronotum = P.g(smooth(PRONOTUM, n=14))
        self.head = P.g(head_outline())
        self.body = unary_union([self.elytra, self.pronotum, self.head]).buffer(0.15).buffer(-0.15)
        glint = smooth(SHINE_R, n=10)
        self.glints = [P.g(glint), P.g(affinity.scale(glint, -1, 1, origin=(0, 0))), P.g(smooth(PRO_SHINE, n=10))]
        L = lambda pts: LineString(P.p(pts))
        self.suture = L([(0, -0.2), (0, -7.6)])          # starts on the pronotum's rear edge
        self.coxa = {k: P.p1(v) for k, v in COXA.items()}
        self.coxa_l = {k: P.p1((-v[0], v[1])) for k, v in COXA.items()}
        self.head_c = P.p1((0, 4.6))                   # the halo's centre

    def glossy(self, ctx, pane, pitch=0.36):
        """Black glass (cross-hatched) with the glints scratched out of it, clear."""
        reg = pane.buffer(-0.07)
        g = unary_union([ctx.T(q) for q in self.glints])
        reg2 = reg.difference(g.buffer(0.16))
        out = []
        for ang in (45, -45):
            out += hatch_lines(reg2, pitch, ang)
        for q in getattr(g, "geoms", [g]):                # the glint's crisp painted edge
            if reg.contains(q.centroid):
                out.append(q.exterior.intersection(reg))
        return out

    def leads(self):
        # the pronotum's outline is the joint with the wing cases behind and the head in front;
        # the wing cases and head need no lead of their own (the rest of them is the body outline)
        return [self.suture, self.pronotum.exterior]
