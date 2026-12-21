"""Lucia the Firefly: the one character both of her coins share.

A firefly (a Photinus-type beetle) in profile, in flight, drawn big and slim so she reads as a beetle,
not a bee:
  * one slim outline for the small pale head, the thorax and the long abdomen, all dark glass and
    unstriped, swelling a little at the tail into the lantern;
  * the pronotum shield, a rounded hood over the thorax with its front edge overhanging the head: a pale
    rim painted round a rosy field (red: vertical hatching), one dark spot in the middle;
  * the two long black wing cases (elytra), the main dark shape, each with the pale edge a real
    firefly has; the near one lies along her back, the far one is lifted a little behind it, and the
    gauzy hind wing (clear, one leaded vein) is raised above them for flight;
  * a small black eye, thread antennae and slender jointed legs, all thin enough that the outline lead
    fills them solid (they etch as strokes);
  * the LANTERN: the last two abdomen segments, the clearest glass on the coin (fine rays painted from
    a bright heart), and round it her GLOW, a starburst of long and short points (glow rings and light
    streaks by turns, leaded between the rays) that is part of her, so the builder always leaves room
    for it and it shows on both sides at 400 px.

Everything is built in a local frame (the wing hinge near the origin, facing +x, y down, units ~ mm at
s = 1) and mapped onto the coin by a Pose (mirror, turn, scale, move). Poses: "carry" (front: the
bread basket's handle in her middle feet) and "lift" (reverse: the side adds her front and middle legs
with reach(), to wherever it puts the bushel).

Also here: the glow's clean-up (thin arms and pinched-off scraps of it go to her, ray leads that would
cut a crumb are left out, solder joints where her outline crosses the star's edge), resolve() (the
scenery clean-up Apollonia's coins use, copied so this saint stands alone), flatten() and snap() for
GEOS-safe scenery, and check_pin() for a pinned layout.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polylabel, unary_union

from medallion_lib import catmull, flat


def smooth(pts, n=14):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def snap(g):
    """Snap to a 0.002 mm grid (keeps GEOS happy with touching curves), then drop the fixed precision
    model again, so the builder's lead buffering is not done on that grid (see SKILL.md, LEAD BLOB)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def check_pin(ctx, name, tol_k=0.01, tol_off=0.3):
    """A pinned layout draws its scenery in mm for a 1:1 placement; warn if the builder drifted from it."""
    import warnings
    if abs(ctx.k - 1) > tol_k or np.hypot(*ctx.off) > tol_off:
        warnings.warn(f"{name}: placement drifted to k={ctx.k:.4f}, off=({ctx.off[0]:.2f}, {ctx.off[1]:.2f}); "
                      f"re-fit POS/SIZE so the passage lines up with her again")


def halves(ring_coords):
    """A closed ring as two open halves (no loose ends for the audit)."""
    ring = list(ring_coords)
    m = len(ring) // 2
    return [LineString(ring[:m + 1]), LineString(ring[m:])]


class Pose:
    """local frame -> coin mm: optional mirror (x -> -x), turn `angle` degrees (positive = nose up
    as seen on the coin, whichever way she faces), scale s, then move the origin to `at`."""

    def __init__(self, at, angle=0.0, s=1.0, mirror=False):
        self.at = np.asarray(at, float)
        self.s, self.mirror = s, mirror
        a = np.radians(-angle if mirror else angle)
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])     # nose-up turn, y down
        M = np.diag([-1.0, 1.0]) if mirror else np.eye(2)
        self.M = (R @ M) * s

    def p(self, pts):
        return np.atleast_2d(np.asarray(pts, float)) @ self.M.T + self.at

    def p1(self, pt):
        return tuple(self.p([pt])[0])

    def inv(self, pt):
        """coin mm -> local frame."""
        return tuple(np.linalg.solve(self.M, np.asarray(pt, float) - self.at))

    def g(self, geom):
        M = self.M
        return affinity.affine_transform(geom, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], self.at[0], self.at[1]])


def jointed(pts, widths):
    """An insect leg: straight segments with round joints; thin enough to etch as one solid stroke."""
    pts = [np.asarray(p, float) for p in pts]
    out = []
    for (a, wa), (b, wb) in zip(zip(pts[:-1], widths[:-1]), zip(pts[1:], widths[1:])):
        dd = b - a
        nn = np.array([-dd[1], dd[0]]) / np.linalg.norm(dd)
        out.append(Polygon([a + nn * wa / 2, b + nn * wb / 2, b - nn * wb / 2, a - nn * wa / 2]))
    for p, w in zip(pts, widths):
        out.append(Point(*p).buffer(w / 2, 16))
    return unary_union(out).buffer(0)


def thread(pts, w, n=8):
    """A smooth thin limb (antenna) of even width along a Catmull-Rom curve."""
    return LineString(catmull(pts, n=n)).buffer(w / 2, 12)


# ---------------------------------------------------------------------------
# the body (local frame): head + thorax + abdomen + lantern, ONE slim outline. The pronotum shield,
# the wing cases and the hind wing lie over it as parts of their own.
# ---------------------------------------------------------------------------
BODY_PTS = [
    (-1.0, -1.3), (1.5, -1.5), (4.0, -1.2), (5.8, -0.4),                  # the thorax's back (under the shield)
    (6.7, 0.4), (6.9, 1.2), (6.5, 1.9), (5.6, 2.25), (4.6, 2.1),           # the small head
    (3.4, 1.75), (1.5, 1.7), (-1.0, 1.75), (-3.5, 1.8), (-6.0, 1.9), (-8.2, 2.05),   # the underside
    (-9.6, 2.35), (-11.2, 2.5), (-12.6, 2.1), (-13.5, 1.2), (-13.8, 0.2),  # the lantern: it swells a little
    (-13.5, -0.8), (-12.6, -1.45), (-11.2, -1.7), (-9.6, -1.55),           # and rounds off
    (-7.5, -1.3), (-4.5, -1.25),                                           # the abdomen's back (under the wing cases)
]
LANTERN_C = (-11.7, 0.4)              # the heart of her glow
LANTERN_R = 2.2                       # its painted heart, left clear
# the lantern: its two segments, split by leads bowing rearward (each runs past the outline)
LANTERN_SEGS = [[(-9.1, -3.5), (-9.4, -1.0), (-9.8, 0.5), (-9.4, 2.2), (-9.1, 4.0)],
                [(-11.3, -3.5), (-11.6, -1.0), (-12.0, 0.4), (-11.6, 1.9), (-11.3, 4.0)]]
LANTERN_CUT = 0                       # LANTERN_SEGS[0] is where the lantern begins
# her glow: a starburst of light behind the lantern (part of her, so the builder always leaves room for it):
# points long and short by turns, from valleys at R_IN out to R_LONG / R_SHORT round the lantern's heart
GLOW = dict(n=14, r_in=3.4, r_long=6.2, r_short=4.8, phase=0.0, blunt=0.45)
HEAD_EDGE = [(4.6, -0.8), (4.25, 0.6), (4.15, 1.6), (4.3, 3.0)]   # head | thorax (runs past the outline)
EYE_C, EYE_R = (5.95, 1.05), 0.42     # a small black eye
# the pronotum shield: a rounded hood over the thorax, its front edge overhanging the head. As on a
# real firefly (Photinus): a pale rim all round, a rosy field, and one dark spot in the middle
SHIELD_PTS = [(-0.9, 0.0), (-0.7, -1.6), (0.6, -2.75), (2.6, -3.3), (4.6, -3.05), (6.1, -2.1), (6.95, -0.8),
              (7.05, 0.1), (6.4, 0.4), (4.5, 0.25), (2.0, 0.35), (0.2, 0.5)]
SHIELD_RIM = 0.75
SPOT = dict(c=(2.7, -1.35), rx=1.6, ry=0.8, rot=-4.0)
HALO_C, HALO_R = (5.2, -0.5), 3.8

# wings (local frame): built along their own axis u (root -> tip) and v (across, + = up),
# then hinged at the root and turned to an angle (0 = straight back along the body, 90 = straight up)
ELYTRON = [(0.0, 0.3), (0.75, 0.95), (2.3, 1.3), (4.6, 1.4), (6.9, 1.3), (8.6, 0.95), (9.55, 0.35),
           (9.75, -0.3), (9.3, -0.85), (7.8, -1.2), (5.0, -1.3), (2.3, -1.15), (0.65, -0.75), (0.0, -0.3)]
HINDWING = [(0.0, 0.3), (1.8, 0.85), (4.2, 1.15), (6.5, 1.1), (8.2, 0.7), (9.0, 0.0), (8.6, -0.6),
            (7.0, -0.95), (4.6, -1.0), (2.4, -0.8), (0.8, -0.4)]
HW_VEINS = [[(0.4, 0.0), (3.6, 0.1), (6.6, 0.2), (9.0, 0.1)]]

ANTENNAE = [[(6.4, 0.2), (7.8, -0.45), (9.3, -0.85), (10.8, -0.9), (12.0, -0.6)],       # near: forward
            [(6.1, -0.15), (6.9, -1.6), (7.9, -2.9), (9.1, -3.9), (10.3, -4.4)]]       # far: splayed up

POSES = {
    # front: flying, carrying the bread basket by its handle in her middle feet
    "carry": dict(
        near=((0.9, -1.7), 4.0), far=((0.9, -2.0), 15.0), hind=((1.2, -2.3), 38.0),
        legs={
            "front": [(3.7, 1.8), (4.4, 2.9), (4.0, 3.8)],                     # hanging free
            "mid": [(2.1, 1.75), (2.6, 2.95), (1.7, 3.85)],                    # gripping the handle
            "hind": [(0.4, 1.75), (-0.4, 2.85), (-1.3, 3.65)],                 # trailing, free
        },
        grip=(1.7, 4.0),            # the top of the basket's handle, in her middle feet
    ),
    # reverse: hovering, lifting the bushel off the lamp. The side adds her front and middle legs
    # (legs_extra, with reach()) to wherever it puts the bushel; these two are only defaults
    "lift": dict(
        near=((0.9, -1.7), 4.0), far=((0.9, -2.0), 15.0), hind=((1.2, -2.3), 38.0),
        legs={
            "front": [(3.7, 1.8), (5.2, 2.6), (7.0, 2.6)],
            "mid": [(2.1, 1.75), (3.0, 3.0), (5.0, 3.4)],
            "hind": [(0.4, 1.75), (-0.6, 2.3), (-1.9, 2.25)],                  # folded flat under her
        },
    ),
}
LEG_ROOTS = {"front": (3.7, 1.8), "mid": (2.1, 1.75), "hind": (0.4, 1.75)}


def wing_shape(pts, root, ang_deg):
    a = np.radians(ang_deg)
    d = np.array([-np.cos(a), -np.sin(a)])                 # along the wing (back / up)
    n = np.array([-d[1], d[0]])
    if n[0] < 0:
        n = -n
    r = np.asarray(root, float)
    return [tuple(r + (u * d + v * n)) for u, v in pts], (r, d, n)


def body_outline():
    return smooth(BODY_PTS, n=12)


def behind(line_pts):
    """The half-plane behind (toward the tail of) a segment line, local frame."""
    c = catmull(line_pts, n=8)
    return Polygon(list(c) + [(-30, 9), (-30, -9)]).buffer(0)


def shield_shapes():
    """The pronotum shield (local frame): the plate, its rosy field inside the pale rim, and the dark spot."""
    plate = smooth(SHIELD_PTS, n=12)
    field = plate.buffer(-SHIELD_RIM)
    spot = affinity.rotate(affinity.scale(Point(*SPOT["c"]).buffer(1.0, 48), SPOT["rx"], SPOT["ry"]), SPOT["rot"],
                           origin=SPOT["c"]).intersection(plate.buffer(-1.0))
    return plate, field, spot


def reach(root, target, bend, frac=0.45):
    """A leg from root to target (local frame): one knee, pushed out sideways by `bend`
    (+ = to the left of the root->target direction, as seen on the page)."""
    r, t = np.asarray(root, float), np.asarray(target, float)
    d = t - r
    n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
    knee = r + d * frac + n * bend
    return [tuple(r), tuple(knee), tuple(t)]


def starburst(c, n, r_in, r_long, r_short, phase=0.0):
    """A radiance: a star of n points round c, long and short by turns (local frame). Also returns the
    valley angles (deg), where the leads between its rays run."""
    pts, valleys = [], []
    for i in range(n):
        a_tip = np.radians(phase + 360.0 * i / n)
        a_val = np.radians(phase + 360.0 * (i + 0.5) / n)
        r_tip = r_long if i % 2 == 0 else r_short
        pts.append((c[0] + r_tip * np.cos(a_tip), c[1] + r_tip * np.sin(a_tip)))
        pts.append((c[0] + r_in * np.cos(a_val), c[1] + r_in * np.sin(a_val)))
        valleys.append(np.degrees(a_val))
    return Polygon(pts).buffer(0), valleys


def glow_rays(glow, valleys, min_r, keep_off=()):
    """The leads between the glow's rays (local frame): one along each valley, from her outline out to the
    star's edge. A lead that would cut off a piece too small to etch (inscribed radius < min_r), or that would
    meet her outline right where another lead does (within min_r of a line in keep_off), is left out, and
    the two rays it would have split share one pane."""
    from shapely.ops import polygonize
    c = np.asarray(LANTERN_C)
    segs = []
    for a in np.radians(valleys):
        ray = LineString([c, c + 9 * np.array([np.cos(a), np.sin(a)])])
        for g in flat(ray.intersection(glow)):
            ends = [Point(g.coords[0]), Point(g.coords[-1])]
            if g.length > 0.2 and not any(e.distance(k) < min_r for e in ends for k in keep_off):
                segs.append(g)
    while True:
        net = unary_union([glow.boundary] + segs)
        pieces = [q for q in polygonize(net) if q.representative_point().within(glow)]
        bad = [q for q in pieces if polylabel(q, 0.01).distance(q.exterior) < min_r]
        if not bad:
            return segs
        q = min(bad, key=lambda g: g.area)
        touching = [g for g in segs if g.distance(q) < 1e-6]
        if not touching:
            return segs
        segs.remove(max(touching, key=lambda g: g.intersection(q.buffer(1e-3)).length))


def make_firefly(pose, P, leg_w=0.24, **over):
    """Lucia placed by Pose P. Returns geometry in coin mm. `over` overrides pose entries."""
    S = dict(POSES[pose])
    S.update(over)
    S["legs"] = dict(S["legs"])
    S["legs"].update(over.get("legs_extra", {}))
    body_l = body_outline()
    plate_l, field_l, mid_l = shield_shapes()
    near_pts, _ = wing_shape(ELYTRON, *S["near"])
    far_pts, _ = wing_shape(ELYTRON, *S["far"])
    hw_pts, hw_frame = wing_shape(HINDWING, *S["hind"])
    # front to back: the shield, the near wing case, the body, the far wing case, the hind wing
    near_l = smooth(near_pts, n=10).difference(plate_l)
    far_l = smooth(far_pts, n=10).difference(near_l).difference(plate_l).difference(body_l)
    hind_l = smooth(hw_pts, n=10).difference(near_l).difference(far_l).difference(plate_l).difference(body_l)
    r, d, n = hw_frame
    veins_l = [LineString(catmull([tuple(r + u * d + v * n) for u, v in vv], n=8)) for vv in HW_VEINS]
    legs_l = [jointed(pts, [leg_w * 1.2] + [leg_w] * (len(pts) - 1)) for pts in S["legs"].values()]
    ants = S.get("antennae", ANTENNAE)
    ants_l = [thread(a, leg_w) for a in ants]
    bulb_l = behind(LANTERN_SEGS[LANTERN_CUT]).intersection(body_l).difference(near_l)
    gl = dict(GLOW)
    gl.update(S.get("glow", {}))
    star_l, valleys = starburst(LANTERN_C, gl["n"], gl["r_in"], gl["r_long"], gl["r_short"], gl["phase"])
    star_l = star_l.intersection(Point(*LANTERN_C).buffer(gl["r_long"] - gl["blunt"], 96))   # blunt the long tips

    G = P.g
    her_l = unary_union([body_l, plate_l, near_l, far_l, hind_l] + legs_l + ants_l)   # Lucia herself
    glow_raw = star_l.difference(her_l)                                            # her glow, behind her
    op = 0.4 / max(P.s, 0.5)                                                       # thin arms of it (where her
    thin = glow_raw.difference(glow_raw.buffer(-op).buffer(op))                    # outline grazes the star's edge)
    thin = unary_union([q for q in polys_of(thin) if q.distance(her_l) < 1e-3])    # are cut out of the star: they
    if not thin.is_empty:                                                          # join the dark round it
        star_l = max(polys_of(star_l.difference(thin.buffer(0.02)).buffer(0.02).buffer(-0.02)), key=lambda g: g.area)
    # narrow notches between the star and her (a spike running along a wing) are filled with glow
    whole = unary_union([her_l, star_l])
    notch = whole.buffer(op, join_style=2).buffer(-op, join_style=2).difference(whole)
    notch = [q for q in polys_of(notch) if q.distance(star_l) < 1e-3 and q.area > 1e-4]
    if notch:
        star_l = max(polys_of(unary_union([star_l] + [q.buffer(0.01) for q in notch]).buffer(0)), key=lambda g: g.area)
    star_l = snap(star_l)
    glow_l = star_l.difference(her_l).buffer(0)
    # a scrap of glow too small to etch (trapped between two wing tips, say) goes to the part of her
    # that borders it most
    min_r = 0.75 / max(P.s, 0.5)
    scraps = [q for q in polys_of(glow_l) if polylabel(q, 0.01).distance(q.exterior) < min_r]
    lobes = glow_l.difference(glow_l.buffer(-op).buffer(op))                       # pinched off by a narrow neck
    her_edge = her_l.boundary.buffer(0.03)
    scraps += [q for q in polys_of(lobes) if q.area > 1e-3 and q.boundary.intersection(her_edge).length > 0.35 * q.length
               and all(q.distance(z) > 1e-6 for z in scraps)]                  # (mostly walled in by her)
    if scraps:
        named = {"near": near_l, "far": far_l, "hind": hind_l, "body": body_l, "plate": plate_l}
        for q in scraps:
            key = max(named, key=lambda kk: q.buffer(0.03).intersection(named[kk].boundary).length)
            named[key] = unary_union([named[key], q.buffer(0.01)]).buffer(0)
        near_l, far_l, hind_l, body_l, plate_l = (named[kk] for kk in ("near", "far", "hind", "body", "plate"))
        her_l = unary_union([body_l, plate_l, near_l, far_l, hind_l] + legs_l + ants_l)
        glow_l = star_l.difference(her_l).buffer(0)
    sil_l = unary_union([her_l, star_l])
    over_body = unary_union([plate_l, near_l])                     # what lies in front of the body
    body_in = body_l.buffer(0.02).difference(over_body.buffer(-0.02))
    leads_l = [LineString(catmull(HEAD_EDGE, n=8)).intersection(body_in)]
    leads_l += [LineString(catmull(sg, n=8)).intersection(body_in) for sg in LANTERN_SEGS]
    leads_l += flat(plate_l) + halves(mid_l.exterior.coords)       # the shield and its dark spot (the rim is painted)
    leads_l += [g for g in flat(near_l) + flat(far_l) + flat(hind_l) if g.length > 0.2]
    leads_l += [v.intersection(hind_l.buffer(0.02)) for v in veins_l]
    # the glow: her outline where she lies over it, and the leads between its rays
    leads_l += [g for g in flat(her_l.boundary.intersection(star_l.buffer(0.04))) if g.length > 0.4]
    # a solder joint where her outline crosses the star's edge (closes the pinholes the two leads leave)
    xs = her_l.boundary.intersection(star_l.boundary)
    whole = unary_union([her_l, star_l])
    for q in getattr(xs, "geoms", [xs]):
        if q.geom_type == "Point":
            ring = q.buffer(0.12 / max(P.s, 0.5), 12)
            ring = ring.intersection(whole.buffer(-0.01))
            if not ring.is_empty and ring.geom_type == "Polygon":
                leads_l.append(LineString(ring.exterior.coords))
    seg_lines = [LineString(catmull(sg, n=8)).intersection(body_l) for sg in LANTERN_SEGS]
    leads_l += glow_rays(glow_l, valleys, min_r=0.75 / max(P.s, 0.5), keep_off=seg_lines)
    leads_l = [g for l in leads_l for g in flat(l) if g.length > 0.05]
    leads = [G(l) for l in leads_l]

    body = G(body_l)
    parts = [snap(g) for g in [body, G(plate_l), G(near_l), G(far_l), G(hind_l), G(star_l)] + [G(a) for a in ants_l] +
             [G(l) for l in legs_l]]

    head = G(Polygon(list(catmull(HEAD_EDGE, n=8)) + [(12, 4), (12, -4)]).buffer(0)).intersection(body)
    return {
        "P": P, "body": body, "near": G(near_l), "far": G(far_l), "hind": G(hind_l),
        "bulb": G(bulb_l), "glow": G(glow_l), "glow_valleys": valleys, "plate": G(plate_l), "field_l": G(field_l), "mid": G(mid_l),
        "head": head,
        "parts": parts, "leads": leads, "sil": G(sil_l),
        "body_sil": G(unary_union([body_l, plate_l, near_l, far_l, hind_l, star_l])),
        "eyes": [(P.p1(EYE_C), EYE_R * P.s)],
        "halo_c": P.p1(HALO_C), "halo_r": HALO_R * P.s,
        "lantern_c": P.p1(LANTERN_C), "lantern_r": LANTERN_R * P.s,
        "grip": P.p1(S["grip"]) if "grip" in S else None,
    }


def firefly_role(F, pt):
    if F["glow"].buffer(0.02).contains(pt) and not F["body"].contains(pt):
        q = np.asarray(F["P"].inv((pt.x, pt.y))) - np.asarray(LANTERN_C)       # in her own frame
        a = (np.degrees(np.arctan2(q[1], q[0])) - F["glow_valleys"][0]) % 360
        return "glow_rings" if int(a // (360.0 / len(F["glow_valleys"]))) % 2 else "glow_rays"
    if F["plate"].buffer(0.02).contains(pt):
        return "shield_spot" if F["mid"].buffer(0.02).contains(pt) else "shield"
    if F["near"].buffer(0.02).contains(pt) or F["far"].buffer(0.02).contains(pt):
        return "elytron"
    if F["hind"].buffer(0.02).contains(pt) and not F["body"].contains(pt):
        return "hindwing"
    if F["bulb"].contains(pt):
        return "lantern"
    if F["head"].buffer(0.02).contains(pt):
        return "ff_head"
    return "abd_dark"


# ---------------------------------------------------------------------------
# textures (mm)
# ---------------------------------------------------------------------------
def hatch_lines(reg, pitch, angle, minlen=0.15):
    """Parallel lines across a region (mm)."""
    if reg.is_empty:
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
    if reg.is_empty:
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


def crosshatch(reg, pitch=0.34):
    return hatch_lines(reg, pitch, 45) + hatch_lines(reg, pitch, -45)


def rays(reg, c, step_deg=2.5, minlen=0.2):
    """Fine straight streaks running out from c (light)."""
    c = np.asarray(c, float)
    out = []
    for a in np.radians(np.arange(0, 360, step_deg)):
        out += flat(LineString([c, c + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
    return [l for l in out if l.length > minlen]


def firefly_textures(F):
    def t_elytron(pane, ctx):
        """A black wing case with the pale edge a real firefly has: dark glass inside a clear rim."""
        core = pane.buffer(-0.36)
        if core.is_empty:
            return crosshatch(pane.buffer(-0.07), 0.28)
        out = crosshatch(core.buffer(-0.03), 0.28)
        out += [l for l in flat(core.boundary) if l.length > 0.4]
        return out

    def t_dark(pane, ctx):
        return crosshatch(pane.buffer(-0.07), 0.28)

    def t_shield(pane, ctx):
        """The pronotum: rosy glass (red: vertical lines) painted inside a clear pale rim."""
        rose = ctx.T(F["field_l"]).intersection(pane.buffer(-0.08))
        return hatch_lines(rose, 0.3, 90)

    def t_lantern(pane, ctx):
        """Her lantern: the clearest glass on the coin, a few rays painted round its bright heart."""
        c = ctx.Tp(F["lantern_c"])
        reg = pane.buffer(-0.3).difference(Point(*c).buffer(F["lantern_r"] * ctx.k * 0.55, 48))
        return rays(reg, c, 15.0, 0.3)

    def t_hindwing(pane, ctx):
        """The gauzy hind wing: clear glass (its vein is a lead)."""
        return []

    def c_mm(ctx):
        return ctx.Tp(F["lantern_c"])

    import medallion_lib as ml
    return {"glow_rings": lambda p, c: ml.tex_rings(p, c_mm(c), 0.4),
            "glow_rays": lambda p, c: rays(p.buffer(-0.1), c_mm(c), 2.5),
            "elytron": t_elytron, "abd_dark": t_dark, "ff_head": lambda p, c: [],
            "shield": t_shield, "shield_spot": lambda p, c: crosshatch(p.buffer(-0.06), 0.24),
            "hindwing": t_hindwing, "lantern": t_lantern}


# ---------------------------------------------------------------------------
# scenery clean-up (the same method Apollonia's coins use, copied so this saint stands alone):
# fold slivers and thin arms of scenery pieces into their neighbours before the builder leads them
# ---------------------------------------------------------------------------
def polys_of(g):
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [q for h in getattr(g, "geoms", []) for q in polys_of(h)]


def resolve(regs, avail, min_r=0.32, min_area=0.6, sticky=(), arm=0.36, frozen=(), thin_ok=()):
    """Clean up painter-ordered scenery regions so no sliver gets leaded.

    Works out the pieces that will actually show exactly as the builder will (each region clipped to
    avail, minus the regions painted after it), then
      1. hands each thin arm of a piece (narrower than 2 * arm mm) to the neighbour it lies alongside;
      2. folds each piece too thin (inscribed radius < min_r) or too small (< min_area mm^2) into the
         neighbour it shares the longest edge with, preferring one of the same role.
    Roles in `sticky` never absorb anything of another role (they keep their clean shape: ribs, poles);
    roles in `frozen` are left as drawn (they absorb nothing and only give away crumbs < 0.3 mm^2);
    roles in `thin_ok` are thin by design (a halo's rim): judged by area only, and only their pinched bits
    (narrower than 0.6 mm) are stripped.

    Returns the original regions, untouched, followed by a "patch" region on top for every piece that
    grew. Patches are built by exact unions of the builder's own pieces, so their edges coincide with
    the originals' and the builder's re-cut stays clean (snapped copies would zigzag along every
    shared edge). Pass regions already snapped (shapely.set_precision) to keep GEOS happy."""
    from shapely.strtree import STRtree
    polys_in = [r["poly"] for r in regs]
    tree = STRtree(polys_in)
    pieces = []                     # [poly, region, grew]
    import shapely
    avail_s = None
    for i, r in enumerate(regs):
        try:
            vis = r["poly"].intersection(avail)
        except Exception:                                   # GEOS noding trouble: use a snapped copy
            if avail_s is None:
                avail_s = shapely.set_precision(avail.buffer(0), 0.002)
            vis = shapely.set_precision(r["poly"], 0.002).intersection(avail_s)
        if vis.is_empty:
            continue
        for k in sorted(tree.query(vis)):
            if k > i:
                try:
                    vis = vis.difference(polys_in[k])
                except Exception:
                    vis = shapely.set_precision(vis.buffer(0), 0.002).difference(shapely.set_precision(polys_in[k], 0.002))
        for q in polys_of(vis.buffer(0)):
            if q.area > 0.002:
                pieces.append([q, r, False])

    def neighbour(g, i, role, last_resort=False):
        best = None
        gb = g.buffer(0.05)
        for j, (q, r2, _) in enumerate(pieces):
            if j == i or q.is_empty or r2["role"] in frozen:
                continue
            if r2["role"] in sticky and r2["role"] != role and not last_resort:
                continue
            if not gb.intersects(q):
                continue
            a = gb.intersection(q.buffer(0.05)).area
            if a > 1e-4:
                key = (r2["role"] == role, a)
                if best is None or key > best[0]:
                    best = (key, j)
        return None if best is None else best[1]

    def grow(j, g):
        u = unary_union([pieces[j][0], g])
        if u.geom_type != "Polygon":                 # not touching: close the hairline between them
            u = unary_union([pieces[j][0], g.buffer(0.004, join_style=2)])
        pieces[j][0] = u
        pieces[j][2] = True

    def sweep():
        # 1. thin arms (one sweep)
        for i in range(len(pieces)):
            p, r, _ = pieces[i]
            if (r["role"] in sticky and r["role"] not in thin_ok) or r["role"] in frozen or p.is_empty:
                continue
            a_ = 0.3 if r["role"] in thin_ok else arm
            opened = p.buffer(-a_, join_style=2, mitre_limit=4).buffer(a_, join_style=2, mitre_limit=4).buffer(0)
            try:
                rest = p.difference(opened)
            except Exception:                                   # GEOS robustness: skip this piece's arms
                continue
            thin = [t for t in polys_of(rest) if t.area > 0.03 and not t.buffer(-0.01).is_empty]
            for t in thin:
                j = neighbour(t, i, r["role"])
                if j is None:
                    j = neighbour(t, i, r["role"], last_resort=True)
                if j is None:
                    continue
                grow(j, t)
                pieces[i][0] = pieces[i][0].difference(t)
        flatp = []
        for p, r, g in pieces:
            for q in polys_of(p):
                if q.area > 0.002:
                    flatp.append([q, r, g])
        pieces[:] = flatp

        # 2. small or thin whole pieces
        def bad(p, role):
            if role in thin_ok:
                return p.area < min_area
            return p.area < min_area or p.buffer(-min_r).is_empty

        flags = [(bad(p, r["role"]) and r["role"] not in frozen) or p.area < 0.3 for p, r, _ in pieces]
        for _ in range(len(pieces)):
            moved = False
            for i in [i for i, f in enumerate(flags) if f]:
                p, r, _ = pieces[i]
                j = neighbour(p, i, r["role"])
                if j is None and p.area < 1.2:                  # a crumb: let even a sticky neighbour take it
                    j = neighbour(p, i, r["role"], last_resort=True)
                if j is None:
                    flags[i] = False
                    continue
                grow(j, p)
                flags[j] = bad(pieces[j][0], pieces[j][1]["role"])
                del pieces[i]
                del flags[i]
                moved = True
                break
            if not moved:
                break

    sweep()
    sweep()

    out = [dict(r) for r in regs]
    for p, r, g in pieces:
        if g:
            d = dict(r)
            d["poly"] = p
            d["patch"] = True
            out.append(d)
    return out


def flatten(regs, avail, grid=0.002):
    """Painter-ordered regions -> the disjoint pieces that will actually show, each on one snapped grid
    (then the grid dropped again). The builder's own differences between them then stay robust: GEOS
    otherwise trips over the near-coincident edges resolve()'s patches leave behind."""
    import shapely
    av = shapely.set_precision(avail.buffer(0), grid)
    polys = [shapely.set_precision(r["poly"].buffer(0), grid) for r in regs]
    out = []
    for i, r in enumerate(regs):
        vis = polys[i].intersection(av)
        for q in polys[i + 1:]:
            if vis.is_empty:
                break
            if q.intersects(vis):
                vis = vis.difference(q)
        vis = shapely.set_precision(vis, grid)
        if vis.is_empty or vis.area < 0.02:
            continue
        # a little overhang beyond the field, so the builder's own clip to it cuts across open ground
        # instead of running along an edge 0.002 mm away from its own
        over = vis.buffer(0.02, join_style=2).difference(av.buffer(-0.005))
        d = dict(r)
        d["poly"] = shapely.set_precision(unary_union([vis, over]).buffer(0), 0)
        out.append(d)
    return out
