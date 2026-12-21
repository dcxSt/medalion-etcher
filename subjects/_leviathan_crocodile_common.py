"""Leviathan the Crocodile - the shared figure for both sides of the coin.

    subjects/leviathan-crocodile.py        front: "Canst thou draw out leviathan with an hook?" (Job 41:1)
    subjects/leviathan-crocodile-moses.py  reverse: guarding Moses in the bulrushes (Exodus 2:3)

A Nile crocodile in profile, facing right in its own local frame, drawn once and posed per coin:
  * ONE continuous outline for head and body (snout tip -> nostril knob -> eye bump -> skull -> back ->
    rump -> belly -> chin), joined smoothly to a tail drawn as a tapering tube along a spine, so the back
    flows into the long tail;
  * his armour, "shut up together as with a close seal" (Job 41:15): a row of keeled dorsal scutes along
    the back (each a pane of dark glass with a low keel standing proud of the outline), the tail cut into
    rings with a saw of solid crest spikes down its top, a pale belly band of ventral scales;
  * the head: a long flat snout with a raised nostril knob, a raised eye with a painted lid, a long mouth
    lead with small solid teeth interlocking along it (upper teeth over the lower jaw, lower ones over the
    upper lip), the cheek split from the snout and the neck;
  * sprawling legs (lounge pose): a rounded haunch, the elbow bent back / the knee forward, a flat foot with
    three toes fanning forward. When he swims (float pose) the legs are tucked out of sight.

Poses (POSES): the eye (lid height and tilt, pupil), the mouth line, the head's tilt about the neck, the
ground (how far below the belly the soles stand), the legs.
  * "lounge": bored stiff - the head bowed until his chin rests on the sand, the lid half down over a pupil
    staring straight ahead, the mouth flat;
  * "float":  tender - the head bowed over the basket, the lid lifted, the pupil looking back and down, the
    mouth curling up at the corner, a soft smiling crease under the eye.

Local units are mm at the expected scale (~1). y points down; the soles are at y = 0 (for "float", the
belly is just above y = 0); the snout tip is at x ~ 20, the tail tip at x ~ -7.

croc(pose) returns a dict of shapely geometries in the local frame; place() maps the whole dict with a
similarity transform (scale, optional mirror, translation). croc_role / croc_textures / croc_details give
both coins the same glass. Also here: tidy (folds scenery slivers into their neighbours), hatch, solid,
smooth, clean.
"""
import numpy as np
import shapely
import shapely.ops
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def clean(g):
    """Snap to a fine grid (to dodge GEOS noding errors), then drop the grid again (SKILL.md)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def hatch(reg, pitch, angle, minlen=0.15):
    """Parallel lines across a region (mm)."""
    if reg is None or reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for kk in np.arange(-R, R, pitch):
        out += flat(LineString([c + nv * kk - dv * R, c + nv * kk + dv * R]).intersection(reg))
    return [l for l in out if l.length > minlen]


def solid(g, step=0.045, inset=0.02):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-inset)
    while not g.is_empty:
        out += flat(g.boundary)
        g = g.buffer(-step)
    return [l for l in out if l.length > 0.05]


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=(), grow=0.004):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares the
    longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role is
    in `hard` keep their exact shape (only their crumbs go). The pieces come back grown by a hair, so
    neighbours overlap a little instead of sharing near-coincident edges (those raise GEOS noding errors in
    the builder). (After the helper in _bovina_ox_common.py.)"""
    items, covered = [], None
    for r in reversed(regions):                       # topmost first: each takes what is still free
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = clean(vis)
        covered = r["poly"] if covered is None else unary_union([covered, r["poly"]])
        for p in polys(vis):
            if p.area > 1e-5:
                items.append([p, r["role"], {k: v for k, v in r.items() if k in ("leads", "lead_mm")}])

    def small(p):
        return p.area < min_area or p.buffer(-min_w / 2).is_empty

    changed = True
    while changed:
        changed = False
        for i, (p, role, _) in enumerate(items):
            if not small(p) or (role in hard and p.area > 0.25):
                continue
            best, bj = 0.0, None
            for allow_hard in (False, True):          # a crumb with only hard neighbours joins one of those
                for j, (q, r2, _) in enumerate(items):
                    if j == i or (r2 in hard and not allow_hard):
                        continue
                    shared = p.buffer(0.03).intersection(q.buffer(0.03)).area
                    if r2 == role:
                        shared *= 3.0
                    if shared > best:
                        best, bj = shared, j
                if bj is not None and best >= 1e-4:
                    break
                if p.area > 1.0:
                    break
            if bj is None or best < 1e-4:
                continue
            items[bj][0] = clean(unary_union([items[bj][0], p.buffer(0.02)]))
            del items[i]
            changed = True
            break
    return [dict({"poly": p.buffer(grow, 4) if grow else p, "role": role}, **extra) for p, role, extra in items]


# ---------------------------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------------------------
def frame(c):
    """Unit tangents, left normals and arc length along a polyline."""
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.c_[-t[:, 1], t[:, 0]]           # for a spine heading -x this points up (-y)
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    return t, n, s


def tube(spine, half_h, n=14):
    """A tapering tube along a smooth spine: polygon, spine points, tangents, normals, top and bottom edges."""
    sp = catmull(spine, n=n)
    t, nn, s = frame(sp)
    h = np.interp(s / s[-1], np.linspace(0, 1, len(half_h)), half_h)
    top, bot = sp + nn * h[:, None], sp - nn * h[:, None]
    tip = sp[-1] + t[-1] * h[-1]
    return Polygon(np.vstack([top, [tip], bot[::-1]])).buffer(0), sp, t, nn, top, bot


def limb(joints, widths, n=12):
    """A tapered limb along a smooth centreline; widths given at each joint."""
    c = catmull(joints, n=n)
    idx = np.linspace(0, len(joints) - 1, len(c))
    w = np.interp(idx, np.arange(len(joints)), widths)
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    return Polygon(np.vstack([c + nrm * w[:, None] / 2, (c - nrm * w[:, None] / 2)[::-1]])).buffer(0)


def digit(base, direction, length, w0=0.46, tip_w=0.16, bend=0.12):
    """A tapering toe from base along direction, curling down a little at the tip."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    n = np.array([d[1], -d[0]]) * np.sign(d[0] if d[0] else 1)
    t = np.linspace(0, 1, 14)
    c = np.asarray(base, float)[None, :] + np.outer(t * length, d) - np.outer(bend * length * t ** 2, n)
    seg = np.diff(c, axis=0)
    tg = np.vstack([seg, seg[-1:]])
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nn = np.c_[-tg[:, 1], tg[:, 0]]
    w = (w0 + (tip_w - w0) * t ** 1.3) / 2
    return Polygon(np.vstack([c + nn * w[:, None], (c - nn * w[:, None])[::-1]])).buffer(0)


def foot(ankle, length=2.1, h=0.85, ground=0.0, spread=(-4.0, 24.0, 52.0), toe_len=(1.15, 1.0, 0.85)):
    """A crocodile's foot standing flat on y = ground: a pad under the ankle and three toes fanning forward
    (+x) from its front, the lowest flat on the ground, the others splayed up and out (they etch solid)."""
    ax = ankle
    pad = smooth([(ax - 0.5, -0.02), (ax - 0.58, -0.45), (ax - 0.25, -h), (ax + 0.3, -h),
                  (ax + length - 1.25, -0.55), (ax + length - 1.05, -0.02)], n=8)
    root = np.array([ax + length - 1.3, -0.26])
    toes = [digit(root, (np.cos(np.radians(a)), -np.sin(np.radians(a))), L) for a, L in zip(spread, toe_len)]
    g = unary_union([pad] + toes).buffer(0.05).buffer(-0.05).intersection(box(-40, -40, 40, 0.0))
    return affinity.translate(g, 0, ground)


def tooth(base, d, w=0.5, h=0.58):
    """A crocodile tooth: a small triangle standing on `base`, pointing along unit vector d."""
    base, d = np.asarray(base, float), np.asarray(d, float)
    nrm = np.array([-d[1], d[0]])
    return Polygon([tuple(base - nrm * w / 2), tuple(base + d * h), tuple(base + nrm * w / 2)])


def half(line, side_pt):
    """The half of the plane on side_pt's side of a long, roughly straight polyline."""
    c = np.asarray(line.coords)
    a, b = c[0], c[-1]
    d = (b - a) / np.linalg.norm(b - a)
    ext = [tuple(a - d * 40)] + [tuple(p) for p in c] + [tuple(b + d * 40)]
    nrm = np.array([-d[1], d[0]])
    if np.dot(np.asarray(side_pt) - a, nrm) < 0:
        nrm = -nrm
    return Polygon(ext + [tuple(b + d * 40 + nrm * 60), tuple(a - d * 40 + nrm * 60)]).buffer(0)


def edge_y(g, x, top=True):
    """The top (or bottom) of shape g at x."""
    seg = LineString([(x, -40), (x, 40)]).intersection(g)
    ys = [c[1] for l in flat(seg) for c in l.coords]
    return min(ys) if top else max(ys)


# ---------------------------------------------------------------------------------------------
# the crocodile
# ---------------------------------------------------------------------------------------------
# head and body, one outline: snout tip -> nostril knob -> eye bump -> skull -> back -> rump -> belly -> chin
OUTLINE = [(20.0, -2.55), (19.85, -3.3), (19.45, -3.75), (18.85, -3.8), (18.3, -3.55), (17.2, -3.65),
           (15.7, -4.0), (14.6, -4.45), (14.0, -5.15), (13.1, -5.55), (12.2, -5.35), (11.5, -5.1),
           (10.6, -5.25), (9.4, -5.75), (7.8, -6.2), (5.8, -6.4), (3.8, -6.25), (2.2, -5.8),
           (1.2, -4.9), (1.1, -3.2), (2.2, -2.1),
           (4.4, -1.7), (7.0, -1.6), (9.6, -1.7), (11.2, -1.85), (12.6, -1.75),
           (15.0, -1.55), (17.6, -1.55), (19.2, -1.65), (19.8, -1.95)]
TAIL = [(3.2, -4.05), (0.6, -3.85), (-1.9, -3.4), (-3.9, -3.05), (-5.3, -3.15), (-6.3, -3.65), (-6.75, -4.45)]
TAIL_H = [2.35, 1.95, 1.4, 1.0, 0.74, 0.5, 0.26]   # the tail's half-height along its spine
SCUTE_CUTS = (9.6, 7.6, 5.6, 3.6)                  # where the dorsal scutes meet (local x)
SCUTE_MID = (10.55, 8.6, 6.6, 4.6, 2.6)            # the keel standing proud on each
TAIL_RINGS = (0.15, 0.37, 0.6)                     # the tail's rings (fraction along its spine); the first is its root
EYE = ((13.1, -4.72), 0.74)                        # the eye on its bump
NECK = np.array([11.4, -3.3])                      # the head turns about the back of the jaw

MOUTH_FLAT = [(20.3, -2.5), (18.6, -2.55), (16.4, -2.6), (14.2, -2.75), (12.9, -2.95), (11.9, -3.0), (11.2, -2.95)]
MOUTH_SMILE = [(20.3, -2.5), (18.6, -2.55), (16.4, -2.6), (14.6, -2.72), (13.4, -2.95), (12.55, -3.35),
               (11.95, -3.85), (11.3, -4.25), (10.95, -4.4)]

POSES = {
    # front: lounging on a sandbank, bored stiff - his chin on the sand, the lid half down, staring ahead
    "lounge": dict(
        head_tilt=7.0, lid=-0.02, lid_tilt=-4.0, pupil=(0.27, 0.08), pupil_r=0.27, crease=False,
        mouth=MOUTH_FLAT,
        ground=-0.75,              # the soles 0.75 below the belly line: he lies low on his elbows
        # legs: haunch centre, haunch radii, limb joints, limb widths, (ankle x, foot length, foot height)
        legs=dict(
            fore_near=((10.55, -3.4), (0.72, 0.56), [(10.55, -3.4), (9.1, -2.15), (9.95, -1.2)], [1.5, 1.25, 1.1],
                       (9.95, 2.1, 0.85)),
            hind_near=((4.25, -3.65), (0.9, 0.62), [(4.25, -3.65), (6.15, -2.35), (5.1, -1.2)], [1.85, 1.5, 1.22],
                       (5.1, 2.4, 0.85)),
        ),
    ),
    # reverse: floating beside the basket, tender - head bowed over it, lid lifted, looking back and down at
    # it, the mouth curling up, a soft crease under the eye; swimming, his legs are tucked against his sides
    "float": dict(
        head_tilt=9.0, lid=0.45, lid_tilt=8.0, pupil=(-0.2, 0.22), pupil_r=0.3, crease=True,
        mouth=MOUTH_SMILE,
        ground=0.0,
        legs={},
    ),
}


def croc(pose="lounge"):
    P = POSES[pose]
    ground = P["ground"]

    # ---------------- the body: head and trunk, the tail joined on smoothly ----------------
    trunk = smooth(OUTLINE, n=10)
    tail, sp, t, n, t_top, t_bot = tube(TAIL, TAIL_H)
    body = unary_union([trunk, tail]).buffer(0.6, join_style=1).buffer(-0.6, join_style=1)
    body = body.intersection(unary_union([trunk.buffer(0.6), tail.buffer(0.02)]))     # close only the join

    spikes = []                                    # the crest: low keels on the back, a saw down the tail
    for x in SCUTE_MID:
        y = edge_y(body, x)
        spikes.append(Polygon([(x - 0.42, y + 0.2), (x + 0.05, y - 0.42), (x + 0.42, y + 0.2)]))
    for f in np.linspace(0.17, 0.66, 6):
        i = int(f * (len(sp) - 1))
        base = t_top[i]
        w = 0.8 * (1 - 0.4 * f)
        hh = 0.62 * (1 - 0.45 * f)
        spikes.append(Polygon([tuple(base - t[i] * w / 2 - n[i] * 0.2), tuple(base + n[i] * hh - t[i] * 0.12),
                               tuple(base + t[i] * w / 2 - n[i] * 0.2)]))

    # ---------------- legs: a rounded haunch, the limb bent at elbow or knee, a flat clawed foot ----------------
    def leg(L):
        hc, (rx, ry), joints, widths, (ankle, flen, fh) = L
        th = np.linspace(0, 2 * np.pi, 49)[:-1]
        haunch = Polygon(np.c_[hc[0] + rx * np.cos(th), hc[1] + ry * np.sin(th)])
        g = unary_union([haunch, limb(joints, widths), foot(ankle, flen, fh, ground=ground)])
        return g.buffer(0.22).buffer(-0.22).intersection(box(-40, -40, 40, ground))
    legs = {k: leg(v) for k, v in P["legs"].items()}
    near = unary_union(list(legs.values())) if legs else Polygon()

    # ---------------- leads ----------------
    mouth = LineString(catmull(P["mouth"], n=10))
    eye_c, eye_r = EYE
    eye_disc = Point(*eye_c).buffer(eye_r, 48)
    snout_cut = LineString(catmull([(14.9, -4.6), (14.6, -3.6), (14.4, -2.7)], n=6))
    neck_cut = LineString(catmull([(11.0, -5.6), (11.1, -4.2), (11.6, -2.9), (12.3, -1.2)], n=8))
    rings = [LineString([tuple(sp[i] + n[i] * 3), tuple(sp[i] - n[i] * 3)])
             for i in [int(f * (len(sp) - 1)) for f in TAIL_RINGS]]
    dorsal = LineString(catmull([(11.1, -4.4), (9.6, -4.75), (7.4, -5.05), (5.0, -5.1), (2.9, -4.75), (0.6, -4.3),
                                 (-1.8, -3.75)], n=10))
    belly = LineString(catmull([(11.7, -2.85), (10.0, -2.95), (7.0, -2.95), (4.0, -3.05), (2.0, -3.15), (0.3, -3.0),
                                (-1.8, -2.9)], n=10))
    tail_side = half(rings[0], (-5, -3))           # the tail beyond its root
    head_side = half(neck_cut, (16, -3))
    trunk_zone = body.difference(head_side).difference(tail_side)
    dorsal_zone = half(dorsal, (5, -8)).intersection(trunk_zone)
    belly_zone = half(belly, (5, 0)).intersection(trunk_zone)
    above_mouth = half(mouth, (15, -4))
    leads = [mouth, eye_disc.exterior, snout_cut.intersection(above_mouth), neck_cut,
             dorsal.difference(tail_side).difference(near), belly.difference(tail_side).difference(near)] + rings
    leads += [LineString([(x + 0.3, -7.8), (x, -4.5)]).intersection(dorsal_zone.buffer(0.05)) for x in SCUTE_CUTS]

    # ---------------- zones for the glass roles ----------------
    Z = dict(
        head=body.intersection(head_side),
        snout=body.intersection(head_side).intersection(above_mouth).intersection(half(snout_cut, (18, -3))),
        jaw=body.intersection(head_side).difference(above_mouth),
        eye=eye_disc,
        dorsal=dorsal_zone, belly=belly_zone, trunk=trunk_zone,
        tail=[half(r, (-8, -3)) for r in rings],
    )

    # ---------------- painted details: teeth, the lid, the crease ----------------
    mc = np.asarray(mouth.coords)

    def on_mouth(x):
        return mc[np.argmin(np.abs(mc[:, 0] - x))]
    teeth = [tooth(on_mouth(x), (0, 1)) for x in (19.55, 18.2, 16.8, 15.4)]       # upper teeth, over the lower jaw
    teeth += [tooth(on_mouth(x), (0, -1)) for x in (18.9, 17.5, 16.1, 14.7)]      # lower teeth, over the upper lip

    inner = Point(*eye_c).buffer(eye_r - 0.12, 48)
    a = np.radians(P["lid_tilt"])
    yl = eye_c[1] - P["lid"] * eye_r
    lid_line = LineString([(eye_c[0] - 2, yl - 2 * np.tan(a)), (eye_c[0] + 2, yl + 2 * np.tan(a))])
    lid = inner.intersection(half(lid_line, (eye_c[0], eye_c[1] - 2)))
    details = []
    if P["crease"]:
        details.append(LineString(catmull([(eye_c[0] - 0.55, eye_c[1] + eye_r + 0.22), (eye_c[0], eye_c[1] + eye_r + 0.38),
                                           (eye_c[0] + 0.55, eye_c[1] + eye_r + 0.22)], n=8)))
    pupil = (eye_c[0] + P["pupil"][0], eye_c[1] + P["pupil"][1])

    # ---------------- the pose: the head bowed about the neck, and everything set down on y = 0 ----------------
    tilt = np.radians(P["head_tilt"])

    def warp_xy(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        w = np.clip((x - 10.8) / 1.6, 0, 1)
        w = w * w * (3 - 2 * w)                   # a smooth hinge across the neck
        dx, dy = x - NECK[0], y - NECK[1]
        return (NECK[0] + dx * np.cos(tilt * w) - dy * np.sin(tilt * w),
                NECK[1] + dx * np.sin(tilt * w) + dy * np.cos(tilt * w) - ground)

    def W(g):                                      # the body, its leads and zones: bowed and set down
        if g is None or g.is_empty:
            return g
        return shapely.ops.transform(lambda x, y, z=None: warp_xy(x, y), g.segmentize(0.1))

    def Wp(p):
        x, y = warp_xy(p[0], p[1])
        return (float(x), float(y))

    def D(g):                                      # the legs and the crest: only set down
        return affinity.translate(g, 0, -ground)
    legs = {k: D(v) for k, v in legs.items()}
    near = D(near) if legs else Polygon()
    body_w = W(body).buffer(0)
    silhouette = unary_union([body_w] + [D(s) for s in spikes] + list(legs.values())).buffer(0.08).buffer(-0.08)
    leads = [W(l) for l in leads] + [g.exterior for g in legs.values()]
    Z = {k: ([W(g) for g in v] if isinstance(v, list) else W(v)) for k, v in Z.items()}
    Z["near"] = near
    return dict(silhouette=silhouette, body=body_w, legs=legs, near=near, leads=leads,
                details=[W(d) for d in details], eyes=[(Wp(pupil), P["pupil_r"])],
                teeth=[W(t) for t in teeth], lid=W(lid), zones=Z, mouth=W(mouth),
                eye_c=Wp(eye_c), eye_r=eye_r, snout_tip=Wp((20.0, -2.55)), warp=Wp)


def croc_role(C, pt):
    """Role of a glass piece of the crocodile at point pt (in the same frame as C)."""
    Z = C["zones"]
    if Z["eye"].buffer(0.02).contains(pt):
        return "eye"
    if Z["head"].buffer(0.02).contains(pt):
        if Z["jaw"].buffer(0.02).contains(pt):
            return "jaw"
        return "snout" if Z["snout"].contains(pt) else "cheek"
    if not Z["near"].is_empty and Z["near"].contains(pt):
        return "leg"
    for i, tz in enumerate(reversed(Z["tail"])):
        if tz.contains(pt):
            return "tail_dark" if (len(Z["tail"]) - i) % 2 else "tail_light"
    if Z["dorsal"].buffer(0.02).contains(pt):
        return "scute"
    if Z["belly"].buffer(0.02).contains(pt):
        return "belly"
    return "flank"


def croc_textures():
    """The crocodile's glass (mm): green hide, dark keeled scutes, a banded tail, pale belly scales; clear
    jaws so the teeth read; clear legs with a few strokes of shade."""
    light = np.array([-0.6, -0.8])

    def shade(pane, ctx, depth=0.9, pitch=0.32):
        away = pane.difference(affinity.translate(pane, light[0] * depth, light[1] * depth))
        return hatch(away.buffer(-0.1), pitch, -35)

    def dark(p, c):
        return hatch(p.buffer(-0.1), 0.32, 45) + hatch(p.buffer(-0.1), 0.32, -45)

    def green(p, c):
        return hatch(p.buffer(-0.1), 0.42, 45)
    return {
        "snout": lambda p, c: [], "jaw": lambda p, c: [], "eye": lambda p, c: [], "cheek": green,
        "scute": dark, "flank": green, "belly": lambda p, c: hatch(p.buffer(-0.1), 0.6, 90),
        "leg": shade, "tail_dark": dark, "tail_light": green,
    }


def croc_details(C):
    """The painted solid marks: the lid and the teeth (and the crease)."""
    out = solid(C["lid"]) + list(C["details"])
    for t in C["teeth"]:
        out += solid(t)
    return out


def place(C, s=1.0, dx=0.0, dy=0.0, mirror=False):
    """Map the whole figure: scale s (mirror flips x), then translate. Adds Pt (a point map) and G (a geometry
    map); C["warp"] stays in the local frame (Pt(C["warp"](p)) places a point that moves with the head)."""
    sx = -s if mirror else s

    def G(g):
        return affinity.affine_transform(g, [sx, 0, 0, s, dx, dy])

    def Pt(p):
        return (sx * p[0] + dx, s * p[1] + dy)

    out = {"mirror": mirror, "s": s, "Pt": Pt, "G": G}
    for k, v in C.items():
        if k in ("leads", "details", "teeth"):
            out[k] = [G(g) for g in v]
        elif k == "zones":
            out[k] = {kk: ([G(g) for g in vv] if isinstance(vv, list) else G(vv)) for kk, vv in v.items()}
        elif k == "legs":
            out[k] = {kk: G(g) for kk, g in v.items()}
        elif k == "eyes":
            out[k] = [(Pt(c), r * s) for c, r in v]
        elif k in ("eye_c", "snout_tip"):
            out[k] = Pt(v)
        elif k == "eye_r":
            out[k] = v * s
        elif k == "warp":
            out[k] = v
        else:
            out[k] = G(v)
    return out
