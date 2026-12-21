"""Nessa the Plesiosaur - the shared figure for nessa-plesiosaur (front) and nessa-plesiosaur-loch (reverse).

One plesiosaur, drawn once and posed per coin: a small reptile head (a rounded cranium, a short
snout, a nostril near its tip), a very long neck that tapers from a deep base to the head, a broad
body or humps of the back, paddle flippers and a short pointed tail. The neck, body and head are ONE
outline (a tapered blade along a smooth centreline, unioned with the head and filleted).

Her markings are the same on both coins:
  * her skin (neck, body, humps, flippers, tail) is green glass (diagonal hatch) with irregular clear
    dapples; the head is plain green;
  * a pale throat stripe runs along the underside of the neck from the chest up to the head, with
    short cross lines like a reptile's belly scales; its lead follows the curve of the neck;
  * open mouth (front): the lower jaw swings down, pale, and the mouth is dark glass with white teeth;
    closed mouth (reverse): the head is one piece with a long painted smile;
  * eye: "wide" (startled: a white eye, a pupil and a raised brow) or "happy" (closed, curving up).

Coordinates are design units = mm on the medallion (both coins are laid out at ~1:1), y down. A head
is placed with a HeadFrame (base = back of the skull, tilt = degrees nose-up, facing +1/-1), so the
same head can look right (front) or left (reverse). Also here: hatch, tidy (folds sliver scenery
pieces into their neighbours), wedge (a sky wedge from the hole) and small shape helpers.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# small shape helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def clean(g, grid=0.002):
    return shapely.set_precision(g.buffer(0), grid)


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


def offset_curve(cl, widths, frac, n=16):
    """The line running along a blade at `frac` of its half-width (+1 = the +normal edge)."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return c + nrm * (w * frac)[:, None]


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


def wedge(hc, lo, hi, R=40.0):
    """A sky wedge from the hole centre between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(hc)] + [tuple(np.asarray(hc) + R * np.array([np.cos(t), np.sin(t)])) for t in a])


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbour it shares the longest
    edge with (preferring the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep
    their exact shape: they are never grown or merged away. Returns [{"poly", "role"}]."""
    items = []
    covered = None
    for r in reversed(regions):                       # topmost first: each takes what is still free
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = clean(vis)
        covered = r["poly"] if covered is None else unary_union([covered, r["poly"]])
        for p in polys(vis):
            if p.area > 0.005:
                items.append([p, r["role"]])

    def small(p):
        return p.area < min_area or p.buffer(-min_w / 2).is_empty

    changed = True
    while changed:
        changed = False
        for i, (p, role) in enumerate(items):
            if role in hard or not small(p):
                continue
            best, bj = 0.0, None
            for j, (q, r2) in enumerate(items):
                if j == i or r2 in hard:
                    continue
                shared = p.buffer(0.03).intersection(q.buffer(0.03)).area
                if r2 == role:
                    shared *= 3.0
                if shared > best:
                    best, bj = shared, j
            if bj is None or best < 1e-4:
                continue
            items[bj][0] = clean(unary_union([items[bj][0], p.buffer(0.02)]))
            del items[i]
            changed = True
            break
    return [{"poly": p, "role": role} for p, role in items]


# ---------------------------------------------------------------------------------------------
# the head
# ---------------------------------------------------------------------------------------------
SNOUT_FROM = 2.2
SNOUT = 0.72          # her snout: shorter than a real plesiosaur's, so the head reads as a reptile's, not a bill


class HeadFrame:
    """Points on the head: s along it (back of the skull -> snout tip), h above its axis (toward the crown).
    tilt = degrees nose-up; facing = +1 (looks right) or -1 (looks left, mirrored); snout < 1 shortens the
    snout in front of the eye (s > SNOUT_FROM) without changing the cranium."""

    def __init__(self, base, tilt_deg, scale=1.0, facing=1, snout=1.0):
        a = np.radians(tilt_deg)
        f = float(facing)
        self.base = np.asarray(base, float)
        self.u = np.array([f * np.cos(a), -np.sin(a)]) * scale
        self.n = np.array([-f * np.sin(a), -np.cos(a)]) * scale
        self.k, self.f, self.snout = scale, f, snout

    def __call__(self, s, h):
        if s > SNOUT_FROM:
            s = SNOUT_FROM + (s - SNOUT_FROM) * self.snout
        return tuple(self.base + self.u * s + self.n * h)

    def pts(self, sh):
        return [self(s, h) for s, h in sh]


# The head in head units (s along it from the back of the skull, h up), about 5.9 long and 2.6 deep.
# The skull carries the upper jaw: crown -> brow -> long snout -> a slightly hooked tip -> back along the
# upper jaw's edge to the corner of the mouth -> cheek -> throat.
SKULL = [(-0.35, 1.0), (0.45, 1.42), (1.5, 1.6), (2.4, 1.32), (3.3, 1.02), (4.35, 0.84), (5.2, 0.66),
         (5.7, 0.38), (5.88, 0.02), (5.72, -0.3), (5.3, -0.42), (4.4, -0.36), (3.2, -0.28), (2.05, -0.2),
         (1.35, -0.28), (0.95, -0.6), (0.45, -0.82), (-0.35, -0.72)]
UPPER_EDGE = [(1.25, -0.28), (2.05, -0.2), (3.2, -0.28), (4.4, -0.36), (5.45, -0.4)]   # mouth corner -> tip
# the lower jaw (closed): from the corner of the mouth along its upper edge to the chin, back under it
JAW = [(1.3, -0.32), (2.1, -0.36), (3.25, -0.42), (4.45, -0.48), (5.45, -0.52), (5.62, -0.78), (5.2, -1.08),
       (4.1, -1.22), (2.9, -1.35), (1.8, -1.42), (1.05, -1.35), (0.8, -0.9)]
JAW_EDGE = [(5.45, -0.5), (4.45, -0.48), (3.25, -0.42), (2.1, -0.36), (1.25, -0.32)]   # tip -> corner
HINGE = (0.95, -0.55)                      # the jaw swings open about this point
EYE = (1.95, 0.62)
NOSTRIL = (5.1, 0.5)
FACE = [(-0.1, 1.6), (0.05, 0.5), (0.35, -0.4), (0.9, -0.85)]   # the back of the head: nape -> corner of the jaw


def _rot(p, c, g):
    """Rotate (s, h) about c by g degrees, opening the lower jaw downward (toward -h)."""
    a = np.radians(g)
    ds, dh = p[0] - c[0], p[1] - c[1]
    return (c[0] + ds * np.cos(a) + dh * np.sin(a), c[1] - ds * np.sin(a) + dh * np.cos(a))


def head_shapes(H, gape=0.0):
    """Head pieces for a HeadFrame: (head, skull, jaw, mouth, teeth).
    gape > 0 opens the mouth (degrees): the lower jaw swings down about the hinge and the open mouth
    between the jaws becomes its own piece, with a few teeth on each jaw (polygons, design units).
    gape = 0: one rounded head (skull and jaw merged); the mouth is painted by nessa()."""
    skull = smooth(H.pts(SKULL), n=10)
    if gape <= 0:
        jaw = smooth(H.pts(JAW), n=10).difference(skull)
        whole = unary_union([skull, jaw]).buffer(0.3, join_style="round").buffer(-0.3, join_style="round")
        return whole, whole, jaw, Polygon(), []
    jaw = smooth(H.pts([_rot(p, HINGE, gape) for p in JAW]), n=10).difference(skull)
    lo_edge = [_rot(p, HINGE, gape) for p in JAW_EDGE]
    mouth = Polygon(H.pts([(1.0, -0.4)] + UPPER_EDGE + lo_edge)).buffer(0).difference(skull).difference(jaw)
    whole = unary_union([skull, jaw, mouth]).buffer(0.1, join_style="round").buffer(-0.1, join_style="round")
    # teeth: little cones on each jaw's edge, raked forward, pointing across the mouth
    teeth = []
    for edge, sgn, spots, ht in ((LineString(UPPER_EDGE), -1, (0.5, 0.7, 0.88), 0.62),
                                 (LineString(lo_edge[::-1]), 1, (0.55, 0.78), 0.55)):
        for fr in spots:
            p = np.array(edge.interpolate(fr, normalized=True).coords[0])
            q = np.array(edge.interpolate(min(fr + 0.02, 1), normalized=True).coords[0])
            t = (q - p) / np.linalg.norm(q - p)
            nv = np.array([-t[1], t[0]])
            if nv[1] * sgn < 0:                       # upper teeth point down (-h), lower teeth up (+h)
                nv = -nv
            base_a, base_b = p - t * 0.2 - nv * 0.12, p + t * 0.2 - nv * 0.12
            tip = p + nv * ht + t * 0.12
            teeth.append(Polygon(H.pts([tuple(base_a), tuple(base_b), tuple(tip)])))
    return whole, skull, jaw, mouth, teeth


# ---------------------------------------------------------------------------------------------
# the whole plesiosaur
# ---------------------------------------------------------------------------------------------
def nessa(pose):
    """Build Nessa in a pose (coin mm). pose keys:
         head = dict(base, tilt, scale, facing, gape[, snout])
         neck = (centreline pts from the body to the back of the skull, widths along it)
         throat = fraction of the neck's half-width from the centre where the throat stripe runs (0..1)
         fillet = radius rounding the joins of head and neck (default 0.5)
         face = head-frame pts of the back of the head (default FACE: nape -> corner of the jaw)
         eye = "dot", "wide" or "happy"; gaze = pupil offset for a wide eye
         body = closed outline pts of the body above the water (or None)
         humps = [closed outline pts] of humps of the back rising from the water
         flippers = [(centreline, widths)] (near flippers, drawn in front)
         far_flippers = [(centreline, widths)] (behind the body)
         tail = (centreline, widths) or None
         belly = pts continuing the throat stripe down the chest to the water (or None)
         waterline = y of the water surface: nothing of her shows below it
         halo = ((s, h) on the head, radius)
    Returns a dict: sil, core, humps, tail, parts, leads, role(pt) (roles n_*), eyes, details, halo, H,
    stripe, teeth, eye_white."""
    hp = pose["head"]
    f = hp.get("facing", 1)
    H = HeadFrame(hp["base"], hp["tilt"], hp.get("scale", 1.0), f, hp.get("snout", SNOUT))
    head, upper, jaw, mouth, teeth = head_shapes(H, hp.get("gape", 0.0))

    WL = pose["waterline"]
    above = box(-10, -10, 50, WL)

    ncl, nw = pose["neck"]
    neck = blade(ncl, nw)
    body = smooth(pose["body"], n=14) if pose.get("body") else Polygon()
    humps = [smooth(h, n=14) for h in pose.get("humps", [])]
    flips = [blade(c, w) for c, w in pose.get("flippers", [])]
    far_flips = [blade(c, w) for c, w in pose.get("far_flippers", [])]
    tail = blade(*pose["tail"]) if pose.get("tail") else Polygon()

    # neck + body + head as ONE outline: union, then a fillet so the joins flow
    trunk = unary_union([neck, body]).buffer(0.6, join_style="round").buffer(-0.6, join_style="round")
    r = pose.get("fillet", 0.5)
    core = unary_union([trunk, head]).buffer(r, join_style="round").buffer(-r, join_style="round")
    core = unary_union([core, mouth]) if not mouth.is_empty else core
    core = clean(core.intersection(above))
    humps = [clean(h.intersection(above)) for h in humps]
    flips = [clean(fl.intersection(above)) for fl in flips]
    far_flips = [clean(fl.intersection(above).difference(core.buffer(0.02))) for fl in far_flips]
    tail = clean(tail.intersection(above)) if not tail.is_empty else tail
    sil = clean(unary_union([core, tail] + humps + flips + far_flips))

    # ---------------- leads ----------------
    leads = []
    # The head is one region: the skull in front of the face line (the back of the head, from the nape
    # down to the corner of the jaw), the lower jaw and the open mouth. Its whole edge inside the body is
    # leaded, so the neck's leads can end on it.
    face = LineString(catmull(H.pts(pose.get("face", FACE)), n=8))
    front = Polygon(list(face.coords) + [H(14, -8), H(14, 8)]).buffer(0)       # in front of the face line
    if mouth.is_empty:          # closed: the face line runs from the nape to the throat; all in front is head
        head_reg = clean(core.intersection(front))
    else:                       # open: skull in front of the face line, plus the swung jaw and the mouth
        head_reg = clean(unary_union([upper.intersection(front), jaw, mouth]).buffer(0.03).buffer(-0.03)
                         .intersection(core))
    head_reg = max(polys(head_reg), key=lambda g: g.area)
    leads.append(head_reg.exterior.intersection(core.buffer(-0.03)))
    # the throat stripe: along the neck's underside from the chest (and the belly) up to the head
    stripe_pts = [tuple(p) for p in offset_curve(ncl, nw, pose.get("throat", 0.25) * f)]
    belly = list(pose.get("belly") or [])
    stripe = LineString(belly[::-1] + stripe_pts)
    stripe = max(flat(stripe.difference(head_reg)), key=lambda g: g.length)
    leads.append(stripe.intersection(core))
    # inside an open head: the mouth and the lower jaw (a closed mouth is painted: the head is one piece)
    if not mouth.is_empty:
        leads.append(mouth.exterior.intersection(core.buffer(-0.02)))
        leads.append(jaw.exterior.intersection(core.buffer(-0.02)).difference(mouth.buffer(0.02)))
    # flippers drawn in front of the body; far ones behind; humps and tail are separate pieces
    for fl in flips:
        leads.append(fl.exterior.intersection(core.buffer(0.01)))
    for h in humps:
        leads.append(h.exterior)
    if not tail.is_empty:
        leads.append(tail.exterior.intersection(core.buffer(0.01)))

    # ---------------- roles ----------------
    # the throat side of the stripe (its +normal side for a right-facing neck)
    throat_band = stripe.buffer(3.0 * f, single_sided=True)
    flip_u = unary_union(flips) if flips else Polygon()
    far_u = unary_union(far_flips) if far_flips else Polygon()
    hump_u = unary_union(humps) if humps else Polygon()

    def role(pt):
        if not mouth.is_empty and mouth.buffer(-0.02).contains(pt):
            return "n_mouth"
        if flip_u.buffer(0.02).contains(pt) and not core.buffer(-0.2).contains(pt.buffer(0.1)) \
                and flip_u.contains(pt):
            return "n_flipper"
        if far_u.contains(pt):
            return "n_flipper_far"
        if hump_u.buffer(0.02).contains(pt) and not core.contains(pt):
            return "n_back"
        if not tail.is_empty and tail.contains(pt) and not core.contains(pt):
            return "n_back"
        if head_reg.buffer(0.02).contains(pt):
            if not mouth.is_empty and jaw.buffer(0.02).contains(pt) and not upper.buffer(-0.05).contains(pt):
                return "n_jaw"
            return "n_head"
        if throat_band.contains(pt):
            return "n_throat"
        return "n_back"

    # ---------------- eye, nostril, brow ----------------
    details = [LineString([H(*NOSTRIL), H(NOSTRIL[0] + 0.28, NOSTRIL[1] - 0.05)])]
    style = pose.get("eye", "dot")
    es, eh = EYE
    eye_white = None
    if style == "wide":                           # startled: a white eye with the pupil looking forward
        ring = [H(es + 0.5 * np.cos(t), eh + 0.5 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 33)]
        details.append(LineString(ring))
        eye_white = Polygon(ring)
        gs, gh = pose.get("gaze", (0.2, -0.12))
        eyes = [(H(es + gs, eh + gh), 0.21 * H.k)]
        details.append(LineString(catmull(H.pts([(es - 0.55, eh + 0.75), (es, eh + 0.95), (es + 0.6, eh + 0.82)]), n=6)))
    elif style == "happy":                        # a contented closed eye, curving up
        eyes = []
        for d in (0.0, 0.045, 0.09):
            details.append(LineString(catmull(H.pts([(es - 0.42, eh - 0.05 + d), (es, eh + 0.22 + d),
                                                      (es + 0.42, eh - 0.05 + d)]), n=6)))
    else:
        eyes = [(H(*EYE), 0.27 * H.k)]
    if mouth.is_empty:                            # the closed mouth: a long smile, turned up at the corner
        for d in (0.0, 0.05):
            details.append(LineString(catmull(H.pts([(5.75, -0.36 + d), (4.4, -0.3 + d), (3.0, -0.24 + d),
                                                      (1.8, -0.2 + d), (1.2, -0.08 + d), (0.95, 0.22 + d)]), n=8)))
    halo = None
    if pose.get("halo"):
        hs, hr = pose["halo"]
        halo = (H(*hs), hr)
    return dict(H=H, sil=sil, core=core, head=head, upper=upper, jaw=jaw, mouth=mouth, teeth=teeth,
                eye_white=eye_white, flips=flips, far_flips=far_flips, humps=humps, tail=tail, parts=[sil],
                leads=leads, role=role, eyes=eyes, details=details, halo=halo, stripe=stripe, waterline=WL)


# ---------------------------------------------------------------------------------------------
# her painted glass (mm)
# ---------------------------------------------------------------------------------------------
def nessa_textures(N, seed=21, dapple_gap=1.15):
    """Textures for Nessa's panes (mm). N is the dict from nessa(); shapes in it are design units and are
    mapped through ctx.T, so a small drift in placement doesn't matter."""
    rng = np.random.default_rng(seed)
    cands = []
    for j, gy in enumerate(np.arange(0.2, 35, 0.5)):
        for gx in np.arange(0.2 + (0.25 if j % 2 else 0), 35, 0.5):
            p = np.array([gx, gy]) + rng.uniform(-0.17, 0.17, 2)
            r = rng.choice([0.22, 0.28, 0.34])
            cands.append((p, (r, rng.uniform(0.6, 0.85), rng.uniform(0, 180))))
    cands = [cands[i] for i in rng.permutation(len(cands))]
    placed = []

    def back(pane, ctx):
        """Green skin (diagonal hatch) with irregular clear dapples."""
        reg = pane.buffer(-0.08)
        inner = pane.buffer(-0.3)
        holes, out = [], []
        x0, y0, x1, y1 = pane.bounds
        if not inner.is_empty:
            for p, r in cands:
                if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                    continue
                rr, sq, ang = r
                c = affinity.rotate(affinity.scale(Point(*p).buffer(rr, 16), 1.0, sq), ang)
                if not inner.contains(c):
                    continue
                if any(np.hypot(*(p - q)) < dapple_gap for q in placed):
                    continue
                placed.append(p)
                out.append(LineString(c.exterior.coords))
                holes.append(c.buffer(0.14))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.4, 45)

    def plain_green(pane, ctx):
        """Green skin on the head; the white of a wide eye stays clear."""
        reg = pane.buffer(-0.08)
        if N.get("eye_white") is not None:
            reg = reg.difference(ctx.T(N["eye_white"]).buffer(0.06))
        return hatch(reg, 0.4, 45)

    def throat(pane, ctx):
        """Pale throat: short cross lines like belly scales, square to the stripe."""
        st = ctx.T(N["stripe"])
        reg = pane.buffer(-0.1)
        out = []
        L = st.length
        for d in np.arange(0.25, L, 0.5):
            p = np.array(st.interpolate(d).coords[0])
            q = np.array(st.interpolate(min(d + 0.05, L)).coords[0])
            if np.allclose(p, q):
                continue
            t = (q - p) / np.linalg.norm(q - p)
            nv = np.array([-t[1], t[0]])
            out += flat(LineString([p - nv * 3.0, p + nv * 3.0]).intersection(reg))
        return [l for l in out if l.length > 0.18]

    def mouth(pane, ctx):
        """The open mouth: dark glass, with white teeth on both jaws."""
        reg = pane.buffer(-0.07)
        out = []
        th = [ctx.T(t) for t in N["teeth"]]
        for t in th:
            vis = t.intersection(pane.buffer(-0.02))
            if vis.area > 0.02:
                out += [LineString(g.exterior.coords) for g in polys(vis)]
        if th:
            reg = reg.difference(unary_union(th).buffer(0.1))
        return out + hatch(reg, 0.26, 45) + hatch(reg, 0.26, -45)

    def pale(pane, ctx):
        return []

    return {"n_back": back, "n_head": plain_green, "n_throat": throat, "n_flipper": back,
            "n_flipper_far": back, "n_mouth": mouth, "n_jaw": pale}
