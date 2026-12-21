"""Hopkins the Frog - the shared figure for both sides of the coin.

A green frog sitting in profile, facing right in its own local frame:
  * one continuous outline from the snout over the bulging eye, down the sloping back to the
    round rump and back under the belly and throat to the chin,
  * a big eye on a dome on top of the head: the upper part of the dome is the lid (skin), the lower
    part the golden iris with a dark horizontal pupil; a round eardrum (tympanum) behind it, and a
    wide mouth from the snout tip back under the eye, turned up at the corner,
  * the long hind leg folded in three: the big thigh along the flank, the shin folded back under
    it from the knee to the heel, and the long webbed foot laid forward along the ground,
  * a straight foreleg with a small splayed hand,
  * a green back with dark spots (fitted to the back glass each side shows: fit_spots), a pale
    yellow throat and belly. (Dark bars across the thigh were tried and read as a pair of eyes.)

Also here: frog_role / frog_textures (the frog's glass), small_frog (the simplified frogs of the
plague on the front), tidy_leads (carries lead ends that stop just short onto the nearest lead).

Local units are mm at the expected scale (~1). y points down. The seat (whatever he sits on) is
y = 0; the back of the rump is near x = 0.6; the snout is at x ~ 13.7.

frog(pose) returns a dict of shapely geometries in the local frame; place() maps the whole dict
with a similarity transform (scale, optional mirror, translation).
"""
import numpy as np
from shapely import affinity, set_precision
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from medallion_lib import catmull, flat


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def clean(g):
    return set_precision(g.buffer(0), 0.002)


def limb(joints, widths, n=12):
    """A tapered limb along a smooth centreline; widths given at each joint."""
    c = catmull(joints, n=n)
    m = len(c)
    idx = np.linspace(0, len(joints) - 1, m)
    w = np.interp(idx, np.arange(len(joints)), widths)
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    left, right = c + nrm * w[:, None] / 2, c - nrm * w[:, None] / 2
    return Polygon(np.vstack([left, right[::-1]])).buffer(0)


def hatch(reg, pitch, angle, minlen=0.15):
    if reg is None or reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for kk in np.arange(-R, R, pitch):
        p0 = c + nv * kk - dv * R
        out += flat(LineString([p0, p0 + dv * 2 * R]).intersection(reg))
    return [l for l in out if l.length > minlen]


def solid(poly, step=0.07):
    """A small shape etched solid: its outline plus nested offsets."""
    out, g = [], poly
    while not g.is_empty:
        out += flat(g.boundary)
        g = g.buffer(-step)
    return [l for l in out if l.length > 0.1]


# ---------------------------------------------------------------------------
# poses
# ---------------------------------------------------------------------------
POSES = {
    # the throne: sitting up straight, chest out, chin lifted, eyes half shut - very pleased with himself
    "throne": dict(body_tilt=3.0, head_tilt=8.0, lid=0.4, look=(-0.05, 0.1)),
    # the lily pad: an ordinary frog sit, head lifted to the dove, eye wide open and looking up
    "pad": dict(body_tilt=4.0, head_tilt=10.0, lid=0.27, look=(0.25, -0.15)),
}

HIP = np.array([1.4, -1.0])          # the body tilts about the hip
NECK = np.array([8.0, -6.6])         # the head turns about the back of the skull


def frog(pose="pad"):
    P = POSES[pose]
    tb, th = np.radians(P["body_tilt"]), np.radians(P["head_tilt"])

    def rot(p, a, piv):
        dx, dy = p[0] - piv[0], p[1] - piv[1]
        return (piv[0] + dx * np.cos(a) + dy * np.sin(a), piv[1] - dx * np.sin(a) + dy * np.cos(a))

    neck_t = rot(NECK, tb, HIP)

    def L(pts):
        """Local points (x, y, body weight, head weight) -> posed points."""
        out = []
        for p in pts:
            x, y = p[0], p[1]
            wb = p[2] if len(p) > 2 else 1.0
            wh = p[3] if len(p) > 3 else 1.0
            q = rot((x, y), tb * wb, HIP)
            q = rot(q, th * wh, neck_t)
            out.append(q)
        return out

    # ---------------- ONE outline: snout -> head -> back -> rump -> belly -> throat -> chin ----------------
    outline = L([
        (14.1, -5.5, 1, 1), (14.25, -6.05, 1, 1), (13.95, -6.65, 1, 1),       # round blunt snout
        (13.1, -7.15, 1, 1), (11.8, -7.55, 1, 1), (10.4, -7.85, 1, 1),         # nostril bump, forehead
        (8.9, -7.85, 1, 1), (7.9, -7.55, 1, 0.7), (6.7, -7.15, 1, 0.2),        # behind the eye
        (5.3, -6.6, 0.85, 0), (3.7, -6.0, 0.6, 0), (2.35, -5.1, 0.3, 0),        # back, the hump over the hips
        (1.25, -3.85, 0.1, 0), (0.6, -2.4, 0, 0), (0.45, -1.2, 0, 0), (0.85, -0.3, 0, 0),   # round rump
        (2.4, -0.02, 0, 0), (5.0, -0.12, 0.1, 0), (8.0, -0.9, 0.3, 0),          # under the legs
        (10.2, -1.75, 0.6, 0), (11.55, -2.65, 0.9, 0), (12.35, -3.55, 1, 0.2),  # belly, full chest
        (12.85, -4.35, 1, 0.6), (13.45, -4.95, 1, 1), (13.9, -5.25, 1, 1),      # throat, chin
    ])
    body = smooth(outline, n=14)
    eye_c = L([(10.35, -8.25, 1, 1)])[0]
    eye_r = 1.72
    dome = Point(*eye_c).buffer(eye_r, 72)
    tymp_c = L([(8.05, -6.45, 1, 0.9)])[0]
    tymp = Point(*tymp_c).buffer(0.68, 48)

    # the eyelid: a gentle arc across the dome; above it is skin, below it the golden eye
    lid_h = eye_r * (1 - 2 * P["lid"])               # height of the lid edge above the dome centre
    lid_line = LineString(catmull([(eye_c[0] - 2.3, eye_c[1] - lid_h + 0.3), (eye_c[0], eye_c[1] - lid_h - 0.08),
                                   (eye_c[0] + 2.3, eye_c[1] - lid_h + 0.3)], n=10))
    iris = dome.difference(Polygon(list(lid_line.coords) + [(eye_c[0] + 3, eye_c[1] - 5),
                                                             (eye_c[0] - 3, eye_c[1] - 5)]).buffer(0))
    iris = max(getattr(iris, "geoms", [iris]), key=lambda g: g.area)
    # the pupil: a dark horizontal oval, looking where the pose says
    ib = iris.bounds
    ic = np.array([(ib[0] + ib[2]) / 2, (ib[1] + ib[3]) / 2]) + np.array(P["look"])
    th_ = np.linspace(0, 2 * np.pi, 48)
    pupil = Polygon(np.c_[ic[0] + 0.66 * np.cos(th_), ic[1] + 0.58 * np.sin(th_)]).intersection(iris.buffer(-0.24))
    glint = Point(ic[0] - 0.22, ic[1] - 0.2).buffer(0.2, 24)          # a spark of light in the pupil

    # ---------------- the folded hind leg (on the seat: it does not tilt) ----------------
    # thigh: a big rounded haunch from the rump forward to the knee (its back end is the rump's outline)
    thigh = smooth([(0.3, -2.3), (0.75, -3.55), (2.2, -4.5), (4.1, -4.8), (6.1, -4.25), (7.9, -3.4),
                    (9.05, -2.75), (9.25, -2.25), (8.7, -2.0), (6.8, -2.1), (4.4, -2.2), (2.2, -2.05),
                    (0.5, -1.7)], n=12)
    # shin: folded back under it, from the knee down to the heel; drawn reaching up into the thigh so
    # the two share one edge (the shin piece is what shows below the thigh)
    shin = smooth([(9.3, -2.7), (9.4, -1.8), (8.8, -1.3), (6.8, -1.12), (4.4, -0.98), (2.2, -0.88),
                   (0.55, -0.95), (0.3, -1.45), (0.6, -2.3), (3.6, -2.75), (6.6, -2.75)], n=12)
    # the long foot: from the heel forward along the seat (again reaching up into the shin)
    foot = smooth([(0.5, -1.3), (3.6, -1.4), (6.6, -1.45), (8.3, -1.35), (9.3, -0.9), (9.3, -0.3),
                   (9.2, 0.0), (5.0, 0.0), (1.6, 0.0), (0.6, -0.1), (0.4, -0.6)], n=10)
    TOE_ROOT = np.array([8.7, -0.55])
    TOES = [(-30, 2.2), (-10, 2.4), (6, 2.1)]             # (angle, length): splayed forward
    toes, tips = [], []
    for ang, ln in TOES:
        a = np.radians(ang)
        tip = TOE_ROOT + ln * np.array([np.cos(a), np.sin(a)])
        tips.append(tip)
        toes.append(LineString([TOE_ROOT, tip]).buffer(0.3, cap_style=1))
    # webbing between the toes: edges that dip between the tips
    web_pts = [tuple(TOE_ROOT)]
    for i in range(len(tips) - 1):
        a, b = tips[i], tips[i + 1]
        mid = (a + b) / 2
        web_pts += [tuple(a), tuple(mid + (TOE_ROOT - mid) * 0.3)]
    web_pts.append(tuple(tips[-1]))
    web = Polygon(web_pts).buffer(0)
    foot = unary_union([foot, web] + toes).buffer(0.1).buffer(-0.1)
    foot = foot.intersection(Polygon([(-5, 0.0), (20, 0.0), (20, -20), (-5, -20)])).buffer(0)

    # ---------------- the foreleg: straight down from the shoulder, hand splayed on the seat ----------------
    sh = L([(12.0, -3.1, 1, 0)])[0]
    if P.get("rest"):
        # the hand laid on something in front of him (the throne's lion): the arm reaches forward
        rest = np.array(P["rest"])
        wrist = (rest[0] - 0.35, rest[1] - 0.45)
        elbow = ((sh[0] + wrist[0]) / 2 - 0.1, (sh[1] + wrist[1]) / 2 + 0.35)
        arm = limb([sh, elbow, wrist], [1.6, 1.2, 1.0])
        root, ground = np.array([wrist[0] + 0.05, rest[1] - 0.4]), rest[1]
    else:
        wrist = (max(sh[0] + 0.45, 12.4), -0.65)
        arm = limb([sh, ((sh[0] + wrist[0]) / 2 + 0.05, (sh[1] + wrist[1]) / 2), wrist], [1.6, 1.15, 1.0])
        root, ground = np.array([wrist[0] + 0.1, -0.4]), 0.0
    hand_pts = []
    spread = ((-4, 1.15), (14, 1.3)) if P.get("rest") else ((-10, 1.1), (10, 1.35), (30, 1.05))
    for ang, ln in spread:
        a = np.radians(ang)
        tip = root + ln * np.array([np.cos(a), np.sin(a) * 0.4])
        hand_pts.append(LineString([root, tip]).buffer(0.3 if P.get("rest") else 0.26, cap_style=1))
    hand = unary_union(hand_pts + [Point(root[0] - 0.05, root[1] - 0.1).buffer(0.52)]).buffer(0.25 if P.get("rest") else 0.1)
    hand = hand.buffer(-0.25 if P.get("rest") else -0.1)
    hand = hand.intersection(Polygon([(-5, ground), (30, ground), (30, -20), (-5, -20)])).buffer(0)
    arm = unary_union([arm, hand]).buffer(0.1).buffer(-0.1)

    # the three pieces of the leg as a partition: thigh, then what shows of the shin, then of the foot;
    # all three are cut by one smooth curve at the back, so they end together on the rump's outline
    back_cut = Polygon(catmull([(0.75, -3.6), (0.3, -2.5), (0.22, -1.3), (0.45, -0.35), (0.9, 0.3)], n=10).tolist()
                       + [(20, 0.3), (20, -6), (0.75, -6)]).buffer(0)
    thigh = thigh.buffer(0.25).difference(Polygon([(-5, -20), (0.9, -20), (0.9, -3.2), (-5, -3.2)])).union(thigh)
    thigh, shin, foot = [g.intersection(back_cut).buffer(0) for g in (
        thigh, shin.union(box(-1, -2.4, 1.5, -0.8)), foot.union(box(-1, -1.3, 1.5, 0.0)))]
    shin = shin.difference(thigh).buffer(0)
    foot = foot.difference(shin).difference(thigh).buffer(0)
    foot = max(getattr(foot, "geoms", [foot]), key=lambda g: g.area)
    legs = unary_union([thigh, shin, foot])
    # the belly comes right down to the foot in front of the knee (no little gaps of background
    # between belly, toes and foreleg)
    fill = Polygon(L([(7.6, -0.7, 0.3, 0), (8.8, -1.3, 0.5, 0), (10.6, -2.1, 0.8, 0), (12.3, -3.0, 1, 0)]) +
                   [(L([(12.3, -3.0, 1, 0)])[0][0] + 0.05, -2.4), (L([(12.3, -3.0, 1, 0)])[0][0] + 0.05, 0.0),
                    (7.6, 0.0)]).buffer(0).difference(arm.buffer(-0.01)).intersection(
                        Polygon([(-5, 0.0), (30, 0.0), (30, -20), (-5, -20)]))
    body = unary_union([body, fill.difference(legs.buffer(-0.01))]).buffer(0.05).buffer(-0.05)
    silhouette = clean(unary_union([body, dome, legs, arm]).buffer(0.15).buffer(-0.15))

    # ---------------- leads that follow the form ----------------
    mouth = LineString(catmull(L([(14.7, -5.55, 1, 1), (12.8, -5.52, 1, 1), (11.2, -5.62, 1, 1),
                                  (9.9, -5.85, 1, 1), (8.95, -6.02, 1, 0.9), (8.45, -5.75, 1, 0.85)]), n=10))
    # head | body: from behind the eye, round behind the eardrum, down the chest to the top of the foreleg
    neck = LineString(catmull(L([(9.05, -8.8, 1, 1), (8.95, -7.5, 1, 0.9), (7.15, -6.75, 1, 0.6),
                                 (7.25, -5.45, 1, 0.3), (8.8, -4.3, 1, 0.1), (10.9, -3.45, 1, 0),
                                 (12.1, -2.85, 1, 0)]), n=10))
    # back | belly: along the flank from the neck line to the top of the knee
    flank = LineString(catmull(L([(8.5, -4.3, 1, 0.1), (8.3, -3.75, 0.9, 0), (8.55, -3.05, 0.6, 0),
                                  (8.9, -2.6, 0.4, 0)]), n=10))
    neck_lead = neck.difference(dome.buffer(-0.02))           # added by the subject (the front cuts it)
    leads = [mouth, flank, lid_line.intersection(dome)]
    leads.append(dome.exterior.intersection(body.buffer(0.02)))
    leads.append(tymp.exterior)
    edge = silhouette.exterior.buffer(0.06)
    for g in (thigh, shin, foot):
        for ring in flat(g.boundary):
            leads.append(ring.difference(edge))
    leads.append(arm.exterior.difference(edge))

    # zones (for roles)
    nc = list(neck.coords)
    head_zone = clean(Polygon(nc + [(nc[-1][0] + 8, nc[-1][1]), (25, -20), (nc[0][0], -20)]).buffer(0))
    mc = list(mouth.coords)
    jaw_zone = clean(Polygon(mc + [(mc[-1][0] - 1.0, mc[-1][1] + 6), (25, 5), (25, mc[0][1])]).buffer(0))
    fc = list(flank.coords)
    belly_zone = clean(Polygon(fc + [(fc[-1][0] + 2, fc[-1][1] + 3), (16, 3), (16, fc[0][1] - 2)]).buffer(0))

    # ---------------- painted details ----------------
    nostril = L([(13.2, -6.5, 1, 1)])[0]
    # dark spots on the back (centres, radii)
    back_spots = [(c, r) for c, r in zip(L([(5.45, -5.65, 0.85, 0), (7.25, -4.65, 1, 0), (3.95, -5.0, 0.6, 0)]),
                                         (0.45, 0.3, 0.27))]
    toe_lines = [LineString([TOE_ROOT + (t - TOE_ROOT) * 0.2, TOE_ROOT + (t - TOE_ROOT) * 0.78]) for t in tips]
    return dict(
        silhouette=silhouette, body=body, dome=dome, iris=iris, pupil=pupil, glint=glint, tymp=tymp,
        thigh=thigh, shin=shin, foot=foot, arm=arm,
        legs=legs, leads=leads, neck_lead=neck_lead, details=[], toe_lines=toe_lines, mouth=mouth, flank=flank, neck=neck,
        head=head_zone, jaw=jaw_zone, belly=belly_zone,
        eye=(eye_c, eye_r), nostril=(nostril, 0.16), back_spots=back_spots,
        L=L,
    )


def frog_role(F, pt):
    """Role of a glass piece of the (placed) frog at point pt."""
    if F["iris"].buffer(0.02).contains(pt):
        return "iris"
    if F["dome"].buffer(-0.02).contains(pt):
        return "frog_skin"
    if F["tymp"].buffer(0.02).contains(pt):
        return "tympanum"
    if F["foot"].contains(pt) and not F["shin"].contains(pt) and not F["thigh"].contains(pt):
        return "webfoot"
    if F["thigh"].contains(pt):
        return "frog_thigh"
    if F["shin"].contains(pt) or F["arm"].contains(pt):
        return "frog_leg"
    if F["head"].contains(pt):
        return "frog_throat" if F["jaw"].contains(pt) else "frog_skin"
    if F["belly"].contains(pt):
        return "frog_throat"
    return "frog_back"


def tidy_leads(leads, sil, others=(), tol=0.6, over=0.06):
    """Make every lead end on another lead or on the outline: an end that stops inside the silhouette
    within tol of a lead (or of sil's outline, or of the extra lines in others) is carried on to the
    nearest point of it (a hair past, so the leads join). Works in design units; returns LineStrings."""
    from shapely.ops import nearest_points
    lines = [l for g in leads for l in flat(g) if l.length > 0.05]
    inner = sil.buffer(-0.05)
    out = []
    for i, l in enumerate(lines):
        c = np.asarray(l.coords, float)
        targets = unary_union([sil.boundary] + [g for j, g in enumerate(lines) if j != i] + list(others))
        for end, prev in ((0, 1), (-1, -2)):
            p = c[end]
            if not inner.contains(Point(*p)):
                continue
            d = targets.distance(Point(*p))
            if d < 0.02 or d > tol:
                continue
            q = np.array(nearest_points(targets, Point(*p))[0].coords[0])
            v = q - p
            q = q + v / (np.linalg.norm(v) + 1e-9) * over
            c = np.vstack([q, c]) if end == 0 else np.vstack([c, q])
        out.append(LineString(c))
    return out


def fit_spots(region, n=3, rmax=0.5, rmin=0.24, margin=0.34, gap=0.35):
    """Greedy dark spots inside region (design units): each as big as fits (up to rmax), keeping margin
    from the region's edge and gap between spots. Returns [(centre, radius)]."""
    from shapely.ops import polylabel
    out = []
    free = region.buffer(0)
    for _ in range(n):
        cands = [g for g in getattr(free, "geoms", [free]) if g.geom_type == "Polygon" and not g.is_empty]
        if not cands:
            break
        g = max(cands, key=lambda q: q.area)
        c = polylabel(g, 0.01)
        d = g.exterior.distance(c)
        r = min(rmax, d - margin)
        if r < rmin:
            break
        out.append(((c.x, c.y), r))
        free = free.difference(c.buffer(r + margin + gap, 32))
    return out


def frog_textures(F):
    """The frog's painted glass (all in mm): green skin (diagonal hatch), a spotted back,
    a golden eye with a dark pupil, a pale yellow throat (sparse dots), a clear eardrum and webbed foot."""
    from medallion_lib import tex_dots

    def green(p, ctx):
        return hatch(p.buffer(-0.1), 0.42, 45)

    def spotted(p, ctx):
        spots = [Point(*ctx.Tp(c)).buffer(r * ctx.k, 32) for c, r in F["back_spots"]]
        inside = [s for s in spots if p.buffer(-0.1).contains(s)]
        out = hatch(p.buffer(-0.1).difference(unary_union(inside).buffer(0.17)) if inside else p.buffer(-0.1), 0.42, 45)
        for s in inside:
            out += solid(s, 0.05)
        return out

    def iris(p, ctx):
        pu, gl = ctx.T(F["pupil"]), ctx.T(F["glint"])
        return tex_dots(p.difference(pu.buffer(0.15)), 0.5, 0.07, inset=0.15) + solid(pu.difference(gl), 0.05)

    return {"frog_back": spotted, "frog_skin": green, "frog_leg": green, "frog_thigh": green, "iris": iris,
            "webfoot": lambda p, c: [], "frog_throat": lambda p, c: tex_dots(p, 0.7, 0.06, inset=0.25),
            "tympanum": lambda p, c: []}


def small_frog(s, x0, ground, mirror=False):
    """A small frog of the plague: the same frog drawn simply enough to read at 4-5 mm (a big round eye
    with a big pupil, a flat head, a wide mouth, the thigh as one piece). Sitting, facing right (or left
    if mirror); x0 = the back of its rump, ground = what it sits on."""
    sx = -s if mirror else s

    def G(g):
        return affinity.affine_transform(g, [sx, 0, 0, s, x0 - sx * 0.5, ground])

    def Pt(p):
        return (sx * p[0] + x0 - sx * 0.5, s * p[1] + ground)
    body = smooth([(13.6, -5.0), (13.2, -6.2), (11.8, -7.0), (9.5, -7.3), (7.2, -7.0), (4.8, -6.1),
                   (2.6, -4.7), (1.0, -3.0), (0.5, -1.4), (1.0, -0.2), (4.0, 0.0), (8.5, -0.2),
                   (10.6, -1.6), (12.0, -3.0), (13.0, -4.1)], n=10)
    eye_c = np.array([9.9, -7.6])
    eye = Point(*eye_c).buffer(2.05, 48)
    thigh = smooth([(0.9, -1.4), (1.4, -3.2), (3.0, -4.4), (5.3, -4.2), (7.6, -3.0), (9.0, -1.9),
                    (8.6, -0.9), (6.0, -0.55), (3.0, -0.5), (1.3, -0.6)], n=10)
    arm = limb([(11.3, -2.6), (11.9, -1.3), (12.3, -0.1)], [1.9, 1.5, 1.3])
    feet = smooth([(8.2, 0.0), (8.6, -0.8), (10.8, -0.95), (12.6, -0.7), (14.2, -0.25), (14.1, 0.0)], n=6)
    sil = unary_union([body, eye, thigh, arm, feet]).buffer(0.35).buffer(-0.35)
    sil = clean(G(Polygon(max(getattr(sil, "geoms", [sil]), key=lambda g: g.area).exterior)))
    mouth = G(LineString(catmull([(13.9, -5.05), (12.2, -5.0), (10.4, -5.3), (9.2, -5.75)], n=8)))
    return dict(silhouette=sil, thigh=G(thigh).intersection(sil), eye_disc=G(eye),
                leads=[G(thigh.exterior).intersection(sil.buffer(-0.02)),
                       G(eye.exterior).intersection(G(body).buffer(0.02))],
                details=[mouth], eye=(Pt(eye_c + (0.45, 0.05)), 1.0 * s), s=s)


def place(F, s=1.0, dx=0.0, dy=0.0, mirror=False):
    """Map the whole figure: scale s (mirror flips x), then translate."""
    sx = -s if mirror else s

    def G(g):
        return affinity.affine_transform(g, [sx, 0, 0, s, dx, dy])

    def Pt(p):
        return (sx * p[0] + dx, s * p[1] + dy)

    out = {"mirror": mirror, "s": s, "Pt": Pt, "G": G}
    for k, v in F.items():
        if k in ("leads", "details", "toe_lines"):
            out[k] = [G(g) for g in v]
        elif k in ("eye", "nostril"):
            out[k] = (Pt(v[0]), v[1] * s)
        elif k == "back_spots":
            out[k] = [(Pt(c), r * s) for c, r in v]
        elif k == "L":
            out[k] = v
        else:
            out[k] = G(v)
    return out
