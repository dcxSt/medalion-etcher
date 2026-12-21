"""Agnes the Lamb - the shared figure for agnes-lamb (front) and agnes-lamb-seals (reverse).

One young lamb, drawn once. Her fleece is the signature: big, curly, scalloped wool panes. It is
built from overlapping round tufts painted back to front (a cap of wool on her poll first, then the
back row, the belly row last), so every tuft shows a round top that bulges up like a cloud and the
outline of the whole fleece is scalloped. Each tuft is one pane of glass with one painted curl in it.
Her bare face (clear glass) looks out from under the woolly cap, a soft leaf ear drooping from beneath
it; her legs are slim, with neat dark cloven hooves; a short woolly tail hangs at the rump.

Coordinates are design units (about mm on the medallion), facing RIGHT, y down, the ground under
her hooves at y = 0, her rump near x = 0. `place` scales, shifts and can mirror the finished figure
(the reverse faces left). Also here: her painted textures; `tidy`, which folds sliver pieces of
scenery into their neighbours; and three safeguards for the builder's nested-lead fill and outline
(`seal_slivers`, `outline_inside`, `lighten`), explained where they are defined.
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polylabel, unary_union

from medallion_lib import catmull, curve, polys


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def limb(joints, widths, n=12):
    """A tapered limb along a smooth centreline; widths given at each joint."""
    c = catmull(joints, n=n)
    m = len(c)
    idx = np.linspace(0, len(joints) - 1, m)
    w = np.interp(idx, np.arange(len(joints)), widths)
    k = np.ones(5) / 5
    w = np.convolve(np.r_[[w[0]] * 2, w, [w[-1]] * 2], k, mode="valid")
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    left, right = c + nrm * w[:, None] / 2, c - nrm * w[:, None] / 2
    return Polygon(np.vstack([left, right[::-1]])).buffer(0)


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-0.03)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return out


def hatch(reg, pitch, angle):
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    if reg.is_empty:
        return []
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    return [LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg) for k in np.arange(-R, R, pitch)]


class HeadFrame:
    """Points on the head: s along the head (back of skull -> nose), h above its axis (toward the crown)."""

    def __init__(self, base, tilt_deg, scale=1.0):
        a = np.radians(tilt_deg)
        self.base = np.asarray(base, float)
        self.u = np.array([np.cos(a), -np.sin(a)])
        self.n = np.array([-np.sin(a), -np.cos(a)])
        self.k = scale

    def __call__(self, s, h):
        return tuple(self.base + self.k * (self.u * s + self.n * h))

    def pts(self, sh):
        return [self(s, h) for s, h in sh]


# ---- the head, in head-frame units (a young lamb: a round skull, a short soft muzzle) ----------
HEAD = [(-0.3, 0.4), (0.0, 1.1), (0.75, 1.65), (1.65, 1.72), (2.5, 1.42), (3.1, 1.05),      # poll -> round brow -> Roman nose
        (3.55, 0.6), (3.8, 0.12), (3.8, -0.4),                                            # blunt, soft nose
        (3.6, -0.8), (3.32, -0.9), (3.05, -1.08), (2.3, -1.2), (1.5, -1.38),               # mouth -> small chin -> jaw
        (0.8, -1.45), (0.0, -1.15)]                                                        # cheek -> throat
EAR_ROOT = (-0.2, 0.55)                 # where the ear leaves the head: inside the woolly cap, behind the eye (s, h)
POLL = (0.2, 0.75, 0.95)                # the fleece covering the back of the skull (s, h, r): the face comes out of it
EYE = (1.9, 0.45)
BROW = [(1.48, 0.86), (1.9, 0.98), (2.35, 0.86)]
NOSTRIL = [(3.45, 0.18), (3.62, 0.06), (3.6, -0.16)]
MOUTH = [(3.68, -0.7), (3.45, -0.78), (3.18, -0.7)]


def leaf(root, ang_deg, length, width):
    """A leaf-shaped ear from root, pointing at ang_deg (screen degrees: 0 = right, 90 = down)."""
    a = np.radians(ang_deg)
    v = np.array([np.cos(a), np.sin(a)]); w = np.array([-v[1], v[0]])
    R = np.asarray(root, float)
    pts = [R + w * 0.36 * width, R + v * 0.33 * length + w * 0.5 * width, R + v * 0.7 * length + w * 0.38 * width,
           R + v * length, R + v * 0.7 * length - w * 0.38 * width, R + v * 0.33 * length - w * 0.5 * width,
           R - w * 0.36 * width, R - v * 0.25 * length]
    return Polygon(catmull([tuple(p) for p in pts], closed=True, n=10)).buffer(0)


def fleece_tufts(rows):
    """rows: list (back row first) of lists of (x, y, r) or (x, y, r, y_bottom). Returns the tufts in paint
    order. A tuft with y_bottom (the belly row) has its bottom cut by a shallow arc through (x, y_bottom),
    so the belly is gently scalloped and no tuft is a full circle."""
    out = []
    for row in rows:
        for t in row:
            x, y, r = t[:3]
            g = Point(x, y).buffer(r, 64)
            if len(t) > 3:
                R = 3.2 * r
                g = g.intersection(Point(x, t[3] - R).buffer(R, 96))
            out.append(g)
    return out


def lamb(pose):
    """Build Agnes in a pose (facing right, ground at y = 0). pose keys:
         head=(base_xy, tilt_deg[, scale])   back of the skull and tilt (deg, + = nose up)
         tufts=[row, row, ...]   rows of (x, y, r) wool tufts, back row first (painted first)
         legs={name: {"joints": pts, "widths": ws, "hoof": (x, y_ground, w, h, ang)}} for
              fore_near, fore_far, hind_near, hind_far
         tail=pts of the tail outline
         ear=(screen angle deg, length, width)   the ear hangs from EAR_ROOT this way (180 = straight back)
         eye="open" | "closed"
         close=r   soften the notches between outer tufts (keep it small, or the outline leaves the arcs)
    Returns shapes (design units), leads, eyes, details and role(pt)."""
    H = HeadFrame(*pose["head"])
    head = smooth(H.pts(HEAD), n=14)
    # the wool: a tuft over the back of the skull first, then the neck and the body rows (each painted over
    # the ones before). The bare face is BEHIND all of it, so it looks out of a woolly collar.
    ps, ph, pr = POLL
    pc = H(ps, ph)
    tufts = [Point(*pc).buffer(pr * H.k, 64)] + fleece_tufts(pose["tufts"])
    fleece = unary_union(tufts).buffer(pose.get("close", 0.06)).buffer(-pose.get("close", 0.06))
    face = head.difference(fleece)
    ea, el, ew = pose.get("ear", (170.0, 2.25, 1.15))                # screen angle (deg), length, width
    ear = leaf(H(*EAR_ROOT), ea, el * H.k, ew * H.k)
    ear = ear.difference(face.buffer(-0.02))                         # in front of the wool, behind the face

    legs, hooves = {}, {}
    for name, spec in pose["legs"].items():
        g = limb(spec["joints"], spec["widths"])
        hx, hy, hw, hh, ha = spec["hoof"]
        # a neat cloven hoof: flat sole, a slightly sloped front, a rounded heel
        hoof = Polygon([(-hw * 0.5, 0.0), (-hw * 0.48, -hh * 0.75), (-hw * 0.38, -hh), (hw * 0.32, -hh),
                        (hw * 0.5, 0.0)])
        hoof = affinity.translate(affinity.rotate(hoof, ha, origin=(0, 0)), hx, hy)
        g = unary_union([g, hoof.buffer(0.02)]).buffer(0.12).buffer(-0.12)
        legs[name] = g
        hooves[name] = hoof
    tail = smooth(pose["tail"], n=10)

    near = unary_union([legs["fore_near"], legs["hind_near"]])
    far = unary_union([legs["fore_far"], legs["hind_far"]])
    sil = unary_union([fleece, face, ear, tail] + list(legs.values())).buffer(0.05).buffer(-0.05)

    # ---------------- leads ----------------
    # No lead may run alongside another or alongside the outline: two near-coincident strokes merge into a
    # wobbly, beaded lead. So the tuft arcs are kept only inside the fleece, the fleece's own edge is drawn
    # once (where it meets the face, ear, legs and tail), and every lead is trimmed off the outline.
    leads = []
    front = unary_union([face, ear])
    fl_core = fleece.buffer(-0.03)
    for i, t in enumerate(tufts):
        later = unary_union(tufts[i + 1:]) if i + 1 < len(tufts) else None
        arc = t.exterior if later is None else t.exterior.difference(later.buffer(-1e-3))
        leads.append(arc.intersection(fl_core).difference(front.buffer(0.03)))
    leads.append(fleece.exterior.difference(ear.buffer(-0.02)))          # face / legs / tail against the wool
    leads.append(ear.exterior.difference(face.buffer(-0.02)))
    leads.append(tail.exterior.difference(fleece.buffer(0.03)))
    for k in ("fore_near", "hind_near"):
        leads.append(legs[k].exterior.difference(fleece.buffer(0.03)))
    for k in ("fore_far", "hind_far"):
        leads.append(legs[k].exterior.difference(fleece.buffer(0.03)).difference(near.buffer(0.03)))
    # hoof tops: a lead across each leg where the dark hoof begins
    for k, hoof in hooves.items():
        top = hoof.exterior.intersection(legs[k].buffer(-0.01))
        if k in ("fore_far", "hind_far"):
            top = top.difference(near.buffer(0.03))
        leads.append(top)
    edge = sil.exterior.buffer(0.03)
    leads = [l.difference(edge) for l in leads]

    hoof_all = unary_union(list(hooves.values()))
    face_r = face.buffer(0.02)
    ear_r = ear.buffer(0.02)

    def role(pt):
        if face_r.contains(pt):
            return "l_face"
        if ear_r.contains(pt):
            return "l_ear"
        if hoof_all.buffer(0.02).contains(pt) and not fleece.contains(pt):
            return "l_hoof"
        if near.contains(pt) and not fleece.contains(pt):
            return "l_leg"
        if far.contains(pt) and not fleece.contains(pt):
            return "l_leg_far"
        if tail.buffer(0.02).contains(pt) and not fleece.buffer(-0.05).contains(pt):
            return "l_tail"
        return "l_wool"

    eye_c = H(*EYE)
    kind = pose.get("eye", "open")
    details = [curve(H.pts(NOSTRIL), n=6), curve(H.pts(MOUTH), n=6)]
    if kind == "closed":
        eyes = []
        details += [curve(H.pts([(1.35, 0.5 - d), (1.75, 0.3 - d), (2.15, 0.5 - d)]), n=6) for d in (0.0, 0.05, 0.1)]
    else:
        eyes = [(eye_c, 0.33 * H.k)]
        details.append(curve(H.pts(BROW), n=6))     # the brow over the eye

    return dict(H=H, head=head, face=face, ear=ear, fleece=fleece, tufts=tufts, legs=legs,
                hooves=hooves, near=near, far=far, tail=tail, sil=sil, leads=leads, eyes=eyes,
                details=details, role=role, parts=[fleece, face, ear, tail] + list(legs.values()))


def place(L, k=1.0, off=(0.0, 0.0), mirror_x=None):
    """Place a built lamb: scale by k, then shift by off; optionally mirror about the vertical line
    x = mirror_x (after placing), so she faces left. Returns a new dict; role(pt) takes points in the new frame."""
    a = [k, 0, 0, k, off[0], off[1]]
    if mirror_x is not None:
        a = [-k, 0, 0, k, 2 * mirror_x - off[0], off[1]]
    f = lambda g: affinity.affine_transform(g, a)
    fp = lambda p: (a[0] * p[0] + a[4], a[3] * p[1] + a[5])
    inv = lambda p: Point((p.x - a[4]) / a[0], (p.y - a[5]) / a[3])
    R = {}
    for key, v in L.items():
        if key in ("leads", "details", "tufts", "parts"):
            R[key] = [f(g) for g in v]
        elif key == "eyes":
            R[key] = [(fp(c), r * k) for c, r in v]
        elif key in ("legs", "hooves"):
            R[key] = {n: f(g) for n, g in v.items()}
        elif key == "role":
            R[key] = (lambda role: (lambda pt: role(inv(pt))))(v)
        elif key == "H":
            R["Hp"] = lambda s, h, H=v: fp(H(s, h))
        elif hasattr(v, "geom_type"):
            R[key] = f(v)
    R["k"] = k
    R["fp"] = fp
    R["f"] = f
    return R


# ---------------------------------------------------------------------------------------------
# painted textures for her panes (mm)
# ---------------------------------------------------------------------------------------------
def curl(c, r, turns=1.55, start=0.0, sense=1):
    """One wool curl: a spiral from its centre out to radius r."""
    th = np.linspace(0, 2 * np.pi * turns, int(40 * turns))
    rr = r * (0.18 + 0.82 * th / th[-1])
    return LineString(np.c_[c[0] + rr * np.cos(start + sense * th), c[1] + rr * np.sin(start + sense * th)])


def lamb_textures(facing=1):
    """facing = +1 (head to the right) or -1 (head to the left): the curls turn toward the tail."""

    def wool(pane, ctx):
        """One big curl per tuft: a round spiral sitting at the heart of the tuft."""
        reg = pane.buffer(-0.15)
        if reg.is_empty:
            return []
        big = max(polys(reg), key=lambda g: g.area)
        pole = polylabel(big, 0.01)
        ir = pole.distance(big.exterior)
        r = min(ir * 0.8, 0.78)
        if r < 0.25:
            return []
        c = np.array(pole.coords[0])
        g = curl(c, r, turns=1.45, start=np.radians(-100 if facing > 0 else -80), sense=facing)
        return [g.intersection(reg)]

    def leg_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.32, 90 - 20 * facing)

    def hoof(pane, ctx):
        return solid(pane.buffer(0.02))

    def ear(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.3, 0)

    blank = lambda pane, ctx: []

    return {"l_wool": wool, "l_face": blank, "l_ear": ear, "l_leg": blank, "l_leg_far": leg_far,
            "l_hoof": hoof, "l_tail": wool}


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares
    the longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role
    is in `hard` keep their exact shape: they are never grown or merged away.
    regions: [{"poly", "role"}]. Returns the same form (order no longer matters)."""
    import shapely
    items = []
    covered = None
    for r in reversed(regions):                       # topmost first: each takes what is still free
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = shapely.set_precision(vis.buffer(0), 0.002)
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
            items[bj][0] = shapely.set_precision(unary_union([items[bj][0], p.buffer(0.02)]).buffer(0), 0.002)
            del items[i]
            changed = True
            break
    return [dict({"poly": p, "role": role}, **extra) for p, role, extra in items]


def seal_slivers(sil, leads, lead_w=0.3, outline_w=0.45, min_w=0.3, scale=1.0, regrow=0.1):
    """Extra leads that fill every hairline of glass inside the silhouette: wedge tips where leads meet at
    shallow angles, and slits between leads that nearly touch. Such hairlines etch as noise, and they
    trip the builder's nested-lead fill (GEOS inverts the pane), so they are sealed with lead.
    All in design units; scale = expected mm per unit (to size the lead widths)."""
    lw, ow, mw = lead_w / scale, outline_w / scale, min_w / scale
    U = unary_union([sil.boundary.buffer(ow / 2, 8)] +
                    [g.buffer(lw / 2, 8) for l in leads for g in [l.intersection(sil)] if not g.is_empty])
    glass = sil.buffer(-1e-4).difference(U)
    fat = glass.buffer(-mw / 2, 8).buffer(mw / 2 + regrow / scale, 8)       # regrow past the corners of fat panes
    thin = glass.difference(fat)
    out = []
    for p in polys(thin):
        if p.area > 2e-3:
            out.append(LineString(p.exterior.coords))
    return out


def outline_inside(L, parts):
    """The lamb's own outline where it lies inside the coin's whole silhouette (against the staff, the book,
    the thistle...): there the builder draws no outline, so it must be a lead."""
    allsil = unary_union(parts).buffer(0.02).buffer(-0.02)
    return L["sil"].boundary.difference(allsil.boundary.buffer(0.03))


def lighten(subject, tol=0.006):
    """Thin out the vertices of a finished Subject's parts, leads and scenery (tol in design units, ~mm).
    The dense curves (Catmull-Rom, buffered arcs) otherwise give the builder's nested-lead fill so many
    near-collinear vertices that GEOS occasionally inverts a pane and floods it solid; 6 microns is
    invisible on the medallion and makes the fill reliable."""
    # the builder only ever uses the union of the parts: union them first (closing hairline seams between
    # parts that share an edge, such as the face and the wool) and simplify that, so no seam can open up
    sil = unary_union(subject.parts).buffer(0.02, 16).buffer(-0.02, 16)
    subject.parts = [sil.simplify(tol)]
    subject.leads = [l.simplify(tol) for l in subject.leads]
    if subject.scenery is not None:
        inner = subject.scenery

        def scenery(ctx, fr):
            regs = inner(ctx, fr)
            out = []
            for r in regs:
                r = dict(r)
                r["poly"] = r["poly"].simplify(tol).buffer(0)
                if "leads" in r:
                    r["leads"] = [l.simplify(tol) for l in r["leads"]]
                out.append(r)
            return out
        subject.scenery = scenery
    return subject
