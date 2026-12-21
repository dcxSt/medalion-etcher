"""Eleazar the Elephant - the shared figure for eleazar-elephant (front) and eleazar-elephant-peace (reverse).

An Asian elephant in profile, facing RIGHT in its own local frame:
  * one continuous outline for torso and head: an arched back, a sagging belly, a round rump, a dip
    behind the head and the Asian elephant's high domed skull (the highest point of the animal), a
    bulging forehead and a pointed lower lip,
  * a big ear flap behind the eye, rounded along the top and tapering to a lobe that hangs forward,
  * a long trunk with a wide root, tapering to the tip, ringed with wrinkles (posed per coin),
  * a short curved tusk, a small eye under a heavy brow, a thin tail with a tuft,
  * four column legs with round feet and toenails (standing), or folded beneath him (kneeling: the
    forearm and the haunch slant down to knees on the ground, the feet lie back with their toenails
    on the grass, the haunch rests on the hind foot).

Two poses: "greet" (front: walking, head up, trunk reaching forward with its tip curled up) and
"kneel" (reverse: knelt down, head bowed, eyes closed, trunk lowered and curled on the grass).

Local units are about mm on the medallion at scale 1. y points down. The ground is y = 0 and the back
of the rump is near x = 0. elephant(pose) returns a dict of shapely geometries in the local frame;
place() maps the whole dict with a similarity transform (scale, optional mirror, translation).
Also here: elephant_role() (which glass piece a point is in) and tidy() (scenery without slivers).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def limb(joints, widths, n=12):
    """A tapered column along a smooth centreline; widths given at each joint.
    Returns (polygon, centreline points, normals, widths)."""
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
    return Polygon(np.vstack([left, right[::-1]])).buffer(0), c, nrm, w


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


def foot(cx, w, ground=0.0, h=1.15):
    """A round elephant foot: flat sole, bulging a little wider than the leg."""
    x0, x1 = cx - w / 2, cx + w / 2
    return smooth([(x0 - 0.05, ground - 0.02), (x0 - 0.22, ground - 0.45), (x0 + 0.05, ground - h),
                   (cx, ground - h - 0.15), (x1 - 0.05, ground - h), (x1 + 0.22, ground - 0.45),
                   (x1 + 0.05, ground - 0.02), (cx, ground + 0.02)], n=10)


def nails(cx, w, ground=0.0, n=3, facing=1):
    """Toenails along the front of a standing foot: small arcs sitting on the sole."""
    out = []
    xs = [cx + facing * (w / 2 - 0.42 - i * 0.72) for i in range(n)]
    for x in xs:
        out.append(LineString(catmull([(x - 0.27, ground - 0.03), (x - 0.22, ground - 0.42), (x, ground - 0.56),
                                       (x + 0.22, ground - 0.42), (x + 0.27, ground - 0.03)], n=5)))
    return out


def rings_across(c, nrm, w, s_from, s_to, step, bow=0.18, frac=0.86):
    """Wrinkle rings painted across a tube (the trunk): short bowed strokes at regular arc-length steps."""
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    out = []
    for d in np.arange(s_from * s[-1], s_to * s[-1], step):
        i = int(np.clip(np.searchsorted(s, d), 1, len(c) - 1))
        p, nn, ww = c[i], nrm[i], w[i] * frac / 2
        tg = np.array([nn[1], -nn[0]])
        out.append(LineString(catmull([tuple(p + nn * ww), tuple(p + tg * bow * ww), tuple(p - nn * ww)], n=6)))
    return out


# ---------------------------------------------------------------------------
# poses
# ---------------------------------------------------------------------------
# legs: name -> {"j": centreline joints, "w": widths at the joints, and either "foot": (x, width) of a
# standing foot, or "sole": (x, y) of the back end of a folded foot lying on the ground}. The first joint
# is inside the body. Kneel joints are given as drawn (already lowered); the torso is lowered by "drop"
# at the chest and "drop_rear" at the rump, and the head turns by "head_tilt" about the neck pivot.
POSES = {
    # front: walking in procession, head up, trunk reaching forward with its tip curled up in greeting
    "greet": dict(
        drop=0.0, head_tilt=6.0,
        tusk=[(18.2, -6.2), (19.25, -5.45), (20.3, -5.25), (21.1, -5.55), (21.5, -6.2)],
        trunk=([(17.7, -8.9), (18.95, -7.5), (19.8, -6.0), (20.4, -4.4), (21.1, -3.2), (22.15, -2.55), (23.3, -2.8),
                (24.0, -3.7), (24.15, -4.8), (23.95, -5.6)], [3.3, 3.2, 2.7, 2.2, 1.85, 1.6, 1.42, 1.28, 1.18, 1.12]),
        trunk_head_pts=2, ring_from=0.36,
        root=[(19.75, -11.0), (19.05, -9.6), (18.5, -8.2), (18.05, -6.8), (17.8, -5.4), (17.7, -4.4)],
        legs=dict(
            fore_near=dict(j=[(14.6, -6.5), (14.75, -3.2), (14.8, -1.0), (14.8, -0.2)], w=[3.6, 2.85, 2.8, 2.8],
                           foot=(14.8, 3.05)),
            fore_far=dict(j=[(12.2, -6.0), (11.9, -3.2), (11.7, -1.0), (11.7, -0.2)], w=[3.0, 2.55, 2.5, 2.5],
                          foot=(11.7, 2.75)),
            hind_near=dict(j=[(3.7, -6.8), (4.2, -3.4), (4.2, -1.0), (4.2, -0.2)], w=[4.4, 2.95, 2.8, 2.8],
                           foot=(4.2, 3.05)),
            hind_far=dict(j=[(6.4, -6.0), (6.9, -3.2), (7.1, -1.0), (7.1, -0.2)], w=[3.0, 2.55, 2.5, 2.5],
                          foot=(7.1, 2.75)),
        ),
    ),
    # reverse: knelt down where he stood, head bowed, trunk lowered and curled on the grass
    "kneel": dict(
        drop=1.2, drop_rear=3.4, head_tilt=-11.0, trunk_head_pts=2, ring_from=0.3, eye_closed=True,
        full_leg_leads=True, ear_len=0.78, far_hidden=True, mouth=False,
        tail=[(0.75, -6.0), (0.15, -5.3), (-0.05, -4.4), (-0.05, -3.8)],
        tusk=[(18.2, -6.2), (19.3, -5.4), (20.5, -5.1), (21.7, -5.5), (22.6, -6.35), (23.05, -7.3)],
        root=[(19.75, -11.0), (19.05, -9.6), (18.5, -8.2), (18.1, -6.8), (17.95, -5.6)],
        trunk=([(17.7, -8.9), (18.95, -7.5), (20.25, -5.2), (20.55, -3.3), (20.8, -1.65), (21.35, -0.72), (22.25, -0.62),
                (22.9, -1.05), (22.95, -1.85), (22.45, -2.25)], [3.3, 3.2, 2.6, 2.1, 1.75, 1.5, 1.35, 1.25, 1.2, 1.15]),
        legs=dict(
            # forelegs folded: the forearm slants down and forward to a knee on the ground, the foot tucked back
            fore_near=dict(j=[(14.2, -5.6), (15.25, -3.4), (16.25, -1.3), (14.9, -0.98), (13.1, -0.98)],
                           w=[3.4, 2.9, 2.45, 2.05, 2.0], sole=(12.35, -1.05)),
            fore_far=dict(j=[(12.3, -4.6), (12.9, -3.6), (13.3, -2.9)], w=[2.4, 2.2, 2.0], sole=None),   # hidden
            # hind legs folded: the thigh slants down to a knee on the ground, the foot stretched back
            hind_near=dict(j=[(3.4, -6.6), (4.2, -4.7), (5.15, -2.85), (6.0, -1.3), (4.0, -1.1), (1.4, -1.2)],
                           w=[4.0, 3.9, 3.2, 2.5, 2.3, 2.45], sole=(0.65, -1.05)),
            hind_far=dict(j=[(5.9, -4.6), (6.5, -3.6), (6.9, -2.9)], w=[2.4, 2.2, 2.0], sole=None),     # hidden
        ),
    ),
}

NECK_PIVOT = (14.0, -8.5)          # the head turns about the top of the neck (standing frame)


def elephant(pose="greet"):
    P = POSES[pose]
    tilt = np.radians(P["head_tilt"])
    d_front = P["drop"]
    d_rear = P.get("drop_rear", d_front)

    def drop_at(x):
        return d_rear + (d_front - d_rear) * float(np.clip(x / 16.0, 0.0, 1.0))

    def L(pts, w=None):
        """Head points, turned by weight w of the pose's head tilt about the neck pivot, then the whole
        figure lowered by the pose's drop (kneeling)."""
        out = []
        for p in pts:
            x, y = p[:2]
            ww = p[2] if len(p) > 2 else (1.0 if w is None else w)
            a = tilt * ww
            dx, dy = x - NECK_PIVOT[0], y - NECK_PIVOT[1]
            hx = NECK_PIVOT[0] + dx * np.cos(a) + dy * np.sin(a)
            hy = NECK_PIVOT[1] - dx * np.sin(a) + dy * np.cos(a)
            dd = drop_at(NECK_PIVOT[0]) * ww + drop_at(x) * (1 - ww) if ww < 1 else drop_at(NECK_PIVOT[0])
            out.append((hx, hy + dd))
        return out

    def B(pts):
        """Body points: only lowered."""
        return [(p[0], p[1] + drop_at(p[0])) for p in pts]

    # ---------------- ONE outline: head -> throat -> chest -> belly -> rump -> back ----------------
    outline = L([
        (11.3, -10.65, 0.0), (12.35, -10.5, 0.2), (13.35, -11.25, 0.6),           # the dip behind the head
        (14.35, -12.25, 1), (15.55, -12.85, 1), (16.85, -12.75, 1),               # the high dome
        (17.85, -12.1, 1), (18.6, -11.35, 1), (19.2, -10.25, 1), (19.45, -8.9, 1),  # bulging forehead
        (19.4, -7.6, 1), (19.0, -6.3, 1), (18.6, -5.55, 1), (18.15, -5.05, 1),     # trunk root, lip
        (17.4, -5.0, 1), (16.75, -5.55, 0.8),                                       # chin, throat
        (16.0, -5.5, 0.2), (15.3, -4.95, 0),                                        # chest
        (13.0, -4.35, 0), (10.0, -3.95, 0), (7.0, -4.05, 0), (4.6, -4.6, 0),        # sagging belly
        (2.4, -5.35, 0), (0.9, -6.55, 0), (0.25, -8.05, 0), (0.55, -9.45, 0), (1.65, -10.45, 0),   # round rump
        (3.6, -11.0, 0), (6.3, -11.35, 0), (9.1, -11.2, 0),                        # arched back
    ])
    torso = smooth(outline, n=14)

    # the Asian ear: rounded along the top, tapering to a lobe that hangs forward
    ear_raw = [(16.1, -10.35), (14.6, -10.6), (13.1, -10.25), (12.15, -9.2), (12.0, -7.7),
               (12.45, -6.3), (13.3, -5.2), (14.4, -4.5), (15.0, -4.6), (15.45, -5.6),
               (15.75, -7.1), (16.05, -8.7)]
    k_ear = P.get("ear_len", 1.0)               # < 1 shortens the hanging lobe (squashes the ear toward its top)
    ear_pts = L([(x, -10.6 + (y + 10.6) * k_ear) for x, y in ear_raw])
    ear = smooth(ear_pts, n=10)

    tc, tw = P["trunk"]
    nh = P.get("trunk_head_pts", 1)          # the first points ride with the head; the rest are given as drawn
    trunk_poly, trunk_c, trunk_n, trunk_w = limb(L(tc[:nh]) + [tuple(p) for p in tc[nh:]], tw, n=10)
    trunk_poly = unary_union([trunk_poly, Point(*trunk_c[-1]).buffer(trunk_w[-1] / 2, 24)]).buffer(0)
    tusk_cl = L(P.get("tusk", [(18.0, -6.7), (19.1, -5.7), (20.3, -5.25), (21.35, -5.45), (22.0, -6.05)]))
    tusk, _, _, _ = limb(tusk_cl, list(np.interp(np.linspace(0, 1, len(tusk_cl)), [0, 0.25, 0.5, 0.75, 1.0],
                                                  [1.25, 1.12, 0.98, 0.75, 0.45])), n=8)
    tusk = unary_union([tusk, Point(*tusk_cl[-1]).buffer(0.22, 16)]).buffer(0)

    # ---------------- legs and feet ----------------
    legs, toe_lines = {}, []
    for k, spec in P["legs"].items():
        col, c, nrm, w = limb(spec["j"], spec["w"])
        g = col
        if spec.get("foot"):
            fx, fw = spec["foot"]
            g = unary_union([col, foot(fx, fw)])
            if k.endswith("near"):
                toe_lines += nails(fx, fw)
        elif spec.get("sole"):
            # a folded leg: the foot lies on its side, toes pointing back, flat on the ground; its toenails
            # sit on the ground at the back end, as on a standing foot
            sx = spec["sole"][0]
            fw = spec["w"][-1] + 0.25
            pad = smooth([(sx - 0.05, -0.02), (sx - 0.3, -0.5), (sx - 0.05, -fw + 0.1), (sx + 0.9, -fw - 0.12),
                          (sx + 2.0, -fw), (sx + 2.0, -0.02)], n=8)
            g = unary_union([col, pad])
            if k.endswith("near"):
                toe_lines += nails(sx + 1.0, 2.15, facing=-1)
        rc_leg = 0.8 if spec.get("sole") else 0.2      # a folded limb: fill the crook of the knee
        legs[k] = g.buffer(rc_leg).buffer(-rc_leg)
    near = unary_union([legs["fore_near"], legs["hind_near"]])
    far = unary_union([legs["fore_far"], legs["hind_far"]])

    tl = P.get("tail", [(0.5, -8.6), (-0.1, -7.8), (-0.3, -6.7), (-0.3, -5.9)])
    tl = B(tl) if "tail" not in P else tl
    tx, ty = tl[-1]
    tail = unary_union([limb(tl, [0.5, 0.44, 0.42, 0.42])[0],
                        smooth([(tx, ty - 0.2), (tx + 0.2, ty + 0.15), (tx + 0.17, ty + 0.75), (tx, ty + 1.0),
                                (tx - 0.17, ty + 0.75), (tx - 0.2, ty + 0.15)], n=6)]).buffer(0)

    head_body = unary_union([torso, trunk_poly]).buffer(0.35).buffer(-0.35)   # fillet at the trunk root
    body = unary_union([head_body, tail]).buffer(0)
    silhouette = unary_union([body, ear, tusk, near, far]).buffer(0.12).buffer(-0.12)
    # no pinholes: fill any little pocket of sky enclosed between ear, chest and limbs
    silhouette = unary_union([Polygon(p.exterior) for p in polys(silhouette)]).buffer(0)

    # ---------------- leads: the glass pieces ----------------
    edge = silhouette.exterior.buffer(0.06)
    inner = body.buffer(-0.05)
    # where the trunk leaves the face: a soft curve across its root
    root = LineString(catmull(L(P.get("root", [(19.9, -9.7), (19.0, -8.2), (18.55, -6.7), (18.3, -5.3), (18.15, -4.4)])), n=8))
    # the head: from the top of the skull, down behind the ear's front edge (the ear hides the cheek)
    head_line = LineString(catmull(L([(13.8, -12.6), (14.3, -11.2), (15.2, -10.45), (16.1, -10.3)]), n=8))
    head_zone = Polygon(list(head_line.coords) + L([(16.1, -4.0), (30, -4.0), (30, -16), (13.8, -16)])).buffer(0)
    leads = [ear.exterior.difference(edge), tusk.exterior.difference(edge),
             root.intersection(silhouette), head_line.intersection(silhouette)]
    for k in ("fore_near", "hind_near"):
        if P.get("full_leg_leads"):
            # folded legs: the whole limb (haunch, forearm), except where the ear or the jaw is in front of it
            jaw_zone = Polygon(L([(15.0, -4.75), (18.6, -4.55), (30, -4.55), (30, -16), (15.0, -16)])).buffer(0)
            leads.append(legs[k].exterior.difference(edge).difference(ear.buffer(0.03)).difference(jaw_zone))
            # where the bowed chin and the chest rest on the folded forelimb: the torso's own outline across it
            if k.startswith("fore"):
                leads.append(torso.exterior.intersection(legs[k].buffer(0.05)).difference(edge)
                             .difference(ear.buffer(0.03)))
        else:
            leads.append(legs[k].exterior.difference(inner).difference(edge))
    for k in ("fore_far", "hind_far"):
        if not P.get("far_hidden"):
            leads.append(body.exterior.intersection(legs[k].buffer(0.4)).difference(near).difference(edge))

    head = head_zone.intersection(body).difference(ear).difference(trunk_poly.difference(
        Polygon(list(root.coords) + L([(10, -4), (10, -16)])).buffer(0)))

    # ---------------- painted details ----------------
    details = []
    # trunk wrinkles: rings along the trunk, from below the root to near the tip
    keep_off = tusk.buffer(0.12)
    details += [g for r in rings_across(trunk_c, trunk_n, trunk_w, P.get("ring_from", 0.28), 0.9, 0.62)
                for g in flat(r.difference(keep_off)) if g.length > 0.3]
    details += toe_lines
    # the eye (open: a dot the subject draws; closed: a heavy lid line), a heavy brow, the mouth
    eye_c = L([(17.55, -8.55)])[0]
    if P.get("eye_closed"):
        # a peaceful closed eye: a heavy lid line curving down, drawn as close strokes so it etches solid
        for dh in np.arange(-0.06, 0.07, 0.04):
            details.append(LineString(catmull(L([(16.95, -8.55 + dh), (17.55, -8.3 + dh), (18.15, -8.55 + dh)]), n=8)))
    details.append(LineString(catmull(L([(16.9, -9.35), (17.5, -9.6), (18.15, -9.4)]), n=6)))
    if P.get("mouth", True):
        details.append(LineString(catmull(L([(18.0, -5.15), (17.55, -5.45), (17.1, -5.45)]), n=5)))
    # ear: one fold along its top
    details.append(LineString(catmull(L([(13.0, -9.7), (14.4, -10.0), (15.6, -9.75)]), n=6)))

    halo = (L([(16.2, -8.6)])[0], 4.7)

    return dict(
        silhouette=silhouette, torso=torso, body=body, ear=ear, trunk=trunk_poly, tusk=tusk, head=head,
        legs=legs, near=near, far=far, tail=tail,
        trunk_c=trunk_c, trunk_n=trunk_n, trunk_w=trunk_w,
        leads=leads, details=details,
        eye=(eye_c, 0.3), halo=halo, L=L, B=B,
    )


def elephant_role(E, pt):
    """Role of a glass piece of the elephant at local (placed) point pt."""
    if E["tusk"].buffer(-0.02).contains(pt):
        return "tusk"
    if E["ear"].buffer(-0.02).contains(pt):
        return "ear"
    if E["far"].contains(pt) and not E["body"].buffer(-0.1).contains(pt) and not E["near"].contains(pt):
        return "leg_far"
    if E["near"].contains(pt) and not E["body"].buffer(-0.1).contains(pt):
        return "leg"
    if E["head"].buffer(0.02).contains(pt):
        return "head"
    if E["trunk"].contains(pt):
        return "trunk"
    return "hide"


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares the
    longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role is in
    `hard` keep their exact shape. regions: [{"poly", "role", "leads"?}]. Returns the same form.
    (After the same helper in _lupo_wolf_common.py.)"""
    import shapely
    items, covered = [], None
    for r in reversed(regions):                       # topmost first: each takes what is still free
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = shapely.set_precision(vis.buffer(0), 0.002)
        covered = r["poly"] if covered is None else unary_union([covered, r["poly"]])
        for p in polys(vis):
            if p.area > 0.005:
                items.append([p, r["role"], r.get("leads", [])])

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
    return [{"poly": p, "role": role, "leads": lds} for p, role, lds in items]


def place(E, s=1.0, dx=0.0, dy=0.0, mirror=False):
    """Map the whole figure: scale s (mirror flips x), then translate."""
    sx = -s if mirror else s

    def G(g):
        return affinity.affine_transform(g, [sx, 0, 0, s, dx, dy])

    def Pt(p):
        return (sx * p[0] + dx, s * p[1] + dy)

    out = {"mirror": mirror, "s": s, "Pt": Pt, "G": G}
    for k, v in E.items():
        if k in ("leads", "details"):
            out[k] = [G(g) for g in v if not g.is_empty]
        elif k == "legs":
            out[k] = {kk: G(g) for kk, g in v.items()}
        elif k in ("eye", "halo"):
            out[k] = (Pt(v[0]), v[1] * s)
        elif k == "trunk_c":
            out[k] = np.array([Pt(p) for p in v])
        elif k in ("trunk_n", "trunk_w", "L", "B"):
            out[k] = v
        else:
            out[k] = G(v)

    def Lp(pts, w=None):
        return [Pt(p) for p in E["L"](pts, w)]

    def Bp(pts):
        return [Pt(p) for p in E["B"](pts)]
    out["Lp"], out["Bp"] = Lp, Bp
    return out
