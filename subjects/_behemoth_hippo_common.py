"""Behemoth the Hippopotamus - the shared figure for both sides of the coin.

A hippopotamus in profile, facing right in its own local frame:
  * one continuous outline: a massive barrel body (rump high and round, back long and level,
    belly slung low), a thick neck, and a huge boxy head: a broad, tall muzzle with the
    nostrils on a bump on top, the eye on its own bump high on the skull, a small round ear
    behind it, and a long mouth line that curls up at the corner (he is content),
  * four short column legs with broad round feet (three toenails show on each near foot); the tail
    is tucked out of sight (a tiny tail at this size read as a pig's).

Local units are mm at the expected scale (~1). y points down. The ground (the soles of the
feet) is y = 0; the back of the rump is x = 0; the muzzle is at x ~ 27.5.

hippo(pose) returns a dict of shapely geometries in the local frame; place() maps the whole
dict with a similarity transform (scale, optional mirror, translation).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def limb(joints, widths, n=12):
    """A tapered column along a smooth centreline; widths given at each joint."""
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


def foot(x0, x1, top, ground=0.0):
    """A hippo's foot: broad and round, flat underneath, a little wider than the leg."""
    xm = (x0 + x1) / 2
    return smooth([(x0 - 0.05, ground - 0.05), (x0 - 0.2, ground - 0.5), (x0 + 0.15, top),
                   (xm, top - 0.1), (x1 - 0.15, top), (x1 + 0.2, ground - 0.5), (x1 + 0.05, ground - 0.05),
                   (xm, ground + 0.03)], n=10)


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


# ---------------------------------------------------------------------------
# poses
# ---------------------------------------------------------------------------
# legs: name -> (centreline joints, widths at the joints, (foot x0, x1)) in the local frame
POSES = {
    # front: standing four-square in the shallows, head level, chewing
    "graze": dict(
        head_tilt=0.0,
        legs=dict(
            fore_near=([(17.4, -5.0), (17.6, -2.6), (17.7, -0.6)], [3.3, 2.7, 2.6], (16.25, 19.15)),
            fore_far=([(13.9, -4.0), (13.6, -2.2), (13.5, -0.6)], [2.5, 2.15, 2.1], (12.35, 14.65)),
            hind_near=([(4.4, -6.0), (4.8, -3.0), (4.8, -0.6)], [4.4, 2.9, 2.7], (3.3, 6.3)),
            hind_far=([(8.2, -4.0), (8.6, -2.2), (8.7, -0.6)], [2.5, 2.15, 2.1], (7.55, 9.85)),
        ),
    ),
    # reverse: walking along the bottom of the Nile, head lifted to keep his nostrils dry
    "wade": dict(
        head_tilt=9.0,
        legs=dict(
            fore_near=([(17.4, -5.0), (18.3, -2.6), (18.9, -0.6)], [3.3, 2.7, 2.6], (17.5, 20.4)),
            fore_far=([(14.2, -4.0), (13.6, -2.2), (13.1, -0.6)], [2.5, 2.15, 2.1], (11.95, 14.25)),
            hind_near=([(4.4, -6.0), (4.2, -3.0), (3.7, -0.6)], [4.4, 2.9, 2.7], (2.2, 5.2)),
            hind_far=([(7.8, -4.0), (8.6, -2.2), (9.1, -0.6)], [2.5, 2.15, 2.1], (7.95, 10.25)),
        ),
    ),
}

NECK_PIVOT = (17.2, -8.0)          # the head turns about the top of the neck


def hippo(pose="graze"):
    P = POSES[pose]
    tilt = np.radians(P["head_tilt"])

    def L(pts, w=None):
        """Head points: rotate (lift) by weight w of the pose's head tilt about the neck pivot."""
        out = []
        for p in pts:
            x, y = p[:2]
            ww = p[2] if len(p) > 2 else (1.0 if w is None else w)
            a = tilt * ww
            dx, dy = x - NECK_PIVOT[0], y - NECK_PIVOT[1]
            out.append((NECK_PIVOT[0] + dx * np.cos(a) + dy * np.sin(a),
                        NECK_PIVOT[1] - dx * np.sin(a) + dy * np.cos(a)))
        return out

    # ---------------- ONE outline: muzzle -> chin -> jowl -> chest -> belly -> rump -> back -> skull ----------------
    outline = L([
        (24.9, -11.5, 1), (25.9, -11.85, 1), (26.85, -11.7, 1), (27.6, -11.05, 1), (28.0, -9.8, 1),  # nostrils
        (28.0, -8.2, 1), (27.65, -7.0, 1), (27.15, -6.45, 1),                         # tall blunt muzzle, upper lip
        (26.75, -5.95, 1), (26.05, -4.95, 1), (24.6, -4.4, 1), (22.6, -4.25, 0.9),     # chin, deep lower jaw
        (20.7, -4.45, 0.5), (19.3, -4.25, 0.15), (18.2, -3.4, 0),                      # jowl, throat
        (16.0, -2.6, 0), (12.0, -2.2, 0), (8.0, -2.4, 0), (5.0, -3.0, 0),              # belly, slung low
        (2.6, -4.0, 0), (0.8, -5.6, 0), (0.1, -7.6, 0), (0.4, -9.6, 0), (1.6, -11.0, 0),   # the round rump
        (3.4, -11.8, 0), (6.5, -12.1, 0), (10.0, -11.95, 0), (13.2, -11.6, 0), (15.6, -11.5, 0),  # broad back
        (17.2, -11.75, 0.3), (18.6, -12.15, 0.8),                                     # thick neck
        (19.7, -12.6, 1), (20.4, -13.05, 1), (21.2, -12.95, 1), (21.75, -12.4, 1),     # the eye on its turret
        (22.6, -11.55, 1), (23.7, -11.25, 1),                                          # brow, bridge of the nose
    ])
    body = smooth(outline, n=14)
    ear = smooth(L([(18.25, -12.0), (18.2, -12.8), (18.55, -13.4), (19.15, -13.5), (19.6, -13.0),
                    (19.65, -12.2)]), n=8)

    # ---------------- legs and feet ----------------
    legs = {}
    for k, (j, wd, (fx0, fx1)) in P["legs"].items():
        col = limb(j, wd)
        legs[k] = unary_union([col, foot(fx0, fx1, -1.05)]).buffer(0.3).buffer(-0.3)
    near = unary_union([legs["fore_near"], legs["hind_near"]])
    far = unary_union([legs["fore_far"], legs["hind_far"]])

    silhouette = unary_union([body, ear, near, far]).buffer(0.25).buffer(-0.25)

    # ---------------- leads that follow the form ----------------
    def corner(leg, front):
        """Where a near leg's front (or back) edge leaves the belly: the lead that comes down the
        thigh or the shoulder ends exactly there."""
        x = body.exterior.intersection(legs[leg].exterior)
        pts = [c for g in getattr(x, "geoms", [x]) for c in g.coords]
        return np.array(max(pts, key=lambda c: c[0]) if front else min(pts, key=lambda c: c[0]))

    ph = corner("hind_near", True)          # front of the hind leg
    ps = corner("fore_near", False)         # back of the foreleg
    jowl = LineString(catmull(L([(17.9, -13.0), (18.5, -10.8), (19.3, -8.6), (20.2, -6.5), (20.9, -3.6), (21.1, -2.9)]), n=10))
    mouth = LineString(catmull(L([(28.6, -6.6), (26.6, -6.35), (24.5, -6.4), (22.7, -6.7), (21.5, -7.3),
                                  (20.75, -8.05), (19.9, -8.5), (18.9, -8.75)]), n=10))
    cheek = LineString(catmull(L([(23.6, -12.3), (23.25, -10.3), (22.65, -8.4), (21.95, -6.7), (21.75, -6.2)]), n=10))
    shoulder = LineString(np.vstack([catmull([(16.9, -12.4), (15.0, -10.2), (14.1, -7.4), (14.4, -4.6), tuple(ps)], n=10),
                                     [ps + (-0.5, 0.6)]]))
    haunch = LineString(np.vstack([catmull([(5.6, -12.6), (8.2, -10.0), (9.0, -7.0), (8.5, -4.4), tuple(ph)], n=10),
                                   [ph + (0.5, 0.6)]]))
    belly_line = LineString(catmull([(7.6, -5.6), (8.6, -5.0), (10.6, -4.45), (12.4, -4.4), (14.3, -5.0),
                                     (15.4, -5.6)], n=10))

    head_zone = Polygon(list(jowl.coords) + [(40, -2), (40, -20)]).buffer(0)
    jaw_zone = Polygon(list(mouth.coords) + [(19, -2), (40, -2), (40, -7)]).buffer(0)
    muzzle_zone = Polygon(list(cheek.coords) + [(40, -6.6), (40, -20)]).buffer(0)
    shoulder_zone = Polygon(list(shoulder.coords) + [(ps[0] - 0.5, 2), (40, 2), (40, -20), (16.9, -20)]).buffer(0)
    haunch_zone = Polygon(list(haunch.coords) + [(ph[0] + 0.5, 2), (-10, 2), (-10, -20), (5.6, -20)]).buffer(0)
    barrel = body.difference(shoulder_zone).difference(haunch_zone)
    belly_zone = Polygon(list(belly_line.coords) + [(15.4, 2), (7.6, 2)]).buffer(0)

    inner = body.buffer(-0.05)
    leads = [jowl.intersection(silhouette), mouth.intersection(head_zone), cheek.intersection(head_zone.difference(jaw_zone)),
             shoulder.intersection(silhouette), haunch.intersection(silhouette), belly_line.intersection(barrel)]
    # leg edges are drawn only where they divide glass (a near leg in front of a far one); where they are
    # the silhouette's own edge the outline already draws them
    edge = silhouette.exterior.buffer(0.06)
    for k in ("fore_near", "hind_near"):
        leads.append(legs[k].exterior.difference(inner).difference(edge))
    for k in ("fore_far", "hind_far"):
        leads.append(body.exterior.intersection(legs[k].buffer(0.5)).difference(near))    # belly over its top

    # ---------------- painted details ----------------
    eye_c = L([(20.6, -11.62)])[0]
    details = []
    # a heavy, contented, half-closed lid over the eye (several close strokes so it etches solid);
    # the pupil (an eye dot) peeps out under it
    for dh in np.arange(-0.08, 0.09, 0.04):
        details.append(LineString(catmull(L([(19.85, -11.78 + dh), (20.6, -12.02 + dh), (21.35, -11.78 + dh)]), n=8)))
    # nostril: a slit on top of the nose pad
    details.append(LineString(catmull(L([(25.75, -11.05), (26.3, -11.25), (26.85, -11.05)]), n=6)))
    # toenails along the front of each near foot (in the local frame; the water may hide them)
    nails = []
    for k in ("fore_near", "hind_near"):
        fx0, fx1 = P["legs"][k][2]
        for i in range(3):
            x = fx1 - 0.45 - i * 0.78
            nails.append(LineString(catmull([(x - 0.27, -0.02), (x - 0.22, -0.42), (x, -0.55), (x + 0.22, -0.42),
                                             (x + 0.27, -0.02)], n=5)))

    halo = (L([(20.0, -11.0)])[0], 4.6)

    return dict(
        silhouette=silhouette, body=body, ear=ear, legs=legs, near=near, far=far,
        head=head_zone.intersection(body), jaw=jaw_zone, muzzle=muzzle_zone,
        shoulder=shoulder_zone, haunch=haunch_zone, belly=belly_zone, barrel=barrel,
        leads=leads, details=details, nails=nails,
        eye=(eye_c, 0.3), halo=halo,
        mouth_front=L([(27.0, -7.0)])[0], mouth_line=mouth,
        L=L,
    )


def hippo_role(H, pt):
    """Role of a glass piece at local point pt."""
    if H["ear"].buffer(-0.02).contains(pt) and not H["body"].buffer(-0.05).contains(pt):
        return "hide_ear"
    if H["far"].contains(pt) and not H["body"].buffer(-0.1).contains(pt) and not H["near"].contains(pt):
        return "hide_far"
    if H["head"].contains(pt):
        if H["jaw"].contains(pt):
            return "hide_jaw"
        if H["muzzle"].contains(pt):
            return "hide_muzzle"
        return "hide_head"
    if H["belly"].contains(pt) and not H["shoulder"].contains(pt) and not H["haunch"].contains(pt):
        return "hide_belly"
    return "hide"


def place(H, s=1.0, dx=0.0, dy=0.0, mirror=False):
    """Map the whole figure: scale s (mirror flips x), then translate."""
    sx = -s if mirror else s

    def G(g):
        return affinity.affine_transform(g, [sx, 0, 0, s, dx, dy])

    def Pt(p):
        return (sx * p[0] + dx, s * p[1] + dy)

    out = {"mirror": mirror, "s": s, "Pt": Pt, "G": G}
    for k, v in H.items():
        if k in ("leads", "details", "nails"):
            out[k] = [G(g) for g in v]
        elif k == "legs":
            out[k] = {kk: G(g) for kk, g in v.items()}
        elif k in ("eye", "halo"):
            out[k] = (Pt(v[0]), v[1] * s)
        elif k == "mouth_front":
            out[k] = Pt(v)
        elif k == "L":
            out[k] = v
        else:
            out[k] = G(v)
    return out
