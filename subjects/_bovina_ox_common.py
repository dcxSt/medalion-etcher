"""Bovina the Ox - the shared figure for bovina-ox (front) and bovina-ox-evangelist (reverse).

One sturdy ox, drawn once, so she is the same character on both sides:
  * a broad, deep head on its own axis (so each coin can tilt it and mirror it): a flat forehead, a straight
    nose, a square muzzle of pale glass with a nostril and mouth, red glass for the rest of the head; on the
    front a round eye under a heavy lid, on the reverse the lid shut,
  * wide lyre horns drawn the old way (head in profile, horns as if seen from the front, so both spread wide),
    growing from a broad poll ridge: pale horn with dark tips; an ear out sideways from under them,
  * ONE continuous outline for head, neck and body (each pose gives the body's outline), red-pied: irregular
    red patches (heraldic red: vertical hatching) on white hide shaded on the side away from the light,
  * a heavy dewlap hanging from the throat (soft folds painted in), optional shoulder and thigh leads,
  * tapered legs with dark cloven hooves (solid lead), and a long thin tail ending in a dark tuft.

ox(pose) returns her in millimetres (facing right, or left with facing=-1 and a mirrored head frame): parts,
leads, zones for the roles, role(pt), eye, painted details. pose_scale() shrinks a pose about a point.

Also here: the wing (fringe, angel_wing, wing_textures), fan_angles, and the safeguards adapted from the other
saints' common files so this coin stands alone (tidy, seal_slivers, lighten, solid, hatch, lead_fill), plus
seal_field, which fills the free field's hairlines (where the figure nearly touches the frame) with lead.
"""
import numpy as np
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


def blade(cl, widths, n=14):
    """Tapered blade along a smooth centreline; widths interpolated along it (0 = a point)."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-0.03)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return out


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


def lead_fill(g, pitch=0.16):
    """Lines across a small shape, close enough that their leads merge: the shape etches as solid lead."""
    if g.is_empty:
        return []
    x0, y0, x1, y1 = g.bounds
    out = []
    for y in np.arange(y0 + pitch / 2, y1, pitch):
        seg = LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(g)
        if not seg.is_empty:
            out.append(seg)
    return out + [g.boundary]


class HeadFrame:
    """Points on the head: s along the head (poll -> muzzle), h above its axis (toward the forehead).
    tilt_deg: + = nose up. mirror=True draws the head facing left."""

    def __init__(self, base, tilt_deg, scale=1.0, mirror=False):
        a = np.radians(tilt_deg)
        self.base = np.asarray(base, float)
        self.u = np.array([np.cos(a), -np.sin(a)])
        self.n = np.array([-np.sin(a), -np.cos(a)])
        if mirror:
            self.u = self.u * [-1, 1]
            self.n = self.n * [-1, 1]
        self.k = scale

    def __call__(self, s, h):
        return tuple(self.base + self.k * (self.u * s + self.n * h))

    def pts(self, sh):
        return [self(s, h) for s, h in sh]


# ---------------------------------------------------------------------------------------------
# the head, in head-frame units (about mm at scale 1)
# ---------------------------------------------------------------------------------------------
HEAD_TOP = [(0.0, 0.05), (0.7, 0.4), (1.6, 0.45), (2.6, 0.32), (3.7, 0.05), (4.6, -0.2), (5.3, -0.42)]
HEAD_UNDER = [(5.85, -0.75), (6.02, -1.35), (5.92, -1.92), (5.6, -2.2), (5.5, -2.42), (4.95, -2.6), (3.95, -2.7),
              (2.85, -2.98), (1.85, -3.25)]
EYE = (2.15, -0.58)
EYE_R = 0.3
# the pale muzzle: its lead runs from the bridge of the nose round to under the chin
MUZZLE = [(4.55, 0.2), (4.3, -0.7), (4.25, -1.6), (4.5, -2.4), (4.7, -3.0)]
NOSTRIL = [(5.62, -0.88), (5.4, -1.05), (5.42, -1.35), (5.6, -1.42)]
MOUTH = [(5.86, -2.0), (5.4, -2.05), (4.95, -2.0)]
LID = [(1.72, -0.5), (1.9, -0.3), (2.15, -0.24), (2.42, -0.32), (2.6, -0.55)]     # a heavy, calm upper lid
SHUT = [(1.62, -0.62), (1.88, -0.42), (2.17, -0.36), (2.46, -0.44), (2.7, -0.66)]   # an eye shut: a heavy lid (weary)
# where the head meets the neck: from behind the poll, behind the jaw, to the throat
FACE_LINE = [(0.15, 0.6), (0.35, -0.6), (0.7, -1.6), (1.2, -2.5), (1.8, -3.25)]
# the horns: a lyre seen from the front (the old convention: head in profile, horns spread wide), in a frame on
# the poll: x toward the face, y up. Roots side by side on the poll, out sideways, curling up at the tips.
POLL = (0.75, 0.32)
HORN_NEAR = [(0.35, -0.35), (1.35, 0.1), (2.3, 0.75), (2.85, 1.75), (2.75, 2.75)]
HORN_FAR = [(-0.35, -0.35), (-1.35, 0.1), (-2.3, 0.75), (-2.85, 1.75), (-2.75, 2.75)]
HORN_W = [1.45, 1.25, 1.05, 0.82, 0.3]
# the ear, in the horn frame (x toward the face, y up): out sideways from under the horns, drooping back
EAR = dict(root=(-0.1, -1.0), tip=(-2.5, -1.75), width=1.15)


def ear_shape(HP, k, root, tip, width):
    R, T = np.asarray(HP([root])[0]), np.asarray(HP([tip])[0])
    v = T - R
    L = np.linalg.norm(v)
    v /= L
    w = np.array([-v[1], v[0]]) * width * k
    pts = [R + w * 0.4, R + v * L * 0.35 + w * 0.55, R + v * L * 0.75 + w * 0.4, R + v * L,
           R + v * L * 0.75 - w * 0.36, R + v * L * 0.35 - w * 0.5, R - w * 0.4, R - v * L * 0.2]
    return smooth([tuple(p) for p in pts], n=10)


def hoof_shape(x, y, w=1.45, h=0.9, ang=0.0, facing=1):
    """A cloven hoof standing on y: flat sole, a sloped toe in front, a rounded heel behind."""
    f = facing
    g = Polygon([(-f * w * 0.5, 0.0), (-f * w * 0.52, -h * 0.65), (-f * w * 0.4, -h), (f * w * 0.18, -h),
                 (f * w * 0.55, 0.0)])
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, y)


def ox(P):
    """Build Bovina in pose P (mm on the coin). P keys:
         head=(base_xy, tilt_deg[, scale[, mirror]])
         under=[pts]   throat -> dewlap -> brisket -> belly -> flank -> thigh (screen mm), after the head
         over=[pts]    buttock -> rump -> back -> withers -> neck top, back to the poll
         dewlap_line, shoulder_line, thigh_line, flank_line: leads (curves, clipped to the body)
         legs={name: dict(joints, widths, hoof=(x, y, ang))}  fore_near, fore_far, hind_near, hind_far
         tail=dict(cl=[pts], w=width, tuft=[pts], tuft_w=[widths])
         facing=+1 (right) or -1 (left)
    Returns a dict of shapes, leads, zones, eye and details."""
    hb = P["head"]
    H = HeadFrame(hb[0], hb[1], hb[2] if len(hb) > 2 else 1.0, hb[3] if len(hb) > 3 else False)
    f = P.get("facing", 1)
    outline = H.pts(HEAD_UNDER) + P["under"] + P["over"] + H.pts(HEAD_TOP[:-1])
    body = smooth(outline, n=14)

    # the horn frame: on the poll, turned by a share of the head's tilt
    hp = np.asarray(H(*POLL))
    ha = np.radians(P.get("horn_turn", 0.4) * hb[1]) * (1 if f > 0 else -1)
    hk = H.k * P.get("horn_scale", 1.0)

    def HP(pts):
        out = []
        for x, y in pts:
            x, y = x * hk * f, -y * hk
            out.append((hp[0] + x * np.cos(ha) + y * np.sin(ha), hp[1] - x * np.sin(ha) + y * np.cos(ha)))
        return out

    # the poll: a broad ridge on top of the head between the horns, so the horns (and the ear) grow from a wide base
    # with no chinks of background between their roots
    pr = P.get("poll", 0.85)
    if pr:
        poll = Point(*HP([(0.0, -0.35)])[0]).buffer(pr * hk, 32)
        body = unary_union([body, poll]).buffer(0.25, 16).buffer(-0.25, 16)
    # both horns grow out of the head's outline (their roots are hidden in it); the far one is a little smaller
    horn_near = blade(HP(HORN_NEAR), [w * hk for w in HORN_W], n=12).difference(body)
    fk = P.get("far_horn", 0.88)
    horn_far = blade(HP([(x * fk, y * fk) for x, y in HORN_FAR]), [w * hk * fk ** 0.5 for w in HORN_W], n=12)
    horn_far = horn_far.difference(horn_near.buffer(0.02)).difference(body)
    horn_near = max(polys(horn_near), key=lambda g: g.area)
    horn_far = max(polys(horn_far), key=lambda g: g.area)
    ear = ear_shape(HP, hk, **P.get("ear", EAR))

    legs, hooves = {}, {}
    for name, spec in P["legs"].items():
        g = limb(spec["joints"], spec["widths"])
        if spec["hoof"] == "auto":
            # a folded or lifted leg: the hoof caps the end of the leg, its sole square to the last stretch of it
            j1, j2 = np.asarray(spec["joints"][-2], float), np.asarray(spec["joints"][-1], float)
            d = (j2 - j1) / np.linalg.norm(j2 - j1)
            ha = np.degrees(np.arctan2(-d[0], d[1]))
            hx, hy = j2 + d * 0.5
            w = spec["widths"][-1] * 1.08
            hoof = affinity.translate(affinity.rotate(
                Polygon([(-w * 0.5, 0.0), (-w * 0.5, -0.75), (w * 0.5, -0.75), (w * 0.5, 0.0), (w * 0.3, 0.2),
                         (-w * 0.3, 0.2)]), ha, origin=(0, 0)), hx, hy)
        else:
            hx, hy, ha = spec["hoof"]
            hoof = hoof_shape(hx, hy, ang=ha, facing=f)
        g = unary_union([g, hoof.buffer(0.02)]).buffer(0.12).buffer(-0.12)
        legs[name] = g
        hooves[name] = hoof

    T = P["tail"]
    tail_stem = curve(T["cl"], n=10).buffer(T["w"] / 2, 8)
    tuft = blade(T["tuft"], T["tuft_w"], n=10)
    tail = unary_union([tail_stem, tuft]).buffer(0.08).buffer(-0.08)

    near = unary_union([legs["fore_near"], legs["hind_near"]])
    far = unary_union([legs["fore_far"], legs["hind_far"]])
    horns = unary_union([horn_near, horn_far])
    sil = unary_union([body, horns, ear, tail] + list(legs.values())).buffer(0.04).buffer(-0.04)
    if sil.geom_type != "Polygon":
        named = dict(body=body, horn_near=horn_near, horn_far=horn_far, ear=ear, tail=tail, **legs)
        loose = [k for k, g in named.items() if k != "body" and g.distance(body) > 0.01]
        raise ValueError(f"the ox falls apart: {loose} do not touch the body; pieces "
                         f"{[(round(g.area, 3), g.representative_point().coords[0]) for g in sil.geoms]}")
    edge = sil.exterior.buffer(0.03)

    # ---------------- leads that follow the form ----------------
    face_line = curve(H.pts(FACE_LINE), n=12)
    # it ends on the outline, in the notch where the jaw meets the dewlap (a little past it, so it is clipped there)
    fc = np.asarray(face_line.coords)
    notch = np.asarray(body.exterior.interpolate(body.exterior.project(Point(*fc[-1]))).coords[0])
    out = notch + (notch - fc[-1]) / max(np.linalg.norm(notch - fc[-1]), 1e-6) * 0.3
    face_line = LineString(np.vstack([fc, notch, out]))
    muzzle_line = curve(H.pts(MUZZLE), n=10)
    # the dewlap's lead leaves the face line at the throat (no stub where they meet)
    dewlap_line = curve([H(*FACE_LINE[-2])] + list(P["dewlap_line"]), n=12) if P.get("dewlap_line") else None
    shoulder_line = curve(P["shoulder_line"], n=12) if P.get("shoulder_line") else None
    thigh_line = curve(P["thigh_line"], n=12) if P.get("thigh_line") else None
    # her red-pied markings: red patches on the white hide (smooth blobs, clipped to the body behind the head)
    patches = [smooth(pp, n=12) for pp in P.get("patches", [])]
    leads = [face_line.intersection(body).difference(ear.buffer(-0.02)),
             muzzle_line.intersection(body),
             horn_near.boundary.difference(edge),
             horn_far.boundary.difference(edge).difference(horn_near.buffer(0.02)),
             ear.boundary.difference(edge),
             tail.boundary.difference(edge).difference(body.buffer(-0.02))]
    for ln in (shoulder_line, thigh_line, dewlap_line):
        if ln is not None:
            leads.append(ln.intersection(body))
    # the belly line carries on across the top of each leg (the legs are their own panes); the near legs'
    # own edges divide them from the far legs behind them
    for k in ("fore_near", "hind_near"):
        top = body.exterior.intersection(legs[k].buffer(0.05))
        leads += [g for g in flat(top) if g.length > 0.4]
    for k in ("fore_far", "hind_far"):
        top = body.exterior.intersection(legs[k].buffer(0.05)).difference(near.buffer(0.02))
        leads += [g for g in flat(top) if g.length > 0.4]
        leads.append(near.boundary.intersection(legs[k].buffer(-0.02)).difference(body.buffer(-0.02)))
    # hooves: a lead where the dark horn begins, and the hoof itself solid lead (too small for glass)
    for k, hoof in hooves.items():
        top = hoof.boundary.intersection(legs[k].buffer(-0.01))
        h = hoof.intersection(legs[k]).buffer(-0.02)
        if k in ("fore_far", "hind_far"):
            top = top.difference(near.buffer(0.03))
            h = h.difference(near.buffer(0.03))
        leads.append(top)
        leads += lead_fill(h)
    leads = [l for l in leads if not l.is_empty]

    # ---------------- zones for the roles ----------------
    big = 80

    def side_of(line, keep_pt):
        """The half-plane-ish region on keep_pt's side of a roughly vertical curve (ends run off far)."""
        c = list(line.coords)
        if c[0][1] > c[-1][1]:
            c = c[::-1]
        L = Polygon([(c[0][0], -big)] + c + [(c[-1][0], big), (-big, big), (-big, -big)]).buffer(0)
        R = Polygon([(c[0][0], -big)] + c + [(c[-1][0], big), (big, big), (big, -big)]).buffer(0)
        return L if L.contains(Point(*keep_pt)) else R

    eye_c = H(*EYE)
    # the head itself: in front of the face line and above the jaw (the dewlap hangs below it)
    head_poly = Polygon(list(face_line.coords) + H.pts(HEAD_UNDER[::-1]) + H.pts(HEAD_TOP[::-1])).buffer(0)
    head_poly = head_poly.buffer(0.3).intersection(side_of(face_line, H(4.0, -1.0)))
    head_z = head_poly.intersection(body)
    muzzle_z = side_of(muzzle_line, H(5.5, -1.5)).intersection(head_z)
    if shoulder_line is not None:
        fore_z = side_of(shoulder_line, tuple(np.asarray(P["shoulder_line"][0]) + [f * 3.0, 0.0])).difference(head_z)
    else:
        fore_z = Polygon()
    if thigh_line is not None:
        rear_z = side_of(thigh_line, tuple(np.asarray(P["thigh_line"][0]) + [-f * 3.0, 0.0]))
    else:
        rear_z = Polygon()
    patch_z = unary_union(patches).intersection(body).difference(head_z) if patches else Polygon()
    if patches:
        leads.append(patch_z.boundary.intersection(body.buffer(-0.03)))
    if dewlap_line is not None:
        dew_pts = list(dewlap_line.coords)
        dewlap_z = Polygon(dew_pts + [tuple(np.asarray(dew_pts[-1]) + [f * 6, 4]), tuple(np.asarray(dew_pts[0]) + [f * 6, 0])]
                           ).buffer(0).intersection(body).difference(head_z)
    else:
        dewlap_z = Polygon()
    hoof_all = unary_union(list(hooves.values()))
    body_in = body.buffer(-0.1)

    def role(pt):
        if hoof_all.buffer(0.02).contains(pt) and not body.contains(pt):
            return "ox_hoof"
        if horn_near.buffer(0.02).contains(pt) or (horn_far.buffer(0.02).contains(pt) and not body.contains(pt)):
            return "ox_horn"
        if ear.buffer(0.02).contains(pt):
            return "ox_ear"
        if tail.buffer(0.02).contains(pt) and not body_in.contains(pt):
            return "ox_tuft"
        if far.contains(pt) and not body_in.contains(pt) and not near.contains(pt):
            return "ox_leg_far"
        if near.contains(pt) and not body_in.contains(pt):
            return "ox_leg"
        if muzzle_z.contains(pt):
            return "ox_muzzle"
        if head_z.contains(pt):
            return "ox_face"
        if patch_z.buffer(0.02).contains(pt):
            return "ox_patch"
        if dewlap_z.contains(pt):
            return "ox_dewlap"
        if fore_z.contains(pt):
            return "ox_neck"
        if rear_z.contains(pt):
            return "ox_haunch"
        return "ox_barrel"

    details = [curve(H.pts(NOSTRIL), n=6), curve(H.pts(MOUTH), n=6)]
    return dict(H=H, HP=HP, body=body, sil=sil, horn_near=horn_near, horn_far=horn_far, horns=horns, ear=ear,
                legs=legs, hooves=hooves, near=near, far=far, tail=tail, tuft=tuft, leads=leads, role=role,
                head_z=head_z, muzzle_z=muzzle_z, dewlap_z=dewlap_z, fore_z=fore_z, rear_z=rear_z, patch_z=patch_z,
                eye=(eye_c, EYE_R * H.k), details=details, brow=curve(H.pts(LID), n=6), shut=curve(H.pts(SHUT), n=8),
                parts=[body, horns, ear, tail] + list(legs.values()))


# ---------------------------------------------------------------------------------------------
# her painted glass (mm)
# ---------------------------------------------------------------------------------------------
def ox_textures(O, facing=1, light=(-0.6, -0.8)):
    """Textures for her panes (mm). She is red-pied: white hide with red patches (heraldic red: vertical lines),
    a red head with a pale muzzle, the eye left clear in a little ring so it reads on the red. The white hide
    gets a few shading strokes on the side away from the light (upper left); the dewlap hangs in soft folds;
    the far legs are in shadow; the tuft is dark."""
    L = np.asarray(light, float)
    L = L / np.linalg.norm(L)
    shade_ang = -35 if facing > 0 else 35

    def shade(pane, ctx, depth=0.8, pitch=0.3):
        away = pane.difference(affinity.translate(pane, L[0] * depth, L[1] * depth))
        return hatch(away.buffer(-0.1), pitch, shade_ang)

    def eye_clear(ctx):
        c, r = O["eye"]
        return Point(*ctx.Tp([c])[0]).buffer(r * ctx.k + 0.42, 24)

    def red(pane, ctx, pitch=0.42):
        return hatch(pane.buffer(-0.1).difference(eye_clear(ctx)), pitch, 90)

    def hide(pane, ctx):
        return shade(pane, ctx, 0.55, 0.34)

    def muzzle(pane, ctx):
        return []

    def dewlap(pane, ctx):
        """Loose skin: two soft folds following the hanging front edge of the dewlap (open curves, not rings)."""
        reg = pane.buffer(-0.18)
        body = ctx.T(O["body"])
        out = []
        for d in (0.5, 0.95):
            ln = body.buffer(-d).exterior.intersection(reg)
            out += [l for l in flat(ln) if l.length > 0.6]
        return out

    def leg(pane, ctx):
        return shade(pane, ctx, 0.6)

    def leg_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.32, 75 if facing > 0 else 105)

    def ear(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.3, 90)

    def tuft(pane, ctx):
        return hatch(pane.buffer(-0.06), 0.26, 80) + hatch(pane.buffer(-0.06), 0.26, -10)

    return {"ox_face": red, "ox_patch": red, "ox_muzzle": muzzle, "ox_dewlap": dewlap, "ox_neck": hide,
            "ox_barrel": hide, "ox_haunch": hide, "ox_leg": leg, "ox_leg_far": leg_far,
            "ox_horn": lambda pane, ctx: [], "ox_ear": ear, "ox_tuft": tuft, "ox_hoof": lambda pane, ctx: []}


# ---------------------------------------------------------------------------------------------
# scenery helpers (copied from _agnes_lamb_common.py so this coin stands alone)
# ---------------------------------------------------------------------------------------------
def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=(), grow=0.0):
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
        vis = shapely.set_precision(shapely.set_precision(vis.buffer(0), 0.002), 0)
        covered = r["poly"] if covered is None else unary_union([covered, r["poly"]])
        for p in polys(vis):
            if p.area > 1e-5:              # (even crumbs: they are merged into a neighbour below, not dropped)
                items.append([p, r["role"], {k: v for k, v in r.items() if k in ("leads", "lead_mm")}])

    def small(p):
        return p.area < min_area or p.buffer(-min_w / 2).is_empty

    changed = True
    while changed:
        changed = False
        for i, (p, role, _) in enumerate(items):
            if not small(p) or (role in hard and p.area > 0.25):     # (a hard role's crumbs still go)
                continue
            best, bj = 0.0, None
            for allow_hard in (False, True):         # a crumb with only hard neighbours joins one of those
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
            merged = unary_union([items[bj][0], p.buffer(0.02)]).buffer(0)
            items[bj][0] = shapely.set_precision(shapely.set_precision(merged, 0.002), 0)
            del items[i]
            changed = True
            break
    # grown by a hair: so no edge lies exactly on the builder's own outline of the free field (it clips them there
    # itself), and neighbours overlap a little instead of sharing near-coincident edges (GEOS noding errors)
    return [dict({"poly": p.buffer(grow, 4) if grow else p, "role": role}, **extra) for p, role, extra in items]


def seal_slivers(sil, leads, lead_w=0.3, outline_w=0.45, min_w=0.3, scale=1.0, regrow=0.1, min_area=2e-3):
    """Extra leads that fill every hairline of glass inside the silhouette: wedge tips where leads meet at
    shallow angles, and slits between leads that nearly touch (they etch as noise)."""
    lw, ow, mw = lead_w / scale, outline_w / scale, min_w / scale
    U = unary_union([sil.boundary.buffer(ow / 2, 8)] +
                    [g.buffer(lw / 2, 8) for l in leads for g in [l.intersection(sil)] if not g.is_empty])
    glass = sil.buffer(-1e-4).difference(U)
    fat = glass.buffer(-mw / 2, 8).buffer(mw / 2 + regrow / scale, 8)
    thin = glass.difference(fat)
    return [LineString(p.exterior.coords) for p in polys(thin) if p.area > min_area]


def lighten(subject, tol=0.006, scenery=True):
    """Thin out the vertices of a finished Subject's parts, leads and scenery (tol ~mm): dense curves otherwise
    give the builder's nested-lead fill so many near-collinear vertices that GEOS can flood a pane solid."""
    sil = unary_union(subject.parts).buffer(0.02, 16).buffer(-0.02, 16)
    subject.parts = [sil.simplify(tol)]
    subject.leads = [l.simplify(tol) for l in subject.leads]
    if subject.scenery is not None and scenery:
        inner = subject.scenery

        def scenery(ctx, fr):
            out = []
            for r in inner(ctx, fr):
                r = dict(r)
                r["poly"] = r["poly"].simplify(tol).buffer(0)
                if "leads" in r:
                    r["leads"] = [l.simplify(tol) for l in r["leads"]]
                out.append(r)
            return out
        subject.scenery = scenery
    return subject


# ---------------------------------------------------------------------------------------------
# wings and fans (adapted from _sergius_dodo_common.py / _jacob_kangaroo_common.py, so this coin stands alone)
# ---------------------------------------------------------------------------------------------
def fringe(valleys, depth, n=12, sweep=0.0):
    """A line through `valleys` with a rounded tongue bulging `depth` to the right of the direction of travel
    (on the page, y down) between each pair: sharp valleys, round tips - a row of feather ends. sweep leans
    each tongue's crest back toward the pair's first valley."""
    pts = []
    for (x0, y0), (x1, y1) in zip(valleys[:-1], valleys[1:]):
        a, b = np.array([x0, y0]), np.array([x1, y1])
        d = b - a
        out = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        t = np.linspace(0, 1, n)
        tt = t - sweep * np.sin(np.pi * t)
        seg = a + np.outer(tt, d) + np.outer(np.sin(np.pi * t) ** 0.6, out * depth)
        pts += [tuple(p) for p in (seg if not pts else seg[1:])]
    return pts


def angel_wing(le, valleys, root, cov, depth=1.0, cov_depth=0.5, sweep=0.25, rake=1.3, skip=1):
    """A great wing, raised: a leading edge `le` (shoulder -> tip), then the trailing edge - flight feathers
    whose rounded ends bulge out between the `valleys` (tip -> shoulder) - then back along `root`. The coverts
    are a patch along the leading edge ending in a row of small rounded feathers between the `cov` valleys.
    The flight feathers are parted by leads from the valleys up to the coverts, raked toward the tip
    (none from the first `skip` valleys). Returns dict(wing, coverts, partings, cov_edge)."""
    lec = [tuple(p) for p in catmull(le, n=14)]
    L = LineString(lec)
    te = fringe(valleys, depth, sweep=sweep)
    wing = Polygon(lec + te + [tuple(p) for p in root]).buffer(0).buffer(0.12).buffer(-0.12)
    ce = fringe(cov, cov_depth, n=10, sweep=0.2)
    coverts = Polygon(lec + ce).buffer(0).intersection(wing)
    coverts = max(polys(coverts), key=lambda g: g.area)
    partings = []
    ext = wing.exterior
    for v in valleys[skip:-1]:
        v = np.asarray(v, float)
        v = np.array(ext.interpolate(ext.project(Point(*v))).coords[0])
        q = np.array(L.interpolate(max(L.project(Point(*v)) + rake, 0.0)).coords[0])
        mid = (v + q) / 2
        d = q - v
        bow = np.array([d[1], -d[0]]) / np.linalg.norm(d) * 0.25
        ln = LineString(catmull([tuple(v - d / np.linalg.norm(d) * 0.12), tuple(mid + bow), tuple(q)], n=8))
        partings.append(ln.difference(coverts.buffer(-0.05)))
    return dict(wing=wing, coverts=coverts, partings=partings, cov_edge=LineString(ce))


def fan_angles(region, apex, a_start, a_end, w_min=9.0, w_max=16.0, step=1.0):
    """Angles (deg) of the edges of a fan of wedges from `apex` covering `region` from a_start to a_end, chosen
    so no piece the wedges cut out of the region is thin: each piece thinner than GOOD costs (GOOD - thinness)^2
    (thinness = 2 * area / perimeter), thin tails and necks cost too, and the cheapest path wins."""
    GOOD = 0.9
    from shapely.prepared import prep
    region = region.buffer(0).simplify(0.01)
    pr = prep(region)
    grid = list(np.arange(a_start, a_end + 1e-6, step))
    if grid[-1] < a_end - 1e-6:
        grid.append(a_end)

    def wedge(a0, a1):
        pts = [tuple(apex)] + [tuple(apex + 60 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                               for a in np.linspace(a0, a1, 6)]
        return Polygon(pts)

    cache = {}

    def score(i, j):
        if (i, j) not in cache:
            w = wedge(grid[i], grid[j])
            cost = 0.0
            if pr.intersects(w):
                for p in polys(region.intersection(w)):
                    cost += max(0.0, GOOD - 2 * p.area / max(p.length, 1e-9)) ** 2
                    cost += 1.5 * max(0.0, p.area - p.buffer(-0.4).buffer(0.4).area)
            cache[(i, j)] = cost
        return cache[(i, j)]

    best = {0: (0.0, None)}
    for j in range(1, len(grid)):
        cands = []
        for i in list(best):
            w = grid[j] - grid[i]
            if w_min - 1e-6 <= w <= w_max + 1e-6 or (j == len(grid) - 1 and w <= w_max + 1e-6):
                cands.append((best[i][0] + score(i, j) + 1e-4 * abs(w - (w_min + w_max) / 2), i))
        if cands:
            best[j] = min(cands)
    j, path = len(grid) - 1, []
    while j is not None:
        path.append(grid[j])
        j = best[j][1]
    return path[::-1]


def pose_scale(P, f, origin):
    """A copy of pose P scaled by f about origin (mm): every point, width and the head's scale."""
    o = np.asarray(origin, float)
    tp = lambda p: tuple(o + (np.asarray(p, float) - o) * f)
    Q = dict(P)
    hb = list(P["head"])
    hb[0] = tp(hb[0])
    if len(hb) > 2:
        hb[2] = hb[2] * f
    else:
        hb.append(f)
    Q["head"] = tuple(hb)
    for k in ("under", "over", "dewlap_line", "shoulder_line", "thigh_line"):
        if P.get(k):
            Q[k] = [tp(p) for p in P[k]]
    if P.get("patches"):
        Q["patches"] = [[tp(p) for p in pp] for pp in P["patches"]]
    Q["legs"] = {}
    for n, spec in P["legs"].items():
        hx, hy, ha = spec["hoof"]
        Q["legs"][n] = dict(joints=[tp(p) for p in spec["joints"]], widths=[w * f for w in spec["widths"]],
                            hoof=tp((hx, hy)) + (ha,))
    T = P["tail"]
    Q["tail"] = dict(cl=[tp(p) for p in T["cl"]], w=T["w"], tuft=[tp(p) for p in T["tuft"]],
                     tuft_w=[w * f for w in T["tuft_w"]])
    return Q


def seal_field(avail, r=0.42):
    """The free field's hairlines: where the figure comes within ~2r of the frame (or of itself) - at a contact
    with the ring or the collar, in a sharp notch - the glass left between the leads would be a speck. Returns a
    scenery region that fills those places with solid lead (put it last, on top)."""
    import shapely
    a = shapely.set_precision(avail.buffer(0), 0.001)
    fat = a.buffer(-r, 8).buffer(r + 0.02, 8)
    thin = a.difference(fat).buffer(0)
    thin = unary_union([p for p in polys(thin) if p.area > 0.002]) if not thin.is_empty else thin
    if thin.is_empty:
        return []
    return [{"poly": thin.buffer(0.03, 4), "role": "seal", "leads": lead_fill(thin.buffer(0.01, 4), 0.1)}]


def wing_textures(cov_edge_mm):
    """Textures for an angel's wing (mm): gold coverts (dots, without lone dots in narrow necks) and white flight
    feathers with a quill down the middle of each, from the coverts to near its rounded tip. cov_edge_mm(ctx)
    gives the coverts' scalloped edge in mm (the feathers' roots lie along it)."""
    from medallion_lib import tex_dots

    def coverts(pane, ctx):
        dots = tex_dots(pane, 0.55, 0.08)
        cs = [np.array(d.centroid.coords[0]) for d in dots]
        return [d for d, c in zip(dots, cs) if sum(np.hypot(*(c - o)) < 0.8 for o in cs) >= 3]

    def feather(pane, ctx):
        edge = cov_edge_mm(ctx)
        ring = np.asarray(pane.exterior.coords)
        d = np.array([edge.distance(Point(*q)) for q in ring])
        tip = ring[np.argmax(d)]
        root_pts = ring[d < d.min() + 0.25]
        root = root_pts.mean(axis=0) if len(root_pts) else ring[np.argmin(d)]
        v = tip - root
        L = np.linalg.norm(v)
        if L < 1.2:
            return []
        v /= L
        a, b = root + v * 0.35, tip - v * 0.55
        mid = (a + b) / 2 + np.array([-v[1], v[0]]) * 0.12
        return flat(LineString(catmull([tuple(a), tuple(mid), tuple(b)], n=8)).intersection(pane.buffer(-0.2)))

    return {"coverts": coverts, "feather": feather}
