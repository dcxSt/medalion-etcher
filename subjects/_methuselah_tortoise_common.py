"""Methuselah the Tortoise - the shared figure for both sides of the coin.

A giant tortoise in profile, facing right in its own local frame:
  * a high domed carapace whose scutes are the leaded panes ("stained glass on legs"):
    three hexagonal vertebrals along the crest, four costals on the flank, a band of
    marginals round the rim. Each scute carries concentric growth rings: he is very old.
  * a long wrinkled neck and a small blunt head with a hooded, wise old eye,
  * four elephant-like legs (column, broad flat pad, blunt nails); the tail is tucked away.

Local units are mm at the expected scale (~1). y points down. The bottom of the shell's
rim is y = 0, the ground (soles of the feet) is y = GROUND, the shell's middle is x = 0.

tortoise(pose) returns a dict of shapely geometries in the local frame; place() maps the
whole dict with a similarity transform (scale, optional mirror, translation).
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat

GROUND = 4.6

# the carapace outline, front (+x) -> crest -> rear -> rim
SHELL_PTS = [(7.75, -0.45), (8.35, -2.2), (8.15, -4.3), (7.1, -6.3), (5.3, -7.95), (2.75, -9.05),
             (0.0, -9.4), (-2.85, -9.1), (-5.45, -7.95), (-7.35, -5.95), (-8.45, -3.45), (-8.85, -1.15),
             (-8.55, 0.15), (-6.2, 0.5), (-2.0, 0.62), (2.0, 0.58), (5.5, 0.32)]

COSTAL_X = [4.45, 0.0, -4.45]          # costal seams (they meet the vertebrals' lower vertices)
VERT_X = [2.25, -2.25]                 # vertebral seams (they meet the costals' peaks)
VDEP = (2.75, 4.25)                    # vertebral row depth below the crest: at its seams, at its lower vertices
MARG_LOW = [6.35, 2.25, -2.25, -6.4]   # marginal seams under the costals' lower points
MARG_H = (1.65, 1.1)                  # marginal band height: at the costal seams, under the costals' points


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


def pad(x0, x1, top, ground=GROUND):
    """An elephant's foot: flat sole, rounded heel and toe, a little wider than the leg."""
    xm = (x0 + x1) / 2
    return smooth([(x0, ground - 0.05), (x0 - 0.1, ground - 0.55), (x0 + 0.25, top),
                   (xm, top - 0.15), (x1 - 0.25, top), (x1 + 0.15, ground - 0.55), (x1, ground - 0.05),
                   (xm, ground + 0.02)], n=10)


def shell_top_y(shell, x):
    seg = LineString([(x, -30), (x, 30)]).intersection(shell)
    return min(c[1] for g in flat(seg) for c in g.coords)


def shell_bottom_y(shell, x):
    seg = LineString([(x, -30), (x, 30)]).intersection(shell)
    return max(c[1] for g in flat(seg) for c in g.coords)


# ---------------------------------------------------------------------------
# poses: neck spine, head axis, legs
# ---------------------------------------------------------------------------
POSES = {
    # front: walking on the new land, neck stretched up, head tilted back to watch the sky
    "gaze": dict(
        spine=[(6.4, -2.6), (8.9, -3.8), (10.55, -5.6), (11.1, -7.6)],
        neck_w=[3.8, 3.0, 2.3, 2.05],
        head_ang=40.0,
        legs=dict(
            front_near=([(5.9, -0.9), (7.2, 1.2), (7.6, 2.9), (7.7, 3.8)], [3.2, 2.8, 2.45, 2.5], (6.25, 9.3)),
            front_far=([(3.3, -0.6), (3.0, 1.5), (2.7, 3.0), (2.6, 3.8)], [2.6, 2.3, 2.05, 2.1], (1.45, 3.85)),
            hind_near=([(-5.4, -0.9), (-5.8, 1.5), (-6.0, 3.0), (-6.05, 3.8)], [3.5, 3.15, 2.95, 3.0], (-7.8, -4.35)),
            hind_far=([(-2.5, -0.6), (-2.2, 1.6), (-1.95, 3.0), (-1.9, 3.8)], [2.6, 2.35, 2.15, 2.2], (-3.15, -0.65)),
        ),
        eye="open",
    ),
    # reverse: arrived at last, neck stretched forward, head lowered to drink, eyes shut in contentment
    "drink": dict(
        spine=[(6.4, -2.6), (8.5, -3.25), (10.15, -2.95), (11.15, -2.05)],
        neck_w=[3.8, 3.0, 2.35, 2.1],
        head_ang=-30.0,
        legs=dict(
            front_near=([(5.9, -0.9), (7.0, 1.2), (7.3, 2.9), (7.35, 3.8)], [3.2, 2.8, 2.45, 2.5], (5.9, 8.95)),
            front_far=([(3.3, -0.6), (3.2, 1.5), (3.1, 3.0), (3.05, 3.8)], [2.6, 2.3, 2.05, 2.1], (1.9, 4.3)),
            hind_near=([(-5.4, -0.9), (-5.6, 1.5), (-5.6, 3.0), (-5.6, 3.8)], [3.5, 3.15, 2.95, 3.0], (-7.35, -3.9)),
            hind_far=([(-2.5, -0.6), (-2.6, 1.6), (-2.7, 3.0), (-2.75, 3.8)], [2.6, 2.35, 2.15, 2.2], (-4.0, -1.5)),
        ),
        eye="closed",
        halo_at=(2.35, 0.25),
        halo_r=3.35,
    ),
}


def tortoise(pose="gaze"):
    P = POSES[pose]
    shell = smooth(SHELL_PTS, n=18)

    # ---------------- neck + head: ONE outline ----------------
    sp = catmull(P["spine"], n=10)
    seg = np.diff(sp, axis=0)
    tng = np.vstack([seg, seg[-1:]]); tng /= np.linalg.norm(tng, axis=1)[:, None]
    nrm = np.c_[tng[:, 1], -tng[:, 0]]                    # "up" side of the neck (the nape)
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]; s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(P["neck_w"])), P["neck_w"]) / 2
    a = np.radians(P["head_ang"])
    u = np.array([np.cos(a), -np.sin(a)])                 # head axis, back of skull -> snout
    n = np.array([u[1], -u[0]])                           # top of the head
    H0 = sp[-1] + tng[-1] * 0.2

    def Hp(s_, h_):
        return tuple(H0 + u * s_ + n * h_)

    head_top = [Hp(0.0, 1.3), Hp(0.7, 1.68), Hp(1.6, 1.84), Hp(2.6, 1.74), Hp(3.4, 1.4),
                Hp(3.95, 0.9), Hp(4.22, 0.32)]
    head_bot = [Hp(4.24, -0.18), Hp(4.06, -0.62), Hp(3.7, -0.86), Hp(2.9, -1.22), Hp(1.9, -1.46),
                Hp(1.0, -1.5), Hp(0.2, -1.32)]
    nape = [tuple(sp[i] + nrm[i] * w[i]) for i in range(0, len(sp) - 4, 4)]
    throat = [tuple(sp[i] - nrm[i] * w[i]) for i in range(len(sp) - 5, -1, -4)]
    neck_head = smooth(nape + head_top + head_bot + throat, n=10)
    cut = [Hp(0.45, 2.5), Hp(0.05, 0.6), Hp(0.15, -0.7), Hp(0.6, -2.0)]   # back of the skull and jaw
    head_cut = LineString(catmull(cut, n=10))
    head_zone = Polygon(list(head_cut.coords) + [Hp(9, -3), Hp(9, 3)]).buffer(0)

    # ---------------- legs ----------------
    legs = {}
    for k, (j, wd, (fx0, fx1)) in P["legs"].items():
        col = limb(j, wd)
        top = j[-1][1] - 0.25
        legs[k] = unary_union([col, pad(fx0, fx1, top)]).buffer(0.3).buffer(-0.3)
    near = unary_union([legs["front_near"], legs["hind_near"]])
    far = unary_union([legs["front_far"], legs["hind_far"]])

    tail = Point(-6.0, -1.0).buffer(0.5)            # (tucked under the shell: not visible)

    skin = unary_union([neck_head, tail] + list(legs.values())).buffer(0)
    parts = [shell, skin]

    # ---------------- the scutes: a honeycomb ----------------
    # vertebrals (crest) point down into the costal seams; costals are hexagons pointing up into
    # the vertebral seams and down into the marginal band; marginals are a band of small plates.
    def zz(x, d):
        return (x, shell_top_y(shell, x) + d)
    zig = [(8.75, -6.75), zz(COSTAL_X[0], VDEP[1]), zz(VERT_X[0], VDEP[0]), zz(COSTAL_X[1], VDEP[1] + 0.1),
           zz(VERT_X[0] * -1, VDEP[0]), zz(COSTAL_X[2], VDEP[1]), (-8.75, -6.5)]
    zig_line = LineString(zig)
    marg = [(9.0, -3.7), (7.35, -1.75)]
    # marginal band top: high at the costal seams, low under each costal's middle
    mx = [MARG_LOW[0], COSTAL_X[0], MARG_LOW[1], COSTAL_X[1], MARG_LOW[2], COSTAL_X[2], MARG_LOW[3]]
    for i, x in enumerate(mx):
        yb = shell_bottom_y(shell, x)
        marg.append((x, yb - (MARG_H[0] if i % 2 else MARG_H[1])))
    marg += [(-7.55, -1.7), (-9.4, -3.5)]
    marg_line = LineString(marg)
    shell_leads = [marg_line, zig_line]
    # costal seams: from the rim straight up through the band to the vertebrals' lower vertices
    for i, x in enumerate(COSTAL_X):
        top = zig[1 + 2 * i]
        yb = shell_bottom_y(shell, x)
        shell_leads.append(LineString([(x, yb + 1.0), (x, marg[3 + 2 * i][1]), top]))
    # vertebral seams: from the costals' peaks up through the crest
    for i in range(2):
        top = zig[2 + 2 * i]
        shell_leads.append(LineString([top, (top[0] * 1.18, top[1] - 4.0)]))
    # the other marginal seams: from the rim up to the band's low points (ending on it)
    for i, x in enumerate(MARG_LOW):
        q = marg[2 + 2 * i]
        yb = shell_bottom_y(shell, x)
        shell_leads.append(LineString([(x, yb + 1.0), q]))
    shell_leads = [l.intersection(shell) for l in shell_leads]

    above_zig = Polygon(zig + [(-12, -20), (12, -20)]).buffer(0)
    below_marg = Polygon(marg + [(-12, 4), (12, 4)]).buffer(0)

    # ---------------- leads on the skin ----------------
    skin_leads = [shell.exterior.intersection(skin.buffer(0.02)),          # where the shell lies over the skin
                  head_cut.intersection(neck_head)]
    for k in ("front_near", "hind_near"):
        skin_leads.append(legs[k].exterior.difference(shell.buffer(-0.02)))
    for k in ("front_far", "hind_far"):
        skin_leads.append(legs[k].exterior.difference(shell.buffer(-0.02)).difference(near))
    skin_leads.append(tail.exterior.difference(shell.buffer(-0.02)).difference(near))

    # ---------------- painted details ----------------
    eye_c = Hp(2.45, 0.62)
    details = [
        LineString(catmull([Hp(2.0, 0.12), Hp(2.5, 0.04), Hp(2.95, 0.14)], n=6)),      # bag under the eye
        LineString(catmull([Hp(3.82, -0.5), Hp(3.2, -0.6), Hp(2.5, -0.58), Hp(2.05, -0.42)], n=8)),  # mouth
    ]
    if P.get("eye", "open") == "open":
        details.append(LineString(catmull([Hp(1.8, 0.78), Hp(2.45, 1.02), Hp(3.1, 0.8)], n=6)))   # hooded lid
    else:
        # shut in contentment: a bold arc (several close strokes so it etches solid) with the lid above
        for dh in np.arange(-0.07, 0.08, 0.045):
            details.append(LineString(catmull([Hp(2.0, 0.7 + dh), Hp(2.45, 0.5 + dh), Hp(2.9, 0.7 + dh)], n=8)))
        details.append(LineString(catmull([Hp(1.85, 0.95), Hp(2.45, 1.12), Hp(3.05, 0.95)], n=6)))
    for (fx0, fx1), up in ((P["legs"]["front_near"][2], 1), (P["legs"]["hind_near"][2], 1)):
        for i in range(3):                                 # blunt nails along the front of each pad
            x = fx1 - 0.35 - i * 0.62
            details.append(LineString(catmull([(x - 0.24, GROUND - 0.02), (x - 0.2, GROUND - 0.38),
                                               (x, GROUND - 0.5), (x + 0.2, GROUND - 0.38),
                                               (x + 0.24, GROUND - 0.02)], n=5)))
    eyes = ([(eye_c, 0.34)] if P.get("eye", "open") == "open" else []) + [(Hp(3.8, 0.45), 0.1)]
    halo = (Hp(*P.get("halo_at", (2.1, 0.15))), P.get("halo_r", 3.3))

    return dict(
        parts=parts, shell=shell, skin=skin, neck_head=neck_head, head=head_zone.intersection(neck_head),
        legs=legs, near=near, far=far, tail=tail,
        above_zig=above_zig, below_marg=below_marg,
        leads=shell_leads + skin_leads, details=details, eyes=eyes, halo=halo,
        spine=LineString(sp), head_frame=(H0, u, n),
        avoid=[LineString(P["spine"])],
    )


def tortoise_role(T, pt):
    """Role of a glass piece at local point pt."""
    if T["shell"].buffer(0.02).contains(pt):
        if T["below_marg"].contains(pt):
            return "scute_m"
        if T["above_zig"].contains(pt):
            return "scute_v"
        return "scute_c"
    if T["head"].contains(pt):
        return "head"
    if T["near"].contains(pt):
        return "leg"
    if T["far"].contains(pt):
        return "leg_far"
    if T["tail"].contains(pt) and not T["neck_head"].contains(pt):
        return "head"
    return "neck"


def place(T, s=1.0, dx=0.0, dy=0.0, mirror=False):
    """Map the whole figure: scale s (mirror flips x), then translate."""
    sx = -s if mirror else s

    def G(g):
        return affinity.affine_transform(g, [sx, 0, 0, s, dx, dy])

    def Pt(p):
        return (sx * p[0] + dx, s * p[1] + dy)

    out = {"mirror": mirror}
    for k, v in T.items():
        if k in ("leads", "details", "parts", "avoid"):
            out[k] = [G(g) for g in v]
        elif k == "legs":
            out[k] = {kk: G(g) for kk, g in v.items()}
        elif k == "eyes":
            out[k] = [(Pt(c), r * s) for c, r in v]
        elif k == "halo":
            out[k] = (Pt(v[0]), v[1] * s)
        elif k == "head_frame":
            H0, u, n = v
            out[k] = (np.array(Pt(H0)), np.array([u[0] * (-1 if mirror else 1), u[1]]),
                      np.array([n[0] * (-1 if mirror else 1), n[1]]))
        else:
            out[k] = G(v)
    return out


# ---------------------------------------------------------------------------
# textures shared by both sides (all in mm)
# ---------------------------------------------------------------------------
def rings(pane, inset=0.32, pitch=0.4, count=3, minlen=0.3, min_half=0.22):
    """Growth rings: concentric, mitred (they keep the scute's corners). A ring too thin to read
    (narrower than 2 * min_half anywhere it would close) is left out."""
    out = []
    for i in range(count):
        d = inset + i * pitch
        g = pane.buffer(-d, join_style=2, mitre_limit=3.0)
        if g.is_empty or pane.buffer(-(d + min_half)).is_empty:
            break
        out += [l for l in flat(g) if l.length > minlen]
    return out


def hatch(reg, pitch, angle):
    if reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for kk in np.arange(-R, R, pitch):
        p0 = c + nv * kk - dv * R
        out += flat(LineString([p0, p0 + dv * 2 * R]).intersection(reg))
    return [l for l in out if l.length > 0.15]


def tortoise_textures(T):
    """The figure's own textures (mm), keyed by the roles tortoise_role() returns."""
    spine = T["spine"]

    def scute(pane, ctx):
        """Growth rings: he is very old."""
        return rings(pane, 0.32, 0.4, 3)

    def scute_m(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.36, 90)

    def neck(pane, ctx):
        """Old, loose skin: broken folds across the neck, deepest on the throat side."""
        reg = pane.buffer(-0.14)
        sp = ctx.T(spine)
        out = []
        for i, d in enumerate(np.arange(1.9, sp.length + 0.6, 0.72)):
            dd = min(d, sp.length)
            p = np.array(sp.interpolate(dd).coords[0])
            q = np.array(sp.interpolate(max(dd - 0.05, 0)).coords[0])
            t = (p - q) / np.linalg.norm(p - q)
            if d > sp.length:
                p = p + t * (d - sp.length)
            nv = np.array([t[1], -t[0]])                      # toward the nape
            if T.get("mirror"):
                nv = -nv
            j = 0.12 * (1 if i % 2 else -1)
            throat = LineString(catmull([p - nv * 2.2 + t * 0.05, p - nv * 1.0 + t * 0.2, p - nv * (0.1 + j)],
                                        n=8))
            out += flat(throat.intersection(reg))
            if i % 2 == 0:
                nape = LineString(catmull([p + nv * (0.35 + j), p + nv * 0.9 + t * 0.12, p + nv * 2.2], n=6))
                out += flat(nape.intersection(reg))
        return [l for l in out if l.length > 0.3]

    def leg(pane, ctx):
        """Elephant skin: folds ringing the leg, each broken once."""
        reg = pane.buffer(-0.16)
        x0, y0, x1, y1 = reg.bounds
        out = []
        for row, y in enumerate(np.arange(y0 + 0.35, y1 - 0.25, 0.5)):
            fold = LineString(catmull([(x0 - 0.2, y - 0.1), ((x0 + x1) / 2, y + 0.14), (x1 + 0.2, y - 0.1)], n=12))
            gx = x0 + (x1 - x0) * (0.3 + 0.4 * ((row * 0.618) % 1))
            for piece in flat(fold.intersection(reg)):
                out += flat(piece.difference(Point(gx, y).buffer(0.22)))
        return [l for l in out if l.length > 0.25]

    def leg_far(pane, ctx):
        """The far legs, in shadow: dark glass."""
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.34, 60) + hatch(reg, 0.34, -30)

    return {"scute_v": scute, "scute_c": scute, "scute_m": scute_m, "neck": neck,
            "head": lambda p, c: [], "leg": leg, "leg_far": leg_far}
