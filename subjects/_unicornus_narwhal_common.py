"""Unicornus the Narwhal - the shared figure for both sides of the coin.

Both coins draw the same narwhal from here, so he is the same character on each side:
  * ONE continuous body outline: a small, round, blunt head (the melon bulging over a tiny smiling mouth,
    no beak), a faint neck, a stout spindle body (deepest a third of the way back) and a deep whale tail
    stock; no dorsal fin (narwhals have none);
  * the fluked tail: two broad swept lobes with a notch, a whale's, never a fish's fork;
  * a short rounded flipper low behind the head;
  * the long spiral tusk straight out of his upper lip: bold and tapering, its spiral drawn as diagonal
    grooves (leads) with the bands between them dark and clear in turn, the tip plain;
  * the mottled hide: the dark back painted with long lines that follow his body, broken by pale dapples;
    a pale belly split off by one long curve; a pale head.

He is drawn STRAIGHT in a local frame (x along the body: the root of the flukes at x = 0, the tip of the
snout at x = L; y across it, y > 0 = belly side; units are mm at scale 1) and then BENT along a spine
whose heading is given at a few stations (see POSES): the same outline bends into each pose, so his shape
never changes between the coins, only his gesture. The tusk is rigid: it leaves the lip at a fixed angle
to the head.

narwhal(pose) returns a dict of shapely geometries in the posed frame (still unplaced, facing right);
place() maps the whole dict with a similarity transform (scale, optional mirror, translation);
narwhal_textures(N) paints his glass.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat

L = 21.5                      # snout tip (local x)


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def clean(g):
    """Snap to a grid and drop the grid again (see SKILL.md, GEOS errors / lead blobs)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)


def hatch(reg, pitch, angle, minlen=0.15):
    if reg is None or reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)])
    nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0])
    R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for k in np.arange(-R, R, pitch):
        out += flat(LineString([c + nv * k - dv * R, c + nv * k + dv * R]).intersection(reg))
    return [g for g in out if g.length > minlen]


def hash01(i):
    return (np.sin(i * 12.9898 + 78.233) * 43758.5453) % 1.0


# ---------------------------------------------------------------------------------------------
# the spine: heading (degrees, + = nose up when facing right) at stations along local x
# ---------------------------------------------------------------------------------------------
POSES = {
    # front: surging up out of the sea, nose in the air and eyes shut (no, thank you), the tusk raised high;
    # the tail stock curls round under him and the flukes stand flat on the water behind (flip: the flipper
    # turned in against his chest, degrees)
    "decline": dict(st=[-4.0, -1.0, 3.0, 6.5, 10.0, 17.5, 23.0], hd=[-78.0, -70.0, -22.0, 14.0, 36.0, 48.0, 48.0],
                    flip=15.0),
    # reverse: lying along the bank of the spring with his head bowed, so the tusk slopes down into the water;
    # the tail rises behind him, flukes up
    "dip": dict(st=[-4.0, -1.0, 1.5, 4.0, 8.0, 12.0, 16.0, 19.0, 23.0],
                hd=[-90.0, -80.0, -40.0, -5.0, 2.0, 0.0, -18.0, -50.0, -50.0]),
}
TUSK_LEN, TUSK_REL = 13.5, 6.0          # tusk length (local units) and its angle above the head's axis


class Spine:
    """Maps local (x, y) -> posed coordinates: the point at arc length x along a spine curve whose heading
    follows the pose, pushed y along the spine's normal (toward the belly)."""

    def __init__(self, st, hd, x0=-6.0, x1=25.0, ref=10.0):
        self.xs = np.linspace(x0, x1, 1241)
        h = np.radians(np.interp(self.xs, st, hd))
        k = np.ones(25) / 25                                        # smooth the bends
        h = np.convolve(np.r_[[h[0]] * 12, h, [h[-1]] * 12], k, mode="valid")
        self.h = h
        dx = np.diff(self.xs)
        t = np.c_[np.cos(h), -np.sin(h)]
        p = np.vstack([[0.0, 0.0], np.cumsum((t[:-1] + t[1:]) / 2 * dx[:, None], axis=0)])
        p -= p[np.searchsorted(self.xs, ref)]
        self.p = p

    def tangent(self, x):
        a = np.interp(x, self.xs, self.h)
        return np.array([np.cos(a), -np.sin(a)])

    def __call__(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        x = np.clip(pts[:, 0], self.xs[0], self.xs[-1])
        px = np.interp(x, self.xs, self.p[:, 0])
        py = np.interp(x, self.xs, self.p[:, 1])
        a = np.interp(x, self.xs, self.h)
        nx, ny = np.sin(a), np.cos(a)                               # the belly-side normal
        return np.c_[px + pts[:, 1] * nx, py + pts[:, 1] * ny]

    def geom(self, g):
        """Bend any shapely geometry (densified first so straight edges follow the curve)."""
        g = shapely.segmentize(g, 0.15)
        return shapely.transform(g, lambda c: self(c))


# ---------------------------------------------------------------------------------------------
# the figure (local, straight)
# ---------------------------------------------------------------------------------------------
BODY = [
    (L, 0.5), (L + 0.1, -0.5), (L - 0.25, -1.55), (L - 0.95, -2.4), (L - 2.0, -2.95),       # blunt round melon
    (L - 3.3, -3.15), (L - 4.6, -3.1),                                                    # faint neck
    (L - 6.6, -3.35), (L - 9.2, -3.4), (L - 12.0, -3.1), (L - 14.6, -2.5),                # back
    (L - 16.8, -1.85), (L - 18.8, -1.35), (L - 20.4, -1.15), (L - 21.5, -1.0),            # deep whale tail stock
    (L - 21.5, 1.0), (L - 20.4, 1.1), (L - 18.8, 1.3), (L - 16.8, 1.9),
    (L - 14.6, 2.6), (L - 12.0, 3.2), (L - 9.2, 3.4), (L - 6.6, 3.2),                     # deep belly
    (L - 4.4, 2.75), (L - 2.6, 2.15), (L - 1.3, 1.6), (L - 0.5, 1.2), (L - 0.1, 0.9),      # throat, chin, lip
]
NECK = [(L - 4.55, -3.7), (L - 4.25, -1.2), (L - 4.1, 0.6), (L - 4.45, 3.3)]           # head | body
BELLY = [(L - 3.6, 2.0), (L - 4.6, 1.85), (L - 6.5, 1.55), (L - 9.5, 1.55), (L - 13.0, 1.2), (L - 16.5, 0.6),
         (L - 19.6, 0.2), (L - 22.4, 0.0)]                                            # dark back | pale belly
FLIPPER = [(L - 4.7, 2.0), (L - 6.0, 2.35), (L - 7.2, 2.85), (L - 8.15, 3.4), (L - 8.7, 3.85), (L - 8.7, 4.3),
           (L - 8.1, 4.55), (L - 7.0, 4.4), (L - 5.9, 3.95), (L - 5.0, 3.35), (L - 4.45, 2.8)]
FLIPPER_ROOT = (L - 5.0, 2.4)
FLUKES = [(0.7, -0.95), (0.0, -1.55), (-0.7, -2.35), (-1.35, -3.2), (-1.95, -3.95), (-2.6, -4.45), (-3.25, -4.6),
          (-3.6, -4.3), (-3.55, -3.5), (-3.3, -2.5), (-3.0, -1.5), (-2.75, -0.65), (-2.25, 0.0),
          (-2.75, 0.65), (-3.0, 1.5), (-3.3, 2.5), (-3.55, 3.5), (-3.6, 4.3), (-3.25, 4.6), (-2.6, 4.45),
          (-1.95, 3.95), (-1.35, 3.2), (-0.7, 2.35), (0.0, 1.55), (0.7, 0.95)]
FLUKE_ROOT = [(0.55, -1.6), (0.2, 0.0), (0.55, 1.6)]                                 # flukes | tail stock
FLUKE_MID = [(-2.3, 0.0), (-0.6, 0.0), (0.4, 0.0)]                                   # the two lobes
EYE = (L - 2.6, 0.0)
LID = [(L - 3.2, -0.02), (L - 2.6, -0.14), (L - 2.0, -0.04)]                       # heavy half-closed lid (haughty)
LID_SHUT = [(L - 3.25, 0.12), (L - 2.95, -0.08), (L - 2.6, -0.16), (L - 2.25, -0.08), (L - 1.95, 0.12)]   # closed eye: a lid
MOUTH = [(L - 0.15, 0.98), (L - 0.7, 1.24), (L - 1.35, 1.22), (L - 1.8, 0.98), (L - 1.95, 0.8)]   # a small smile
TUSK_ROOT = (L - 0.25, 0.25)
GROOVE0, PITCH, SLANT = 0.9, 1.5, 0.86          # spiral grooves: first, spacing along the tusk, slant


def tusk_shape(root, d, length, w0=2.15, w1=1.15):
    """The tusk: a straight tapering rod from root in direction d, a short blunt point at the tip."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    root = np.asarray(root, float) - d * 1.2                       # its root is buried in the lip
    t = np.linspace(0, 1, 40)
    s = t * (length + 1.2)
    w = np.where(t < 0.9, w0 + (w1 - w0) * t / 0.9, w1 * np.sqrt(np.clip((1 - t) / 0.1, 0, 1)))
    w = np.maximum(w, 0.05)
    axis = root[None, :] + s[:, None] * d[None, :]
    poly = Polygon(np.vstack([axis + n * w[:, None] / 2, (axis - n * w[:, None] / 2)[::-1]])).buffer(0)
    return poly, n, d


def _below(line_pts, far=9.0):
    """Local polygon on the belly side of a tail->snout local curve, its ends carried straight down."""
    c = catmull(line_pts, n=14)
    return Polygon(list(map(tuple, c)) + [(c[-1][0], far), (c[0][0], far)]).buffer(0)


def _right_of(line_pts):
    """Local polygon toward the snout from a top->bottom local curve."""
    c = catmull(line_pts, n=10)
    return Polygon(list(map(tuple, c)) + [(L + 6, c[-1][1]), (L + 6, c[0][1])]).buffer(0)


def narwhal(pose="decline", flow_pitch=0.5, dapple_scale=1.0):
    """The posed figure. flow_pitch: spacing (local units) of the painted lines along his back."""
    P = POSES[pose]
    S = Spine(P["st"], P["hd"])
    G = S.geom

    body_l = smooth(BODY, n=14)
    body = clean(G(body_l))
    flukes = clean(G(smooth(FLUKES, n=10)))
    fl = smooth(FLIPPER, n=10)
    if P.get("flip"):                                              # the flipper turned about its root
        fl = affinity.rotate(fl, P["flip"], origin=FLIPPER_ROOT)
    flipper = clean(G(fl))

    # ---- the tusk: straight out of the lip at a fixed angle to the head ----
    hd = S.tangent(L - 1.0)
    a = np.radians(TUSK_REL)
    d = np.array([hd[0] * np.cos(a) + hd[1] * np.sin(a), -hd[0] * np.sin(a) + hd[1] * np.cos(a)])
    root = S([TUSK_ROOT])[0]
    tusk, tn, td = tusk_shape(root, d, TUSK_LEN)
    tusk = clean(tusk.difference(body.buffer(-0.02)).union(tusk.intersection(body.buffer(0.3))))
    tusk_free = clean(tusk.difference(body))
    root_out = root + td * 0.35
    grooves = []
    s = GROOVE0
    g_dir = tn + td * SLANT
    while s < TUSK_LEN * 0.8:
        c = root_out + td * s
        grooves.append(LineString([c - g_dir * 1.8, c + g_dir * 1.8]))
        s += PITCH

    sil = clean(unary_union([body, flukes, flipper, tusk]).buffer(0.12).buffer(-0.12))

    # ---- zones, drawn in the straight frame and bent with him ----
    head_l = _right_of(NECK).intersection(body_l)
    belly_l = _below(BELLY).intersection(body_l).difference(head_l)
    head, belly = clean(G(head_l)), clean(G(belly_l))
    back = clean(body.difference(head).difference(belly))

    def LL(pts, n=10):
        return G(LineString(catmull(pts, n=n)))

    leads = [LL(NECK).intersection(body), LL(BELLY, 14).intersection(body.difference(head)),
             flipper.exterior, LL(FLUKE_ROOT, 6).intersection(flukes), LL(FLUKE_MID, 4).intersection(flukes)]
    leads += [tusk_free.exterior] if tusk_free.geom_type == "Polygon" else [tusk_free.boundary]
    leads += [gr.intersection(tusk_free) for gr in grooves]

    # ---- painted hide: long lines along his body; pale dapples on the back ----
    xs = np.linspace(-4.5, L + 0.5, 160)
    flow = [G(LineString(np.c_[xs, np.full_like(xs, y)])) for y in np.arange(-4.8, 4.9, flow_pitch)]
    spots = []
    i = 0
    for x in np.arange(1.5, L - 4.0, 1.25 * dapple_scale):
        for y in np.arange(-3.0, 1.4, 1.05 * dapple_scale):
            i += 1
            h1, h2, h3 = hash01(i), hash01(i + 101), hash01(i + 202)
            if h1 < 0.3:
                continue
            c = (x + (h2 - 0.5) * 0.8 + (0.6 if (round(y / 1.05) % 2) else 0.0), y + (h3 - 0.5) * 0.45)
            rx, ry = (0.32 + 0.22 * h2) * dapple_scale, (0.2 + 0.1 * h3) * dapple_scale
            e = affinity.rotate(affinity.scale(Point(c).buffer(1.0, 16), rx, ry), (h1 - 0.65) * 40)
            spots.append(G(e))

    return dict(body=body, flukes=flukes, flipper=flipper, tusk=tusk, tusk_free=tusk_free, sil=sil,
                grooves=grooves, tusk_axis=(root_out, td, tn), tusk_len=TUSK_LEN,
                head=head, belly=belly, back=back, leads=leads, flow=flow, spots=spots,
                eye=tuple(S([EYE])[0]),
                lid=[G(LineString(catmull([(x, y + dy) for x, y in LID], n=6))) for dy in (-0.05, -0.0, 0.05, 0.1)],
                lid_shut=[G(LineString(catmull([(x, y + dy) for x, y in LID_SHUT], n=6))) for dy in (-0.04, 0.0, 0.04, 0.08)],
                mouth=G(LineString(catmull(MOUTH, n=6))), halo_c=tuple(S([(L - 4.0, -1.7)])[0]),
                fluke_notch=tuple(S([(-2.25, 0.0)])[0]), fluke_root=tuple(S([(0.4, 0.0)])[0]))


def tusk_band(N, pt):
    """Index of the spiral band of the tusk a point lies in (-1 at the root, >= n_bands at the plain tip)."""
    r, d, n = N["tusk_axis"]
    v = (np.asarray(pt, float) - r) / N.get("s", 1.0)
    u, w = v @ d, v @ n
    return int(np.floor((u - SLANT * w - GROOVE0) / PITCH))


def n_bands(N):
    return int(np.floor((TUSK_LEN * 0.8 - GROOVE0) / PITCH)) + 1


def place(N, s=1.0, dx=0.0, dy=0.0, mirror=False):
    """Map the whole figure: scale s (mirror flips x), then translate."""
    sx = -s if mirror else s
    M = [sx, 0, 0, s, dx, dy]

    def Gm(g):
        return affinity.affine_transform(g, M)

    def Pt(p):
        return (sx * p[0] + dx, s * p[1] + dy)

    out = {"s": s, "mirror": mirror, "G": Gm, "Pt": Pt}
    for k, v in N.items():
        if k in ("leads", "grooves", "flow", "spots", "lid", "lid_shut"):
            out[k] = [Gm(g) for g in v]
        elif k in ("eye", "halo_c", "fluke_notch", "fluke_root"):
            out[k] = Pt(v)
        elif k == "tusk_axis":
            r, d, n = v
            out[k] = (np.array(Pt(r)), np.array([sx * d[0], s * d[1]]) / s, np.array([sx * n[0], s * n[1]]) / s)
        elif k == "tusk_len":
            out[k] = v * s
        else:
            out[k] = Gm(v)
    return out


def narwhal_role(N, pt):
    """Role of a glass piece of the narwhal at a (design-unit) point, or None if it is not his."""
    if N["tusk_free"].buffer(0.05).contains(pt):
        b = tusk_band(N, (pt.x, pt.y))
        return "tusk_dark" if (0 <= b < n_bands(N) and b % 2 == 0) else "tusk_ivory"
    if N["flukes"].buffer(0.02).contains(pt) and not N["body"].buffer(-0.05).contains(pt):
        return "n_fluke"
    if N["flipper"].buffer(0.02).contains(pt) and not N["body"].buffer(-0.1).contains(pt):
        return "n_flipper"
    if N["head"].buffer(0.02).contains(pt):
        return "n_head"
    if N["belly"].buffer(0.02).contains(pt):
        return "n_belly"
    if N["body"].buffer(0.02).contains(pt):
        return "n_back"
    return None


def narwhal_textures(N, light=(-0.6, -0.8)):
    """Painted glass for his panes (mm). N is the placed dict (design units, mapped with ctx.T)."""
    LIGHT = np.asarray(light, float) / np.linalg.norm(light)

    def flowlines(pane, ctx, spots=True, every=1):
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        out, holes = [], []
        if spots:
            inner = pane.buffer(-0.22)
            for sp in N["spots"]:
                e = ctx.T(sp)
                if inner.contains(e):
                    out.append(LineString(e.exterior.coords))
                    holes.append(e.buffer(0.13))
        if holes:
            reg = reg.difference(unary_union(holes))
        for i, f in enumerate(N["flow"]):
            if i % every:
                continue
            out += flat(ctx.T(f).intersection(reg))
        return [g for g in out if g.length > 0.15]

    def back(pane, ctx):
        """His dark mottled back: long lines along his body, broken by pale dapples."""
        return flowlines(pane, ctx)

    def plain_flow(pane, ctx):
        """Flukes and flipper: the same dark glass, without dapples."""
        return flowlines(pane, ctx, spots=False)

    def belly(pane, ctx):
        """Pale belly: clear glass."""
        return []

    def head(pane, ctx):
        """Pale head: clear glass, a few shading strokes on the side away from the light."""
        away = pane.difference(affinity.translate(pane, LIGHT[0] * 0.7, LIGHT[1] * 0.7))
        return hatch(away.buffer(-0.1), 0.3, -35)

    def tusk_dark(pane, ctx):
        """A dark band of the spiral: fine lines running with the groove."""
        r, d, n = N["tusk_axis"]
        g = n + d * SLANT
        ang = np.degrees(np.arctan2(g[1], g[0]))
        return hatch(pane.buffer(-0.08), 0.28, ang, minlen=0.1)

    def tusk_ivory(pane, ctx):
        return []

    return {"n_back": back, "n_fluke": plain_flow, "n_flipper": plain_flow, "n_belly": belly, "n_head": head,
            "tusk_dark": tusk_dark, "tusk_ivory": tusk_ivory}
