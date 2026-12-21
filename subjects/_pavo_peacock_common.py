"""Pavo the Peacock - the shared bird (and his train) for both sides of the coin.

Both coins draw the same peacock from here, so he is the same character on each side: ONE outline
from the base of his train over the back, up a long neck, round a small head and back down the
throat and the full breast; a crest of three bare shafts with round tips; a pale face and beak
(one clear pane, the eye in it); neck, breast and belly in deep blue (dark cross-hatched glass);
the folded wing barred buff and black with chestnut flight feathers at its tip; the long green
train coverts on his rump; bold black legs (thin enough to fill solid with lead).

His train is fanned round the hole of the medallion: its hub is the centre of the hole, so the
feathers radiate from behind the jewelled collar like the lights of a rose window, each shaft
ending in an eye-spot (a bright oval in a bold lead ring, with a dark heart and a bronze ring
painted in it). train_eyes() lays the eye-spots out in three alternating rows; train_outline()
gives the scalloped edge of the whole fan; the coins draw it as scenery (mm), so it runs right up
to the collar with a single lead.

pavo(pose) returns him in LOCAL coordinates: millimetres at scale 1, facing right, y down, the
soles of his feet on y = 0. Poses: "proud" (front: neck up, chest out, crest raised) and "drink"
(reverse: body tipped forward, rump high, neck bowed down to the water). place() moves, mirrors and
scales every piece of him together. pavo_role() and PAVO_TEXTURES paint him the same on both coins.
Also here: seal_thin() and seal_subject(), which fill scraps of glass too small to etch with lead.
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys, tex_hatch

HOLE = np.array([17.5, 8.6])        # centre of the hole = hub of the train (mm on the coin)
C0 = np.array([17.5, 17.5])         # centre of the medallion


# ---------------------------------------------------------------------------------------------
# small shape helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def curve(pts, n=16):
    return LineString(catmull(pts, n=n))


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


class Frame:
    """A local frame: s along u (rotated tilt_deg up from +x), h along the normal (toward +y when tilt = 0)."""

    def __init__(self, base, tilt_deg, scale=1.0):
        a = np.radians(tilt_deg)
        self.b = np.asarray(base, float)
        self.k = scale
        self.u = np.array([np.cos(a), -np.sin(a)])
        self.n = np.array([-self.u[1], self.u[0]])

    def p(self, s, h):
        return self.b + self.k * (s * self.u + h * self.n)

    def __call__(self, pts):
        return [tuple(self.p(s, h)) for s, h in pts]


def polar(c, r, deg):
    """A point r from c at deg (0 = +x, 90 = down, since y points down)."""
    a = np.radians(deg)
    return np.asarray(c, float) + r * np.array([np.cos(a), np.sin(a)])


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-0.03)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return out


# ---------------------------------------------------------------------------------------------
# the peacock
# ---------------------------------------------------------------------------------------------
POSES = {
    # neck: centreline (untilted body frame) from its root on the breast to the back of the head, and its widths;
    # tilt: the head (deg, + = beak up); body: the body's tilt about PIVOT (deg, + = breast down, rump up);
    # crest: the three shafts' angles; lift: raises the body on longer legs; hips / feet: where the legs
    # leave the body and stand (x); tip: the point of the train's base on the rump; leg_w: leg width
    # (local units: <= ~0.44 mm on the coin, so the outline lead fills it solid)
    "proud": dict(neck=[(8.1, -6.3), (8.8, -7.8), (8.5, -9.35), (8.75, -10.8)], w=[3.3, 1.8, 1.35, 1.35],
                  tilt=8.0, body=0.0, crest=(68, 95, 122), lift=0.5, hips=[(3.9, -3.5), (5.6, -3.5)],
                  feet=[3.2, 6.25], tip=(-0.55, -7.0), leg_w=0.47),
    "drink": dict(neck=[(8.6, -6.2), (10.2, -6.85), (11.6, -6.05), (12.1, -3.95)], w=[3.2, 1.8, 1.45, 1.45],
                  tilt=-62.0, body=22.0, crest=(98, 124, 150), lift=0.2, hips=[(5.0, -3.6), (6.7, -3.4)],
                  feet=[4.35, 7.35], tip=(-0.75, -7.75), leg_w=0.4),
}
PIVOT = (5.0, -4.9)            # the body tilts about this point (its middle)
TORSO = [(-0.75, -7.75), (0.6, -7.3), (2.4, -7.1), (4.4, -7.2), (6.2, -7.2), (7.8, -6.85), (9.0, -6.2),
         (9.75, -5.05), (9.5, -3.8), (8.3, -2.95), (6.4, -2.5), (4.4, -2.45), (2.6, -2.8), (1.3, -3.6),
         (0.4, -4.85), (-0.3, -6.3)]


def pavo(pose="proud"):
    """Pavo facing right, local mm, feet on y = 0. Returns parts, leads, zones and marks.

    Built in an untilted body frame, then the body (with neck, head, crest and markings) is turned by the
    pose's body tilt about PIVOT and lifted; the legs are drawn last, from the hips down to the feet."""
    P = POSES[pose]
    ncl = P["neck"]
    lift = P.get("lift", 0.0)
    rot = lambda g: affinity.translate(affinity.rotate(g, P["body"], origin=PIVOT), 0.0, -lift)

    def rp(pt):
        return np.array(rot(Point(*pt)).coords[0])

    # ---------------- the head: a small round skull on the end of the neck ----------------
    H = Frame(ncl[-1], P["tilt"])
    head_top = H([(-0.55, -0.35), (-0.35, -0.95), (0.25, -1.3), (0.95, -1.25), (1.45, -0.9)])
    head_bot = H([(1.35, 0.25), (0.8, 0.55), (0.1, 0.62), (-0.4, 0.45)])
    beak = smooth(H([(1.25, -0.62), (1.75, -0.55), (2.35, -0.25), (2.55, -0.1), (2.2, 0.05),
                     (1.7, 0.18), (1.25, 0.2)]), n=6)
    # ---------------- torso + neck (a tapered band) + head, filleted into ONE outline ----------------
    torso = smooth([P["tip"]] + TORSO[1:], n=12)       # the base of the train: raised high when he drinks
    neck = blade(ncl, P["w"], n=12)
    head = smooth(head_top + head_bot, n=10)
    body = unary_union([torso, neck, head]).buffer(0.5, 24).buffer(-0.5, 24)
    body = Polygon(body.exterior.coords).buffer(0) if body.geom_type == "Polygon" else body

    # ---------------- the crest: three bare shafts fanning up from the crown, round tips ----------------
    crest, tips = [], []
    ca = P["crest"]
    for s0, a, L in [(0.05, ca[2], 1.9), (0.5, ca[1], 2.05), (0.95, ca[0], 1.9)]:
        base = H.p(s0, -1.05)
        ang = np.radians(a + P["tilt"])
        tip = base + L * np.array([np.cos(ang), -np.sin(ang)])
        crest.append(LineString([base, tip]).buffer(0.13, 8))
        crest.append(Point(*tip).buffer(0.21, 16))
        tips.append(tip)
    crest.append(affinity.rotate(affinity.scale(Point(*H.p(0.5, -1.15)).buffer(0.5, 16), 1.25, 0.55),
                                 -P["tilt"], origin=tuple(H.p(0.5, -1.15))))     # the crest's root, on the crown
    crest = unary_union(crest)

    # ---------------- markings ----------------
    # neck, breast and belly are one deep blue; on the flank lies the folded wing (barred coverts, the
    # chestnut flight feathers at its tip); behind it the long train coverts rise from the rump (the base
    # of the train). The wing's top edge runs out past the back, so the back's outline is its edge.
    wing = smooth([(7.6, -6.2), (7.75, -8.6), (4.8, -8.4), (2.6, -8.1), (1.55, -6.9), (1.7, -5.35),
                   (2.6, -4.3), (4.1, -3.75), (5.7, -3.75), (6.9, -4.35), (7.5, -5.3)], n=10)
    prim_cut = curve([(3.95, -8.6), (3.45, -6.4), (3.6, -4.6), (4.2, -3.1)], n=8)
    cov_cut = curve([(1.0, -8.6), (1.6, -6.6), (1.75, -5.0), (1.4, -3.2)], n=8)
    face = smooth(H([(0.15, -0.55), (0.6, -0.85), (1.15, -0.75), (1.35, -0.25), (1.2, 0.2),
                     (0.6, 0.3), (0.1, 0.05)]), n=8)

    # turn the body and everything on it about PIVOT
    body, beak, crest, wing, prim_cut, cov_cut, face = [
        rot(g) for g in (body, beak, crest, wing, prim_cut, cov_cut, face)]
    tips = [rp(t) for t in tips]

    # ---------------- legs: bold shanks from the hips, toes forward and a short hind toe ----------------
    def leg(top, x_ft):
        """A shank thin enough that its outline lead fills it solid (a bold black leg), long toes forward
        and a short hind toe."""
        x_top, y_top = top
        lw = P.get("leg_w", 0.45)
        shank = blade([(x_top, y_top), ((x_top + x_ft) / 2 + 0.05, y_top / 2), (x_ft, -0.25)], [lw, lw, lw], n=6)
        toes = [blade([(x_ft, -lw / 2), (x_ft + 0.6, -lw * 0.4), (x_ft + 1.0, -lw * 0.3)], [lw, lw * 0.85, lw * 0.55], n=4),
                blade([(x_ft, -lw / 2), (x_ft - 0.55, -lw * 0.35)], [lw * 0.95, lw * 0.55], n=4)]
        pad = affinity.scale(Point(x_ft + 0.1, -lw * 0.45).buffer(1.0, 16), 0.5, lw * 0.45)   # the sole, flat
        return unary_union([shank, pad] + toes).buffer(0.04).buffer(-0.04)

    (hf, hn), (ff, fn) = P["hips"], P["feet"]
    legs = unary_union([leg(hf, ff), leg(hn, fn)])

    behind_cov = Polygon(list(cov_cut.coords) + [(-9, -1), (-9, -14)]).buffer(0)
    coverts = body.intersection(behind_cov)
    wing = wing.intersection(body).difference(behind_cov)
    face = face.union(beak).buffer(0.02).buffer(-0.02)       # the bare face and the pale beak: one clear pane
    leads = [wing.exterior.difference(body.exterior.buffer(0.03)), prim_cut.intersection(wing.buffer(0.02)), cov_cut,
             face.exterior,
             body.exterior.intersection(legs.buffer(0.03))]        # where the legs leave the body (keeps panes apart)
    blue = body.difference(wing).difference(coverts)
    zones = {"wing": wing, "prim": wing.intersection(Polygon(list(prim_cut.coords) + [(-9, -1), (-9, -14)]).buffer(0)),
             "blue": blue, "coverts": coverts, "face": face, "beak": beak, "body": body, "legs": legs,
             "crest": crest}
    marks = {"eye": (tuple(rp(H.p(0.75, -0.22))), 0.2),
             "rump": tuple(rp(P["tip"])), "crest_tips": tips, "head_c": tuple(rp(H.p(0.6, -0.2)))}
    parts = [body, beak, crest, legs]
    return {"parts": parts, "leads": leads, "zones": zones, "marks": marks}


def place(g, mirror=False, s=1.0, dx=0.0, dy=0.0):
    """Mirror about x = 0 (to face left), scale by s, then translate. Works on geometry, lists, dicts,
    points and (centre, radius) pairs."""
    def tf(geo):
        if mirror:
            geo = affinity.scale(geo, -1, 1, origin=(0, 0))
        return affinity.affine_transform(geo, [s, 0, 0, s, dx, dy])

    def tp(p):
        x, y = p
        if mirror:
            x = -x
        return (x * s + dx, y * s + dy)

    if g is None:
        return None
    if isinstance(g, Frame):
        return g
    if isinstance(g, dict):
        return {k: place(v, mirror, s, dx, dy) for k, v in g.items()}
    if isinstance(g, list):
        return [place(v, mirror, s, dx, dy) for v in g]
    if hasattr(g, "geom_type"):
        return tf(g)
    if isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], tuple):
        return (tp(g[0]), g[1] * s)
    if isinstance(g, (tuple, np.ndarray)) and len(g) == 2:
        return tp(g)
    return g


# ---------------------------------------------------------------------------------------------
# the train: feathers radiating from the hole, each ending in an eye-spot (mm on the coin)
# ---------------------------------------------------------------------------------------------
def ring_pt(r, deg, c=HOLE):
    return tuple(polar(c, r, deg))


def eye_spot(center, along_deg, a_len=1.55, a_wid=1.25):
    """An eye-spot: an oval whose long axis points along the feather (away from the hub)."""
    e = Point(0, 0).buffer(1.0, 48)
    e = affinity.scale(e, a_len, a_wid)
    e = affinity.rotate(e, along_deg, origin=(0, 0))
    return affinity.translate(e, *center)


# the train's rows of eye-spots: radius from the hub, half-length and half-width of the eye, and whether the
# row sits half a feather over (rows alternate, as on the real train; the eyes grow toward the edge)
ROWS = [(9.0, 1.05, 0.9, False), (11.5, 1.25, 1.05, True), (14.0, 1.45, 1.2, False)]
FIELD_R = 14.71                       # subject parts must stay inside this radius from C0 (ring gap)
COLLAR_KEEP = 7.67                    # ... and outside this radius from the hole (collar gap)


def train_eyes(step=18.0, axis=90.0, rows=ROWS, hub=HOLE, keep=None, avoid=None, margin=0.03,
               clearance=0.8, symmetric=False):
    """The eye-spots of the train (mm): rows of eyes on circles round the hub, one every `step` degrees,
    alternate rows half a step over, laid out symmetrically about `axis`. Keeps the eyes that lie inside
    `keep` (default: the area the builder allows subject parts in) and clear of `avoid` by `clearance`."""
    if keep is None:
        keep = Point(*C0).buffer(FIELD_R - margin, 256).difference(Point(*HOLE).buffer(COLLAR_KEEP + margin, 256))
    out = []
    for i, (r, al, aw, half) in enumerate(rows):
        off = step / 2 if half else 0.0
        for k in range(-12, 13):
            a = axis + off + k * step
            c = polar(hub, r, a)
            e = eye_spot(c, a, al, aw)
            if not keep.contains(e):
                continue
            if avoid is not None and e.distance(avoid) < clearance:
                continue
            out.append(dict(row=i, a=a, c=c, al=al, aw=aw, poly=e))
    if symmetric:                                   # keep an eye only if its mirror image (about axis) is kept
        have = {(e["row"], round(e["a"] % 360, 3)) for e in out}
        out = [e for e in out if (e["row"], round((2 * axis - e["a"]) % 360, 3)) in have]
    return out


def eye_paint(pane, c, a, al, aw):
    """Painted inside an eye-spot (mm): its dark heart (solid) toward the base of the feather, and a fine
    ring round the heart (the bronze band)."""
    u = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    pu = affinity.rotate(affinity.scale(Point(0, 0).buffer(1.0, 32), 0.44 * al, 0.42 * aw), a, origin=(0, 0))
    pu = affinity.translate(pu, *(np.asarray(c) - 0.14 * al * u))
    ring = affinity.rotate(affinity.scale(Point(0, 0).buffer(1.0, 48), 0.68 * al, 0.66 * aw), a, origin=(0, 0))
    ring = affinity.translate(ring, *(np.asarray(c) - 0.07 * al * u))
    out = solid(pu.intersection(pane.buffer(-0.08)))
    rl = ring.exterior.intersection(pane.buffer(-0.1))
    return out + [g for g in flat(rl) if g.length > 0.2]


def feather_lobe(hub, c, a, al, aw, pad=0.95):
    """The visible end of one feather: the sector from the hub out past its eye, ending in a round lobe
    round the eye (pad mm of vane all round it)."""
    c = np.asarray(c, float)
    r = np.linalg.norm(c - hub)
    half = np.degrees((aw + pad) / r)
    sector = Polygon([tuple(hub)] + [ring_pt(r, a + t, hub) for t in np.linspace(-half, half, 9)])
    lobe = eye_spot(c, a, al + pad, aw + pad)
    return unary_union([sector, lobe])


def train_outline(eyes, hub, core_r=9.5, close=0.75):
    """The whole fanned train (mm): a core round the hub and a lobe round every eye, the valleys between the
    lobes rounded off, so its edge is scalloped like the end of a real train."""
    g = unary_union([Point(*hub).buffer(core_r, 128)] + [feather_lobe(hub, e["c"], e["a"], e["al"], e["aw"]) for e in eyes])
    return g.buffer(close, 32).buffer(-close, 32)


# ---------------------------------------------------------------------------------------------
# his painted glass (mm), the same on both coins
# ---------------------------------------------------------------------------------------------
def pavo_role(Z, pt):
    """The pane role of a point inside Pavo (in the same coordinates as the zones)."""
    if Z["crest"].difference(Z["body"]).contains(pt) or Z["legs"].difference(Z["body"]).contains(pt):
        return "pavo_dark"
    if Z["beak"].contains(pt) or Z["face"].contains(pt):
        return "clear"
    if Z["coverts"].buffer(0.02).contains(pt):
        return "pavo_coverts"
    if Z["prim"].buffer(0.02).contains(pt):
        return "pavo_prim"
    if Z["wing"].buffer(0.02).contains(pt):
        return "pavo_bars"
    return "pavo_blue"


def _t_blue(pane, ctx):
    """Deep peacock blue: dark glass - close level lines (heraldic blue) crossed by upright ones, so the
    neck, breast and belly read as one dark shape against the lighter train."""
    return [l for l in tex_hatch(pane, 0.3, 0) + tex_hatch(pane, 0.42, 90) if l.length > 0.4]


def _t_bars(pane, ctx):
    """The folded wing: its coverts barred buff and black - short bold bars across it, in rows."""
    reg = pane.buffer(-0.14)
    x0, y0, x1, y1 = pane.bounds
    out = []
    for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.48)):
        x = x0 + (0.45 if j % 2 else 0.0)
        while x < x1:
            out.append(LineString([(x, y - 0.22), (x + 0.12, y + 0.22)]).intersection(reg))
            x += 0.9
    return [g for g in out if not g.is_empty and g.length > 0.15]


def _t_prim(pane, ctx):
    """The chestnut flight feathers: heraldic red (upright lines)."""
    return tex_hatch(pane, 0.36, 90)


def _t_coverts(pane, ctx):
    """The base of the train on his rump: green (diagonal lines)."""
    return tex_hatch(pane, 0.38, 45)


def _t_dark(pane, ctx):
    return solid(pane)


PAVO_TEXTURES = {"pavo_blue": _t_blue, "pavo_bars": _t_bars, "pavo_prim": _t_prim, "pavo_coverts": _t_coverts,
                 "pavo_dark": _t_dark}


def shaft_to(hub, e):
    """A feather's shaft (mm): from the hub to the near end of its eye-spot (so it ends on the eye's lead)."""
    c = np.asarray(e["c"], float)
    u = (c - hub) / np.linalg.norm(c - hub)
    return LineString([tuple(hub), tuple(c - u * (e["al"] - 0.02))])


def seal_thin(regs, fr, lead=0.30, outline=0.45, frame_w=0.45, min_r=0.24, min_area=0.32):
    """Fill every scrap of scenery glass with lead (mm, in place on `regs`).

    Where a shaft or a region edge meets the subject's outline (or another lead) at a shallow angle, it can
    cut off a scrap of glass too small or too thin to etch well. This works out the panes of scenery glass
    the builder will make (the free field minus every lead at its width); each pane whose inscribed radius
    is under min_r or whose area is under min_area is filled with nested lead rings (added as leads of the
    region it lies in), so it etches solid, like the cames where two leads meet."""
    from shapely.ops import polylabel
    avail = fr["avail"]
    vis = []
    for i, r in enumerate(regs):
        v = r["poly"].intersection(avail)
        for r2 in regs[i + 1:]:
            v = v.difference(r2["poly"])
        vis.append(v.buffer(0))
    L = [fr["sil"].boundary.buffer(outline / 2, 8), fr["field"].boundary.buffer(frame_w / 2, 8)]
    for r, v in zip(regs, vis):
        if v.is_empty or v.area < 0.04:
            continue
        w = r.get("lead_mm", lead)
        L.append(v.boundary.buffer(w / 2, 8))
        for l in r.get("leads", []):
            g = l.intersection(v)
            if not g.is_empty:
                L.append(g.buffer(w / 2, 8))
    glass = avail.difference(unary_union(L))
    n = 0
    for p in polys(glass):
        if p.area < 0.003:
            continue
        inr = polylabel(p, 0.005).distance(p.exterior)
        if inr >= min_r and p.area >= min_area:
            continue
        pt = p.representative_point()
        rings, g = [], p.buffer(0.08)
        while not g.is_empty:
            rings += [LineString(q.exterior.coords) for q in polys(g)]
            g = g.buffer(-0.12)
        for r, v in zip(regs, vis):
            if v.buffer(0.01).contains(pt):
                r.setdefault("leads", []).extend(rings)
                n += 1
                break
    return n


def seal_subject(parts, leads, k=1.0, lead=0.30, outline=0.45, min_r=0.2, min_area=0.25):
    """Extra leads that fill every scrap of glass inside the subject too small or thin to etch well (the
    ankle of a solid leg, the crotch of a toe...). Works in design units; k = the expected mm per unit (the
    layouts here are pinned near 1:1). Each such scrap gets nested lead rings, so it etches solid."""
    from shapely.ops import polylabel
    sil = unary_union(parts).buffer(0)
    L = [sil.boundary.buffer(outline / k / 2, 8)]
    for l in leads:
        g = l.intersection(sil)
        if not g.is_empty:
            L.append(g.buffer(lead / k / 2, 8))
    glass = sil.buffer(-1e-4).difference(unary_union(L))
    out = []
    for p in polys(glass):
        if p.area < 0.002:
            continue
        if polylabel(p, 0.005).distance(p.exterior) >= min_r / k and p.area >= min_area / k ** 2:
            continue
        g = p.buffer(0.08)
        while not g.is_empty:
            out += [LineString(q.exterior.coords) for q in polys(g)]
            g = g.buffer(-0.12)
    return out
