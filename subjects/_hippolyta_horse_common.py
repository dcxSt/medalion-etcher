"""Hippolyta the Horse - the shared figure for hippolyta-horse (front) and hippolyta-horse-rider (reverse).

One grey Arabian mare, drawn once, so she is the same character on both coins: the small head with its
bulging forehead and dished face, the big round jowl, the fine dark muzzle with its flared nostril, small
curved ears, an arched neck with a mane of flame-shaped locks, a short back, the high-set tail flowing out in
long locks, slender legs with solid dark hooves, a bridle (cheekpiece and noseband, doubled leads that etch
as solid straps), and a dark leather saddle on a blue saddle cloth edged with gold dots.

Coordinates are mm on the medallion, facing RIGHT, y down. The head is built in its own frame (Frame), so
each pose can tilt it, and joined to the neck and torso in ONE continuous outline (`body` in the pose); the
jowl is an inner lead, so a tucked head lies against the neck. Legs are tapered limbs ending in hooves; the
mane is either a band of locks lying on the neck (`mane_band`) or locks streaming off the crest
(`flying_locks`); the tail is one plume parted into pointed locks (`plume`).

Two poses: "rear" (front: rearing on the road, eyes shut tight) and "gallop" (reverse: leaping at full
stretch; the reverse also tips her with place(rot=...) and mirrors her to face left).

`place` maps a built horse (rotate, scale, mirror, shift); `horse_textures` holds the painted glass both
coins share (a grey coat of hair strokes on the front, the same hair sparser on the white horse); `tidy`
folds sliver pieces of scenery into their neighbours; `fan_angles` picks sliver-free edges for a fan of light.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys


# ---------------------------------------------------------------------------------------------
# small geometry helpers
# ---------------------------------------------------------------------------------------------
def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def cl(pts, n=12):
    """Smooth open line through points."""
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


def blade(cl_pts, widths, n=14):
    """A tapered blade along a smooth centreline; widths interpolated along its arc length (0 = a point)."""
    c = catmull(cl_pts, n=n)
    seg = np.diff(c, axis=0)
    c = c[np.r_[True, np.linalg.norm(seg, axis=1) > 1e-9]]
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s_ = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s_ /= s_[-1]
    w = np.interp(s_, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def clean(g, grid=0.002):
    """Snap to a grid to cure GEOS noding errors, then drop the grid again (SKILL.md gotcha)."""
    return shapely.set_precision(shapely.set_precision(g.buffer(0), grid), 0)


def side_of(line, dx, dy, big=80):
    """The region on one side of an open line, closed far away along (dx, dy)."""
    c = list(line.coords)
    return Polygon(c + [(c[-1][0] + dx * big, c[-1][1] + dy * big), (c[0][0] + dx * big, c[0][1] + dy * big)]).buffer(0)


def biggest(g):
    ps = polys(g)
    return max(ps, key=lambda p: p.area) if ps else Polygon()


def strap(line, gap=0.25):
    """A strap etched solid: two leads side by side, close enough that they merge (SKILL.md)."""
    return [line.offset_curve(gap / 2), line.offset_curve(-gap / 2)]


class Frame:
    """A local frame: s along an axis tilted tilt_deg above +x (page), h at right angles (up when level)."""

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


def _frame_along(line, s):
    """Point and unit tangent of a line at arc length s (clamped)."""
    L = line.length
    s = min(max(s, 0.0), L)
    p = np.array(line.interpolate(s).coords[0])
    q = np.array(line.interpolate(min(s + 0.05, L)).coords[0])
    r = np.array(line.interpolate(max(s - 0.05, 0.0)).coords[0])
    t = q - r
    return p, t / np.linalg.norm(t)


# ---------------------------------------------------------------------------------------------
# the Arabian head, in head-frame mm: s along the head (poll -> muzzle), h toward the forehead
# ---------------------------------------------------------------------------------------------
# top line: nape -> poll -> the bulging forehead (jibbah) -> the dish -> the fine nose -> the muzzle
HEAD_TOP = [(-0.55, 0.0), (0.2, 0.55), (1.05, 0.8), (1.9, 0.7), (2.75, 0.42), (3.6, 0.36), (4.45, 0.28),
            (5.1, 0.02), (5.45, -0.32)]
# under line: the soft upper lip -> mouth -> chin -> the jaw -> the big round jowl -> the throat latch
HEAD_UNDER = [(5.55, -0.75), (5.38, -1.08), (5.2, -1.3), (4.75, -1.36), (4.15, -1.22), (3.3, -1.42),
              (2.4, -1.82), (1.5, -2.02), (0.65, -1.92), (0.0, -1.5)]
EYE = (2.1, 0.0)
NOSTRIL = [(4.5, -0.1), (4.92, -0.16), (5.08, -0.42), (4.88, -0.62)]
MOUTH = [(5.38, -1.1), (5.05, -1.06), (4.78, -0.98)]
EAR_ROOTS = {"near": (0.35, 0.62), "far": (0.75, 0.7)}
# the round of the jowl, where a tucked head lies against the neck: from the jaw back round the cheek to the throat
JOWL = [(3.35, -1.42), (2.4, -1.9), (1.5, -2.12), (0.65, -2.0), (0.0, -1.55), (-0.35, -0.9)]
# the bridle: the cheekpiece from the noseband back under the eye to the poll, and the noseband round the nose
CHEEK = [(3.7, -1.08), (2.75, -1.02), (1.75, -0.84), (0.95, -0.42), (0.3, 0.1), (-0.3, 0.55), (-0.9, 0.95)]
NOSEBAND = [(3.95, 1.3), (3.8, 0.3), (3.68, -0.7), (3.55, -1.7), (3.45, -2.4)]
BIT = (4.35, -0.82)


def ear_shape(root, ang_deg, length, width, curl=0.12, n=24):
    """A small Arabian ear: broad at the root, drawn to a fine point that curls in (toward the left of its
    direction of growth on the page)."""
    a = np.radians(ang_deg)
    d = np.array([np.cos(a), -np.sin(a)])
    nv = np.array([-d[1], d[0]])
    t = np.linspace(0, 1, n)
    c = np.asarray(root, float) + np.outer(t * length, d) + np.outer(curl * length * t ** 2, nv)
    w = width * np.interp(t, [0, 0.3, 0.6, 0.85, 1.0], [1.0, 0.95, 0.7, 0.35, 0.0])
    tan = np.gradient(c, axis=0)
    tan /= np.linalg.norm(tan, axis=1)[:, None]
    nn = np.c_[-tan[:, 1], tan[:, 0]]
    left, right = c + nn * w[:, None] / 2, c - nn * w[:, None] / 2
    return Polygon(np.vstack([left, right[::-1]])).buffer(0.05).buffer(-0.05)


def hoof_stand(heel, toe, h=0.85):
    """A planted hoof in profile: the sole flat from heel to toe, the wall sloping up from the toe to the coronet."""
    heel, toe = np.asarray(heel, float), np.asarray(toe, float)
    d = toe - heel
    L = np.linalg.norm(d)
    d /= L
    up = np.array([d[1], -d[0]])
    return Polygon([tuple(heel), tuple(toe), tuple(heel + d * L * 0.55 + up * h),
                    tuple(heel + d * L * 0.04 + up * h * 0.92)]).buffer(0)


def hoof_end(joints, w=1.1, h=0.62, toe=1):
    """A hoof at the end of a limb in any pose: it continues the leg's last segment by h, the toe wall (toe=+1:
    right of the direction of travel on the page) flared, the sole cut square."""
    p1, p0 = np.asarray(joints[-1], float), np.asarray(joints[-2], float)
    a = (p1 - p0) / np.linalg.norm(p1 - p0)
    t = np.array([-a[1], a[0]]) * toe
    return Polygon([tuple(p1 - t * w * 0.42), tuple(p1 + t * w * 0.42), tuple(p1 + a * h + t * w * 0.62),
                    tuple(p1 + a * h * 0.55 - t * w * 0.42)]).buffer(0)


# ---------------------------------------------------------------------------------------------
# hair: the mane and the tail
# ---------------------------------------------------------------------------------------------
def mane_band(crest, n, depth, sweep, bulge=0.3, inside=1, tip_back=0.25):
    """A mane falling from the crest in n flame-shaped locks, as ONE band split by partings (no overlaps, so
    no slivers). crest: points poll -> withers along the outline (the band lies on the `inside` of it: +1 =
    right of the direction of travel on the page). Each lock is rooted on its own stretch of the crest, which
    it bulges `bulge` past (a tuft), and runs down and back to a pointed tip `depth` in, `sweep` further
    toward the withers. Returns (band, [partings], [locks poll first])."""
    C = LineString(catmull(crest, n=12))
    L = C.length
    p_end, t_end = _frame_along(C, L)

    def P(s):
        if s <= L:
            return _frame_along(C, s)
        return p_end + t_end * (s - L), t_end

    nin = lambda t: np.array([t[1], -t[0]]) * inside
    step = L / n
    a = [i * step for i in range(n + 1)]
    outer = []
    for i in range(n):
        for tt in np.linspace(0, 1, 9)[:-1]:
            p, t = P(a[i] + tt * step)
            outer.append(tuple(p - nin(t) * bulge * np.sin(np.pi * tt) ** 0.8))
    outer.append(tuple(P(L)[0]))
    # inner edge, withers -> poll: valley v_{i+1}, tip_i (just before it, deepest), ... valley v_0 at the poll
    val, tips = [], []
    for i in range(n + 1):
        p, t = P(a[i] + sweep)
        val.append(p + nin(t) * depth * (0.38 if 0 < i < n else 0.0) if i < n else p + nin(t) * depth * 0.3)
    for i in range(n):
        p, t = P(a[i + 1] + sweep - tip_back * step)
        tips.append(p + nin(t) * depth)
    p0, t0 = P(0.0)
    inner = [tuple(val[n])]
    for i in reversed(range(n)):
        inner += [tuple(tips[i]), tuple(val[i])]
    inner[-1] = tuple(p0 + nin(t0) * 0.15)
    band = Polygon(outer + list(catmull(inner, n=6))[1:]).buffer(0.06).buffer(-0.06)
    band = biggest(band.buffer(0))
    partings = []
    for i in range(1, n):
        c_, t_ = P(a[i])
        partings.append(LineString(catmull([tuple(c_ - nin(t_) * (bulge + 0.4)), tuple(c_ + nin(t_) * 0.15),
                                            tuple((c_ + val[i]) / 2 + nin(t_) * 0.1 + t_ * 0.15), tuple(val[i])], n=8)))
    pieces = polys(band.difference(unary_union([pt.buffer(0.01) for pt in partings])))
    pieces = sorted(pieces, key=lambda g: C.project(g.representative_point()))
    return band, partings, pieces


def flying_locks(crest, roots, length, lift, width, curl=0.25):
    """A mane streaming back off the crest in the wind: one flame-shaped lock per root (fractions along the crest,
    poll -> withers). Each is rooted inside the neck and sweeps `length` back along the crest and `lift` out from
    it to a free point, curling up at the end. Locks nearer the poll lie in front. Returns [lock shapes]."""
    C = LineString(catmull(crest, n=12))
    shapes = []
    for f in roots:
        p, t = _frame_along(C, f * C.length)
        out = np.array([t[1], -t[0]])                     # left of poll -> withers on the page = away from the neck
        if out[1] > 0:
            out = -out
        pts = [p - out * 0.5, p + t * length * 0.35 + out * lift * 0.45, p + t * length * 0.75 + out * lift * 0.85,
               p + t * length + out * (lift + curl)]
        shapes.append(blade([tuple(q) for q in pts], [width, width * 0.95, width * 0.6, 0.0]))
    return shapes


def plume(cl_pts, widths, n, tips, curl=0.0, notch=0.1, fan=0.0):
    """A flowing tail: ONE plume along a centreline (root -> end), its end parted into n pointed locks, split
    lengthwise by partings that run from the notches between the tips back to the root, where they close up on
    the centreline (so no lead end is left loose and no lock is a sliver). tips: where (0..1 of the plume) each
    lock ends, from the right of the direction of travel to the left (page); curl bends the ends to the left.
    Returns (union, [partings], [locks])."""
    c = catmull(cl_pts, n=16)
    seg = np.diff(c, axis=0)
    c = c[np.r_[True, np.linalg.norm(seg, axis=1) > 1e-9]]
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[t[:, 1], -t[:, 0]]                    # left of the direction of travel on the page (y down)
    sl = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    sl /= sl[-1]
    w = np.interp(sl, np.linspace(0, 1, len(widths)), widths)
    bend = curl * np.clip((sl - 0.55) / 0.45, 0, 1) ** 2

    def at(s_, f):
        """Point at length fraction s_ and width fraction f (-1 right edge .. +1 left edge)."""
        i = min(int(np.searchsorted(sl, s_)), len(sl) - 1)
        spread = 1.0 + fan * max(0.0, (s_ - 0.6) / 0.4) ** 1.5
        return c[i] + nrm[i] * (f * spread * w[i] / 2 + bend[i])

    fs = [(j + 0.5) / n * 2 - 1 for j in range(n)]               # lock centres across the plume
    gaps = [j / n * 2 - 1 for j in range(1, n)]                    # partings between locks
    end_min = min(tips)
    m = sl <= end_min - notch
    right = [tuple(at(x, -1.0)) for x in sl[m]]
    left = [tuple(at(x, 1.0)) for x in sl[m]][::-1]
    zig = []
    for j in range(n):
        zig.append(tuple(at(tips[j], fs[j] * 0.85)))
        if j < n - 1:
            zig.append(tuple(at(end_min - notch, gaps[j])))
    union = Polygon(right + zig + left).buffer(0)
    partings = []
    for j, g in enumerate(gaps):
        pts = [tuple(at(x, g * (x / 0.35) ** 0.7 if x < 0.35 else g)) for x in np.linspace(0.0, end_min - notch, 24)]
        partings.append(LineString(pts))
    pieces = polys(union.difference(unary_union([pt.buffer(0.01) for pt in partings])))
    return union, partings, pieces


# ---------------------------------------------------------------------------------------------
# the saddle: in a frame along the back (s toward the withers, h up, away from the body)
# ---------------------------------------------------------------------------------------------
SADDLE = [(-1.9, -0.35), (-2.0, 0.6), (-1.75, 1.05), (-1.4, 0.62), (-0.7, 0.32), (0.5, 0.32), (1.25, 0.5),
          (1.6, 0.88), (1.9, 0.55), (1.85, -0.35)]
CLOTH = [(-3.0, 0.12), (3.0, 0.12), (3.0, -1.9), (2.35, -2.85), (0.0, -3.2), (-2.35, -2.85), (-3.0, -1.9)]


# ---------------------------------------------------------------------------------------------
# poses (mm on the coin, facing right)
# ---------------------------------------------------------------------------------------------
POSES = {
    # FRONT: rearing on the road to Damascus: the body tipped up, the neck rising, the head tucked in, the
    # forelegs folded up under the chest, the hind legs bent under her, the tail falling to the road
    "rear": dict(
        head=((27.1, 11.15), -44.0),
        head_k=1.1,
        under_n=6,
        # ONE outline from the throat round to the poll: throat -> breast -> chest -> belly -> flank -> stifle |
        # back of the gaskin -> buttock -> croup -> back -> withers -> crest -> nape
        body=[(28.42, 15.3), (28.55, 16.1), (28.85, 17.0), (29.05, 18.1), (28.95, 19.0), (28.5, 19.7),
              (27.1, 20.45), (25.9, 21.6), (24.5, 22.75), (23.1, 23.65), (22.0, 24.45), (21.45, 25.4),
              (19.85, 26.3), (18.25, 25.6), (17.35, 24.2), (17.0, 22.6), (17.3, 21.15), (18.2, 20.0),
              (19.4, 18.95), (20.55, 17.6), (21.5, 16.55), (22.5, 15.4), (23.5, 14.1),
              (24.5, 12.8), (25.5, 11.7), (26.5, 10.9)],
        ears={"near": (112.0, 1.6, 0.95, 0.12), "far": (100.0, 1.5, 0.9, 0.12)},
        legs={
            # hind legs under her, taking her weight: gaskin back to the hock -> cannon -> fetlock -> hoof
            "hind_near": dict(joints=[(20.0, 24.3), (19.65, 25.9), (18.95, 27.25), (19.05, 27.8), (19.75, 29.3),
                                      (20.25, 29.8)],
                              widths=[3.0, 2.0, 1.4, 1.15, 1.05, 1.0], stand=((19.95, 30.45), (21.5, 30.45))),
            "hind_far": dict(joints=[(21.7, 24.0), (21.85, 25.7), (21.35, 27.0), (21.5, 27.55), (22.4, 29.25),
                                     (22.9, 29.75)],
                             widths=[2.4, 1.75, 1.32, 1.1, 1.02, 0.98], stand=((22.6, 30.45), (24.15, 30.45))),
            # forelegs pawing the air: elbow -> forearm forward and up -> knee bent hard -> cannon hanging -> hoof
            "fore_near": dict(joints=[(26.3, 20.1), (28.45, 18.85), (29.95, 18.05), (30.45, 18.95), (30.35, 20.35),
                                      (30.15, 21.0)],
                              widths=[2.05, 1.55, 1.25, 1.08, 1.0, 1.05], toe=1),
            "fore_far": dict(joints=[(26.2, 21.0), (27.75, 20.75), (29.15, 20.65), (29.3, 21.75), (28.85, 23.0),
                                     (28.6, 23.55)],
                             widths=[1.85, 1.42, 1.15, 1.02, 0.96, 1.0], toe=1),
        },
        # the tail: one plume from the high dock, flung out behind her
        tail=dict(cl=[(18.3, 21.0), (17.3, 21.2), (16.4, 22.2), (15.85, 23.8), (15.55, 25.6), (15.1, 27.3),
                      (14.2, 28.6)],
                  widths=[1.2, 1.7, 2.1, 2.4, 2.5, 2.3, 1.8], n=3, tips=[0.85, 1.0, 0.92], curl=0.6),
        # the mane falls in long flame-shaped locks from the crest down the near side of the neck
        mane=dict(crest=[(26.55, 10.9), (25.5, 11.7), (24.5, 12.8), (23.5, 14.1), (22.5, 15.4), (21.5, 16.55)],
                  n=4, depth=1.7, sweep=2.5, bulge=0.25),
        saddle=((19.75, 18.97), 44.0),
        # the shoulder (from the withers down to the forearm) and the haunch (from the croup to the stifle)
        shoulder=[(21.7, 15.7), (23.1, 17.5), (24.8, 18.9), (26.4, 20.0), (27.6, 21.0)],
        haunch=[(18.6, 18.9), (19.9, 20.7), (20.9, 22.6), (21.5, 24.4), (21.8, 25.6)],
        hair={"neck": (-0.45, 0.9), "barrel": (-0.8, 0.6), "haunch": (-0.35, 0.95)},
    ),
    # REVERSE: the white horse of the Apocalypse, airborne: leaping at full stretch through the opened heavens,
    # the neck reaching forward, the forelegs tucked up under the chest, the hind legs trailing out behind, the
    # tail and mane streaming back
    "gallop": dict(
        head=((26.2, 14.0), -42.0),
        head_k=1.1,
        under_n=6,
        # ONE outline from the throat: breast -> chest -> belly -> flank -> stifle | thigh -> buttock -> croup ->
        # back -> withers -> crest -> nape
        body=[(27.55, 18.85), (27.45, 20.05), (27.6, 21.3), (27.35, 22.55), (26.6, 23.6), (25.3, 24.35),
              (23.4, 24.85), (21.2, 25.05), (19.1, 25.0), (17.5, 24.8), (16.2, 25.2), (15.1, 25.9),
              (14.0, 25.55), (13.5, 24.4), (13.5, 23.05), (14.05, 21.85), (15.15, 21.1), (16.75, 20.8),
              (18.45, 21.0), (20.15, 20.8), (21.55, 20.0), (22.5, 18.8), (23.4, 17.35), (24.35, 15.9),
              (25.3, 14.75)],
        ears={"near": (96.0, 1.6, 0.95, 0.12), "far": (93.0, 1.45, 0.9, 0.12)},
        legs={
            # forelegs tucked up under the chest: elbow -> forearm forward and down -> knee -> cannon folded back
            "fore_near": dict(joints=[(26.1, 23.2), (27.2, 24.3), (28.2, 24.9), (29.05, 24.8), (29.8, 24.45),
                                      (30.25, 24.2)],
                              widths=[2.1, 1.55, 1.25, 1.08, 1.0, 1.05], toe=1),
            "fore_far": dict(joints=[(23.25, 23.6), (23.85, 24.95), (24.15, 26.1), (23.4, 26.55), (22.15, 26.75),
                                     (21.45, 26.8)],
                             widths=[1.9, 1.45, 1.15, 1.02, 0.96, 1.0], toe=-1),
            # hind legs trailing out behind: stifle -> gaskin back -> hock -> cannon -> fetlock -> hoof, sole up
            "hind_near": dict(joints=[(16.0, 24.1), (14.45, 26.05), (12.6, 27.05), (12.05, 27.15), (9.8, 26.95),
                                      (8.95, 26.75)],
                              widths=[3.2, 1.95, 1.35, 1.15, 1.02, 1.02], toe=-1),
            "hind_far": dict(joints=[(17.7, 23.9), (16.1, 26.55), (14.5, 27.8), (13.95, 27.95), (11.75, 28.3),
                                     (10.95, 28.35)],
                             widths=[2.4, 1.75, 1.3, 1.1, 1.0, 1.0], toe=-1),
        },
        # the tail streams out behind her, below the line of her back, its locks parting at the end
        tail=dict(cl=[(14.45, 21.75), (13.0, 22.05), (11.35, 22.75), (9.8, 23.6), (8.3, 24.25), (6.8, 24.45)],
                  widths=[1.3, 1.9, 2.35, 2.45, 2.3, 1.9], n=3, tips=[0.88, 1.0, 0.8], curl=0.45, fan=0.45),
        # the mane flies back off the crest
        # (flying: it streams up and back off the crest in the wind of her running)
        mane=dict(crest=[(25.85, 14.2), (25.05, 15.05), (24.15, 16.3), (23.45, 17.35)],
                  n=3, depth=1.45, sweep=2.4, bulge=0.6,
                  flying=dict(roots=[0.14, 0.47, 0.8], length=3.2, lift=1.0, width=1.25, curl=0.45)),
        saddle=((17.55, 21.0), 0.0),
        girth=[(1.3, -2.3), (3.6, -7.0)],
        shoulder=[(22.7, 16.6), (23.4, 18.1), (24.2, 19.9), (25.3, 21.6), (26.2, 22.9), (26.8, 24.3)],
        haunch=[(16.5, 20.35), (17.4, 22.0), (17.7, 23.6), (17.4, 24.9), (17.0, 26.0)],
        hair={"neck": (-0.7, 0.75), "barrel": (-1.0, 0.1), "haunch": (-0.6, 0.8)},
    ),
}


def horse(pose_name, eye="shut"):
    """Build the mare in a pose (facing right). Returns a dict: parts (sil), leads, eyes, details, the pieces
    used for roles, and role(pt) -> one of hp_face, hp_jowl, hp_muzzle, hp_neck, hp_shoulder, hp_barrel,
    hp_haunch, hp_cloth, hp_saddle, hp_leg, hp_leg_far, hp_mane_a/b, hp_tail_a/b, hp_ear_far."""
    P = POSES[pose_name]
    H = Frame(*P["head"], P.get("head_k", 1.0))
    top = H.pts(HEAD_TOP)
    under = H.pts(HEAD_UNDER[:P.get("under_n", len(HEAD_UNDER))])
    body = smooth(under + P["body"] + top[1:-1], n=12)

    E = P["ears"]
    ear_near = ear_shape(H(*EAR_ROOTS["near"]), *E["near"])
    ear_far = ear_shape(H(*EAR_ROOTS["far"]), *E["far"])

    legs, hooves = {}, {}
    for name, spec in P["legs"].items():
        g = limb(spec["joints"], spec["widths"])
        hf = hoof_stand(*spec["stand"]) if "stand" in spec else hoof_end(spec["joints"], toe=spec.get("toe", 1))
        legs[name] = unary_union([g, hf]).buffer(0.15).buffer(-0.15)
        hooves[name] = hf.intersection(legs[name])
    near_names = [k for k in legs if k.endswith("near")]
    far_names = [k for k in legs if k.endswith("far")]
    near = unary_union([legs[k] for k in near_names])
    far = unary_union([legs[k] for k in far_names])

    TL = P["tail"]
    tail, tail_partings, tail_vis = plume(TL["cl"], TL["widths"], TL["n"], TL["tips"], TL.get("curl", 0.0),
                                          fan=TL.get("fan", 0.0))
    M = P["mane"]
    if "flying" in M:
        # a flying mane streams off the crest: its locks are glass outside the neck, their roots on the crest line
        F = M["flying"]
        shapes = flying_locks(M["crest"], F["roots"], F["length"], F["lift"], F["width"], F.get("curl", 0.25))
        mane_vis, mane_partings = [], []
        head_ears = unary_union([body, ear_near.buffer(0.05), ear_far.buffer(0.05)])
        for i, g in enumerate(shapes):
            v = g.difference(head_ears)
            if i:
                v = v.difference(unary_union(shapes[:i]))
            mane_vis += [q for q in polys(v.buffer(0)) if q.area > 0.05]
        mane = unary_union(mane_vis).buffer(0.01).buffer(-0.01)
    else:
        mane, mane_partings, mane_vis = mane_band(M["crest"], M["n"], M["depth"], M["sweep"], M.get("bulge", 0.3),
                                                  inside=M.get("inside", 1))

    SF = Frame(*P["saddle"], P.get("saddle_k", 0.9))
    saddle = smooth(SF.pts(SADDLE), n=8)
    cloth = smooth(SF.pts(CLOTH), n=8).intersection(body)

    sil = unary_union([body, ear_near, ear_far, tail, mane, saddle] + list(legs.values()))
    sil = sil.buffer(0.05).buffer(-0.05)
    sil = unary_union([Polygon(p.exterior) for p in polys(sil)]).buffer(0)
    edge = sil.exterior.buffer(0.04)
    inner = body.buffer(-0.05)

    # ---------------- leads ----------------
    leads = []
    # legs: near legs in front of the body, far legs behind it and behind the near legs
    for k in near_names:
        leads.append(legs[k].exterior.difference(inner).difference(edge))
        leads.append(body.exterior.intersection(legs[k].buffer(0.05)).difference(edge))
    for k in far_names:
        leads.append(legs[k].exterior.difference(inner).difference(near.buffer(0.02)).difference(edge))
        leads.append(body.exterior.intersection(legs[k].buffer(0.05)).difference(near.buffer(0.02)).difference(edge))
    for k, hf in hooves.items():                         # the coronet: the hoof is its own dark piece, etched solid
        hv = hf.buffer(0.01)
        hide = near.buffer(0.02) if k in far_names else Polygon()
        leads.append(hv.exterior.intersection(legs[k].buffer(-0.03)).difference(hide))
        x0, y0, x1, y1 = hf.bounds
        for yy in np.arange(y0 + 0.06, y1, 0.16):
            leads.append(LineString([(x0 - 1, yy), (x1 + 1, yy)]).intersection(hf.intersection(legs[k]).buffer(-0.005)).difference(hide))
    # tail and mane: their locks
    leads += [tail.exterior.difference(edge)] + [pt.intersection(tail) for pt in tail_partings]
    if "flying" in M:
        leads += [LineString(g.exterior.coords) for g in mane_vis]      # (whole rings: no stubs at the outline)
    else:
        leads += [mane.exterior.difference(edge)] + [pt.intersection(mane) for pt in mane_partings]
    leads = [l.difference(tail.buffer(-0.03)) if not tail.buffer(0.05).contains(l) else l for l in leads]
    # (the ears are glass of a piece with the face: no lead across their roots)
    # the shoulder and the haunch
    body_only = body.difference(mane.buffer(0.02))
    shoulder_line = cl(P["shoulder"], n=10)
    haunch_line = cl(P["haunch"], n=10)
    leads += [shoulder_line.intersection(body_only), haunch_line.intersection(body_only)]
    if "neck_line" in P:
        # it runs on past the shoulder line and is cut there, so it ends exactly on it
        neck_line = cl(P["neck_line"], n=10)
        cut = side_of(shoulder_line, 0.75, 0.65)
        leads.append(neck_line.intersection(body_only).intersection(cut))
    # the saddle and its cloth (in front of the shoulder and haunch lines)
    saddle = saddle.difference(mane.buffer(0.02))
    cloth = cloth.difference(mane.buffer(0.02))
    sc = unary_union([saddle, cloth])
    leads = [l.difference(sc.buffer(-0.03)) if not mane.buffer(0.05).contains(l) else l for l in leads]
    leads += [saddle.exterior.difference(edge), cloth.exterior.difference(saddle.buffer(-0.02)).difference(edge)]
    # the saddle is dark leather, etched solid: leads along it, close enough to merge, each ending on its outline
    for hh in np.arange(-0.3, 1.05, 0.2):
        leads.append(LineString(SF.pts([(-3.0, hh), (3.0, hh)])).intersection(saddle.buffer(-0.01)))
    girth = LineString(SF.pts(P.get("girth", [(0.55, -2.2), (0.75, -9.0)]))).intersection(body).difference(cloth.buffer(-0.02))
    leads += strap(girth.difference(sc.buffer(-0.02)) if not girth.is_empty else girth)
    # the bridle: the cheekpiece and noseband are straps (two leads that merge)
    head_zone = smooth(H.pts(HEAD_TOP[1:] + HEAD_UNDER[:6] + JOWL[1:]), n=10).buffer(0.05)
    head_body = body.intersection(head_zone)
    jowl_line = cl(H.pts(JOWL), n=8)
    if P.get("under_n", 99) <= 6:
        leads.append(jowl_line.intersection(body.buffer(-0.02)).difference(mane.buffer(0.02)))
    cheek = cl(H.pts(CHEEK), n=8)
    nose = cl(H.pts(NOSEBAND), n=8)
    for ln in strap(cheek):
        leads.append(ln.intersection(sil).difference(mane.buffer(-0.02)))
    for ln in strap(nose):
        leads.append(ln.intersection(head_body.buffer(-0.02)))
    bit = Point(*H(*BIT)).buffer(0.26)
    if "rein" in P:
        rein = cl([H(*BIT)] + P["rein"][1:], n=10)
        for ln in strap(rein, 0.22):
            leads.append(ln.difference(bit).intersection(sil))

    # ---------------- zones for roles ----------------
    face_zone = side_of(cheek, *(-H.u * 0 + H.n)).intersection(side_of(nose, *(-H.u)))
    muzzle_zone = side_of(nose, *H.u)
    neck_zone = side_of(shoulder_line, -0.6, -0.8)
    haunch_zone = side_of(haunch_line, -0.75, 0.65)
    legs_only = unary_union(list(legs.values())).difference(body.buffer(-0.1))

    def role(pt):
        if any(h.buffer(0.03).contains(pt) for h in hooves.values()):
            return "hp_hoof"
        for i, g in enumerate(tail_vis):
            if g.buffer(0.02).contains(pt):
                return "hp_tail_a" if i % 2 == 0 else "hp_tail_b"
        for i, g in enumerate(mane_vis):
            if g.buffer(0.02).contains(pt):
                return "hp_mane_a" if i % 2 == 0 else "hp_mane_b"
        if ear_far.buffer(0.02).contains(pt) and not body.contains(pt) and not ear_near.contains(pt):
            return "hp_ear_far"
        if saddle.buffer(0.02).contains(pt):
            return "hp_saddle"
        if cloth.buffer(0.02).contains(pt):
            return "hp_cloth"
        if legs_only.contains(pt) and far.contains(pt) and not near.contains(pt):
            return "hp_leg_far"
        if legs_only.contains(pt):
            return "hp_leg"
        if head_zone.contains(pt) or ear_near.contains(pt):
            if muzzle_zone.contains(pt):
                return "hp_muzzle"
            if face_zone.contains(pt) or ear_near.contains(pt):
                return "hp_face"
            return "hp_jowl"
        if neck_zone.contains(pt):
            return "hp_neck"
        if haunch_zone.contains(pt):
            return "hp_haunch"
        return "hp_barrel"

    eyes, details = [], [cl(H.pts(NOSTRIL), n=6), cl(H.pts(MOUTH), n=6)]
    if eye == "shut":
        # shut tight: the lid pressed down in a bold dark crescent (a closed lead, so it etches solid), with two
        # creases of effort above it
        e0, e1 = EYE
        # the lid: a long thin arc, sagging (a closed lead, so it etches as one solid stroke), lashes hanging
        # from it and two creases of effort above
        arc = [(e0 - 0.6, e1 + 0.12), (e0 - 0.3, e1 - 0.1), (e0, e1 - 0.16), (e0 + 0.3, e1 - 0.1), (e0 + 0.6, e1 + 0.12)]
        lid = Polygon(list(cl(H.pts(arc), n=6).coords) +
                      list(cl(H.pts([(x, y + 0.07 * (1 - abs(x - e0) / 0.6)) for x, y in arc[::-1]]), n=6).coords)).buffer(0)
        leads.append(lid.exterior)
        for x in (e0 - 0.3, e0, e0 + 0.3):
            y = e1 - 0.16 + 0.06 * (abs(x - e0) / 0.3) ** 2
            details.append(LineString(H.pts([(x, y - 0.12), (x + 0.05, y - 0.38)])))
        details += [cl(H.pts([(e0 - 0.42, e1 + 0.34), (e0, e1 + 0.24), (e0 + 0.42, e1 + 0.34)]), n=6)]
    else:
        eyes = [(H(*EYE), 0.27)]
    return dict(hair=P.get("hair", {}), H=H, body=body, sil=sil, legs=legs, hooves=hooves, near=near, far=far, tail=tail, mane=mane,
                tail_vis=tail_vis, mane_vis=mane_vis, ear_near=ear_near, ear_far=ear_far, saddle=saddle,
                cloth=cloth, bit=bit, leads=[l for l in leads if not l.is_empty], eyes=eyes, details=details,
                role=role, muzzle_zone=muzzle_zone.intersection(body))


def place(D, k=1.0, off=(0.0, 0.0), mirror=False, x0=17.5, rot=0.0, pivot=(17.5, 21.0)):
    """Map a built horse: turn it by rot degrees about pivot (negative = nose up for a horse facing right, y down),
    scale by k about the origin, optionally mirror about x = x0, then shift by off.
    Returns a new dict; its role(pt) takes points in the new frame."""
    sx = -k if mirror else k
    ox = off[0] + (2 * x0 if mirror else 0.0)
    th = np.radians(rot)
    cr, sr = np.cos(th), np.sin(th)
    px, py = pivot
    # the rotation (x' = px + cr*(x-px) - sr*(y-py), y' = py + sr*(x-px) + cr*(y-py)), then the scale/mirror/offset
    R = np.array([[cr, -sr], [sr, cr]])
    A = np.diag([sx, k]) @ R
    t = np.diag([sx, k]) @ (np.array([px, py]) - R @ np.array([px, py])) + np.array([ox, off[1]])
    a = [A[0, 0], A[0, 1], A[1, 0], A[1, 1], t[0], t[1]]
    Ainv = np.linalg.inv(A)
    f = lambda g: affinity.affine_transform(g, a)
    fp = lambda p: tuple(A @ np.asarray(p, float) + t)
    inv = lambda p: Point(*(Ainv @ (np.array([p.x, p.y]) - t)))
    R = {}
    for key, v in D.items():
        if key in ("leads", "details", "tail_vis", "mane_vis"):
            R[key] = [f(g) for g in v if not g.is_empty]
        elif key == "eyes":
            R[key] = [(fp(c), r * k) for c, r in v]
        elif key in ("legs", "hooves"):
            R[key] = {n: f(g) for n, g in v.items()}
        elif key == "role":
            R[key] = (lambda role: (lambda pt: role(inv(pt))))(v)
        elif key == "hair":
            R[key] = {z: tuple(np.diag([np.sign(sx), 1.0]) @ (np.array([[cr, -sr], [sr, cr]]) @ np.asarray(d, float)))
                      for z, d in v.items()}
        elif key == "H":
            R["Hp"] = lambda s, h, H=v: fp(H(s, h))
        elif hasattr(v, "geom_type"):
            R[key] = f(v)
    R["k"], R["mirror"], R["fp"], R["f"] = k, mirror, fp, f
    return R


# ---------------------------------------------------------------------------------------------
# painters (mm)
# ---------------------------------------------------------------------------------------------
def hatch(reg, pitch, angle, minlen=0.15):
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
    return [g for g in out if g.length > minlen]


def dots(reg, pitch=0.55, r=0.08, inset=0.18):
    reg = reg.buffer(-inset)
    out = []
    if reg.is_empty:
        return out
    x0, y0, x1, y1 = reg.bounds
    for j, y in enumerate(np.arange(y0, y1, pitch * 0.866)):
        for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
            if reg.contains(Point(x, y)):
                out.append(LineString(Point(x, y).buffer(r, 8).exterior.coords))
    return out


def solid(g, step=0.045):
    """Fill a small shape with nested lines so it etches solid (mm)."""
    out, g = [], g.buffer(-0.03)
    while not g.is_empty:
        out += [LineString(p.exterior.coords) for p in polys(g)]
        g = g.buffer(-step)
    return out


def strands(reg, spine, pitch=0.32, minlen=0.4):
    """Hair: lines running along a lock, parallel to its spine (an open line), clipped to the pane."""
    if reg.is_empty or spine.length < 0.2:
        return []
    out = []
    for d in np.arange(-3.0, 3.0 + 1e-9, pitch):
        try:
            off = spine.offset_curve(d)
        except Exception:
            continue
        out += flat(off.intersection(reg))
    return [g for g in out if g.length > minlen]


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12):
    """Short hair strokes on a staggered grid, all lying along d (mm)."""
    if reg is None or reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    out = []
    d = np.asarray(d, float) / np.linalg.norm(d)
    sd = np.array([-d[1], d[0]])
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pb)):
        for x in np.arange(x0 - 0.5 + (pa / 2 if j % 2 else 0), x1 + 0.5, pa):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            ln = length * rng.uniform(0.85, 1.15)
            b = rng.uniform(-curl, curl)
            out += flat(LineString([p + d * ln * t + sd * b * t * t for t in np.linspace(0, 1, 6)]).intersection(reg))
    return [g for g in out if g.length > 0.15]


def lock_spine(piece):
    """The spine of a lock-shaped pane: from the middle of its widest end to its farthest point (a tip)."""
    ring = np.asarray(piece.exterior.coords)
    c = np.array(piece.centroid.coords[0])
    far1 = ring[np.argmax(np.linalg.norm(ring - c, axis=1))]
    far2 = ring[np.argmax(np.linalg.norm(ring - far1, axis=1))]
    pts = [far2 + (far1 - far2) * t for t in np.linspace(-0.2, 1.2, 3)]
    mid = np.array(piece.representative_point().coords[0])
    return LineString(catmull([tuple(pts[0]), tuple(mid), tuple(pts[-1])], n=10))


def horse_textures(D, coat="dapple", seed=7):
    """Painted glass for the mare's panes (mm), for a placed horse D.
    coat="dapple": the dapple-grey of the road to Damascus (rings on the body, the legs a darker grey);
    coat="white": the white horse of the Apocalypse (clear glass, a few lines of modelling only)."""
    def T(ctx, g):
        return ctx.T(g)

    light = np.array([-0.6, -0.8])

    def shade(pane, depth=0.9, pitch=0.3, angle=-35.0):
        """Grisaille shading on the side of a pane away from the light (upper left)."""
        away = pane.difference(affinity.translate(pane, light[0] * depth, light[1] * depth)).buffer(-0.12)
        return hatch(away, pitch, angle) if not away.is_empty else []

    hair = D.get("hair", {})

    def coat_for(zone):
        def f(pane, ctx):
            if coat == "dapple":
                d = hair.get(zone, (-0.8, 0.6))
                reg = pane.buffer(-0.2)
                sh = pane.difference(affinity.translate(pane, light[0] * 1.0, light[1] * 1.0)).buffer(-0.12)
                lines = strokes(reg.difference(sh.buffer(0.1)), d, 0.75, 0.62, 0.42, int(10 * pane.area) % 97,
                                curl=0.06, jitter=0.1)
                return lines + (hatch(sh, 0.3, -35) if not sh.is_empty else [])
            # white: the same hair, sparser, and the shading on the side away from the light
            d = hair.get(zone, (-0.8, 0.6))
            reg = pane.buffer(-0.25)
            sh = pane.difference(affinity.translate(pane, light[0] * 1.0, light[1] * 1.0)).buffer(-0.12)
            lines = strokes(reg.difference(sh.buffer(0.15)), d, 1.15, 0.95, 0.36, int(10 * pane.area) % 97,
                            curl=0.05, jitter=0.12)
            return lines + (hatch(sh, 0.32, -35) if not sh.is_empty else [])
        return f

    def leg(pane, ctx):
        if coat == "dapple":
            return hatch(pane.buffer(-0.1), 0.36, 75)
        return []

    def leg_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.3, 60)

    def dark(pane, ctx):
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.28, 45) + hatch(reg, 0.28, -45)

    def hoof(pane, ctx):
        return solid(pane.buffer(0.05))

    def hair_light(pane, ctx):
        return strands(pane.buffer(-0.14), lock_spine(pane), 0.42)

    def hair_dark(pane, ctx):
        return strands(pane.buffer(-0.1), lock_spine(pane), 0.22)

    def face(pane, ctx):
        return []

    def muzzle(pane, ctx):
        """The dark skin of a grey's muzzle: fine stipple."""
        return dots(pane, 0.36, 0.06, 0.14)

    def jowl(pane, ctx):
        return []

    def saddle(pane, ctx):
        return []

    def cloth(pane, ctx):
        """The saddle cloth: blue, edged with a row of gold dots."""
        ring = pane.buffer(-0.3)
        out = []
        for g in flat(ring.boundary) if not ring.is_empty else []:
            for d in np.arange(0.2, g.length, 0.42):
                p = g.interpolate(d)
                out.append(LineString(p.buffer(0.08, 8).exterior.coords))
        return out + hatch(pane.buffer(-0.55), 0.4, 0)

    return {"hp_barrel": coat_for("barrel"), "hp_haunch": coat_for("haunch"), "hp_shoulder": coat_for("barrel"),
            "hp_neck": coat_for("neck"),
            "hp_leg": leg, "hp_leg_far": leg_far, "hp_hoof": hoof, "hp_ear_far": dark,
            "hp_mane_a": hair_light, "hp_mane_b": hair_light, "hp_tail_a": hair_light, "hp_tail_b": hair_dark,
            "hp_face": face, "hp_jowl": jowl, "hp_muzzle": muzzle, "hp_saddle": saddle, "hp_cloth": cloth}


# ---------------------------------------------------------------------------------------------
# scenery helpers
# ---------------------------------------------------------------------------------------------
def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=(), pinch=0.0, pinch_near=None):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold every
    piece thinner than min_w (or smaller than min_area, mm^2) into the neighbour it shares the longest edge with
    (preferring the same role), so no sliver of glass is left. Pieces whose role is in `hard` keep their shape.
    (After _hubert_stag_common.py: the pieces are cut straight from `avail` and never snapped to a grid.)"""
    items, covered = [], None
    for r in reversed(regions):
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = vis.buffer(0)
        covered = r["poly"] if covered is None else unary_union([covered, r["poly"]])
        for p in polys(vis):
            if p.area > 0.005:
                items.append([p, r["role"], r.get("leads", []), r.get("lead_mm")])

    # split pieces at pinches the leads will close up (a pocket joined by a neck narrower than `pinch` would
    # come out as its own sliver of glass): the pocket becomes its own (small) piece and is folded away below
    if pinch:
        split = []
        for it in items:
            p = it[0]
            opened = p.buffer(-pinch / 2).buffer(pinch / 2).intersection(p)
            comps = polys(opened)
            if not comps:
                split.append(it)
                continue
            rest = p.difference(opened.buffer(0.005)).buffer(0)
            cores = list(comps)
            loose = []
            for q in polys(rest):
                if q.area <= 0.003:
                    continue
                if q.area > 0.12 and not q.buffer(-0.08).is_empty and (pinch_near is None or q.distance(pinch_near) < 0.05):
                    loose.append(q)                    # a pocket: its own piece, folded away below
                    continue
                best = max(range(len(cores)), key=lambda j: cores[j].buffer(0.02).intersection(q.buffer(0.02)).area)
                cores[best] = unary_union([cores[best], q.buffer(0.01)]).intersection(p).buffer(0)
            for q in cores + loose:
                for qq in polys(q):
                    split.append([qq, it[1], it[2], it[3]])
        items = split

    def small(p):
        return p.area < min_area or p.buffer(-min_w / 2).is_empty

    changed = True
    while changed:
        changed = False
        for i, (p, role, _, _) in enumerate(items):
            if role in hard or not small(p):
                continue
            best, bj = 0.0, None
            for j, (q, r2, _, _) in enumerate(items):
                if j == i or r2 in hard:
                    continue
                shared = p.buffer(0.03).intersection(q.buffer(0.03)).area
                if r2 == role:
                    shared *= 3.0
                if shared > best:
                    best, bj = shared, j
            if bj is None or best < 1e-4:
                continue
            hard_g = unary_union([q for q, r_, _, _ in items if r_ in hard]) if hard else Polygon()
            items[bj][0] = unary_union([items[bj][0], p.buffer(0.03)]).intersection(avail).difference(hard_g).buffer(0)
            items[bj][2] = items[bj][2] + items[i][2]
            del items[i]
            changed = True
            break
    out = []
    for p, role, lds, lw in items:
        for pp in polys(p):
            if pp.area > 0.005:
                r = {"poly": pp, "role": role, "leads": lds}
                if lw:
                    r["lead_mm"] = lw
                out.append(r)
    return out


def fan_angles(region, apex, a_start, a_end, w_min=9.0, w_max=16.0, step=1.0, erode=0.0):
    """(After _sergius_dodo_common.py.) Angles (deg) of the edges of a fan of wedges from `apex` covering `region`
    from a_start to a_end, chosen to keep every piece the wedges cut out of the region fat (no slivers).
    erode > 0 scores the pieces as the leads will leave them (shrunk by about half a lead): an edge that only
    grazes a tip of the subject then shows up as a separate crumb, and is avoided."""
    GOOD = 0.9
    from shapely.prepared import prep
    region = region.buffer(0).simplify(0.01)
    pr = prep(region)
    grid = list(np.arange(a_start, a_end + 1e-6, step))
    if grid[-1] < a_end - 1e-6:
        grid.append(a_end)

    def wedge(a0, a1):
        return Polygon([tuple(apex)] + [tuple(apex + 60 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                        for a in np.linspace(a0, a1, 6)])

    cache = {}

    def score(i, j):
        if (i, j) not in cache:
            w = wedge(grid[i], grid[j])
            cost = 0.0
            if pr.intersects(w):
                g = region.intersection(w)
                for p in getattr(g, "geoms", [g]):
                    if p.geom_type == "Polygon" and not p.is_empty:
                        cost += max(0.0, GOOD - 2 * p.area / max(p.length, 1e-9)) ** 2
                if erode:
                    for p in polys(g.buffer(-erode)):
                        if p.area < 0.6:
                            cost += 1.0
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


def wedge(c, lo, hi, R=45.0):
    """A wedge from point c between two angles (degrees, y down)."""
    a = np.radians(np.linspace(lo, hi, 24))
    return Polygon([tuple(c)] + [tuple(np.asarray(c) + R * np.array([np.cos(t), np.sin(t)])) for t in a])
