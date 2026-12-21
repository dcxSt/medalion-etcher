"""Sergius the Dodo - the shared bird for both sides of the coin.

Both coins draw the same dodo from here, so he is the same character on each side: the huge
hooked beak (gold, its swollen hook dark), the bare face with a round eye under a feathered
blue cap, the plump pear of a body (scaly plumage above, a pale round belly below), and the
sturdy scaly legs. On the front he also has his curly tail tuft and an absurd stub of a wing.

dodo(pose) returns him in millimetres on the coin, facing right, y down:
  "run"    - the front: pelting along at full stride, leaning in, beak open, stub wing up.
  "ascend" - the reverse: standing upright, chest out, head thrown back, eye shut in bliss
             (the reverse gives him real wings: angel_wing()).
The head - beak, cap, eye, nape - is drawn in a head frame (origin mid beak-base, s toward the
beak tip, h toward the throat) shared by both poses; each pose places that frame and gives its
own body and limbs.

Also here: fringe() (a row of rounded feather ends), angel_wing() and fan_angles() (a
sliver-free fan of light shafts, the same as the rooster's).
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, tube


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
    """Local frame: s along the axis (tilted tilt_deg above +x), h at right angles to it (down when level)."""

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


def fan_wing(c, r, a0, a1, tips):
    """A stubby wing: a fan from its root c, its outer edge scalloped into rounded feather tips."""
    c = np.asarray(c, float)
    pts = [tuple(c)]
    edges = np.linspace(a0, a1, tips + 1)
    for e0, e1 in zip(edges[:-1], edges[1:]):
        for t in np.linspace(0, 1, 9)[:-1]:
            a = np.radians(e0 + (e1 - e0) * t)
            rr = r * (0.9 + 0.1 * np.sin(np.pi * t) ** 0.6)
            pts.append(tuple(c + rr * np.array([np.cos(a), np.sin(a)])))
    a = np.radians(a1)
    pts.append(tuple(c + r * 0.9 * np.array([np.cos(a), np.sin(a)])))
    return Polygon(pts).buffer(0.12).buffer(-0.12)


def _rot_about(pts, c, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(c, float)
    return [tuple(c + R @ (np.asarray(p, float) - c)) for p in pts]


# ---- the beak, in the head frame: origin mid beak-base, s toward the tip, h toward the throat ----
# upper mandible: deep at the base, slimmer along the culmen, then the dodo's swollen, knobbed hook that hangs
# well down over the tip of the lower one
BEAK_UP = [(-0.35, -1.7), (0.9, -1.75), (2.0, -1.55), (2.9, -1.45), (3.6, -1.58), (4.3, -1.5), (4.95, -1.0),
           (5.3, -0.2), (5.25, 0.65), (4.95, 1.35), (4.6, 1.75), (4.35, 1.4), (4.25, 0.85), (3.7, 0.3), (2.6, 0.05),
           (1.3, 0.1), (-0.35, 0.3)]
BEAK_LO = [(-0.35, 0.45), (1.3, 0.25), (2.6, 0.2), (3.6, 0.45), (3.9, 0.75), (3.7, 1.05), (2.5, 1.15), (1.2, 1.35),
           (-0.35, 1.55)]
HOOK_CUT = [(3.85, -2.2), (3.75, -0.7), (3.85, 0.2), (4.1, 2.0)]       # where the dark hook starts
GAPE = (-0.2, 0.42)
EYE = (-1.55, -0.6)


# the head's own outline (crown -> forehead -> beak base -> chin -> throat) and the nape, in the head frame, and
# the cap's and neck's leads: measured off the run pose (where they were drawn), so both poses share one head
HEAD_OUT = [(-4.11, -2.82), (-2.79, -3.2), (-1.5, -2.88), (-0.54, -2.13), (-0.04, -1.1), (0.1, 0.06), (-0.17, 1.24),
            (-0.96, 2.1), (-1.79, 2.61)]
NAPE = (-5.24, -2.18)
HOOD = [(0.36, -2.03), (-0.56, -1.73), (-1.61, -1.69), (-2.54, -1.18), (-2.9, -0.1), (-2.56, 1.17), (-1.76, 2.01),
        (-0.78, 2.41)]
NECK = [(-4.74, -3.1), (-4.44, -1.28), (-3.64, 0.66), (-2.47, 2.17), (-1.22, 3.19)]
LID = [(-2.0, -0.45), (-1.75, -0.8), (-1.3, -0.85), (-1.05, -0.55)]      # a shut, contented eye: an arch

POSES = {
    "run": dict(
        head=((21.65, 19.45), 3.0, 1.0),            # beak frame: aimed at the Ark's door
        gape_deg=13.0,                              # beak open: "wait!"
        # ONE outline, leaning into the run: crown -> forehead -> (beak) -> chin -> throat -> breast -> belly
        # -> rear -> rump (high) -> back -> nape
        outline=[(17.4, 16.85), (18.7, 16.4), (20.0, 16.65), (21.0, 17.35), (21.55, 18.35), (21.75, 19.5),
                 (21.55, 20.7), (20.8, 21.6), (20.0, 22.15), (19.8, 23.4), (19.4, 24.75), (18.1, 26.0),
                 (15.8, 26.7), (12.9, 26.6), (10.1, 25.8), (7.8, 24.3), (6.1, 22.2), (5.5, 19.8),
                 (6.0, 17.4), (7.4, 15.5), (9.4, 14.55), (11.6, 14.75), (13.6, 15.75), (15.2, 16.9),
                 (16.3, 17.55)],
        # the feathered hood: a cap over the crown that stops above the eye, and comes down behind the bare face
        hood=[(21.9, 17.4), (21.0, 17.75), (19.95, 17.85), (19.05, 18.4), (18.75, 19.5), (19.15, 20.75),
              (20.0, 21.55), (21.0, 21.9)],
        # where the head meets the body (the nape round to the throat)
        neck=[(16.75, 16.6), (17.15, 18.4), (18.05, 20.3), (19.3, 21.75), (20.6, 22.7)],
        # pale breast and belly (below) vs scaly plumage (above)
        flank=[(20.3, 23.9), (17.4, 22.55), (14.0, 21.3), (10.4, 20.55), (7.2, 20.2), (4.8, 20.2)],
        # the tuft of curly plumes on the rump: three soft lobes, curling over at the tips
        tail=[[(8.0, 15.9), (7.7, 14.4), (7.9, 13.1), (8.6, 12.45), (9.3, 12.75), (9.4, 13.55)],
              [(7.1, 16.3), (6.2, 15.0), (5.8, 13.7), (6.1, 12.75), (6.85, 12.5), (7.25, 13.15)],
              [(6.5, 17.3), (5.2, 16.55), (4.3, 15.75), (4.0, 14.8), (4.45, 14.1), (5.15, 14.3)]],
        tail_w=[1.25, 1.15, 1.05, 0.95, 0.8, 0.6],
        # the stub of a wing, flapping uselessly above the back
        # (a little fan from its root on the shoulder: centre, radius, from/to angle (deg, y down), feather tips)
        wing=dict(c=(12.5, 17.7), r=3.35, a0=188.0, a1=256.0, tips=3),
        # legs: a stout tapering shank (centreline, widths) and splayed toes; far leg (pushing off) first
        legs=[
            dict(shank=[(11.0, 25.3), (10.1, 26.3), (9.35, 27.2)], w=(1.65, 1.3),
                 toes=[[(9.35, 27.3), (8.45, 27.78), (7.65, 27.97)], [(9.3, 27.45), (8.9, 27.9), (8.5, 28.02)]]),
            dict(shank=[(15.9, 25.4), (16.8, 26.45), (17.5, 27.3)], w=(1.65, 1.3),
                 toes=[[(17.5, 27.4), (18.75, 27.85), (20.05, 28.0)], [(17.45, 27.5), (18.1, 27.92), (18.75, 28.03)],
                       [(17.35, 27.5), (16.8, 27.85), (16.25, 28.0)]]),
        ],
    ),
    "ascend": dict(
        head=((23.3, 18.0), 25.0, 1.0),             # head lifted, beak in the air: pleased with himself
        gape_deg=0.0,                               # beak shut
        eye="shut",
        # throat -> puffed-out chest -> belly -> rear -> back -> to the nape (absolute mm); standing upright
        body=[(23.55, 22.35), (23.95, 24.0), (23.5, 25.6), (22.1, 26.9), (19.8, 27.6), (17.2, 27.6), (14.9, 26.8),
              (13.3, 25.2), (12.7, 23.2), (13.05, 21.2), (14.3, 19.6), (16.0, 18.6)],
        flank=[(24.4, 24.2), (21.6, 24.3), (18.4, 23.9), (15.4, 22.7), (12.3, 21.2)],
        tail=[],                                    # (his tuft is hidden behind the new wing)
        tail_w=[1.0],
        wing=None,                                  # (the stub is gone: he has real wings now)
        legs=[  # standing on the cloud, toes forward
            dict(shank=[(17.15, 26.6), (16.95, 27.85), (16.85, 29.0)], w=(1.45, 1.2),
                 toes=[[(16.9, 29.05), (17.85, 29.3), (18.75, 29.38)], [(16.85, 29.1), (16.15, 29.33), (15.55, 29.4)]]),
            dict(shank=[(20.1, 26.6), (20.3, 27.9), (20.45, 29.0)], w=(1.45, 1.2),
                 toes=[[(20.5, 29.05), (21.45, 29.3), (22.35, 29.38)], [(20.45, 29.1), (19.8, 29.33), (19.2, 29.4)]]),
        ],
    ),
}


def fringe(valleys, depth, n=12, sweep=0.0):
    """A line through `valleys` with a rounded tongue bulging `depth` to the right of the direction of travel
    (as seen on the page, y down) between each pair: sharp valleys, round tips - a row of feather ends.
    sweep (0..0.4) leans each tongue's tip back toward the pair's first valley, so the feathers point that way."""
    pts = []
    for (x0, y0), (x1, y1) in zip(valleys[:-1], valleys[1:]):
        a, b = np.array([x0, y0]), np.array([x1, y1])
        d = b - a
        out = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        t = np.linspace(0, 1, n)
        tt = t - sweep * np.sin(np.pi * t)                 # pull the tongue's crest toward the first valley
        seg = a + np.outer(tt, d) + np.outer(np.sin(np.pi * t) ** 0.6, out * depth)
        pts += [tuple(p) for p in (seg if not pts else seg[1:])]
    return pts


def angel_wing(le, valleys, root, cov, depth=1.0, cov_depth=0.5, sweep=0.25, rake=1.3):
    """A great angel's wing, raised: a leading edge `le` (shoulder -> tip, along the arm), then the trailing
    edge - flight feathers whose rounded ends bulge out between the `valleys` (tip -> shoulder), leaning toward
    the tip - then back along `root` to the body. The coverts are a patch along the leading edge whose own edge
    is a row of small rounded feathers between the `cov` valleys (tip -> shoulder). The flight feathers are
    parted by leads from each valley of the trailing edge up to the coverts, raked toward the tip.
    Returns dict(wing, coverts, partings, cov_edge)."""
    lec = [tuple(p) for p in catmull(le, n=14)]
    L = LineString(lec)
    te = fringe(valleys, depth, sweep=sweep)
    wing = Polygon(lec + te + [tuple(p) for p in root]).buffer(0).buffer(0.12).buffer(-0.12)
    ce = fringe(cov, cov_depth, n=10, sweep=0.2)
    coverts = Polygon(lec + ce).buffer(0).intersection(wing)
    coverts = max(getattr(coverts, "geoms", [coverts]), key=lambda g: g.area)
    partings = []
    ext = wing.exterior
    for v in valleys[1:-1]:
        v = np.asarray(v, float)
        v = np.array(ext.interpolate(ext.project(Point(*v))).coords[0])     # the valley as smoothed on the outline
        q = np.array(L.interpolate(max(L.project(Point(*v)) + rake, 0.0)).coords[0])
        mid = (v + q) / 2
        d = q - v
        bow = np.array([d[1], -d[0]]) / np.linalg.norm(d) * 0.25
        ln = LineString(catmull([tuple(v - d / np.linalg.norm(d) * 0.12), tuple(mid + bow), tuple(q)], n=8))
        partings.append(ln.difference(coverts.buffer(-0.05)))
    return dict(wing=wing, coverts=coverts, partings=partings, cov_edge=LineString(ce))


def fan_angles(region, apex, a_start, a_end, w_min=9.0, w_max=16.0, step=1.0):
    """(Copied from _gallus_rooster_common.py so this coin stands alone.)
    Angles (deg) of the edges of a fan of wedges from `apex` covering `region` from a_start to a_end, chosen to
    keep every piece the wedges cut out of the region fat (no slivers): each piece thinner than GOOD costs
    (GOOD - thinness)^2, and the path with the least total cost wins. Thinness = 2 * area / perimeter (~ width)."""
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
                g = region.intersection(w)
                for p in getattr(g, "geoms", [g]):
                    if p.geom_type == "Polygon" and not p.is_empty:
                        cost += max(0.0, GOOD - 2 * p.area / max(p.length, 1e-9)) ** 2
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
            b_ = min(cands)
            best[j] = (b_[0], b_[1])
    j, path = len(grid) - 1, []
    while j is not None:
        path.append(grid[j])
        j = best[j][1]
    return path[::-1]


def dodo(pose="run"):
    """The dodo in medallion mm: dict of parts (polygons), leads, zones (polygons for role_of: face, hood,
    belly, beak, hook, mouth, wing, tail, legs) and marks (the eye dot, or the shut eye's lid line)."""
    P = POSES[pose]
    H = Frame(*P["head"])
    if "outline" in P:
        bird = smooth(P["outline"], n=16)
    else:
        bird = smooth(H(HEAD_OUT) + P["body"] + H([NAPE]), n=16)

    beak_up = smooth(H(BEAK_UP), n=8)
    gape = H([GAPE])[0]
    beak_lo = smooth(_rot_about(H(BEAK_LO), gape, P["gape_deg"]), n=8)
    hook_line = curve(H(HOOK_CUT), n=8)
    hook = Polygon(list(hook_line.coords) + H([(8, 3), (8, -3)])).buffer(0).intersection(beak_up)
    # the open mouth between the mandibles: a dark pane of its own (no background sliver in the gape)
    up_under = [p for p in BEAK_UP if p[1] > 0.0 and p[0] < 4.3]
    lo_top = _rot_about(H([p for p in BEAK_LO if p[1] < 0.8]), gape, P["gape_deg"])
    mouth = Polygon(H(sorted(up_under, key=lambda q: -q[0])) + sorted(lo_top, key=lambda q: np.dot(q, H.u))).buffer(0)
    mouth = mouth.buffer(0.06).difference(beak_up).difference(beak_lo) if P["gape_deg"] > 0 else Polygon()

    def plume(cl, w):
        return blade(cl, w, n=10).buffer(-0.25).buffer(0.25).buffer(0.2).buffer(-0.2)

    tail = [plume(cl, P["tail_w"]) for cl in P["tail"]]
    wing = fan_wing(**P["wing"]) if P.get("wing") else Polygon()

    def leg(L):
        shank = tube(L["shank"], *L["w"])
        toes = [tube(t, 0.72, 0.44) for t in L["toes"]]
        g = unary_union([shank] + toes).buffer(0.18).buffer(-0.18)
        return max(getattr(g, "geoms", [g]), key=lambda q: q.area)

    legs = [leg(L) for L in P["legs"]]

    parts = {"body": bird, "beak_up": beak_up, "beak_lo": beak_lo}
    if not wing.is_empty:
        parts["wing"] = wing
    if not mouth.is_empty:
        parts["mouth"] = mouth
    for i, t in enumerate(tail):
        parts[f"tail{i}"] = t
    for i, l in enumerate(legs):
        parts[f"leg{i}"] = l

    hood_line = curve(P["hood"] if "hood" in P else H(HOOD), n=10)
    neck_line = curve(P["neck"] if "neck" in P else H(NECK), n=10)
    flank_line = curve(P["flank"], n=12)
    beaks = unary_union([beak_up, beak_lo])
    plumes = unary_union(tail) if tail else Polygon()
    leads = [hood_line.difference(beaks), neck_line.difference(wing), flank_line.difference(wing),
             beak_up.exterior, beak_lo.exterior, hook_line.intersection(beak_up)]
    if not wing.is_empty:
        leads.append(wing.exterior)
    leads += [t.exterior.difference(bird.buffer(-0.02)) for t in tail]
    # where plumes overlap each other: the front one's edge
    for i in range(len(tail) - 1):
        leads.append(tail[i].exterior.intersection(unary_union(tail[i + 1:]).buffer(0.02)).difference(bird.buffer(-0.02)))
    leads += [l.exterior.difference(bird.buffer(-0.02)) for l in legs]

    # zones for roles (polygons in mm)
    hl = list(hood_line.coords)
    face_side = Polygon(hl + H([(3.0, 4.0), (3.0, -4.0)])).buffer(0)
    nk = list(neck_line.coords)
    head_zone = Polygon(nk + [(40, nk[-1][1]), (40, -10), (nk[0][0], -10)]).buffer(0)
    below_flank = Polygon(list(flank_line.coords) + [(-10, 40), (40, 40)]).buffer(0)
    zones = {
        "face": bird.intersection(face_side).difference(beaks),
        "hood": bird.difference(face_side).intersection(head_zone),
        "belly": bird.intersection(below_flank).difference(head_zone),
        "beak": beak_up.difference(hook).union(beak_lo),
        "hook": hook,
        "mouth": mouth,
        "wing": wing,
        "tail": plumes,
        "legs": unary_union(legs).difference(bird.buffer(-0.05)),
    }
    marks = {
        "eye": (tuple(H.p(*EYE)), 0.33) if P.get("eye") != "shut" else None,
        "lid": curve(H(LID), n=6) if P.get("eye") == "shut" else None,
    }
    return {"parts": parts, "leads": leads, "zones": zones, "marks": marks}
