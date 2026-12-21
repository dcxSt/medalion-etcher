"""Jacob the Kangaroo - wrestling the angel at the ford of the Jabbok (Genesis 32:24-31).

Years after Bethel, at the ford of the Jabbok, a stranger wrestled Jacob all night long. Jacob,
being a kangaroo, boxed; and the stranger had to touch his hip to win. He limped ever after and
was very proud of it.

Dawn at the ford, squared off like a fight poster. The same red kangaroo as on the front, now on
the right and facing left, stands tall on a flat river stone in his boxing stance, a red-gloved jab
out in front at chin height and the other glove guarding. The angel is never seen whole: only a
great raised wing (gold coverts, white flight feathers; the far wing in shadow behind it), a halo
where its head would be, and two hands raised out of wide white sleeves, palms out, calmly holding
him off. Between them the sun is coming up over the far bank in a ring of glow, its rays fanning up
across the sky; the Jabbok runs across the foreground, with stepping stones in the ford.

Design units are mm on the medallion (the builder lands at about 1:1: K0, OFF0). Jacob is in
_jacob_kangaroo_common.py, mirrored. The sun's ray edges are chosen by a small optimiser (from the
dodo and rooster coins) so that none cuts a sliver or a thin neck out of the sky. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _jacob_kangaroo_common as JK  # noqa: E402
from _jacob_kangaroo_common import blade, catmull, kangaroo, smooth  # noqa: E402

from medallion_lib import Subject, flat, polys, tex_dots  # noqa: E402

K0, OFF0 = 0.9976, (0.08, -0.02)   # where the builder places this design (mm per unit, offset in mm)
JACOB_S = 0.87
HEEL_AT = (25.9, 27.75)       # where Jacob's heel stands on his stone (mm); he faces left
Y_H = 25.0                    # the far bank: the horizon
SUN = ((18.35, Y_H), 2.1)     # the rising sun on the horizon (centre, radius)
CORONA = 1.35                 # a ring of glow round the sun; the rays start outside it, where they are wide
RAY_W = (12.0, 20.0)          # the sun's rays: narrowest and widest wedge (deg)


# ---------------------------------------------------------------- the angel's wings
# (adapted from _sergius_dodo_common.py, so this coin stands alone)
def fringe(valleys, depth, n=12, sweep=0.0):
    """A line through `valleys` with a rounded tongue bulging `depth` to the right of the direction of travel
    between each pair: sharp valleys, round tips - a row of feather ends."""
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


def angel_wing(le, valleys, root, cov, depth=1.0, cov_depth=0.5, sweep=0.25, rake=1.3):
    """A great wing, raised: leading edge `le` (shoulder -> tip), then the trailing edge of rounded flight
    feathers between `valleys` (tip -> shoulder), back along `root`. Coverts along the leading edge end in a row
    of small rounded feathers between the `cov` valleys. Returns dict(wing, coverts, partings, cov_edge)."""
    lec = [tuple(p) for p in catmull(le, n=14)]
    L = LineString(lec)
    te = fringe(valleys, depth, sweep=sweep)
    wing = Polygon(lec + te + [tuple(p) for p in root]).buffer(0).buffer(0.12).buffer(-0.12)
    ce = fringe(cov, cov_depth, n=10, sweep=0.2)
    coverts = Polygon(lec + ce).buffer(0).intersection(wing)
    coverts = max(getattr(coverts, "geoms", [coverts]), key=lambda g: g.area)
    partings = []
    ext = wing.exterior
    for v in valleys[2:-1]:                     # (none from the first valley: the tip feather stays whole)
        v = np.asarray(v, float)
        v = np.array(ext.interpolate(ext.project(Point(*v))).coords[0])
        q = np.array(L.interpolate(max(L.project(Point(*v)) + rake, 0.0)).coords[0])
        mid = (v + q) / 2
        d = q - v
        bow = np.array([d[1], -d[0]]) / np.linalg.norm(d) * 0.25
        ln = LineString(catmull([tuple(v - d / np.linalg.norm(d) * 0.12), tuple(mid + bow), tuple(q)], n=8))
        partings.append(ln.difference(coverts.buffer(-0.05)))
    return dict(wing=wing, coverts=coverts, partings=partings, cov_edge=LineString(ce))


# the near wing, raised up and back into the left shoulder; the far wing shows along its leading edge, in shadow
NEAR = dict(le=[(12.3, 18.6), (11.0, 16.3), (9.5, 14.2), (8.25, 12.15), (7.3, 10.25), (6.85, 9.2)],
            valleys=[(6.85, 9.2), (6.0, 11.0), (5.6, 13.05), (5.65, 15.3), (6.3, 17.4), (7.55, 19.2), (9.25, 20.45),
                     (11.0, 21.0)],
            root=[(12.4, 20.6)], depth=0.95, sweep=0.18, rake=1.4,
            cov=[(7.65, 10.95), (7.6, 12.75), (8.3, 14.5), (9.45, 16.3), (10.8, 18.1), (12.3, 20.1)], cov_depth=0.5)
FAR = dict(le=[(12.6, 17.6), (11.7, 15.1), (10.7, 12.6), (9.85, 10.3), (9.45, 8.3), (9.5, 7.3)],
           valleys=[(9.6, 7.3), (8.2, 8.5), (7.45, 10.1), (7.3, 11.5)],
           root=[(9.0, 13.8), (11.6, 18.0)], depth=0.85, sweep=0.18, rake=1.2,
           cov=[(9.55, 9.1), (9.9, 11.0), (10.6, 13.0), (11.35, 15.0), (12.05, 16.9)], cov_depth=0.42)
HALO_A = ((11.45, 16.35), 1.5)      # the angel's halo, where its head would be
SHOULDERS = [(11.95, 17.95), (11.6, 20.6)]     # where its sleeves come from, under the halo
WRISTS = [(16.5, 20.2), (13.75, 24.6)]      # its two open hands, raised: the bottom of each wrist (mm)
HAND_S = 1.05
# an open hand seen palm-on, fingers up, thumb out to the left (wrist bottom-centre at 0, 0; up is -y)
HAND = [(-0.62, 0.05), (-1.2, 0.0), (-1.45, -0.6), (-1.62, -1.3), (-1.72, -1.9), (-1.45, -2.28), (-1.02, -2.12),
        (-0.86, -1.8), (-0.9, -2.5), (-0.86, -3.05), (-0.62, -3.25), (-0.44, -2.95), (-0.27, -3.4), (-0.02, -3.48),
        (0.0, -3.05), (0.2, -3.45), (0.45, -3.38), (0.45, -2.95), (0.65, -3.2), (0.88, -3.0), (0.9, -2.3),
        (0.88, -1.05), (0.72, 0.0)]
FINGERS = [[(-0.44, -2.95), (-0.42, -2.3)], [(0.0, -3.05), (0.02, -2.25)], [(0.45, -2.95), (0.44, -2.3)]]


def fan_angles(region, apex, a_start, a_end, w_min=9.0, w_max=16.0, step=1.0):
    """(Copied from _sergius_dodo_common.py / _gallus_rooster_common.py so this coin stands alone; here it also
    penalises thin tails and necks, not just thin pieces.)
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
                        # (added for this coin) thin tails and necks: area an opening of 0.4 mm would lose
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
            b_ = min(cands)
            best[j] = (b_[0], b_[1])
    j, path = len(grid) - 1, []
    while j is not None:
        path.append(grid[j])
        j = best[j][1]
    return path[::-1]


def tidy(regions, avail, min_w=0.9, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares
    the longest edge with (preferring one of the same role), so no sliver of glass is left. (Copied from _agnes_lamb_common.py so this coin stands alone.) Pieces whose role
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


def hand_at(w):
    """The hand (polygon) and its painted finger partings, with the wrist at w."""
    w = np.asarray(w, float)
    T = lambda pts: [tuple(w + HAND_S * np.asarray(p)) for p in pts]
    return smooth(T(HAND), n=6), [LineString(T(f)) for f in FINGERS]


def sleeve_to(shoulder, w, w0=1.65, w1=2.15, sag=0.55):
    """A wide white sleeve from the shoulder, sagging a little as it reaches forward, ending in a bell-shaped
    cuff that opens upward just under the raised hand at w."""
    sh, wr = np.asarray(shoulder, float), np.asarray(w, float)
    d = wr - sh
    n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
    if n[1] < 0:
        n = -n                                          # n points down: the sleeve sags that way
    end = wr + np.array([0.0, 0.45])
    arm = blade([tuple(sh), tuple(sh + d * 0.5 + n * sag), tuple(end)], [w0, (w0 + w1) / 2 + 0.1, w1], n=12)
    wx, wy = wr
    cuff = Polygon([(wx - 1.0, wy - 0.12), (wx + 1.0, wy - 0.12), (wx + 1.2, wy + 0.85), (wx - 1.2, wy + 0.9)])
    return unary_union([arm, cuff]).buffer(0.25).buffer(-0.25)


def build(style):
    s = JACOB_S
    at = (HEEL_AT[0] - s * 1.75, HEEL_AT[1])
    J = kangaroo("box", at=at, s=s, flip=True)

    # ---------------- the angel ----------------
    W1, W2 = angel_wing(**NEAR), angel_wing(**FAR)
    halo_c, halo_r = np.array(HALO_A[0]), HALO_A[1]
    halo = Point(*halo_c).buffer(halo_r, 48)
    # two wide white sleeves from under the halo, each ending in an open hand raised toward him, palm out
    palms, sleeves_l, finger_lines = [], [], []
    for w, sh in zip(WRISTS, SHOULDERS):
        h, fl = hand_at(w)
        palms.append(h)
        finger_lines += fl
        sleeves_l.append(sleeve_to(sh, w).difference(h.buffer(0.02)))
    sl_top, sl_low = [max(polys(g), key=lambda q: q.area) for g in sleeves_l]
    sleeves = unary_union(sleeves_l)
    wing_near = W1["wing"]
    wing_far = max(polys(W2["wing"].difference(W1["wing"].buffer(0.02))), key=lambda g: g.area)

    # ---------------- the river stones ----------------
    # the flat-topped stone he stands on: faceted, its top just under his sole
    sole = J["Tp"]((0.0, 0.0))[1]
    stone_j = Polygon([(19.6, sole + 1.25), (20.15, sole + 0.1), (21.6, sole - 0.12), (25.3, sole - 0.12),
                       (26.75, sole + 0.2), (27.05, sole + 1.0), (25.9, sole + 1.75), (21.0, sole + 1.85)])

    # stepping stones across the ford: faceted, flat-topped
    steps = [Polygon([(7.7, 28.0), (8.2, 27.2), (9.7, 26.95), (11.1, 27.15), (11.6, 27.85), (11.0, 28.45), (8.7, 28.5)]),
             Polygon([(11.3, 29.9), (11.85, 29.05), (13.6, 28.8), (15.3, 29.0), (15.8, 29.8), (15.0, 30.45),
                      (12.2, 30.5)])]
    stones = [stone_j] + steps

    parts = list(J["parts"].values()) + [wing_near, wing_far, halo, sl_top, sl_low] + palms + stones
    front_of_wings = unary_union([halo, sleeves] + palms)
    leads = list(J["leads"])
    leads += [l.difference(front_of_wings.buffer(-0.02)) for l in [wing_near.exterior, W1["cov_edge"]] + W1["partings"]]
    leads += [W2["wing"].exterior.difference(front_of_wings.buffer(-0.02)).difference(wing_near.buffer(-0.02))]
    leads += [halo.exterior, sl_top.exterior.difference(halo.buffer(-0.02)),
              sl_low.exterior.difference(sl_top.buffer(-0.02)).difference(halo.buffer(-0.02))]
    leads += [p_.exterior for p_ in palms]
    leads += [st.exterior for st in stones]          # the stone under his foot and tail keeps its own outline

    angel_hands = unary_union(palms)

    def role_of(pt, pane):
        if angel_hands.buffer(0.02).contains(pt):
            return "hand"
        if sleeves.buffer(0.02).contains(pt):
            return "sleeve"
        if halo.buffer(0.02).contains(pt):
            return "a_halo"
        if W1["coverts"].buffer(0.02).contains(pt):
            return "coverts"
        if wing_near.buffer(0.02).contains(pt):
            return "feather"
        if W2["wing"].buffer(0.02).contains(pt):
            return "feather_far"
        if any(st.buffer(0.02).contains(pt) for st in stones):
            return "stone"
        return JK.role(J, pt) or "k_body"

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.02 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.4:
            print(f"WARNING: placement moved to k={ctx.k:.4f}, off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f}); "
                  f"re-check the wing tips, ears, tail and stones against the ring and collar; update K0, OFF0")
        sc, sr = np.array(SUN[0]), SUN[1]
        regs = [{"poly": Point(17.5, 17.5).buffer(20), "role": "dawn"}]
        # the sun's rays fan up across the sky; their edges are chosen so none cuts a sliver out of it
        sky = fr["avail"].intersection(Polygon([(-5, -5), (40, -5), (40, Y_H), (-5, Y_H)])).difference(
            Point(*sc).buffer(sr + CORONA, 64))
        ANG = fan_angles(sky, sc, -180.0, 0.0, w_min=RAY_W[0], w_max=RAY_W[1], step=0.5)
        for i, (a0, a1) in enumerate(zip(ANG[:-1], ANG[1:])):
            pts = [tuple(sc)] + [tuple(sc + 40 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                 for a in np.linspace(a0, a1, 6)]
            regs.append({"poly": Polygon(pts), "role": "ray" if i % 2 else "dawn"})
        above = Polygon([(-5, -5), (40, -5), (40, Y_H), (-5, Y_H)])
        regs.append({"poly": Point(*sc).buffer(sr + CORONA, 64).intersection(above), "role": "corona"})
        regs.append({"poly": Polygon([(-5, Y_H), (40, Y_H), (40, 40), (-5, 40)]), "role": "river"})
        regs.append({"poly": Point(*sc).buffer(sr, 64).intersection(above), "role": "sun"})
        return tidy(regs, fr["avail"], min_w=0.9, min_area=0.9, hard=("sun", "river"))

    # ---------------- textures (mm) ----------------
    def hatch(reg, pitch, angle):
        return [g for l in JK.hatch(reg, pitch, angle) for g in flat(l)]

    def t_dawn(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.45, 0)

    def t_ray(pane, ctx):
        sc = np.array(SUN[0])
        reg = pane.buffer(-0.12)
        out = []
        for a in np.linspace(np.pi, 2 * np.pi, 120):
            out += flat(LineString([sc, sc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        return out

    def t_river(pane, ctx):
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.42)):
            x = x0 - (0.9 if j % 2 else 0.2)
            while x < x1:
                out += flat(LineString(catmull([(x, y), (x + 0.35, y - 0.08), (x + 0.7, y)], n=5)).intersection(reg))
                x += 1.25
        return out

    def t_sun(pane, ctx):
        return []

    def t_corona(pane, ctx):
        """The glow round the rising sun: rings."""
        sc = Point(*SUN[0])
        reg = pane.buffer(-0.1)
        out = []
        for r in np.arange(SUN[1] + 0.45, SUN[1] + CORONA + 0.5, 0.4):
            out += flat(sc.buffer(r, 128).exterior.intersection(reg))
        return [l for l in out if l.length > 0.3]

    def t_stone(pane, ctx):
        """River stone: lit from the upper left, the shadow side hatched."""
        away = pane.difference(affinity.translate(pane, 0.9, 0.7))
        return hatch(away.buffer(-0.08), 0.3, -35)

    def t_feather(pane, ctx):
        return []

    def t_feather_far(pane, ctx):
        """The far wing, in shadow behind the near one."""
        return hatch(pane.buffer(-0.08), 0.36, 60)

    def t_coverts(pane, ctx):
        """Gold coverts: dots, without lone dots in narrow necks."""
        dots = tex_dots(pane, 0.55, 0.08)
        cs = [np.array(d.centroid.coords[0]) for d in dots]
        return [d for d, c in zip(dots, cs) if sum(np.hypot(*(c - o)) < 0.8 for o in cs) >= 3]

    def t_ahalo(pane, ctx):
        """The angel's halo: fine rays inside a rim of pearls."""
        c = ctx.Tp([HALO_A[0]])[0]
        R = HALO_A[1] * ctx.k
        reg = pane.buffer(-0.1)
        out = flat(Point(*c).buffer(R - 0.55, 48).exterior.intersection(reg))
        for a in np.arange(0, 360, 30):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            q = Point(*(c + d * (R - 0.38)))
            if reg.contains(q.buffer(0.1)):
                out.append(q.buffer(0.08, 8).exterior)
        for a in np.arange(0, 360, 15):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([c + d * 0.25, c + d * (R - 0.75)]).intersection(reg))
        return out

    def t_sleeve(pane, ctx):
        """White sleeves: a fold or two along the far side."""
        away = pane.difference(affinity.translate(pane, 0.0, -0.5))
        return hatch(away.buffer(-0.1), 0.3, -20)

    def t_blank(pane, ctx):
        return []

    return Subject(
        name="jacob-kangaroo-jabbok",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=[J["marks"]["eye"], J["marks"]["nose"]],
        details=[J["marks"]["mouth"]] + finger_lines,
        halo=J["marks"]["halo"],
        scenery=scenery,
        sky_rays=0,
        textures={"dawn": t_dawn, "ray": t_ray, "river": t_river, "sun": t_sun, "corona": t_corona, "stone": t_stone,
                  "feather": t_feather, "coverts": t_coverts, "hand": t_blank, "sleeve": t_sleeve,
                  "a_halo": t_ahalo, "feather_far": t_feather_far, **JK.textures(J)},
    )
