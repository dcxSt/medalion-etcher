"""Nehemiah the Meerkat - the watchman on the walls (Ezekiel 33:6). Front of the pair
(reverse: nehemiah-meerkat-walls).

"But if the watchman see the sword come, and blow not the trumpet..." Nehemiah, watchman over Jerusalem,
stood on the wall every morning for twelve years without once sitting down.

Dawn over the walls of Jerusalem. Nehemiah (the shared meerkat of _nehemiah_meerkat_common.py), haloed,
stands bolt upright on a merlon at the top of a high stone watchtower, his thin tail propped on the
parapet behind him, and blows the alarm on a curled ram's horn. Out in the desert to the right, on the
horizon, a dust cloud is rolling in with spear points above it; the sun is coming up behind it and its
rays fan across the whole sky. To the left the walls of the city run away to a far tower, with the
roofs of Jerusalem behind them.

Design units are mm on the medallion. The horn's bell comes close to the ring, his head to the collar
and the far tower to the ring on the left, which pins the builder's placement near 1:1; the scene is
drawn through ctx.T, so it stays registered to him. y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nehemiah_meerkat_common import Mk, blade, fan_angles, hatch, solid, solid_leads, tidy, wedge  # noqa: E402

from medallion_lib import Subject, catmull, flat  # noqa: E402

# ---- layout (mm) ----
MX, MY, TILT = 23.2, 26.85, 6.0             # meerkat: body axis x, feet y (= top of his merlon), head tilt
HY = 22.75                                 # the horizon (desert side)
TX0, TX1 = 14.7, 26.25                     # the watchtower's parapet
FWY = 22.3                                 # top of the far city wall, across the valley
NWY = 27.9                                 # top of the near city wall (lower than the tower)
FX0, FX1, FY = 3.65, 7.25, 18.9            # the far tower
SUN, SUN_R = (12.3, FWY + 0.35), 2.45      # the sun, rising behind the far wall
# the horn, from the corner of his mouth: it dips under his paw, then sweeps up to the bell
# (it leaves the mouth steeply, so it makes a wide angle with his nose and no wedge of sky opens there)
HORN = [(0.3, 0.55), (0.85, 1.1), (1.8, 1.38), (2.8, 1.1), (3.5, 0.25), (3.85, -0.95), (3.8, -2.3)]


def shofar(mouth, rel, w0=0.5, w1=2.0, flare=2.0):
    """A ram's horn: a curved cone from the mouthpiece (at `mouth`) through the points `rel` (relative to
    the mouth) to the bell, flaring toward its end, which is cut square with a rolled rim. Returns
    (horn, the dark opening, centreline points, widths, ridge leads)."""
    cl = [tuple(mouth)] + [tuple(np.asarray(mouth) + p) for p in rel]
    c = catmull(cl, n=16)
    prof = lambda f: w0 + (w1 - w0) * f ** flare
    body = blade(cl, [prof(f) for f in np.linspace(0, 1, 11)], n=16, round_tip=False)
    t = c[-1] - c[-4]
    t /= np.linalg.norm(t)
    a = np.degrees(np.arctan2(t[1], t[0])) + 90

    def ell(rx, ry):
        e = affinity.rotate(affinity.scale(Point(0, 0).buffer(1.0, 40), rx, ry), a, origin=(0, 0))
        return affinity.translate(e, *c[-1])

    horn = unary_union([body, ell(w1 / 2 + 0.05, 0.55)]).buffer(0.02).buffer(-0.02)
    opening = ell(w1 / 2 - 0.14, 0.4)        # the rim between it and the outline is all lead
    ridges = []
    for f in (0.42, 0.62, 0.8):
        i = int(f * (len(c) - 1))
        tt = c[min(i + 1, len(c) - 1)] - c[max(i - 1, 0)]
        tt /= np.linalg.norm(tt)
        nv = np.array([-tt[1], tt[0]])
        half = prof(f) / 2 + 0.4
        ridges.append(LineString(catmull([tuple(c[i] - nv * half - tt * 0.12), tuple(c[i] + tt * 0.12),
                                          tuple(c[i] + nv * half - tt * 0.12)], n=6)))
    return horn, opening, c, prof(np.linspace(0, 1, len(c))), ridges


def battlements(top, merlons, notch):
    """A crenellated top edge: `merlons` = list of (xa, xb) solid stretches at `top`; between them the
    crenels drop by `notch`."""
    pts = []
    for xa, xb in merlons:
        pts += [(xa, top + notch), (xa, top), (xb, top), (xb, top + notch)]
    return pts


def build(style):
    # ------------------------------------------------------------------ Nehemiah and his horn
    M0 = Mk(MX, MY, head_tilt=TILT)
    mouth = np.array(M0.mouth_corner)
    horn, opening, hc_pts, hw, ridges = shofar(mouth, HORN, w0=0.5, w1=2.1)
    g = M0.local(hc_pts[int(len(hc_pts) * 0.17)])
    fore = [([(-0.4, -7.75), (1.9, -7.75), (g[0] - 0.25, g[1] + 0.05)], [1.0, 0.92, 0.85])]         # near paw on the horn
    M = Mk(MX, MY, head_tilt=TILT, fore=fore, bib_top=-7.9)
    paws = unary_union(M.forelegs)
    horn_vis = horn.difference(paws)

    # ------------------------------------------------------------------ the watchtower and the far tower
    # (the subject part ends under the corbel table; the tower's shaft below it is scenery)
    NOTCH = 0.95
    PAR = MY + 1.9              # underside of the parapet
    COR = PAR + 1.0             # underside of the corbel table
    merl = [(TX0, TX0 + 1.5), (TX0 + 2.75, TX1)]         # he stands on the long merlon, his tail propped on it
    tower = Polygon(battlements(MY, merl, NOTCH) + [(TX1, PAR), (TX1 - 0.5, COR),
                                                   (TX0 + 0.5, COR), (TX0, PAR)]).buffer(0)
    corbels = [box(x - 0.28, PAR, x + 0.28, COR) for x in np.linspace(TX0 + 1.2, TX1 - 1.2, 7)]   # painted gaps
    far = Polygon(battlements(FY, [(FX0, FX0 + 1.0), (FX1 - 1.0, FX1)], 0.8) + [(FX1, FWY), (FX0, FWY)]).buffer(0)
    far_slit = LineString([((FX0 + FX1) / 2, FY + 1.95), ((FX0 + FX1) / 2, FY + 3.25)]).buffer(0.13)   # all lead

    parts = [M.sil, horn, tower, far]
    mk = M.sil

    # leads
    # the horn lies over his snout, so his own leads stop at its outline
    leads = [g for l in M.leads for g in flat(l.intersection(mk).difference(horn.difference(paws).buffer(-0.02)))]
    leads += flat(horn.exterior.difference(paws.buffer(-0.02)))
    # he stands in front of the tower: his outline where he overlaps it, the tower's outline elsewhere
    leads += flat(mk.exterior.intersection(tower.buffer(0.05)))
    leads += flat(tower.exterior.difference(mk.buffer(-0.02)))
    leads += [opening.exterior] + [r.intersection(horn_vis) for r in ridges]
    # the narrow mouthpiece end, up to the first ridge, is dark horn: solid lead (too thin to hold glass)
    first = ridges[0]
    cut = horn_vis.difference(first.buffer(0.02))
    tip_part = min([g for g in getattr(cut, "geoms", [cut]) if g.geom_type == "Polygon"],
                   key=lambda g: g.distance(Point(*mouth)))
    leads += solid_leads(tip_part)
    t_leads = [LineString([(TX0 - 1, PAR), (TX1 + 1, PAR)]), LineString([(TX0 - 1, COR), (TX1 + 1, COR)])]
    leads += [l.intersection(tower) for l in t_leads]
    leads += [LineString([(FX0 - 1, FY + 1.4), (FX1 + 1, FY + 1.4)]).intersection(far), far_slit.exterior]

    def role_of(pt, pane):
        if opening.buffer(0.02).contains(pt):
            return "horn_bell"
        if paws.buffer(0.02).contains(pt):
            return "mk_paw"
        if horn.buffer(0.02).contains(pt):
            return "horn"
        if M.sil.buffer(0.02).contains(pt):
            return M.role(pt)
        if far_slit.buffer(0.02).contains(pt):
            return "mk_black"
        if tower.buffer(0.05).contains(pt):
            if pt.y < PAR:
                return "parapet"
            if pt.y < COR + 0.05:
                return "corbels"
            return "ashlar"
        if far.buffer(0.05).contains(pt):
            return "far_top" if pt.y < FY + 1.4 else "far_stone"
        return "clear"

    # ------------------------------------------------------------------ scenery (mm on the medallion)
    # the dust cloud: a bank of round billows on the horizon, growing toward the far end; the host's lance
    # points rise out of it from behind, all slanted forward (toward the city) as an army's spears are carried
    PUFFS = [(27.0, 1.15), (28.6, 1.6), (30.5, 1.95), (32.5, 1.7)]          # x on the horizon, radius
    SPEARS = [27.75, 29.45, 31.4]               # x of each lance point; it shows 0.7 mm above the billows
    LEAN = -0.5                                 # horizontal run per mm of rise (forward = left)
    # the city between the walls: houses with domed roofs and dark arched windows
    # (x0, x1, top of the walls, dome radius), painted back to front
    HOUSES = [(6.2, 9.6, 24.1, 1.15), (11.4, 14.4, 24.3, 1.0), (2.9, 6.1, 24.8, 1.05), (9.0, 12.0, 25.2, 0.95)]

    def cloud_shape():
        bank = unary_union([Point(x, HY + 0.1).buffer(r, 48) for x, r in PUFFS] +
                           [box(PUFFS[0][0], HY - 0.5, PUFFS[-1][0], HY + 0.1)])
        return bank.intersection(box(0, 0, 50, HY + 0.02)).buffer(0)

    def scenery(ctx, fr):
        T = ctx.T
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        avail = fr["avail"]
        regs = []
        # the dawn sky: rays fanning from the rising sun across the sky
        sun = ctx.Tp([SUN])[0]
        sky = avail.difference(T(box(-10, FWY, 50, 50))).difference(Point(*sun).buffer(SUN_R * ctx.k + 1.3))
        edges = fan_angles(sky, sun, 180.0, 360.0, w_min=10.0, w_max=17.0)
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append({"poly": wedge(sun, a0, a1), "role": "sunbeam" if i % 2 == 0 else "dawnsky"})
        regs.append({"poly": Point(*sun).buffer(SUN_R * ctx.k + 1.3, 96), "role": "corona"})
        regs.append({"poly": Point(*sun).buffer(SUN_R * ctx.k, 96), "role": "sun"})
        # the desert beyond the tower, out to the horizon
        regs.append({"poly": T(box(TX0, HY, 50, 50)), "role": "desert"})
        # the dust cloud on the horizon, and the spear points of the host above it
        cloud = cloud_shape()
        for sx in SPEARS:                       # behind the cloud: only their upper ends show
            top_y = LineString([(sx, 0), (sx, 50)]).intersection(cloud).bounds[1]
            p1 = np.array([sx, top_y - 0.7])
            p0 = p1 + np.array([-LEAN, 1.0]) * (HY - p1[1])
            d = (p1 - p0) / np.linalg.norm(p1 - p0); nv = np.array([-d[1], d[0]])
            head = Polygon([tuple(p1 - d * 0.02), tuple(p1 + d * 0.2 + nv * 0.17), tuple(p1 + d * 0.75),
                            tuple(p1 + d * 0.2 - nv * 0.17)])
            regs.append({"poly": T(unary_union([LineString([p0, p1]).buffer(0.04), head])), "role": "spear",
                         "lead_mm": 0.4})
        regs.append({"poly": T(cloud_shape()), "role": "dust"})
        # across the valley: the far wall of the city, crenellated, the far tower standing on it
        far_top = battlements(FWY, [(x, x + 0.9) for x in np.arange(FX1 + 0.4, TX0 + 0.5, 1.6)], 0.6)
        regs.append({"poly": T(Polygon([(-5, FWY + 0.6), (FX1, FWY + 0.6)] + far_top +
                                       [(TX0 + 1, FWY + 0.6), (TX0 + 1, 50), (-5, 50)]).buffer(0)), "role": "far_wall"})
        # the roofs of the city inside the walls
        for x0, x1, ry, dr in HOUSES:
            xm = (x0 + x1) / 2
            house = box(x0, ry, x1, 50)
            if dr:
                house = house.union(affinity.scale(Point(xm, ry + 0.05).buffer(1.0, 48), dr, dr * 0.95,
                                                   origin=(xm, ry + 0.05)))
            regs.append({"poly": T(house), "role": "house"})
            w = 0.62
            win = unary_union([box(xm - w / 2, ry + 0.75, xm + w / 2, ry + 1.55), Point(xm, ry + 0.75).buffer(w / 2, 24)])
            if fr["field"].buffer(-0.6).contains(T(win)):          # no window cut by the ring
                regs.append({"poly": T(win), "role": "window", "lead_mm": 0.72})
        # the near wall, running left from the watchtower, crenellated, lower than the tower
        near_top = battlements(NWY, [(x, x + 1.2) for x in np.arange(TX0 - 1.4, -3, -2.1)][::-1], 0.85)
        regs.append({"poly": T(Polygon([(-5, NWY + 0.85)] + near_top + [(TX0 + 1, NWY + 0.85), (TX0 + 1, 50),
                                                                      (-5, 50)]).buffer(0)), "role": "wall"})
        # the tower's shaft goes on below the part drawn as the subject
        regs.append({"poly": T(box(TX0 + 0.5, MY + 2.6 - 0.05, TX1 - 0.5, 50)), "role": "ashlar"})
        return tidy(regs, avail, hard=("spear", "dust", "sun", "corona", "window", "pennant"))

    # ------------------------------------------------------------------ textures (mm)
    def rays_from(c, reg, step_deg, r0=0.0, r1=60):
        out = []
        for a in np.arange(0, 360, step_deg):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([c + d * r0, c + d * r1]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def sunbeam(pane, ctx):
        return rays_from(ctx.Tp([SUN])[0], pane.buffer(-0.12), 0.9)

    def dawnsky(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.45, 0)

    def desert(pane, ctx):
        """Sand: rows of fine dots."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        rng = np.random.default_rng(5)
        for j, yy in enumerate(np.arange(y0 + 0.3, y1, 0.55)):
            for xx in np.arange(x0 + (0.3 if j % 2 else 0.0), x1, 0.62):
                q = Point(xx + rng.uniform(-0.1, 0.1), yy + rng.uniform(-0.08, 0.08))
                if reg.contains(q.buffer(0.07)):
                    out.append(q.buffer(0.06, 6).exterior)
        return out

    def dust(pane, ctx):
        """The dust cloud: billow lines inside each puff, following its round top."""
        reg = pane.buffer(-0.14)
        out = []
        xs = [x for x, _ in PUFFS]
        for i, (x, r) in enumerate(PUFFS):
            c = ctx.Tp([(x, HY + 0.1)])[0]
            # each puff's arcs stay in its own share of the cloud (halfway to the next), so they never cross
            xa = ctx.Tp([((xs[i - 1] + x) / 2 if i else x - 5, 0)])[0][0]
            xb = ctx.Tp([((xs[i + 1] + x) / 2 if i + 1 < len(xs) else x + 5, 0)])[0][0]
            own = reg.intersection(box(xa + 0.1, 0, xb - 0.1, c[1] - 0.2))
            for rr in np.arange(r * ctx.k - 0.45, 0.25, -0.42):
                out += flat(Point(*c).buffer(rr, 48).exterior.intersection(own))
        return [l for l in out if l.length > 0.3]

    def ashlar_blocks(pane, ctx, course_h=0.95, block_w=1.9, boss=True):
        """Herodian ashlar: courses of big blocks, each with a drafted margin round a raised boss."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0, y1, course_h)):
            if yy > y0 + 0.05:
                out += flat(LineString([(x0 - 1, yy), (x1 + 1, yy)]).intersection(reg))
            off = (block_w / 2) if j % 2 else 0.0
            for xx in np.arange(x0 - block_w + off, x1 + block_w, block_w):
                out += flat(LineString([(xx, yy), (xx, yy + course_h)]).intersection(reg))
                if boss:
                    b = box(xx + 0.26, yy + 0.22, xx + block_w - 0.26, yy + course_h - 0.22)
                    if reg.contains(b):
                        out.append(b.exterior)
        return [l for l in out if l.length > 0.15]

    def corbel_band(pane, ctx):
        """The corbel table under the parapet: dark gaps between the corbels (machicolations), painted solid."""
        out = []
        reg = pane.buffer(-0.12)
        for cb in corbels:
            gap = ctx.T(box(cb.bounds[2] + 0.25, PAR, cb.bounds[2] + 0.95, COR)).intersection(reg)
            if gap.area > 0.05:
                out += solid(gap.buffer(-0.02), grow=0.0)
        return out

    def parapet(pane, ctx):
        """The merlons: two staggered courses of big drafted-margin blocks, set out from the tower's corner."""
        reg = pane.buffer(-0.1)
        X0, Y0 = ctx.Tp([(TX0, MY)])[0]
        ch, bw = (PAR - MY) / 2 * ctx.k, 2.2 * ctx.k
        x0, y0, x1, y1 = pane.bounds
        out = flat(LineString([(x0 - 1, Y0 + ch), (x1 + 1, Y0 + ch)]).intersection(reg))
        for j in range(2):
            ya, yb = Y0 + j * ch, Y0 + (j + 1) * ch
            for xx in np.arange(X0 + (bw / 2 if j else 0.0) - bw, x1 + bw, bw):
                out += flat(LineString([(xx, ya), (xx, yb)]).intersection(reg))
                b_ = box(xx + 0.3, ya + 0.22, xx + bw - 0.3, yb - 0.22)
                if reg.contains(b_):
                    out.append(b_.exterior)
        return [l for l in out if l.length > 0.15]

    textures = {
        "mk_black": lambda p, c: solid(p),
        "mk_glint": lambda p, c: [],
        "mk_head": lambda p, c: [],
        "mk_belly": lambda p, c: [],
        "mk_fur": lambda p, c: hatch(p.buffer(-0.1), 0.34, 80),
        "mk_thigh": lambda p, c: hatch(p.buffer(-0.1), 0.34, 80),
        "mk_tail": lambda p, c: hatch(p.buffer(-0.1), 0.34, 80),
        "mk_paw": lambda p, c: [],
        "horn": lambda p, c: [],
        "horn_bell": lambda p, c: solid(p),
        "parapet": parapet,
        "corbels": corbel_band,
        "ashlar": lambda p, c: ashlar_blocks(p, c, 0.95, 2.0),
        "far_top": lambda p, c: hatch(p.buffer(-0.1), 0.38, 90),
        "far_stone": lambda p, c: hatch(p.buffer(-0.1), 0.38, 90),
        "sunbeam": sunbeam, "dawnsky": dawnsky, "desert": desert, "dust": dust,
        "spear": lambda p, c: solid(p),
        "pennant": lambda p, c: hatch(p.buffer(-0.08), 0.3, 90),
        "house": lambda p, c: [],
        "window": lambda p, c: solid(p),
        "far_wall": lambda p, c: hatch(p.buffer(-0.1), 0.38, 90),
        "wall": lambda p, c: ashlar_blocks(p, c, 0.8, 1.6, boss=False),
        "sun": lambda p, c: [],
        "corona": lambda p, c: rays_from(c.Tp([SUN])[0], p.buffer(-0.12), 6.0),
    }

    return Subject(
        name="nehemiah-meerkat",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=M.details,
        eyes=[],
        halo=((M.head_c[0] - 0.6, M.head_c[1] - 0.7), 2.5),
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
