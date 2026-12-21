"""Hopkins the Frog - in the Jordan (Matthew 3:16), reverse of hopkins-frog.

"And Jesus, when he was baptized, went up straightway out of the water: and, lo, the heavens were
opened unto him, and he saw the Spirit of God descending like a dove." Having seen the inside of a
palace, Hopkins decided it was overrated and moved to the river Jordan, where he lived on a lily
pad and was present, by his own account, when the heavens opened and the dove came down over
the water.

Hopkins (the front's frog, facing right this time, eyes wide open) sits on his lily pad in the
middle of the Jordan, head lifted, haloed, watching the dove come down. The hole is the opened
heaven: heraldic banks of cloud part in the two shoulders beside it, the sky between is dark glass,
and broad shafts of light pour out of the opening onto the river; the dove (profile, wings raised,
as in snail02-the-good) comes down in the light toward his upturned eye. Three bulrushes stand in
the water on the left, the far bank lies level behind, and two rings of ripples spread round his
veined, slit lily pad across the still river.

Dark sky (fine horizontal hatch) against clear light shafts, blue water and green frog: a cool,
open, serene coin, where the front is a warm, crowded, golden interior.

The frog is shared with the front (_hopkins_frog_common.py). Design units are mm on the medallion;
the builder lands at a scale of about 1 and all scenery goes through ctx.T.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polylabel, unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hopkins_frog_common import clean, fit_spots, frog, frog_role, frog_textures, hatch, place, tidy_leads  # noqa: E402

from medallion_lib import Subject, catmull, flat  # noqa: E402

FS, FX, SEAT = 1.15, 11.4, 27.6          # Hopkins: scale, x of his local origin, the top of his pad (mm)
PAD = (19.5, 27.95, 8.2, 1.4)           # the lily pad: centre x, y, radii (a flat ellipse in perspective)
Y_BANK, Y_WATER = 19.6, 21.0             # the far bank: its top, and the far edge of the river
# clouds in the two shoulders: rows of round lobes along a lower edge (start, end, lobe radius); the
# tops run off the field behind the ring and the collar
CLOUDS = [((0.0, 13.2), (13.8, 8.8), 1.15), ((21.6, 8.4), (34.5, 9.4), 1.1)]


def cloud(p0, p1, r, inner=2.0, phase=0.6):
    """A heraldic cloud: a row of half-round lobes hanging from the line p0-p1, filled up beyond the top
    of the field; and a second row of lobes inside it, one continuous scalloped line from edge to edge."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0; L = np.linalg.norm(d); u = d / L
    up = np.array([u[1], -u[0]])                         # perpendicular, pointing up the page
    k = max(int(round(L / (2 * r))), 1); rr = L / (2 * k)

    def lobe(c, last):
        return [tuple(c + u * rr * np.cos(t) - up * rr * np.sin(t)) for t in np.linspace(np.pi, 0, 17)[:None if last else -1]]
    edge = []
    for i in range(k):
        edge += lobe(p0 + u * rr * (2 * i + 1), i == k - 1)
    poly = Polygon(edge + [tuple(p1 + up * 25), tuple(p0 + up * 25)]).buffer(0)
    row = []
    base = p0 + up * rr * inner + u * rr * phase
    for i in range(-2, k + 2):
        row += lobe(base + u * rr * (2 * i), i == k + 1)
    return poly, [LineString(row)]


DOVE = dict(c=(27.75, 13.3), s=0.32, rot=-35.0)   # the dove: centre, scale, tilt (diving down to the left)


def dove(c, s, rot):
    """The Holy Spirit as a dove in profile, wings raised, diving (the house dove of snail02-the-good):
    drawn facing -x with y down, then tilted by rot degrees, scaled by s and centred on c."""
    C, R = np.asarray(c, float), np.radians(rot)
    cr, sr = np.cos(R), np.sin(R)

    def dv(pts):
        return np.array([C + s * np.array([x * cr - y * sr, x * sr + y * cr]) for x, y in pts])

    def dpoly(pts):
        return Polygon(catmull(dv(pts), closed=True)).buffer(0)
    body = dpoly([(-4.8, -1.4), (-2.5, -2.4), (0.5, -2.1), (3.5, -1.1), (6.0, 0.1), (3.5, 1.7),
                  (0.5, 2.4), (-2.6, 2.2), (-4.8, 1.0)])
    head = Point(*dv([(-5.5, -1.5)])[0]).buffer(2.0 * s, 48)
    beak = Polygon(dv([(-7.0, -2.3), (-9.2, -1.3), (-7.0, -0.6)]))
    tail = dpoly([(3.6, -0.7), (9.4, -1.9), (10.6, 0.3), (9.8, 2.7), (3.6, 1.5)])
    wing = dpoly([(-2.2, -1.6), (-2.3, -4.0), (-1.4, -7.0), (0.6, -9.8), (3.4, -11.9), (6.6, -12.8),
                  (5.6, -10.6), (5.8, -8.2), (4.9, -5.4), (3.2, -2.4), (1.6, -1.2)])
    wing_far = dpoly([(-3.6, -2.0), (-4.4, -5.2), (-4.0, -8.4), (-2.6, -10.2), (-1.0, -6.0), (-0.6, -2.0)])
    sil = unary_union([body, head, beak, tail, wing, wing_far]).buffer(0.1 * s / 0.36).buffer(-0.1 * s / 0.36)
    cov_line = LineString(catmull(dv([(0.6, -1.0), (1.0, -4.0), (2.6, -7.8), (5.0, -11.2), (7.4, -14.0)]), n=24))
    coverts = Polygon(list(cov_line.coords) + [tuple(p) for p in dv([(-8, -16), (-8, 0)])]).buffer(0).intersection(wing)
    leads = [wing.exterior, wing_far.exterior.difference(wing.buffer(0.05)), tail.exterior, cov_line,
             LineString(catmull(dv([(-3.6, 1.8), (-3.9, 0.0), (-3.6, -2.2)]), n=10))]
    roots = {"wing": dv([(1.0, -1.2)])[0], "tail": dv([(2.6, 0.4)])[0], "far": dv([(-2.0, -1.0)])[0]}
    return dict(sil=clean(sil), wing=wing, wing_far=wing_far, tail=tail, coverts=coverts, leads=leads,
                eye=(tuple(dv([(-6.0, -2.0)])[0]), 0.17), roots=roots,
                axis=LineString(dv([(-9.2, -1.3), (10.6, 0.3)])))


def blade(pts, w, w0=None, n=40):
    """A tapered blade along a smooth centreline: w0 at the root, widest (w) a third of the way up,
    a soft point at the tip (a reed leaf)."""
    c = catmull(pts, n=n)
    seg = np.diff(c, axis=0)
    tg = np.vstack([seg, seg[-1:]]); tg /= np.linalg.norm(tg, axis=1)[:, None]
    nn = np.c_[-tg[:, 1], tg[:, 0]]
    t = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]; t /= t[-1]
    w0 = w if w0 is None else w0
    wd = np.where(t < 0.33, w0 + (w - w0) * t / 0.33, w * (1 - (t - 0.33) / 0.67) ** 0.8 + 0.04) / 2
    return Polygon(np.vstack([c + nn * wd[:, None], (c - nn * wd[:, None])[::-1]])).buffer(0)


def bulrush(foot, top, w=1.25, head_len=3.4):
    """A bulrush: a stem rising from the water to a fat brown cigar of a head with a spike on top."""
    foot, top = np.asarray(foot, float), np.asarray(top, float)
    d = top - foot; L = np.linalg.norm(d); d /= L
    nrm = np.array([-d[1], d[0]])
    neck = top - d * head_len
    stem = LineString([foot, neck]).buffer(0.22, cap_style=2)                # thin: it etches as one solid stroke
    ts = np.linspace(0, 1, 24)
    prof = np.sin(np.pi * ts) ** 0.45 * w / 2
    head = Polygon([tuple(neck + d * head_len * t + nrm * p) for t, p in zip(ts, prof)] +
                   [tuple(neck + d * head_len * t - nrm * p) for t, p in zip(ts[::-1], prof[::-1])]).buffer(0)
    spike = LineString([top - d * 0.1, top + d * 0.9]).buffer(0.2, cap_style=1)
    return clean(unary_union([stem, spike])), clean(head)


def build(style):
    # ---------------------------------------------------------------- Hopkins (facing right) on his pad
    F = place(frog("pad"), FS, FX, SEAT)
    hop = F["silhouette"]
    pc = np.array(PAD[:2])
    th = np.linspace(0, 2 * np.pi, 181)[:-1]
    pad = Polygon(np.c_[pc[0] + PAD[2] * np.cos(th), pc[1] + PAD[3] * np.sin(th)]).buffer(0)
    notch = Polygon([tuple(pc), (pc[0] - 3.2, pc[1] + 3.0), (pc[0] - 0.8, pc[1] + 3.0)])   # the lily pad's slit
    pad = clean(pad.difference(notch))
    veins = [LineString([tuple(pc), (pc[0] + 9 * np.cos(t), pc[1] + 9 * PAD[3] / PAD[2] * np.sin(t))])
             for t in np.radians([25, 70, 150])]                                       # veins from the slit

    # the spots on his back, fitted to the glass the back shows
    back_vis = F["body"].difference(F["head"]).difference(F["belly"]).difference(
        unary_union([F["thigh"], F["shin"], F["arm"], F["dome"]]).buffer(0.25))
    F["back_spots"] = fit_spots(back_vis.buffer(-0.05), n=3, rmax=0.42, rmin=0.24, margin=0.32, gap=0.35)

    # ---------------------------------------------------------------- the dove, coming down in the light
    D = dove(**DOVE)

    # ---------------------------------------------------------------- bulrushes in the water on the left
    rushes = [bulrush((6.4, 24.2), (5.8, 14.0)), bulrush((8.6, 24.2), (8.9, 15.4), w=1.15, head_len=3.0),
              bulrush((4.9, 24.2), (4.3, 17.6), w=1.05, head_len=2.7)]
    reeds = clean(unary_union([r[0] for r in rushes] + [r[1] for r in rushes]))

    parts = [hop, pad, D["sil"], reeds]

    # ---------------------------------------------------------------- leads
    leads = list(F["leads"]) + [F["neck_lead"], hop.exterior]
    leads += [v.intersection(pad).difference(hop.buffer(0.05)) for v in veins]
    leads += D["leads"]
    for stem, head in rushes:
        leads.append(head.exterior.intersection(reeds.buffer(-0.02)))

    leads = tidy_leads(leads, unary_union(parts))
    heads = unary_union([r[1] for r in rushes])

    def role_of(pt, pane):
        if hop.buffer(0.03).contains(pt):
            return frog_role(F, pt)
        if D["sil"].buffer(0.05).contains(pt):
            if D["coverts"].contains(pt):
                return "clear"
            if D["wing"].contains(pt) or D["wing_far"].contains(pt) or D["tail"].contains(pt):
                return "dove_quills"
            return "clear"
        if pad.buffer(0.05).contains(pt):
            return "pad"
        if heads.buffer(0.03).contains(pt):
            return "rush_head"
        return "reed"

    # ---------------------------------------------------------------- the river and the opened heaven (scenery, mm)
    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []

        def wedge(a0, a1, role):
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]))
                                 for t in np.linspace(a0, a1, 24)]
            return {"poly": Polygon(pts), "role": role}
        # the sky: dark glass, rent open; broad shafts of light pour out of the opened heaven
        lights = [(6, 66), (104, 122), (156, 178)]
        regs.append({"poly": box(-5, -5, 40, 40), "role": "sky"})
        for a0, a1 in lights:
            regs.append(wedge(a0, a1, "light"))
        # banks of cloud parting on either side of the opening
        for p0, p1, r in CLOUDS:
            # the inner row of lobes: the phase that leaves no thin scrap of cloud against the ring or collar
            best = None
            for ph in np.arange(0.0, 2.0, 0.1):
                cl, lobes = cloud(p0, p1, r, phase=ph)
                vis = T(cl).intersection(fr["field"])
                pieces = [g for g in getattr(vis.difference(T(lobes[0]).buffer(0.15)), "geoms", []) if g.area > 0.01]
                worst = min(polylabel(g, 0.01).distance(g.exterior) for g in pieces) if pieces else 0
                if best is None or worst > best[0]:
                    best = (worst, cl, lobes)
            regs.append({"poly": T(best[1]), "role": "cloud", "leads": [T(l) for l in best[2]]})
        # the far bank, level
        regs.append({"poly": T(box(-5, Y_BANK, 40, Y_WATER)), "role": "bank"})
        # the river, with rings of ripples spreading from the pad
        rings = [T(LineString(np.c_[pc[0] + a * np.cos(th), pc[1] + 0.4 + b * np.sin(th)]))
                 for a, b in ((10.6, 2.0), (14.2, 3.0))]
        regs.append({"poly": T(box(-5, Y_WATER, 40, 40)), "role": "river", "leads": rings})
        return regs

    # ---------------------------------------------------------------- textures (mm)
    def t_light(p, ctx):
        reg = p.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        return [LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, 110, endpoint=False)]

    def t_river(p, ctx):
        reg = p.buffer(-0.12)
        x0, y0, x1, y1 = p.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.45)):
            x = x0 - (0.9 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 1.5, y)]).intersection(reg))
                x += 1.95
        return out

    def t_quills(p, ctx):
        reg = p.buffer(-0.08)
        roots = list(D["roots"].values())
        src = np.array(min(roots, key=lambda q: Point(*q).distance(ctx.Tinv(p))))
        src = ctx.Tp([src])[0]
        far = max(np.hypot(*(np.array(c) - src)) for c in p.exterior.coords)
        n = int(2 * np.pi * far / 0.38)
        return [LineString([src, src + far * 1.05 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]

    textures = dict(frog_textures(F))
    textures.update({
        "sky": lambda p, c: hatch(p.buffer(-0.1), 0.32, 0), "light": t_light,
        "cloud": lambda p, c: [],
        "bank": lambda p, c: hatch(p.buffer(-0.1), 0.42, 45), "river": t_river,
        "pad": lambda p, c: hatch(p.buffer(-0.1), 0.42, -45),
        "dove_quills": t_quills, "reed": lambda p, c: hatch(p.buffer(-0.1), 0.42, 45),
        "rush_head": lambda p, c: hatch(p.buffer(-0.1), 0.32, 45) + hatch(p.buffer(-0.1), 0.32, -45),
    })

    return Subject(
        name="hopkins-frog-jordan",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=F["toe_lines"],
        eyes=[F["nostril"], D["eye"]],
        halo=(F["Pt"]((8.6, -8.6)), 4.6),
        avoid=[D["axis"]],
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
