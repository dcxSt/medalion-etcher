"""Phineas the Pufferfish - Tobias and the fish (Tobit 6:2). Reverse of phineas-pufferfish.

Long before Galilee, when he was young and had not yet learned to puff, Phineas lived in the river
Tigris. A boy named Tobias came down to the water to wash his feet, and Phineas leapt out at his
foot; the archangel travelling with the boy told him to catch the fish and keep its gall, which
later cured his father's blindness.

Phineas (the shared figure in _phineas_pufferfish_common.py), haloed, is the young fish here: not
blown up, a sleek blunt-headed torpedo with the same big lidded eye, pursed lips, spotted back and
fan tail. He shoots up out of the river on a long diagonal, his tail still under the surface (seen
through the water), and nips the big toe of the boy's bare foot, which is stepping down toward the
water from under the embroidered hem of a red travelling robe (the boy himself is outside the
window, at the right). In the upper left the great wing of the archangel Raphael reaches in from
behind the window's edge: three rows of feathers, dotted coverts, plain secondaries, long hatched
primaries. Bulrushes stand in the level river at the lower right. Daylight: even wedges of light
from the hole, alternating glow rings and plain glass.

Design units are mm on the medallion; the layout is pinned at about 1:1 (the fit is set by the hem
of the robe on the ring at the upper right, his tail on the ring at the lower left and his halo
under the collar; scenery() warns if the placement moves). The scenery is placed with ctx.T, so it
follows the fish if the placement moves a little.
"""
import os
import sys

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
from medallion_lib import Subject, catmull, flat  # noqa: E402
import _phineas_pufferfish_common as pc  # noqa: E402

LIPS_AT = (23.01, 19.18)       # the front of his lips, on the boy's big toe (mm)
S = 1.141
ROT = -22.0                    # nose up: he is leaping
BEND = 0.035                   # his back arched in the leap
Y_W = 22.6                     # the river's surface

# the boy's bare foot and shin as one outline, in the foot's own frame: toes at the left (x = 0), sole on
# y = 0; the shin leaves the ankle at SHIN_LEAN degrees (in this frame) and runs SHIN up under the hem
FOOT_ROT = -25.0               # heel up, toes down: he is stepping into the river
FS = 1.037                     # the foot's scale
SHIN = 2.6                     # how much shin shows below the hem
SHIN_LEAN = 46.0               # the shin's lean from the foot's vertical (the leg comes down from the right)
SHIN_W = 1.6


def foot_outline():
    a = np.radians(SHIN_LEAN)
    up = np.array([np.sin(a), -np.cos(a)])
    side = np.array([np.cos(a), np.sin(a)])
    f0 = np.array([3.55, -2.55])                   # front of the ankle
    top_f = f0 + up * SHIN
    top_b = top_f + side * SHIN_W
    pts = [(0.0, -0.32), (0.2, -0.78), (0.72, -1.02), (1.3, -1.0), (2.2, -1.38), (2.95, -1.9), tuple(f0),
           tuple(f0 + up * SHIN * 0.5), tuple(top_f), tuple(top_b), tuple(top_b - up * SHIN * 0.55),
           (5.45, -1.95), (5.5, -1.1), (5.25, -0.3), (4.5, 0.05), (3.1, -0.12), (1.5, 0.05), (0.4, 0.06)]
    return pts, top_f, top_b


TOES = [[(0.68, -0.95), (0.76, -0.5), (0.62, -0.04)], [(1.3, -0.98), (1.38, -0.52), (1.27, -0.02)]]
HEM_H = 1.45                   # the embroidered band at the bottom of the robe
HEM_END = 40.0                 # the subject's piece of the hem ends here; the rest of it is scenery
R_FIT = 15.255 - 0.225 - 0.125  # the subject may reach this far from the centre (the ring's fit limit)


def fish_at(lips):
    """Place him so the front of his lips is at `lips`."""
    f0 = pc.Puffer("sleek", H=(0, 0), s=S, rot=ROT, bend=BEND)
    p = np.array(f0.P((6.62, 0.05)))
    return tuple(np.array(lips) - p)


def build(style):
    f = pc.Puffer("sleek", H=fish_at(LIPS_AT), s=S, rot=ROT, bend=BEND, gaze=(0.12, 0.1))
    toe_at = np.array(LIPS_AT)

    # ---------------- the boy: foot and shin, the hem of his robe ----------------
    def fp(g):
        g = affinity.scale(g, FS, FS, origin=(0, 0))
        g = affinity.rotate(g, FOOT_ROT, origin=(0, 0))
        return affinity.translate(g, toe_at[0] - 0.05, toe_at[1] + 0.12)
    pts, top_f, top_b = foot_outline()
    foot = fp(Polygon(catmull(pts, closed=True, n=8)).buffer(0))
    toes = [fp(LineString(catmull(t, n=5))) for t in TOES]
    # the hem: a band across the bottom of the robe, from just left of his shin to the ring
    (fx, fy), (bx, by) = fp(Point(*top_f)).coords[0], fp(Point(*top_b)).coords[0]
    hy = (fy + by) / 2 + 0.25                       # the hem's bottom edge, over the top of the shin
    hx = fx - 0.55
    xs = np.linspace(hx, 40, 80)
    bottom = [(x, hy + 0.12 * np.sin((x - hx) * 2.3) - 0.03 * (x - hx)) for x in xs]
    band = Polygon(bottom + [(40, hy - HEM_H - 0.3), (hx + 0.35, hy - HEM_H)]).buffer(0)
    band = band.intersection(Point(17.5, 17.5).buffer(R_FIT - 0.01, 256)).intersection(box(-5, -5, HEM_END, 40)).buffer(0)
    foot = foot.difference(band.buffer(-0.001)).buffer(0)

    parts = f.parts + [foot, band]
    leads = f.leads() + [f.lips.exterior.intersection(foot.buffer(0.02)),
                         band.exterior.intersection(foot.buffer(0.02))]

    def role_of(pt, pane):
        if band.buffer(0.03).contains(pt):
            return "hem"
        if foot.buffer(0.03).contains(pt) and not f.lips.buffer(-0.05).contains(pt):
            return "foot"
        r = f.role(pt) or "clear"
        if r == "pf_tail" and pane.centroid.y > Y_W:  # his tail is still under the water
            return "sub_" + r
        return r

    # ---------------- the scene (mm) ----------------
    # the robe above the hem, its front edge rising out of the window
    robe = Polygon([(hx + 0.35, hy - HEM_H + 0.02), (hx + 1.2, -5.0), (40, -5.0), (40, hy - HEM_H - 0.28)]).buffer(0)
    folds = [LineString([(hx + 2.6, hy - HEM_H - 0.1), (hx + 2.9, hy - 5.5), (hx + 2.7, hy - 12)])]

    # the archangel's wing: it reaches in from behind the ring at the upper left; we see three rows of
    # feathers (coverts, secondaries, long primaries), their pointed tips sweeping toward the scene
    MID = np.array([17.5, 17.5])

    def feather_row(a, b, n, bulge, mid_push, peak=0.6):
        """A row's edge from a to b: n pointed feather tips bulging toward the middle of the window, each tip
        swept toward b. Returns the edge points and, for each notch between feathers, the inward normal."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        base = catmull([tuple(a), tuple((a + b) / 2 + mid_push), tuple(b)], n=40)
        L = np.cumsum(np.r_[0, np.linalg.norm(np.diff(base, axis=0), axis=1)])
        notch = [base[np.argmin(abs(L - L[-1] * i / n))] for i in range(n + 1)]
        pts, nrms = [], []
        for i in range(n):
            p, q = notch[i], notch[i + 1]
            m, t = (p + q) / 2, q - p
            nrm = np.array([t[1], -t[0]]) / np.linalg.norm(t)
            if (MID - m) @ nrm < 0:
                nrm = -nrm
            nrms.append(nrm)
            for u in np.linspace(0, 1, 16, endpoint=False):
                v = u / peak if u < peak else (1 - u) / (1 - peak)          # 0 -> 1 at the tip -> 0
                h = 1 - (1 - v) ** 1.6
                pts.append(tuple(p + t * u + nrm * bulge * np.linalg.norm(t) * h))
        pts.append(tuple(notch[-1]))
        return pts, notch, nrms
    far = [(-6, 30), (-6, -6), (16, -6)]
    prim_edge, prim_notch, prim_n = feather_row((1.2, 22.8), (12.8, 8.2), 6, 0.78, np.array([2.4, 1.2]))
    sec_edge, sec_notch, sec_n = feather_row((0.6, 19.6), (12.5, 6.1), 7, 0.5, np.array([2.0, 1.0]))
    cov_edge, cov_notch, cov_n = feather_row((0.7, 15.9), (12.6, 3.4), 8, 0.36, np.array([1.6, 0.8]))
    wing = Polygon(prim_edge + far[::-1]).buffer(0)
    secondaries = Polygon(sec_edge + far[::-1]).buffer(0)
    coverts = Polygon(cov_edge + far[::-1]).buffer(0)
    # the leads between neighbouring feathers run back from each notch into the row behind
    quills = [LineString([tuple(p), tuple(p - n * 7.0)]) for p, n in zip(prim_notch[1:-1], prim_n[1:])]
    quills2 = [LineString([tuple(p), tuple(p - n * 7.0)]) for p, n in zip(sec_notch[1:-1], sec_n[1:])]

    # bulrushes standing in the river at the lower right, and a long leaf
    def blade(pts, w0, w1):
        c = np.array(catmull(pts, n=12))
        t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
        nrm = np.c_[-t[:, 1], t[:, 0]]
        u = np.linspace(0, 1, len(c))
        ww = (w0 + (w1 - w0) * u) / 2
        return Polygon(np.vstack([c + nrm * ww[:, None], (c - nrm * ww[:, None])[::-1]])).buffer(0)

    def rush(foot, neck, top, w=1.05):
        """A bulrush: a thin black stem (too thin for glass, so it etches solid), a slim pointed head, a spike."""
        stem = LineString([foot, neck]).buffer(0.13, cap_style=2)
        d = np.array(top) - np.array(neck); L = np.linalg.norm(d); d /= L
        nrm = np.array([-d[1], d[0]])
        head = Polygon([tuple(np.array(neck) + d * L * t + nrm * w / 2 * np.sin(np.pi * t) ** 0.35 * (1 if s_ else -1))
                        for s_ in (1, 0) for t in (np.linspace(0, 1, 16) if s_ else np.linspace(1, 0, 16))]).buffer(0)
        spike = LineString([top, np.array(top) + d * 0.8]).buffer(0.12, cap_style=2)
        return unary_union([stem, spike]), head
    RUSHES = [rush((24.0, 34), (23.8, 26.9), (23.5, 24.2)), rush((25.9, 34), (26.1, 25.6), (26.4, 22.9)),
              rush((27.7, 34), (28.0, 27.4), (28.4, 24.8))]
    LEAVES = [blade([(21.8, 34), (21.5, 30.6), (20.3, 28.4), (18.6, 27.2)], 1.3, 0.12)]

    def scenery(ctx, fr):
        if abs(ctx.k - 1) > 0.01 or np.hypot(*ctx.off) > 0.2:
            print("WARNING: placement moved: k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []
        for i, a in enumerate(np.arange(-180, 181, 22.5)):
            a0, a1 = np.radians(a - 11.25), np.radians(a + 11.25)
            regs.append({"poly": Polygon([tuple(hc), tuple(hc + 40 * np.array([np.cos(a0), np.sin(a0)])),
                                          tuple(hc + 40 * np.array([np.cos(a1), np.sin(a1)]))]),
                         "role": "sky_a" if i % 2 else "sky_b"})
        # two long currents divide the river into bands
        currents = [LineString([(x, yc + 0.22 * np.sin((x + ph) * 2 * np.pi / 7.5)) for x in np.arange(-2, 40, 0.1)])
                    for yc, ph in ((26.9, 0.0), (30.2, 2.6))]
        regs.append({"poly": T(box(-5, Y_W, 40, 40)), "role": "river", "leads": [T(c_) for c_ in currents]})
        for stem, hd in RUSHES:
            regs.append({"poly": T(stem), "role": "stem"})
            regs.append({"poly": T(hd), "role": "reed_head"})
        for lf in LEAVES:                             # the leaves in front of the stalks
            regs.append({"poly": T(lf), "role": "leaf"})
        regs.append({"poly": T(robe), "role": "robe", "leads": [T(l) for l in folds]})
        regs.append({"poly": T(wing), "role": "primaries", "leads": [T(q) for q in quills]})
        regs.append({"poly": T(secondaries), "role": "secondaries", "leads": [T(q) for q in quills2]})
        regs.append({"poly": T(coverts), "role": "coverts"})
        for r in regs:
            r["poly"] = shapely.set_precision(r["poly"].buffer(0), 0.002)
        return pc.tidy(regs, fr["avail"], hard=("robe", "primaries", "secondaries", "coverts", "stem", "reed_head", "leaf"))

    # ---------------- textures (mm) ----------------
    def river(pane, ctx):
        """The Tigris: rows of small waves."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.5)):
            x = x0 - (0.55 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString(catmull([(x, y), (x + 0.3, y - 0.14), (x + 0.6, y), (x + 0.9, y)], n=6)).intersection(reg))
                x += 1.25
        return out

    def dots(pane, ctx, pitch=0.6, r=0.07):
        reg = pane.buffer(-0.18)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.25, y1, pitch * 0.85)):
            for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
                if reg.contains(Point(x, y)):
                    out.append(Point(x, y).buffer(r, 8).exterior)
        return out

    def hem_tex(pane, ctx):
        """The embroidered hem: a row of small rings along the band."""
        reg = pane.buffer(-0.14)
        out = []
        x0, _, x1, _ = reg.bounds
        for x in np.arange(x0 + 0.3, x1, 0.62):
            seg = LineString([(x, 0), (x, 40)]).intersection(reg)
            if seg.is_empty:
                continue
            ring = seg.centroid.buffer(0.17, 12)
            if reg.contains(ring):
                out.append(LineString(ring.exterior.coords))
        return out

    textures = {
        "pf_back": lambda p, c: pc.spines_tex(p, c, f.centre_mm(c), pitch=0.8, dash=0.36, spot_every=2.5),
        "pf_face": lambda p, c: [],
        "pf_belly": lambda p, c: [],
        "pf_eye": lambda p, c: [],
        "pf_lid": lambda p, c: pc.hatch(p.buffer(-0.1), 0.3, 0),
        "pf_fin": lambda p, c: pc.fin_rays(p, f.fin_root_mm(c, p)),
        "pf_tail": lambda p, c: pc.fin_rays(p, f.fin_root_mm(c, p)),
        "pf_lips": lambda p, c: [],
        "foot": lambda p, c: [],
        "hem": hem_tex,
        "river": river,
        "robe": lambda p, c: pc.hatch(p.buffer(-0.08), 0.4, 90),
        "primaries": lambda p, c: pc.hatch(p.buffer(-0.16), 0.46, 50),
        "secondaries": lambda p, c: [],
        "coverts": lambda p, c: dots(p, c, 0.55, 0.07),
        "leaf": lambda p, c: pc.hatch(p.buffer(-0.12), 0.4, 45),
        "stem": lambda p, c: [],
        "reed_head": lambda p, c: pc.hatch(p.buffer(-0.08), 0.3, 45) + pc.hatch(p.buffer(-0.08), 0.3, -45),
    }
    textures["sub_pf_tail"] = river                   # his tail, seen through the water

    return Subject(
        name="phineas-pufferfish-tobias",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=f.details() + toes,
        eyes=f.eyes(),
        halo=(f.P((3.0, -1.5)), 4.3),
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
