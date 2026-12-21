"""Behemoth the Hippopotamus - "Behold now behemoth... he eateth grass as an ox" (Job 40:15-23).

God himself boasted of Behemoth to Job: he eateth grass as an ox, his strength is in his loins,
he drinketh up a river and hasteth not. Behemoth took this as a compliment and hasted not for
several centuries.

A bright day on the Jordan. Behemoth stands four-square in the river, which comes up only to his
ankles (he has been drinking it), chewing a mouthful of grass with his eyes half shut, haloed; the
joke is his immense, unhurried calm. His great barrel body is grey-purple glass, his head is lit.
The snowy peaks of Lebanon stand behind him on the left with bulrushes in front of them, a reed leaf
runs up the window's edge, the river lies level across the bottom with rings spreading round his
legs, and a lotus floats on its pad under his chin. The sun is the hole: its rays fill the sky.

The hippo itself is shared with the reverse (_behemoth_hippo_common.py). Design units are close to
mm on the medallion (the builder lands at a scale of about 0.96; the scenery goes through ctx.T, so
it stays registered to him whatever the exact fit).
"""
import os
import sys

import numpy as np
from shapely import set_precision
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
from _behemoth_hippo_common import hatch, hippo, hippo_role, place  # noqa: E402
from medallion_lib import Subject, catmull, flat  # noqa: E402

SC, OX, OY = 0.928, 3.31, 28.16    # the hippo's local frame -> mm (scale, rump x, ground y)
WATER = OY - 0.9 * SC              # the waterline at his ankles (mm)
Y_H = 20.4                         # horizon: the foot of the mountains, the far edge of the river


def clean(g):
    return set_precision(g.buffer(0), 0.002)


def leaf(root, ang, length, w, droop, n=30):
    """A leaf from root, heading at ang (deg, y down), arching down by droop: widest a third of
    the way out, a soft point at the tip."""
    a = np.radians(ang)
    d = np.array([np.cos(a), np.sin(a)])
    t = np.linspace(0, 1, n)
    c = np.asarray(root, float)[None, :] + np.outer(t * length, d) + np.outer(droop * t ** 2, [0.0, 1.0])
    seg = np.diff(c, axis=0)
    tg = np.vstack([seg, seg[-1:]]); tg /= np.linalg.norm(tg, axis=1)[:, None]
    nn = np.c_[-tg[:, 1], tg[:, 0]]
    wd = (0.5 + (w - 0.5) * np.sin(np.pi * np.clip(t, 0, 1) ** 0.7)) / 2
    wd[-1] = 0.02
    return Polygon(np.vstack([c + nn * wd[:, None], (c - nn * wd[:, None])[::-1]])).buffer(0)


def blade(pts, w, w0=None, n=40):
    """A tapered blade along a smooth centreline: w0 at the root, widest (w) a third of the way up,
    a soft point at the tip."""
    c = catmull(pts, n=n)
    seg = np.diff(c, axis=0)
    tg = np.vstack([seg, seg[-1:]]); tg /= np.linalg.norm(tg, axis=1)[:, None]
    nn = np.c_[-tg[:, 1], tg[:, 0]]
    t = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]; t /= t[-1]
    w0 = w if w0 is None else w0
    wd = np.where(t < 0.33, w0 + (w - w0) * t / 0.33, w * (1 - (t - 0.33) / 0.67) ** 0.8 + 0.04) / 2
    return Polygon(np.vstack([c + nn * wd[:, None], (c - nn * wd[:, None])[::-1]])).buffer(0)


def build(style):
    H = place(hippo("graze"), SC, OX, OY)
    Pt = H["Pt"]

    # ---------------- he stands in the shallows: cut off at his ankles ----------------
    above = box(-10, -10, 45, WATER)
    sil = clean(H["silhouette"].intersection(above))

    # ---------------- a mouthful of grass: one tuft from between his lips, fanned forward and down ----------------
    mf = np.array(H["mouth_front"], float)
    R0 = mf + (-0.45, 0.25)
    BLADES = [(10, 3.3), (36, 3.8), (62, 4.0), (88, 3.6), (113, 2.9)]          # (angle, length)
    pts, veins = [tuple(R0 + (-0.9, -0.45))], []
    for i, (ang, L) in enumerate(BLADES):
        a_ = np.radians(ang)
        tip = R0 + L * np.array([np.cos(a_), np.sin(a_)]) + (0, 0.09 * L * L * max(np.cos(a_), 0))
        if i:
            am = np.radians((BLADES[i - 1][0] + ang) / 2)
            v = R0 + 0.5 * (BLADES[i - 1][1] + L) / 2 * np.array([np.cos(am), np.sin(am)])
            pts.append(tuple(v))
            veins.append(LineString([R0 + 0.5 * (v - R0), v - 0.3 * (v - R0) / np.linalg.norm(v - R0)]))
        pts.append(tuple(tip))
    pts.append(tuple(R0 + (-0.9, 0.65)))
    tuft = clean(Polygon(pts).buffer(0.08, join_style=2).buffer(-0.08, join_style=2)
                 .difference(H["body"].buffer(-0.02)))

    parts = [sil, tuft]
    leads = [l.intersection(above) for l in H["leads"]]
    leads.append(H["body"].exterior.intersection(tuft.buffer(0.05)))   # his lips close over the tuft

    def role_of(pt, pane):
        if tuft.buffer(0.03).contains(pt) and not H["body"].buffer(-0.1).contains(pt):
            return "tuft"
        return hippo_role(H, pt)

    # ---------------- the landscape (mm) ----------------
    def mountain(apex, x0, x1, ridge_foot, snow):
        """A faceted peak: lit face on the left, shaded face on the right, a jagged snow cap."""
        base = Y_H + 0.5
        lit = Polygon([apex, (x0, base), (ridge_foot, base)])
        shade = Polygon([apex, (ridge_foot, base), (x1, base)])
        cap = Polygon(snow + [(apex[0] + 20, apex[1] - 20), (apex[0] - 20, apex[1] - 20)]).buffer(0)
        return lit, shade, cap.intersection(unary_union([lit, shade]))

    PEAKS = [
        ((8.6, 10.0), -4.0, 17.0, 10.8, [(4.0, 11.6), (6.3, 12.6), (7.4, 13.5), (8.4, 12.7), (9.6, 13.6),
                                         (10.6, 12.8), (13.0, 12.7)]),
        ((13.2, 14.0), 8.0, 20.0, 13.9, [(8.0, 15.6), (11.8, 15.6), (12.7, 16.2), (13.6, 15.6), (14.8, 16.2),
                                         (20.0, 16.2)]),
    ]

    # reeds at the river's edge on the left, behind him: a long leaf up the window's edge (it also fills
    # the narrow gap between his rump and the ring) and two bulrushes
    REEDS = [blade([(5.2, 28.8), (3.7, 23.0), (2.8, 18.0), (3.1, 14.6), (4.2, 11.9)], 2.1, 1.8)]
    RUSH = [((5.6, 18.2), (5.3, 16.6), (5.05, 14.0)), ((7.6, 18.2), (7.85, 17.2), (8.2, 14.7))]

    def rush(foot, neck, top):
        stem = LineString([foot, neck]).buffer(0.13, cap_style=2)
        d = np.array(top) - np.array(neck); L = np.linalg.norm(d); d /= L
        nrm = np.array([-d[1], d[0]])
        head = Polygon([tuple(np.array(neck) + d * L * t + nrm * 0.5 * np.sin(np.pi * t) ** 0.35 * (1 if s else -1))
                        for s in (1, 0) for t in (np.linspace(0, 1, 16) if s else np.linspace(1, 0, 16))]).buffer(0)
        spike = LineString([top, np.array(top) + d * 0.7]).buffer(0.12, cap_style=2)
        return stem.union(spike), head

    # a lotus floating under his chin: five petals in three layers (outer, inner, middle) on its pad
    LC = np.array([24.0, 30.2])
    PET = [(-162, 2.3, 1.55, 0.2), (-18, 2.3, 1.55, 0.2), (-126, 2.3, 1.3, 0.0), (-54, 2.3, 1.3, 0.0),
           (-90, 2.4, 1.4, 0.0)]                                  # back to front: outer, inner, middle
    petals = [clean(leaf(LC, ang, L, w, dr)) for ang, L, w, dr in PET]
    pad = Polygon([(LC[0] + 2.3 * np.cos(t), LC[1] + 0.45 + 0.45 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 72)])

    # the hippo's legs (mm): the shade under his belly lies between them
    HN, FN = Pt((4.8, 0))[0], Pt((17.7, 0))[0]
    HP, FP = Pt((6.75, 0))[0], Pt((15.725, 0))[0]           # middles of the hind and fore pairs

    def scenery(ctx, fr):
        T = ctx.T
        regs = []
        for apex, x0, x1, rf, snow in PEAKS:
            lit, shade, cap = mountain(apex, x0, x1, rf, snow)
            regs.append({"poly": T(clean(shade)), "role": "rock_shade"})
            regs.append({"poly": T(clean(lit)), "role": "rock_lit"})
            regs.append({"poly": T(clean(cap)), "role": "snow", "leads": [T(LineString([apex, (rf, Y_H + 0.5)]))]})
        # the Jordan, drunk down to his ankles. Ripples: the near halves of rings round his legs, each
        # starting and ending on the waterline lead (the far water, behind his legs, is a separate pane)
        th = np.linspace(0, np.pi, 61)
        rings = [T(LineString(np.c_[cx + rx * np.cos(th), WATER + ry * np.sin(th)]))
                 for cx, rx, ry in ((HP, 3.4, 0.95), (FP, 3.5, 0.95), ((HP + FP) / 2, 9.0, 2.0))]
        regs.append({"poly": T(box(-5, Y_H, 40, WATER)), "role": "river"})
        regs.append({"poly": T(box(HN, Y_H, FN, WATER)), "role": "shade_water"})     # under his belly
        regs.append({"poly": T(box(-5, WATER, 40, 40)), "role": "river", "leads": rings})
        for r in REEDS:
            regs.append({"poly": T(clean(r)), "role": "reed"})
        for foot, neck, top in RUSH:
            stem, head = rush(foot, neck, top)
            regs.append({"poly": T(clean(stem)), "role": "reed"})
            regs.append({"poly": T(clean(head)), "role": "rush"})
        for i, pt_ in enumerate(petals):
            regs.append({"poly": T(pt_), "role": "petal" if i == 4 else "petal_back"})
        regs.append({"poly": T(clean(pad)), "role": "pad"})                    # in front of the flower's foot
        return regs

    # ---------------- textures (mm) ----------------
    LIGHT = np.array([-0.6, -0.8])

    def hide_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.32, 60) + hatch(pane.buffer(-0.08), 0.32, -30)

    def hide_belly(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.36, 90)

    def river(pane, ctx):
        """Still, shallow water: long level dashes."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.45)):
            x = x0 - (0.9 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 1.5, y)]).intersection(reg))
                x += 1.95
        return out

    def tuft_t(pane, ctx):
        """Fresh grass: green glass, the blades painted in."""
        return hatch(pane.buffer(-0.1), 0.4, 45) + [g for v in veins for g in flat(ctx.T(v).intersection(pane))]

    def hide(pane, ctx):
        """Smooth hide: clear glass, a few shading strokes on the side away from the light."""
        away = pane.difference(translate(pane, LIGHT[0] * 0.75, LIGHT[1] * 0.75))
        return hatch(away.buffer(-0.1), 0.3, -35)

    def body_hide(pane, ctx):
        """His great grey-purple body (heraldic purple: hatched one way); the head is lit."""
        return hatch(pane.buffer(-0.1), 0.52, -45)

    textures = {"hide": body_hide, "hide_head": hide, "hide_muzzle": hide, "hide_jaw": hide, "hide_ear": hide,
                "hide_far": hide_far, "hide_belly": hide_belly, "river": river,
                "shade_water": lambda p, c: hatch(p.buffer(-0.08), 0.3, 0),
                "rock_lit": lambda p, c: [], "rock_shade": lambda p, c: hatch(p.buffer(-0.1), 0.36, 60),
                "snow": lambda p, c: [], "reed": lambda p, c: hatch(p.buffer(-0.08), 0.4, 45),
                "rush": lambda p, c: hatch(p.buffer(-0.08), 0.3, 45) + hatch(p.buffer(-0.08), 0.3, -45),
                "pad": lambda p, c: hatch(p.buffer(-0.08), 0.36, 45),
                "petal": lambda p, c: [], "petal_back": lambda p, c: hatch(p.buffer(-0.08), 0.36, 90),
                "tuft": tuft_t}

    details = [d.intersection(above) for d in H["details"]]

    return Subject(
        name="behemoth-hippo",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=[H["eye"]],
        halo=H["halo"],
        scenery=scenery,
        textures=textures,
    )
