"""Leviathan the Crocodile - Moses in the bulrushes (Exodus 2:3). Reverse of leviathan-crocodile.

What the Book of Job does not mention is that when a mother hid her baby in a basket among the bulrushes of
the Nile, it was Leviathan who floated beside it all day and saw off the other crocodiles until the
princess came down to bathe.

Morning on the Nile, seen from the water. Leviathan (the same crocodile as the front, from
_leviathan_crocodile_common.py, now facing left and haloed) floats low in the river, his legs tucked
against his sides as crocodiles swim, his back and ringed tail standing above the far bank against the
sky. He has bowed his long head over the little ark of bulrushes floating beside him: his lid lifted, his
eye turned back and down to watch it, his mouth curling up at the corner, a soft crease under the eye. The
basket - woven (blocks of basketwork), with a rolled, corded rim - holds the baby under a soft white
blanket, the head end higher, and one tiny hand held up out of it toward him. Tall bulrushes stand in the
water on the left and two short ones on the right; the basket's waterline runs out to the ring, with small
waves in front.

The tender coin to the front's dry one: there the sun blazes out of the hole in radial wedges; here a calm
dawn sky lies in level bands of glass (blue lines, gold stipple). Far off on the right the princess's
palace stands on its terrace (dressed stone), a portico of two papyrus columns on top and a flight of
steps going down to the water.

Design units are mm on the medallion; the crocodile and the basket pin the fit at about 1:1 (scenery()
warns if the placement moves).
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _leviathan_crocodile_common import (clean, croc, croc_details, croc_role, croc_textures, hatch,  # noqa: E402
                                         place, smooth, tidy)
from medallion_lib import Subject, catmull, flat  # noqa: E402

CS, CX, CY = 1.06241, 24.72, 23.549   # the crocodile (mirrored: facing left): scale, where his local origin lies
Y_FAR = 20.3                          # the far bank: low behind him (we see him from the water)
BASKET = (14.4, 27.9)                 # the middle of the basket's rim
WL_B = 28.9                           # the basket's own waterline: the near water's surface
RUSHES = [((4.8, 34.0), (4.1, 10.2)), ((6.4, 34.0), (6.7, 8.2)),         # (foot, top of the spike)
          ((23.9, 31.0), (24.3, 23.3)), ((25.8, 30.6), (26.7, 24.4))]
STAIR = (7, 0.6)                      # the palace steps: how many, and the depth of each
SKY_BANDS = [6.2, 9.4, 12.4, 15.2]    # level leads across the dawn sky
HALO = ((11.6, -4.9), 3.3)            # (his local frame) behind his skull


def raised_hand(wrist, up=(0.0, -1.0), w=1.6, h=1.9):
    """A tiny open hand held up: a broad palm, four round fingertips along its top, the thumb standing out to
    one side. Returns the hand and the painted lines between its fingers."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    side = np.array([-up[1], up[0]])
    wr = np.asarray(wrist, float)

    def P(u, v):
        return tuple(wr + up * v + side * u)
    palm = smooth([P(-0.38 * w, 0.0), P(-0.5 * w, 0.45 * h), P(-0.42 * w, 0.8 * h), P(0.42 * w, 0.8 * h),
                   P(0.5 * w, 0.5 * h), P(0.38 * w, 0.0)], n=8)
    tips = [Point(*P(u * w, 0.84 * h)).buffer(0.13 * w, 20) for u in (-0.31, -0.105, 0.105, 0.31)]
    thumb = LineString([P(0.32 * w, 0.18 * h), P(0.8 * w, 0.52 * h)]).buffer(0.2 * w, cap_style=1)
    hand = unary_union([palm, thumb] + tips).buffer(0.04).buffer(-0.04)
    gaps = [LineString([P(u * w, 0.5 * h), P(u * w, 0.86 * h)]) for u in (-0.21, 0.0, 0.21)]
    return hand, gaps


def basket(bx, by, k=1.18):
    """The little ark of bulrushes: a woven, boat-shaped basket with a rolled rim; in it the baby under a soft
    blanket (the baby's shape under it, the head end higher, a fold down the middle) and one tiny hand held up
    out of the blanket on a little arm."""
    body = Polygon(list(catmull([(bx - 4.5, by - 0.5), (bx - 4.1, by + 1.0), (bx - 2.7, by + 2.15), (bx, by + 2.45),
                                 (bx + 2.7, by + 2.15), (bx + 4.1, by + 1.0), (bx + 4.5, by - 0.5)], n=10)) +
                   [(bx + 3.9, by + 0.1), (bx - 3.9, by + 0.1)]).buffer(0)
    rim = smooth([(bx - 4.8, by - 0.72), (bx - 4.35, by - 0.95), (bx - 2.0, by - 0.48), (bx, by - 0.44),
                  (bx + 2.0, by - 0.48), (bx + 4.35, by - 0.95), (bx + 4.8, by - 0.72), (bx + 4.2, by + 0.38),
                  (bx, by + 0.48), (bx - 4.2, by + 0.38)], n=8)
    blanket = smooth([(bx - 3.5, by - 0.35), (bx - 3.6, by - 1.3), (bx - 2.85, by - 2.25), (bx - 1.6, by - 2.45),
                      (bx - 0.6, by - 2.0), (bx + 0.9, by - 1.85), (bx + 2.4, by - 1.6), (bx + 3.45, by - 0.5)], n=10)
    fold = LineString(catmull([(bx - 0.6, by - 2.0), (bx - 0.85, by - 1.2), (bx - 0.7, by - 0.3)], n=8))
    cuff = np.array([bx - 0.2, by - 1.6])
    wrist = cuff + np.array([-0.07, -0.95])
    t = np.linspace(0, 1, 12)
    c = cuff[None, :] + np.outer(t, wrist - cuff)
    nrm = np.array([1.0, -0.07]) / np.hypot(1.0, 0.07)
    wd = (0.78 - 0.2 * t)[:, None] / 2                       # a little arm, tapering to the wrist
    arm = Polygon(np.vstack([c + nrm * wd, (c - nrm * wd)[::-1]])).buffer(0)
    hand, gaps = raised_hand(wrist + np.array([0.0, 0.12]), up=(-0.07, -1.0), w=1.5, h=1.65)

    def S(g):
        return affinity.scale(g, k, k, origin=(bx, by))
    body, rim, blanket, fold, arm, hand = (S(g) for g in (body, rim, blanket, fold, arm, hand))
    return dict(body=body, rim=rim, blanket=blanket, fold=fold, hand=unary_union([arm, hand]),
                fingers=[S(g) for g in gaps],
                sil=clean(unary_union([body, rim, blanket, arm, hand]).buffer(0.05).buffer(-0.05)))


def palace():
    """The princess's palace on the far bank: a terrace of dressed stone, a portico of two papyrus columns
    under a lintel, and a flight of steps going down to the water. Returns steps, terrace, tread lines, portico."""
    top, x0, base = 13.2, 26.3, Y_FAR + 0.5
    n, run = STAIR
    rise = (base - top) / n
    outline = [(x0, top)]
    for i in range(n):
        x, y = x0 - i * run, top + i * rise
        outline += [(x - run, y), (x - run, y + rise)]
    outline += [(x0 - n * run - 0.5, base), (40, base), (40, top)]
    whole = Polygon(outline).buffer(0)
    steps = whole.intersection(box(-40, -40, x0, 40))
    terrace = whole.difference(box(-40, -40, x0, 40))
    treads = [LineString([(x0 - (i + 1) * run, top + i * rise), (x0, top + i * rise)]) for i in range(1, n)]
    cxs = (x0 + 0.45, x0 + 2.55)
    cols = [box(cx - 0.45, 9.8, cx + 0.45, top) for cx in cxs]
    caps = [Polygon([(cx - 0.45, 10.4), (cx - 0.75, 9.8), (cx + 0.75, 9.8), (cx + 0.45, 10.4)]) for cx in cxs]
    lintel = box(x0 - 0.3, 9.0, 40, 9.8)
    return steps, terrace, treads, unary_union(cols + caps + [lintel])


def bulrush(foot, top, w=1.15, head_len=3.0):
    """A bulrush: a thin stem (it etches as one solid stroke) from the water to a fat cigar of a head, with a
    spike on top (after hopkins-frog-jordan)."""
    foot, top = np.asarray(foot, float), np.asarray(top, float)
    d = top - foot
    d /= np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    neck = top - d * head_len
    stem = LineString([foot, neck]).buffer(0.07, cap_style=2)
    ts = np.linspace(0, 1, 24)
    prof = np.sin(np.pi * ts) ** 0.45 * w / 2
    head = Polygon([tuple(neck + d * head_len * t + nrm * p) for t, p in zip(ts, prof)] +
                   [tuple(neck + d * head_len * t - nrm * p) for t, p in zip(ts[::-1], prof[::-1])]).buffer(0)
    spike = LineString([top - d * 0.1, top + d * 0.8]).buffer(0.07, cap_style=1)
    return clean(unary_union([stem, spike])), clean(head)


def build(style):
    C = place(croc("float"), CS, CX, CY, mirror=True)
    B = basket(*BASKET)
    front = B["sil"].buffer(0.02)                     # the basket floats in front of him
    leads = [l.difference(front) for l in C["leads"]]
    blanket = B["blanket"].difference(B["rim"])
    leads += [B["sil"].exterior, B["rim"].exterior, B["blanket"].exterior.difference(B["rim"].buffer(-0.02)),
              B["fold"].intersection(blanket.buffer(0.04))]

    def role_of(pt, pane):
        if B["sil"].buffer(0.02).contains(pt):
            if B["rim"].buffer(0.02).contains(pt):
                return "rim"
            if B["body"].buffer(0.02).contains(pt):
                return "weave"
            if B["hand"].buffer(0.02).contains(pt):
                return "hand"
            return "blanket"
        return croc_role(C, pt)

    rushes = [bulrush(f, t) for f, t in RUSHES]

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        if abs(ctx.k - 1) > 0.01 or np.hypot(*ctx.off) > 0.2:
            print("WARNING: placement moved: k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        # a calm dawn sky in level bands of glass
        ys = [-5] + SKY_BANDS + [Y_FAR]
        roles = ["dawn_blue", "dawn_pale", "dawn_gold", "dawn_gold_pale", "dawn_blue"]
        regs = [{"poly": T(box(-5, y0, 40, y1)), "role": r} for y0, y1, r in zip(ys[:-1], ys[1:], roles)]
        regs.append({"poly": T(box(-5, Y_FAR, 40, WL_B)), "role": "river"})
        regs.append({"poly": T(box(-5, WL_B, 40, 40)), "role": "near_water"})
        steps, terrace, _, portico = palace()
        regs.append({"poly": T(terrace), "role": "terrace"})
        regs.append({"poly": T(steps), "role": "steps"})
        regs.append({"poly": T(portico), "role": "portico"})
        for stem, head in rushes:
            regs.append({"poly": T(stem), "role": "stem"})
            regs.append({"poly": T(head), "role": "rush_head"})
        return tidy(regs, fr["avail"], hard=("stem", "rush_head", "portico", "terrace", "steps"))

    # ---------------- textures (mm) ----------------
    def weave(pane, ctx, cell=0.72):
        """Basketwork: blocks of short strokes, alternately across and along."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0, y1, cell)):
            for i, x in enumerate(np.arange(x0, x1, cell)):
                cell_p = box(x + 0.06, y + 0.06, x + cell - 0.06, y + cell - 0.06).intersection(reg)
                if not cell_p.is_empty:
                    out += hatch(cell_p, 0.2, 0 if (i + j) % 2 else 90, 0.1)
        return out

    def stipple(pane, ctx, pitch=0.55, r=0.07):
        """Gold glass: a stipple of small rings."""
        reg = pane.buffer(-0.18)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.25, y1, pitch * 0.85)):
            for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
                if reg.contains(Point(x, y)):
                    out.append(Point(x, y).buffer(r, 8).exterior)
        return out

    def masonry(pane, ctx):
        """The terrace wall: big dressed blocks in courses, the joints staggered."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.9, y1 + 0.9, 0.9)):
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
            for x in np.arange(x0 - 2 + (0.9 if j % 2 else 0), x1 + 1, 1.8):
                out += flat(LineString([(x, y - 0.9), (x, y)]).intersection(reg.buffer(-0.08)))
        return [l for l in out if l.length > 0.2]

    def stair(pane, ctx):
        """The flight of steps: a painted line along each tread."""
        return [g for t in palace()[2] for g in flat(ctx.T(t).intersection(pane.buffer(-0.1))) if g.length > 0.2]

    def near_water(pane, ctx):
        """The water in front of the basket: rows of little waves."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.45, y1, 0.55)):
            x = x0 - (0.55 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString(catmull([(x, y), (x + 0.3, y - 0.13), (x + 0.6, y), (x + 0.9, y)], n=6)).intersection(reg))
                x += 1.25
        return out

    def river(pane, ctx):
        """The river behind: broken level strokes, still water."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.48)):
            x = x0 - (0.9 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 1.4, y)]).intersection(reg))
                x += 1.9
        return out

    def soft_folds(pane, ctx):
        """The blanket: a few soft folds draped over the baby (painted), on clear glass."""
        reg = pane.buffer(-0.22)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = pane.bounds
        out = []
        for f in (0.35, 0.68):
            x = x0 + (x1 - x0) * f
            out += flat(LineString(catmull([(x - 0.35, y0), (x - 0.1, (y0 + y1) / 2), (x + 0.1, y1)], n=8)).intersection(reg))
        return [l for l in out if l.length > 0.3]

    def crossed(p, c):
        return hatch(p.buffer(-0.1), 0.3, 45) + hatch(p.buffer(-0.1), 0.3, -45)

    textures = croc_textures()
    textures.update({
        "dawn_blue": lambda p, c: hatch(p.buffer(-0.1), 0.34, 0), "dawn_pale": lambda p, c: hatch(p.buffer(-0.1), 0.62, 0),
        "dawn_gold": stipple, "dawn_gold_pale": lambda p, c: stipple(p, c, 0.8),
        "river": river, "near_water": near_water,
        "terrace": masonry, "steps": stair, "portico": lambda p, c: [],
        "stem": lambda p, c: [], "rush_head": crossed,
        "weave": weave, "rim": lambda p, c: hatch(p.buffer(-0.08), 0.3, 60),
        "blanket": soft_folds, "hand": lambda p, c: [],
    })

    return Subject(
        name="leviathan-crocodile-moses",
        parts=[clean(unary_union([C["silhouette"], B["sil"]]))],
        leads=leads,
        role_of=role_of,
        details=croc_details(C) + B["fingers"],
        eyes=C["eyes"],
        halo=(C["Pt"](C["warp"](HALO[0])), HALO[1] * CS),
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
