"""Lazarus the Axolotl - Naaman in the Jordan (2 Kings 5:14). Reverse of lazarus-axolotl.

"Then went he down, and dipped himself seven times in Jordan, according to the saying of the man of God: and
his flesh came again like unto the flesh of a little child, and he was clean."  Lazarus was sent down to the
Jordan to show the Syrian general how it was done, dipped seven times with him, and has been counting in sevens
ever since.

Noon on the Jordan, the sunburst pouring out of the hole. Lazarus comes up from a dip in the middle of the river,
facing us (the same face, smile, half-shut eyes and red crown of fronds as on the front, here mirrored, his
nimbus between the fronds), his body sloping back down into the water and the finned tail trailing behind.
Strung out over his back on the water are the seven bubbles of his seven dips, in a level row, each one a little
smaller than the last, every one with its glint: the count. Bulrushes stand up out of the water on the left,
and on the far bank to the right Naaman's empty Syrian chariot waits, its horse unhitched and grazing (Naaman
himself is in the water, out of the picture). Wild river, reeds and sunburst against the front's architectural
pool, porches, angel's wings and whirlpool.

Lazarus is shared with the front (_lazarus_axolotl_common.py). Design units are mm on the medallion; the
subject is Lazarus, the bulrushes and the horse and chariot, and the builder scales them together (it lands
at about 0.96: Lazarus's tail tip, the chariot's wheel and the tallest bulrush reach the frame). The bank and
the river are scenery through ctx.T. The bank's top is where the horse stands; its water's edge is chosen
after placement (cut_score) so that neither of the bank's two lines cuts a thin piece of glass off beside his
fronds, and the bubbles sit level between the bank and his back. Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _lazarus_axolotl_common import (axolotl, axolotl_role, axolotl_textures, catmull, clean, cut_score,  # noqa: E402
                                     flat, halo_of, hatch, limb_shape, place, smooth, solid)
from medallion_lib import Subject  # noqa: E402

HS, HX, HY = 0.82, 12.4, 24.3           # Lazarus ("dip" pose, mirrored: head on the left): scale, local origin
BANK_TOP = 19.3                         # the far bank's top, where the horse and the chariot stand
CHARIOT = (19.9, BANK_TOP, 0.88)        # the grazing horse and the chariot: x of the horse's muzzle, ground, scale
RUSHES = [((6.4, 20.6), (6.0, 10.4), 1.2, 3.0),       # bulrushes: foot (in the water), top, head width, head length
          ((8.3, 20.6), (8.8, 12.4), 1.1, 2.7),
          ((4.7, 20.6), (4.4, 13.4), 1.0, 2.4)]
BUBBLES_X = (20.9, 30.4)                # the seven bubbles, in a row on the water: the nearest and the farthest
BUBBLES_R = (0.6, 0.45)                 # their radii, nearest and farthest (a trail of his seven dips)


def horse_and_chariot(x0, ground, s):
    """A grazing horse facing left, and behind it the empty two-wheeled Syrian chariot it was unhitched from
    (local mm: facing left, the ground at y = 0, the muzzle at x = 0), placed at x0, ground, scale s.
    The horse is ONE outline: muzzle on the grass, the long face up to the poll, the crest of the neck sweeping
    up to the withers, a level back, the round croup and buttock, and back under the belly to the chest, throat,
    cheek and chin; a pointed ear, slim dark legs on small dark hooves (the far pair a step behind), a dark
    crested mane painted along the neck, a flowing tail. The chariot: a big six-spoked wheel and, above the axle,
    the car with its high, curled front rail."""
    def P(pts):
        return [(x0 + s * x, ground + s * y) for x, y in pts]

    body = smooth(P([(0.15, -0.1), (0.05, -0.55), (0.2, -1.2), (0.55, -1.9), (1.0, -2.4),             # face, poll
                     (1.55, -2.95), (2.25, -3.75), (3.1, -4.55), (4.0, -5.0),                      # crest -> withers
                     (5.0, -4.85), (6.2, -4.72), (7.3, -4.8), (8.3, -4.98), (9.0, -4.75),           # back, croup
                     (9.4, -4.1), (9.3, -3.3), (8.85, -2.85),                                      # buttock, thigh
                     (7.7, -2.5), (6.2, -2.42), (5.0, -2.5), (4.2, -2.7),                          # belly
                     (3.45, -3.15), (2.7, -2.85), (2.15, -2.35), (1.95, -1.75), (1.65, -1.15),     # chest, throat, jaw
                     (1.15, -0.7), (0.85, -0.3), (0.6, -0.05)]), n=10)                             # cheek, chin
    ear = Polygon(P([(1.0, -2.3), (0.55, -3.25), (1.5, -2.6)])).buffer(0.0)
    legs, hooves = [], []
    # each leg a slim stroke (its outline etches it solid dark) down to a small hoof: near fore, far fore,
    # far hind, near hind
    for pts in (((4.2, -3.0), (4.1, -1.45), (4.0, -0.3)), ((5.45, -2.9), (5.75, -1.45), (5.95, -0.3)),
                ((7.3, -3.0), (7.55, -1.5), (7.3, -0.3)), ((8.55, -3.1), (9.1, -1.55), (8.9, -0.3))):
        legs.append(limb_shape(P(pts), [0.2, 0.14, 0.12]))
        bx = pts[-1][0]
        hooves.append(Polygon(P([(bx - 0.22, 0.0), (bx + 0.3, 0.0), (bx + 0.16, -0.32), (bx - 0.12, -0.32)])))
    tail = Polygon(catmull(P([(8.95, -4.7), (9.4, -4.0), (9.6, -2.9), (9.55, -1.6), (9.35, -1.2)]), n=8).tolist()
                   + catmull(P([(9.3, -1.5), (9.3, -2.7), (9.1, -3.8), (8.85, -4.35)]), n=8).tolist()).buffer(0)
    mane = Polygon(catmull(P([(0.9, -2.5), (1.55, -2.95), (2.25, -3.75), (3.1, -4.55), (4.0, -5.0)]), n=8).tolist()
                   + catmull(P([(4.1, -4.0), (3.2, -3.55), (2.45, -2.95), (1.85, -2.25), (1.45, -1.9)]), n=8).tolist()).buffer(0)
    horse = clean(unary_union([body, ear, tail] + legs + hooves).buffer(0.04).buffer(-0.04))

    wc = np.array(P([(12.15, -1.85)])[0])
    wr = 1.85 * s
    wheel = Point(*wc).buffer(wr, 64)
    spokes = [LineString([tuple(wc), tuple(wc + wr * np.array([np.cos(a), np.sin(a)]))])
              for a in np.radians(np.arange(0, 360, 60) + 30)]
    car = smooth(P([(10.65, -2.5), (10.55, -4.35), (10.8, -5.35), (11.35, -5.2), (11.45, -4.45), (13.5, -4.4),
                    (13.6, -2.5)]), n=6)
    chariot = clean(unary_union([wheel, car]))
    leads = [wheel.exterior] + spokes + [car.exterior.difference(wheel.buffer(-0.02))]
    return dict(parts=[horse, chariot], leads=leads, horse=horse, mane=mane.intersection(body.buffer(-0.05)),
                wheel=wheel, car=car, hub=tuple(wc), eye=P([(0.82, -2.0)])[0])


def bulrush(foot, top, w=1.2, head_len=3.0):
    """A bulrush (after hopkins-frog-jordan.py): a stem thin enough to etch as one dark stroke, up to a fat brown
    cigar of a head with a spike on top. Returns (stem + spike, head)."""
    foot, top = np.asarray(foot, float), np.asarray(top, float)
    d = top - foot
    d /= np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    neck = top - d * head_len
    stem = LineString([foot, neck]).buffer(0.21, cap_style=2)
    ts = np.linspace(0, 1, 24)
    prof = np.sin(np.pi * ts) ** 0.45 * w / 2
    head = Polygon([tuple(neck + d * head_len * t + nrm * p) for t, p in zip(ts, prof)] +
                   [tuple(neck + d * head_len * t - nrm * p) for t, p in zip(ts[::-1], prof[::-1])]).buffer(0)
    spike = LineString([top - d * 0.1, top + d * 0.8]).buffer(0.2, cap_style=1)
    return clean(unary_union([stem, spike])), clean(head)


def build(style):
    A = place(axolotl("dip"), HS, HX, HY, mirror=True)
    hero = A["sil"]
    HC = horse_and_chariot(*CHARIOT)
    rushes = [bulrush(foot, top, w, hl) for foot, top, w, hl in RUSHES]
    reeds = clean(unary_union([r[0] for r in rushes] + [r[1] for r in rushes]).difference(hero.buffer(0.5)))
    rush_heads = unary_union([r[1] for r in rushes])

    leads = list(A["leads"]) + [A["smile"]] + HC["leads"]
    leads += [r[1].exterior.intersection(reeds.buffer(-0.02)) for r in rushes]

    def role_of(pt, pane):
        if hero.buffer(0.02).contains(pt):
            return axolotl_role(A, pt) or "clear"
        if HC["horse"].buffer(0.02).contains(pt):
            return "horse"
        if HC["car"].buffer(0.02).contains(pt):
            return "car"
        if HC["wheel"].buffer(0.02).contains(pt):
            return "wheel"
        if rush_heads.buffer(0.02).contains(pt):
            return "rush_head"
        return "reed"

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        # the far bank: its top is where the horse stands; its water's edge is chosen to cut cleanly past his fronds
        y_bank = T(Point(0, BANK_TOP)).y
        hero_mm = T(hero)
        near = hero_mm.buffer(1.2)
        best = None
        for dy in np.arange(0.8, 1.75, 0.05):
            yw = y_bank + dy
            sc = cut_score(fr["avail"], [LineString([(0, y_bank), (35, y_bank)]), LineString([(0, yw), (35, yw)])], near)
            if best is None or sc > best[0] + 1e-3:
                best = (sc, yw)
        y_water = best[1]
        print("water's edge at %.2f mm (thinnest piece beside him r=%.2f)" % (y_water, best[0]))
        regs = [{"poly": box(-5, y_bank, 40, y_water), "role": "bank"},
                {"poly": box(-5, y_water, 40, 40), "role": "river"}]
        # the seven bubbles, in a level row on the water over his back, each a little smaller than the last; one
        # that would crowd his back is made smaller still
        xs = np.linspace(*[T(Point(x, 0)).x for x in BUBBLES_X], 7)
        y_row = y_water + 0.45 + BUBBLES_R[0]
        for i, x in enumerate(xs):
            col = LineString([(x, y_water), (x, 40)]).intersection(hero_mm)
            y_top = min(c[1] for g in flat(col) for c in g.coords) if not col.is_empty else y_water + 3.0
            r = min(np.interp(i, [0, 6], BUBBLES_R), y_top - y_row - 0.45)
            regs.append({"poly": Point(x, y_row).buffer(r, 48), "role": "bubble"})
        return regs

    # ---------------- painted glass (mm) ----------------
    def river(pane, ctx):
        """The Jordan: rows of long level dashes, staggered."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.45)):
            x = x0 - (0.9 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 1.5, y)]).intersection(reg))
                x += 1.95
        return out

    def bubble(pane, ctx):
        """A bubble: clear, with a little curved glint at its upper left."""
        c = np.array(pane.centroid.coords[0])
        r = np.sqrt(pane.area / np.pi)
        th = np.linspace(np.radians(195), np.radians(265), 12)
        return flat(LineString(np.c_[c[0] + 0.55 * r * np.cos(th), c[1] + 0.55 * r * np.sin(th)]).intersection(pane.buffer(-0.06)))

    def horse_tex(pane, ctx):
        """The horse: pale glass, its dark crested mane painted along the top of the neck."""
        return hatch(ctx.T(HC["mane"]).intersection(pane.buffer(-0.08)), 0.22, 60)

    def wheel_tex(pane, ctx):
        """The wheel: clear between the spokes, a dark hub at its centre."""
        hub = ctx.T(Point(*HC["hub"]))
        return solid(hub.buffer(0.32), 0.045) if pane.buffer(0.1).contains(hub) else []

    tex = axolotl_textures(A)
    tex.update({
        "bank": lambda p, c: hatch(p.buffer(-0.1), 0.42, 45),
        "river": river,
        "bubble": bubble,
        "horse": horse_tex,
        "car": lambda p, c: hatch(p.buffer(-0.1), 0.36, 90),
        "wheel": wheel_tex,
        "reed": lambda p, c: hatch(p.buffer(-0.1), 0.42, 45),
        "rush_head": lambda p, c: hatch(p.buffer(-0.1), 0.32, 45) + hatch(p.buffer(-0.1), 0.32, -45),
    })

    return Subject(
        name="lazarus-axolotl-naaman",
        parts=[hero, reeds] + HC["parts"],
        leads=leads,
        role_of=role_of,
        eyes=[(HC["eye"], 0.16)],
        halo=halo_of(A),
        scenery=scenery,
        textures=tex,
    )
