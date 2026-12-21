"""Methuselah the Tortoise - the fourth day of Creation (front).

Methuselah was there on the fourth day, when the sun, the moon and the stars were set in
the sky (Genesis 1:16), and he has been walking ever since.

The hole is the new sun. Its rays fan across the day sky on the left, over the dry land
and a young date palm, one of the first plants. On the right lies the night: dark glass,
new stars and a crescent moon, over the waters gathered into one place. Methuselah walks
on the newly made land between the two, haloed, his neck stretched out and his old head
tilted up to watch the moon being hung. His carapace is the window: hexagonal scutes,
each a leaded pane with growth rings.

Design units are mm at about the expected scale; the builder places the tortoise and the
scenery is drawn in mm round it (through ctx.Tp). y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _methuselah_tortoise_common import hatch, place, tortoise, tortoise_role, tortoise_textures  # noqa: E402

from medallion_lib import Subject, catmull, flat  # noqa: E402

Y_H = 21.4          # horizon (mm)
Y_S = 24.7          # shore: back edge of the near ground (mm)
DAY = [58, 120, 148, 176, 205, 268]                  # sky wedges from the hole (degrees, y down)
NIGHT = [268, 342, 418]


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def star_shape(c, r, k=8, inner=0.42, rot=-90.0):
    pts = []
    for i in range(2 * k):
        a = np.radians(rot + i * 180.0 / k)
        rr = r if i % 2 == 0 else r * inner
        pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
    return Polygon(pts)


def build(style):
    T = place(tortoise("gaze"), 1.0, 15.0, 25.0)

    def role_of(pt, pane):
        return tortoise_role(T, pt)

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        hc = np.array(fr["hole_c"])
        regs = []

        def wedge(lo, hi, role):
            a_ = np.radians(np.linspace(lo, hi, 24))
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a_]
            return {"poly": Polygon(pts), "role": role}

        # day (left): the sun's rays; night (right): dark glass
        day = DAY
        for i in range(len(day) - 1):
            regs.append(wedge(day[i], day[i + 1], "sunbeam" if i % 2 == 0 else "daysky"))
        night = NIGHT
        for i in range(len(night) - 1):
            regs.append(wedge(night[i], night[i + 1], "night"))

        big = 60
        # the waters gathered into one place (right), and the dry land (left and in front)
        regs.append({"poly": Polygon([(17.0, Y_H), (big, Y_H), (big, big), (17.0, big)]), "role": "sea"})
        regs.append({"poly": Polygon([(-big, Y_H), (17.0, Y_H), (17.0, big), (-big, big)]), "role": "meadow"})
        shore = catmull([(-5, Y_S + 0.15), (6, Y_S - 0.1), (12, Y_S + 0.1), (20, Y_S - 0.05), (27, Y_S + 0.12),
                         (40, Y_S)], n=10)
        # a young date palm on the dry land, in the sunlight (the trunk's crown knob covers the frond bases)
        for f in fronds:
            regs.append({"poly": f, "role": "frond"})
        regs.append({"poly": trunk, "role": "trunk"})
        regs.append({"poly": Polygon(list(map(tuple, shore)) + [(40, big), (-5, big)]), "role": "ground"})
        # the crescent moon, high in the night
        regs.append({"poly": moon, "role": "moon"})
        return regs

    # palm (mm): a slightly leaning trunk, a crown knob, arching fronds that droop at the tips
    crown = np.array([6.85, 14.2])
    trunk = Polygon(np.vstack([catmull([(5.1, 25.6), (5.2, 21.0), (5.7, 17.4), (6.3, 14.6)], n=8),
                               catmull([(7.35, 14.7), (6.65, 17.5), (6.2, 21.0), (6.25, 25.6)], n=8)])).buffer(0)
    knob = Point(*crown).buffer(0.62, 32)

    def frond(ang, L, w, droop):
        a = np.radians(ang)
        d = np.array([np.cos(a), np.sin(a)])
        t = np.linspace(0, 1, 30)
        c = crown[None, :] + np.outer(t * L, d) + np.outer(droop * t ** 2, [0.0, 1.0])
        seg = np.diff(c, axis=0)
        tg = np.vstack([seg, seg[-1:]]); tg /= np.linalg.norm(tg, axis=1)[:, None]
        nn = np.c_[-tg[:, 1], tg[:, 0]]
        wd = (0.35 + (w - 0.35) * np.sin(np.pi * np.clip(t, 0, 1) ** 0.8)) / 2
        wd[-1] = 0.02
        return Polygon(np.vstack([c + nn * wd[:, None], (c - nn * wd[:, None])[::-1]])).buffer(0), LineString(c)

    FRONDS = [(-174, 4.4, 1.3, 2.0), (-130, 4.3, 1.35, 1.8), (-86, 3.9, 1.3, 1.3), (-42, 4.4, 1.35, 1.9),
              (-4, 4.2, 1.3, 2.1)]
    fronds, midribs = [], []
    for spec in FRONDS:
        f, m = frond(*spec)
        fronds.append(f)
        midribs.append(m)
    trunk = trunk.union(knob)

    moon_c, moon_r = np.array([27.5, 10.3]), 2.05
    moon = Point(*moon_c).buffer(moon_r, 96).difference(
        Point(*(moon_c + np.array([0.95, -0.7]))).buffer(moon_r * 0.86, 96))

    # ---------------- textures (mm) ----------------
    rng = np.random.default_rng(7)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.55)):
        for gx in np.arange(0.3 + (0.27 if j % 2 else 0), 35, 0.55):
            p = np.array([gx, gy]) + rng.uniform(-0.18, 0.18, 2)
            r = rng.choice([0.0, 0.48, 0.6, 0.78], p=[0.25, 0.3, 0.27, 0.18])
            star_field.append((p, r))
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    placed = []

    def night(pane, ctx):
        """Dark glass with new stars, each in a small clear patch."""
        reg = pane.buffer(-0.08)
        inner = pane.buffer(-0.32)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p, r in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            rr = r if r > 0 else 0.26
            if not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < 1.4 for q in placed):
                continue
            placed.append(p)
            if r > 0:
                s = star_shape(p, r)
                out.append(s.exterior)
                holes.append(s.buffer(0.15, join_style=2))
            else:
                out.append(Point(*p).buffer(0.1, 10).exterior)
                holes.append(Point(*p).buffer(0.26, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.34, 45) + hatch(reg, 0.34, -45)

    def sunbeam(pane, ctx):
        """The new sun's light: fine streaks straight out of the hole."""
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        out = []
        for a in np.linspace(0, 2 * np.pi, 170, endpoint=False):
            d = np.array([np.cos(a), np.sin(a)])
            out += flat(LineString([hc, hc + d * 40]).intersection(reg))
        return out

    def daysky(pane, ctx):
        """Clear day sky: glow rings round the sun."""
        reg = pane.buffer(-0.1)
        hc = Point(*ctx.hole_c)
        out = []
        for r in np.arange(7.5, 30, 0.5):
            out += flat(hc.buffer(r, 200).exterior.intersection(reg))
        return out

    def sea(pane, ctx):
        """The gathered waters: rows of small waves."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.5)):
            x = x0 - (0.55 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString(catmull([(x, y), (x + 0.3, y - 0.14), (x + 0.6, y), (x + 0.9, y + 0.0)],
                                               n=6)).intersection(reg))
                x += 1.25
        return out

    def meadow(pane, ctx):
        """The dry land, far off: green glass."""
        return hatch(pane.buffer(-0.08), 0.42, 45)

    def sprout(x, y, s=1.0, flip=1):
        """A seedling: a little stem and two leaves."""
        stem = LineString(catmull([(x, y), (x + 0.05 * flip * s, y - 0.4 * s), (x, y - 0.75 * s)], n=6))
        leaves = []
        for sg in (-1, 1):
            tip = (x + sg * 0.55 * s, y - 1.05 * s)
            leaves.append(Polygon(catmull([(x, y - 0.72 * s), (x + sg * 0.12 * s, y - 1.0 * s), tip,
                                           (x + sg * 0.45 * s, y - 0.72 * s)], closed=True, n=6)).exterior)
        return [stem] + leaves

    def ground(pane, ctx):
        """The new earth in front: scattered grains and the first sprouts."""
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        out, clear, placed_s = [], [], []
        ok = pane.buffer(-0.3)
        cands = [(x, y) for y in np.arange(y1, y0, -0.35) for x in np.arange(x0 + 0.5, x1, 0.45)]
        h = np.random.default_rng(int(x0 * 10) + 5)
        cands = [cands[i] for i in h.permutation(len(cands))]
        for (sx, sy) in cands:
            if len(placed_s) >= max(1, int(pane.area / 9.0)):
                break
            sh = sprout(sx, sy, 0.95, 1 if len(placed_s) % 2 else -1)
            box = unary_union([g.buffer(0.3) for g in sh])
            if not ok.contains(box) or any(np.hypot(sx - a, sy - b) < 2.6 for a, b in placed_s):
                continue
            placed_s.append((sx, sy))
            out += sh
            clear.append(box)
        g = np.random.default_rng(3)
        clr = unary_union(clear) if clear else None
        for j, y in enumerate(np.arange(y0 + 0.5, y1, 0.62)):
            for x in np.arange(x0 + (0.36 if j % 2 else 0), x1, 0.72):
                q = Point(x + g.uniform(-0.2, 0.2), y + g.uniform(-0.2, 0.2))
                if reg.contains(q) and (clr is None or not clr.contains(q)):
                    out.append(q.buffer(0.06, 6).exterior)
        return out

    def moon_tex(pane, ctx):
        return []

    def dates_tex(pane, ctx):
        reg = pane.buffer(-0.2)
        c = np.array(pane.centroid.coords[0])
        out = []
        for dx, dy in ((-0.3, -0.15), (0.3, -0.15), (0.0, 0.3)):
            q = Point(c[0] + dx, c[1] + dy)
            if reg.contains(q):
                out.append(q.buffer(0.17, 10).exterior)
        return out

    def frond_tex(pane, ctx):
        """Pinnate palm leaf: leaflets swept toward the tip on both sides of the midrib."""
        reg = pane.buffer(-0.1)
        m = min(midribs, key=lambda l: l.distance(pane.representative_point()))
        out = []
        for d in np.arange(0.9, m.length - 0.3, 0.34):
            p = np.array(m.interpolate(d).coords[0])
            q = np.array(m.interpolate(d + 0.05).coords[0])
            t = (q - p) / np.linalg.norm(q - p)
            nv = np.array([-t[1], t[0]])
            for sg in (1, -1):
                out += flat(LineString([p + nv * sg * 0.06, p + (nv * sg * 0.8 + t * 0.55)]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def trunk_tex(pane, ctx):
        reg = pane.buffer(-0.1)
        out = []
        for y in np.arange(15.6, 24.6, 0.55):
            out += flat(LineString([(4, y + 0.15), (8, y - 0.15)]).intersection(reg))
        return out

    return Subject(
        name="methuselah-tortoise",
        parts=T["parts"],
        leads=T["leads"],
        role_of=role_of,
        details=T["details"],
        eyes=T["eyes"],
        halo=T["halo"],
        avoid=T["avoid"],
        scenery=scenery,
        sky_rays=0,
        textures={**tortoise_textures(T),
                  "night": night, "sunbeam": sunbeam, "daysky": daysky, "sea": sea, "meadow": meadow,
                  "ground": ground, "moon": moon_tex, "frond": frond_tex, "trunk": trunk_tex},
    )
