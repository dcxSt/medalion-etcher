"""Nessa the Plesiosaur - at play in Loch Ness by moonlight (reverse of nessa-plesiosaur).

"There is that leviathan, whom thou hast made to play therein" (Psalm 104:26). After Columba, Nessa
has been extremely shy, and surfaces only when there is nobody about: here, at night.

The hole is the full moon. A ring of moonglow panes circles the collar; beyond it the night sky is
dark glass with a few stars, and on the water the moon lays a path of broken glints straight down the
middle of the loch. Nessa (the shared figure in _nessa_plesiosaur_common.py), haloed and smiling with
her eyes closed, raises her long neck in one tall curve on the right, the mirror of the front's S; two
humps and the tip of her tail trail away to the left, the classic loch silhouette, with their
reflections in strips below. A salmon leaps steeply up toward the moon over the first hump. On the
far shore to the left stands the ruin of Urquhart Castle: the broken Grant Tower with a stretch of
curtain wall stepping down from it, on its rock, against the dark hills of the Great Glen.

Design units are mm on the medallion; the builder lands at ~1.02 mm/unit. Nothing is pinned: the
neck's base, the tail and the halo against the ring and the collar set the fit, and the scenery is
drawn through ctx.T, so a small drift moves everything together.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nessa_plesiosaur_common import flat, hatch, nessa, nessa_textures, smooth, tidy, wedge  # noqa: E402

from medallion_lib import Subject, catmull  # noqa: E402

WL = 24.8            # her waterline
Y_H = 18.0           # the far shore (level)

POSE = dict(
    head=dict(base=(29.0, 16.4), tilt=5, scale=0.92, facing=-1, gape=0),
    neck=([(24.6, 27.4), (24.9, 24.6), (26.3, 22.0), (28.4, 20.1), (29.6, 18.4), (29.6, 16.9), (29.0, 15.9)],
          [4.6, 3.6, 2.9, 2.5, 2.3, 2.2, 2.2]),
    throat=0.2,
    fillet=0.85,         # a soft throat under the closed jaw
    face=[(-0.15, 1.7), (0.15, 0.4), (0.55, -0.9), (1.0, -2.3)],   # nape -> throat
    humps=[[(11.0, WL + 1), (11.5, 22.2), (13.8, 20.6), (16.1, 22.2), (16.6, WL + 1)],
           [(6.1, WL + 1), (6.4, 22.7), (8.0, 21.7), (9.6, 22.7), (9.9, WL + 1)]],
    tail=([(5.2, 25.4), (4.2, 24.0), (4.0, 22.6), (4.5, 21.8)], [1.3, 1.0, 0.6, 0.2]),
    waterline=WL,
    eye="happy",
    halo=((2.6, 0.4), 3.5),
)


def salmon_shape():
    """A salmon in profile (local: nose at -x), with a deeply forked tail of two slim lobes."""
    body = smooth([(-2.6, 0.15), (-2.2, -0.35), (-1.2, -0.72), (0.3, -0.82), (1.6, -0.55), (2.3, -0.2), (2.55, 0.0),
                   (2.3, 0.22), (1.4, 0.48), (0.0, 0.62), (-1.4, 0.55), (-2.2, 0.42)], n=8)
    tail = Polygon([(2.2, -0.22), (2.85, -0.6), (3.6, -1.0), (3.4, -0.55), (2.75, -0.05), (2.75, 0.05),
                    (3.4, 0.55), (3.6, 1.0), (2.85, 0.6), (2.2, 0.22)])     # slim lobes: the lead fills them
    fish = unary_union([body, tail]).buffer(0.08, join_style="round").buffer(-0.08, join_style="round")
    return fish


SALMON_AT, SALMON_ROT = (16.1, 18.4), 55.0         # leaping steeply up toward the moon, over the first hump


def place_salmon(g):
    return affinity.translate(affinity.rotate(g, SALMON_ROT, origin=(0, 0)), *SALMON_AT)


def build(style):
    N = nessa(POSE)
    fish = place_salmon(salmon_shape())
    gill = place_salmon(LineString(catmull([(-1.45, -0.6), (-1.25, 0.0), (-1.4, 0.55)], n=6)))
    fish_eye = tuple(np.array(place_salmon(Point(-1.95, -0.05)).coords[0]))

    parts = [N["sil"], fish]
    leads = list(N["leads"]) + [gill]

    def role_of(pt, pane):
        if fish.buffer(0.02).contains(pt):
            return "salmon"
        return N["role"](pt)

    # ---------------- the scene (mm) ----------------
    R_GLOW = 8.8

    def scenery(ctx, fr):
        if os.environ.get("NESSA_DEBUG"):
            print(f"placement: k={ctx.k:.4f} off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})")
        hc = np.array(fr["hole_c"])
        regs = []
        # the sky: a ring of moonglow panes round the moon, dark starry night beyond them
        for a in np.arange(-90 + 18, 270 + 18, 36):
            regs.append({"poly": wedge(hc, a, a + 36), "role": "night"})
        glow = Point(*hc).buffer(R_GLOW, 128)
        for a in np.arange(-90 + 18, 270 + 18, 36):
            regs.append({"poly": wedge(hc, a, a + 36).intersection(glow), "role": "moonglow"})
        big = 60
        # the hills of the Great Glen beyond the loch
        hills = Polygon(catmull([(-6, 16.4), (1.5, 15.2), (6.0, 15.6), (10.5, 16.8), (14.0, 17.6), (20.0, 17.7),
                                 (25.0, 16.9), (29.5, 15.6), (34.0, 15.0), (41, 15.6)], n=10).tolist()
                        + [(41, Y_H + 0.1), (-6, Y_H + 0.1)]).buffer(0)
        regs.append({"poly": ctx.T(hills), "role": "hills"})
        # the loch, with the moon's path down the middle
        regs.append({"poly": ctx.T(box(-big, Y_H, big, big)), "role": "loch"})
        # nearer water in two bands, each edge a long, low swell (level overall)
        for y, role in ((WL + 2.7, "loch_mid"), (WL + 5.2, "loch_near")):
            xs = np.linspace(-6, 41, 60)
            top = [(x, y + 0.22 * np.sin(2 * np.pi * x / 13.0 + y)) for x in xs]
            regs.append({"poly": ctx.T(Polygon(top + [(41, big), (-6, big)])), "role": role})
        # Urquhart Castle on its rock: the broken Grant Tower and a stretch of curtain wall
        regs.append({"poly": ctx.T(rock), "role": "rock"})
        regs.append({"poly": ctx.T(castle), "role": "castle"})
        for w in windows:
            regs.append({"poly": ctx.T(w), "role": "window"})
        return tidy(regs, fr["avail"], hard=("castle", "window", "rock"))

    # castle geometry (mm): tower with a broken top, the wall stepping down to the right
    TX0, TX1, TB = 4.1, 7.9, Y_H - 0.6
    tower = Polygon([(TX0, TB), (TX0, 10.6), (TX0 + 0.75, 10.6), (TX0 + 0.75, 10.05), (TX0 + 1.45, 10.05),
                     (TX0 + 1.45, 10.6), (TX0 + 2.0, 10.9), (TX0 + 2.6, 11.6), (TX1, 12.2), (TX1, TB)])
    wall = Polygon([(TX1 - 0.1, TB), (TX1 - 0.1, 14.3), (TX1 + 0.8, 14.3), (TX1 + 1.3, 14.9), (TX1 + 2.1, 15.2),
                    (TX1 + 2.6, 16.0), (TX1 + 2.6, TB)])
    castle = unary_union([tower, wall]).buffer(0)
    windows = [unary_union([box(TX0 + 1.15, 13.2, TX0 + 2.05, 14.4), Point(TX0 + 1.6, 13.2).buffer(0.45, 24)]),
               box(TX1 + 0.6, 15.6, TX1 + 1.3, 16.5)]
    rock = Polygon(catmull([(1.0, Y_H + 0.6), (3.5, TB - 0.1), (8.0, TB - 0.25), (11.6, TB - 0.05), (13.0, Y_H + 0.6)],
                           n=8).tolist()).buffer(0)

    # ---------------- textures (mm) ----------------
    tex = nessa_textures(N)

    def star_shape(c, r, k=4, inner=0.38, rot=-90.0):
        pts = []
        for i in range(2 * k):
            a = np.radians(rot + i * 180.0 / k)
            rr = r if i % 2 == 0 else r * inner
            pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
        return Polygon(pts)

    rng = np.random.default_rng(17)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.55)):
        for gx in np.arange(0.3 + (0.27 if j % 2 else 0), 35, 0.55):
            p = np.array([gx, gy]) + rng.uniform(-0.18, 0.18, 2)
            r = rng.choice([0.0, 0.4, 0.5, 0.62], p=[0.3, 0.3, 0.25, 0.15])
            star_field.append((p, r))
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    placed = []

    def night(pane, ctx):
        """Dark glass (cross-hatch) with small clear stars."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.45).is_empty:
            return hatch(reg, 0.3, 45)
        inner = pane.buffer(-0.32)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p, r in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            rr = r if r > 0 else 0.26
            if not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < 1.45 for q in placed):
                continue
            placed.append(p)
            if r > 0:
                s = star_shape(p, r)
                out.append(s.exterior)
                holes.append(s.buffer(0.15, join_style="mitre"))
            else:
                out.append(Point(*p).buffer(0.1, 10).exterior)
                holes.append(Point(*p).buffer(0.26, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.34, 45) + hatch(reg, 0.34, -45)

    def moonglow(pane, ctx):
        """The moon's glow: rings round the hole."""
        reg = pane.buffer(-0.1)
        hc = Point(*ctx.hole_c)
        out = []
        for r in np.arange(7.4, 14, 0.42):
            out += flat(hc.buffer(r, 200).exterior.intersection(reg))
        return out

    def hills_tex(pane, ctx):
        """Night hills: dark glass."""
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.3, 45) + hatch(reg, 0.3, -45)

    # her reflection: each hump (and the neck's base) mirrored in the still water, squashed, broken into strips
    above_parts = [g for g in N["humps"]] + [N["core"], N["tail"]]
    reflect = unary_union([affinity.scale(g, 1.0, -0.55, origin=(0, WL)) for g in above_parts if not g.is_empty])
    reflect = reflect.intersection(box(-5, WL, 40, WL + 3.6))

    def loch(pane, ctx, pitch=0.32, dash=3.2):
        """Dark water (close level lines). Down the middle the moon lays its path: there the lines break up
        into short bright glints. Under her humps lies her reflection: strips of the same green skin."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        hx = ctx.hole_c[0]
        top = ctx.Tp([(0, Y_H)])[0][1]
        refl = ctx.T(reflect).intersection(reg)
        out = []
        if not refl.is_empty:
            wl = ctx.Tp([(0, WL)])[0][1]
            strips = unary_union([box(x0 - 1, y, x1 + 1, y + 0.42) for y in np.arange(wl + 0.25, y1, 0.72)])
            band = refl.intersection(strips)
            out += hatch(band, 0.4, -45)
            reg = reg.difference(refl.buffer(0.12))
        h = np.random.default_rng(5)
        for j, y in enumerate(np.arange(y0 + 0.2, y1, pitch)):
            half = 1.5 + 0.34 * (y - top)                 # the path widens toward us
            x = x0 - (1.4 if j % 2 else 0.4)
            while x < x1:
                c = abs(x - hx) / half                    # 0 in the middle of the path, 1 at its edge
                if c > 1.0 + 0.25 * h.uniform():
                    ln, gap = dash, 0.3
                else:
                    ln = 0.3 + 0.5 * h.uniform()
                    gap = 0.9 + 1.0 * h.uniform()
                out += flat(LineString([(x, y), (x + ln, y)]).intersection(reg))
                x += ln + gap
        return [l for l in out if l.length > 0.15]

    def castle_tex(pane, ctx):
        """Moonlit stone, coursed."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.45, y1, 0.55)):
            out += flat(LineString([(x0 - 1, yy), (x1 + 1, yy)]).intersection(reg))
            for xx in np.arange(x0 - 1 + (0.55 if j % 2 else 0), x1 + 1, 1.1):
                out += flat(LineString([(xx, yy), (xx, yy + 0.55)]).intersection(reg))
        return out

    def window_tex(pane, ctx):
        reg = pane.buffer(-0.06)
        return hatch(reg, 0.26, 45) + hatch(reg, 0.26, -45)

    def rock_tex(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.42, -45)

    def salmon_tex(pane, ctx):
        """Silver salmon: rows of small scales, a dark back."""
        reg = pane.buffer(-0.12)
        out = []
        th = np.linspace(0, np.pi, 10)
        x0, y0, x1, y1 = pane.bounds
        for row, y in enumerate(np.arange(y0 - 0.4, y1 + 0.4, 0.34)):
            for x in np.arange(x0 - 0.4 + (0.22 if row % 2 else 0), x1 + 0.4, 0.44):
                arc = LineString(np.c_[x + 0.22 * np.cos(th), y + 0.22 * np.sin(th)])
                out += flat(arc.intersection(reg))
        return [l for l in out if l.length > 0.15]

    tex.update({"night": night, "moonglow": moonglow, "hills": hills_tex, "loch": loch,
                "loch_mid": lambda pane, ctx: loch(pane, ctx, 0.4, 3.6),
                "loch_near": lambda pane, ctx: loch(pane, ctx, 0.5, 4.2),
                "castle": castle_tex, "window": window_tex, "rock": rock_tex, "salmon": salmon_tex})

    return Subject(
        name="nessa-plesiosaur-loch",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=list(N["details"]),
        eyes=N["eyes"] + [(fish_eye, 0.15)],
        halo=N["halo"],
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
