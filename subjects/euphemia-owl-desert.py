"""Euphemia the Owl - the owl of the desert (reverse of euphemia-owl).

"I am like an owl of the desert" (Psalm 102:6). In her later years Euphemia kept watch in the ruins of
the desert, over places where nobody else would. A different, lonelier night: no moon and no company,
only a sky full of stars.

Euphemia (the shared figure in _euphemia_owl_common.py), haloed and wide awake, stands alone on top of a
broken column in the middle of the window, its fluted shaft snapped off in a jagged break beside her
feet, its base half buried in the sand. Round her lie the ruins of a city: on the left a broken arch on
two piers, on the right a column still carrying a broken piece of its lintel and a shorter stump. Low
dunes roll in front. Above, the whole sky is dark glass full of stars.

Design units are mm on the medallion; the column's base runs out to the ring and her ear tuft touches
the collar, so the builder lands at about 1:1. All scenery is drawn through ctx.T.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _euphemia_owl_common import (claw_lines, clean, euphemia, flat, glory_rings, hatch, owl_role,  # noqa: E402
                                  owl_textures, place, star_shape, tidy, wedge)

from medallion_lib import Subject, catmull  # noqa: E402

OWL_S, OWL_AT = 0.70, (17.5, 28.0)     # her scale and where her perch point sits (mm)
HALO_C, HALO_R = (OWL_AT[0], OWL_AT[1] - 12.0 * OWL_S), 7.0 * OWL_S
Y_H = 24.4                             # the horizon (level)
SKY_EDGES = [-78, -54, -30, -6, 18, 162, 186, 210, 234, 258, 282]   # sky wedge edges (deg from the hole, y down)
C0 = np.array([17.5, 17.5])
RFIT = 14.62


def dune(y, amp, wl, ph, x_dip=None, dip=0.0):
    """A dune band: its crest rolls gently (level overall); x_dip lowers it locally (round the column)."""
    xs = np.linspace(-6, 41, 120)
    ys = y + amp * np.sin(2 * np.pi * xs / wl + ph)
    if x_dip is not None:
        ys = ys + dip * np.exp(-((xs - x_dip) / 3.2) ** 2)
    return Polygon(list(zip(xs, ys)) + [(41, 60), (-6, 60)]).buffer(0)


def build(style):
    O = place(euphemia(), OWL_S, *OWL_AT)
    dune_mid = dune(26.7, 0.3, 15.0, 0.5)
    dune_near = dune(29.75, 0.3, 12.0, 1.0, x_dip=24.0, dip=0.35)
    ring_fit = Point(*C0).buffer(RFIT, 256)

    # ---------------- the broken column ----------------
    # it runs on down out of the window; its top is snapped off in a jagged break that falls away to the
    # right, and a shard still stands up on the left beside her
    X0, X1 = 14.55, 20.45
    top = [(X0, 28.65), (14.85, 27.7), (15.2, 28.15), (15.5, 27.95), (16.0, 28.05), (18.9, 28.05),
           (19.25, 28.55), (19.6, 28.4), (19.95, 29.2), (20.2, 29.05), (X1, 29.9)]
    shaft = Polygon(top + [(X1, 34.0), (X0, 34.0)]).buffer(0)
    column = clean(shaft.intersection(ring_fit))
    flutes = [LineString([(x, 26.0), (x, 34.0)]) for x in np.linspace(X0, X1, 5)[1:-1]]

    parts = [column] + list(O["parts"].values())
    owl_sil = O["sil"]
    leads = list(O["leads"]) + [f.intersection(column).difference(owl_sil) for f in flutes]

    orole = owl_role(O)

    def role_of(pt, pane):
        r = orole(pt)
        if r:
            return r
        # the flutes: lit on the left, in shadow on the right
        return "flute_shade" if pt.x > X0 + 0.75 * (X1 - X0) else "flute"

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        if os.environ.get("OWL_DEBUG"):
            print(f"placement: k={ctx.k:.4f} off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})")
        hc = np.array(fr["hole_c"])
        T = ctx.T
        regs = []
        # the night sky: dark wedges from the hole, full of stars. No wedge edge runs down beside her
        # (two would frame her like a tent or a pyramid): the wedge below the collar is one piece.
        for a0, a1 in zip(SKY_EDGES[:-1], SKY_EDGES[1:]):
            regs.append({"poly": wedge(hc, a0, a1), "role": "night"})
        big = 60
        # the desert: a far band of dunes at the level horizon, nearer dunes rolling in front
        regs.append({"poly": T(box(-big, Y_H, big, big)), "role": "sand_far"})
        regs.append({"poly": T(dune_mid), "role": "sand_mid"})
        # the ruins
        for poly, role in ruins:
            regs.append({"poly": T(poly), "role": role})
        # the piece broken off her column, lying in the sand, then the near dune over the foot of everything
        regs.append({"poly": T(drum), "role": "drum", "leads": [T(l) for l in drum_flutes]})
        regs.append({"poly": T(drum_end), "role": "drum_end"})
        regs.append({"poly": T(dune_near), "role": "sand_near"})
        return tidy(regs, fr["avail"], hard=("ruin", "ruin_shade", "arch", "lintel", "capital", "drum",
                                              "drum_end", "column", "column_shade"))

    # ruins (mm): left, a broken arch on two piers; right, a column carrying a broken lintel, and a stump
    pier_l = box(4.6, 19.8, 6.2, Y_H + 0.6)
    pier_r = box(9.4, 19.8, 11.0, Y_H + 0.6)
    a_out = Point(7.8, 19.1).buffer(3.2, 96)
    a_in = Point(7.8, 19.1).buffer(1.6, 96)
    arch = a_out.difference(a_in).intersection(box(0, 10, 20, 19.1))
    arch = arch.difference(Polygon([(4.0, 15.0), (7.4, 15.0), (6.2, 17.6), (4.0, 18.6)]))   # its broken top
    imposts = [box(4.35, 19.0, 6.45, 19.9), box(9.15, 19.0, 11.25, 19.9)]
    col_r = box(25.2, 18.9, 26.6, Y_H + 0.6)
    cap_r = Polygon([(24.65, 18.95), (27.15, 18.95), (26.8, 18.05), (25.0, 18.05)])
    lintel = Polygon([(23.6, 18.1), (28.4, 18.1), (28.0, 17.2), (23.9, 17.2)])
    lintel = lintel.difference(Polygon([(26.9, 16.5), (28.6, 16.5), (28.6, 18.3), (27.7, 18.3)]))   # broken end
    stump = Polygon([(28.1, Y_H + 0.6), (28.1, 21.4), (28.7, 21.0), (29.1, 21.6), (29.5, 21.3),
                     (29.5, Y_H + 0.6)])
    block = Polygon([(21.7, Y_H + 0.6), (22.1, 23.4), (24.1, 23.3), (24.4, Y_H + 0.6)])         # a fallen block
    # the drum broken off the top of her column, lying on its side in the sand (its round end toward us)
    DR_C, DR_A, DR_R = (22.2, 27.95), 3.0, 1.45      # its end toward us, its tilt, its radius
    drum = affinity.rotate(box(22.2, 27.95 - DR_R, 25.3, 27.95 + DR_R), DR_A, origin=DR_C)
    # its broken end toward us: the fluted section, a scalloped round
    th = np.linspace(0, 2 * np.pi, 241)
    rr = DR_R * (1.0 - 0.07 * np.abs(np.cos(6 * th)) ** 0.5)
    sec = Polygon(np.c_[DR_C[0] + 0.5 * rr * np.cos(th), DR_C[1] + rr * np.sin(th)]).buffer(0)
    drum_end = affinity.rotate(sec, DR_A, origin=DR_C)
    drum_flutes = []
    ruins = [(pier_l, "ruin"), (pier_r, "ruin_shade"), (arch, "arch")] + [(i, "capital") for i in imposts] + \
        [(col_r, "column"), (cap_r, "capital"), (lintel, "lintel"), (stump, "column_shade"), (block, "ruin")]

    # ---------------- textures (mm) ----------------
    tex = owl_textures(O)

    rng = np.random.default_rng(31)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.5)):
        for gx in np.arange(0.3 + (0.25 if j % 2 else 0), 35, 0.5):
            p = np.array([gx, gy]) + rng.uniform(-0.16, 0.16, 2)
            star_field.append((p, rng.choice([0.0, 0.0, 0.38, 0.5, 0.66], p=[0.3, 0.2, 0.25, 0.15, 0.1])))
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    placed = []

    def night(pane, ctx):
        """Dark glass (cross-hatch), thick with stars: no moon tonight."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.45).is_empty:
            return hatch(reg, 0.3, 45)
        inner = pane.buffer(-0.3)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p, r in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            rr = r if r > 0 else 0.24
            if not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < 1.25 for q in placed):
                continue
            placed.append(p)
            if r > 0:
                s = star_shape(p, r, inner=0.34)
                out.append(s.exterior)
                holes.append(s.buffer(0.15, join_style="mitre"))
            else:
                out.append(Point(*p).buffer(0.09, 10).exterior)
                holes.append(Point(*p).buffer(0.24, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.32, 45) + hatch(reg, 0.32, -45)

    def stone(pane, ctx):
        """Weathered stone under the stars: a sparse grain."""
        reg = pane.buffer(-0.22)
        x0, y0, x1, y1 = pane.bounds
        r2 = np.random.default_rng(int(abs(x0 * 100 + y0 * 37)) % 999)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.6)):
            for x in np.arange(x0 + 0.25 + (0.35 if j % 2 else 0), x1, 0.7):
                q = Point(*(np.array([x, y]) + r2.uniform(-0.15, 0.15, 2)))
                if reg.contains(q):
                    out.append(LineString(q.buffer(0.055, 6).exterior.coords))
        return out

    def stone_shade(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.34, 90)

    def flute(pane, ctx):
        """A lit flute of the column: a single shading line down its hollow; her talons over the break."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        cx = (x0 + x1) / 2 + 0.2
        return flat(LineString([(cx, y0), (cx, y1)]).intersection(reg)) + claw_lines(O, pane, ctx)

    def flute_shade(pane, ctx):
        return hatch(pane.buffer(-0.1), 0.3, 90) + claw_lines(O, pane, ctx)

    def drum_tex(pane, ctx):
        """The fallen drum: flutes running along it, shade on its underside."""
        reg = pane.buffer(-0.12)
        out = []
        a = np.radians(DR_A)
        d = np.array([np.cos(a), np.sin(a)])
        n = np.array([-d[1], d[0]])
        c = np.array(ctx.Tp([DR_C])[0])
        for o in (-0.95, -0.4, 0.15, 0.65, 1.05):
            out += flat(LineString([c + n * o - d * 1, c + n * o + d * 8]).intersection(reg))
        return out

    def coursed(pane, ctx):
        """Ruined masonry: courses of blocks."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.55, y1, 0.55)):
            out += flat(LineString([(x0 - 1, yy), (x1 + 1, yy)]).intersection(reg))
            for xx in np.arange(x0 - 1 + (0.55 if j % 2 else 0), x1 + 1, 1.1):
                out += flat(LineString([(xx, yy - 0.55), (xx, yy)]).intersection(reg))
        return out

    def column_tex(pane, ctx, shade=False):
        """A standing column of the ruins: its drums stacked (joints across), flutes painted down it."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for yy in np.arange(y1 - 1.6, y0 + 0.4, -1.6):
            out += flat(LineString([(x0 - 1, yy), (x1 + 1, yy)]).intersection(reg))
        for xx in np.linspace(x0, x1, 4)[1:-1]:
            out += flat(LineString([(xx, y0), (xx, y1)]).intersection(reg.buffer(-0.05)))
        if shade:
            out += hatch(pane.difference(affinity.translate(pane, -0.5, 0)).buffer(-0.08), 0.28, 90)
        return out

    def lintel_tex(pane, ctx):
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        return flat(LineString([((x0 + x1) / 2 - 0.3, y0), ((x0 + x1) / 2 - 0.3, y1)]).intersection(reg))

    def coursed_shade(pane, ctx):
        return coursed(pane, ctx) + hatch(pane.buffer(-0.1), 0.34, 90)

    def voussoirs(pane, ctx):
        """The arch: wedge-shaped stones radiating from its centre."""
        reg = pane.buffer(-0.1)
        c = ctx.Tp([(7.8, 19.4)])[0]
        out = []
        for a in np.radians(np.arange(180, 361, 22.5)):
            d = np.array([np.cos(a), np.sin(a)])
            out += flat(LineString([c, c + d * 5]).intersection(reg))
        return out

    def ripples(pitch, seg, gap, lift):
        def f(pane, ctx):
            reg = pane.buffer(-0.15)
            x0, y0, x1, y1 = pane.bounds
            out = []
            for j, y in enumerate(np.arange(y0 + 0.3, y1, pitch)):
                x = x0 - (seg + gap) * (0.5 if j % 2 else 0.0)
                while x < x1:
                    out += flat(LineString(catmull([(x, y), (x + seg / 2, y - lift), (x + seg, y)], n=6)).intersection(reg))
                    x += seg + gap
            return out
        return f

    srng = np.random.default_rng(5)

    def stipple(pitch, r):
        def f(pane, ctx):
            reg = pane.buffer(-0.2)
            x0, y0, x1, y1 = pane.bounds
            out = []
            for j, y in enumerate(np.arange(y0, y1, pitch * 0.87)):
                for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
                    q = Point(x + srng.uniform(-0.3, 0.3) * pitch, y + srng.uniform(-0.3, 0.3) * pitch)
                    if reg.contains(q):
                        out.append(q.buffer(r, 6).exterior)
            return out
        return f

    tex.update({"night": night, "stone": stone, "stone_lit": stone, "flute": flute, "flute_shade": flute_shade,
                "ruin": coursed, "ruin_shade": coursed_shade, "arch": voussoirs, "capital": stone,
                "lintel": lintel_tex, "column": column_tex,
                "column_shade": lambda p, c: column_tex(p, c, True), "drum": drum_tex, "drum_end": stone_shade, "sand_far": ripples(0.4, 0.8, 0.5, 0.08), "sand_mid": stipple(0.6, 0.07),
                "sand_near": stipple(0.7, 0.08)})

    tex["glory"] = glory_rings(HALO_C, HALO_R)

    return Subject(
        name="euphemia-owl-desert",
        parts=parts,
        leads=leads,
        role_of=role_of,
        halo=(HALO_C, HALO_R),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
