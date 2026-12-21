"""Microbus the Tardigrade - in the fiery furnace (Daniel 3:25).

Nebuchadnezzar heated the furnace seven times hotter than usual and threw in Shadrach, Meshach
and Abednego; then he saw four men walking loose in the midst of the fire, unhurt, "and the
form of the fourth is like the Son of God". Nobody noticed the fifth: Microbus, less than half
a millimetre long, walking calmly through the flames beside them.

Inside the furnace: its brick dome curves round the hole (the vent the king looked in by).
Two blazes of tall S-shaped flame tongues, red and gold, rise from the floor past Microbus into
the shoulders. The young men are not drawn, only implied: three haloes stand in the left-hand
blaze, each a ring of pearls and glory round an empty centre (the hero's own halo with no head
in it); in the right-hand blaze stands the fourth, a gold cruciform nimbus with a red cross
pattee (the halo kept for Christ). Between the fires Microbus, haloed himself, walks across
the furnace floor on his eight stubby legs, eyes half shut, entirely unbothered.

Pinned layout: the design is drawn in mm. Microbus's rump claws on the ring (below left), the
outer halo of the three on the ring (left) and the fourth's nimbus on the ring (upper right) hold
the builder at 1:1, so the flames and the brick dome (scenery, in mm) stay where they are drawn.
The tardigrade himself is in _microbus_tardigrade_common.py.
"""
import os
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
from _microbus_tardigrade_common import Microbus, Pose, blade, hatch  # noqa: E402
from medallion_lib import Subject, flat, tex_dots  # noqa: E402

HOLE = np.array([17.5, 8.6])
S_FIG = 0.82                                   # Microbus's scale
AT = (17.716, 24.4)                            # where his local origin goes (mm)

# the fire: tongue centrelines (mm, from the floor or a root hidden behind him up to the tip),
# widths along them, glass; painted back to front
FLAMES = [
    # left: the three young men, rising from the floor past his rump
    ([(11.2, 34.0), (10.2, 27.0), (10.7, 21.0), (10.0, 17.2), (11.0, 14.4), (10.5, 12.3)], [3.2, 3.4, 4.0, 3.8, 2.2, 0.1],
     "fire_red"),
    ([(9.6, 34.0), (7.6, 27.0), (8.6, 20.5), (7.2, 15.6), (8.0, 11.2), (7.3, 8.4), (8.4, 6.2)],
     [3.2, 3.6, 4.4, 4.6, 4.0, 2.2, 0.1], "fire_gold"),
    ([(8.4, 34.0), (5.8, 27.4), (4.5, 22.0), (3.9, 17.4), (4.6, 13.8), (3.9, 11.8)], [3.2, 3.8, 4.4, 4.6, 2.6, 0.1],
     "fire_red"),
    # right: the fourth's blaze; the inner tongue rises from behind his head
    ([(24.6, 24.0), (25.0, 20.6), (25.3, 17.0), (24.2, 14.2), (24.7, 12.3)], [3.4, 3.8, 3.4, 2.0, 0.1], "fire_red"),
    ([(26.6, 34.0), (29.2, 27.0), (30.5, 22.0), (31.1, 17.6), (30.7, 14.8), (30.4, 12.6)], [3.2, 3.8, 4.4, 4.4, 2.6, 0.1],
     "fire_red"),
    ([(25.6, 34.0), (27.6, 26.0), (26.6, 20.4), (28.4, 15.6), (28.6, 11.2), (27.7, 8.6), (27.0, 6.7)],
     [3.2, 3.6, 4.4, 4.8, 4.4, 2.4, 0.1], "fire_gold"),
]
TRIO = [(4.41, 16.354, 1.55), (7.75, 11.2, 1.5), (10.45, 16.2, 1.45)]   # the young men's haloes (the first on the ring)
FOURTH = (29.258, 12.861, 2.05)                                          # the cruciform nimbus (on the ring)


def build(style):
    M = Microbus(Pose(AT, s=S_FIG), legs="walk")
    fig = M.figure.union(M.claws)

    # ---------------- the haloes (subject parts: two touch the ring and pin the layout) ----------------
    discs = [Point(x, y).buffer(r, 96) for x, y, r in TRIO + [FOURTH]]
    fx, fy, fr = FOURTH
    # the fourth's cross pattee: arms flaring out to the rim of the nimbus
    ri, w0, w1 = fr - 0.5, 0.26, 0.62
    arms = []
    for k in range(4):
        a = np.radians(90 * k)
        d = np.array([np.cos(a), np.sin(a)]); n = np.array([-d[1], d[0]])
        c = np.array([fx, fy])
        arms.append(Polygon([tuple(c + n * w0 - d * 0.3), tuple(c + d * ri + n * w1), tuple(c + d * ri - n * w1),
                             tuple(c - n * w0 - d * 0.3)]))
    cross = unary_union(arms).buffer(0)
    leads = M.leads + flat(cross.boundary)

    def role_of(pt, pane):
        if fig.buffer(0.02).contains(pt):
            return M.role(pt)
        if cross.buffer(0.02).contains(pt):
            return "cross_red"
        if Point(fx, fy).distance(pt) < fr + 0.05:
            return "nimbus4"
        return "halo_one"

    # ---------------- the furnace (scenery, mm) ----------------
    def scenery(ctx, fr_):
        snap = lambda g: shapely.set_precision(g.buffer(0), 0.002)
        regs = [{"poly": snap(fr_["field"]), "role": "vault"}]
        for cl, ws, tex in FLAMES:
            # 0.36 mm leads: bolder than the default, and they fill solid at the laser's 0.045 mm step
            regs.append({"poly": snap(blade(cl, ws, n=14)), "role": tex, "lead_mm": 0.36})
        return regs

    # ---------------- textures (mm) ----------------
    def vault(pane, ctx):
        """The furnace's brick dome: courses curving round the hole, joints staggered."""
        reg = pane.buffer(-0.1)
        out = []
        h = 1.3
        for j, r in enumerate(np.arange(7.8, 30, h)):
            out += flat(Point(*HOLE).buffer(r, 256).exterior.intersection(reg))
            n = int(2 * np.pi * (r + h / 2) / 2.6)
            for k in range(n):
                a = 2 * np.pi * (k + (0.5 if j % 2 else 0)) / n
                d = np.array([np.cos(a), np.sin(a)])
                out += flat(LineString([HOLE + d * (r + 0.12), HOLE + d * (r + h - 0.12)]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def fire_red(pane, ctx):
        return hatch(pane.buffer(-0.07), 0.42, 90)

    def fire_gold(pane, ctx):
        return tex_dots(pane, 0.55, 0.08)

    def pearls(c, rp, reg, half_step=False):
        n = int(round(2 * np.pi * rp / 0.5))
        out = []
        for k in range(n):
            a = 2 * np.pi * (k + (0.5 if half_step else 0)) / n
            p = c + rp * np.array([np.cos(a), np.sin(a)])
            if reg.contains(Point(*p).buffer(0.1)):
                out.append(LineString(Point(*p).buffer(0.09, 10).exterior.coords))
        return out

    def halo_one(pane, ctx):
        """A halo seen whole: clear glass, a ring of pearls round the edge, fine rays of glory
        round an empty centre (the hero's halo, without a head in it)."""
        rp_ = np.array(pane.representative_point().coords[0])
        x, y, r = min(TRIO, key=lambda t: np.hypot(t[0] - rp_[0], t[1] - rp_[1]))
        c = np.array([x, y])
        reg = pane.buffer(-0.1)
        out = pearls(c, r - 0.5, reg)
        out += flat(Point(*c).buffer(r - 0.74, 96).exterior.intersection(reg))
        for a in np.arange(0, 360, 10):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([c + d * (r * 0.3), c + d * (r - 0.88)]).intersection(reg))
        return [l for l in out if l.length > 0.12]

    def nimbus4(pane, ctx):
        """The cruciform nimbus: gold, a ring of pearls round its edge."""
        c = np.array([fx, fy])
        rp = fr - 0.58
        out = pearls(c, rp, pane.buffer(-0.1), half_step=True)
        return out + tex_dots(pane.intersection(Point(*c).buffer(rp - 0.25, 96)), 0.38, 0.065, inset=0.1)

    def cross_red(pane, ctx):
        return hatch(pane.buffer(-0.06), 0.3, 90)

    return Subject(
        name="microbus-tardigrade",
        parts=M.parts + discs,
        leads=leads,
        role_of=role_of,
        details=M.details,
        eyes=M.eyes,
        halo=M.halo,
        avoid=M.avoid,
        sky_rays=0,
        scenery=scenery,
        textures={**M.textures(), "vault": vault, "fire_red": fire_red, "fire_gold": fire_gold,
                  "halo_one": halo_one, "nimbus4": nimbus4, "cross_red": cross_red},
    )
