"""Ignatius the Octopus - the sermon to the fishes, off Rimini, 1222.

When Saint Anthony of Padua preached to the fishes at Rimini because the
townspeople would not listen, the fishes lined up in rows with their heads out
of the water. Here Ignatius has taken the pulpit himself: he sits on a rock that
rises out of the sea like a pulpit (a broad top on a narrower stem), haloed,
wide-eyed, his arms flung out toward his congregation and draped over the rock.
The fishes listen in three neat ranks, heads out of the water and mouths open,
all turned up toward him. Behind them the sea runs back to a level shore and
the walls, campanile and dome of Rimini.

His eight arms radiate from under his head like the spokes of the window, each
rolling up into a curl with a row of suckers on its inside. His mouth is a small
open "O": he is mid-sermon.

Design units are mm on the medallion, and the placement is pinned at 1:1 by four
contacts: his mantle on the collar, his right arm's curl on the ring, and the
outermost fish of the middle and front ranks on the ring. If you change the outline,
check the build stays at k = 1 (scenery() warns if the placement moves).
"""
import os
import sys

import numpy as np
import shapely
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, Point, Polygon, box

sys.path.insert(0, os.path.dirname(__file__))
from medallion_lib import Subject, catmull, curve, flat, polys  # noqa: E402
import _ignatius_octopus_common as oc  # noqa: E402

S = 0.80                       # his scale on this side
H = (25.4, 20.3)               # his head (between the eyes), mm
LEAN = 22                      # his mantle leans back, away from the congregation
Y_HOR = 15.2                   # the far shore's waterline (horizon)
RT = 23.9                      # the pulpit rock's top

# his arms (mm): root (under his head), heading (degrees, y down), stem length, bend, curl radius, curl turn
# (+ = clockwise). Clockwise round him from the top: up and over like a shepherd's crook, out and up,
# held out (curling down in blessing), over the ledge, three down the rock's face, one curled up on its right.
ARMS = [
    dict(curl=((24.3, 20.2), 241, 3.6, 2, 1.05, -195), w0=2.3, w1=1.15, z=3),
    dict(curl=((23.8, 21.2), 190, 7.4, 6, 1.0, 185), w0=2.3, w1=1.15, z=2),
    dict(curl=((23.8, 21.9), 178, 6.2, -4, 1.0, -185), w0=2.3, w1=1.15),
    dict(curl=((24.2, 22.1), 140, 4.4, 10, 0.9, -100), w0=2.3, w1=1.15),
    dict(curl=((24.8, 22.3), 112, 5.2, 4, 0.9, 100), w0=2.3, w1=1.15),
    dict(curl=((25.5, 22.3), 86, 4.1, -4, 0.9, 100), w0=2.3, w1=1.15),
    dict(curl=((26.2, 22.1), 52, 3.0, -4, 0.9, 90), w0=2.3, w1=1.15),
    dict(curl=((26.8, 21.6), 8, 3.12, -6, 0.95, -205), w0=2.3, w1=1.15),
]

# a fish, local: horizontal, facing +x, snout at x = 4.55 with an open mouth; only the head shows
FISH = [(4.6, -0.55), (3.9, -1.35), (2.6, -2.05), (0.6, -2.3), (-2.0, -2.1), (-4.5, -1.3), (-6.5, 0.0),
        (-4.5, 1.3), (-2.0, 2.0), (0.6, 2.1), (2.6, 1.8), (3.9, 1.15), (4.55, 0.55), (3.95, 0.0)]
GILL = [(1.3, -2.7), (0.5, -1.0), (0.45, 0.7), (1.15, 2.5)]
FISH_EYE = (2.45, -0.85)

# three ranks, back to front: (waterline y, size, tilt of the snout up toward him in degrees, x of each fish,
# where the waterline crosses the fish's own axis: the far rank shows a little more body)
ROWS = [
    (18.85, 0.47, 60, [4.6, 7.9, 11.2], -3.0),
    (22.9, 0.55, 64, [4.96, 8.95, 12.9], -2.2),
    (28.3, 0.63, 68, [9.05, 13.05], -1.9),
]


def fish_head(xw, yw, sc, tilt, xa):
    """A listening fish: its head out of the water at (xw, yw), snout tilted up toward the pulpit."""
    def M(g):
        g = translate(g, -xa, 0)
        g = rotate(scale(g, sc, sc, origin=(0, 0)), -tilt, origin=(0, 0))
        return translate(g, xw, yw)
    above = box(-60, -60, 60, yw)
    whole = M(Polygon(catmull(FISH, closed=True, n=10)).buffer(0))
    body = max(polys(whole.intersection(above)), key=lambda g: g.area)
    g = M(curve(GILL, n=8))
    head = Polygon(list(g.coords) + [tuple(M(Point(9, 6)).coords[0]), tuple(M(Point(9, -6)).coords[0])]).buffer(0)
    eye = M(Point(*FISH_EYE)).coords[0]
    return dict(sil=body, gill=g, head=head.intersection(body), eye=(eye, max(0.5 * sc, 0.24)))


def build(style):
    octo = oc.Octopus(H, S, lean=LEAN, arms=ARMS, gaze=(-1.0, -0.6), lid=None)
    fishes = [fish_head(x, yw, sc, tilt, xa) for yw, sc, tilt, xs, xa in ROWS for x in xs]

    parts = [octo.silhouette()] + [f["sil"] for f in fishes]
    leads = octo.leads() + [f["gill"] for f in fishes]
    eyes = list(octo.pupils) + [f["eye"] for f in fishes]
    details = octo.mouth("o")

    def role_of(pt, pane):
        r = octo.role(pt)
        if r:
            return r
        for f in fishes:
            if f["sil"].buffer(0.05).contains(pt):
                return "clear" if f["head"].contains(pt) else "fish_body"
        return "clear"

    # ---------------- scenery (mm) ----------------
    # the pulpit: a rock rising out of the sea, broad on top with a ledge toward the congregation,
    # undercut to a narrower stem
    ROCK = [(20.2, RT + 0.3), (21.4, RT - 0.25), (24.0, RT - 0.2), (27.0, RT - 0.45), (30.6, RT - 0.1), (31.6, 25.0),
            (33, 25), (33, 40), (18, 40), (19.6, 30.6), (20.6, 29.2), (21.0, 27.4), (20.4, 26.0), (19.9, 25.0)]
    # lit on the left, in shadow on the right; the ridge between them runs down behind one of his arms
    RIDGE = [(25.8, RT - 1.0), (25.85, 26.2), (26.3, 28.2), (25.8, 30.2), (26.0, 40)]
    LIT = Polygon(RIDGE + [(18, 40), (18, RT - 1.0)]).buffer(0)
    RIDGES = [LineString(RIDGE)]

    SHORE_Y = 14.15
    WALL_Y = 13.1
    camp = Polygon([(5.3, WALL_Y), (5.3, 10.0), (6.9, 10.0), (6.9, WALL_Y)])
    church = Polygon([(7.5, WALL_Y), (7.5, 11.9), (10.2, 11.9), (10.2, WALL_Y)])
    dome = Polygon([(7.85, 11.95)] + [(8.85 + 1.0 * np.cos(a), 11.95 - 1.0 * np.sin(a)) for a in np.linspace(np.pi, 0, 24)]
                   + [(9.85, 11.95)])
    merlons = [p for x in np.arange(1.8, 10.4, 1.45) for p in
               ((x, WALL_Y), (x, WALL_Y - 0.6), (x + 0.75, WALL_Y - 0.6), (x + 0.75, WALL_Y))]

    def arch(x0, x1, y_top, y_bot, n=10):
        r = (x1 - x0) / 2
        return Polygon([(x0, y_bot), (x0, y_top + r)] + [((x0 + x1) / 2 + r * np.cos(a), y_top + r - r * np.sin(a))
                                                         for a in np.linspace(np.pi, 0, n)] + [(x1, y_bot)])
    OPENINGS = [arch(5.8, 6.4, 10.6, 11.6), arch(8.45, 9.25, 12.1, WALL_Y + 0.05)]     # belfry, church door (painted solid)
    TOWN = [  # (polygon, role): the walls, campanile and domed church of Rimini on the far shore
        (Polygon([(1.0, SHORE_Y), (1.0, WALL_Y)] + merlons + [(14.6, WALL_Y), (14.6, SHORE_Y)]).buffer(0), "wall"),
        (camp, "tower"),
        (Polygon([(5.05, 10.05), (6.1, 8.75), (7.15, 10.05)]), "roof"),
        (church, "tower"),
        (dome, "roof"),
    ]

    def scenery(ctx, fr):
        if abs(ctx.k - 1) > 0.004 or np.hypot(*ctx.off) > 0.12:
            print("WARNING: placement moved: k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        regs = []
        big = 60
        regs.append({"poly": T(box(-big, Y_HOR, big, big)), "role": "sea_far"})
        for i, (yw, sc, tilt, xs, xa) in enumerate(ROWS):
            wave = [(x, yw + 0.11 * np.sin(2 * np.pi * (x + i * 0.6) / 1.6)) for x in np.arange(-2, 25.01, 0.08)]
            regs.append({"poly": T(Polygon(wave + [(25, big), (-2, big)]).buffer(0)), "role": "sea"})
        regs.append({"poly": T(box(-big, SHORE_Y, 19.0, Y_HOR)), "role": "shore"})
        for poly, role in TOWN:
            regs.append({"poly": T(poly), "role": role})
        rock = Polygon(ROCK).buffer(0)
        regs.append({"poly": T(rock), "role": "rock_shade", "leads": [T(r) for r in RIDGES]})
        regs.append({"poly": T(LIT.intersection(rock)), "role": "rock_lit"})
        for r in regs:
            r["poly"] = shapely.set_precision(r["poly"].buffer(0), 0.002)
        return regs

    def sea(pane, ctx, pitch=0.42, dash=1.1, gap=0.45):
        """Water: staggered level dashes."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, pitch)):
            x = x0 - (0.7 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + dash, y)]).intersection(reg))
                x += dash + gap
        return out

    def fish_body(pane, ctx):
        """Fish scales: rows of small arcs (only whole ones)."""
        reg = pane.buffer(-0.07)
        x0, y0, x1, y1 = reg.bounds
        out = []
        th = np.linspace(0, np.pi, 10)
        for j, y in enumerate(np.arange(y0 + 0.05, y1 + 0.3, 0.34)):
            for x in np.arange(x0 - 0.2 + (0.21 if j % 2 else 0), x1 + 0.3, 0.42):
                arc = LineString(np.c_[x + 0.21 * np.cos(th), y + 0.19 * np.sin(th)])
                if reg.contains(arc):
                    out.append(arc)
        return out

    def rock_lit(pane, ctx):
        """Sunlit stone: a sparse grain of tiny stipples."""
        reg = pane.buffer(-0.25)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.62)):
            for x in np.arange(x0 + 0.3 + (0.36 if j % 2 else 0), x1, 0.72):
                h1, h2 = oc.hash01(x * 3.3 + y * 1.7), oc.hash01(x * 1.9 - y * 4.1)
                p = Point(x + (h1 - 0.5) * 0.3, y + (h2 - 0.5) * 0.3)
                if reg.contains(p):
                    out.append(LineString(p.buffer(0.055, 6).exterior.coords))
        return out

    textures = {
        "octo_mantle": lambda p, c: oc.skin_spots(p, c),
        "octo_shade": lambda p, c: oc.hatch(p, -55, 0.36),
        "octo_arm": lambda p, c: oc.suckers(p, c, octo),
        "octo_eye": lambda p, c: [],
        "octo_lid": lambda p, c: oc.hatch(p, 0, 0.3),
        "octo_face": lambda p, c: [],
        "fish_body": fish_body,
        "sea": sea,
        "sea_far": lambda p, c: oc.hatch(p, 0, 0.45),
        "shore": lambda p, c: [],
        "wall": lambda p, c: [],
        "tower": lambda p, c: [l for o in OPENINGS for l in oc.solid(c.T(o).intersection(p.buffer(-0.1)), c)],
        "roof": lambda p, c: oc.hatch(p, 90, 0.36),
        "rock_lit": rock_lit,
        "rock_shade": lambda p, c: oc.hatch(p, 55, 0.34),
    }

    return Subject(
        name="ignatius-octopus",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=eyes,
        halo=(octo.P((1.6, -6.0)), 5.6),
        avoid=[],
        scenery=scenery,
        textures=textures,
    )
