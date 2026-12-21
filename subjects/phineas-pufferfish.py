"""Phineas the Pufferfish - the coin in the fish's mouth (Matthew 17:27). Front of the pair
(reverse: phineas-pufferfish-tobias).

Simon had been told to go down to the sea, cast a hook, and take up the first fish that came up: in
its mouth he would find a piece of money for the temple tax. The first fish up was Phineas, who had
swallowed a silver coin and was in no mood to give it back.

An underwater cut-away of the Sea of Galilee. Phineas (the shared figure in
_phineas_pufferfish_common.py), haloed, faces left, blown up into a bristling ball of indignation:
spines all round, heavy lid slanting down, pupil glaring. A silver coin (a disc with a raised rim and
a stamped star) is clamped in his pursed lips, and the fishing line runs straight up from his lip to
the fishing boat. The boat floats on the level waterline in the upper-left shoulder: a lateen sail
and mast, the dark planked hull above the water and the same hull, paler, seen through the water
below it, the stern going behind the hole's collar. He is fuming: a column of bubbles rises from his
lips to the surface. Over the water, the far hills of Galilee and wedges of light from the hole;
under it, long shafts of sunlight slant down through the water behind him; a stone on the bottom.

Design units are mm on the medallion; the layout is pinned at about 1:1 (the ball is pinched between
the collar and the bottom of the ring; scenery() warns if the placement moves). The scenery is placed
with ctx.T, so it follows the fish if the placement moves a little.
"""
import os
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

sys.path.insert(0, os.path.dirname(__file__))
from medallion_lib import Subject, catmull, flat  # noqa: E402
import _phineas_pufferfish_common as pc  # noqa: E402

H = (17.5, 24.03)              # the middle of his ball (mm)
S = 1.019
Y_W = 13.6                     # the waterline
COIN_L, COIN_R = (9.4, 0.4), 2.15   # the coin: centre in his own frame (facing right), radius (mm)
LINE_TOP = (9.95, 11.6)       # where the line leaves the boat's gunwale


def coin_shapes(f):
    COIN_C = f.P(COIN_L)
    c = Point(*COIN_C)
    disc = c.buffer(COIN_R, 96)
    rim = c.buffer(COIN_R - 0.62, 96).exterior                     # the raised rim (painted)
    # a stamped eight-pointed star
    pts = []
    for i in range(16):
        a = np.radians(-90 + i * 22.5)
        r = 0.95 if i % 2 == 0 else 0.42
        pts.append((COIN_C[0] + r * np.cos(a), COIN_C[1] + r * np.sin(a)))
    star = Polygon(pts)
    return disc, rim, star


def build(style):
    f = pc.Puffer("puffed", H=H, s=S, mirror=True, gaze=(-0.05, -0.08))
    disc, rim, star = coin_shapes(f)
    lip_top = np.array(f.P((7.45, -0.5)))                            # the hook is in his upper lip
    line_pts = [LINE_TOP, tuple(lip_top)]
    line = LineString(line_pts).buffer(0.07, cap_style=2)

    parts = f.parts + [disc, line]
    leads = f.leads(coin=disc) + [disc.exterior.difference(f.lips.buffer(0.02))]

    def role_of(pt, pane):
        if f.lips.buffer(0.03).contains(pt):
            return "pf_lips"
        if disc.buffer(0.03).contains(pt) and not f.body.buffer(-0.05).contains(pt):
            return "coin"
        r = f.role(pt)
        return r or "clear"

    # ---------------- scenery (design units = mm) ----------------
    # the fishing boat in the upper-left shoulder: bow on the left, the stern behind the collar, one mast
    # with a triangular sail filling the shoulder
    SHEER = [(4.75, 10.0), (5.6, 10.85), (7.2, 11.3), (9.5, 11.45), (12.0, 11.4), (15.0, 11.0)]
    KEEL = [(15.0, 13.0), (13.6, 14.35), (11.8, 14.85), (9.6, 14.95), (7.8, 14.6), (6.5, 13.7),
            (5.45, 12.2), (4.95, 10.9), (4.75, 10.0)]
    hull = Polygon(list(catmull(SHEER, n=10)) + list(catmull(KEEL, n=10))).buffer(0)
    strake = LineString(catmull([(3.5, 11.6), (5.5, 12.35), (8.0, 12.7), (11.0, 12.75), (15, 12.5)], n=10))
    MAST_X = 8.7
    MAST_TOP = 5.6
    mast = [LineString([(MAST_X + d, 11.6), (MAST_X + d, 2.0)]) for d in (-0.13, 0.13)]    # runs up behind the ring
    sail = Polygon([(MAST_X - 0.13, MAST_TOP + 0.55), (MAST_X - 0.13, 11.8), (5.0, 11.8)])
    seams = [LineString([(MAST_X - 0.13, y), (MAST_X - 0.13 - (y - MAST_TOP - 0.55) * (MAST_X - 5.73) / (10.2 - MAST_TOP), y)])
             for y in (8.0, 9.4)]

    # far hills of Galilee on the right horizon
    HILLS = [(21.0, Y_W + 0.2), (22.6, 12.6), (24.6, 11.8), (26.6, 11.55), (28.8, 11.95), (30.6, 11.4),
             (33.5, 11.2), (33.5, Y_W + 0.2)]
    # he is fuming: bubbles rise from him to the surface (mm: centre, radius)
    BUBBLES = [((6.55, 21.45), 0.48), ((5.75, 19.55), 0.52), ((6.35, 17.35), 0.62), ((5.5, 15.1), 0.72)]
    # stones on the bottom of the lake, cut by the window (lit on the upper left)
    STONES = [[(5.6, 27.6), (6.9, 26.9), (8.6, 27.15), (9.9, 28.3), (10.4, 30.0), (9.6, 32.5), (5.0, 32.5)]]
    SRC = np.array([-22.0, -30.0])         # the sun, far off to the upper left
    SHAFTS = [(12.6, 14.6), (17.8, 19.8), (23.0, 24.8), (28.0, 29.6)]    # where each shaft meets the surface

    def scenery(ctx, fr):
        if abs(ctx.k - 1) > 0.01 or np.hypot(*ctx.off) > 0.2:
            print("WARNING: placement moved: k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []
        # the sky: plain glowing glass behind the boat; wedges of light from the hole on the right
        regs.append({"poly": T(box(-5, -5, 40, Y_W)), "role": "sky_a", "leads": [T(m) for m in mast]})
        for i, a in enumerate(np.arange(-78.75, 0, 22.5)):
            a0, a1 = np.radians(a - 11.25), np.radians(a + 11.25)
            regs.append({"poly": Polygon([tuple(hc), tuple(hc + 40 * np.array([np.cos(a0), np.sin(a0)])),
                                          tuple(hc + 40 * np.array([np.cos(a1), np.sin(a1)]))]).intersection(T(box(-5, -5, 40, Y_W))),
                         "role": "sky_a" if i % 2 else "sky_plain"})
        regs.append({"poly": T(Polygon(catmull(HILLS, n=8)).buffer(0)), "role": "hills"})
        # the water, with shafts of light falling through it
        regs.append({"poly": T(box(-5, Y_W, 40, 40)), "role": "deep"})
        for x0, x1 in SHAFTS:
            far = lambda x: SRC + (np.array([x, Y_W]) - SRC) * 4.0
            sh = Polygon([(x0, Y_W), (x1, Y_W), tuple(far(x1)), tuple(far(x0))])
            regs.append({"poly": T(sh.intersection(box(-5, Y_W, 40, 40))), "role": "shaft"})
        for st in STONES:
            regs.append({"poly": T(Polygon(st)), "role": "stone"})
        for c, r in BUBBLES:
            regs.append({"poly": T(Point(*c).buffer(r, 48)), "role": "bubble"})
        # the boat on top
        regs.append({"poly": T(sail), "role": "sail"})
        regs.append({"poly": T(hull.intersection(box(-5, -5, 40, Y_W))), "role": "hull", "leads": [T(strake)]})
        regs.append({"poly": T(hull.intersection(box(-5, Y_W, 40, 40))), "role": "hull_wet"})
        for r in regs:
            r["poly"] = shapely.set_precision(r["poly"].buffer(0), 0.002)
        return pc.tidy(regs, fr["avail"], hard=("hull", "hull_wet", "sail", "bubble", "stone"))

    # ---------------- textures (mm) ----------------
    def shaft(pane, ctx):
        """A shaft of light in the water: fine streaks running down it."""
        reg = pane.buffer(-0.12)
        c = SRC
        out = []
        for a in np.radians(np.arange(20, 80, 0.3)):
            out += flat(LineString([tuple(c), tuple(c + 120 * np.array([np.cos(a), np.sin(a)]))]).intersection(reg))
        return [l for l in out if l.length > 0.25]

    def stone(pane, ctx):
        """A stone on the lake bottom: a sparse stipple."""
        reg = pane.buffer(-0.18)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.5)):
            for x in np.arange(x0 + (0.3 if j % 2 else 0.05), x1, 0.6):
                h1, h2 = pc.hash01(x * 3.3 + y * 1.7), pc.hash01(x * 1.9 - y * 4.1)
                p = Point(x + (h1 - 0.5) * 0.25, y + (h2 - 0.5) * 0.25)
                if reg.contains(p):
                    out.append(LineString(p.buffer(0.06, 6).exterior.coords))
        return out

    def bubble(pane, ctx):
        """A bubble: clear, with a little highlight toward the light."""
        c = np.array(pane.centroid.coords[0])
        r = np.sqrt(pane.area / np.pi)
        th = np.linspace(np.radians(195), np.radians(255), 12)
        rr = max(r - 0.38, 0.12)
        return [LineString(np.c_[c[0] + rr * np.cos(th), c[1] + rr * np.sin(th)])]

    def coin_tex(pane, ctx):
        """The silver coin: its rim and a stamped star (painted)."""
        r = ctx.T(rim).intersection(pane.buffer(-0.1))
        st = ctx.T(star.exterior).intersection(pane.buffer(-0.1))
        return flat(r) + flat(st)

    def hull_tex(pane, ctx):
        """The boat's dark planked hull."""
        return pc.hatch(pane.buffer(-0.08), 0.34, 45) + pc.hatch(pane.buffer(-0.08), 0.34, -45)

    def hull_wet(pane, ctx):
        """The hull below the waterline, seen through the water: the same dark wood, paler."""
        return pc.hatch(pane.buffer(-0.08), 0.62, 45) + pc.hatch(pane.buffer(-0.08), 0.62, -45)

    textures = {
        "pf_back": lambda p, c: pc.spines_tex(p, c, f.centre_mm(c), pitch=0.72),
        "pf_face": lambda p, c: pc.spines_tex(p, c, f.centre_mm(c), pitch=0.95, spots=False),
        "pf_belly": lambda p, c: pc.spines_tex(p, c, f.centre_mm(c), pitch=1.0, spots=False),
        "pf_eye": lambda p, c: [],
        "pf_lid": lambda p, c: pc.hatch(p.buffer(-0.1), 0.3, 0),
        "pf_fin": lambda p, c: pc.fin_rays(p, f.fin_root_mm(c, p)),
        "pf_tail": lambda p, c: pc.fin_rays(p, f.fin_root_mm(c, p)),
        "pf_lips": lambda p, c: [],
        "coin": coin_tex,
        "sky_plain": lambda p, c: [],
        "sail": lambda p, c: [l for m in seams for l in flat(c.T(m).intersection(p.buffer(-0.12)))],
        "hills": lambda p, c: pc.hatch(p.buffer(-0.08), 0.42, 45),
        "shaft": shaft,
        "deep": lambda p, c: pc.hatch(p.buffer(-0.08), 0.42, 0),
        "bubble": bubble,
        "stone": stone,
        "hull": hull_tex,
        "hull_wet": hull_wet,
    }

    return Subject(
        name="phineas-pufferfish",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=f.details(),
        eyes=f.eyes(),
        halo=(f.P((4.8, -3.55)), 4.6),
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
