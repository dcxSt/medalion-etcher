"""Khepri the Scarab - the sundial of Ahaz (2 Kings 20:9-11). Reverse of khepri-scarab.

When King Hezekiah asked for a sign that he would recover from his illness, Khepri rolled
the sun back ten degrees on the sundial of Ahaz, which no other beetle has ever attempted.

The hole is the sun again. In the court of Hezekiah's palace stands the great stepped dial:
a block of dressed stone whose steps climb to the left, up to the palace door; its flank is
the dial face, hour lines fanning from the gnomon's foot, and the gnomon's shadow (a slim
black hand) points straight away from the sun. Khepri, the same beetle as on the front, is
walking backwards up the steps the way a dung beetle pushes its ball: head down at the foot
of the stairs, rear toward the sun, his hind legs pressed against its rim to roll it back up
toward the palace. His near legs stand on the steps, his far middle leg is lifted mid-stride.
The palace rises in the left shoulder (a crenellated keep and the gate tower over the door);
a ring of glory round the sun, blue sky and two clouds on the right, flagstones in front.

Composition against the front: the front is symmetric and still (he holds the sun); this
side is a diagonal and in motion (he rolls it), architecture instead of landscape, a ring of
glory instead of rays.

Pinned layout: the design is drawn in mm. The stair block is part of the subject: it stands
on the court floor with both bottom corners on the ring, and with his two feet pressed on the
sun it holds the builder at 1:1 (k ~ 0.996), so the feet stay on the sun's rim; check_pin()
warns if that ever drifts. All scenery that must line up with the block goes through ctx.T.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
from _khepri_scarab_common import (Beetle, Pose, check_pin, hatch_lines, jointed, limits, on_sun,  # noqa: E402
                                   rim_foot, spines)
from medallion_lib import Subject  # noqa: E402

TILT, S = 26.0, 0.88          # he leans so his rear points at the sun; head down the stairs, to the right

# the stair block: steps climbing to the left from the court floor
Y_G = 29.6                    # the court floor
RUN, RISE = 2.4, 1.2
X_TOP, Y_TOP = 10.4, 21.5     # the top tread (at the palace door) ends here, the steps begin
N_STEPS = 6
HUB = np.array([12.2, 24.4])  # the dial's centre: the foot of its gnomon


def tread_y(x):
    k = int(np.clip(np.floor((x - X_TOP) / RUN) + 1, 0, N_STEPS))
    return Y_TOP + k * RISE if x >= X_TOP else Y_TOP


def block_outline(x_l, x_r):
    pts = [(x_l, Y_G), (x_l, Y_TOP)]
    for k in range(N_STEPS):
        x = X_TOP + k * RUN
        pts += [(x, Y_TOP + k * RISE), (x, Y_TOP + (k + 1) * RISE)]
    pts += [(x_r, Y_TOP + N_STEPS * RISE), (x_r, Y_G)]
    return Polygon(pts).buffer(0)


def merlons(x0, x1, y, w, gap, h=0.8):
    out, x = [], x0
    while x + w <= x1 + 1e-6:
        out.append(Polygon([(x, y + 0.2), (x, y - h), (x + w, y - h), (x + w, y + 0.2)]))
        x += w + gap
    return out


def build(style):
    lim = limits(style)
    hc = lim["hc"]
    # the block's bottom corners sit on the subject's limit inside the ring (they pin the layout)
    half = np.sqrt(lim["r_ok"] ** 2 - (Y_G - lim["c0"][1]) ** 2)
    X_L, X_R = lim["c0"][0] - half + 0.01, lim["c0"][0] + half - 0.01

    # ------------------------------------------------------------------ Khepri
    rear = hc + 8.45 * np.array([np.cos(np.radians(64)), np.sin(np.radians(64))])
    head_dir = np.array([np.sin(np.radians(TILT)), np.cos(np.radians(TILT))])
    B = Beetle(Pose(rear + 7.2 * S * head_dir, TILT, s=S))
    R, L = B.coxa, B.coxa_l          # R: his far (upper right) side; L: the side toward the steps
    W = 0.375                        # leg width: the lead fill packs solid (no centre hairline)
    legs = [
        # the hind legs: up to the sun, feet flat on its rim
        ([L["hind"], (16.9, 19.9), on_sun(lim, 108)], [W, W, 0.32], (1, 1, [0.3, 0.6], 0.42)),
        ([R["hind"], (27.4, 15.2), on_sun(lim, 38)], [W, W, 0.32], (1, -1, [0.3, 0.6], 0.42)),
        # on the steps
        ([L["mid"], (17.9, 22.3), (17.0, tread_y(17.0) - 0.15)], [W, W, 0.28], (1, -1, [0.35, 0.7], 0.4)),
        ([L["front"], (21.3, 25.5), (20.8, tread_y(20.8) - 0.15)], [W, W, 0.3], (1, -1, [0.3, 0.65], 0.45)),
        # his far side: the middle leg lifted mid-stride, the foreleg tucked in by his head
        ([R["mid"], (29.3, 19.4), (30.0, 21.6)], [W, W, 0.28], (1, 1, [0.35, 0.7], 0.4)),
        ([R["front"], (29.1, 23.6), (28.75, 25.3)], [W, W, 0.3], (1, 1, [0.45], 0.4)),
    ]
    parts = [B.body]
    for pts, ws, (seg, side, fs, size) in legs:
        parts.append(jointed(pts, ws))
        parts += spines(pts[seg], pts[seg + 1], side, fs, size)
    parts += [rim_foot(lim, 108, 94), rim_foot(lim, 38, 52)]

    # ------------------------------------------------------------------ the great stepped dial
    block = block_outline(X_L, X_R)
    away = np.degrees(np.arctan2(*(HUB - hc)[::-1]))       # the gnomon's shadow points away from the sun
    ray = lambda a_: LineString([HUB, HUB + 30 * np.array([np.cos(np.radians(a_)), np.sin(np.radians(a_))])])
    # hour lines fanning down from the gnomon's foot (none shallower than the stairs, so none runs
    # along a step)
    hours = [ray(a_) for a_ in np.arange(50, 151, 20) if abs(a_ - away) > 8]
    # the shadow: a slim black hand, three leads side by side so it etches solid
    shadow = [ray(away + da) for da in (-2.4, 0.0, 2.4)]
    parts.append(block)
    leads = B.leads() + shadow + hours

    def role_of(pt, pane):
        if block.buffer(0.02).contains(pt) and not B.body.contains(pt):
            v = np.array([pt.x, pt.y]) - HUB
            on_dial = np.degrees(np.arctan2(v[1], v[0])) > 49 and np.hypot(*v) < 7.5
            return "dial" if on_dial else "stone"
        if B.head.buffer(0.02).contains(pt) and not B.pronotum.contains(pt):
            return "dark"
        return "glossy"

    # ------------------------------------------------------------------ the scene (mm)
    def scenery(ctx, fr):
        check_pin(ctx, "khepri-scarab-sundial")
        T = ctx.T
        big = 60
        hcm = np.asarray(fr["hole_c"])
        regs = []
        # sky: blue, a ring of glory round the sun, two puffy clouds on the right
        regs.append({"poly": Point(*hcm).buffer(40, 128), "role": "sky_b"})
        regs.append({"poly": Point(*hcm).buffer(12.2, 128), "role": "glow"})
        for puffs in [[(26.6, 12.9, 0.85), (27.9, 12.3, 1.15), (29.4, 12.6, 1.0), (30.7, 13.1, 0.8)],
                      [(29.1, 16.9, 0.62), (30.1, 16.4, 0.9), (31.05, 16.85, 0.6)]]:
            cloud = unary_union([Point(x, y).buffer(r, 48) for x, y, r in puffs]).buffer(0.2).buffer(-0.2)
            regs.append({"poly": cloud, "role": "cloud"})

        # the palace of Hezekiah at the top of the steps, in the left shoulder: the keep (cut by the
        # ring; the ring of glory passes behind its middle merlon) and the gate tower over the door
        wall = Polygon([(-2, Y_G), (-2, 15.6), (X_TOP + 0.6, 15.6), (X_TOP + 0.6, Y_G)])
        tower = Polygon([(-2, 16), (-2, 11.6), (7.7, 11.6), (7.7, 16)])
        palace = unary_union([wall, tower] + merlons(3.3, 7.7, 11.6, 1.1, 0.55)
                             + merlons(8.7, X_TOP + 0.6, 15.6, 0.9, 0.5)).buffer(0)
        keep = palace.intersection(Polygon([(-5, 0), (7.7, 0), (7.7, 40), (-5, 40)]))
        upper = Polygon([(-5, 0), (40, 0), (40, 20.2), (-5, 20.2)])       # a string course across the keep
        regs.append({"poly": T(keep.intersection(upper)), "role": "palace"})
        regs.append({"poly": T(keep.difference(upper)), "role": "palace"})
        regs.append({"poly": T(palace.difference(keep)), "role": "palace"})
        door_c = (X_L + 0.75, Y_TOP - 1.7)
        door = unary_union([Polygon([(door_c[0] - 0.75, Y_TOP + 0.2), (door_c[0] - 0.75, door_c[1]),
                                     (door_c[0] + 0.75, door_c[1]), (door_c[0] + 0.75, Y_TOP + 0.2)]),
                            Point(*door_c).buffer(0.75, 24)])
        regs.append({"poly": T(door), "role": "dark"})
        for x, y in [(5.7, 13.3), (4.4, 17.6), (5.9, 22.8)]:            # arrow slits: small, they etch solid
            slit = unary_union([Polygon([(x - 0.13, y + 0.75), (x - 0.13, y), (x + 0.13, y), (x + 0.13, y + 0.75)]),
                                Point(x, y).buffer(0.13, 12)])
            regs.append({"poly": T(slit), "role": "dark", "lead_mm": 0.56})

        # the court floor (it runs on past the foot of the stairs, so no pocket is left by the ring)
        y_low = Y_TOP + N_STEPS * RISE
        regs.append({"poly": T(Polygon([(-5, Y_G), (X_R - 0.05, Y_G), (X_R - 0.05, y_low), (45, y_low),
                                        (45, big), (-5, big)])), "role": "floor"})
        return regs

    # ------------------------------------------------------------------ painted textures (mm)
    def ashlar(pane, ctx):
        """Dressed stone: courses of blocks with broken joints."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.55, y1, 0.75)):
            out.append(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
            x = x0 + (0.7 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x, y + 0.75)]).intersection(reg))
                x += 1.4
        return out

    def t_floor(pane, ctx):
        """The court floor: big flagstones, their joints opening toward us from the palace door."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = [LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg) for y in np.arange(y0 + 1.0, y1, 1.1)]
        vx = ctx.Tp([(13.0, 22.0)])[0][0]
        for x in np.arange(x0 - 8, x1 + 8, 1.9):
            out.append(LineString([(x, y0), (x + (x - vx) * 0.3, y1)]).intersection(reg))
        return out

    return Subject(
        name="khepri-scarab-sundial",
        parts=parts,
        leads=leads,
        role_of=role_of,
        halo=(tuple(B.head_c), 4.6),
        eyes=[(tuple(HUB), 0.5)],    # the gnomon's foot
        scenery=scenery,
        sky_rays=0,                  # the scene brings its own sky
        textures={"glossy": lambda p, c: B.glossy(c, p), "palace": ashlar, "stone": ashlar,
                  "floor": t_floor, "dial": lambda p, c: [], "cloud": lambda p, c: []},
        # "dial" and "cloud" are clear glass
    )
