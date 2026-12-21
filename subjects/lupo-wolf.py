"""Frater Lupo the Wolf - the pact of Gubbio (1220). Front of the pair (reverse: lupo-wolf-sheepskin).

Lupo terrorised the hill town of Gubbio until a small barefoot friar walked out of the gate and
offered him a deal: three meals a day, paid for by the town, for good behaviour. Lupo put his paw
in the friar's hand.

Lupo (the shared figure in _lupo_wolf_common.py) stands in profile facing right, haloed and
solemn, dark saddle on his back, and lifts his near forepaw onto a human hand that reaches in from
the right edge, palm up, thumb raised, out of the brown sleeve of a Franciscan habit. Below the
sleeve the ankle-length habit falls to the hem, and the friar's bare foot stands on the same road,
toes toward the wolf: the friar himself is just outside the window. Up on its hill in the left
shoulder sits the walled town of Gubbio: the gate tower with its gate open and the spired tower of
the town hall beside it. Wedges of light fan from the hole; a level road runs underfoot.

The foot is also what stops the builder enlarging the group until the hand touches the rim:
it leaves room at the right edge for a real sleeve.

Design units are about mm on the medallion (the builder lands at ~1.08 mm/unit). Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _lupo_wolf_common import hatch, smooth, strokes, tidy, unit, wolf, wolf_textures  # noqa: E402

from medallion_lib import Subject, catmull, curve  # noqa: E402

POSE = dict(
    head=((23.6, 16.6), -2.0),
    legs={
        # the near forepaw is lifted: upper arm down to the elbow, forearm reaching forward onto the hand
        "fore_near": {"joints": [(20.6, 20.6), (20.5, 23.85), (22.0, 23.65), (23.5, 23.45)],
                      "widths": [2.6, 1.55, 1.2, 1.1], "paw": (23.15, 24.0, 2.25, -4)},
        "fore_far": {"outline": [(19.4, 20.4), (21.4, 20.6), (21.25, 23.4), (21.0, 25.4), (20.85, 27.2),
                                 (20.95, 28.4), (21.0, 29.3), (19.95, 29.3), (19.85, 28.4), (19.75, 26.8),
                                 (19.6, 25.0), (19.25, 23.4)], "paw": (19.85, 29.6, 1.6, 0)},
        "hind_near": {"outline": [(10.6, 19.6), (12.8, 20.0), (13.6, 22.3), (13.1, 23.9), (12.1, 25.3),
                                  (11.6, 26.6), (11.65, 28.3), (11.7, 29.3), (10.6, 29.3), (10.5, 28.3),
                                  (10.25, 26.6), (9.75, 25.1), (9.2, 23.6), (8.95, 22.0), (9.2, 20.4)],
                      "paw": (10.55, 29.6, 1.6, 0)},
        "hind_far": {"outline": [(12.4, 19.8), (14.6, 20.3), (15.4, 22.5), (15.0, 24.0), (14.3, 25.3),
                                 (14.0, 26.6), (14.1, 28.3), (14.15, 29.25), (13.05, 29.25), (12.95, 28.3),
                                 (12.7, 26.6), (12.2, 25.1), (11.6, 23.6)], "paw": (13.0, 29.55, 1.6, 0)},
    },
    # the bushy tail hangs behind the near thigh; its dark tip rests against the hock
    tail=[(10.0, 18.2), (8.7, 18.5), (7.5, 19.6), (6.8, 21.3), (6.65, 23.2), (7.1, 24.9), (8.0, 26.1),
          (9.1, 26.85), (10.1, 26.75), (10.0, 24.6), (10.2, 22.4), (10.6, 20.4)],
    tail_tip=[(6.0, 24.2), (7.4, 24.55), (9.2, 24.2), (10.3, 24.0)],
    tail_tip_close=[(10.6, 30.0), (6.0, 30.0)],
    saddle_line=curve([(20.6, 19.7), (17.6, 20.2), (15.0, 20.0), (12.5, 19.4), (10.3, 19.2), (8.3, 20.1)], n=16),
    shoulder_line=curve([(19.4, 16.6), (20.0, 18.9), (20.1, 20.9), (20.7, 23.5), (21.0, 24.6)], n=12),
    thigh_line=curve([(13.7, 19.4), (14.3, 20.6), (14.0, 21.6), (13.6, 22.4)], n=12),
    hock_line=curve([(9.6, 26.5), (10.8, 26.2), (12.2, 26.1)], n=6),
    belly_line=curve([(21.2, 21.7), (19.2, 22.05), (16.5, 21.4), (14.6, 20.95), (13.2, 21.0)], n=12),
)

HEM = 28.15          # the hem of the friar's habit, just above his ankle
Y_H = 22.2           # the plain's horizon (mm)


def build(style):
    W = wolf(POSE)
    paw = W["legs"]["fore_near"]

    # ---------------- the friar: hand, sleeve, habit and bare foot ----------------
    # palm up, reaching in from the right: the paw lies on the fingers, its toes against the raised
    # thumb. One pale glass piece; the thumbnail and fingers are painted.
    palm = smooth([(22.45, 24.45), (22.75, 24.05), (23.6, 23.9), (25.0, 23.95), (26.1, 23.85), (27.25, 23.55),
                   (27.3, 25.35), (26.0, 25.4), (24.4, 25.2), (23.1, 24.9), (22.55, 24.75)], n=8)
    thumb = smooth([(26.85, 23.7), (26.8, 22.9), (26.5, 22.3), (26.05, 21.95), (25.6, 22.05), (25.5, 22.5),
                    (25.75, 23.0), (25.8, 23.7)], n=8)
    hand = unary_union([palm, thumb]).buffer(0.15).buffer(-0.15)
    (wx0, wy0), (wx1, wy1) = (27.25, 23.55), (27.3, 25.35)            # the wrist: top and bottom
    hand_details = [curve([(25.65, 22.25), (25.9, 22.5), (26.3, 22.45)], n=6),            # thumbnail
                    curve([(22.75, 24.55), (23.7, 24.45), (24.7, 24.55)], n=6),           # fingers
                    curve([(23.1, 24.95), (23.9, 24.98), (24.6, 25.1)], n=6)]

    # the habit below the sleeve, falling to a softly rippled hem (scenery, design units)
    hem = [(24.35, HEM - 0.25), (25.3, HEM - 0.4), (26.4, HEM - 0.2), (27.5, HEM - 0.4), (28.6, HEM - 0.2),
           (29.8, HEM - 0.35), (40, HEM - 0.3)]
    habit = Polygon([(wx1 - 0.3, wy1 + 0.6), (24.6, HEM - 1.2)] + catmull(hem, n=6).tolist()
                    + [(40, wy1), (wx1, wy1)]).buffer(0)
    # the wide sleeve from the wrist out past the rim, with a turned-back cuff
    sleeve = Polygon([(wx0 - 0.1, wy0 + 0.1), (wx0 + 0.9, wy0 - 0.75), (wx0 + 3.0, wy0 - 1.7), (wx0 + 9, wy0 - 3.4),
                      (wx1 + 9, wy1 + 3.6), (wx1 + 2.6, wy1 + 1.6), (wx1 + 0.8, wy1 + 0.75), (wx1 - 0.1, wy1 - 0.1)])
    cuff = Polygon([(wx0 - 0.1, wy0 + 0.1), (wx0 + 0.9, wy0 - 0.75), (wx0 + 1.95, wy0 - 1.25),
                    (wx1 + 2.0, wy1 + 1.2), (wx1 + 0.8, wy1 + 0.75), (wx1 - 0.1, wy1 - 0.1)])
    # the bare foot under the hem, toes toward the wolf on the same ground line; cut by the hem so the
    # two share one lead
    foot = smooth([(22.1, 29.5), (22.4, 29.68), (24.0, 29.72), (25.25, 29.68), (25.7, 29.3), (25.7, 28.6),
                   (25.6, HEM - 0.05), (24.6, HEM - 0.05), (24.3, 28.45), (23.8, 28.7), (23.3, 28.8), (23.0, 28.75),
                   (22.65, 28.85), (22.3, 29.0), (22.1, 29.2)], n=6).difference(habit).buffer(0)
    foot_details = [curve([(22.75, 28.9), (22.65, 29.2), (22.75, 29.5)], n=4),          # toes
                    curve([(23.25, 28.82), (23.15, 29.1), (23.22, 29.35)], n=4)]

    parts = [W["sil"], hand, foot]
    leads = list(W["leads"]) + [hand.exterior.difference(paw.buffer(0.02))]

    def role_of(pt, pane):
        if paw.buffer(0.02).contains(pt) and not W["body"].buffer(-0.1).contains(pt):
            return "arm"
        if foot.buffer(0.02).contains(pt) or hand.buffer(0.02).contains(pt):
            return "skin_pale"
        return W["role"](pt)

    # ---------------- the scene (mm on the medallion) ----------------
    def scenery(ctx, fr):
        hc = np.array(fr["hole_c"])
        regs = []
        # sky: wedges of light from the hole, alternating glow rings and plain glass
        for i, a in enumerate(np.arange(5, 365, 24)):
            a0, a1 = np.radians(a - 12), np.radians(a + 12)
            regs.append({"poly": Polygon([tuple(hc), tuple(hc + 40 * np.array([np.cos(a0), np.sin(a0)])),
                                          tuple(hc + 40 * np.array([np.cos(a1), np.sin(a1)]))]),
                         "role": "sky_a" if i % 2 else "sky_b"})
        big = 60
        # the hill under the town, falling to the level plain
        hill = Polygon(catmull([(-5, 16.6), (3.0, 16.4), (8.0, 16.8), (11.5, 18.5), (14.5, 21.0), (17.0, Y_H),
                                (40, Y_H)], n=10).tolist() + [(40, big), (-5, big)])
        regs.append({"poly": hill, "role": "hill"})
        # Gubbio on its hill: the town wall, the gate tower with its gate open, and the spired tower of
        # the town hall rising beside it
        wall = Polygon([(-5, 16.6), (-5, 14.2), (9.4, 14.2), (9.4, 17.0)])
        gate_tower = Polygon([(4.4, 16.6), (4.4, 11.4), (7.9, 11.4), (7.9, 16.6)])
        merlons = [Polygon([(x, 11.45), (x, 10.7), (x + 0.7, 10.7), (x + 0.7, 11.45)]) for x in (4.4, 5.8)]
        tall = Polygon([(7.85, 14.3), (7.85, 7.5), (9.4, 7.5), (9.4, 14.3)])
        spire = Polygon([(7.65, 7.6), (8.62, 6.2), (9.6, 7.6)])
        regs.append({"poly": unary_union([wall, gate_tower] + merlons + [tall, spire]).buffer(0), "role": "stone"})
        gate = unary_union([Polygon([(5.4, 16.65), (5.4, 14.6), (6.8, 14.6), (6.8, 16.65)]),
                            Point(6.1, 14.6).buffer(0.7, 24)])
        regs.append({"poly": gate, "role": "gate"})
        # the road in front
        regs.append({"poly": Polygon([(-big, Y_H), (big, Y_H), (big, big), (-big, big)]), "role": "road"})
        # the friar's habit, sleeve and cuff (attached to the hand, so placed with it)
        regs.append({"poly": ctx.T(habit), "role": "habit"})
        regs.append({"poly": ctx.T(sleeve), "role": "habit"})
        regs.append({"poly": ctx.T(cuff), "role": "cuff"})
        return tidy(regs, fr["avail"], hard=("stone", "gate", "habit", "cuff"))

    # ---------------- textures (mm) ----------------
    def arm(pane, ctx):
        """The lifted foreleg: fur strokes along it, so it stands apart from the pale hand."""
        return strokes(pane.buffer(-0.14), unit([-1.0, 0.25]), 0.6, 0.5, 0.45, 13, curl=0.06, jitter=0.06)

    def habit_tex(pane, ctx):
        """The friar's brown habit: dark glass."""
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.34, 30) + hatch(reg, 0.34, -60)

    def cuff_tex(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.3, 60)

    def hill_tex(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.42, 45)

    def stone(pane, ctx):
        """Coursed stone, stretcher bond."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.5, y1, 0.55)):
            out.append(LineString([(x0 - 1, yy), (x1 + 1, yy)]).intersection(reg))
            for xx in np.arange(x0 - 1 + (0.6 if j % 2 else 0), x1 + 1, 1.2):
                out.append(LineString([(xx, yy), (xx, yy + 0.55)]).intersection(reg))
        return out

    def gate_tex(pane, ctx):
        """The open gate: dark."""
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.3, 45) + hatch(reg, 0.3, -45)

    def road(pane, ctx):
        """Dusty road: sparse staggered dashes."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.4, y1, 0.65)):
            xx = x0 + (0.9 if j % 2 else 0.0)
            while xx < x1:
                out.append(LineString([(xx, yy), (xx + 0.7, yy)]).intersection(reg))
                xx += 1.8
        return out

    tex = wolf_textures(+1, W["mask"])
    tex.update({"arm": arm, "skin_pale": lambda pane, ctx: [], "habit": habit_tex, "cuff": cuff_tex,
                "hill": hill_tex, "stone": stone, "gate": gate_tex, "road": road})
    return Subject(
        name="lupo-wolf",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=W["details"] + hand_details + foot_details,
        eyes=W["eyes"],
        halo=(W["H"](1.6, 1.6), 4.0),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
