"""Gregory the Goat - the scapegoat (Leviticus 16). Front of gregory-goat-judgement.

Chosen as the scapegoat in the Year of the Great Drought, Gregory walked out into the wilderness
carrying the sins of all Israel, which he described as surprisingly light.

Gregory (the same goat as the reverse, from _gregory_goat_common.py, facing right) trots cheerfully
out into the wilderness: head up, knee lifted, tail up, smiling, a scarlet cord wound round his horn
and its end streaming out behind him in the wind. Behind him on the left the camp of Israel sits
small on the horizon (tents and the tabernacle), the smoke of the tabernacle billowing up from it;
ahead of him on the right the bare desert hills, faceted, lit on the side toward the sun. The hole
is the noonday sun: its light fans out over the sky in narrow streaked wedges between wide blue
ones (the reverse has rings of glory instead). Below a level horizon, a far plain and near sand.

Design units are about mm on the medallion (the builder lands at ~0.99 mm/unit). The goat is built
facing right in the shared frame (ground at y = 0) and placed by PLACE; the scenery is drawn in mm.
Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gregory_goat_common import (BROW, EYE_R, curve, goat, goat_eye, goat_textures, hatch, horn_band,  # noqa: E402
                                  lighten, place, ribbon, seal_slivers, solid, tidy)

from medallion_lib import Subject, catmull  # noqa: E402

POSE = dict(
    head=((21.5, -12.8), -38.0, 1.0),
    far_horn=False,
    horn_len=1.0,
    horn_rot=40.0,
    horn_ridges=1.25,
    horn_ridge_stop=4.4,        # (the cord's knot is wound round the horn beyond this)
    throat=[(21.6, -9.9), (22.1, -8.7)],
    torso=[(21.9, -7.4), (21.1, -6.1), (19.3, -5.6), (16.5, -5.45), (13.8, -5.7), (12.2, -6.3), (10.8, -7.4),
           (10.2, -9.0), (10.4, -10.3), (11.3, -10.9), (13.0, -11.0), (15.4, -10.75), (17.4, -10.75), (18.9, -11.2)],
    neck=[(19.9, -12.2), (20.7, -13.1)],
    fringe=[(10.35, -8.4, 1.5, 128, 1.2)],     # a shaggy breech at the back of the thigh
    legs={
        "fore_near": {"joints": [(20.3, -6.8), (21.3, -5.1), (22.3, -4.2), (22.05, -3.0), (21.65, -2.2)],
                      "widths": [2.0, 1.4, 1.3, 1.0, 0.97], "hoof": "auto"},
        "fore_far": {"joints": [(18.8, -6.8), (18.6, -4.2), (18.5, -2.6), (18.55, -1.1), (18.6, -0.6)],
                     "widths": [1.9, 1.25, 1.2, 0.96, 0.95], "hoof": (18.65, 0.0, 0)},
        "hind_near": {"joints": [(12.9, -7.9), (12.3, -5.6), (10.7, -3.1), (11.05, -1.3), (11.2, -0.6)],
                      "widths": [2.6, 1.8, 1.12, 0.96, 0.95], "hoof": (11.3, 0.0, 0)},
        "hind_far": {"joints": [(14.9, -7.4), (14.7, -5.2), (13.9, -3.4), (14.6, -2.1), (14.95, -1.7)],
                     "widths": [2.3, 1.5, 1.15, 0.97, 0.95], "hoof": "auto"},
    },
    tail=[(11.65, -10.6), (11.4, -11.5), (11.0, -12.35), (10.5, -12.6), (10.2, -12.15), (10.25, -11.25), (10.45, -10.5)],
    beard=(23.9, -7.1),
    ear=None,                 # (left off: it would clutter the head under the horn and the cord)
    shoulder_line=curve([(19.5, -12.6), (19.2, -10.0), (19.6, -7.7), (20.6, -6.0), (21.0, -5.0)], n=12),
    thigh_line=curve([(13.8, -11.0), (14.1, -9.0), (13.6, -6.9), (12.6, -5.6)], n=12),
)

GROUND = 30.5
PLACE = dict(k=1.0, off=(0.0, GROUND))          # facing right (the reverse faces left)
# the scarlet cord (in the goat's own facing-right frame): knotted round the horn near its tip (BAND: from .. to,
# along the horn's axis from its root), its loose end streaming back over his back in the wind, with one twist
BAND = (5.05, 5.95)
TAILS = [([(18.45, -15.15), (17.4, -14.75), (16.2, -14.85), (15.0, -14.55), (13.8, -14.35), (12.5, -14.6)], 1.2, 1.05)]

SUN_PHASE = 3.0               # where the sun's wedges start (deg)
# the hills ahead: profiles of straight facets [(x, height above the horizon)], and (x, height) where the ridge
# line between the shaded and the lit face starts
HILLS = [([(21.8, 0.0), (23.6, 1.7), (25.6, 3.6), (27.6, 5.0), (29.3, 5.5), (30.9, 4.9), (32.6, 3.6), (34.8, 1.6)],
          (29.3, 5.5)),
         ([(20.6, 0.0), (22.2, 1.2), (23.8, 1.9), (25.4, 1.6), (26.8, 0.0)], (23.8, 1.9))]
FAR_BAND = 2.2                # depth of the far plain below the horizon (mm)
TENTS = [(11.4, 1.9, 1.5), (9.4, 2.2, 1.9), (5.7, 2.0, 1.6)]                           # (x, width, height) mm
TABERNACLE = (7.5, 2.0, 1.2)                                                          # (x, width, wall height)
SMOKE = [(7.5, 24.2), (7.2, 21.4), (7.7, 18.2), (7.1, 15.8), (7.5, 13.4), (6.7, 11.0)]   # its path up, mm


def tent(x, y, w, h):
    """A peaked tent on the horizon: canvas sagging between the pole and the pegs, the pole tip showing."""
    pts = [(x - w / 2, y)] + [(x - w / 2 + (w / 2) * t, y - h * (t ** 1.45)) for t in np.linspace(0.15, 0.95, 5)] + \
          [(x, y - h - 0.25)] + [(x + (w / 2) * (1 - t), y - h * (t ** 1.45)) for t in np.linspace(0.95, 0.15, 5)] + \
          [(x + w / 2, y)]
    return Polygon(pts).buffer(0)


def smoke_column():
    """The tabernacle's smoke: billows growing as they rise and drift (mm)."""
    path = LineString(catmull(SMOKE, n=12))
    L = path.length
    puffs = []
    for i, t in enumerate(np.linspace(0.0, 1.0, 10)):
        p = path.interpolate(t * L)
        r = 0.6 + 1.0 * t ** 0.8
        side = (-1) ** i * 0.25 * t
        puffs.append(Point(p.x + side, p.y).buffer(r, 32))
    return unary_union(puffs).buffer(0.15).buffer(-0.15)


def build(style):
    G0 = goat(POSE)
    band0 = horn_band(G0["horn_near"], G0["horn_axis"], *BAND)
    tails0, cuts0 = [], []
    for pts, w0, w1 in TAILS:
        g, cuts = ribbon(pts, w0, w1, fork=-0.7, twists=1, pinch=0.5)
        tails0.append(g.difference(G0["horn_near"]).difference(unary_union(tails0).buffer(0.0)) if tails0 else
                      g.difference(G0["horn_near"]))
        cuts0 += cuts
    G = place(G0, **PLACE)
    f = G["f"]
    band = f(band0)
    tails = [f(t) for t in tails0]
    cord = unary_union([band] + tails)
    # the knot where the cord is wound round the horn's tip: too small for glass, so it is all lead (dark)
    knot = [band.intersection(LineString([(band.bounds[0] - 1, y), (band.bounds[2] + 1, y)]))
            for y in np.arange(band.bounds[1], band.bounds[3], 0.16)]
    parts = list(G["parts"]) + tails
    sil = unary_union(parts).buffer(0.02, 16).buffer(-0.02, 16)        # (closed as lighten() closes it)
    front = unary_union(tails)
    leads = [l.difference(front.buffer(-0.02)) for l in G["leads"]]
    cuts = [f(c) for c in cuts0]
    leads += [band.boundary] + [t.boundary for t in tails] + cuts + knot      # (the cuts: where it twists over)
    leads = [l.difference(sil.boundary.buffer(0.03)) for l in leads]
    leads += seal_slivers(sil, leads)

    def role_of(pt, pane):
        if cord.buffer(0.02).contains(pt):
            return "red"
        return G["role"](pt)

    # ---------------- the wilderness at noon (mm on the medallion) ----------------
    def scenery(ctx, fr):
        hc = np.asarray(fr["hole_c"])
        y_belly = ctx.Tp([(0.0, GROUND - 5.45)])[0][1]
        HY = y_belly - 0.55                                  # a level horizon just above his belly
        big = 60
        regs = []
        # the noon sun is the hole: its light fans out in narrow bright wedges between wide wedges of blue sky
        n = 16
        for i in range(n):
            a0 = np.radians(SUN_PHASE + 360.0 * i / n)
            a1 = np.radians(SUN_PHASE + 360.0 * (i + 1) / n)
            regs.append({"poly": Polygon([tuple(hc), tuple(hc + 60 * np.array([np.cos(a0), np.sin(a0)])),
                                          tuple(hc + 60 * np.array([np.cos(a1), np.sin(a1)]))]),
                         "role": "sunlight" if i % 2 == 0 else "sky"})
        # ahead of him (left): the bare, rounded hills of the wilderness, faceted, lit on the side toward the sun
        for prof, ridge in HILLS:
            pts = [(x, HY - h) for x, h in prof]
            hill = Polygon([(pts[0][0], HY + 1)] + pts + [(pts[-1][0], HY + 1)]).buffer(0)
            rx, rh = ridge                                     # the ridge line: from the top down to the foot
            shade = Polygon([(40, HY - 20), (rx, HY - 20), (rx, HY - rh), (rx - 1.6, HY + 1), (40, HY + 1)]).buffer(0)
            regs.append({"poly": hill.difference(shade), "role": "rock_lit"})
            regs.append({"poly": hill.intersection(shade), "role": "rock_shade"})
        # behind him (right): the smoke of the tabernacle, billowing up from the camp into the sky
        smoke = smoke_column()
        regs.append({"poly": smoke, "role": "smoke"})
        # the desert floor: a far plain and the near sand, level
        regs.append({"poly": Polygon([(-5, HY), (40, HY), (40, big), (-5, big)]), "role": "sand_far"})
        regs.append({"poly": Polygon([(-5, HY + FAR_BAND), (40, HY + FAR_BAND), (40, big), (-5, big)]),
                     "role": "sand_near"})
        # the camp of Israel on the horizon: tents, and the tabernacle with its dark roof of skins
        for (x, w, h) in TENTS:
            regs.append({"poly": tent(x, HY + 0.05, w, h), "role": "tent"})
        tx, tw, th = TABERNACLE
        regs.append({"poly": Polygon([(tx - tw / 2, HY + 0.05), (tx - tw / 2, HY - th), (tx + tw / 2, HY - th),
                                      (tx + tw / 2, HY + 0.05)]), "role": "tabernacle"})
        regs.append({"poly": Polygon([(tx - tw / 2 - 0.25, HY - th + 0.02), (tx - tw / 2 + 0.35, HY - th - 0.85),
                                      (tx + tw / 2 - 0.35, HY - th - 0.85), (tx + tw / 2 + 0.25, HY - th + 0.02)]),
                     "role": "roof"})
        return tidy(regs, fr["avail"], hard=("tent", "tabernacle", "roof", "door"))

    def streaks(pane, ctx, center, count=170, inset=0.12):
        reg = pane.buffer(-inset)
        c = np.asarray(center)
        return [LineString([c, c + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, count, endpoint=False)]

    srng = np.random.default_rng(5)

    def stipple(pane, pitch, r, inset=0.2):
        reg = pane.buffer(-inset)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0, y1, pitch * 0.87)):
            for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
                q = Point(x + srng.uniform(-0.3, 0.3) * pitch, y + srng.uniform(-0.3, 0.3) * pitch)
                if reg.contains(q):
                    out.append(q.buffer(r, 6).exterior)
        return out

    def rock_lit(pane, ctx):
        """Sunlit rock: a few broken strata."""
        reg = pane.buffer(-0.18)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = reg.bounds
        rng = np.random.default_rng(int(abs(x0 * 13 + y0 * 7)) % 997)
        out = []
        for y in np.arange(y0 + 0.5, y1, 0.8):
            x = x0 - rng.uniform(0, 1.0)
            while x < x1:
                L = rng.uniform(0.7, 1.4)
                out.append(LineString([(x, y), (x + L, y + 0.1 * L)]).intersection(reg))
                x += L + rng.uniform(0.5, 1.1)
        return out

    def smoke_tex(pane, ctx):
        """Smoke: soft wavy lines drifting up the column."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = reg.bounds if not reg.is_empty else (0, 0, 0, 0)
        out = []
        for y in np.arange(y0 + 0.4, y1, 0.75):
            xs = np.linspace(x0 - 1, x1 + 1, 30)
            out.append(LineString([(x, y + 0.12 * np.sin(x * 4.0)) for x in xs]).intersection(reg))
        return out

    def tent_tex(pane, ctx):
        """A dark doorway in the middle of the tent."""
        x0, y0, x1, y1 = pane.bounds
        cx = (x0 + x1) / 2
        door = Polygon([(cx - 0.28, y1), (cx, y1 - (y1 - y0) * 0.5), (cx + 0.28, y1)]).intersection(pane.buffer(-0.12))
        return solid(door) if not door.is_empty else []

    tex = goat_textures(G, facing=1)
    tex.update({
        "sunlight": lambda pane, ctx: streaks(pane, ctx, ctx.hole_c),
        "sky": lambda pane, ctx: hatch(pane.buffer(-0.1), 0.45, 0),
        "rock_lit": rock_lit,
        "rock_shade": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.34, 45),
        "smoke": smoke_tex,
        "sand_far": lambda pane, ctx: stipple(pane, 0.55, 0.06),
        "sand_near": lambda pane, ctx: stipple(pane, 0.75, 0.09),
        "tent": tent_tex,
        "tabernacle": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.3, 90),
        "roof": lambda pane, ctx: hatch(pane.buffer(-0.06), 0.3, 45) + hatch(pane.buffer(-0.06), 0.3, -45),
    })

    details = G["details"] + goat_eye(G["eye_c"], EYE_R, look=0.35, facing=1) + \
        [curve([G["Hp"](*p) for p in BROW], n=6)]

    return lighten(Subject(
        name="gregory-goat",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=G["eyes"],
        halo=(G["Hp"](0.7, 1.2), 3.0),
        textures=tex,
        scenery=scenery,
        sky_rays=0,
    ))
