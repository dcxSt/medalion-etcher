"""Prudence the Pig - the Gadarene swine (Mark 5:13). Front; reverse: prudence-pig-anthony.

"And forthwith Jesus gave them leave. And the unclean spirits went out, and entered into the swine: and
the herd ran violently down a steep place into the sea, (they were about two thousand;) and were choked
in the sea." Of the two thousand, Prudence was the only one who looked before she leapt.

On the grassy clifftop above the Sea of Galilee, Prudence (the shared figure, _prudence_pig_common.py,
here facing left, haloed) stands braced at the very edge, front trotters planted and leaning back, her head
lowered over the drop to watch, a mouthful of grass still hanging from her mouth, unimpressed. The rest of
the herd goes over in one arc down the left of the coin, three piglets clearly apart: one sailing out over
the lake legs outstretched, one tumbling head-down, one diving snout first into a splash, the rings
spreading round it. Below her the cliff drops to the water in faceted rock, a lit face and a shaded one
split by ridges that run to the base. The hole is the noonday sun over the lake; its light fans out over
the sky in wedges, alternately streaked and plain, down to a level horizon.

Design units are mm on the medallion (the builder lands at ~1 mm/unit: Prudence's tail and ham and the
piglets touch the ring, her ear nearly touches the collar). The scenery is drawn in the same units and
mapped with ctx.T. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _prudence_pig_common import (EYE_R, flat, hatch, lighten, pig, pig_eye, pig_textures, piglet,  # noqa: E402
                                  place, seal_slivers, tidy, wedge)

from medallion_lib import Subject  # noqa: E402


def curl(root, entry, centre, r, start_deg, sweep_deg, n=28):
    """A curly tail's centreline: from root to entry, then round a circle (y down, + sweep = clockwise)."""
    th = np.radians(start_deg + np.linspace(0, sweep_deg, n))
    return [root, entry] + [(centre[0] + r * np.cos(t), centre[1] + r * np.sin(t)) for t in th]


POSE = dict(
    tilt=-19.0, lean=3.0, hind_pivot=(3.0, 0.0),
    legs={
        "fore_near": {"joints": [(10.0, -3.5), (10.95, -1.9), (11.95, -0.5)], "widths": [2.3, 1.45, 1.05],
                      "hoof": (12.15, 0.0, -12)},
        "fore_far": {"joints": [(8.6, -3.1), (9.0, -1.7), (9.5, -0.5)], "widths": [2.0, 1.3, 1.0],
                     "hoof": (9.65, 0.0, -8)},
        "hind_near": {"joints": [(2.4, -4.6), (2.5, -2.2), (2.6, -0.5)], "widths": [3.0, 1.55, 1.05],
                      "hoof": (2.7, 0.0, 0)},
        "hind_far": {"joints": [(4.2, -3.0), (4.05, -1.7), (3.95, -0.5)], "widths": [2.0, 1.3, 1.0],
                     "hoof": (4.0, 0.0, 0)},
    },
    tail=curl((1.0, -7.9), (0.35, -8.65), (0.15, -9.5), 0.82, 80, 255),
    shoulder_line=[(8.2, -10.4), (8.0, -8.2), (8.2, -5.6), (8.9, -3.5), (9.5, -2.0)],
    ham_line=[(3.0, -10.2), (3.55, -7.8), (3.95, -5.3), (3.75, -3.3), (3.3, -1.6)],
    # a mouthful of grass hanging from the corner of her mouth (head frame)
    tuft=[[(14.25, -4.95), (15.3, -4.25), (16.35, -3.95), (17.2, -4.05)],
          [(14.15, -4.95), (15.0, -3.85), (15.75, -3.2), (16.3, -2.95)],
          [(14.05, -4.95), (14.6, -3.75), (14.95, -2.9), (15.0, -2.3)]],
)
G = 26.85                      # the clifftop under her trotters (mm)
MX = 15.35                     # she is mirrored about x = MX (facing left): her ham lands at x ~ 30.7
EDGE_X = 18.1                  # the cliff edge, just ahead of her front trotters
HY = 19.1                      # the horizon over the lake
SUN_PHASE = 4.0
# the herd going over, all facing left: (centre, heading deg (+ = nose down), scale, legs)
PIGLETS = [((7.9, 15.3), -6, 0.92, "leap"),          # sailing out over the lake
           ((6.9, 21.6), 50, 0.88, "leap"),          # coming down
           ((11.85, 26.1), 76, 0.92, "dive")]        # nose first into the water
RINGS = (3.4, 2.05)            # the splash rings spreading round where it goes in (half-widths, mm)
SPLASH_DROP = 0.3             # the splash centre, below the diver's snout (mm)
# the cliff below the edge: its profile against the water (jagged, straight facets), and the ridges that
# split the rock below the turf into lit and shaded faces
CLIFF = [(EDGE_X, G), (17.3, G + 0.8), (17.55, G + 1.9), (16.6, G + 2.8), (16.85, G + 4.0), (15.8, G + 5.3),
         (15.5, G + 9)]
RIDGES = [[(EDGE_X + 0.3, G + 0.35), (18.35, G + 1.9), (19.2, G + 3.2), (19.0, G + 9)],
          [(23.5, G + 0.45), (23.9, G + 2.2), (23.4, G + 3.6), (24.1, G + 9)]]


def build(style):
    P = place(pig(POSE), k=1.0, off=(0.0, G), mirror_x=MX)
    herd = [piglet(c, a, s, lg, mirror=True) for c, a, s, lg in PIGLETS]
    # the diving piglet: the splash is just under its snout, which is about to go in
    nose = herd[2]["Tp"]((3.55, -0.1))
    splash_c = (nose[0] + 0.1, nose[1] + SPLASH_DROP)

    parts = list(P["parts"]) + [h["sil"] for h in herd]
    sil = unary_union(parts).buffer(0.02, 16).buffer(-0.02, 16)
    leads = list(P["leads"])
    for h in herd:
        leads += [l for l in h["leads"] if not l.is_empty]
    leads = [l.difference(sil.boundary.buffer(0.03)) for l in leads]
    leads += seal_slivers(sil, leads)
    herd_sils = [h["sil"] for h in herd]
    herd_ears = unary_union([h["ear"] for h in herd])
    herd_discs = unary_union([h["disc"] for h in herd])
    tuft = P["straw"]

    def role_of(pt, pane):
        if tuft.buffer(0.03).contains(pt) and not P["body"].contains(pt):
            return "tuft"
        if any(s.buffer(0.05).contains(pt) for s in herd_sils):
            if herd_ears.buffer(0.02).contains(pt):
                return "pg_ear"
            if herd_discs.buffer(0.02).contains(pt):
                return "pg_disc"
            return "piglet"
        return P["role"](pt)

    # ---------------- the lake below the cliff (mm on the medallion) ----------------
    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.asarray(fr["hole_c"])
        regs = []
        n = 16
        for i in range(n):
            a0, a1 = SUN_PHASE + 360.0 * i / n, SUN_PHASE + 360.0 * (i + 1) / n
            regs.append({"poly": wedge(hc, a0, a1), "role": "sunlight" if i % 2 == 0 else "sky"})
        big = 60
        regs.append({"poly": T(box(-big, HY, big, big)), "role": "lake"})
        # rings spreading round the splash
        cx, cy = splash_c
        for j, r in enumerate(RINGS):
            e = affinity.scale(Point(cx, cy).buffer(1.0, 64), r, r * 0.34, origin=(cx, cy))
            regs.append({"poly": T(e), "role": "ripple" if j % 2 else "lake"})
        # the land: the grassy clifftop, and the rock below it, faceted, split by ridges that run to the base
        top_far = G - 2.4
        land = Polygon([(EDGE_X + 0.9, top_far), (big, top_far), (big, big)] + [CLIFF[-1]] + CLIFF[::-1][1:])
        turf = Polygon([(EDGE_X + 0.9, top_far), (big, top_far), (big, G + 0.55), (23.5, G + 0.45),
                        (EDGE_X + 0.3, G + 0.35), (EDGE_X - 0.05, G)]).buffer(0)
        faces = []
        bounds = [[(-big, G - 1)] + [(-big, big)]] + RIDGES + [[(big, G - 1), (big, big)]]
        for i in range(len(bounds) - 1):
            L, R = bounds[i], bounds[i + 1]
            poly = Polygon(L + R[::-1]).buffer(0)
            faces.append(poly)
        regs.append({"poly": T(land.difference(turf)), "role": "rock_lit"})
        for i, f in enumerate(faces):
            if i % 2 == 1:
                regs.append({"poly": T(land.difference(turf).intersection(f)), "role": "rock_shade"})
        regs.append({"poly": T(turf), "role": "grass"})
        return tidy(regs, fr["avail"], hard=("spray",), grow=0.02)

    def streaks(pane, ctx, center, count=170, inset=0.12):
        reg = pane.buffer(-inset)
        c = np.asarray(center)
        return [LineString([c, c + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, count, endpoint=False)]

    def lake(pane, ctx):
        """The water: staggered level dashes."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.25, y1, 0.42)):
            x = x0 - (0.7 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 1.1, y)]).intersection(reg))
                x += 1.5
        return [l for l in out if l.length > 0.2]

    def fissures(pane, ctx):
        """Sunlit rock: clear glass with a few steep cracks running down the face (never level, unlike the water)."""
        reg = pane.buffer(-0.2)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = reg.bounds
        rng = np.random.default_rng(int(abs(x0 * 13 + y0 * 7)) % 997)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 1.5)):
            for x in np.arange(x0 + (0.75 if j % 2 else 0.0) + rng.uniform(0, 0.4), x1, 1.5):
                L = rng.uniform(0.7, 1.1)
                lean = rng.uniform(-0.25, 0.25)
                seg = LineString([(x, y), (x + lean * 0.5, y + L * 0.5), (x + lean, y + L)])
                out += flat(seg.intersection(reg))
        return [l for l in out if l.length > 0.3]

    def grass(pane, ctx):
        """Turf: clear glass with short upright tufts of grass."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = reg.bounds if not reg.is_empty else (0, 0, 0, 0)
        rng = np.random.default_rng(9)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.5, y1, 0.7)):
            for x in np.arange(x0 + (0.45 if j % 2 else 0.0), x1, 0.9):
                p = np.array([x, y]) + rng.uniform(-0.12, 0.12, 2)
                for dx in (-0.14, 0.0, 0.14):
                    seg = LineString([tuple(p + [dx * 0.4, 0]), tuple(p + [dx, -0.38])])
                    if reg.contains(seg):
                        out.append(seg)
        return out

    tex = pig_textures(P)
    tex.update({
        "sunlight": lambda pane, ctx: streaks(pane, ctx, ctx.hole_c),
        "sky": lambda pane, ctx: hatch(pane.buffer(-0.1), 0.45, 0),
        "lake": lake,
        "ripple": lambda pane, ctx: [],
        "spray": lambda pane, ctx: [],
        "rock_shade": lambda pane, ctx: hatch(pane.buffer(-0.1), 0.34, 45),
        "rock_lit": fissures,
        "grass": grass,
        "tuft": lambda pane, ctx: [],
        "piglet": lambda pane, ctx: [],
    })

    details = P["details"] + pig_eye(P["eye_c"], EYE_R, tilt=P["tilt"], facing=-1)
    eyes = [(tuple(nc), 0.15) for nc in P["nostrils"]]
    eyes += [h["eye"] for h in herd]
    for h in herd:
        eyes += [(tuple(nc), 0.085) for nc in h["nostrils"]]

    return lighten(Subject(
        name="prudence-pig",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=eyes,
        halo=(tuple(P["halo_c"]), 3.9),
        textures=tex,
        scenery=scenery,
        sky_rays=0,
    ))
