"""Leviathan the Crocodile - "Canst thou draw out leviathan with an hook?" (Job 41:1). Front of the pair
(reverse: leviathan-crocodile-moses).

God asked Job whether he could draw out Leviathan with a hook, and fishermen have been asking Leviathan the
same question ever since; the answer remains no.

Noon on the Nile. Leviathan (the shared crocodile in _leviathan_crocodile_common.py), haloed, faces right
and lounges on a sandbank in the river: his belly low, his elbows out, his chin resting on the sand. Across
the whole width of the window he is a long low line of armour - the dark keeled scutes down his back, the
saw of crest spikes down his ringed tail. A fishing rod pokes in over the right-hand rim, its tip bent,
and from it a tiny fish hook dangles on its line right in front of his snout. He regards it from under a
lid half down, mouth shut flat, every tooth showing: utterly unimpressed.

The hole is the sun: its rays fan out over the sky in wedges; on the right one wide pane of glowing rings,
kept clear round the rod, the line and the hook so they read. A great pyramid stands on the far shore on
the left (sandstone courses on its lit face, its shaded face hatched), its apex up in the shoulder; the
river runs behind him to a level horizon. Below the sandbank (gold stipple) the Nile in front runs in rows
of Egyptian zigzag water, with two clumps of papyrus, fans opening on their stems, rising from it.

Design units are mm on the medallion: the crocodile pins the fit (snout and tail tip at the ring, his
back under the collar), and the layout below is pinned at about 1:1 (scenery() warns if it moves).
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _leviathan_crocodile_common import (clean, croc, croc_details, croc_role, croc_textures, hatch,  # noqa: E402
                                         place, solid, tidy)
from medallion_lib import Subject, catmull, flat  # noqa: E402

CS, CX, CY = 1.06607, 10.382, 22.773  # the crocodile: scale, where his local origin (soles, x = 0) lies (mm)
Y_HORIZON = 21.6                      # the river's far edge: hidden behind him from tail tip to snout tip
Y_BANK = CY + 0.12                    # the top of his sandbank
Y_NEAR = 25.3                         # the near water
APEX = (9.0, 6.6)                     # the pyramid
ROD = [(36.5, 16.4), (32.6, 13.3), (29.6, 11.0), (27.75, 10.25)]   # the rod, from outside the ring to its tip
HOOK_X, HOOK_Y = 27.75, 16.3          # the top of the hook's shank: it dangles just before his face
HALO = ((11.45, -5.0), 3.2)           # (his local frame) behind his skull, clear of the hook
# papyrus clumps in the near water: (root, [top of each stem])
CLUMPS = [((9.3, 33.5), [(7.3, 26.5), (9.6, 25.9), (11.8, 26.9)]),
          ((25.6, 33.5), [(23.6, 26.9), (25.9, 25.9), (28.0, 26.6)])]


def fish_hook(x, y, s=1.0, side=1.0):
    """A fish hook hanging from (x, y): a straight shank, a round bend, the point turned back up, a barb.
    side = +1: the bend and point are to the right of the shank."""
    pts = [(x, y), (x, y + 1.6 * s), (x + side * 0.1 * s, y + 2.2 * s), (x + side * 0.55 * s, y + 2.45 * s),
           (x + side * 1.02 * s, y + 2.2 * s), (x + side * 1.18 * s, y + 1.7 * s), (x + side * 1.12 * s, y + 1.12 * s)]
    c = catmull(pts, n=10)
    tip = np.array(c[-1])
    barb = LineString([tuple(tip + np.array([0.0, 0.1]) * s), tuple(tip + np.array([-side * 0.38, 0.5]) * s)])
    return LineString(c), barb


def papyrus_head(top, d, size):
    """A papyrus umbel as Egyptian painters drew it: a fan opening from the stem top, rounded across the top."""
    top, d = np.asarray(top, float), np.asarray(d, float) / np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    pts = [tuple(top - nrm * 0.2)]
    for a in np.linspace(-38, 38, 9):
        r = np.radians(a)
        pts.append(tuple(top + (d * np.cos(r) + nrm * np.sin(r)) * size))
    pts.append(tuple(top + nrm * 0.2))
    return Polygon(pts).buffer(0)


def build(style):
    C = place(croc("lounge"), CS, CX, CY)

    def role_of(pt, pane):
        return croc_role(C, pt)

    # ---------------- the tackle and the papyrus (mm) ----------------
    shank, barb = fish_hook(HOOK_X, HOOK_Y, 1.05, side=1.0)
    hook = unary_union([shank, barb])
    rc = catmull(ROD, n=12)
    line = LineString([ROD[-1], (HOOK_X, HOOK_Y + 0.05)])
    seg = np.diff(rc, axis=0)
    tg = np.vstack([seg, seg[-1:]])
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nn = np.c_[-tg[:, 1], tg[:, 0]]
    wd = np.linspace(0.3, 0.03, len(rc))[:, None]                     # tapering to its tip
    rod = Polygon(np.vstack([rc + nn * wd, (rc - nn * wd)[::-1]])).buffer(0)
    plants = [unary_union([LineString([root, t]).buffer(0.15, cap_style=2),
                           papyrus_head(t, np.array(t) - np.array(root), 1.75)])
              for root, tops in CLUMPS for t in tops]

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        if abs(ctx.k - 1) > 0.01 or np.hypot(*ctx.off) > 0.2:
            print("WARNING: placement moved: k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.array(fr["hole_c"])

        def wedge(a0, a1, role):
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]))
                                 for t in np.linspace(a0, a1, 24)]
            return {"poly": Polygon(pts), "role": role}
        # the sun is the hole: its rays fan out over the sky; on the right one wide pane of glow, where the
        # rod, the line and the hook hang
        regs = []
        edges = [-15, 48, 69, 90, 111, 132, 153, 174, 200]
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append(wedge(a0, a1, "glow_hook" if i == 0 else ("sky_b" if i % 2 else "sky_a")))
        # the pyramid on the far shore, lit from the upper left
        base = Y_HORIZON + 0.3
        foot_l, foot_r, ridge = (APEX[0] - 9.2, base), (APEX[0] + 9.2, base), (APEX[0] + 2.6, base)
        regs.append({"poly": T(Polygon([APEX, ridge, foot_r])), "role": "pyr_shade"})
        regs.append({"poly": T(Polygon([APEX, foot_l, ridge])), "role": "pyr_lit"})
        regs.append({"poly": T(box(-5, Y_HORIZON, 40, Y_BANK)), "role": "river"})
        regs.append({"poly": T(box(-5, Y_BANK, 40, Y_NEAR)), "role": "sand"})
        regs.append({"poly": T(box(-5, Y_NEAR, 40, 40)), "role": "nile"})
        regs += [{"poly": T(clean(p)), "role": "umbel"} for p in plants]
        regs = tidy(regs, fr["avail"], hard=("umbel",))
        # the rod, the line and the hook go on top, untouched (they are thinner than any pane): the rod's own
        # lead is heavier, so it etches as one solid tapering stroke; the line and hook as fine ones
        regs.append({"poly": T(clean(rod)), "role": "rod", "lead_mm": 0.5})
        regs.append({"poly": T(clean(line.buffer(0.03))), "role": "line"})
        regs.append({"poly": T(clean(hook.buffer(0.05))), "role": "line"})
        return regs

    # ---------------- textures (mm) ----------------
    def zigzag(pane, ctx):
        """Egyptian water: rows of zigzags."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.45, y1, 0.62)):
            pts = [(x, y + (0.16 if (i + j) % 2 else -0.16)) for i, x in enumerate(np.arange(x0 - 1, x1 + 1, 0.42))]
            out += flat(LineString(pts).intersection(reg))
        return [l for l in out if l.length > 0.2]

    def sand(pane, ctx, pitch=0.55, r=0.07):
        """Sand: a gold stipple."""
        reg = pane.buffer(-0.18)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.2, y1, pitch * 0.85)):
            for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
                if reg.contains(Point(x, y)):
                    out.append(Point(x, y).buffer(r, 8).exterior)
        return out

    def courses(pane, ctx):
        """Sandstone blocks in courses, the joints staggered."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y1 - 0.75, y0 - 0.75, -0.75)):
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
            for x in np.arange(x0 - 2 + (0.75 if j % 2 else 0), x1 + 1, 1.5):
                out += flat(LineString([(x, y), (x, y + 0.75)]).intersection(reg.buffer(-0.08)))
        return [l for l in out if l.length > 0.2]

    def umbel(pane, ctx):
        """A papyrus head: fine rays fanning out from the top of its stem."""
        reg = pane.buffer(-0.1)
        c = min((ctx.Tp([t])[0] for _, tops in CLUMPS for t in tops), key=lambda q: Point(*q).distance(pane))
        return [g for a in np.radians(np.arange(-180, 0, 7))
                for g in flat(LineString([tuple(c), tuple(c + 4 * np.array([np.cos(a), np.sin(a)]))]).intersection(reg))
                if g.length > 0.15]

    def glow_hook(pane, ctx):
        """Rings of sunlight round the hole, kept clear of the rod, the line and the hook."""
        keep = unary_union([ctx.T(rod).buffer(0.25), ctx.T(line).buffer(0.4), ctx.T(hook).buffer(0.55)])
        reg = pane.buffer(-0.07).difference(keep)
        hc = np.asarray(ctx.hole_c)
        out = []
        for r in np.arange(7.5, 22, 0.45):
            out += flat(Point(*hc).buffer(r, 256).exterior.intersection(reg))
        return [l for l in out if l.length > 0.25]

    textures = croc_textures()
    textures.update({
        "glow_hook": glow_hook,
        "pyr_lit": courses, "pyr_shade": lambda p, c: hatch(p.buffer(-0.1), 0.36, 60),
        "umbel": umbel, "river": lambda p, c: hatch(p.buffer(-0.1), 0.45, 0), "sand": sand, "nile": zigzag,
        "rod": lambda p, c: solid(p), "line": lambda p, c: [],
    })

    return Subject(
        name="leviathan-crocodile",
        parts=[clean(C["silhouette"])],
        leads=C["leads"],
        role_of=role_of,
        details=croc_details(C),
        eyes=C["eyes"],
        halo=(C["Pt"](C["warp"](HALO[0])), HALO[1] * CS),
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
