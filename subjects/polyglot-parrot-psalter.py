"""Polyglot the Parrot - the psalter (reverse of polyglot-parrot).

Unable to stop talking after Pentecost, Polyglot retired to a Benedictine monastery, where his
gift was put to use reciting all hundred and fifty Psalms every week, in Latin, Greek and
Hebrew, from the lectern in the choir. The monks say he is never late and never sings flat.

Night office in the monastery choir, under a painted vault of stars whose ribs spring from
the boss (the hole). On a lectern on its stone step lies the huge open psalter: two pages of
four-line staves with square notes (no letters), in a dark leather cover. Polyglot - the same
scarlet macaw as on the front, haloed - perches on a rod at the lectern's right-hand end,
bends his head right down over the music and sings with his beak open, his long tail hanging
down past the desk. On the left a tall wax candle stands on the stall desk, its flame
glowing, in front of the carved stalls: tall stall backs under gables, the nearer one's
pointed niche open.

Design units are mm on the medallion and the placement is pinned at about scale 1, offset 0,
by three contacts: the step's two bottom corners on the ring (they stop any sideways drift)
and the top of the book's cover just under the collar (it stops the drift up and to the
right that would otherwise grow the design until his back lay along the rim). The candle
flame comes close to the ring too. His back stays about 1 mm off the rim. Notes:
  * The stalls stand only on the left; above the book the vault comes right down, and no
    rib comes down beside the cover where it touches the collar (one wide web there).
  * The candle stands behind the book and lectern (its outline is hidden where they cover it).
  * Scenery goes through snap() (see the common module) and ctx.T.
"""
import os
import sys

import numpy as np
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _polyglot_parrot_common import (PERCH_R, beak_ridge, bird_role, blade, catmull, fan_angles, macaw,  # noqa: E402
                                     place, snap, solid)

import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject, flat, tex_dots, tex_hatch  # noqa: E402

S = 0.93                          # his size here (the builder's ~1.0 makes him the front's size)
FEET = (26.8, 21.0)               # where his toes grip the perch rod
POSE = dict(lean=-8.0, gape_deg=18.0, head_tilt=55.0, tail_bend=-34.0, sit=0.3)   # bent over the music, singing

GUT = (14.3, 18.02, 24.9)         # the psalter's gutter: x, top, bottom (the pages' bottoms are straight)
PAGE_W = 6.15                     # each page's width
COVER_M = 0.85                    # the leather cover shows this much round the pages
DESK_Y = (25.75, 26.7)            # the lectern's desk board under the book (top, bottom)
DESK_X = (6.7, 24.6)              # (its right-hand end is hidden behind his tail)
COL_X = 14.3                      # the lectern's column, under the gutter
FLOOR_Y = 29.6
STEP = (11.75, 23.25, FLOOR_Y, 31.05)  # the stone step it stands on: centred on the coin, its corners on the ring

# the choir stalls on the left: tall carved stall backs under gables; the nearer one's niche is open, the candle
# stands in front of the next
BAY = 3.6
BAYS = [3.9, 7.5]
NICHE_BAYS = [3.9]
STALL_R = BAYS[-1] + BAY / 2      # where the row of stalls ends (behind the book)
GABLE_TOP, GABLE_FOOT = 11.7, 13.7
NICHE_TOP, NICHE_SPRING, NICHE_FOOT, NICHE_HW = 13.5, 15.4, 22.6, 1.15
STALL_DESK = (22.5, 23.4)         # the stall desk-top board
CANDLE_X = 7.0


def page_poly(side):
    """One page of the open book: the top edge sweeps up from the gutter in a gentle arch to the outer corner,
    the bottom edge is straight on the cover (mm). side = -1 (left) or +1 (right)."""
    gx, gt, gb = GUT
    ox = gx + side * PAGE_W
    t = np.linspace(0, 1, 24)
    top = [(gx + (ox - gx) * u, gt - 0.3 * u - 0.75 * np.sin(np.pi * u) ** 0.7) for u in t]
    return Polygon(top + [(ox, gb), (gx, gb)]).buffer(0)


def pointed_arch(x, top, spring, foot, hw, n=14):
    """A pointed (two-centred) arch opening: straight jambs from foot up to spring, then two arcs to the point."""
    h = spring - top
    R = (hw ** 2 + h ** 2) / (2 * hw)              # radius of each arc (centre on the springing line)
    left_c, right_c = x - hw + R, x + hw - R
    a_l = np.arcsin(h / R)
    pts = [(x - hw, foot), (x - hw, spring)]
    pts += [(left_c - R * np.cos(a), spring - R * np.sin(a)) for a in np.linspace(0, a_l, n)[1:]]
    pts += [(right_c + R * np.cos(a), spring - R * np.sin(a)) for a in np.linspace(a_l, 0, n)[:-1]]
    pts += [(x + hw, spring), (x + hw, foot)]
    return Polygon(pts).buffer(0)


def build(style):
    G = place(macaw(**POSE), s=S, dx=FEET[0], dy=FEET[1])
    P, Z, M = G["parts"], G["zones"], G["marks"]
    bird = G["sil"]

    # ---------------- the psalter on its lectern ----------------
    left, right = page_poly(-1), page_poly(1)
    pages = unary_union([left, right])
    cover = pages.buffer(COVER_M, join_style="mitre").intersection(box(-50, -50, 50, GUT[2] + COVER_M))
    desk = Polygon([(DESK_X[0], DESK_Y[0]), (DESK_X[1], DESK_Y[0]), (DESK_X[1] - 0.4, DESK_Y[1]),
                    (DESK_X[0] + 0.4, DESK_Y[1])])
    # a plain column on a spreading foot
    prof = [(0.62, DESK_Y[1] - 0.05), (0.62, FLOOR_Y - 1.0), (1.7, FLOOR_Y - 0.02)]
    column = Polygon([(COL_X - w, y) for w, y in prof] + [(COL_X + w, y) for w, y in prof[::-1]]).buffer(0)
    # his perch: a short rod from the lectern's right-hand end (both its ends are hidden behind him)
    py = FEET[1] + PERCH_R
    perch = blade([(FEET[0] - 2.3, py), (FEET[0] + 1.3, py)], [2 * PERCH_R, 2 * PERCH_R], n=4)
    step = box(STEP[0], STEP[2], STEP[1], STEP[3])
    lectern = unary_union([desk, column, perch, step])

    # ---------------- the candle on the stall desk, left ----------------
    cx = CANDLE_X
    sd0 = STALL_DESK[0]
    cstick = Polygon([(cx - 0.9, sd0), (cx + 0.9, sd0), (cx + 0.6, sd0 - 0.6), (cx + 0.6, sd0 - 1.2),
                      (cx + 0.85, sd0 - 1.75), (cx - 0.85, sd0 - 1.75), (cx - 0.6, sd0 - 1.2), (cx - 0.6, sd0 - 0.6)])
    wax = box(cx - 0.6, 12.4, cx + 0.6, sd0 - 1.75)
    ft = 12.25
    cflame = Polygon(catmull([(cx, ft), (cx - 0.55, ft - 0.6), (cx - 0.5, ft - 1.45), (cx - 0.12, ft - 2.4),
                              (cx + 0.12, ft - 3.15), (cx + 0.3, ft - 2.3), (cx + 0.55, ft - 1.45), (cx + 0.5, ft - 0.6)],
                             closed=True, n=8)).buffer(0)
    glow_c = (cx, ft - 1.3)
    candle = unary_union([cstick, wax, cflame])

    parts = list(P.values()) + [cover, pages, lectern, candle]
    leads = list(G["leads"])
    front = unary_union([bird, cover, lectern])                  # the candle stands behind the book and lectern
    for g in [left, right, cover, desk, column, perch, step]:
        leads.append(g.boundary.difference(bird.buffer(-0.02)))
    for g in [cstick, wax, cflame]:
        leads.append(g.boundary.difference(front.buffer(-0.02)))

    def role_of(pt, pane):
        if bird.buffer(0.02).contains(pt):
            return bird_role(Z, pt)
        if pages.buffer(0.02).contains(pt):
            return "page"
        if cover.buffer(0.02).contains(pt):
            return "cover"
        if perch.buffer(0.02).contains(pt) and not desk.contains(pt):
            return "perch"
        if step.buffer(0.02).contains(pt):
            return "stepstone"
        if lectern.buffer(0.02).contains(pt):
            return "wood"
        if cflame.buffer(0.02).contains(pt):
            return "flame"
        if wax.buffer(0.02).contains(pt):
            return "wax"
        if cstick.buffer(0.02).contains(pt):
            return "brass"
        return "wood"

    # ---------------- scenery (mm) ----------------
    def scenery(ctx, fr):
        T = ctx.T
        hc = np.array(fr["hole_c"])
        big = 60

        def ray(a, L=40):
            return hc + L * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])

        # the stalls: one wooden screen under a row of gables, a pointed niche cut into it
        sky = [(-big, GABLE_FOOT)]
        for x in BAYS:
            sky += [(x - BAY / 2, GABLE_FOOT), (x, GABLE_TOP)]
        sky += [(STALL_R, GABLE_FOOT), (STALL_R, STALL_DESK[0]), (-big, STALL_DESK[0])]
        screen = Polygon(sky).buffer(0)
        niches = unary_union([pointed_arch(x, NICHE_TOP, NICHE_SPRING, NICHE_FOOT, NICHE_HW) for x in NICHE_BAYS])

        # the vault: ribs from the boss (the hole) over a painted starry vault, angles chosen sliver-free; the space
        # under the hole, between the stalls and the parrot, stays one wide web (no rib beside the book's top)
        vault = Point(*hc).buffer(30).difference(T(screen)).intersection(fr["avail"])
        vault = vault.difference(T(Point(*glow_c).buffer(2.3)))
        ribs = fan_angles(vault, hc, 140.0, 420.0, w_min=18.0, w_max=30.0, step=1.0) + [500.0]
        regs = []
        for a0, a1 in zip(ribs[:-1], ribs[1:]):
            regs.append({"poly": Polygon([tuple(hc)] + [tuple(ray(t)) for t in np.linspace(a0, a1, 10)]), "role": "web"})
        regs.append({"poly": T(Point(*glow_c).buffer(2.3, 64)), "role": "glow"})
        regs.append({"poly": T(screen), "role": "stall"})
        regs.append({"poly": T(niches), "role": "niche"})
        regs.append({"poly": T(box(-big, STALL_DESK[0], big, STALL_DESK[1])), "role": "stalldesk"})
        regs.append({"poly": T(box(-big, STALL_DESK[1], big, FLOOR_Y)), "role": "stallfront"})
        regs.append({"poly": T(box(-big, FLOOR_Y, big, big)), "role": "floor"})
        for r in regs:
            r["poly"] = snap(r["poly"])
        return regs

    # ---------------- textures (mm) ----------------
    def page(pane, ctx):
        """Four-line staves with square notes (no letters)."""
        reg = pane.buffer(-0.3)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = reg.bounds
        out = []
        rng = np.random.default_rng(int(x0 * 10))
        for ys in np.arange(y0 + 0.3, y1 - 1.3, 2.05):
            for j in range(4):
                out += flat(LineString([(x0 - 1, ys + j * 0.4), (x1 + 1, ys + j * 0.4)]).intersection(reg))
            for x in np.arange(x0 + 0.55, x1 - 0.3, 0.95):
                yc = ys + rng.integers(0, 7) * 0.2
                sq = box(x - 0.19, yc - 0.19, x + 0.19, yc + 0.19)
                if reg.contains(sq):
                    out += solid(sq, 0.045)
        return out

    def web(pane, ctx):
        """The painted vault: deep blue, a gold star in each web."""
        reg = pane.buffer(-0.1)
        out = tex_hatch(pane, 0.45, 0)
        if reg.is_empty:
            return out
        c = np.array(ml.polylabel(max(ml.polys(reg), key=lambda g: g.area), 0.02).coords[0])
        st = Polygon([tuple(c + r * np.array([np.cos(a), np.sin(a)]))
                      for a, r in zip(np.radians(np.arange(-90, 270, 45)), [0.62, 0.2] * 4)])
        if reg.buffer(-0.3).contains(st):
            out = [l.difference(st.buffer(0.22, join_style="mitre")) for l in out] + [st.exterior]
        return out

    def glow(pane, ctx):
        """Candlelight: rings round the flame."""
        return ml.tex_rings(pane, ctx.Tp([glow_c])[0], 0.42)

    def flame(pane, ctx):
        """Bright glass with the inner flame painted in."""
        x0, y0, x1, y1 = pane.bounds
        inner = shapely.affinity.scale(pane, 0.5, 0.55, origin=((x0 + x1) / 2, y1 - 0.15))
        inner = inner.intersection(pane.buffer(-0.25))
        return [g for g in flat(inner) if g.length > 0.6]

    def wood(pane, ctx):
        """Grain along the length of each piece."""
        r = pane.minimum_rotated_rectangle
        c = np.array(r.exterior.coords)[:4]
        e1, e2 = c[1] - c[0], c[2] - c[1]
        ax = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        return tex_hatch(pane, 0.32, np.degrees(np.arctan2(ax[1], ax[0])))

    def stepstone(pane, ctx):
        """Pale stone: a joint or two."""
        x0, y0, x1, y1 = pane.bounds
        reg = pane.buffer(-0.12)
        return [LineString([(x, y0), (x, y1)]).intersection(reg) for x in (x0 + 0.3 * (x1 - x0), x0 + 0.72 * (x1 - x0))]

    return Subject(name="polyglot-parrot-psalter", parts=parts, leads=leads, role_of=role_of,
                   eyes=[(M["eye"][0], 0.22 * S)],
                   details=[Point(*M["eye"][0]).buffer(0.42 * S, 24).exterior] + beak_ridge(Z, M),
                   halo=(tuple(np.array(M["head_c"]) + (1.4, -1.4)), 4.0), scenery=scenery, sky_rays=0,
                   textures={"page": page, "web": web, "glow": glow, "wood": wood, "flame": flame,
                             "stepstone": stepstone, "claws": lambda p, c: solid(p),
                             "cover": lambda p, c: tex_hatch(p, 0.32, 45) + tex_hatch(p, 0.32, -45),
                             "perch": lambda p, c: tex_hatch(p, 0.32, 90, inset=0.1),
                             "stall": lambda p, c: tex_hatch(p, 0.34, 90),
                             "niche": lambda p, c: tex_hatch(p, 0.34, 45) + tex_hatch(p, 0.34, -45),
                             "stalldesk": lambda p, c: tex_hatch(p, 0.32, 0),
                             "stallfront": lambda p, c: tex_hatch(p, 0.34, 90),
                             "floor": lambda p, c: tex_dots(p, 0.6, 0.07),
                             "brass": lambda p, c: tex_dots(p, 0.5, 0.075, inset=0.12),
                             "wax": lambda p, c: []})
