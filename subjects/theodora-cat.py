"""Theodora the Cat - the Last Supper (front; the reverse is theodora-cat-manger).

"Thirty-three years later she was found, very old, under the table of an upper room in Jerusalem during a
certain supper, waiting for fish; Ghirlandaio painted her there in 1480 on the evidence of eyewitnesses."

Under the long table of the upper room, as in Ghirlandaio's Cenacolo (which really has a cat). No figures,
just the table: its white cloth lies along the top of the scene with a loaf, the cup and a roll on it at the
left, and at the right, at the very front edge, a fish, its tail hanging over. The cloth hangs down in crisp
creased panels to an embroidered hem (blue ground, clear lozenges); below it the shadow under the table (dark
glass), two table legs, and a floor of perspective tiles. Two round-arched leaded windows sit in the wall behind,
the wall glowing in rings from the hole.

Theodora sits on the floor in front of it all, haloed, body in profile toward the fish, head turned to us so
the tabby M on her forehead is the first thing you see, eyes rolled up and to the right at the fish, a small
smile: waiting. She is the shared cat of _theodora_cat_common.py (face, ears, M, whiskers, ringed tail),
with a sitting body drawn here as one outline (back, haunch, paws along the floor, foreleg, chest): a white
bib and the dark tabby necklace under the chin, tapering stripes down the flank from the spine, a stripe
arcing round the thigh, a bracelet on the foreleg, white paws, the ringed tail curling up behind her.

Design units are mm on the medallion; the builder lands at about 1.03 mm/unit. Two contacts set the fit: the
haunch on the ring at the lower left and the chalice's rim under the collar; all scenery is drawn in design
units and mapped through ctx.T, so it follows the placement. Notes:
  * A crease that would leave a thin panel against the ring is dropped (no slivers).
  * Scenery goes through tc.tidy (folds scraps into neighbours) and tc.snap (snap to a 0.002 grid, then
    drop the grid again; see SKILL.md, GEOS errors).
  * The chalice's stem is deliberately thinner than 0.9 mm: the outline lead fills it, so it etches as one
    solid stroke, which is how a stem should read.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _theodora_cat_common as tc  # noqa: E402
import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject  # noqa: E402

HC = np.array([19.0, 21.3])      # her head (between the eyes)
HS = 0.96                        # her head's scale
TILT = 8.0                       # head cocked toward the fish
LOOK = (0.75, -0.7)              # eyes up and to the right, at the fish
BASE = 30.8                      # where she sits on the floor

TB, TF = 13.9, 17.0              # the table top: back edge (at the wall), front edge
FLOOR = 26.5                     # where the floor meets the shadow under the table
HEM_BOT, HEM_W = 21.7, 1.3       # the cloth's hem and the width of its embroidered border
FOLD0, FOLD_P = 18.3, 3.6        # the cloth's creases: one at FOLD0, then every FOLD_P mm (clear of the halo)
LEGS_X, LEG_W = (5.6, 29.4), 1.7  # the table's legs (in the shadow under the cloth)
WIN_X, WIN_W, WIN_SPRING, WIN_BOT = (7.65, 27.35), 1.65, 9.1, 12.5   # windows: centres, half-width, springing, sill
VP_Y, TILE, FLOOR_ROWS = 12.0, 3.6, [29.4]   # the floor tiles: vanishing point height, width at the back, rows


def band(cl, w, n=10):
    return tc.blade(cl, [w] * len(cl), n=n)


def tongue(cl, w0):
    """A tabby stripe: broad where it leaves the spine, tapering to a round tip down the flank."""
    return tc.blade(cl, [w0, w0 * 0.8, w0 * 0.5], n=10).union(Point(*cl[-1]).buffer(w0 * 0.25, 16)).buffer(0)


def build(style):
    head = tc.Head(HC, s=HS, tilt=TILT, look=LOOK, eyes="open")

    # ---------------- Theodora, sitting in profile toward the fish, her face turned to us ----------------
    # one outline: nape -> back -> haunch -> along the floor (hind paw, far and near fore paws) -> up the
    # front of the near foreleg -> chest -> under the chin
    body = tc.smooth([(16.2, 22.0), (14.6, 22.45), (13.3, 23.3), (12.1, 24.6), (11.2, 26.2), (10.75, 28.0),
                      (10.7, 29.5), (11.1, 30.45), (12.0, BASE), (15.0, BASE + 0.02), (18.0, BASE + 0.02),
                      (21.5, BASE + 0.02), (22.55, 30.72), (22.85, 30.25), (22.45, 29.75), (21.95, 29.35),
                      (21.85, 27.9), (21.95, 26.9), (22.5, 25.6), (22.6, 24.3), (22.0, 23.2), (21.2, 22.7)], n=12)
    # under the chin: a white bib, then the dark tabby "necklace"; the near foreleg comes down below it
    bib_line = tc.curve([(16.4, 22.6), (17.3, 24.35), (18.9, 25.05), (20.6, 25.2), (22.3, 25.0), (23.4, 24.8)],
                        n=12)
    neck_line = tc.curve([(15.9, 21.7), (16.3, 24.35), (17.3, 25.3), (18.95, 26.0), (20.6, 26.15), (22.2, 25.95),
                          (23.4, 25.7)], n=12)
    near_line = tc.curve([(20.35, 25.6), (20.25, 27.0), (20.2, 28.4), (20.25, 29.7)], n=10)
    paw = tc.smooth([(20.2, BASE), (20.25, 30.1), (20.7, 29.55), (21.7, 29.45), (22.5, 29.7), (22.95, 30.3),
                     (22.75, BASE)], n=8)
    paw_far = tc.smooth([(18.2, BASE), (18.25, 30.2), (18.75, 29.75), (19.7, 29.65), (20.4, 29.8), (20.6, BASE)],
                        n=8)
    hind = tc.smooth([(13.1, BASE), (13.3, 30.2), (14.2, 29.85), (16.8, 29.75), (17.9, 29.9), (18.45, 30.4),
                      (18.3, BASE)], n=8)
    thigh_line = tc.curve([(10.6, 27.5), (12.2, 26.0), (14.0, 25.55), (15.9, 25.9), (17.3, 27.0), (17.85, 28.5),
                           (17.65, 29.6), (17.4, 30.1)], n=12)
    thigh = Polygon(list(thigh_line.coords) + [(9.6, 31.5), (9.6, 27.5)]).buffer(0).intersection(body)
    tail = tc.Tail([(11.6, 28.9), (9.7, 28.55), (8.5, 27.1), (8.2, 25.0), (8.6, 23.0), (9.7, 21.85), (11.0, 21.75),
                    (11.65, 22.6)], [1.6, 1.55, 1.5, 1.45, 1.4, 1.35, 1.3, 1.25], n=7, start=1.3)

    cat = unary_union([body, head.sil, paw, paw_far, hind, tail.shape]).buffer(0)

    # tabby stripes: two bands down the flank from the spine to the thigh, an arc inside the thigh, the necklace,
    # a bracelet on the foreleg
    back_stripes = [tongue([(12.3, 22.8), (13.25, 24.1), (13.95, 25.2)], 1.0),
                    tongue([(14.4, 21.8), (15.3, 23.2), (16.05, 24.45)], 1.0)]
    # the arc inside the thigh runs from the back outline round to the hind paw, parallel to the thigh line
    thigh_stripes = [band([(9.9, 29.2), (11.0, 28.1), (12.6, 27.35), (14.3, 27.15), (15.6, 27.65), (16.2, 28.6),
                           (16.3, 29.6), (16.2, 30.6)], 0.95)]
    leg_stripes = [tc.blade([(19.5, 27.75), (21.0, 28.05), (23.5, 27.8)], [0.8, 0.8, 0.8])]

    bib = Polygon(list(bib_line.coords) + [(23.5, 20.0), (16.0, 20.0)]).buffer(0).intersection(body)
    neck = Polygon(list(neck_line.coords) + [(23.5, 20.0), (16.0, 20.0)]).buffer(0).intersection(body).difference(bib)
    fore = Polygon(list(near_line.coords) + [(20.25, 32), (25, 32), (25, 20), (20.35, 20)]).buffer(0)

    # ---------------- the table things: bread, the cup, and the fish (its tail over the edge) ----------------
    FY = 0.75                                            # the fish lies at the front edge, its belly over it
    fish_body = tc.smooth([(x, y + FY) for x, y in [(30.75, 15.3), (30.3, 14.65), (29.3, 14.2), (27.9, 14.15),
                           (26.6, 14.45), (25.75, 15.05), (25.2, 15.75), (24.95, 16.4), (25.6, 16.6), (26.0, 16.1),
                           (26.8, 15.95), (28.3, 16.05), (29.6, 15.95), (30.4, 15.7)]], n=10)
    fish_tail = tc.smooth([(x, y + FY) for x, y in [(24.75, 16.3), (25.7, 16.45), (26.05, 17.6), (26.1, 18.75),
                           (25.35, 18.2), (25.0, 17.95), (24.4, 18.7), (23.8, 18.95), (24.15, 17.6)]], n=8)
    dorsal = tc.smooth([(x, y + FY) for x, y in [(26.9, 14.5), (27.25, 13.85), (27.9, 13.75), (28.7, 14.2)]], n=6)
    fish = unary_union([fish_body, fish_tail, dorsal]).buffer(0.1).buffer(-0.1)
    gill = tc.curve([(x, y + FY) for x, y in [(29.55, 14.3), (29.25, 15.05), (29.45, 15.95)]], n=8)
    fish_eye = (29.95, 14.95 + FY)
    chalice = unary_union([tc.smooth([(7.55, 11.45), (10.15, 11.45), (9.85, 12.95), (8.85, 13.75), (7.85, 12.95)],
                                     n=8),
                           box(8.65, 13.4, 9.05, 15.6),
                           tc.smooth([(7.75, 16.3), (8.25, 15.4), (9.45, 15.4), (9.95, 16.3)], n=6)])
    loaf = tc.smooth([(3.75, 16.35), (3.85, 15.55), (4.5, 14.95), (5.45, 14.8), (6.4, 15.15), (6.8, 15.95),
                      (6.65, 16.4)], n=10)
    slashes = [LineString([(x, 15.95), (x + 0.5, 15.15)]) for x in (4.5, 5.3, 6.05)]   # the loaf's scored crust
    slashes += [LineString([(11.85, 15.95), (12.3, 15.55)]), LineString([(12.45, 16.05), (12.85, 15.7)])]
    roll = tc.smooth([(11.15, 16.4), (11.3, 15.75), (11.95, 15.35), (12.75, 15.45), (13.25, 15.95), (13.15, 16.42)],
                     n=8)
    things = [fish, chalice, loaf, roll]

    parts = [cat] + things
    leads = head.leads()
    leads += [bib_line.difference(head.sil), neck_line.difference(head.sil).difference(thigh.buffer(-0.05)),
              near_line.difference(neck), paw.exterior, paw_far.exterior.difference(paw).difference(hind),
              hind.exterior, thigh_line.difference(hind)]
    flank = body.difference(thigh).difference(fore).difference(head.sil).difference(neck).difference(bib)
    for b_ in back_stripes:
        leads.append(b_.exterior.intersection(flank))
    for b_ in thigh_stripes:
        leads.append(b_.exterior.intersection(thigh.difference(hind)))
    legs_reg = fore.difference(bib).difference(neck).intersection(body).difference(unary_union([paw, paw_far]))
    for b_ in leg_stripes:
        leads.append(b_.exterior.intersection(legs_reg))
    leads.append(tail.shape.exterior.difference(body.buffer(-0.05)))
    leads.append(body.exterior.intersection(tail.shape.buffer(0.05)))      # the haunch in front of the tail's root
    leads += [c.intersection(tail.shape).difference(body.buffer(-0.05)) for c in tail.cuts]
    leads += [fish_body.exterior.intersection(fish_tail.buffer(0.3)), gill]

    def role_of(pt, pane):
        r = head.role(pt)
        if r:
            return r
        if fish.buffer(0.02).contains(pt):
            if fish_tail.difference(fish_body).buffer(0.02).contains(pt):
                return "fin"
            return "fish_head" if pt.x > 29.3 else "fish"
        if chalice.buffer(0.02).contains(pt):
            return "gold"
        if loaf.buffer(0.02).contains(pt) or roll.buffer(0.02).contains(pt):
            return "bread"
        if tail.shape.buffer(0.02).contains(pt) and not body.buffer(-0.05).contains(pt):
            return "c_stripe" if tail.dark(pt) else "c_coat"
        if any(p.buffer(0.02).contains(pt) for p in (paw, paw_far, hind)):
            return "c_white"
        if bib.contains(pt):
            return "c_white"
        if neck.contains(pt):
            return "c_stripe"
        if fore.contains(pt):
            if any(b_.contains(pt) for b_ in leg_stripes):
                return "c_stripe"
            return "c_coat"
        if thigh.contains(pt):
            return "c_stripe" if any(b_.contains(pt) for b_ in thigh_stripes) else "c_coat"
        return "c_stripe" if any(b_.contains(pt) for b_ in back_stripes) else "c_coat"

    # ---------------- the upper room (drawn in design units, mapped through ctx.T) ----------------
    def scenery(ctx, fr):
        big = 60
        regs = [{"poly": box(-big, -big, big, TB), "role": "wall"}]
        for cx in WIN_X:
            th = np.linspace(np.pi, 0, 30)
            win = Polygon([(cx - WIN_W, WIN_BOT)]
                          + [(cx + WIN_W * np.cos(t), WIN_SPRING - WIN_W * np.sin(t)) for t in th]
                          + [(cx + WIN_W, WIN_BOT)])
            regs.append({"poly": win, "role": "window",
                         "leads": [LineString([(cx, WIN_SPRING - WIN_W - 1), (cx, WIN_BOT + 1)])]})
        regs.append({"poly": box(-big, TB, big, TF), "role": "tabletop"})
        regs.append({"poly": box(-big, TF, big, FLOOR), "role": "under"})
        for lx in LEGS_X:
            regs.append({"poly": tc.smooth([(lx - LEG_W / 2, HEM_BOT - 0.5), (lx + LEG_W / 2, HEM_BOT - 0.5),
                                            (lx + LEG_W * 0.42, FLOOR - 1.4), (lx + LEG_W * 0.55, FLOOR + 0.25),
                                            (lx - LEG_W * 0.55, FLOOR + 0.25), (lx - LEG_W * 0.42, FLOOR - 1.4)], n=6),
                         "role": "wood"})
        # the hanging cloth: crisp storage creases down to an embroidered border along the hem
        xs = np.arange(FOLD0 - 6 * FOLD_P, 40, FOLD_P)
        folds = [LineString([(x + 0.04 * (x - 17.5), TF - 0.3), (x + 0.055 * (x - 17.5), HEM_BOT - HEM_W + 0.3)])
                 for x in xs]
        edge = ctx.Tinv(fr["field"]).exterior
        folds = [f for f in folds if f.distance(edge) > 2.0]              # no thin panel against the ring
        regs.append({"poly": box(-big, TF, big, HEM_BOT), "role": "cloth", "leads": folds})
        regs.append({"poly": box(-big, HEM_BOT - HEM_W, big, HEM_BOT), "role": "hem"})
        # the floor: tiles in perspective (orthogonals to a vanishing point over the table), a checkerboard
        vp = np.array([17.5, VP_Y])
        rows = [FLOOR] + FLOOR_ROWS + [40.0]

        def at(x, y):
            return tuple(vp + (np.array([x, FLOOR]) - vp) * (y - vp[1]) / (FLOOR - vp[1]))
        for i in range(-9, 10):
            xa, xb = 17.5 + (i - 0.5) * TILE, 17.5 + (i + 0.5) * TILE
            for j, (ya, yb) in enumerate(zip(rows[:-1], rows[1:])):
                q = Polygon([at(xa, ya), at(xb, ya), at(xb, yb), at(xa, yb)])
                regs.append({"poly": q, "role": "tile_a" if (i + j) % 2 else "tile_b"})
        regs = [{"poly": tc.snap(ctx.T(r["poly"])), "role": r["role"],
                 "leads": [ctx.T(ln) for ln in r.get("leads", [])]} for r in regs]
        return tc.tidy(regs, fr["avail"], min_w=1.1, min_area=0.8, hard=("window", "wood", "hem"))

    # ---------------- painted glass (mm) ----------------
    def cloth_tex(pane, ctx):
        """White linen: a few shading strokes down the right-hand side of each panel (light from the upper left)."""
        away = pane.difference(affinity.translate(pane, -0.9, 0)).buffer(-0.12)
        return tc.hatch(away, 0.3, 86)

    def hem_tex(pane, ctx):
        """The embroidered border: blue ground (horizontal lines) round a row of clear lozenges."""
        x0, y0, x1, y1 = pane.bounds
        ym = (y0 + y1) / 2
        h = (y1 - y0) / 2 - 0.25
        loz = unary_union([Polygon([(x - 0.42, ym), (x, ym - h), (x + 0.42, ym), (x, ym + h)])
                           for x in np.arange(x0 - 1, x1 + 1, 1.25)])
        inner = pane.buffer(-0.08)
        out = [g for g in ml.flat(loz.intersection(pane.buffer(-0.12)).boundary)]
        out += tc.hatch(inner.difference(loz.buffer(0.14)), 0.3, 0)
        return out

    def scales(pane, ctx):
        """The fish's scales: rows of small arcs."""
        return ml.tex_scales(pane, 0.5)

    def fin_tex(pane, ctx):
        """Fin rays."""
        return tc.hatch(pane.buffer(-0.12), 0.28, 70)

    tex = tc.cat_textures([head])
    tex.update({
        "wall": lambda p, c: ml.tex_rings(p, c.hole_c, 0.45),
        "window": lambda p, c: tc.hatch(p.buffer(-0.1), 0.62, 60) + tc.hatch(p.buffer(-0.1), 0.62, -60),
        "wood": lambda p, c: tc.hatch(p.buffer(-0.1), 0.34, 90),
        "tabletop": lambda p, c: tc.hatch(p.buffer(-0.12), 0.7, 0),        # the white cloth lying flat
        "cloth": cloth_tex,
        "hem": hem_tex,
        "under": lambda p, c: tc.hatch(p.buffer(-0.08), 0.36, 45) + tc.hatch(p.buffer(-0.08), 0.36, -45),
        "tile_a": lambda p, c: ml.tex_dots(p, 0.55, 0.08),
        "tile_b": lambda p, c: [],
        "fish": scales,
        "fish_head": lambda p, c: [],
        "fin": fin_tex,
        "bread": lambda p, c: [],
    })

    toes = [LineString([(x, y), (x + 0.05, BASE - 0.25)])                   # painted lines between the toes
            for x, y in [(21.95, 30.0), (22.4, 30.15), (19.6, 30.05), (17.6, 30.2), (17.15, 30.15)]]

    return Subject(name="theodora-cat", parts=parts, leads=leads, role_of=role_of,
                   details=head.details() + slashes + toes, eyes=head.eyes() + [(fish_eye, 0.17)],
                   halo=(tuple(np.array(head.p(0, -1.5))), 5.7),
                   scenery=scenery, sky_rays=0, textures=tex)
