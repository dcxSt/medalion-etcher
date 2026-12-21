"""Gabriel the Hummingbird - the Annunciation (front; the reverse is gabriel-hummingbird-lilies).

"Gabriel was in the room at Nazareth on the day of the Annunciation, hovering over the lily in the vase by the
window, and is the only one who heard every word; he has refused to repeat any of it."

A quiet room in Nazareth, dim (dark glass walls), with one arched window in the back wall: the hole is heaven,
seen through it - the jewelled collar is the window's round head, a stone arch hugs it, and stone jambs drop from
its sides to a stone sill; the sky in the window is blue. Heaven's beam falls from the hole straight down through
the window, over the sill, onto an open book lying on a low prayer stool with a red cushion (the beam is clear
glass with a few rays, the brightest thing on the coin, and it ends exactly on the pages; the book shows only an
illuminated border and a small cross). The Virgin is not drawn: the stool, the book and the lily say she was here.

Gabriel hovers big at the left, in front of the window, facing right, haloed: the shared hummingbird of
_gabriel_hummingbird_common.py, his wings raised high over his back into the left shoulder, his forked tail
hanging over the chequered floor. His needle beak is in the lowest trumpet of a tall white Madonna lily that
stands in a vase on the floor by the window: the lily's stem (solid) crosses the right jamb and its upper
trumpets and bud stand white against the dark wall of the right shoulder.

Design units are mm on the medallion; the builder lands at about 1.01 (bird, lily, vase, stool and book are the
subject; the far wing tip and the tail tips set the fit). The window is drawn about the hole in true mm; the
sill, floor and beam go through ctx.T so they follow the subject. Notes:
  * The lowest trumpet is placed from his beak's tip (its mouth 0.75 mm short of it), so the beak always enters
    the flower whatever the pose.
  * The sill is 1.1 mm deep: tidy (min width 0.9) swallowed a 0.9 mm sill whole.
  * The beam's edges are aimed just inside the book's outer corners and it stops behind the pages: a beam
    running past the pages cut a sliver beside the book.
  * No lily stamens on this side: over the dark wall and the beam they read as stray scratches.
  * Scenery goes through hb.tidy against the free field grown by 0.05 mm, and hb.snap (snap to a 0.002 grid,
    then drop the grid again; SKILL.md, GEOS errors).
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _gabriel_hummingbird_common as hb  # noqa: E402
from medallion_lib import Subject, catmull  # noqa: E402

H, S, TURN = (13.15, 18.2), 1.1, 5.0  # the centre of his head, his scale, his turn (deg, + tips the beak up)
COLLAR_R = 7.045                       # the frame's collar round the hole (its outer lead's centre line)
FW = 1.0                               # the window's stone frame: width of jambs and arch
SILL, SILL_H = 21.9, 1.1               # the sill's top and depth
FLOOR = 26.2                           # where the wall meets the floor
VP = (17.5, 13.0)                      # the floor tiles' vanishing point
STEM = [(23.5, 24.9), (23.75, 23.0), (24.45, 21.0), (25.35, 19.2), (26.25, 17.0), (27.05, 14.6), (27.6, 12.4)]
VASE_C = 23.5
VASE = [(-0.95, 24.55), (0.95, 24.55), (0.6, 25.15), (1.6, 26.0), (1.8, 27.0), (1.35, 28.1), (0.75, 28.8),
        (-0.75, 28.8), (-1.35, 28.1), (-1.8, 27.0), (-1.6, 26.0), (-0.6, 25.15)]
BOOK_C = (18.0, 25.95)                 # the open book's gutter (on the prayer stool)


def book_pages(c, w=2.4, h=1.9, tilt=0.0):
    """An open book seen from the front: two pages fanned up from the gutter (a gull-wing)."""
    P = hb.Pose(c, angle=tilt)
    left = [(0.0, -0.7), (-0.9, -1.08), (-1.9, -1.18), (-w, -0.98), (-w, h - 0.98), (-1.9, h - 1.15),
            (-0.9, h - 0.98), (0.0, h - 0.5)]
    lp = P.g(Polygon(catmull(left, closed=True, n=5)).buffer(0))
    rp = P.g(Polygon(catmull([(-x, y) for x, y in left], closed=True, n=5)).buffer(0))
    return lp, rp


def build(style):
    G = hb.place(hb.hummingbird(), hb.Pose(H, s=S, angle=TURN))
    bird = G["sil"]

    # ---------------- the lily in its vase ----------------
    # the lowest flower turns to him: its mouth sits 0.7 mm short of his beak's tip, so the tip is inside it
    bt = np.array(G["marks"]["beak_tip"])
    bd = bt - np.array(G["marks"]["head_c"])
    bd /= np.linalg.norm(bd)
    mouth = bt - 0.75 * bd
    t1_s, t1_a = 1.0, 178.0
    T1 = hb.trumpet(tuple(mouth - 4.9 * t1_s * hb._dir(t1_a)), t1_a, s=t1_s)
    T3 = hb.trumpet((26.05, 17.5), -14, s=0.9)
    T2 = hb.trumpet((26.95, 15.1), 30, s=0.88)
    BD = hb.trumpet((27.6, 12.6), 76, s=0.8, bud=True)
    flowers = [T1, T2, T3, BD]
    stem = hb.blade(STEM, [0.42] * len(STEM), n=8)
    lv1, _ = hb.leaf_blade((23.62, 23.9), 150, 2.9, 1.25, bend=-25)
    lv2, _ = hb.leaf_blade((24.0, 22.3), 42, 2.8, 1.2, bend=22)
    leaves = [lv1.difference(stem.buffer(0.01)), lv2.difference(stem.buffer(0.01))]
    vase = hb.smooth([(VASE_C + x, y) for x, y in VASE], n=8)
    flower_u = unary_union([f["poly"] for f in flowers])
    lily = unary_union([stem] + leaves + [f["poly"] for f in flowers])

    # ---------------- the prayer stool with the open book on its cushion ----------------
    page_l, page_r = book_pages(BOOK_C)
    book = unary_union([page_l, page_r]).buffer(0.04).buffer(-0.04)
    bx = BOOK_C[0]
    cushion = hb.smooth([(bx - 2.75, 27.1), (bx, 26.9), (bx + 2.75, 27.1), (bx + 2.9, 27.6), (bx + 2.65, 28.1),
                         (bx, 28.15), (bx - 2.65, 28.1), (bx - 2.9, 27.6)], n=6)
    seat = box(bx - 2.6, 28.0, bx + 2.6, 29.05)
    legs = [Polygon([(bx - 2.4, 28.9), (bx - 1.4, 28.9), (bx - 1.55, 30.6), (bx - 2.35, 30.6)]),
            Polygon([(bx + 1.4, 28.9), (bx + 2.4, 28.9), (bx + 2.35, 30.6), (bx + 1.55, 30.6)])]
    stool = unary_union([cushion, seat] + legs)
    cushion_vis = cushion.difference(book)
    parts = list(G["parts"].values()) + [lily, vase, book, stool]
    leads = list(G["leads"])
    for f in flowers:
        leads += f["leads"] + [f["poly"].exterior]
    leads += [lv.boundary for lv in leaves]
    leads += [page_l.exterior, page_r.exterior, cushion.exterior.difference(book.buffer(-0.02)),
              seat.exterior.difference(cushion.buffer(-0.02))]
    leads += [l.exterior.difference(seat.buffer(-0.02)) for l in legs]

    def role_of(pt, pane):
        if bird.buffer(0.02).contains(pt):
            return hb.bird_role(G, pt)
        if book.buffer(0.02).contains(pt):
            return "page"
        if flower_u.buffer(0.02).contains(pt):
            return "lily_white"
        if lily.buffer(0.02).contains(pt):
            return "lily_green"
        if vase.buffer(0.02).contains(pt):
            return "vase"
        if cushion_vis.buffer(0.02).contains(pt):
            return "cushion"
        return "wood"

    # ---------------- the room (mm) ----------------
    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.asarray(fr["hole_c"])
        big = 60
        sill_y = T(Point(0, SILL)).y
        floor_y = T(Point(0, FLOOR)).y
        x0, x1 = hc[0] - COLLAR_R, hc[0] + COLLAR_R
        # the window: its round head is the collar round the hole (heaven), its stone jambs drop from the collar's
        # sides to the sill; a stone arch hugs the collar
        frame_out = unary_union([Point(*hc).buffer(COLLAR_R + FW, 128), box(x0 - FW, hc[1], x1 + FW, sill_y)])
        opening = unary_union([Point(*hc).buffer(COLLAR_R, 128), box(x0, hc[1], x1, sill_y)])
        regs = [{"poly": box(-big, -big, big, big), "role": "wall"},
                {"poly": frame_out, "role": "stone"},
                {"poly": opening, "role": "heaven"}]
        # the floor: large tiles in perspective, alternately light and dark
        vp = np.array(T(Point(*VP)).coords[0])
        floor = box(-big, floor_y, big, big)
        xs = np.arange(-12.4, 48, 4.4)
        rows = [floor_y, floor_y + 2.6, big]

        def at(x, y):
            t = (y - vp[1]) / (floor_y - vp[1])
            return (vp[0] + (x - vp[0]) * t, y)

        for i, (xa, xb) in enumerate(zip(xs[:-1], xs[1:])):
            for j, (ya, yb) in enumerate(zip(rows[:-1], rows[1:])):
                q = Polygon([at(xa, ya), at(xb, ya), at(xb, yb), at(xa, yb)]).intersection(floor)
                regs.append({"poly": q, "role": "tile_a" if (i + j) % 2 == 0 else "tile_b"})
        # heaven's beam: from the hole, down through the window, onto the open book; its edges land just inside
        # the book's outer corners and it stops behind the pages, so it ends exactly on them
        bk = ctx.T(book)
        bx0, by0, bx1, by1 = bk.bounds
        aim_y = by0 + 0.45
        a_r = np.degrees(np.arctan2(aim_y - hc[1], bx1 - 0.35 - hc[0]))
        a_l = np.degrees(np.arctan2(aim_y - hc[1], bx0 + 0.35 - hc[0]))
        wedge = Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                       for a in np.linspace(a_r, a_l, 12)])
        regs.append({"poly": wedge.intersection(box(-big, -big, big, aim_y + 0.5)), "role": "beam"})
        # the sill projects past the right jamb; at the left it starts behind his back (the left jamb is hidden
        # there too, and a projecting end showed as an unexplained little box)
        regs.append({"poly": box(x0 + 1.0, sill_y, x1 + FW + 0.6, sill_y + SILL_H), "role": "sill"})
        regs = [{"poly": hb.snap(r["poly"]), "role": r["role"]} for r in regs if not r["poly"].is_empty]
        return hb.tidy(regs, fr["avail"].buffer(0.05), min_w=0.9, min_area=0.8)

    def heaven(pane, ctx):
        """The sky through the window: blue."""
        return hb.hatch(pane.buffer(-0.1), 0.4, 0)

    def beam(pane, ctx):
        """Heaven's beam: clear glass with a few rays streaming from the hole."""
        return hb.rays_about(pane.buffer(-0.16), ctx.hole_c, 3.0)

    def page(pane, ctx):
        """A page of the open book: an illuminated border and, on the left page, a small cross (no letters)."""
        inner = pane.buffer(-0.38, join_style="mitre")
        out = [g for g in hb.flat(inner.boundary) if g.length > 0.5] if not inner.is_empty else []
        c = pane.centroid
        if not inner.is_empty and c.x < ctx.T(Point(*BOOK_C)).x:
            cr = inner.buffer(-0.15)
            if not cr.is_empty:
                p = cr.centroid
                out += [LineString([(p.x - 0.3, p.y), (p.x + 0.3, p.y)]), LineString([(p.x, p.y - 0.42), (p.x, p.y + 0.35)])]
        return out

    tex = hb.bird_textures(G)
    tex.update({
        "page": page,
        "lily_white": lambda p, c: [],
        "lily_green": lambda p, c: hb.hatch(p.buffer(-0.08), 0.3, 45),
        "vase": lambda p, c: hb.dots(p.buffer(-0.15), 0.5, 0.07),
        "cushion": lambda p, c: hb.hatch(p.buffer(-0.08), 0.28, 90),
        "wood": lambda p, c: hb.hatch(p.buffer(-0.08), 0.34, -45),
        "wall": lambda p, c: hb.hatch(p.buffer(-0.1), 0.42, 45) + hb.hatch(p.buffer(-0.1), 0.42, -45),
        "stone": lambda p, c: hb.dots(p.buffer(-0.12), 0.5, 0.06),
        "sill": lambda p, c: hb.dots(p.buffer(-0.12), 0.5, 0.06),
        "heaven": heaven, "beam": beam,
        "tile_a": lambda p, c: [],
        "tile_b": lambda p, c: hb.hatch(p.buffer(-0.1), 0.4, 0),
    })
    return Subject(name="gabriel-hummingbird", parts=parts, leads=leads, role_of=role_of,
                   eyes=[G["eye"]],
                   halo=(G["marks"]["head_c"], 3.3 * S), scenery=scenery, sky_rays=0, textures=tex)
