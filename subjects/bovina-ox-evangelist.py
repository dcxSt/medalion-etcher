"""Bovina the Ox - the winged ox of Saint Luke (reverse of bovina-ox).

On her death Bovina was offered the position of Saint Luke's ox, one of the four living creatures around the
throne, a job that came with wings, a halo and a very heavy book, and she has held it ever since.

The evangelist's roundel: the same red-pied ox as on the front (wide pale horns, red head, pale muzzle, tufted
tail, dark cloven hooves), now couchant in the formal pose of the evangelists' beasts - legs folded under her,
facing left, a great nimbus behind her head - holding the closed Gospel book upright between her forehooves:
a jewelled gold cover with a cross, its thick block of leaves showing below. Her great wing rises from her
withers and sweeps up round the collar into the right shoulder of the window (gold coverts along its leading
edge, long white flight feathers, the far wing in shadow beyond its tips). The joke is in her head: the book is
heavy, so she has bowed her head and rests her chin on top of it, eyes shut, weary. Around her is the night of
heaven, dark glass scattered with clear eight-pointed stars (the front is a field at sunrise).

The ox is shared with the front (_bovina_ox_common.py). Design units are mm and the design is pinned at about
1:1 (the builder lands at ~1.01 mm/unit): the wing is drawn on arcs round the collar and the coin's centre, so
keep the placement close to 1:1 if the outline changes (check scripts/audit.py and the wing against the collar).
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.ops import polylabel, unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bovina_ox_common import (angel_wing, hatch, lighten, ox, ox_textures, polys,  # noqa: E402
                               seal_field, seal_slivers, tidy, wing_textures)

from medallion_lib import Subject, tex_dots  # noqa: E402

G = 30.1           # the ground line under her (the sole of her tucked hind hoof), mm
K_EXPECT = 1.0     # the builder's scale for this design (mm per unit), for sizing the sealing leads

# couchant, as the evangelists' beasts lie in the roundels: legs folded under her, head up, facing left, the book
# held upright before her chest between her forehooves; her chin rests on it (it is heavy)
POSE = dict(
    facing=-1,
    head=((9.8, 15.0), -40.0, 1.25, True),
    horn_turn=0.9,
    horn_scale=0.82,
    ear=dict(root=(-0.3, -1.0), tip=(-1.8, -2.9), width=0.85),
    # throat -> dewlap -> chest -> belly on the ground -> round rump; then the back -> withers -> neck -> poll
    under=[(11.2, 20.6), (12.1, 22.0), (12.7, 23.4), (13.1, 25.0), (13.8, 26.8), (15.2, 28.1), (17.6, 28.8),
           (21.0, 28.9), (24.0, 28.4), (26.4, 26.9), (27.7, 24.7), (27.9, 22.4), (27.1, 20.5)],
    over=[(25.5, 19.4), (22.7, 19.0), (19.7, 18.8), (17.1, 18.5), (14.8, 17.7), (12.9, 16.6), (11.2, 15.5)],
    dewlap_line=None,           # (her dewlap is behind the book)
    # red-pied, as on the front: a saddle behind the shoulder and the rump
    patches=[[(16.2, 17.6), (21.4, 17.6), (21.2, 20.4), (19.9, 21.9), (20.3, 23.7), (18.9, 25.3), (17.2, 24.4),
              (16.7, 22.3), (15.3, 21.2), (15.6, 19.4)],
             [(24.6, 18.6), (28.8, 19.0), (28.9, 23.0), (27.6, 23.9), (26.2, 23.1), (24.6, 23.8), (23.4, 22.4),
              (23.9, 20.6)]],
    # the shoulder (round the top of the near foreleg) and the thigh (round the folded hind leg)
    shoulder_line=[(16.1, 17.2), (15.0, 20.4), (14.8, 22.6), (15.3, 24.6), (15.2, 26.6), (14.4, 28.6)],
    thigh_line=[(21.8, 29.6), (21.4, 27.4), (22.2, 25.4), (24.0, 24.2), (26.2, 24.4), (27.8, 25.6), (28.4, 26.6)],
    legs=dict(
        # forelegs reach forward round the book: the far one behind it (its hoof shows at the book's left edge), the
        # near one in front of her chest, its hoof on the book's right edge
        fore_far=dict(joints=[(12.4, 25.4), (10.5, 26.6), (8.6, 26.5), (7.1, 25.6)], widths=[1.4, 1.3, 1.25, 1.2],
                      hoof="auto"),
        fore_near=dict(joints=[(14.5, 23.6), (13.6, 25.5), (12.2, 26.1), (11.1, 25.8)], widths=[2.6, 1.75, 1.4, 1.32],
                       hoof="auto"),
        # hind legs folded under her, the hooves tucked forward under the belly
        hind_far=dict(joints=[(22.4, 28.0), (20.0, 29.1), (17.9, 29.4)], widths=[1.8, 1.4, 1.25], hoof="auto"),
        hind_near=dict(joints=[(24.4, 26.2), (24.0, 28.6), (22.4, 29.6), (20.8, 29.8)], widths=[3.6, 1.8, 1.4, 1.35],
                       hoof="auto"),
    ),
    # the tail curls up over her rump, the tuft at its tip
    tail=dict(cl=[(27.7, 23.6), (29.0, 23.6), (29.9, 22.5), (30.0, 21.0), (29.6, 20.2)], w=0.5,
              tuft=[(29.7, 20.4), (29.2, 19.2), (29.5, 17.9)], tuft_w=[0.5, 1.45, 0.3]),
)

# the closed Gospel book, upright before her chest (centre, width, height, rotation in degrees)
BOOK = (9.0, 23.75, 4.3, 5.2, 6.0)
PAGES = 1.35                     # the thickness of the block of leaves under the front board (it is a heavy book)
FAR_SHIFT = (0.95, -0.55)        # her far wing, behind her: the near one moved this far, showing beyond its tips
HALO_AT, HALO_R = (2.2, 0.3), 5.1   # the nimbus: centre in the head frame (s, h), radius (mm)
HC = np.array([17.5, 8.6])        # the hole (collar centre) and the coin centre, for the wing's arcs
C0 = np.array([17.5, 17.5])
WING_LE = dict(r=8.15, a0=72.0, a1=-19.0)          # leading edge: an arc round the collar (deg, y down)
WING_TIPS = dict(r=13.05, a0=-55.0, a1=-8.0)       # the feather ends: an arc round the coin's centre
WING_ROOT = [(24.6, 18.4), (21.0, 19.0)]           # back along her withers to the leading edge's start
WING_N = 5


def wing_arcs():
    def at(c, r, a):
        a = np.radians(a)
        return tuple(np.asarray(c) + r * np.array([np.cos(a), np.sin(a)]))
    le = [at(HC, WING_LE["r"], a) for a in np.linspace(WING_LE["a0"], WING_LE["a1"], 12)]
    tips = [at(C0, WING_TIPS["r"], a) for a in np.linspace(WING_TIPS["a0"], WING_TIPS["a1"], WING_N + 1)]
    valleys = [le[-1]] + tips[1:] + [WING_ROOT[0]]
    # the coverts: a band along the leading edge, its scalloped edge 1.5 mm out from it
    cov = [at(HC, WING_LE["r"] + 1.5 + 0.45 * (1 - t), a) for t, a in
           zip(np.linspace(0, 1, 7), np.linspace(WING_LE["a1"] + 8, WING_LE["a0"] - 6, 7))]
    # the coverts' edge runs on to the wing's root, so the band is closed off from the feathers by a lead
    r0, r1 = np.asarray(WING_ROOT[1]), np.asarray(le[0])
    cov.append(tuple(r0 + (r1 - r0) * 0.45))
    return dict(le=le, valleys=valleys, root=WING_ROOT[1:], cov=cov, depth=-0.85, cov_depth=-0.38, sweep=0.15,
                rake=-3.8, skip=1)


WING = wing_arcs()


def book_shape():
    cx, cy, w, h, rot = BOOK

    def place(g):
        return affinity.translate(affinity.rotate(g, rot, origin=(0, 0)), cx, cy)
    cover = place(box(-w / 2, -h / 2, w / 2, h / 2).buffer(0.25, 8).buffer(-0.25, 8))
    # the leaves: the edges of a thick block of pages under the front board
    pages = place(box(-w / 2 + 0.3, h / 2 - 0.05, w / 2 - 0.1, h / 2 + PAGES))
    # a cross on the cover, with a jewel where its arms meet
    cr = unary_union([box(-0.5, -h / 2 + 1.0, 0.5, h / 2 - 1.0), box(-w / 2 + 1.0, -1.25, w / 2 - 1.0, -0.25)])
    cross = place(cr)
    jewel_c = np.array(place(Point(0.0, -0.75)).coords[0])
    corners = [np.array(place(Point(sx * (w / 2 - 0.65), sy * (h / 2 - 0.65))).coords[0])
               for sx in (-1, 1) for sy in (-1, 1)]
    return cover, cross, jewel_c, corners, pages


def build(style):
    O = ox(POSE)
    cover, cross, jewel_c, corners, pages = book_shape()
    head = O["head_z"].buffer(0.05)
    near_leg = O["legs"]["fore_near"]
    # the book: in front of her chest and the far foreleg, behind her chin and her near hoof
    in_front = unary_union([head, O["muzzle_z"].buffer(0.05), near_leg])
    book = cover.difference(in_front)
    book = max(polys(book), key=lambda g: g.area)
    pages = pages.difference(in_front).difference(cover)
    # the cross sits whole in the part of the cover she leaves showing (never cut: a cut cross reads as a letter)
    free = book.buffer(-0.75)
    pole = np.array(polylabel(free, 0.02).coords[0])
    cx0 = np.array(cross.centroid.coords[0])
    cross = affinity.translate(cross, *(pole - cx0))
    for f in np.linspace(1.0, 0.3, 36):
        cr = affinity.scale(cross, f, f, origin=tuple(pole))
        if free.contains(cr):
            break
    cross, cross_f = cr, f
    jewel_c = pole + (jewel_c - cx0) * cross_f
    corners = [c for c in corners if book.buffer(-0.3).contains(Point(*c))]
    W = angel_wing(**WING)
    wing = W["wing"]

    parts = list(O["parts"]) + [book, pages, wing]
    leads = list(O["leads"])
    # the far foreleg is behind the book: drop its edges there
    whole_book = unary_union([book, pages])
    leads = [l.difference(whole_book.buffer(-0.02)) for l in leads]
    leads += [book.boundary.difference(in_front.buffer(-0.02)), pages.boundary.difference(in_front.buffer(-0.02)),
              cross.boundary]
    leads += [wing.boundary.difference(book.buffer(-0.02)), W["cov_edge"].intersection(wing)]
    leads += [l.intersection(wing) for l in W["partings"]]
    leads = [l.difference(wing.buffer(-0.02)) if i < len(O["leads"]) else l for i, l in enumerate(leads)]
    # hairlines of glass where two leads run close (the jaw over the book's top edge): sealed with lead
    leads += seal_slivers(unary_union(parts), leads, scale=K_EXPECT, min_w=0.45, min_area=1e-5)

    def role_of(pt, pane):
        if W["coverts"].buffer(0.02).contains(pt):
            return "coverts"
        if wing.buffer(0.02).contains(pt):
            return "feather"
        if cross.buffer(0.02).contains(pt):
            return "book_cross"
        if book.buffer(0.02).contains(pt):
            return "book"
        if pages.buffer(0.02).contains(pt):
            return "pages"
        return O["role"](pt)

    far_wing = affinity.translate(wing, *FAR_SHIFT)

    def scenery(ctx, fr):
        T = ctx.T
        regs = [{"poly": Point(17.5, 17.5).buffer(20), "role": "heaven"}]
        # (kept a pane's width off the rim, where its tongues would only leave crumbs)
        regs.append({"poly": T(far_wing).difference(Point(17.5, 17.5).buffer(15.055, 128).exterior.buffer(1.1)),
                     "role": "feather_far"})
        regs = tidy(regs, fr["avail"], min_w=1.05, hard=("feather_far",))
        return regs + seal_field(fr["avail"])

    def star(c, r, n=8, inner=0.42, rot=0.0):
        pts = []
        for i in range(2 * n):
            a = rot + np.pi * i / n - np.pi / 2
            rr = r if i % 2 == 0 else r * inner
            pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
        return Polygon(pts)

    # candidate stars: a jittered grid in random order; each pane keeps those that fit, never too close together
    rng = np.random.default_rng(7)
    cands = []
    for j, gy in enumerate(np.arange(2.0, 34.0, 1.05)):
        for gx in np.arange(1.5 + (0.52 if j % 2 else 0.0), 34.0, 1.05):
            cands.append((np.array([gx, gy]) + rng.uniform(-0.3, 0.3, 2), rng.choice([0.45, 0.6, 0.8], p=[0.45, 0.35, 0.2])))
    cands = [cands[i] for i in rng.permutation(len(cands))]
    placed_by_build = {}

    def t_heaven(pane, ctx):
        """The night of heaven: dark glass (cross-hatched), scattered with clear eight-pointed stars."""
        inner = pane.buffer(-0.28)
        placed = placed_by_build.setdefault(id(ctx), [])     # (a fresh sky for every build)
        out, holes = [], []
        for c, r in cands:
            if any(np.hypot(*(c - q)) < 1.95 for q in placed):
                continue
            st = star(c, r)
            if not inner.contains(st):
                continue
            placed.append(c)
            out.append(st.exterior)
            holes.append(st.buffer(0.18, join_style=2))
        reg = pane.buffer(-0.1)
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.42, 45) + hatch(reg, 0.42, -45)

    tex = ox_textures(O, facing=-1)
    tex.update(wing_textures(lambda ctx: ctx.T(W["cov_edge"])))
    tex.update({"heaven": t_heaven,
                "feather_far": lambda p, c: hatch(p.buffer(-0.08), 0.34, 120),
                "book": lambda p, c: tex_dots(p, 0.5, 0.075), "book_cross": lambda p, c: [],     # a gold cover
                "pages": lambda p, c: hatch(p.buffer(-0.08), 0.2, BOOK[4]),
                "seal": lambda p, c: []})
    hc = np.array(O["H"](*HALO_AT))
    return lighten(Subject(
        name="bovina-ox-evangelist",
        parts=parts,
        leads=leads,
        role_of=role_of,
        # her eye shut under a heavy lid (three strokes, so it etches bold)
        details=O["details"] + [affinity.translate(O["shut"], dx, dy) for dx, dy in ((0, 0), (0.05, 0.04), (-0.05, 0.04))],
        eyes=[(tuple(jewel_c), 0.28)] + [(tuple(c), 0.2) for c in corners],      # the jewel and the corner bosses
        halo=(tuple(hc), HALO_R),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    ), scenery=False)
