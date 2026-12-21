"""Agnes the Lamb - Agnus Dei (Revelation 5). Reverse of agnes-lamb.

Agnes went on to be the model for every Lamb of God in every rose window in Christendom, posing
for nine centuries of glaziers with a banner tucked under her foreleg, standing on a book she was
not allowed to eat.

The classic roundel: the Lamb (the same Agnes as the front, from _agnes_lamb_common.py, mirrored to
face left as in heraldry) stands on the closed book with its seven seals, head raised, a cross-nimbus
behind her head. Her raised near foreleg is hooked round the staff of the victory banner: a cross on
top and a swallow-tailed pennant with a red cross. Radiance pours out from behind her in long rays
to the rim (the front has a dusk landscape instead). The book is seen from its fore-edge: two leather
boards, the leaves between them, and the seven wax seals across the leaves, each stamped with a cross
like the little crosses in the border; a silk bookmark hangs out of it. The one joke: a neat bite is
missing from the corner of the book.

Design units are about mm on the medallion (the builder lands at ~1.03 mm/unit); the lamb is built
facing right in its own frame and placed (mirrored) by PLACE. Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _agnes_lamb_common import (hatch, lamb, lamb_textures, lighten, outline_inside, place,  # noqa: E402
                                seal_slivers, solid, tidy)

from medallion_lib import Subject, catmull, curve, polys, tex_cross, tex_dots  # noqa: E402

POSE = dict(
    head=((13.5, -10.0), 22.0, 1.2),
    ear=(176.0, 2.35, 1.15),
    close=0.06,
    tufts=[
        [(12.7, -9.1, 1.8)],
        [(2.0, -8.6, 1.8), (5.4, -8.85, 1.92), (8.9, -8.8, 1.92)],
        [(0.15, -6.7, 1.65), (3.6, -6.85, 1.95), (7.1, -6.95, 1.95), (10.45, -6.9, 1.9)],
        [(2.4, -4.95, 1.75, -3.8), (5.75, -5.0, 1.8, -3.72), (9.1, -5.05, 1.75, -3.85)],
    ],
    legs={
        # the near foreleg is raised and bent, its hoof hooked round the banner's staff
        "fore_near": {"joints": [(10.4, -5.4), (11.6, -5.2), (12.7, -4.9), (13.25, -4.0), (13.15, -3.2)],
                      "widths": [1.55, 1.3, 1.28, 1.0, 1.0], "hoof": (13.05, -2.5, 1.3, 0.95, -8)},
        "fore_far": {"joints": [(9.9, -5.3), (10.0, -3.1), (10.1, -2.0), (10.15, -0.9), (10.2, -0.5)],
                     "widths": [1.45, 1.2, 1.2, 0.97, 0.97], "hoof": (10.35, 0.0, 1.3, 0.95, 0)},
        "hind_near": {"joints": [(2.0, -5.3), (1.5, -3.5), (1.25, -2.2), (1.45, -1.0), (1.6, -0.5)],
                      "widths": [1.8, 1.35, 1.15, 0.98, 0.98], "hoof": (1.8, 0.0, 1.3, 0.95, 0)},
        "hind_far": {"joints": [(4.0, -5.3), (3.5, -3.5), (3.25, -2.2), (3.45, -1.0), (3.6, -0.5)],
                     "widths": [1.7, 1.3, 1.1, 0.95, 0.95], "hoof": (3.8, 0.0, 1.3, 0.95, 0)},
    },
    tail=[(-0.5, -7.7), (-1.7, -7.45), (-2.45, -6.4), (-2.4, -5.0), (-1.75, -4.25), (-0.95, -4.6), (-0.55, -5.9)],
    eye="open",
)

BOOK_TOP = 26.6                       # the top of the book, where her hooves stand
PLACE = dict(k=0.95, off=(12.3, BOOK_TOP), mirror_x=17.5)
RC = np.array([17.5, 21.5])           # the centre of the radiance (mm)


def make_book():
    """The closed book lying flat, seen from its fore-edge: two leather boards with rounded corners and the
    leaves between them, and seven round wax seals across the leaves, each spanning them from board to board
    (so the leaves split into clean panes between the seals). Two big round tooth marks take a bite out of the
    top board's far corner. Returns a dict of shapes and leads."""
    T = BOOK_TOP
    BT = 0.8                           # board thickness
    X0, X1 = 11.0, 24.6
    SR = 0.5                           # the seals' radius
    PB, PE = T + BT, T + BT + 2 * SR   # the leaves
    BE = PE + BT                       # the bottom of the book
    r, rb = 0.25, 0.6                  # top and bottom corner radii

    def arc(cx, cy, rr, a0, a1, n=8):
        return [(cx + rr * np.cos(t), cy + rr * np.sin(t)) for t in np.linspace(np.radians(a0), np.radians(a1), n)]
    outline = (arc(X0 + r, T + r, r, 180, 270) + arc(X1 - r, T + r, r, 270, 360) +
               arc(X1 - rb, BE - rb, rb, 0, 90) + arc(X0 + rb, BE - rb, rb, 90, 180))
    book = Polygon(outline).buffer(0)
    leaves = Polygon([(X0, PB), (X1, PB), (X1, PE), (X0, PE)])
    bite = unary_union([Point(X1 - 0.9, T - 0.25).buffer(0.95, 64), Point(X1 + 0.05, T + 0.85).buffer(0.95, 64)])
    book = max(polys(book.difference(bite)), key=lambda g: g.area)          # no crumbs left at the corner
    leads = [LineString([(X0 - 1, PB), (X1 + 1, PB)]), LineString([(X0 - 1, PE), (X1 + 1, PE)])]
    g = (X1 - X0 - 14 * SR) / 8                                           # 7 seals and 8 equal gaps
    centres = [(X0 + g + SR + i * (2 * SR + g), (PB + PE) / 2) for i in range(7)]
    seals = [Point(*c).buffer(SR, 48) for c in centres]
    return dict(book=book, leaves=leaves, leads=leads, seals=seals, centres=centres, X0=X0, X1=X1, PB=PB, PE=PE,
                BE=BE)


def build(style):
    L = place(lamb(POSE), **PLACE)
    lamb_sil = L["sil"]

    # ---------------- the book with seven seals ----------------
    BK = make_book()
    book, seals = BK["book"], BK["seals"]
    seal_u = unary_union(seals)

    # ---------------- the victory banner: staff, cross, swallow-tailed pennant ----------------
    st0, st1 = np.array([11.62, BOOK_TOP + 0.02]), np.array([8.52, 9.65])
    staff = LineString([st0, st1]).buffer(0.48, 16, cap_style="flat")
    cx, cy = 8.5, 8.75
    cross = unary_union([Polygon([(cx - 0.42, cy - 0.95), (cx + 0.42, cy - 0.95), (cx + 0.42, cy + 1.05), (cx - 0.42, cy + 1.05)]),
                         Polygon([(cx - 0.95, cy - 0.35), (cx + 0.95, cy - 0.35), (cx + 0.95, cy + 0.38), (cx - 0.95, cy + 0.38)])])
    top = curve([(8.35, 10.15), (7.2, 10.2), (6.0, 10.55), (5.0, 11.0)], n=8)
    bot = curve([(4.35, 12.9), (5.6, 13.15), (6.9, 13.2), (8.35, 13.4)], n=8)
    pennant = Polygon(list(top.coords) + [(6.0, 11.95)] + list(bot.coords)).buffer(0).difference(staff)

    # ---------------- the cross-nimbus: the frame's halo, with the cross left clear in its rays (see glory) ----------------
    hc = np.array(L["Hp"](2.0, 0.3))
    HR = 3.9

    # ---------------- a silk bookmark: out between the leaves and the bottom board (between the 4th and 5th
    # seals), over the board's edge, hanging to a point ----------------
    bx = (BK["centres"][3][0] + BK["centres"][4][0]) / 2
    side = [np.array(p) for p in catmull([(bx, BK["PE"]), (bx + 0.05, BK["BE"] + 0.25), (bx + 0.3, 30.2),
                                          (bx + 0.15, 31.1)], n=12)]
    lft, rgt = [], []
    for i, p in enumerate(side):
        t = side[min(i + 1, len(side) - 1)] - side[max(i - 1, 0)]
        n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
        lft.append(tuple(p + n * 0.42)); rgt.append(tuple(p - n * 0.42))
    ribbon = Polygon(lft + [tuple(side[-1] + np.array([0.0, 0.55]))] + rgt[::-1]).buffer(0)

    parts = L["parts"] + [book, staff, cross, pennant, ribbon] + seals
    other = [staff.exterior, pennant.exterior, cross.exterior.difference(staff.buffer(-0.02)), ribbon.exterior]
    other += [g.intersection(book).difference(seal_u.buffer(-0.02)).difference(ribbon.buffer(-0.02)) for g in BK["leads"]]
    other += [s.exterior for s in seals]
    leads = list(L["leads"]) + [g.difference(lamb_sil.buffer(-0.02)) for g in other]
    leads.append(outline_inside(L, parts))
    leads += seal_slivers(unary_union(parts), leads)

    def role_of(pt, pane):
        if lamb_sil.contains(pt):
            return L["role"](pt)
        if cross.buffer(0.02).contains(pt):
            return "gold"
        if pennant.buffer(0.02).contains(pt):
            return "pennant"
        if staff.buffer(0.02).contains(pt):
            return "staff"
        if seal_u.buffer(0.02).contains(pt):
            return "seal"
        if ribbon.buffer(0.02).contains(pt) and not BK["leaves"].contains(pt):
            return "ribbon"
        if book.buffer(0.02).contains(pt):
            return "pages" if BK["leaves"].buffer(0.02).contains(pt) else "board"
        return "clear"

    # ---------------- radiance from behind the Lamb (mm) ----------------
    def scenery(ctx, fr):
        regs = []
        n = 28
        ph = np.radians(-90.0) + np.pi / n
        for i in range(n):
            a0, a1 = ph + 2 * np.pi * i / n, ph + 2 * np.pi * (i + 1) / n
            regs.append({"poly": Polygon([tuple(RC), tuple(RC + 40 * np.array([np.cos(a0), np.sin(a0)])),
                                          tuple(RC + 40 * np.array([np.cos(a1), np.sin(a1)]))]),
                         "role": "ray" if i % 2 == 0 else "sky_b"})
        return tidy(regs, fr["avail"])

    # ---------------- painted glass (mm) ----------------
    def ray(pane, ctx):
        """Light: fine streaks running straight out from behind her."""
        reg = pane.buffer(-0.12)
        return [LineString([RC, RC + np.array([np.cos(a), np.sin(a)]) * 40]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, 220, endpoint=False)]

    def pages(pane, ctx):
        """The leaves: close level lines."""
        return hatch(pane.buffer(-0.1), 0.22, 0)

    def board(pane, ctx):
        """Leather boards."""
        return hatch(pane.buffer(-0.07), 0.3, 45)

    def seal(pane, ctx):
        """Wax stamped with a cross pattee, like the little crosses in the border."""
        return [l for l in tex_cross(pane, 0.62) if l.length > 0.05]

    def pennant_t(pane, ctx):
        """White silk with a bold red cross near the hoist."""
        c = np.array([6.75, 11.7])
        cr = unary_union([Polygon([(c[0] - 0.26, c[1] - 0.95), (c[0] + 0.26, c[1] - 0.95), (c[0] + 0.26, c[1] + 0.95), (c[0] - 0.26, c[1] + 0.95)]),
                          Polygon([(c[0] - 0.85, c[1] - 0.26), (c[0] + 0.85, c[1] - 0.26), (c[0] + 0.85, c[1] + 0.26), (c[0] - 0.85, c[1] + 0.26)])])
        return solid(cr.intersection(pane.buffer(-0.12)))

    def glory(pane, ctx):
        """The nimbus's inner glass: rays of light, left clear along the four arms of a cross."""
        c = ctx.Tp([hc])[0]
        reg = pane.buffer(-0.08)
        arms = [0.0, 90.0, 180.0, 270.0]
        out = []
        for a in np.arange(0, 360, 3.6):
            if min(abs((a - x + 180) % 360 - 180) for x in arms) < 15:
                continue
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out.append(LineString([c, c + d * 12]).intersection(reg))
        return [g for g in out if not g.is_empty]

    tex = lamb_textures(-1)
    tex.update({"ray": ray, "pages": pages, "board": board, "seal": seal, "pennant": pennant_t, "glory": glory,
                "ribbon": lambda pane, ctx: hatch(pane.buffer(-0.05), 0.22, 90),
                "staff": lambda pane, ctx: tex_dots(pane, 0.5, 0.075, inset=0.16)})   # gilt: a row of beads

    return lighten(Subject(
        name="agnes-lamb-seals",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=L["details"],
        eyes=L["eyes"],
        halo=(tuple(hc), HR),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    ))
