"""Lazarus the Axolotl - the pool of Bethesda (John 5:2-4). Front of the coin.

"Now there is at Jerusalem by the sheep market a pool, which is called in the Hebrew tongue Bethesda, having
five porches ... For an angel went down at a certain season into the pool, and troubled the water: whosoever
then first after the troubling of the water stepped in was made whole."  Lazarus lived in the pool, so he was
first in every time, and still is (which is why axolotls can regrow anything they lose).

The hole is heaven: the angel is hidden in it, and only its two great wings show, spread down the rim on either
side (gold coverts along the rim, white quilled flight feathers), over a plain blue sky. Across the far side of
the pool stands the portico, an ashlar wall pierced by the five porches - each a pair of round-headed openings,
dark inside - running from ring to ring behind him. The pool fills the lower half, troubled: a whirlpool of
broken spiral ripples turning round under him. Lazarus swims across it, first in, the frontal face with its
wide smile and level, half-shut eyes turned to us (pleased with himself), the six red gill fronds fanned out
round his head like a crown with his nimbus between them, the long finned tail lifting behind him on the left.

Lazarus is shared with the reverse (_lazarus_axolotl_common.py), there mirrored. Design units are mm on the
medallion. Lazarus is the only subject part, and he pins the builder's placement at about 1:1 (his tail tip and
his right fronds reach the ring; check the printed placement if he changes). Everything else is scenery: the
portico and the pool go through ctx.T so they stay registered to him; the wings are drawn on the frame in mm
(they belong to the rim, not to him). Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _lazarus_axolotl_common import (axolotl, axolotl_role, axolotl_textures, catmull, dots, flat,  # noqa: E402
                                     fringe, halo_of, hatch, place, polys)
from medallion_lib import Subject  # noqa: E402

C0 = np.array([17.5, 17.5])

HS, HX, HY = 0.858, 22.59, 23.34                  # Lazarus ("rise" pose, head on the right): scale, local origin
WALL_TOP, FLOOR = 16.95, 20.45                    # the portico's wall: its top; the porches' floor = the pool's far rim
ARCH_R, ARCH_SPRING, PAIR_DX = 1.0, 18.75, 1.32   # each porch: two round-headed openings either side of a column
BAYS = [6.35, 12.3, 18.25, 24.2, 30.15]           # the five porches: the centre of each pair of openings
SW_C = (17.0, 27.6)                               # the eye of the swirl, under his belly


def arc_pt(a_deg, r, c=C0):
    a = np.radians(a_deg)
    return tuple(np.asarray(c) + r * np.array([np.cos(a), np.sin(a)]))


def angel_wing(le, valleys, root, cov, depth=1.0, cov_depth=0.5, sweep=0.25, rake=1.3, skip=1):
    """A great wing (after _barnabas_donkey_common.py): leading edge `le`, trailing edge of round-ended flight
    feathers between `valleys`, coverts along the leading edge, partings from each valley to the coverts."""
    lec = [tuple(p) for p in catmull(le, n=14)]
    L = LineString(lec)
    te = fringe(valleys, depth, sweep=sweep)
    wing = Polygon(lec + te + [tuple(p) for p in root]).buffer(0).buffer(0.12).buffer(-0.12)
    ce = fringe(cov, cov_depth, n=10, sweep=0.2)
    coverts = max(polys(Polygon(lec + ce).buffer(0).intersection(wing)), key=lambda g: g.area)
    partings = []
    ext = wing.exterior
    for v in valleys[skip:-1]:
        v = np.array(ext.interpolate(ext.project(Point(*v))).coords[0])
        q = np.array(L.interpolate(max(L.project(Point(*v)) + rake, 0.0)).coords[0])
        mid = (v + q) / 2
        d = q - v
        bow = np.array([d[1], -d[0]]) / np.linalg.norm(d) * 0.25
        ln = LineString(catmull([tuple(v - d / np.linalg.norm(d) * 0.12), tuple(mid + bow), tuple(q)], n=8))
        partings.append(ln.difference(coverts.buffer(-0.05)))
    return dict(wing=wing, coverts=coverts, partings=partings, cov_edge=LineString(ce))


def rim_wing(a_root, a_tip, lead=15.4, cov=13.4, r_tips=None, n=6, depth=1.0, cov_depth=0.42, rake=-3.0):
    """A wing whose leading edge runs round the rim just outside the ring (the frame clips it), from a_root to
    a_tip (page degrees round the coin's centre), its flight feathers pointing in; r_tips(t) is the radius of the
    feather ends from the root (t = 0) to the tip (t = 1)."""
    sg = np.sign(a_tip - a_root)
    le = [arc_pt(a, lead) for a in np.linspace(a_root, a_tip, 14)]
    valleys = [arc_pt(a_root + (a_tip - a_root) * t, r_tips(t)) for t in np.linspace(1.0, 0.0, n + 1)]
    valleys[0] = arc_pt(a_tip + 0.5 * sg, lead - 0.2)
    cv = [arc_pt(a_root + (a_tip - a_root) * t, cov + (lead - cov) * 0.45 * t ** 2) for t in np.linspace(0.93, 0.0, n + 2)]
    return angel_wing(le=le, valleys=valleys, root=[arc_pt(a_root, lead)], cov=cv,
                      depth=depth, cov_depth=cov_depth, sweep=0.2, rake=rake, skip=1)


def build(style):
    A = place(axolotl("rise"), HS, HX, HY)
    hero = A["sil"]
    HALO_C, HALO_R = halo_of(A)

    # ---------------- the portico's porches: pairs of round-headed openings. Where Lazarus swims in front of it
    # the wall is left plain (no opening half hidden by his fronds or his nimbus) ----------------
    th = np.linspace(0, np.pi, 40)
    openings = []
    for x in BAYS:
        for dx in (-PAIR_DX, PAIR_DX):
            cx = x + dx
            openings.append(Polygon([(cx + ARCH_R, FLOOR + 0.3)]
                                    + [(cx + ARCH_R * np.cos(t), ARCH_SPRING - ARCH_R * np.sin(t)) for t in th]
                                    + [(cx - ARCH_R, FLOOR + 0.3)]))
    near_him = unary_union([hero.buffer(0.45), Point(*HALO_C).buffer(HALO_R + 0.45, 128)])
    openings = [o for o in openings if not o.intersects(near_him)]

    # ---------------- the angel's two wings, on the frame (mm): the right one along the rim from the water's
    # edge up to the top of the hole, the left one its mirror ----------------
    r_tips = lambda t: float(np.interp(t, [0, 0.5, 1.0], [12.6, 11.2, 13.6]))
    W2 = rim_wing(a_root=12.0, a_tip=-77.0, r_tips=r_tips, n=7, depth=0.85)
    mir = lambda g: affinity.scale(g, -1, 1, origin=(17.5, 0))
    W1 = {k: ([mir(x) for x in v] if isinstance(v, list) else mir(v)) for k, v in W2.items()}
    WINGS = (W1, W2)
    cov_edges = unary_union([W["cov_edge"] for W in WINGS])

    def role_of(pt, pane):
        return axolotl_role(A, pt) or "clear"

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        regs = [{"poly": box(-5, -5, 40, 40), "role": "sky"}]               # one plain blue sky
        for W in WINGS:                                                        # the wings, from behind the hole
            regs.append({"poly": W["wing"], "role": "feather", "leads": [W["cov_edge"]] + W["partings"]})
            regs.append({"poly": W["coverts"], "role": "coverts"})
        # the portico in front of the wings (with a bold outline, like the subject's), and its porches - only those
        # clear of the ring
        regs.append({"poly": T(box(-5, WALL_TOP, 40, FLOOR)), "role": "stone", "lead_mm": 0.45})
        inner = fr["field"].buffer(-0.55)
        for o in openings:
            if inner.contains(T(o).intersection(T(box(-5, 0, 40, FLOOR)))):
                regs.append({"poly": T(o), "role": "porch"})
        regs.append({"poly": T(box(-5, FLOOR, 40, 40)), "role": "water"})     # the pool, troubled
        return regs

    # ---------------- painted glass (mm) ----------------
    def water(pane, ctx):
        """Troubled water: three spiral arms whirling out from the eye of the swirl (flattened by the view), each
        drawn as a run of arcs broken by short gaps."""
        reg = pane.buffer(-0.14)
        c = ctx.Tp([SW_C])[0]
        out = []
        for k in range(3):
            th_ = np.linspace(0.9, 9.0 * np.pi, 3600)
            rr = 0.6 + 0.6 * th_
            ang = -th_ + k * 2 * np.pi / 3
            pts = np.c_[c[0] + rr * np.cos(ang), c[1] + 0.44 * rr * np.sin(ang)]
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
            keep = (s + 1.3 * k) % 3.7 < 3.2                                   # runs of 3.2 mm, gaps of 0.5 mm
            start = None
            for i, kk in enumerate(keep):
                if kk and start is None:
                    start = i
                if (not kk or i == len(keep) - 1) and start is not None:
                    if i - start > 2:
                        out += flat(LineString(pts[start:i]).intersection(reg))
                    start = None
        return [g for g in out if g.length > 0.3]

    def feather(pane, ctx):
        """A white flight feather (after barnabas-donkey.py): a quill down its middle, from the coverts toward its
        round end."""
        ring = np.asarray(pane.exterior.coords)
        d = np.array([cov_edges.distance(Point(*q)) for q in ring])
        tip_p = ring[np.argmax(d)]
        root_pts = ring[d < d.min() + 0.25]
        root_p = root_pts.mean(axis=0) if len(root_pts) else ring[np.argmin(d)]
        v = tip_p - root_p
        L = np.linalg.norm(v)
        if L < 1.2:
            return []
        v /= L
        return flat(LineString([tuple(root_p + v * 0.35), tuple(tip_p - v * 0.6)]).intersection(pane.buffer(-0.2)))

    def masonry(pane, ctx):
        """The portico's wall: courses of ashlar, every other course's joints staggered."""
        reg = pane.buffer(-0.12)
        x0, x1 = pane.bounds[0], pane.bounds[2]
        top, floor = ctx.Tp([(0, WALL_TOP), (0, FLOOR)])[:, 1]
        ys = np.arange(top + 0.95, floor - 0.3, 0.95)
        out = []
        for y in ys:
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
        for j, (ya, yb) in enumerate(zip(np.r_[top, ys], np.r_[ys, floor])):
            for x in np.arange(-1.0 + (0.9 if j % 2 else 0.0), 36, 1.8):
                out += flat(LineString([(x, ya), (x, yb)]).intersection(reg))
        return [g for g in out if g.length > 0.2]

    tex = axolotl_textures(A)
    tex.update({
        "sky": lambda p, c: hatch(p.buffer(-0.1), 0.45, 0),
        "feather": feather,
        "coverts": lambda p, c: dots(p, 0.5, 0.075, 0.14),
        "stone": masonry,
        "porch": lambda p, c: hatch(p.buffer(-0.08), 0.32, 45) + hatch(p.buffer(-0.08), 0.32, -45),
        "water": water,
    })

    return Subject(
        name="lazarus-axolotl",
        parts=[hero],
        leads=list(A["leads"]) + [A["smile"]],
        role_of=role_of,
        halo=(HALO_C, HALO_R),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
