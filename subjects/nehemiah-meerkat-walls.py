"""Nehemiah the Meerkat - rebuilding the walls (Nehemiah 4:17). Reverse of nehemiah-meerkat.

"They which builded on the wall... every one with one of his hands wrought in the work, and with the
other hand held a weapon." Nehemiah organised his whole family into shifts, every one of them building
with a trowel in one paw and a sword at the belt, and the wall was finished in fifty-two days.

Broad day at the building site. Nehemiah (the shared meerkat of _nehemiah_meerkat_common.py), haloed and
drawn bigger than his family, stands in the gateway he is building, trowel in paw, sword at his belt:
the gate's arch has been begun from both sides and its crown is still open, so his halo shows in the
gap. On the wall to the left one of his family spreads mortar and sets the next block; below, another
carries a stone to the gate; on the low new courses to the right a third cannot help it and stands
sentinel, bolt upright with its paws up and a trowel still in one of them. Every one of them wears a belt
with a small sword. In front stand the tub of mortar, a trowel stuck in it, and spare blocks.
The sky is a sunburst from the hole.

Design units are mm on the medallion, laid out at about 1:1; the wall, the gate and the ground are
scenery drawn through ctx.T, so they stay registered to the figures. y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nehemiah_meerkat_common import (TAIL_SHORT, Mk, blade, clean, dashes, fan_angles, hatch, smooth,  # noqa: E402
                                      solid, solid_leads, tidy, wedge)

from medallion_lib import Subject, flat  # noqa: E402

GY = 28.9                                   # the ground
GX, SY, R_IN, R_OUT = 17.5, 22.2, 4.15, 5.45  # the gate: axis, springing line, arch radii
PIER = 1.35                                 # pier width
WL = 21.3                                   # top of the wall left of the gate
WR = 22.2                                   # top of the new courses right of the gate (lower: not built up yet)
# the arch is built further up on the right than on the left, and its crown is still open
LAID_R = (0.0, 66.0, 3)                     # arch stones laid on the right: from, to (degrees up from the springing), count
LAID_L = (142.0, 180.0, 2)                  # ... and on the left
SMALL = 0.62                                # Nehemiah's family, drawn smaller than him
ARMS = [1.05 / SMALL, 1.0 / SMALL, 0.95 / SMALL]   # their forelegs: ~1 mm on the coin (Mk scales widths by s),
#                                                    wide enough to keep a real pane of glass inside the lead
SENTINEL = [(-0.1, -7.9), (1.2, -7.25), (1.95, -6.95), (2.1, -6.3)]   # a paw held up, dangling


# ---------------------------------------------------------------------------------------------
# tools of the trade
# ---------------------------------------------------------------------------------------------
def sword_belt(M, y_belt=-4.55, x0=-0.45):
    """A belt round the waist and a small sword hanging from it at the hip: a cross-hilt standing up
    in front of the belt, the scabbard down and back so its tip shows past the haunch.
    Returns (sword polygon, belt leads). The two belt leads lie 0.24 mm apart, so they merge solid."""
    s = M.s
    ws = 0.3
    # (the scabbard hangs inside the outline: where it crossed the haunch it cut slivers)
    scab = blade(M.P([(x0, y_belt + 0.1), (x0 - 0.55, y_belt + 1.3), (x0 - 0.95, y_belt + 2.45)]), [ws, ws, ws * 0.85], n=6)
    a = np.array(M.P([(x0, y_belt + 0.1)])[0]); b = np.array(M.P([(x0 - 0.95, y_belt + 2.45)])[0])
    d = (a - b) / np.linalg.norm(a - b); nv = np.array([-d[1], d[0]])
    g0 = a + d * 0.05
    guard = LineString([tuple(g0 + nv * max(0.62 * s, 0.5)), tuple(g0 - nv * max(0.62 * s, 0.5))]).buffer(0.15)
    grip_end = g0 + d * max(0.95 * s, 0.75)
    grip = LineString([tuple(g0), tuple(grip_end)]).buffer(0.14)
    pommel = Point(*(grip_end + d * 0.1)).buffer(0.2, 16)
    sword = clean(unary_union([scab, guard, grip, pommel]))
    belt = [LineString(M.P([(-3, y_belt - 0.12 / s), (3, y_belt - 0.12 / s)])),
            LineString(M.P([(-3, y_belt + 0.12 / s), (3, y_belt + 0.12 / s)]))]
    return sword, belt


def trowel(handle, direction, length, width):
    """A pointing trowel held by its handle at `handle` (mm), the blade pointing along `direction`
    (degrees, y down): a short round handle, a cranked shank and a kite-shaped blade.
    Returns (handle+shank, blade)."""
    a = np.radians(direction)
    d = np.array([np.cos(a), np.sin(a)]); nv = np.array([-d[1], d[0]])
    h0 = np.asarray(handle, float)
    hd = LineString([tuple(h0 - d * 0.45), tuple(h0 + d * 0.35)]).buffer(0.2)
    heel = h0 + d * 0.45 - nv * 0.32                      # the crank drops the blade below the handle's line
    shank = LineString([tuple(h0 + d * 0.3), tuple(heel)]).buffer(0.1)
    tip = heel + d * length
    blade_ = Polygon([tuple(heel - nv * 0.05), tuple(heel + d * length * 0.32 + nv * width / 2),
                      tuple(tip), tuple(heel + d * length * 0.32 - nv * width / 2)]).buffer(0)
    return clean(unary_union([hd, shank])), blade_


def arc_band(r0, r1, a0, a1, n=48):
    th = np.radians(np.linspace(a0, a1, n))
    outer = [(GX + r1 * np.cos(t), SY - r1 * np.sin(t)) for t in th]
    inner = [(GX + r0 * np.cos(t), SY - r0 * np.sin(t)) for t in th[::-1]]
    return Polygon(outer + inner).buffer(0)


def build(style):
    # ------------------------------------------------------------------ the family
    SM = dict(tail=TAIL_SHORT, tail_tip=0.0, thigh=False, belly=False, jaw=False)   # the small ones: plain, all fur

    # Nehemiah in the gateway, facing left, his trowel held up in front of him
    NX, NS = 18.55, 1.0
    N0 = Mk(NX, GY, NS, mirror=True)
    nh = np.array(N0.P([(2.7, -7.15)])[0])
    n_tr, n_bl = trowel(nh, -128, 2.0, 1.2)                 # held up from his chest, pointing at the open arch
    gN = N0.local(nh)
    N = Mk(NX, GY, NS, mirror=True,
           fore=[([(0.05, -6.95), (1.6, -6.75), (gN[0] - 0.15, gN[1] + 0.25)], [1.0, 0.92, 0.85])],
           bib_top=-6.95)
    n_sw, n_belt = sword_belt(N)

    # the mason on the left wall, facing the gate: trowel down on the new block at the end of the course
    AX = 7.0
    A0 = Mk(AX, WL, SMALL, **SM)
    new_block = box(AX + 2.3, WL - 1.1, AX + 4.4, WL + 0.02)
    ah = np.array(A0.P([(3.1, -5.6)])[0])
    a_tr, a_bl = trowel(ah, 58, 1.5, 0.85)                  # its tip at the block's top edge
    gA = A0.local(ah)
    A = Mk(AX, WL, SMALL, fore=[([(-0.1, -7.6), (1.7, -7.0), (gA[0] - 0.25, gA[1] - 0.15)], ARMS)], **SM)
    a_sw, a_belt = sword_belt(A, x0=0.75)

    # the carrier on the ground, bringing a stone to the gate, held up in front of its chest
    BX = 11.15
    B0 = Mk(BX, GY, SMALL, **SM)
    stone = Polygon(B0.P([(1.75, -6.7), (4.75, -6.7), (5.25, -9.45), (1.25, -9.45)]))   # an arch stone
    B = Mk(BX, GY, SMALL, fore=[([(-0.1, -7.3), (1.5, -6.8), (2.45, -7.5)], ARMS)], **SM)
    b_sw, b_belt = sword_belt(B, x0=0.75)

    # the sentinel on the new courses at the right: bolt upright, looking out, paws held up, a trowel
    # still in one of them (it cannot help it)
    CX = 26.2
    C0 = Mk(CX, WR, SMALL, **SM)
    ch = np.array(C0.P([(2.15, -6.35)])[0])
    c_tr, c_bl = trowel(ch, 28, 1.3, 0.8)                   # held out in front, clear of its sword
    C = Mk(CX, WR, SMALL, fore=[(SENTINEL, [1.05 / SMALL, 1.0 / SMALL, 0.95 / SMALL, 0.9 / SMALL])], **SM)
    c_sw, c_belt = sword_belt(C, x0=0.75)

    # in front: the mortar tub with a trowel stuck in it, and spare blocks
    TX, TY = 13.6, GY + 2.2
    tub = Polygon([(TX - 1.5, TY - 1.85), (TX + 1.5, TY - 1.85), (TX + 1.25, TY), (TX - 1.25, TY)])
    heap = smooth([(TX - 1.45, TY - 1.8), (TX - 0.95, TY - 2.4), (TX, TY - 2.62), (TX + 0.95, TY - 2.4),
                   (TX + 1.45, TY - 1.8)], n=8)
    t_tr = clean(unary_union([LineString([(TX + 0.35, TY - 2.3), (TX + 0.85, TY - 3.95)]).buffer(0.2),
                              Point(TX + 0.9, TY - 4.1).buffer(0.26, 16)]))          # a trowel handle in the mortar
    SX, SYS = 18.9, GY + 2.05
    spare = [box(SX, SYS - 1.15, SX + 2.2, SYS), box(SX + 2.2, SYS - 1.15, SX + 4.4, SYS),
             box(SX + 1.1, SYS - 2.3, SX + 3.3, SYS - 1.15)]

    figures = [N, A, B, C]
    extras = [n_sw, a_sw, b_sw, c_sw, n_tr, n_bl, a_tr, a_bl, c_tr, c_bl, stone, new_block, tub, heap,
              t_tr] + spare
    parts = [f.sil for f in figures] + extras

    # ------------------------------------------------------------------ leads
    leads = []
    for F, belt, sw in ((N, n_belt, n_sw), (A, a_belt, a_sw), (B, b_belt, b_sw), (C, c_belt, c_sw)):
        front = unary_union(F.forelegs)
        body = F.sil
        leads += [g for l in F.leads for g in flat(l.intersection(body.buffer(0.05)).difference(sw.buffer(-0.02)))]
        leads += [g for l in belt for g in flat(l.intersection(body).difference(front.buffer(-0.02)))]
        leads += [g for l in solid_leads(sw, step=0.12) for g in flat(l.difference(front.buffer(-0.02)))]
    leads += flat(n_bl.exterior) + solid_leads(n_tr.difference(n_bl).difference(unary_union(N.forelegs)))
    leads += flat(stone.exterior) + flat(new_block.exterior) + [g for b_ in spare for g in flat(b_.exterior)]
    leads += flat(tub.exterior) + flat(heap.exterior.difference(tub.buffer(-0.02)))
    leads += solid_leads(t_tr.difference(heap)) + solid_leads(a_bl) + solid_leads(c_bl) \
        + solid_leads(a_tr.difference(unary_union(A.forelegs))) + solid_leads(c_tr.difference(unary_union(C.forelegs)))

    tools_dark = unary_union([n_sw, a_sw, b_sw, c_sw, n_tr, a_tr, a_bl, c_tr, c_bl, t_tr])
    blocks = unary_union([stone, new_block] + spare)

    def role_of(pt, pane):
        if n_bl.buffer(0.02).contains(pt):
            return "trowel"
        if tools_dark.buffer(0.02).contains(pt):
            return "mk_black"
        for F in figures:
            if unary_union(F.forelegs).buffer(0.02).contains(pt):
                return "mk_paw"
        if blocks.buffer(0.02).contains(pt):
            return "stone"
        if heap.buffer(0.02).contains(pt):
            return "mortar"
        if tub.buffer(0.02).contains(pt):
            return "tub"
        for F in figures:
            if F.sil.buffer(0.02).contains(pt):
                return F.role(pt)
        return "clear"

    # ------------------------------------------------------------------ scenery (mm on the medallion)
    def scenery(ctx, fr):
        T = ctx.T
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        avail = fr["avail"]
        hc = np.asarray(fr["hole_c"])
        regs = []
        # the sky: a sunburst from the hole, its wedge edges chosen so none cuts a sliver off a figure
        # (no edge between 212 and 328 deg, where the collar meets the ring)
        ground_mm = T(unary_union([box(-5, WL, GX - R_IN, 50), box(GX + R_IN, WR, 45, 50), box(-5, SY + 0.8, 50, 50),
                                   arc_band(R_IN, R_OUT, 0, 180)]))
        sky_vis = avail.difference(ground_mm)
        notch = ctx.Tp([(AX + 2.0, WL - 0.4)])[0]          # between the mason's toes and the new block
        edges = fan_angles(sky_vis, hc, -32.0, 212.0, w_min=11.0, w_max=19.0, keep_off=[(notch, 1.0)])
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append({"poly": wedge(hc, a0, a1), "role": "ray" if i % 2 == 0 else "sky"})
        regs.append({"poly": wedge(hc, 212.0, 328.0), "role": "sky"})
        # the land seen through the gate
        regs.append({"poly": T(box(-5, SY + 0.8, 50, 50)), "role": "far_land"})
        # the wall: left of the gate up to WL; right of it, the new courses up to WR
        regs.append({"poly": T(box(-5, WL, GX - R_IN, 50)), "role": "wall"})
        regs.append({"poly": T(box(GX + R_IN, WR, 45, 50)), "role": "wall"})
        # the gate: the arch stones laid so far on both sides, the piers and their imposts
        for a0, a1, n_st in (LAID_R, LAID_L):
            edges = np.linspace(a0, a1, n_st + 1)
            for e0, e1 in zip(edges[:-1], edges[1:]):
                regs.append({"poly": T(arc_band(R_IN, R_OUT, e0, e1)), "role": "voussoir"})
        for x0 in (GX - R_OUT, GX + R_IN):
            regs.append({"poly": T(box(x0, SY, x0 + PIER, 50)), "role": "pier"})
            regs.append({"poly": T(box(x0 - 0.2, SY, x0 + PIER + 0.2, SY + 0.95)), "role": "impost"})
        # the ground in front of everything
        regs.append({"poly": T(box(-5, GY, 50, 50)), "role": "ground"})
        return tidy(regs, avail, hard=("voussoir", "pier", "impost"))

    # ------------------------------------------------------------------ textures (mm)
    def ray(pane, ctx):
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        return [g for a in np.linspace(0, 2 * np.pi, 150, endpoint=False)
                for g in flat(LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))]

    def ashlar_blocks(pane, ctx, course_h=1.05, block_w=2.1, boss=True):
        """Herodian ashlar: courses of big blocks, each with a drafted margin round a raised boss.
        Courses are set from the ground, so they line up across separate panes."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        yg = ctx.Tp([(0, GY)])[0][1]
        out = []
        j0 = int(np.floor((y0 - yg) / course_h)) - 1
        for j in range(j0, int(np.ceil((y1 - yg) / course_h)) + 1):
            ya, yb = yg + j * course_h, yg + (j + 1) * course_h
            out += flat(LineString([(x0 - 1, ya), (x1 + 1, ya)]).intersection(reg))
            off = (block_w / 2) if j % 2 else 0.0
            for xx in np.arange(-block_w + off, 40, block_w):
                out += flat(LineString([(xx, ya), (xx, yb)]).intersection(reg))
                if boss:
                    b_ = box(xx + 0.3, ya + 0.24, xx + block_w - 0.3, yb - 0.24)
                    if reg.contains(b_):
                        out.append(b_.exterior)
        return [l for l in out if l.length > 0.15]

    def voussoir(pane, ctx):
        """An arch stone: a drafted margin following its curve."""
        return [l for l in flat(pane.buffer(-0.32, join_style="mitre").exterior) if l.length > 0.3] \
            if not pane.buffer(-0.32).is_empty else []

    def ground(pane, ctx):
        return dashes(pane.buffer(-0.12), 0.55, 0.9, 0.7, first=0.35)

    def stone_tex(pane, ctx):
        x0, y0, x1, y1 = pane.bounds
        b_ = box(x0 + 0.42, y0 + 0.38, x1 - 0.42, y1 - 0.38)
        return [b_.exterior] if pane.buffer(-0.12).contains(b_) else []

    fur = lambda p, c: hatch(p.buffer(-0.1), 0.34, 80)
    textures = {
        "mk_black": lambda p, c: solid(p),
        "mk_glint": lambda p, c: [],
        "mk_head": lambda p, c: [],
        "mk_belly": lambda p, c: [],
        "mk_fur": fur, "mk_thigh": fur, "mk_tail": fur,
        "mk_paw": lambda p, c: [],
        "trowel": lambda p, c: [],
        "stone": stone_tex,
        "mortar": lambda p, c: hatch(p.buffer(-0.12), 0.35, 0)[::2],
        "tub": lambda p, c: hatch(p.buffer(-0.1), 0.38, 90),
        "ray": ray,
        "sky": lambda p, c: hatch(p.buffer(-0.08), 0.45, 0),
        "far_land": lambda p, c: dashes(p.buffer(-0.12), 0.45, 0.5, 0.8),
        "wall": lambda p, c: ashlar_blocks(p, c),
        "pier": lambda p, c: ashlar_blocks(p, c, boss=False),
        "impost": lambda p, c: [],
        "voussoir": voussoir,
        "ground": ground,
    }

    return Subject(
        name="nehemiah-meerkat-walls",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[d for F in figures for d in F.details],
        eyes=[],
        halo=((N.head_c[0] + 0.45, N.head_c[1] - 0.6), 2.5),
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
