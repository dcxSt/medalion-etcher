"""Barnabas the Donkey - Palm Sunday (Matthew 21). Reverse of the pair (front: barnabas-donkey).

"And a very great multitude spread their garments in the way; others cut down branches from the trees,
and strawed them in the way."

Some twelve centuries after Balaam, very old indeed, Barnabas (the shared grey donkey of
_barnabas_donkey_common.py) carries a far more important rider into Jerusalem. He has just come in through
the gate and walks proudly to the left, near foreleg lifted, ears up, haloed, over a road laid with a red
cloak (fringed) and palm leaves (painted). On his back a blue saddle cloth with a gold border; over it falls
a fold of his rider's robe, with the rider's bare foot below its hem: the rider himself is the light in the
window, and his robe falls from it and the light pours out of it in rays. Behind him on the right stands the
gate of Jerusalem, a tower of white stone with an arched gateway, and a palm branch is waved over its
battlements; ahead of him on the left, a domed house of the city. And on his shoulders, clear as day, the
dark cross that donkeys have worn ever since.

Design units are mm on the medallion. The band of the road runs from ring to ring and the mane comes up
just under the collar: together they pin the builder's placement at about 1:1 (K0, OFF0, checked in
scenery). Everything in the scene goes through ctx.T. Y points down.

Notes:
  * The palm's stem is a scenery piece thinner than a lead: it etches as one solid dark stroke.
  * The palm frond is two bold panes either side of its midrib, its edges notched into leaflets; the leaflets'
    barbs are painted (at this size leads between them would leave slivers).
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _barnabas_donkey_common import (catmull, cl, donkey, donkey_textures, dots, flat, hatch,  # noqa: E402
                                     place, polys, smooth, tidy)

from medallion_lib import Subject  # noqa: E402

GY = 28.65                      # the road: the line his hooves stand on (mm)
DK, DOFF = 0.95, (24.1, GY)     # the donkey: scale, offset of his local origin (mirrored: he faces left)
CLOAK_B = GY + 2.7              # the bottom edge of the band of things laid in the road
TX = 25.6                       # the gate tower's near face
TOWER_TOP = 15.2                # top of the tower wall (the merlons stand on it)
C0 = np.array([17.5, 17.5])
K0, OFF0 = 0.9976, (-0.025, 0.036)   # where the builder places this design (mm per unit, offset in mm)


def frond(base, mid, tip, width, n, stem=0.0, notch=0.45):
    """A palm frond: a slender stem, then a long leaf blade either side of a midrib whose edges are cut into
    leaflet points by deep notches (leaning toward the tip). Two bold panes (one each side of the midrib); the
    leaflets' veins are painted (see palm_veins). Returns (blade polygon, stem polygon, midrib line)."""
    M = LineString(catmull([base, mid, tip], n=24))
    L = M.length
    P = lambda t: np.array(M.interpolate(t * L).coords[0])

    def nrm(t):
        a, b = P(max(t - 0.01, 0)), P(min(t + 0.01, 1))
        d = (b - a) / np.linalg.norm(b - a)
        return np.array([-d[1], d[0]])

    t_s = stem / L
    half = lambda t: width / 2 * min(1.0, 0.2 + (t - t_s) * 4.0) * (1 - t ** 2.2)
    ts = np.linspace(t_s, 0.84, n + 1)                   # notches between leaflets, base -> tip (the last is long)
    sides = {}
    for side in (1, -1):
        pts = [P(t_s) + side * nrm(t_s) * 0.3]
        for i in range(n):
            t0, t1 = ts[i], ts[i + 1]
            if i:
                pts.append(P(t0) + side * nrm(t0) * half(t0) * notch)              # notch
            tt = min(t1 + 0.03, 0.985)
            pts.append(P(tt) + side * nrm(tt) * half(tt))                           # leaflet point
        sides[side] = pts
    blade = Polygon([tuple(p) for p in sides[1]] + [tuple(P(1.0))] + [tuple(p) for p in sides[-1][::-1]]).buffer(0)
    # (the stem is slimmer than a lead is wide: it etches as one solid dark stroke)
    stem_poly = LineString([tuple(P(t)) for t in np.linspace(0, t_s + 0.02, 8)]).buffer(0.15) if stem > 0 else Polygon()
    midrib = LineString([tuple(P(t)) for t in np.linspace(t_s, 1.0, 30)] + [tuple(P(1.0) + (P(1.0) - P(0.98)) * 5)])
    return blade, stem_poly, midrib


def palm_veins(blade, midrib, pane, step=0.5, reach=2.6, lean=0.55):
    """Paint the leaflets' veins: strokes from the midrib out toward the leaflet points, leaning to the tip."""
    out = []
    for d in np.arange(0.4, midrib.length - 0.3, step):
        c = np.array(midrib.interpolate(d).coords[0])
        c2 = np.array(midrib.interpolate(min(d + 0.3, midrib.length)).coords[0])
        v = (c2 - c) / max(np.linalg.norm(c2 - c), 1e-9)
        nv = np.array([-v[1], v[0]])
        for sd in (1, -1):
            out += flat(LineString([tuple(c), tuple(c + v * lean * reach + nv * sd * reach)]).intersection(pane.buffer(-0.12)))
    return out


def build(style):
    D = place(donkey("walk"), DK, DOFF, mirror=True)
    body = D["body"]

    # ---------------- the road, laid with a cloak and palm leaves (painted), from ring to ring ----------------
    band = box(0, GY - 0.05, 35, CLOAK_B).intersection(Point(*C0).buffer(14.70, 256))
    cloak = band.intersection(box(0, 0, 17.6, 40))

    # ---------------- the saddle cloth, the fold of the rider's robe, his foot ----------------
    # (it starts behind the withers, so the cross on his shoulders shows clear in front of it)
    cloth_out = Polygon([(17.1, 14.0), (22.9, 14.0), (23.05, 22.3), (16.95, 22.3)])
    cloth = max(polys(cloth_out.intersection(body).difference(D["near"].buffer(0.02))), key=lambda g: g.area)
    border_in = Polygon([(17.1, 14.0), (22.9, 14.0), (22.9, 21.35), (17.1, 21.35)])
    # the robe drapes over his back and down the near side to a curved hem, folded once
    robe = smooth([(16.2, 16.4), (19.45, 16.4), (19.8, 18.6), (20.6, 20.7), (20.2, 21.6), (19.0, 21.35),
                   (17.6, 21.75), (16.3, 21.35), (15.65, 21.55), (15.75, 18.8)], n=6)
    robe = robe.intersection(body.buffer(0.6))
    robe_fold = cl([(18.0, 17.0), (17.9, 19.2), (18.35, 22.2)], n=8)
    # his bare foot below the hem: ankle, heel, the sole along the bottom, toes forward and down
    foot = smooth([(17.3, 21.3), (18.4, 21.3), (18.45, 22.4), (18.15, 23.0), (17.3, 23.35), (16.0, 23.55),
                   (15.45, 23.45), (15.55, 23.05), (16.5, 22.65), (17.15, 22.2)], n=6).difference(robe)
    foot = max(polys(foot), key=lambda g: g.area)

    parts = [D["sil"], band, robe, foot]
    leads = list(D["leads"])
    leads = [l.difference(cloth.buffer(-0.03)).difference(robe.buffer(-0.03)).difference(foot.buffer(-0.03)) for l in leads]
    leads += [cloth.exterior.difference(robe.buffer(-0.02)).difference(foot.buffer(-0.02)),
              border_in.exterior.intersection(cloth).difference(robe.buffer(-0.02)).difference(foot.buffer(-0.02)),
              robe.exterior, robe_fold.intersection(robe), foot.exterior.difference(robe.buffer(-0.02))]
    # where his hooves stand on the road, his own outline still shows
    hooves_mm = unary_union(list(D["hooves"].values()))
    leads += [D["sil"].exterior.intersection(band.buffer(0.05))]
    leads += [cloak.exterior.difference(hooves_mm.buffer(0.02))]

    def role_of(pt, pane):
        if band.buffer(0.02).contains(pt) and not D["sil"].buffer(-0.02).contains(pt):
            return "cloak" if cloak.buffer(0.02).contains(pt) else "strewn"
        if foot.buffer(0.02).contains(pt):
            return "foot"
        if robe.buffer(0.02).contains(pt):
            return "robe"
        if cloth.buffer(0.02).contains(pt):
            return "cloth" if border_in.contains(pt) else "cloth_border"
        return D["role"](pt)

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.006 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.15:
            print(f"WARNING: placement moved (k={ctx.k:.4f}, off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})): re-check the "
                  "road band against the ring and the mane against the collar, and update K0, OFF0")
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []
        # the light pouring out of the window: wedges round the hole, glowing and plain by turns
        edges = [-95, -62, -30, 2, 30, 62, 94, 126, 158, 190, 222, 255, 270]
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                 for a in np.linspace(a0, a1, 8)]
            regs.append({"poly": Polygon(pts), "role": "glory" if i % 2 else "sky_plain"})
        # a palm branch waved over the battlements
        for b, m, t, w, n in PALMS:
            blade, stem_poly, M = frond(b, m, t, w, n, stem=2.3, notch=0.8)
            regs.append({"poly": T(stem_poly), "role": "stem"})
            regs.append({"poly": T(blade), "role": "palm", "leads": [T(M)]})
        # the city he walks into: a domed house with a dark door, low on the left
        for poly, role in CITY:
            regs.append({"poly": T(poly), "role": role})
        # the gate of Jerusalem: a tower of white stone, battlements, a pointed archway
        regs.append({"poly": T(box(TX, TOWER_TOP, 40, GY)), "role": "ashlar"})
        for x0, x1 in MERLONS:
            regs.append({"poly": T(box(x0, TOWER_TOP - 1.4, x1, TOWER_TOP + 0.05)), "role": "merlon"})
        regs.append({"poly": T(ARCH_RING), "role": "voussoir", "leads": [T(l) for l in ARCH_JOINTS]})
        regs.append({"poly": T(ARCH_OPEN), "role": "gateway"})
        # the road below
        regs.append({"poly": T(box(-5, GY, 40, 40)), "role": "road"})
        # the fold of the rider's robe, from the window down to his back, flaring as it falls
        regs.append({"poly": T(Polygon([(16.75, 10.0), (18.85, 10.0), (19.55, 18.5), (16.05, 18.5)])), "role": "robe",
                     "leads": [T(LineString([(17.6, 14.0), (17.4, 19.0)]))]})
        return tidy(regs, fr["avail"], hard=("ashlar", "merlon", "voussoir", "gateway", "palm", "stem", "robe", "house",
                                              "dome", "door"))

    # ---------------- textures (mm) ----------------
    def glory(pane, ctx):
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        out = []
        for a in np.linspace(0, 2 * np.pi, 200, endpoint=False):
            out += flat(LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        return out

    def ashlar(pane, ctx):
        """White Jerusalem stone: courses of long blocks, joints staggered."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        H = 1.4
        top = ctx.Tp([(0, TOWER_TOP)])[0][1]
        for j, y in enumerate(np.arange(top + H, y1, H)):
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
        for j, y in enumerate(np.arange(top, y1, H)):
            for x in np.arange(x0 - 1 + (1.45 if j % 2 else 0), x1 + 1, 2.9):
                out += flat(LineString([(x, y + 0.13), (x, y + H - 0.13)]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def palm(pane, ctx):
        """Green palm frond: its leaflets painted as fine strokes from the midrib out to the scalloped edge,
        leaning toward the tip, like the barbs of a feather."""
        mids = [ctx.T(frond(b, m, t, w, n, stem=2.3, notch=0.8)[2]) for b, m, t, w, n in PALMS]
        M = min(mids, key=lambda g: g.distance(pane))
        return palm_veins(None, M, pane, step=0.42, reach=2.6, lean=0.75)

    def road(pane, ctx):
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.4, y1, 0.55)):
            xx = x0 + (0.9 if j % 2 else 0.0)
            while xx < x1:
                out += flat(LineString([(xx, yy), (xx + 0.7, yy)]).intersection(reg))
                xx += 1.8
        return out

    def strewn_tex(pane, ctx):
        """The road strewn with palm leaves: two fronds painted lying along it (one each way), leaflets fanning
        back from each midrib, over plain glass."""
        out = []
        y0 = ctx.Tp([(0, GY + 0.85)])[0][1]
        y1 = ctx.Tp([(0, GY + 1.95)])[0][1]
        x0, _, x1, _ = pane.bounds
        for yy, sgn in ((y0, 1), (y1, -1)):
            mid = LineString([(x0 - 1, yy), (x1 + 1, yy)])
            out += flat(mid.intersection(pane.buffer(-0.15)))
            for x in np.arange(x0, x1, 0.5):
                for sd in (1, -1):
                    out += flat(LineString([(x, yy), (x + 0.5 * sgn, yy + sd * 0.55)]).intersection(pane.buffer(-0.15)))
        return out

    def cloak_tex(pane, ctx):
        """The red cloak: red glass, a fringe painted along its lower edge."""
        reg = pane.buffer(-0.08)
        out = hatch(reg, 0.4, 90)
        yb = ctx.Tp([(0, CLOAK_B)])[0][1]
        for x in np.arange(pane.bounds[0], pane.bounds[2], 0.42):
            out += flat(LineString([(x, yb - 0.55), (x, yb - 0.12)]).intersection(pane.buffer(-0.12)))
        return out

    tex = donkey_textures(D, -1)
    tex.update({
        "glory": glory, "sky_plain": lambda p, c: hatch(p.buffer(-0.08), 0.45, 0), "ashlar": ashlar,
        "merlon": lambda p, c: [], "voussoir": lambda p, c: dots(p, 0.5, 0.07, 0.12),
        "gateway": lambda p, c: hatch(p.buffer(-0.08), 0.3, 45) + hatch(p.buffer(-0.08), 0.3, -45),
        "palm": palm, "stem": lambda p, c: [], "road": road, "strewn": strewn_tex, "cloak": cloak_tex, "foot": lambda p, c: [],
        "robe": lambda p, c: hatch(p.buffer(-0.08), 0.42, 90), "cloth": lambda p, c: hatch(p.buffer(-0.08), 0.42, 0),
        "cloth_border": lambda p, c: dots(p, 0.45, 0.07, 0.12),
        "house": lambda p, c: [],
        "dome": lambda p, c: dots(p, 0.5, 0.07, 0.14),
        "door": lambda p, c: hatch(p.buffer(-0.06), 0.28, 45) + hatch(p.buffer(-0.06), 0.28, -45),
    })
    return Subject(
        name="barnabas-donkey-palms",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=D["details"],
        eyes=D["eyes"],
        halo=(D["Hp"](2.4, 0.9), 3.2),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )


# the palm waved over the battlements (base, bend, tip, width, leaflets per side)
PALMS = [((28.45, TOWER_TOP + 0.3), (28.3, 10.8), (27.25, 6.5), 4.6, 7)]
MERLONS = [(TX, 26.75), (27.9, 29.0), (30.2, 40.0)]        # the palm's stem rises in the crenel between two
# Jerusalem: a domed house with a dark door, below his head
CITY = [(box(2.0, 24.2, 9.4, GY), "house"),
        (Point(6.4, 24.25).buffer(2.2, 64).intersection(box(0, 0, 40, 24.25)), "dome"),
        (unary_union([box(5.75, 26.2, 7.05, GY), Point(6.4, 26.2).buffer(0.65, 24)]), "door")]
# the archway of the gate (drawn up to a slight point): the opening and a ring of voussoirs round it
AX, AW, AS, AH = 28.15, 1.75, 23.4, 2.5         # centre x, half-width, springing line, rise of the point


def _arch(hw, rise):
    t = np.linspace(0, 1, 20)
    left = [(AX - hw * np.cos(a * np.pi / 2) ** 0.85, AS - rise * np.sin(a * np.pi / 2)) for a in t]
    right = [(AX + hw * np.cos(a * np.pi / 2) ** 0.85, AS - rise * np.sin(a * np.pi / 2)) for a in t[::-1]]
    return Polygon([(AX - hw, GY + 1)] + left + right + [(AX + hw, GY + 1)]).buffer(0)


ARCH_OPEN = _arch(AW, AH)
ARCH_RING = _arch(AW + 1.0, AH + 1.15).difference(ARCH_OPEN).intersection(box(0, 0, 40, AS + 0.6))
ARCH_JOINTS = [LineString([(AX, AS), (AX + 6 * np.cos(np.radians(a)), AS - 6 * np.sin(np.radians(a)))])
               for a in (35, 68, 112, 145)]
