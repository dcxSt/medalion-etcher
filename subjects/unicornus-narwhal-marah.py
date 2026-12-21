"""Unicornus the Narwhal - the bitter waters of Marah (reverse of unicornus-narwhal).

"And when they came to Marah, they could not drink of the waters of Marah, for they were bitter"
(Exodus 15:23). Unicornus travelled all the way south to the desert of Shur to dip his tusk into the
bitter waters and make them sweet for a thirsty people, which medieval writers later credited to
unicorns in general. He has never corrected them.

Noon in the desert, the sunburst pouring out of the hole. Unicornus lies along the near bank of the
spring facing right, haloed, his eyes shut, his head bowed so that his long spiral tusk slopes down
into the water. The spring is an oval pool ringed with green grass, its water dark and bitter
(cross-hatch); where the tip of the tusk goes in it has turned sweet, bright rings spreading out from
it and thinning the dark water ring by ring. A date palm leans over the spring on the right, the
desert of dotted sand runs back to a low line of dunes, and two tents with pennants stand on it: one
on the dunes beyond him, one in the foreground on the left. A narwhal at an oasis is the joke.

It is the mirror of the front: the same narwhal (_unicornus_narwhal_common.py), facing the other way
in a bowed pose. The tip of the tusk is under water: the subject stops at the surface (cut along a
spiral groove, so no sliver of a band is left), and the drowned tip is simply hidden by the sweet
water. Design units are mm on the medallion, pinned at ~1:1: his back touches the collar, and the
foreground tent and the flukes nearly touch the ring, so the builder cannot scale him up (re-check the
build's scale if the outline or NS/NX/NY change). The pool, grass, dunes, sand and far tent are
scenery; the palm and the near tent are subject parts. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _unicornus_narwhal_common import (GROOVE0, PITCH, SLANT, TUSK_LEN, catmull, clean, hatch,  # noqa: E402
                                       narwhal, narwhal_role, narwhal_textures, place)
from medallion_lib import Subject, flat, tube  # noqa: E402

NS, NX, NY = 0.77, 14.3, 18.8        # the narwhal: scale, and where his local origin lands (mm); facing right
DIP = 0.64                           # how far along the tusk the water's surface is (snapped to a groove)
Y_H = 21.4                           # the desert horizon (level)
POOL_C, POOL_A, POOL_B = (24.5, 27.8), 9.6, 4.4     # the spring: an oval seen from above (centre, half-axes)
CROWN = (27.7, 12.2)                 # the palm's crown


def frond(base, ang, L, w, droop):
    """A palm frond: a tapered blade arching down from the crown."""
    a = np.radians(ang)
    d = np.array([np.cos(a), np.sin(a)])
    t = np.linspace(0, 1, 30)
    c = np.asarray(base, float)[None, :] + np.outer(t * L, d) + np.outer(droop * t ** 2, [0.0, 1.0])
    seg = np.diff(c, axis=0)
    tg = np.vstack([seg, seg[-1:]])
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nn = np.c_[-tg[:, 1], tg[:, 0]]
    wd = (0.5 + (w - 0.5) * np.sin(np.pi * t ** 0.8)) / 2
    wd[-1] = 0.1
    return Polygon(np.vstack([c + nn * wd[:, None], (c - nn * wd[:, None])[::-1]])).buffer(0)


FRONDS = [(-172, 3.4, 2.0), (-138, 3.2, 1.3), (-102, 2.4, 0.5), (-66, 2.8, 0.8), (-30, 3.3, 1.5),
          (2, 3.2, 2.1)]                                  # angle, length, droop


def palm_shapes(crown, foot):
    """A date palm: a slender trunk leaning a little, and a crown of drooping fronds (one piece of clear
    glass, each frond painted with its midrib). Returns (trunk, crown, midribs)."""
    cx, cy = crown
    fx, fy = foot
    trunk = Polygon(np.vstack([catmull([(fx - 0.55, fy), (fx - 0.45, (fy + cy) / 2 + 2), (cx + 0.15, cy + 2.5), (cx - 0.35, cy)], n=8),
                               catmull([(cx + 0.35, cy), (cx + 0.85, cy + 2.5), (fx + 0.55, (fy + cy) / 2 + 2), (fx + 0.6, fy)], n=8)])).buffer(0)
    fronds = [frond(crown, a, Lf, 1.2, dr) for a, Lf, dr in FRONDS]
    ribs = []
    for a, Lf, dr in FRONDS:
        aa = np.radians(a)
        t = np.linspace(0.18, 0.92, 12)
        ribs.append(LineString(np.c_[cx + t * Lf * np.cos(aa), cy + t * Lf * np.sin(aa) + dr * t ** 2]))
    crown_g = clean(unary_union(fronds + [Point(cx, cy).buffer(0.7, 24)]).buffer(0.05).buffer(-0.05))
    return trunk, crown_g, ribs


def tent_shape(x0, x1, base, h, pole_w=0.4, flag_h=0.44):
    """A pointed tent of striped cloth, its pole poking out of the peak with a pennant flying from it, and
    the doorway open (a dark triangle). Returns (cloth, door, pole+pennant)."""
    xm = (x0 + x1) / 2
    body = Polygon(catmull([(x0, base), (xm - 0.27 * (x1 - x0), base - 0.42 * h), (xm, base - h),
                            (xm + 0.27 * (x1 - x0), base - 0.42 * h), (x1, base)], n=6).tolist()).buffer(0)
    door = Polygon([(xm - 0.2 * (x1 - x0), base), (xm, base - 0.6 * h), (xm + 0.2 * (x1 - x0), base)])
    pole = tube([(xm, base - h + 0.3), (xm, base - h - 1.2)], pole_w, pole_w)
    pennant = Polygon([(xm, base - h - 1.2), (xm + 1.45, base - h - 1.2 + flag_h / 2), (xm, base - h - 1.2 + flag_h)])  # thin: solid
    return body, door, clean(unary_union([pole, pennant]))


def build(style):
    N = place(narwhal("dip", flow_pitch=0.42 / NS), NS, NX, NY, mirror=False)
    r, d, n = N["tusk_axis"]
    # the tusk enters the water along one of its spiral grooves (so no sliver of a band is left at the surface)
    k = int(round((TUSK_LEN * DIP - 0.35 - GROOVE0) / PITCH))
    entry = r + d * NS * (GROOVE0 + k * PITCH)
    g = n + d * SLANT
    g /= np.linalg.norm(g)
    under_cut = Polygon([tuple(entry - g * 3), tuple(entry + g * 3), tuple(entry + g * 3 + d * 20),
                         tuple(entry - g * 3 + d * 20)])
    sil = clean(N["sil"].difference(under_cut))

    trunk, crown, ribs = palm_shapes(CROWN, (29.2, 23.4))
    palm = clean(unary_union([trunk, crown]))
    tents = [tent_shape(7.4, 12.6, 28.4, 3.8, pole_w=0.22, flag_h=0.34)]
    tent_front = clean(tents[0][0])
    far_tent, far_door, far_flag = tent_shape(23.6, 27.0, Y_H + 0.3, 2.3, pole_w=0.16, flag_h=0.28)        # a far tent on the dunes

    flags = [t[2] for t in tents]
    parts = [sil, palm, tent_front] + flags
    leads = [l.difference(under_cut) for l in N["leads"]]
    leads += [crown.exterior, tents[0][1].exterior]

    def role_of(pt, pane):
        if crown.buffer(0.05).contains(pt):
            return "crown"
        if palm.buffer(0.05).contains(pt):
            return "trunk"
        if any(f.buffer(0.05).contains(pt) for f in flags):
            return "pennant"
        if tents[0][1].buffer(0.03).contains(pt):
            return "doorway"
        if tent_front.buffer(0.05).contains(pt):
            return "tent"
        return narwhal_role(N, pt) or "clear"

    pool = affinity.scale(Point(*POOL_C).buffer(1.0, 128), POOL_A, POOL_B, origin=POOL_C)
    rings = [affinity.scale(Point(*entry).buffer(1.0, 96), a, a * 0.4, origin=tuple(entry))
             for a in (2.0, 3.1)]

    def scenery(ctx, fr):
        T = ctx.T
        regs = [{"poly": T(box(-5, Y_H + 1.0, 40, 45)), "role": "sand"}]
        xs = np.linspace(-5, 40, 240)
        crest = Y_H + 0.25 - 0.3 * np.abs(np.sin(np.pi * (xs + 1.3) / 6.5))       # the far dunes, gently humped
        dunes = Polygon(list(zip(xs, crest)) + [(40, Y_H + 1.3), (-5, Y_H + 1.3)]).buffer(0)
        regs.append({"poly": T(dunes), "role": "dunes"})
        regs.append({"poly": T(clean(far_tent)), "role": "tent"})
        regs.append({"poly": T(clean(far_door)), "role": "doorway"})
        regs.append({"poly": T(far_flag), "role": "pennant"})
        rim = affinity.scale(Point(*POOL_C).buffer(1.0, 128), POOL_A + 1.7, POOL_B + 1.4, origin=POOL_C)
        regs.append({"poly": T(clean(rim)), "role": "grass"})
        regs.append({"poly": T(clean(pool)), "role": "bitter"})
        for rg in rings[::-1]:                                       # the water turns sweet, ring by ring
            regs.append({"poly": T(clean(rg.intersection(pool))), "role": "sweet"})
        return regs

    def bitter(pane, ctx):
        """Dark, bitter water (cross-hatch), with the ripples spreading on out into it as bright rings."""
        reg = pane.buffer(-0.1)
        out, gaps = [], []
        for a in (4.3, 5.6, 6.9):
            ring = ctx.T(affinity.scale(Point(*entry).buffer(1.0, 96), a, a * 0.4, origin=tuple(entry)))
            line = LineString(ring.exterior.coords)
            out += [g for g in flat(line.intersection(pane.buffer(-0.25))) if g.length > 0.6]
            gaps.append(line.buffer(0.22))
        reg = reg.difference(unary_union(gaps))
        return out + hatch(reg, 0.36, 45, minlen=0.45) + hatch(reg, 0.36, -45, minlen=0.45)   # no crumbs between rings

    textures = narwhal_textures(N)
    textures.update({
        "sand": lambda p, c: [Point(x, y).buffer(0.07, 6).exterior for j, y in enumerate(np.arange(p.bounds[1] + 0.3, p.bounds[3], 0.55))
                              for x in np.arange(p.bounds[0] + (0.3 if j % 2 else 0), p.bounds[2], 0.65)
                              if p.buffer(-0.2).contains(Point(x, y))],
        "dunes": lambda p, c: [Point(x, y).buffer(0.06, 6).exterior for j, y in enumerate(np.arange(p.bounds[1] + 0.2, p.bounds[3], 0.36))
                               for x in np.arange(p.bounds[0] + (0.22 if j % 2 else 0), p.bounds[2], 0.44)
                               if p.buffer(-0.16).contains(Point(x, y))],
        "tent": lambda p, c: hatch(p.buffer(-0.1), 0.4, 90),
        "doorway": lambda p, c: hatch(p.buffer(-0.08), 0.3, 45) + hatch(p.buffer(-0.08), 0.3, -45),
        "bitter": bitter,
        "sweet": lambda p, c: [],                                  # clear: sweet water
        "pennant": lambda p, c: [],
        "grass": lambda p, c: hatch(p.buffer(-0.1), 0.42, 45),
        "crown": lambda p, c: [g for rb in ribs for g in flat(c.T(rb).intersection(p.buffer(-0.15)))],
        "trunk": lambda p, c: hatch(p.buffer(-0.08), 0.36, 0),
    })

    return Subject(
        name="unicornus-narwhal-marah",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[N["mouth"]] + N["lid_shut"],          # eyes shut, intent on his work
        eyes=[],
        halo=(N["halo_c"], 3.6),
        avoid=[LineString([tuple(r), tuple(entry)]), LineString([N["fluke_root"], N["fluke_notch"]])],
        scenery=scenery,
        textures=textures,
    )
