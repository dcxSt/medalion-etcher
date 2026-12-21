"""Polyglot the Parrot - Pentecost in the upper room (Acts 2:1-4).

"And there appeared unto them cloven tongues like as of fire, and it sat upon each of them."
Polyglot was sitting in the window of the upper room on the day of Pentecost when the tongues
of fire came down, and caught one by mistake; he has spoken every language under heaven ever
since, including several that have died out.

Inside the upper room it is dim. Heaven (the hole) breaks open overhead and its light falls
in a fan of rays across the room onto the disciples, of whom only their haloes show in the
gloom, each with its tongue of fire hovering over it - a ring of three seated haloes, the
middle one a little further back. A small round-arched window is set in the far wall. On
the left, in the bright window opening, Polyglot the scarlet macaw sits on his perch above
the stone sill, leaning out to talk to the city with his beak wide open: haloed, a tongue
of fire over his own head too, though the rays were aimed at somebody else. He is the shared
bird of _polyglot_parrot_common.py (big pale hooked beak, bare white face, red body, wing
banded red / gold / blue, long red and blue tail, dark claws gripping the perch).

Design units are mm on the medallion; the builder places it at about 1.03, and all scenery
is drawn through ctx.T so it follows him. Notes:
  * The window's edge runs behind his halo and his back, so no jamb cuts across the bird.
  * The rays' edges are chosen by fan_angles (no ray cuts a sliver); the fan's left edge
    stays hidden in his tail down to the floor.
  * Scenery is snapped to a 0.002 mm grid and then given back a floating precision model
    (snap()): geometry that keeps the fixed grid can make the builder's lead buffer of the
    long room outline come out filled solid.
"""
import os
import sys

import numpy as np
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _polyglot_parrot_common import (PERCH_R, beak_ridge, bird_role, blade, fan_angles, macaw, place,  # noqa: E402
                                     snap, solid)

import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject, catmull, flat, tex_dots, tex_hatch  # noqa: E402

FEET = (12.25, 22.0)             # where his toes grip the top of the perch
LEAN = 25.0                      # leaning out of the window to talk

WIN_X = 11.4                     # the window opening's right-hand edge (it runs behind his halo and his back)
SILL_Y = FEET[1] + 2 * PERCH_R   # the opening stops at the stone sill, just under his perch
SILL_H = 0.95
FLOOR_Y = 28.3
FAN = (40.0, 93.0)               # heaven's light falls through the room between these angles (deg, from the hole)

# the disciples in the dim room: their haloes (centre, radius) - the outer two nearer, the middle one further back
DISCIPLES = [(np.array([21.0, 21.4]), 1.95), (np.array([25.35, 20.5]), 1.95), (np.array([29.25, 21.7]), 1.75)]
WIN2 = (28.3, 10.9, 1.45, 14.1)  # the small round-arched window: centre x, springing y, half-width, sill y


def flame(base, h, w, lean=0.0):
    """A tongue of fire rising from `base` ("cloven tongues like as of fire", Acts 2:3): a round foot, a tall main
    tip leaning over, and a small lick split off its side lower down (mm)."""
    b = np.asarray(base, float)
    pts = [(0.0, 0.0), (-0.48 * w, -0.12 * h), (-0.52 * w, -0.38 * h), (-0.4 * w, -0.56 * h),
           (-0.5 * w + 0.2 * lean, -0.76 * h), (-0.2 * w + 0.2 * lean, -0.63 * h),
           (-0.04 * w + 0.4 * lean, -0.84 * h), (0.1 * w + lean, -h), (0.3 * w + 0.5 * lean, -0.74 * h),
           (0.47 * w, -0.48 * h), (0.5 * w, -0.24 * h), (0.38 * w, -0.06 * h)]
    return Polygon(catmull([tuple(b + p) for p in pts], closed=True, n=10)).buffer(0)


def build(style):
    G = place(macaw(lean=LEAN, gape_deg=22.0), dx=FEET[0], dy=FEET[1])
    P, Z, M = G["parts"], G["zones"], G["marks"]
    crown = np.array(M["crown"])
    halo_c = tuple(np.array(M["head_c"]) + (0.75, -0.35))       # centred on the back of his head, so it shows
    my_flame = flame((crown[0] + 1.1, crown[1] - 0.75), 3.0, 1.8, lean=0.25)

    haloes = [Point(*c).buffer(r, 96) for c, r in DISCIPLES]
    flames = [flame((c[0], c[1] - r - 0.35), 2.75, 1.7, lean=0.2) for c, r in DISCIPLES]

    parts = list(P.values()) + [my_flame]
    leads = G["leads"] + [my_flame.boundary]

    def role_of(pt, pane):
        if my_flame.buffer(0.02).contains(pt):
            return "fire"
        return bird_role(Z, pt)

    # ---------------- scenery (mm) ----------------
    def scenery(ctx, fr):
        hc = np.array(fr["hole_c"])
        T = ctx.T
        big = 60

        def ray(a, L=40):
            return hc + L * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])

        regs = [{"poly": Point(17.5, 17.5).buffer(20), "role": "room"}]
        # the small round-arched window in the far wall
        wx, wy, ww, ws = WIN2
        th = np.linspace(np.pi, 0, 40)
        win2 = Polygon([(wx - ww, ws)] + list(zip(wx + ww * np.cos(th), wy - ww * np.sin(th))) + [(wx + ww, ws)])
        regs.append({"poly": T(win2), "role": "daylight"})
        # the window he sits in: daylight, left of its edge (hidden behind his halo and his back), above the sill
        regs.append({"poly": T(box(-big, -big, WIN_X, SILL_Y).union(box(-big, -big, 17.5, 6.0))), "role": "daylight"})
        # heaven's light: a fan of rays from the hole falling across the disciples (his own tongue of fire came
        # down outside it, by mistake); the edges are chosen so that no ray cuts a sliver
        fan = Polygon([tuple(hc)] + [tuple(ray(t)) for t in np.linspace(FAN[0], FAN[1], 24)])
        cover = unary_union([T(h) for h in haloes] + [T(f) for f in flames] + [T(box(-big, FLOOR_Y, big, big)),
                            T(box(-big, -big, WIN_X, SILL_Y + SILL_H))])
        free = fan.intersection(fr["avail"]).difference(cover)
        edges = fan_angles(free, hc, FAN[0], FAN[1], w_min=7.0, w_max=13.0, step=0.5)
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append({"poly": Polygon([tuple(hc)] + [tuple(ray(t)) for t in np.linspace(a0, a1, 8)]),
                         "role": "ray_a" if i % 2 == 0 else "ray_b"})
        # the window's stone sill under his perch, and the floor
        regs.append({"poly": T(box(-big, SILL_Y, WIN_X + 1.0, SILL_Y + SILL_H)), "role": "sill"})
        regs.append({"poly": T(box(-big, FLOOR_Y, big, big)), "role": "floor"})
        # the perch: a wooden rod across the window (its far end is hidden behind him)
        py = FEET[1] + PERCH_R
        rod = blade([(-2.0, py), (FEET[0] + 1.0, py)], [2 * PERCH_R, 2 * PERCH_R], n=4)
        regs.append({"poly": T(rod), "role": "perch"})
        for i in range(len(DISCIPLES)):
            regs.append({"poly": T(haloes[i]), "role": "dhalo"})
            regs.append({"poly": T(flames[i]), "role": "fire"})
        for r in regs:
            r["poly"] = snap(r["poly"])
        return regs

    # ---------------- textures (mm) ----------------
    def disciple_at(pane, ctx):
        c = np.array(ctx.Tinv(pane.centroid).coords[0])
        i = min(range(len(DISCIPLES)), key=lambda j: np.linalg.norm(DISCIPLES[j][0] - c))
        cc, r = DISCIPLES[i]
        return ctx.Tp([cc])[0], r * ctx.k

    def dhalo(pane, ctx):
        """An empty halo: a ring of pearls round its edge and rays of glory, clear where a head would be."""
        c, r = disciple_at(pane, ctx)
        rp = r - 0.42
        out = [LineString(Point(*(c + rp * np.array([np.cos(a), np.sin(a)]))).buffer(0.09, 10).exterior.coords)
               for a in np.radians(np.arange(0, 360, 13.0))]
        reg = pane.buffer(-0.08).intersection(Point(*c).buffer(rp - 0.28, 64)).difference(Point(*c).buffer(0.45 * r, 48))
        out += [LineString([c, c + 10 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])]).intersection(reg)
                for a in np.arange(0, 360, 10.0)]
        keep = pane.buffer(-0.04)
        return [g for g in out if not g.is_empty and keep.covers(g)]

    def fire(pane, ctx):
        """Bright glass with the inner flame painted in: the tongue's own shape, smaller and lower."""
        x0, y0, x1, y1 = pane.bounds
        inner = shapely.affinity.scale(pane, 0.5, 0.55, origin=((x0 + x1) / 2, y1 - 0.15))
        inner = inner.intersection(pane.buffer(-0.28))
        return [g for g in flat(inner) if g.length > 0.6]

    def ray_a(pane, ctx):
        return ml.tex_rings(pane, ctx.hole_c, 0.45)

    def ray_b(pane, ctx):
        hc = np.array(ctx.hole_c)
        reg = pane.buffer(-0.1)
        return [LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.radians(np.arange(0, 360, 2.0))]

    def sill(pane, ctx):
        """Pale stone: a joint or two."""
        x0, y0, x1, y1 = pane.bounds
        reg = pane.buffer(-0.12)
        return [LineString([(x, y0), (x, y1)]).intersection(reg) for x in np.arange(x0 + 2.4, x1 - 0.8, 3.1)]

    return Subject(name="polyglot-parrot", parts=parts, leads=leads, role_of=role_of,
                   eyes=[(M["eye"][0], 0.22)],
                   details=[Point(*M["eye"][0]).buffer(0.42, 24).exterior] + beak_ridge(Z, M),
                   halo=(halo_c, 3.7), scenery=scenery, sky_rays=0,
                   textures={"claws": lambda p, c: solid(p), "dhalo": dhalo, "fire": fire, "ray_a": ray_a,
                             "ray_b": ray_b, "sill": sill,
                             "room": lambda p, c: tex_hatch(p, 0.4, 45) + tex_hatch(p, 0.4, -45),
                             "daylight": lambda p, c: tex_hatch(p, 0.6, 0),
                             "perch": lambda p, c: tex_hatch(p, 0.34, 90, inset=0.1),     # wood (red-brown glass)
                             "floor": lambda p, c: tex_dots(p, 0.6, 0.07)})
