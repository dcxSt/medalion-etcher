"""Apollonia the Honeybee - "Out of the strong came forth sweetness" (Judges 14:8-14).

Apollonia built her hive inside the bones of the lion that Samson had killed in the
vineyards of Timnah, and Samson made a riddle of it: "Out of the eater came forth meat,
and out of the strong came forth sweetness." Nobody guessed it.

Inside the lion's ribcage, stylised as the vault of a nave. Two pairs of moulded bone ribs
rise from below the ring and arch up out of sight behind the hole; between the outer and
inner ribs the walls are honeycomb, hexagon panes of honey (gold), wax-capped and dark
cells. Within the inner ribs the far end of the nave glows with light from the hole.
Apollonia flies up and out toward us, big and haloed, a drop of honey held under her chin
by a front leg, her leaded wings raised. Beyond the ribcage, in the shoulders, the sky over
Timnah with the sun's rays.

Design units are mm on the medallion. The pose is the builder's own maximal placement of
the bee (forewing tip at the collar, stinger at the ring), so it lands at k = 1, offset ~0
and the scenery (drawn in mm) lines up with her. Re-check the printed placement if the bee
or the pose changes.
"""
import os
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _apollonia_bee_common import (Pose, bee_role, bee_textures, dots, halo_regions, halo_textures,  # noqa: E402
                                   hatch_lines, make_bee, resolve)

from medallion_lib import Subject, flat  # noqa: E402

MID = 17.5
HEX = 1.3                    # honeycomb cell: side length (mm); pointy-top cells


def snap(g):
    return shapely.set_precision(g.buffer(0), 0.002)


def arch_side(cx, cy, R, y0, y1, n=80):
    """Left half of a pointed arch: arc of the circle (cx, cy, R), from y0 (low) up to y1, plus the pier below."""
    ys = np.linspace(y0, y1, n)
    pts = []
    for y in ys:
        if y >= cy:
            pts.append((cx - R, y))                      # the pier (vertical below the springing)
        else:
            pts.append((cx - np.sqrt(max(R * R - (y - cy) ** 2, 0.0)), y))
    return LineString(pts)


def mirror(g):
    from shapely import affinity
    return affinity.scale(g, -1, 1, origin=(MID, 0))


# the ribs: (centre x, springing y, radius) of the left arc; the right one mirrors it
RIBS = [
    {"c": (20.9, 26.0), "R": 17.7, "w": 2.0},      # outer rib: from the ring low on the side up to the collar
    {"c": (28.2, 24.0), "R": 18.2, "w": 1.7},      # inner rib
]


def hex_cells(region):
    """Pointy-top hexagon cells covering region (mm), lattice centred on the coin's axis."""
    w = np.sqrt(3) * HEX
    out = []
    x0, y0, x1, y1 = region.bounds
    for j, y in enumerate(np.arange(4.0, 34.0, 1.5 * HEX)):
        off = w / 2 if j % 2 else 0.0
        for x in np.arange(MID - 10 * w + off, MID + 10 * w, w):
            if x < x0 - w or x > x1 + w or y < y0 - w or y > y1 + w:
                continue
            h = Polygon([(x + HEX * np.cos(np.radians(a)), y + HEX * np.sin(np.radians(a)))
                         for a in range(30, 390, 60)])
            out.append(((x, y), (j, int(round((x - MID) / w * 2))), h))
    return out


def build(style):
    B = make_bee("carry", Pose((20.05, 24.17), angle=23.0, s=0.964))

    rib_centres = []

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.asarray(fr["hole_c"])
        avail = fr["avail"]
        regs = []

        # ---------------- the sky over Timnah (only seen in the shoulders, outside the ribs)
        def wedge(a0, a1):
            a = np.radians(np.linspace(a0, a1, 24))
            return Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a])
        edges = [90, 176, 194, 212, 270, 328, 346, 364, 450]
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append({"poly": wedge(a0, a1), "role": "sky_ray" if i % 2 else "sky_plain"})

        # ---------------- the ribcage: honeycomb between the ribs, light in the nave behind her
        rib_lines = []
        for rb in RIBS:
            cx, cy = rb["c"]
            left = arch_side(cx, cy, rb["R"], 36.0, 2.0)
            rib_lines.append((left, mirror(left), rb["w"]))
        outer_l, outer_r, w0 = rib_lines[0]
        inner_l, inner_r, w1 = rib_lines[1]
        inside = Polygon(list(outer_l.coords) + list(outer_r.coords)[::-1]).buffer(0)
        nave = Polygon(list(inner_l.coords) + list(inner_r.coords)[::-1]).buffer(0)
        regs.append({"poly": nave, "role": "nave"})
        comb_zone = inside.difference(nave)
        for (x, y), (j, i), h in hex_cells(comb_zone):
            kind = (j * 7 + i * 3) % 9
            role = "comb_dark" if kind == 0 else ("comb_capped" if kind in (2, 5, 7) else "comb_honey")
            regs.append({"poly": h.intersection(comb_zone), "role": role, "cell": h})
        rib_centres.clear()
        for l, r, w in rib_lines:
            for g in (l, r):
                regs.append({"poly": g.buffer(w / 2, cap_style="flat"), "role": "rib"})
                rib_centres.append(g)
        regs += halo_regions(B)
        for d in regs:
            if not d["role"].startswith("sky"):
                d["poly"] = snap(d["poly"])
        # tidy slivers away; the sky wedges are left exactly as drawn (re-cut copies of them make the
        # builder's lead fill crawl: see resolve)
        return resolve(regs, avail, sticky=("rib", "halo_pearls"), frozen=("sky_ray", "sky_plain"),
                       thin_ok=("halo_pearls",), min_r=0.46, min_area=0.8, arm=0.43)

    # ---------------- textures (mm)
    full_glass = (1.5 * np.sqrt(3) * HEX ** 2) * 0.72          # a whole cell's glass, inside its leads

    def is_full(pane):
        """A whole hexagon: convex and (nearly) full size."""
        return pane.convex_hull.area < 1.03 * pane.area and pane.area > 0.93 * full_glass

    def t_comb_honey(pane, ctx):
        return dots(pane.buffer(-0.22), 0.46, 0.07)

    def t_comb_capped(pane, ctx):
        """Capped with wax: the cell's inner wall drawn once (only in whole cells)."""
        if not is_full(pane):
            return t_comb_honey(pane, ctx)
        reg = pane.buffer(-0.3, join_style=2)
        return [l for l in flat(reg.boundary) if l.length > 0.3]

    def t_comb_dark(pane, ctx):
        if not is_full(pane):
            return t_comb_honey(pane, ctx)
        reg = pane.buffer(-0.07)
        return hatch_lines(reg, 0.32, 45) + hatch_lines(reg, 0.32, -45)

    def t_rib(pane, ctx):
        """A moulded rib: one line run along its middle."""
        reg = pane.buffer(-0.4)
        out = []
        for c in rib_centres:
            out += [g for g in flat(c.intersection(reg)) if g.length > 0.5]
        return out

    def t_nave(pane, ctx):
        """Light from the hole at the far end of the nave: rings round it."""
        reg = pane.buffer(-0.08)
        hc = np.asarray(ctx.hole_c)
        out = []
        for r in np.arange(7.4, 30, 0.45):
            out += flat(Point(*hc).buffer(r, 256).exterior.intersection(reg))
        return [l for l in out if l.length > 0.2]

    def t_sky_ray(pane, ctx):
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        return [g for a in np.linspace(0, 2 * np.pi, 160, endpoint=False)
                for g in flat(LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
                if g.length > 0.2]

    def t_sky_plain(pane, ctx):
        return hatch_lines(pane.buffer(-0.07), 0.45, 0)

    tex = bee_textures(B)
    tex.update(halo_textures(B))
    tex.update({"comb_honey": t_comb_honey, "comb_capped": t_comb_capped, "comb_dark": t_comb_dark,
                "rib": t_rib, "nave": t_nave, "sky_ray": t_sky_ray, "sky_plain": t_sky_plain})
    return Subject(
        name="apollonia-bee",
        parts=B["parts"],
        leads=B["leads"],
        role_of=lambda pt, pane: bee_role(B, pt),
        eyes=B["eyes"],
        details=B["details"],
        halo=None,                       # painted as scenery (halo_regions) so its fragments can be tidied
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
