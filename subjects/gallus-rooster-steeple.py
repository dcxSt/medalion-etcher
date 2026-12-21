"""Gallus the Rooster - the weathercock (reverse of gallus-rooster).

In the ninth century Pope Nicholas I ordered a rooster put on top of every church steeple
as a reminder of that morning in the courtyard, and Gallus volunteered for the first one.
He has been turning in the wind and crowing at sunrise ever since.

Midday, high above a medieval town. Gallus - the same bird as on the front (same comb,
wattles, open beak, hackle cape, wing, spurs and sickle tail), mirrored to face into the
wind and gilded all over, dotted gold alternating with polished gold - stands haloed and
crowing on the vane: the east-west arm is the gilded bar under his feet, an arrow point at
each end; under it the boss, with the south point springing toward us (north is hidden
behind him); the rod drops into the slated spire. Steep-roofed houses with arched windows
and two towers stand either side, the rest of the town far below as rows of little gables.
Clouds blow past from the left, and the sun stands overhead in the hole: its rays are
scenery wedges whose angles are chosen so that none of them cuts a sliver.

Design units are millimetres on the medallion. The rooster is the front's geometry, run
through place(). The rod's foot reaches the ring at the bottom and the comb and tail come
close to the collar, which pins the builder's placement near scale 1; the scenery is drawn
with ctx.T, so it follows wherever the builder puts him. Y points down.
"""
import os
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gallus_rooster_common import blade, fan_angles, gallus, place  # noqa: E402

from medallion_lib import Subject, tex_hatch  # noqa: E402

# the rooster: the front's bird, mirrored (facing left), scaled by S about his back (which stays under the collar)
S = 0.95
PIVOT = (17.5, 16.9)
DROP, SHIFT = 0.3, -0.22
PLACE = dict(mirror=True, s=S, dx=PIVOT[0] * (1 - S) + SHIFT, dy=PIVOT[1] * (1 - S) + DROP)

ROD_X = 17.5                   # the vane rod
ARM_HALF = 6.1                 # half-length of the east-west arm, to the arrow tips
Y_ROOFS = 29.9                 # top of the band of distant roofs
Y_RING_BOTTOM = 17.5 + 14.71   # the rod runs down the spire's ridge to here


def arrow(tip, direction, length=1.6, width=1.45):
    """A clean triangular arrow point."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    tip = np.asarray(tip, float)
    base = tip - d * length
    return Polygon([tuple(tip), tuple(base + n * width / 2), tuple(base - n * width / 2)])


def vane(feet_x, feet_y):
    """The vane under his feet: the east-west arm is the gilded bar he stands on (his feet sunk in it), with an arrow
    point at each end; below its middle the boss, the south point springing from it toward us (north is hidden
    behind him), and the rod running on down the spire's ridge (mm). The rod is 0.40 mm so it etches solid even if
    the builder scales the design up a few per cent."""
    y0, y1 = feet_y - 0.4, feet_y + 0.5
    bar = Polygon([(ROD_X - ARM_HALF + 1.9, y0), (ROD_X + ARM_HALF - 1.9, y0), (ROD_X + ARM_HALF - 1.9, y1),
                   (ROD_X - ARM_HALF + 1.9, y1)])
    ym = (y0 + y1) / 2
    heads = [arrow((ROD_X - ARM_HALF, ym), (-1, 0), 2.05, 1.9), arrow((ROD_X + ARM_HALF, ym), (1, 0), 2.05, 1.9)]
    boss_c = np.array([ROD_X, y1 + 0.55])
    boss = Point(*boss_c).buffer(0.62, 32)
    d = np.array([-np.cos(np.radians(30)), np.sin(np.radians(30))])
    n = np.array([-d[1], d[0]])
    tip = boss_c + d * 2.75
    south = Polygon([tuple(tip), tuple(boss_c + d * 0.3 + n * 0.68), tuple(boss_c + d * 0.3 - n * 0.68)])
    rod = blade([(ROD_X, y1 - 0.05), (ROD_X, Y_RING_BOTTOM - 0.02)], [0.4, 0.4], n=4)
    return dict(perch=bar, rod=rod, orb=boss, arms=[], heads=heads + [south], boss_c=boss_c)


def build(style):
    G = place(gallus(), **PLACE)
    P, Z, M = G["parts"], G["zones"], G["marks"]
    feet = [p for p in (P["leg_far"], P["leg_near"])]
    fx = (min(f.bounds[0] for f in feet), max(f.bounds[2] for f in feet))
    fy = max(f.bounds[3] for f in feet) - 0.32
    V = vane(fx, fy)
    vane_parts = [V["perch"], V["rod"], V["orb"]] + V["heads"]
    metal = unary_union(vane_parts).buffer(0.04).buffer(-0.04)

    parts = list(P.values()) + [metal]
    # his feet stand sunk in the perch plate: no leads inside it
    leads = [l.difference(V["perch"].buffer(-0.02)) for l in G["leads"]]
    leads += [h.exterior.difference(V["perch"].buffer(-0.02)).difference(V["orb"].buffer(-0.02)) for h in V["heads"]]
    leads += [V["perch"].exterior, V["orb"].exterior]

    # gilded all over: dotted gold alternating with polished gold (clear glass with a few highlight strokes),
    # so the same panes as on the front still read apart
    def role_of(pt, pane):
        if any(h.buffer(0.03).contains(pt) for h in V["heads"]):
            return "clear"
        if V["orb"].buffer(0.03).contains(pt):
            return "clear"
        if V["perch"].buffer(0.03).contains(pt):
            return "burnish"
        if Z["comb"].contains(pt) or Z["wattle"].contains(pt):
            return "gold"
        if Z["beak"].contains(pt):
            return "clear"
        if Z["legs"].contains(pt):
            return "clear"
        for i, s_ in enumerate(Z["sickles"]):
            if s_.buffer(0.03).contains(pt):
                return ["sheen", "gold", "sheen", "gold"][i]
        if Z["hackle"].contains(pt):
            return "gold"
        if Z["wing"].contains(pt):
            return "burnish"
        if Z["thigh"].contains(pt):
            return "gold"
        if Z["head"].contains(pt):
            return "clear"
        return "burnish"

    # ---------------- scenery (mm on the medallion) ----------------
    def scenery(ctx, fr):
        T = ctx.T
        regs = []
        # clouds blowing past from the left: billowy tops, flat bottoms
        for cx, cy, w, bumps in ((5.9, 20.9, 5.4, [(-1.9, -0.55, 0.9), (-0.55, -1.2, 1.25), (1.05, -0.9, 1.05), (2.1, -0.3, 0.7)]),
                                 (25.4, 23.55, 4.0, [(-1.8, -0.45, 0.8), (-0.45, -1.1, 1.2), (1.05, -0.8, 0.95), (2.05, -0.3, 0.65)])):
            body = Polygon([(cx - w / 2, cy), (cx + w / 2, cy), (cx + w / 2 - 0.4, cy - 0.7), (cx - w / 2 + 0.4, cy - 0.7)])
            cloud = unary_union([body] + [Point(cx + dx, cy + dy).buffer(r, 48) for dx, dy, r in bumps])
            cloud = cloud.intersection(Polygon([(cx - w, cy), (cx + w, cy), (cx + w, cy - 5), (cx - w, cy - 5)]))
            regs.append({"poly": T(cloud.buffer(0.15).buffer(-0.15)), "role": "cloud"})
        # the town far below: a band of distant roofs, and at each side a tall house and a tower
        big = 40
        regs.append({"poly": T(Polygon([(-5, Y_ROOFS), (40, Y_ROOFS), (40, big), (-5, big)])), "role": "roofscape"})
        houses = [  # (x0, x1, eaves, peak)
            (6.9, 11.2, 26.9, 24.9), (23.8, 28.1, 26.9, 24.9)]
        for x0, x1, eaves, peak in houses:
            xm = (x0 + x1) / 2
            front = Polygon([(x0, eaves), (xm, peak), (x1, eaves), (x1, big), (x0, big)])
            roof = Polygon([(x0 - 0.45, eaves + 0.05), (xm, peak - 0.5), (x1 + 0.45, eaves + 0.05), (x1 - 0.1, eaves + 0.75),
                            (xm, peak + 0.85), (x0 + 0.1, eaves + 0.75)]).buffer(0)
            regs.append({"poly": T(front), "role": "housefront"})
            regs.append({"poly": T(roof), "role": "roof_b"})
        for x0, x1, eaves, peak in ((4.5, 7.2, 24.2, 21.9), (27.8, 30.5, 24.2, 21.9)):
            xm = (x0 + x1) / 2
            body = Polygon([(x0, eaves), (x1, eaves), (x1, big), (x0, big)])
            cap = Polygon([(x0 - 0.3, eaves), (xm, peak), (x1 + 0.3, eaves)])
            regs.append({"poly": T(body), "role": "towerwall"})
            regs.append({"poly": T(cap), "role": "roof"})
        # the spire: a slated cone from the vane down to the church below, lit on the left
        apex = (ROD_X, V["boss_c"][1] + 0.45)       # the spire's tip, just under the boss
        spire = Polygon([apex, (ROD_X + 2.5, 34.0), (ROD_X - 2.5, 34.0)])
        regs.append({"poly": T(spire), "role": "spire"})
        for r in regs:
            r["poly"] = shapely.set_precision(r["poly"].buffer(0), 0.002)
        # the sun overhead: a sunburst from the hole, glow rings alternating with plain sky, its rays placed so
        # that none of them cuts a sliver out of the sky between bird, vane, clouds and town
        hole = np.array(fr["hole_c"])
        sky = fr["avail"].difference(unary_union([r["poly"] for r in regs]))
        angs = fan_angles(sky, hole, 270.0, 630.0, w_min=15, w_max=24, step=2.0)   # starts straight up, hidden
        fan = []
        for i, (p, q) in enumerate(zip(angs[:-1], angs[1:])):
            pts = [tuple(hole)] + [tuple(hole + 40 * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]))
                                   for t in np.linspace(p, q, 8)]
            fan.append({"poly": Polygon(pts), "role": "sky_a" if i % 2 else "sky_b"})
        return fan + regs

    # ---------------- painted textures (mm) ----------------
    light = np.array([-0.6, -0.8])

    def burnish(pane, ctx):
        """Polished gold catching the light: clear, with a few parallel highlight strokes on the lit side."""
        reg = pane.buffer(-0.2)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = reg.bounds
        c = np.array(reg.centroid.coords[0]) + light * 0.35 * min(x1 - x0, y1 - y0)
        out = []
        for o in (-0.38, 0.0, 0.38):
            p0 = c + np.array([0.8, -0.6]) * o
            out.append(LineString([p0 - np.array([0.6, 0.8]) * 0.9, p0 + np.array([0.6, 0.8]) * 0.9]).intersection(reg))
        return out

    def sheen(pane, ctx):
        """Long sickle feather: lines running along it, following its edges (no little leftover loops)."""
        out = []
        for i in range(1, 4):
            g = pane.buffer(-0.3 * i, join_style="round")
            if g.is_empty:
                break
            out += [l for l in getattr(g.boundary, "geoms", [g.boundary]) if l.length > 1.5]
        return out

    def cloud(pane, ctx):
        """Clear cloud with a couple of curls of wind."""
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for k, yy in enumerate(np.arange(y1 - 0.45, y0, -0.55)[:2]):
            out.append(LineString([(x0 + 0.6 + k * 0.7, yy), (x1 - 0.9 - k * 0.5, yy)]).intersection(reg))
        return out

    def tile_rows(pane, pitch, offset):
        """Roof tiles: courses of scallops."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        th = np.linspace(0, np.pi, 10)
        for j, yy in enumerate(np.arange(y0 + 0.2, y1, pitch * 0.75)):
            for xx in np.arange(x0 - pitch + (pitch / 2 if j % 2 else 0) + offset, x1 + pitch, pitch):
                out.append(LineString(np.c_[xx + pitch / 2 * np.cos(th), yy + pitch / 2 * np.sin(th)]).intersection(reg))
        return out

    def roof(pane, ctx):
        return tile_rows(pane, 0.62, 0.0)

    def roof_b(pane, ctx):
        return tex_hatch(pane.buffer(-0.06), 0.3, 90)

    def towerwall(pane, ctx):
        """Stone tower: courses, and a dark arched window."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = [LineString([(x0, yy), (x1, yy)]).intersection(reg) for yy in np.arange(y0 + 0.55, y1, 0.55)]
        xm = (x0 + x1) / 2
        w = unary_union([Polygon([(xm - 0.3, y0 + 2.2), (xm - 0.3, y0 + 1.25), (xm + 0.3, y0 + 1.25), (xm + 0.3, y0 + 2.2)]),
                         Point(xm, y0 + 1.25).buffer(0.3, 16)])
        if reg.contains(w):
            out = [l.difference(w.buffer(0.15)) for l in out]
            g = w.buffer(-0.03)
            while not g.is_empty:
                out += [LineString(p.exterior.coords) for p in getattr(g, "geoms", [g])]
                g = g.buffer(-0.05)
        return out

    def housefront(pane, ctx):
        """White walls with a few dark windows."""
        reg = pane.buffer(-0.25)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for xx in np.arange(x0 + 0.8, x1 - 0.4, 1.25):
            for yy in np.arange(y0 + 0.6, y1, 1.6):
                w = Polygon([(xx - 0.22, yy + 0.4), (xx - 0.22, yy - 0.15), (xx, yy - 0.38), (xx + 0.22, yy - 0.15),
                             (xx + 0.22, yy + 0.4)])
                if reg.contains(w):
                    g = w.buffer(-0.03)
                    while not g.is_empty:
                        out.append(g.exterior)
                        g = g.buffer(-0.05)
        return out

    def roofscape(pane, ctx):
        """The town far below: rows of little gables, a dark window under each."""
        reg = pane.buffer(-0.18)
        x0, y0, x1, y1 = pane.bounds
        out = []
        w, h = 1.4, 0.7
        for j, yy in enumerate(np.arange(y0 + 0.95, y1 + 1, 1.25)):
            off = (w / 2) if j % 2 else 0.0
            pts = [(xx, yy - (h if k % 2 else 0.0)) for k, xx in enumerate(np.arange(x0 - w + off, x1 + w, w / 2))]
            out.append(LineString(pts).intersection(reg))
            for xx in np.arange(x0 - w + off + w / 2, x1 + w, w):
                if reg.contains(Point(xx, yy + 0.25).buffer(0.25)):
                    g = Polygon([(xx - 0.12, yy + 0.45), (xx - 0.12, yy + 0.1), (xx, yy - 0.02), (xx + 0.12, yy + 0.1),
                                 (xx + 0.12, yy + 0.45)])
                    while not g.is_empty and g.area > 1e-3:
                        out.append(g.exterior)
                        g = g.buffer(-0.045)
        return out

    def spire(pane, ctx):
        """Slates: small courses of scallops; the shadow side hatched as well."""
        out = tile_rows(pane, 0.55, 0.1)
        c = ctx.Tp([(ROD_X, 30)])[0]
        if pane.centroid.x > c[0]:
            out += tex_hatch(pane.buffer(-0.1), 0.4, 70)
        return out

    return Subject(
        name="gallus-rooster-steeple",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=M["eyes"],
        details=M["details"],
        halo=((M["head_c"][0] + 0.15 * S, M["head_c"][1] - 0.3 * S), 4.95 * S),
        avoid=[],
        scenery=scenery,
        sky_rays=0,
        textures={"burnish": burnish, "sheen": sheen, "cloud": cloud, "roof": roof, "roof_b": roof_b,
                  "towerwall": towerwall, "housefront": housefront, "spire": spire,
                  "roofscape": roofscape},
    )
