"""Jacob the Kangaroo - Jacob's ladder at Bethel (Genesis 28:12).

Jacob slept on a stone at Bethel and dreamed of a ladder reaching to heaven, with the angels of
God going up and down it; and, being a kangaroo, he simply hopped up after them, two rungs at
a time.

The hole is heaven. A great ladder stands on the stony ground of Bethel and rises into it, its
rails drawing together as it climbs. The ladder is lead - bold rails and rungs - with heaven's
light glowing down between them. Jacob, a red kangaroo in profile, has hopped onto it: he stands
tall with his long foot along a rung, his forepaws on the rail, looking up the ladder, his thick
tail planted on the ground behind him like a third leg; his halo is behind his head. Small angels
(halo, robe and wings; no faces) are on the ladder in front of him, one going up and one coming
down, and a third flies down beside it. It is night: the sky either side is dark glass full of
small clear stars, and his stone pillow lies abandoned at the foot of the ladder.

Design units are mm on the medallion (the builder lands at about 1:1: K0, OFF0). The ladder is
scenery, fitted to where the builder actually puts Jacob's foot: the left rail runs under his foot
and a rung lies under his sole, and both rails draw together toward a point straight above the
ladder's middle, which is under the hole, so the ladder always rises into it. Jacob himself is in
_jacob_kangaroo_common.py. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _jacob_kangaroo_common as JK  # noqa: E402
from _jacob_kangaroo_common import blade, kangaroo, smooth  # noqa: E402

from medallion_lib import Subject, flat, polys  # noqa: E402

K0, OFF0 = 1.0152, (0.27, -0.04)  # where the builder places this design (mm per unit, offset in mm)
VP_Y = -6.0                   # the rails draw together toward a point this high, straight above the ladder's middle
YG = 29.7                     # the ground line (the foot of the ladder)
RAIL_W, RUNG_W = 0.42, 0.22   # strip widths; with their leads they etch as ~0.8 and ~0.6 mm bars
JACOB_S = 0.79
SOLE = (9.35, 27.1)           # where Jacob's heel stands on his rung (mm)
HEEL, TOES = (-1.75, 0.0), (5.2, 0.0)       # his heel and toe tips on the sole, in his pose frame
ON_RUNG = 2.9                 # how much of his foot (from the toes) is on the rung, past the left rail
RUNG_STEP = 2.16              # rung spacing at his foot (they close up toward heaven)
WIDTH = 10.2                  # the ladder's width (rail centres) at the height of his sole


def angel(c, s=1.0, rising=True):
    """A small angel seen from the front: a halo for a head, a bell-shaped robe, and two wings swept up
    from the shoulders. Returns (parts, leads, zones)."""
    cx, cy = c

    def P(x, y):
        return (cx + s * x, cy + s * y)

    halo = Point(*P(0, -1.95)).buffer(0.78 * s, 40)
    robe = smooth([P(-0.55, -1.05), P(0.55, -1.05), P(0.95, 0.2), P(1.35, 1.75), P(0.7, 2.0), P(0.0, 1.85),
                   P(-0.7, 2.0), P(-1.35, 1.75), P(-0.95, 0.2)], n=8)
    lift = 1.0 if rising else 0.55
    wings = []
    for sg in (-1, 1):
        wings.append(blade([P(0.45 * sg, -0.55), P(1.55 * sg, -0.9 - 0.9 * lift), P(2.55 * sg, -1.4 - 1.5 * lift),
                            P(3.1 * sg, -1.6 - 2.0 * lift)], [1.45 * s, 1.35 * s, 0.95 * s, 0.0], n=8))
    wings = [w.difference(robe.buffer(0.02)) for w in wings]
    parts = [halo, robe] + [max(polys(w), key=lambda g: g.area) for w in wings]
    leads = [robe.exterior] + [w.exterior for w in wings]
    return parts, leads, {"halo": halo, "robe": robe, "wings": unary_union(wings)}


def strip(p0, p1, w):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-d[1], d[0]]) * w / 2
    return Polygon([tuple(p0 + n), tuple(p1 + n), tuple(p1 - n), tuple(p0 - n)])


def through(p, y, vp):
    """x at height y on the line from p to the vanishing point."""
    p = np.asarray(p, float)
    return p[0] + (vp[0] - p[0]) * (y - p[1]) / (vp[1] - p[1])


def build(style):
    s = JACOB_S
    at = (SOLE[0] - s * HEEL[0], SOLE[1])
    J = kangaroo("climb", at=at, s=s)

    going_up = angel((17.3, 24.9), 0.8, rising=True)          # on the ladder, in front of Jacob
    coming_down = angel((16.9, 18.9), 0.7, rising=False)      # higher up the ladder (smaller: further off)
    beside = angel((26.4, 20.6), 0.9, rising=False)           # flying down beside it, in the starry sky
    angels = [going_up, coming_down, beside]
    angels_z = [a[2] for a in angels]

    # the stone pillow he slept on, left lying on the ground
    stone = smooth([(20.2, 30.2), (20.25, 29.3), (20.8, 28.7), (22.35, 28.5), (23.45, 28.8), (23.7, 29.55),
                    (23.5, 30.2), (21.85, 30.4)], n=8)

    parts = list(J["parts"].values()) + [g for a in angels for g in a[0]] + [stone]
    leads = J["leads"] + [l for a in angels for l in a[1]]

    def role_of(pt, pane):
        for z in angels_z:
            if z["halo"].buffer(0.02).contains(pt):
                return "halo_a"
            if z["robe"].buffer(0.02).contains(pt):
                return "robe"
            if z["wings"].buffer(0.02).contains(pt):
                return "wing"
        if stone.buffer(0.02).contains(pt):
            return "stone"
        return JK.role(J, pt) or "k_body"

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.02 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.4:
            print(f"WARNING: placement moved to k={ctx.k:.4f}, off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f}); "
                  f"re-check the tail, stone and head against the ring and collar and update K0, OFF0")
        heel, toes = ctx.Tp([(at[0] + s * HEEL[0], at[1]), (at[0] + s * TOES[0], at[1])])
        sole_y = heel[1]
        # at the height of his sole the left rail is under his foot, ON_RUNG back from his toes, and the ladder is
        # WIDTH wide; both rails run on to the vanishing point straight above the ladder's middle
        left = np.array([toes[0] - ON_RUNG, sole_y])
        right = left + [WIDTH, 0]
        VP = np.array([(left[0] + right[0]) / 2, VP_Y])
        foot = [np.array([through(left, YG, VP), YG]), np.array([through(right, YG, VP), YG])]
        regs = [{"poly": Point(17.5, 17.5).buffer(20), "role": "night"}]
        lad = Polygon([tuple(VP), tuple(foot[1] + [0, 1]), tuple(foot[0] + [0, 1])])
        regs.append({"poly": lad, "role": "ladderlight"})
        regs.append({"poly": Polygon([(-5, YG), (40, YG), (40, 40), (-5, 40)]), "role": "ground"})
        rails = [strip(VP, f + [0, 0.25], RAIL_W) for f in foot]
        bars = []
        # rungs: one under his foot, then up toward heaven, closing up as they recede
        ys = [sole_y + RUNG_W / 2 + 0.2]
        y = ys[0]
        while True:                                  # up toward heaven, stopping well clear of the collar
            y -= RUNG_STEP * (y - VP[1]) / (ys[0] - VP[1])
            xm = (through(foot[0], y, VP) + through(foot[1], y, VP)) / 2
            if np.hypot(xm - fr["hole_c"][0], y - fr["hole_c"][1]) < 7.045 + 0.3 + 1.0:
                break
            ys.append(y)
        y = ys[0] + RUNG_STEP
        if y < YG - 0.9:
            ys.insert(0, y)
        for y in ys:
            bars.append(strip((through(foot[0], y, VP), y), (through(foot[1], y, VP), y), RUNG_W))
        # strips narrower than their lead, so the lead fills them solid
        for b in rails:
            regs.append({"poly": b, "role": "lead", "lead_mm": RAIL_W + 0.06})
        for b in bars:
            regs.append({"poly": b, "role": "lead", "lead_mm": 0.36})
        return regs

    # ---------------- textures (mm) ----------------
    def hatch(reg, pitch, angle):
        if reg.is_empty:
            return []
        a = np.radians(angle)
        dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
        c = np.array(reg.centroid.coords[0]); R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
        out = []
        for kk in np.arange(-R, R, pitch):
            p0 = c + nv * kk - dv * R
            out += flat(LineString([p0, p0 + dv * 2 * R]).intersection(reg))
        return out

    def star_shape(c, r):
        pts = []
        for i in range(8):
            a = np.radians(-90 + i * 45)
            rr = r if i % 2 == 0 else r * 0.3
            pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
        return Polygon(pts)

    rng = np.random.default_rng(7)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.6)):
        for gx in np.arange(0.3 + (0.3 if j % 2 else 0), 35, 0.6):
            p = np.array([gx, gy]) + rng.uniform(-0.2, 0.2, 2)
            r = rng.choice([0.0, 0.4, 0.5, 0.62], p=[0.35, 0.3, 0.2, 0.15])
            star_field.append((p, r))
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    placed = []

    def t_night(pane, ctx):
        """Night sky (as caspar-camel's): dark cross-hatched glass with small clear stars, evenly scattered."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.45).is_empty:
            return hatch(reg, 0.32, 45)
        inner = pane.buffer(-0.35)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p, r in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            rr = r if r > 0 else 0.3
            if not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < 1.6 for q in placed):
                continue
            placed.append(p)
            if r > 0:
                s_ = star_shape(p, r)
                out.append(s_.exterior)
                holes.append(s_.buffer(0.16, join_style="mitre"))
            else:
                out.append(Point(*p).buffer(0.11, 10).exterior)
                holes.append(Point(*p).buffer(0.3, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.34, 45) + hatch(reg, 0.34, -45)

    def t_ladderlight(pane, ctx):
        """Heaven's light glowing down the ladder: rings round the hole."""
        reg = pane.buffer(-0.1)
        hc = Point(*ctx.hole_c)
        out = []
        for r in np.arange(7.5, 30, 0.5):
            out += flat(hc.buffer(r, 200).exterior.intersection(reg))
        return [l for l in out if l.length > 0.3]

    prng = np.random.default_rng(4)

    def t_ground(pane, ctx):
        """The stony ground of Bethel: level strata, and pebbles scattered over it."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out, holes = [], []
        for j, y in enumerate(np.arange(y0 + 0.55, y1, 0.95)):
            for x in np.arange(x0 + (0.9 if j % 2 else 0.1), x1, 1.6):
                if prng.uniform() < 0.35:
                    continue
                c = np.array([x, y]) + prng.uniform([-0.5, -0.3], [0.5, 0.3])
                a, b = prng.uniform(0.22, 0.45), prng.uniform(0.15, 0.26)
                t = np.linspace(0, 2 * np.pi, 13)[:-1]
                peb = Polygon(np.c_[c[0] + a * np.cos(t), c[1] + b * np.sin(t)])
                if reg.buffer(-0.08).contains(peb):
                    out.append(peb.exterior)
                    holes.append(peb.buffer(0.14))
        rest = reg.difference(unary_union(holes)) if holes else reg
        return out + hatch(rest, 0.48, 0)

    def t_stone(pane, ctx):
        """The stone pillow: lit from the upper left, shaded on the far side."""
        away = pane.difference(affinity.translate(pane, -0.6, -0.8))
        return hatch(away.buffer(-0.08), 0.3, -35)

    def t_blank(pane, ctx):
        return []

    return Subject(
        name="jacob-kangaroo",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=[J["marks"]["eye"], J["marks"]["nose"]],
        details=[J["marks"]["mouth"]],
        halo=J["marks"]["halo"],
        scenery=scenery,
        sky_rays=0,
        textures={"night": t_night, "ladderlight": t_ladderlight, "ground": t_ground,
                  "stone": t_stone, "halo_a": t_blank, "robe": t_blank, "wing": t_blank, **JK.textures(J)},
    )
