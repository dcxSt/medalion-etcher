"""Barnabas the Donkey - Balaam's donkey (Numbers 22). Front of the pair (reverse: barnabas-donkey-palms).

"And the angel of the LORD stood in a path of the vineyards, a wall being on this side, and a wall on
that side ... And when the ass saw the angel of the LORD, she fell down under Balaam: and Balaam's anger
was kindled, and he smote the ass with a staff."

Barnabas (the shared grey donkey of _barnabas_donkey_common.py: long ears, pale muzzle and eye ring,
the dark cross over his shoulders and down his back) has lain down flat in the narrow vineyard path and
will not move. He holds his head up and pricks his long ears at what only he can see: the angel standing
in the road ahead, shown only as a great wing arching up the rim of the window and a flaming sword
planted point-down in the path right in front of his nose (red and gold flames licking up its blade).
His rider is nowhere to be seen - only the saddle and its empty stirrup, and, from the upper left, the
staff raised over his croup for the first of three blows. Behind him runs the coursed vineyard wall with
a vine on it (a leaf, a bunch of grapes); in front of him the narrow path, then the coping and rough
stones of the near wall.

Design units are mm on the medallion. The near wall's coping runs from ring to ring and his ears come up
just under the collar: together they pin the builder's placement at about 1:1 (K0, OFF0, checked in
scenery), so the wing - drawn directly on the frame - stays registered to the sword and the donkey.
Everything else in the scene goes through ctx.T. Y points down.

Notes:
  * The stirrup leather and iron are doubled leads (0.26 mm apart) so each etches as one solid stroke;
    the vine stock is a scenery piece thinner than a lead, so it too etches solid.
  * The fire is one closed body round the blade, split into four tongues by two cut leads, so no crumbs
    of wall are left between the flames.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _barnabas_donkey_common import (cl, donkey, donkey_textures, dots, flat, hatch, limb, place,  # noqa: E402
                                     polys, rim_wing, smooth, tidy)

from medallion_lib import Subject, tex_mosaic  # noqa: E402

GY = 26.47                      # the path: the ground line he lies on (mm)
WALL_TOP = 17.6                 # top of the far vineyard wall's coping
NEAR_WALL = 28.3                # top of the near wall
DK, DOFF = 0.95, (5.3, GY)      # the donkey's placement (scale, offset of his local origin)
LEAVES = [((3.9, 12.9), 1.3, -32), ((13.05, 16.45), 1.1, 35)]   # vine leaves: centre, size, turn
GRAPES = (11.3, 14.6)           # the top of the bunch of grapes
K0, OFF0 = 0.9993, (0.029, 0.003)   # where the builder places this design (mm per unit, offset in mm)


def build(style):
    D = place(donkey("couched"), DK, DOFF)

    # ---------------- the angel: a flaming sword planted point-down in the road ----------------
    hilt = np.array([30.3, 15.35]); tip = np.array([29.0, GY - 0.2])
    ax = (tip - hilt) / np.linalg.norm(tip - hilt); px = np.array([-ax[1], ax[0]])
    BL = np.linalg.norm(tip - hilt)
    S = lambda a, p: tuple(hilt + ax * a + px * p)        # a along the blade from the hilt, p across (+ = near side)
    # the hilt: a gold crossguard (its far end cut by the ring, so its outline merges into the ring's lead),
    # the grip and a round pommel
    guard = limb([S(0.05, 1.9), S(-0.15, 1.0), S(-0.2, 0), S(-0.15, -1.0), S(0.05, -1.9)], [0.9] * 5)
    guard = guard.intersection(Point(17.5, 17.5).buffer(14.70, 256))
    grip = Polygon([S(-0.2, 0.5), S(-1.6, 0.46), S(-1.6, -0.46), S(-0.2, -0.5)])
    pommel = Point(*S(-2.1, 0)).buffer(0.66, 32)
    hilt_g = unary_union([guard, grip, pommel])
    # the blade, drawn to a point; its point and the fire at its foot stand in the road (cut level with it)
    ground_cut = box(0, 0, 40, GY + 0.12)
    aa = np.linspace(0.2, BL, 90)
    wv = 0.74 * np.clip((BL - aa) / 2.2, 0, 1) ** 0.8
    blade = Polygon([S(a, w) for a, w in zip(aa, wv)] + [S(a, -w) for a, w in zip(aa[::-1], wv[::-1])]).buffer(0)
    blade = blade.intersection(ground_cut)

    # the fire: teardrop flames licking up along both edges of the blade from behind it, stacked like scales -
    # two high on the far side (the ring closes in below), two low on the near side (clear of his nose)
    def flame(a, side, h, w):
        return limb([S(a, 0.55 * side), S(a - 0.22 * h, 0.95 * side), S(a - 0.5 * h, 1.05 * side),
                     S(a - 0.78 * h, 0.95 * side), S(a - h, 1.35 * side)], [w * 0.75, w, w * 0.8, w * 0.42, 0.05], n=14)
    tongues = [(flame(5.4, -1, 4.2, 1.75), "fire_gold"), (flame(8.3, -1, 4.0, 1.6), "fire_red"),
               (flame(8.9, 1, 3.6, 1.7), "fire_red"), (flame(11.2, 1, 3.4, 1.65), "fire_gold")]
    # one body of fire, its crannies closed up (no crumbs of sky between the tongues, the blade or the guard),
    # shared out among the tongues front to back
    base = Polygon([S(BL - 3.2, 1.1), S(BL - 3.2, 0.0), S(BL + 0.6, 0.0), S(BL + 0.6, 1.2)])   # fire on the road
    fire_all = (unary_union([t for t, _ in tongues] + [blade, guard, base]).buffer(0.32).buffer(-0.32)
                .difference(blade).difference(guard).intersection(ground_cut))
    fire_all = max(polys(fire_all.buffer(0)), key=lambda g: g.area)
    # shared out among the tongues by cuts that run from the blade's edge out between the flame tips, leaning up
    # with the flames; the fire alternates red and gold
    def cut(a0, side):
        return LineString([S(a0, 0.3 * side), S(a0 - 1.1, 3.5 * side)]).buffer(0.001)
    cuts = [cut(6.9, -1), cut(9.95, 1)]
    pieces = sorted(polys(fire_all.difference(unary_union(cuts))), key=lambda g: -g.area)
    vis_t = []
    for g in pieces:
        if g.area < 0.02:
            continue
        c = np.asarray(g.representative_point().coords[0])
        a_ = float(np.dot(c - hilt, ax)); side = 1 if np.dot(c - hilt, px) > 0 else -1
        if side < 0:
            role = "fire_gold" if a_ < 6.9 else "fire_red"
        else:
            role = "fire_red" if a_ < 9.95 else "fire_gold"
        vis_t.append((g, role))
    fire_leads = [c_.intersection(fire_all) for c_ in [LineString([S(6.9, -0.3), S(5.8, -3.5)]),
                                                         LineString([S(9.95, 0.3), S(8.85, 3.5)])]]
    sword = unary_union([blade, hilt_g, fire_all])

    # the angel's great wing, raised behind it and arching up the rim of the window to the hole: gold coverts
    # along the rim, long white flight feathers whose round ends face the donkey; the far wing shows beyond it
    # (the feather ends stay clear of his ears: shallow by the root, deepest in the middle, tapering to the hole)
    r_tips = lambda t: float(np.interp(t, [0.0, 0.25, 0.47, 0.7, 1.0], [11.9, 11.4, 10.2, 10.3, 13.2]))
    WING = rim_wing(a_root=4.0, a_tip=-71.0, lead=15.4, cov=13.6, n=8, depth=0.85, cov_depth=0.4, rake=-3.0,
                    r_tips=r_tips, root_da=0.0)
    WING_ROOT = 4.0
    below_root = Polygon([(17.5, 17.5)] + [tuple(np.array([17.5, 17.5]) + 30 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                           for a in np.linspace(WING_ROOT, WING_ROOT + 120, 8)])
    far_wing = (affinity.translate(WING["wing"], -0.8, 0.55).difference(Point(17.5, 8.6).buffer(8.4, 64))
                .difference(below_root))

    # ---------------- the saddle and the empty stirrup ----------------
    saddle = smooth([(9.75, 20.1), (10.05, 19.15), (10.75, 19.55), (12.3, 19.8), (13.85, 19.5), (14.5, 18.9),
                     (14.95, 19.75), (14.55, 21.1), (12.35, 21.45), (10.1, 21.1)], n=8)
    seat_line = cl([(9.4, 20.25), (12.3, 20.55), (15.3, 20.15)], n=8)
    # the stirrup leather and the iron, drawn as doubled leads so each etches as one solid stroke
    strap = [LineString([(12.4 + d, 21.2), (12.5 + d, 23.95)]) for d in (-0.13, 0.13)]
    th = np.linspace(np.pi, 0, 24)
    iron_mid = Polygon([(12.5 + 0.95 * np.cos(t), 24.7 - 0.95 * np.sin(t)) for t in th] + [(13.45, 25.45), (11.55, 25.45)])
    iron = [LineString(iron_mid.buffer(d).exterior.coords) for d in (-0.13, 0.13)]
    iron_hole = iron_mid.buffer(-0.3)

    # the near wall's coping runs from ring to ring: it (with the ears just under the collar) pins the builder's
    # placement at 1:1, so the angel's wing - drawn on the frame - stays registered to the sword and the donkey
    coping = box(0, NEAR_WALL, 35, NEAR_WALL + 0.95).intersection(Point(17.5, 17.5).buffer(14.70, 256))

    parts = [D["sil"], saddle, sword, coping]

    leads = list(D["leads"])
    leads = [l.difference(saddle.buffer(-0.03)).difference(iron_mid.buffer(0.1)) for l in leads]
    leads += [saddle.exterior, seat_line.intersection(saddle)]
    leads += [l.difference(saddle.buffer(-0.02)) for l in strap] + iron
    leads += [fire_all.exterior.difference(blade.buffer(-0.02))] + fire_leads
    leads += [blade.exterior.difference(hilt_g.buffer(-0.02)), guard.exterior, grip.exterior.difference(guard.buffer(-0.02)),
              pommel.exterior.difference(grip.buffer(-0.02))]

    def role_of(pt, pane):
        if coping.buffer(0.02).contains(pt):
            return "coping"
        if blade.buffer(-0.02).contains(pt):
            return "blade"
        for v, role in vis_t:
            if v.buffer(0.02).contains(pt):
                return role
        if hilt_g.buffer(0.02).contains(pt):
            return "hilt_gold"
        if iron_hole.buffer(-0.05).contains(pt):
            return D["role"](pt)
        if saddle.buffer(0.02).contains(pt):
            return "saddle"
        return D["role"](pt)

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.006 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.15:
            print(f"WARNING: placement moved (k={ctx.k:.4f}, off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})): the wing is "
                  "drawn for K0, OFF0 - re-check it against the sword and the ears, and update K0, OFF0")
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []
        edges = [-75, -45, -18, 12, 40, 75, 110, 140, 172, 200, 228, 255]
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                 for a in np.linspace(a0, a1, 8)]
            regs.append({"poly": Polygon(pts), "role": "sky_glow" if i % 2 else "sky_plain"})
        regs.append({"poly": T(box(-5, WALL_TOP + 0.85, 40, GY)), "role": "wall"})
        regs.append({"poly": T(box(-5, WALL_TOP, 40, WALL_TOP + 0.85)), "role": "coping"})
        regs.append({"poly": T(box(-5, GY, 40, NEAR_WALL)), "role": "path"})
        regs.append({"poly": T(box(-5, NEAR_WALL + 0.9, 40, 40)), "role": "drystone"})
        # the vine on the wall: a crooked stock up the left side with a leaf, a bunch of grapes and a leaf beyond
        # the staff (the stock is slimmer than a lead is wide: it etches as one solid dark stroke)
        stock = cl([(4.1, WALL_TOP + 0.5), (4.4, 16.6), (4.1, 15.3), (4.3, 13.55)], n=10).buffer(0.13)
        regs.append({"poly": T(stock), "role": "vine"})
        for c, r, rot in LEAVES:
            regs.append({"poly": T(leaf(c, r, rot)), "role": "leaf"})
        for c in grape_bunch(GRAPES, 0.6):
            regs.append({"poly": T(Point(*c).buffer(0.6, 24)), "role": "grape"})
        # Balaam's staff, raised from the upper left over the donkey's croup
        st = limb([(2.0, 5.5), (5.6, 10.0), (8.0, 13.1), (9.35, 14.95)], [1.25, 1.2, 1.15, 1.1])
        st = unary_union([st, Point(9.35, 14.95).buffer(0.55, 24)])
        regs.append({"poly": T(st), "role": "staff", "lead_mm": 0.45})
        # the angel's wings, over the sky
        regs.append({"poly": far_wing, "role": "feather_far"})
        regs.append({"poly": WING["wing"], "role": "feather", "leads": [WING["cov_edge"]] + WING["partings"]})
        regs.append({"poly": WING["coverts"], "role": "coverts"})
        return tidy(regs, fr["avail"], hard=("staff", "leaf", "grape", "vine", "feather", "feather_far", "coverts"))

    # ---------------- textures (mm) ----------------
    def sky_glow(pane, ctx):
        reg = pane.buffer(-0.1)
        hc = Point(*ctx.hole_c)
        out = []
        for r in np.arange(7.6, 30, 0.5):
            out += flat(hc.buffer(r, 200).exterior.intersection(reg))
        return out

    def sky_plain(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.45, 0)

    def wall(pane, ctx):
        """Dry-stone vineyard wall: courses of long stones, joints staggered."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        h = 0.95
        for j, y in enumerate(np.arange(y0 + h, y1, h)):
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
        for j, y in enumerate(np.arange(y0, y1, h)):
            for x in np.arange(x0 - 1 + (1.0 if j % 2 else 0), x1 + 1, 2.0):
                out += flat(LineString([(x, y + 0.12), (x, y + h - 0.12)]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def drystone(pane, ctx):
        """The near wall: rough field stones of all sizes, laid dry."""
        return tex_mosaic(pane, 1.25, 0, 0.75, 0.12, np.random.default_rng(5))

    def path(pane, ctx):
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.45, y1, 0.6)):
            xx = x0 + (0.9 if j % 2 else 0.0)
            while xx < x1:
                out += flat(LineString([(xx, yy), (xx + 0.7, yy)]).intersection(reg))
                xx += 1.8
        return out

    def feather_tex(pane, ctx):
        """A white flight feather: a quill down its middle, from the coverts toward its round end."""
        edge = WING["cov_edge"]
        ring = np.asarray(pane.exterior.coords)
        d = np.array([edge.distance(Point(*q)) for q in ring])
        tip_p = ring[np.argmax(d)]
        root_pts = ring[d < d.min() + 0.25]
        root_p = root_pts.mean(axis=0) if len(root_pts) else ring[np.argmin(d)]
        v = tip_p - root_p
        L = np.linalg.norm(v)
        if L < 1.2:
            return []
        v /= L
        a_, b_ = root_p + v * 0.35, tip_p - v * 0.6
        return flat(LineString([tuple(a_), tuple(b_)]).intersection(pane.buffer(-0.2)))

    def blade_tex(pane, ctx):
        """Bright steel: the fuller down the middle of the blade."""
        return flat(LineString([S(0.6, 0), S(BL - 2.4, 0)]).intersection(pane.buffer(-0.15)))

    def staff_tex(pane, ctx):
        """Wood: one grain line down the middle of the staff."""
        A, B = ctx.Tp([(2.0, 5.5)])[0], ctx.Tp([(9.35, 14.95)])[0]
        d = (B - A) / np.linalg.norm(B - A)
        return flat(LineString([tuple(A - d), tuple(B + d)]).intersection(pane.buffer(-0.12)))

    tex = donkey_textures(D, +1)
    tex.update({
        "sky_glow": sky_glow, "sky_plain": sky_plain, "wall": wall, "coping": lambda p, c: [],
        "path": path, "staff": staff_tex, "drystone": drystone,
        "blade": blade_tex, "hilt_gold": lambda p, c: dots(p, 0.5, 0.07, 0.12),
        "fire_gold": lambda p, c: dots(p, 0.36, 0.075, 0.12), "fire_red": lambda p, c: hatch(p.buffer(-0.08), 0.26, 90),
        "feather": feather_tex, "feather_far": lambda p, c: hatch(p.buffer(-0.08), 0.3, 60),
        "coverts": lambda p, c: dots(p, 0.5, 0.075, 0.14),
        "saddle": lambda p, c: hatch(p.buffer(-0.1), 0.36, -45),
        "vine": lambda p, c: [], "leaf": lambda p, c: hatch(p.buffer(-0.1), 0.4, 45),
        "grape": lambda p, c: hatch(p.buffer(-0.08), 0.32, -45),
    })
    return Subject(
        name="barnabas-donkey",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=D["details"],
        eyes=D["eyes"],
        halo=None,                 # (the angel's glory is this side's light; his own nimbus is on the reverse)
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )


def _rot(c, r, rot, pts):
    c = np.asarray(c, float)
    th = np.radians(rot)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return [tuple(c + R @ (np.array(p) * r)) for p in pts]


def leaf(c, r, rot):
    """A vine leaf: three pointed lobes, the middle one longest, a notch at the stalk (stalk toward +y at rot=0)."""
    pts = [(0.0, 0.55), (-0.45, 0.8), (-0.85, 0.55), (-1.05, 0.05), (-0.75, -0.1), (-0.85, -0.6), (-0.4, -0.55),
           (0.0, -1.1), (0.4, -0.55), (0.85, -0.6), (0.75, -0.1), (1.05, 0.05), (0.85, 0.55), (0.45, 0.8)]
    return Polygon(_rot(c, r, rot, pts)).buffer(0.06 * r).buffer(-0.06 * r)


def grape_bunch(top, r):
    """Centres of the berries of a hanging bunch: rows of 3, 2, 2, 1, overlapping so no crumbs of glass are left
    between them."""
    x, y = top
    s = 1.55 * r
    rows = [3, 2, 2, 1]
    out = []
    for j, n in enumerate(rows):
        for i in range(n):
            out.append((x + (i - (n - 1) / 2) * s, y + j * s * 0.86))
    return out
