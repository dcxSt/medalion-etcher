"""Euphemia the Owl - in the garden of Gethsemane (front; the reverse is euphemia-owl-desert).

"Could ye not watch with me one hour?" (Matthew 26:40). On the night before the crucifixion the
disciples were asked to stay awake and watch, and every one of them fell asleep. Euphemia was
sitting in an olive tree a few feet away and stayed awake the whole night, which she points out
was rather the point of being an owl.

The hole is the full moon, ringed with moonglow, the night sky dark beyond it. On the left a gnarled
olive tree, its trunk twisted into lit and dark strands, carries its leafy crown up round the moon. On
the right, in the crown of a second olive, a leafy limb springing out beside her, sits Euphemia (the
shared figure in _euphemia_owl_common.py): haloed, facing us, eyes enormous. Across the Kidron the walls
of Jerusalem stand on their hill, the Temple rising behind them. Down in the garden three hooded,
cloaked shapes sit with their backs to us (no faces), fast asleep, their hoods drooping onto each
other's shoulders.

Design units are mm on the medallion. Nothing is pinned: the owl's tuft against the collar and her wing
and the right trunk against the ring set the fit (the builder lands at ~1.04 mm/unit), and the scenery
is drawn through ctx.T, so a small drift moves everything together. Her halo is painted with rings, not
the style's rays: rays between her ear tufts read as a spiky crown.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _euphemia_owl_common import (blade, claw_lines, clean, curve, euphemia, flat, glory_rings,  # noqa: E402
                                  hatch, leaf, owl_role, owl_textures, peaked, place, smooth, star_shape,
                                  tidy, wedge)

from medallion_lib import Subject, catmull  # noqa: E402

OWL_S, OWL_AT = 0.74, (27.5, 24.0)     # her scale and where her perch point sits (mm)
# her halo: big enough that the ear tufts stand inside it (a small one shows only between the tufts and
# reads as a crown); centred a little above her head, so its edge clears the narrow gap between her wing
# and the ring
HALO_C, HALO_R = (OWL_AT[0], OWL_AT[1] - 12.0 * OWL_S), 7.0 * OWL_S
Y_HILL = 20.6                          # the foot of Jerusalem's walls
Y_G = 22.2                             # the garden's horizon (level)
C0 = np.array([17.5, 17.5])
RFIT = 14.62                           # the right trunk runs out to this radius (inside the ring)


def build(style):
    O = place(euphemia(), OWL_S, *OWL_AT)
    ring_fit = Point(*C0).buffer(RFIT, 256)

    # ---------------- two gnarled olive trees ----------------
    # left: its leafy crown wraps the upper left of the window round the moon (painted as scenery); a
    # twisted trunk rises into it (the trunk, a subject part, stops where it enters the leaves)
    lobes = [(3.6, 14.6, 2.1), (4.9, 11.0, 2.5), (7.5, 7.9, 2.6), (10.5, 4.7, 2.5), (13.6, 2.6, 2.1),
             (7.9, 12.3, 1.9), (10.6, 9.4, 1.7)]

    def bush(x, y, r, k):
        """A clump of foliage: a round with a softly scalloped edge (not a ball)."""
        th = np.linspace(0, 2 * np.pi, 241)
        rr = r * (0.93 + 0.09 * np.abs(np.sin(3.5 * th + k)) ** 0.7)
        return Polygon(np.c_[x + rr * np.cos(th), y + rr * np.sin(th)]).buffer(0)

    clumps = [bush(x, y, r, i * 1.3) for i, (x, y, r) in enumerate(lobes)]
    canopy = unary_union(clumps)
    # it stands on the garden ground on spreading roots, clear of the ring (a trunk running along the
    # ring would leave a hairline gap)
    trunk = smooth([(7.9, 28.35), (8.3, 27.5), (7.7, 26.2), (6.9, 25.4), (6.0, 23.9), (5.9, 22.3), (5.2, 20.6),
                    (5.0, 18.7), (5.4, 16.6), (6.15, 14.8), (6.8, 13.2), (7.4, 11.6), (8.8, 11.4), (8.7, 12.9),
                    (8.2, 14.8), (7.9, 16.8), (8.4, 18.6), (8.1, 20.4), (8.9, 22.2), (8.9, 24.4), (9.8, 26.2),
                    (10.9, 27.4), (12.4, 28.3), (11.0, 28.55), (10.1, 28.2), (9.0, 28.6)], n=10)
    trunk_l = clean(trunk.difference(canopy.buffer(0.15)))
    # the twist: leads spiralling up the trunk split it into strands, alternately lit and dark
    twists_l = [curve([(11.4, 27.0), (9.6, 26.4), (8.0, 25.2), (6.2, 25.6)], n=10),
                curve([(10.0, 25.4), (8.2, 24.2), (6.8, 22.6), (4.6, 21.8)], n=10),
                curve([(9.6, 21.2), (7.8, 19.8), (6.3, 17.8), (4.4, 16.8)], n=10)]
    # right: Euphemia's tree, a short, broad trunk; she sits in its crown, a leafy limb springs out to the left
    trunk_r = blade([(27.2, 32.0), (26.7, 28.8), (27.5, 26.2), (27.5, 24.55)], [6.4, 4.7, 3.7, 3.5])
    limb_r = blade([(26.4, 24.7), (24.4, 24.35), (22.6, 23.5), (21.3, 22.6)], [1.7, 1.35, 1.1, 0.95])
    tree_r = clean(unary_union([trunk_r, limb_r]).buffer(0.25).buffer(-0.25).intersection(ring_fit))
    twists_r = [curve([(23.4, 29.6), (25.4, 28.2), (27.0, 26.9), (30.0, 25.6)], n=10)]
    _c = list(twists_r[0].coords)            # runs left -> right, rising: the strand below it is dark
    twist_r_poly = Polygon(_c + [(_c[-1][0] + 10, _c[-1][1]), (_c[-1][0] + 10, 50), (_c[0][0] - 10, 50),
                                 (_c[0][0] - 10, _c[0][1])]).buffer(0)
    trunk_lines = [LineString([(9.6, 28.4), (7.9, 25.6), (7.0, 21.5), (6.6, 17.0), (7.2, 13.0), (7.9, 11.2)]),
                   LineString([(27.0, 31.5), (26.8, 28.8), (27.5, 25.0)]),
                   LineString(catmull([(26.4, 24.7), (24.4, 24.35), (22.6, 23.5), (21.3, 22.6)], n=10))]

    parts = [trunk_l, tree_r] + list(O["parts"].values())
    owl_sil = O["sil"]
    leads = list(O["leads"]) + [t.intersection(trunk_l) for t in twists_l] + \
        [t.intersection(trunk_r).difference(owl_sil) for t in twists_r]

    def below(t):
        """The region below a twist lead (it runs right -> left, upward)."""
        c = list(t.coords)
        (xr, yr), (xl, yl) = c[0], c[-1]
        return Polygon(c + [(xl - 10, yl), (xl - 10, 50), (xr + 10, 50), (xr + 10, yr)]).buffer(0)

    twist_polys = [below(t) for t in twists_l]
    orole = owl_role(O)

    def role_of(pt, pane):
        r = orole(pt)
        if r:
            return r
        if trunk_l.contains(pt):
            k = sum(1 for tp in twist_polys if tp.contains(pt))
            return "bark_dark" if k % 2 else "bark"
        if trunk_r.contains(pt) and not limb_r.contains(pt):
            return "bark_dark" if twist_r_poly.contains(pt) else "bark"
        return "bark"

    # ---------------- the scene (mm) ----------------
    R_GLOW = 8.75

    def scenery(ctx, fr):
        if os.environ.get("OWL_DEBUG"):
            print(f"placement: k={ctx.k:.4f} off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})")
        hc = np.array(fr["hole_c"])
        T = ctx.T
        regs = []
        # the sky: dark night beyond, a ring of moonglow round the moon
        for a in np.arange(-90 + 15, 270 + 15, 30):
            regs.append({"poly": wedge(hc, a, a + 30), "role": "night"})
        glow = Point(*hc).buffer(R_GLOW, 128)
        for a in np.arange(-90 + 15, 270 + 15, 30):
            regs.append({"poly": wedge(hc, a, a + 30).intersection(glow), "role": "moonglow"})
        big = 60
        # Jerusalem on its hill across the Kidron
        hill = Polygon(catmull([(-5, Y_G + 0.2), (6.0, 21.4), (11.0, 20.7), (17.5, 20.45), (24.0, 20.7),
                                (30.0, 21.4), (41, Y_G + 0.2)], n=10).tolist() + [(41, big), (-5, big)]).buffer(0)
        regs.append({"poly": T(hill), "role": "hill"})
        regs.append({"poly": T(city), "role": "wall"})
        regs.append({"poly": T(temple), "role": "temple"})
        regs.append({"poly": T(door), "role": "door"})
        # the garden: level ground
        regs.append({"poly": T(box(-big, Y_G, big, big)), "role": "garden"})
        # the olive crown, and the leaves on her limb
        for cl in clumps:
            regs.append({"poly": T(cl), "role": "canopy"})
        for lf in limb_leaves:
            regs.append({"poly": T(lf), "role": "leaf"})
        # the three sleepers
        for sl in sleepers:
            regs.append({"poly": T(sl["cloak"]), "role": "cloak", "leads": [T(l) for l in sl["leads"]]})
            regs.append({"poly": T(sl["hood"]), "role": sl["hood_role"]})
        return tidy(regs, fr["avail"], hard=("wall", "temple", "door", "leaf", "cloak", "hood_red", "hood_blue",
                                               "hood_green"))

    # Jerusalem (mm): a crenellated wall with two towers, and the Temple rising behind it
    wall = box(10.8, 18.9, 23.0, Y_HILL + 0.4)
    merlons = [box(x, 18.35, x + 0.8, 19.0) for x in (13.9, 19.3)]
    towers = [unary_union([box(11.3, 17.65, 13.3, 19.2)] + [box(x, 17.1, x + 0.6, 17.75) for x in (11.3, 12.7)]),
              unary_union([box(20.8, 17.65, 22.8, 19.2)] + [box(x, 17.1, x + 0.6, 17.75) for x in (20.8, 22.2)])]
    city = unary_union([wall] + merlons + towers).buffer(0)
    temple = box(15.4, 16.6, 18.6, 18.95)        # the Temple: a tall white block above the wall
    door = unary_union([box(16.4, 17.55, 17.6, 18.95), Point(17.0, 17.55).buffer(0.6, 24)])   # its great door

    # three olive leaves at the tip of her limb
    limb_leaves = [leaf((20.35, 22.75), 200, 2.4, 1.0), leaf((20.6, 21.6), 228, 2.2, 0.95),
                   leaf((20.9, 23.65), 165, 2.1, 0.92)]

    # the sleepers: three hooded, cloaked shapes sitting on the ground (seen from behind: no faces),
    # nodding off against each other, their hoods drooping sideways. Hierarchical scale: they are a little
    # smaller than she is, and the two outer ones lean in, so the group follows the round frame.
    def monk(x, y, s=1.0, tilt=0.0, lean=0.0):
        """A hooded, cloaked figure sitting on the ground, seen from behind: a peaked hood on a broad cloak,
        arms folded round the knees. tilt droops the hood sideways, lean tips the whole figure."""
        P = lambda u, v: (x + u * s, y - v * s)
        body = smooth([P(*q) for q in [(-0.75, 3.85), (-1.6, 3.5), (-2.05, 2.75), (-2.25, 1.6), (-2.55, 0.5),
                                       (-2.45, 0.0), (2.45, 0.0), (2.55, 0.5), (2.25, 1.6), (2.05, 2.75), (1.6, 3.5),
                                       (0.75, 3.85)]], n=10)
        neck = P(0.0, 3.5)
        hood = peaked([P(*q) for q in [(0.0, 5.7), (0.68, 5.3), (1.08, 4.55), (1.18, 3.75), (0.9, 3.2), (0.0, 3.0),
                                       (-0.9, 3.2), (-1.18, 3.75), (-1.08, 4.55), (-0.68, 5.3)]], 0)
        hood = affinity.rotate(hood, -tilt, origin=neck)
        arms = curve([P(-2.15, 1.85), P(-1.0, 1.5), P(0.0, 1.65), P(1.0, 1.5), P(2.15, 1.85)], n=8)
        knees = curve([P(0, -0.2), P(0, 0.8), P(0, 1.65)], n=4)
        fl = [curve([P(-1.6, 0.1), P(-1.65, 0.8), P(-1.5, 1.4)], n=5),
              curve([P(1.6, 0.1), P(1.65, 0.8), P(1.5, 1.4)], n=5),
              curve([P(-1.45, 1.95), P(-1.15, 2.4), P(-0.8, 2.6)], n=5),
              curve([P(1.45, 1.95), P(1.15, 2.4), P(0.8, 2.6)], n=5)]
        G = [body, hood, arms, knees] + fl
        if lean:
            G = [affinity.rotate(g, -lean, origin=(x, y)) for g in G]
        body, hood, arms, knees = G[:4]
        return {"cloak": body, "hood": hood, "leads": [arms, knees], "folds": G[4:]}

    sleepers = [dict(monk(13.15, 29.85, 1.12, 28, 10), hood_role="hood_red"),
                dict(monk(21.15, 30.0, 1.12, -30, -10), hood_role="hood_green"),
                dict(monk(17.05, 31.25, 1.12, -14, 0), hood_role="hood_blue")]
    folds = [f for sl in sleepers for f in sl["folds"]]

    # ---------------- textures (mm) ----------------
    tex = owl_textures(O)

    rng = np.random.default_rng(23)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.6)):
        for gx in np.arange(0.3 + (0.3 if j % 2 else 0), 35, 0.6):
            p = np.array([gx, gy]) + rng.uniform(-0.18, 0.18, 2)
            star_field.append((p, rng.choice([0.0, 0.36, 0.46], p=[0.55, 0.3, 0.15])))
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    placed = []

    def night(pane, ctx):
        """Dark glass (cross-hatch) with a few small stars (the moon is full: not many)."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.45).is_empty:
            return hatch(reg, 0.3, 45)
        inner = pane.buffer(-0.32)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p, r in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            rr = r if r > 0 else 0.26
            if not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < 2.4 for q in placed):
                continue
            placed.append(p)
            if r > 0:
                s = star_shape(p, r)
                out.append(s.exterior)
                holes.append(s.buffer(0.15, join_style="mitre"))
            else:
                out.append(Point(*p).buffer(0.1, 10).exterior)
                holes.append(Point(*p).buffer(0.26, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.34, 45) + hatch(reg, 0.34, -45)

    def moonglow(pane, ctx):
        """The full moon's glow: rings round the hole."""
        reg = pane.buffer(-0.1)
        hc = Point(*ctx.hole_c)
        out = []
        for r in np.arange(7.5, 14, 0.42):
            out += flat(hc.buffer(r, 200).exterior.intersection(reg))
        return out

    def leaf_tex(pane, ctx):
        """An olive leaf: silvery glass with a midrib."""
        mrr = pane.minimum_rotated_rectangle
        cc = np.array(mrr.exterior.coords)
        e1, e2 = cc[1] - cc[0], cc[2] - cc[1]
        v = e1 if np.linalg.norm(e1) > np.linalg.norm(e2) else e2
        v = v / np.linalg.norm(v)
        c = np.array(pane.centroid.coords[0])
        return flat(LineString([c - v * 3, c + v * 3]).intersection(pane.buffer(-0.3)))

    def canopy_tex(pane, ctx):
        """The olive canopy: dark green glass, crowded with slim silvery leaves left clear, in a herringbone
        of little sprays."""
        reg = pane.buffer(-0.14)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = pane.bounds
        r2 = np.random.default_rng(int(abs(x0 * 977 + y0 * 31)) % 9999)
        lvs = []
        for i, x in enumerate(np.arange(x0 + 0.2, x1, 0.95)):
            for j, y in enumerate(np.arange(y0 + 0.1 + (0.3 if i % 2 else 0), y1, 0.6)):
                c = np.array([x, y]) + r2.uniform(-0.06, 0.06, 2)
                a = (-60 if j % 2 else -120) + r2.uniform(-8, 8)
                lf = leaf(c, a, 1.15, 0.4)
                if reg.contains(lf) and not any(lf.buffer(0.09).intersects(o) for o in lvs):
                    lvs.append(lf)
        bg = reg.difference(unary_union([l.buffer(0.12) for l in lvs])) if lvs else reg
        return [l.exterior for l in lvs] + hatch(bg, 0.34, 45)

    def bark(pane, ctx):
        """Broken bark lines along the trunks and the limb; her talons painted where they grip."""
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        c = pane.representative_point()
        line = min((ctx.T(t) for t in trunk_lines), key=lambda t: t.distance(c))
        claws_mm = unary_union([ctx.T(cl) for cl in O["marks"]["claws"]])
        reg = reg.difference(claws_mm.buffer(0.18))
        r2 = np.random.default_rng(int(c.x * 100) % 997)
        out = []
        for o in np.arange(-3.0, 3.01, 0.45):
            off = line.offset_curve(o)
            if off.is_empty:
                continue
            Lo = off.length
            s = r2.uniform(0, 1.2)
            while s < Lo:
                seg = r2.uniform(1.2, 2.6)
                pts = [off.interpolate(t).coords[0] for t in np.linspace(s, min(s + seg, Lo), 8)]
                out += flat(LineString(pts).intersection(reg))
                s += seg + r2.uniform(0.35, 0.6)
        return out + claw_lines(O, pane, ctx)

    def bark_dark(pane, ctx):
        """The shadowed strands of a twisted trunk: dark glass."""
        reg = pane.buffer(-0.08)
        return hatch(reg, 0.32, 45) + hatch(reg, 0.32, -45)

    def wall_tex(pane, ctx):
        """Moonlit stone, coursed."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.45, y1, 0.45)):
            out += flat(LineString([(x0 - 1, yy), (x1 + 1, yy)]).intersection(reg))
            for xx in np.arange(x0 - 1 + (0.45 if j % 2 else 0), x1 + 1, 0.9):
                out += flat(LineString([(xx, yy), (xx, yy + 0.45)]).intersection(reg))
        return out

    def dark(pane, ctx):
        """Dark glass: the hill under the city at night, the Temple's open door."""
        reg = pane.buffer(-0.07)
        return hatch(reg, 0.3, 45) + hatch(reg, 0.3, -45)

    def garden(pane, ctx):
        """The garden at night: green glass."""
        return hatch(pane.buffer(-0.08), 0.36, 45)

    def cloak(pane, ctx):
        """A sleeper's cloak, pale in the moonlight, with a few painted drapery folds."""
        reg = pane.buffer(-0.12)
        out = []
        for f in folds:
            out += flat(ctx.T(f).intersection(reg))
        return out

    def hood(angle, pitch):
        """A hood in coloured glass (red, blue, green hatching), so the three sleepers stand apart."""
        def f(pane, ctx):
            return hatch(pane.buffer(-0.08), pitch, angle)
        return f

    tex.update({"glory": glory_rings(HALO_C, HALO_R), "canopy": canopy_tex, "leaf": leaf_tex, "bark": bark,
                "bark_dark": bark_dark, "night": night, "moonglow": moonglow, "wall": wall_tex,
                "temple": lambda p, c: [], "door": dark, "hill": dark, "garden": garden, "cloak": cloak,
                "hood_red": hood(90, 0.4), "hood_blue": hood(0, 0.42), "hood_green": hood(-45, 0.4)})

    return Subject(
        name="euphemia-owl",
        parts=parts,
        leads=leads,
        role_of=role_of,
        halo=(HALO_C, HALO_R),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
