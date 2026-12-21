"""Behemoth the Hippopotamus ferries the Holy Family's donkey across the Nile (reverse of behemoth-hippo).

He was lying in the Nile near Heliopolis, still not hasting, when a tired family with a donkey came
down from Judea fleeing King Herod, and he carried them all across the river on his back without
being asked, which the donkey has never stopped talking about.

Night on the Nile. Behemoth wades across neck-deep, facing left (toward Egypt), his head lifted so
that only his back, his eyes, ear and nostrils are above the surface; he is haloed. Hippos do not
swim, they walk along the bottom, so the rest of him is seen through the water, walking: the same
grey-purple glass, paler, behind thinner leads, his legs going down out of the window. On his hips
stands the donkey, small and dry, long ears up, the family's bundle and blanket on its back. The far
bank of Egypt carries a pyramid with a date palm before it; the star hangs over the donkey with its
long beam pointing down at it, in a night sky of dark glass with a few small stars. A Nile fish (an
ichthys, for the Holy Family) swims past his chin.

It is the mirror of the front: the same hippo (_behemoth_hippo_common.py), head lifted a little.
Design units are close to mm on the medallion (the builder lands at a scale of about 0.99). Only the
part of him above the surface, the donkey and the fish are the subject; his submerged body is
scenery, so it does not count toward the fit and can run out of the bottom of the window. The fish
sits on the ring at the lower left: it pins the fit, so his muzzle and rump stay clear of the ring.
"""
import os
import sys

import numpy as np
from shapely import set_precision
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
from _behemoth_hippo_common import hatch, hippo, hippo_role, limb, place, smooth  # noqa: E402
from medallion_lib import Subject, catmull, flat  # noqa: E402

SC, OX, OY = 0.8735, 30.25, 31.69   # the hippo's local frame -> mm (scale, rump x, ground y); mirrored
WL_LOCAL = -7.7                    # his waterline in his own frame (the jaw is under water)


def clean(g):
    return set_precision(g.buffer(0), 0.002)


def donkey():
    """The Holy Family's donkey, facing right in its own frame: hooves at y = 0, rump at x = 0.
    A compact barrel, a long heavy head with a blunt muzzle, two very long upright ears, thin legs,
    a tufted tail, a saddle blanket and the family's bundle roped on its back."""
    body = smooth([(0.05, -2.9), (0.35, -3.85), (1.3, -4.15), (2.6, -3.95), (3.9, -4.2),         # rump, back, withers
                   (4.7, -5.0), (5.35, -5.85), (5.9, -6.45), (6.45, -6.45),                        # crest, poll
                   (7.2, -5.85), (7.95, -5.25), (8.35, -4.8), (8.35, -4.3),                        # long face, muzzle
                   (7.9, -4.05), (7.2, -4.2), (6.5, -4.55), (5.95, -4.45), (5.35, -3.7),           # lips, jaw, throat
                   (4.9, -2.8), (4.45, -2.2), (3.0, -1.95), (1.5, -2.05), (0.5, -2.3)], n=12)
    legs = [limb([(0.95, -2.6), (1.1, -1.1), (0.95, 0.5)], [1.2, 0.6, 0.62]),       # the near legs; the far
            limb([(4.0, -2.5), (4.05, -1.1), (4.0, 0.5)], [1.1, 0.6, 0.62])]         # pair hides behind them
    ears = [limb([(5.7, -6.2), (5.1, -7.45), (4.55, -8.5)], [0.62, 0.55, 0.15]),
            limb([(6.3, -6.3), (6.65, -7.5), (7.05, -8.55)], [0.62, 0.55, 0.15])]
    tail = limb([(0.15, -3.6), (-0.2, -2.9), (-0.25, -2.1)], [0.38, 0.32, 0.32])
    tuft = smooth([(-0.25, -2.3), (-0.02, -1.8), (-0.2, -1.3), (-0.45, -1.8)], n=6)
    pack = smooth([(0.85, -3.75), (0.7, -4.75), (1.2, -5.45), (2.4, -5.6), (3.5, -5.4), (3.95, -4.7),
                   (3.85, -3.85)], n=10)
    blanket = Polygon([(0.95, -4.1), (3.75, -4.1), (3.6, -2.5), (2.3, -2.35), (1.1, -2.5)]).buffer(0)
    sil = unary_union([body, pack, tail, tuft] + legs + ears).buffer(0.06).buffer(-0.06)
    return dict(sil=sil, body=body, legs=legs, ears=ears, tail=tail, pack=pack, blanket=blanket.intersection(body),
                mane=LineString(catmull([(4.0, -4.25), (4.8, -5.15), (5.45, -5.9), (5.85, -6.3)], n=8)),
                strap=LineString([(2.35, -3.5), (2.35, -6.0)]), eye=((6.8, -5.55), 0.2),
                nostril=LineString(catmull([(8.05, -4.75), (8.2, -4.6), (8.15, -4.45)], n=4)))


def star_shape(c, r_long, r_short, n=8):
    """An eight-pointed star: long points on the axes, short ones between."""
    pts = []
    for i in range(2 * n):
        a = np.radians(-90 + i * 180 / n)
        r = r_long if i % 4 == 0 else (r_short if i % 2 else r_long * 0.62)
        pts.append((c[0] + r * np.cos(a), c[1] + r * np.sin(a)))
    return Polygon(pts)


def frond(base, ang, L, w, droop):
    """A palm frond: a tapered blade arching down from the crown."""
    a = np.radians(ang)
    d = np.array([np.cos(a), np.sin(a)])
    t = np.linspace(0, 1, 30)
    c = np.asarray(base, float)[None, :] + np.outer(t * L, d) + np.outer(droop * t ** 2, [0.0, 1.0])
    seg = np.diff(c, axis=0)
    tg = np.vstack([seg, seg[-1:]]); tg /= np.linalg.norm(tg, axis=1)[:, None]
    nn = np.c_[-tg[:, 1], tg[:, 0]]
    wd = (0.4 + (w - 0.4) * np.sin(np.pi * t ** 0.8)) / 2
    wd[-1] = 0.02
    return Polygon(np.vstack([c + nn * wd[:, None], (c - nn * wd[:, None])[::-1]])).buffer(0)


STAR = np.array([26.9, 9.8])        # the star (mm)
BEAM_TIP = np.array([25.7, 15.0])   # its beam points down at the donkey
H_FAR = 19.2                        # the far bank (Egypt) behind him
APEX = (8.2, 10.6)                  # the pyramid
FISH_AT = (10.57, 29.08)            # the fish (mm)


def build(style):
    H = place(hippo("wade"), SC, OX, OY, mirror=True)
    Pt = H["Pt"]
    WATER = OY + SC * WL_LOCAL
    above = box(-10, -10, 45, WATER)
    below = box(-10, WATER, 45, 45)
    sil = clean(H["silhouette"].intersection(above))
    halo = ((12.4, 20.6), 3.9)                                    # above the water, round his head

    # ---------------- the donkey stands on his hips, facing the way he goes ----------------
    D = donkey()
    DS = 0.95
    hoof = Pt((3.0, -11.95))                                      # where its hind hooves stand on his back
    from shapely import affinity

    def DT(g):
        return affinity.affine_transform(g, [-SC * DS, 0, 0, SC * DS, hoof[0] + SC * DS * 0.9, hoof[1] + 0.12])

    def DP(p):
        return (hoof[0] + SC * DS * 0.9 - SC * DS * p[0], hoof[1] + 0.12 + SC * DS * p[1])

    donkey_sil = clean(DT(D["sil"]).difference(H["body"]))
    bundle = clean(DT(D["pack"]))
    blanket = clean(DT(D["blanket"]))
    # a Nile fish swims alongside his chin, down in the deep water (it also pins the window's scale)
    FC, FL = np.array(FISH_AT) + (-0.2, 0.0), 3.2
    fish_body = smooth([(FC[0] - 0.5 * FL, FC[1] + 0.05), (FC[0] - 0.3 * FL, FC[1] - 0.42), (FC[0] + 0.05 * FL, FC[1] - 0.62),
                        (FC[0] + 0.3 * FL, FC[1] - 0.45), (FC[0] + 0.42 * FL, FC[1] - 0.1),
                        (FC[0] + 0.3 * FL, FC[1] + 0.35), (FC[0] + 0.0 * FL, FC[1] + 0.55),
                        (FC[0] - 0.3 * FL, FC[1] + 0.42)], n=10)
    fish_tail = Polygon([(FC[0] + 0.28 * FL, FC[1] - 0.32), (FC[0] + 0.66 * FL, FC[1] - 0.95),
                         (FC[0] + 0.56 * FL, FC[1] - 0.05), (FC[0] + 0.66 * FL, FC[1] + 0.85),
                         (FC[0] + 0.28 * FL, FC[1] + 0.25)])
    fish = clean(unary_union([fish_body, fish_tail]).buffer(0.1).buffer(-0.1))
    gill = LineString(catmull([(FC[0] - 0.22 * FL, FC[1] - 0.4), (FC[0] - 0.15 * FL, FC[1]), (FC[0] - 0.22 * FL, FC[1] + 0.35)], n=6))
    parts = [sil, donkey_sil, fish]
    leads = [l.intersection(above) for l in H["leads"]]
    leads += [H["body"].exterior.intersection(donkey_sil.buffer(0.05)),       # his back under its hooves
              bundle.exterior, blanket.exterior.difference(bundle.buffer(0.02)), DT(D["strap"]).intersection(bundle)]

    def role_of(pt, pane):
        if fish.buffer(0.03).contains(pt):
            return "fish"
        if bundle.buffer(0.03).contains(pt):
            return "bundle"
        if blanket.buffer(0.03).contains(pt):
            return "blanket"
        if donkey_sil.buffer(0.03).contains(pt):
            return "donkey"
        return hippo_role(H, pt)

    # ---------------- the scene (mm) ----------------
    # the pyramid on the far bank, behind his head: lit face on the left, shaded face on the right
    ridge_foot = (10.6, H_FAR + 0.6)
    pyr_lit = Polygon([APEX, (-2.0, H_FAR + 0.6), ridge_foot])
    pyr_shade = Polygon([APEX, ridge_foot, (15.4, H_FAR + 0.6)])

    # a date palm on the far bank, in front of the pyramid
    crown = np.array([5.7, 12.6])
    trunk = Polygon(np.vstack([catmull([(6.4, H_FAR + 0.6), (6.15, 16.5), (5.8, 14.4), (5.35, crown[1])], n=8),
                               catmull([(6.05, crown[1]), (6.45, 14.4), (6.85, 16.5), (7.2, H_FAR + 0.6)], n=8)])).buffer(0)
    fronds = [frond(crown, a, L, 1.15, dr) for a, L, dr in
              [(-162, 1.8, 0.9), (-108, 2.3, 0.6), (-52, 2.9, 1.1), (-6, 3.2, 1.7)]]
    knob = Point(*crown).buffer(0.6, 24)

    # the star, and its beam falling on the donkey
    star = star_shape(STAR, 1.9, 0.7)
    d = BEAM_TIP - STAR; L_ = np.linalg.norm(d); d /= L_
    nb = np.array([-d[1], d[0]])
    beam = Polygon([tuple(STAR + nb * 0.75), tuple(BEAM_TIP), tuple(STAR - nb * 0.75)])
    SMALL_STARS = [(4.9, 7.6), (12.3, 3.5), (8.9, 5.0), (30.6, 14.0), (22.9, 3.0), (19.6, 17.8)]

    def scenery(ctx, fr):
        T = ctx.T
        regs = [{"poly": T(box(-5, -5, 40, H_FAR + 0.5)), "role": "night"}]           # night sky: dark glass
        regs.append({"poly": T(clean(pyr_shade)), "role": "pyr_shade"})
        regs.append({"poly": T(clean(pyr_lit)), "role": "pyr_lit"})
        for f in fronds:
            regs.append({"poly": T(clean(f)), "role": "frond"})
        regs.append({"poly": T(clean(trunk.union(knob))), "role": "trunk"})
        regs.append({"poly": T(box(-5, H_FAR, 40, WATER + 0.5)), "role": "sand"})    # the far bank, Egypt, in front
        # the Nile
        regs.append({"poly": T(box(-5, WATER, 40, 40)), "role": "nile"})
        # under the surface: the rest of him, walking along the bottom of the Nile (seen through the water)
        sub = H["silhouette"].intersection(below)
        sub_far = H["far"].difference(H["body"]).difference(H["near"]).intersection(below)
        sub_leads = [l.intersection(below) for l in H["leads"]]
        regs.append({"poly": T(clean(sub)), "role": "sub_hide", "leads": [T(l) for l in sub_leads]})
        regs.append({"poly": T(clean(sub_far)), "role": "sub_far"})
        regs.append({"poly": T(clean(beam)), "role": "starlight"})
        regs.append({"poly": T(clean(star)), "role": "star"})
        return regs

    # ---------------- textures (mm) ----------------
    LIGHT = np.array([-0.6, -0.8])

    def hide(pane, ctx):
        """His lit head, and the donkey: clear glass, a few shading strokes away from the light."""
        away = pane.difference(translate(pane, LIGHT[0] * 0.75, LIGHT[1] * 0.75))
        return hatch(away.buffer(-0.1), 0.3, -35)

    def body_hide(pane, ctx):
        """His great grey-purple body (heraldic purple: hatched one way)."""
        return hatch(pane.buffer(-0.1), 0.52, -45)

    def night(pane, ctx):
        """Dark glass (cross-hatch) with a few small clear stars."""
        reg = pane.buffer(-0.08)
        out, holes = [], []
        for p in SMALL_STARS:
            c = ctx.Tp([p])[0]
            sp = star_shape(c, 0.45, 0.16, n=4)
            if pane.buffer(-0.3).contains(sp):
                out.append(sp.exterior)
                holes.append(sp.buffer(0.18, join_style=2))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.36, 45) + hatch(reg, 0.36, -45)

    def starlight(pane, ctx):
        """The star's beam: fine streaks running down it."""
        reg = pane.buffer(-0.12)
        c = np.asarray(ctx.Tp([STAR])[0])
        out = []
        for a in np.linspace(0, 2 * np.pi, 400, endpoint=False):
            out += flat(LineString([c, c + 45 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        return [l for l in out if l.length > 0.2]

    def nile(pane, ctx):
        """The Nile by night: rows of small waves."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.5)):
            x = x0 - (0.55 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString(catmull([(x, y), (x + 0.3, y - 0.14), (x + 0.6, y), (x + 0.9, y)], n=6)).intersection(reg))
                x += 1.25
        return out

    def sub_hide(pane, ctx):
        """His body under the water: the same purple glass as above, but paler (sparser), with a few
        long ripples of the river running across it."""
        reg = pane.buffer(-0.12)
        out = hatch(reg, 0.8, -45)
        x0, y0, x1, y1 = pane.bounds
        for j, y in enumerate(np.arange(WATER + 1.0, y1, 1.6)):
            x = x0 - (0.8 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString(catmull([(x, y), (x + 0.4, y - 0.15), (x + 0.8, y), (x + 1.2, y + 0.0)],
                                               n=6)).intersection(reg))
                x += 2.6
        return out

    def pyr_lit_t(pane, ctx):
        """Sandstone courses on the lit face."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        return [g for y in np.arange(y0 + 0.6, y1, 0.7) for g in flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))]

    def sand(pane, ctx):
        """The far bank: sand (gold, dotted)."""
        reg = pane.buffer(-0.18)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.2, y1, 0.5)):
            for x in np.arange(x0 + (0.3 if j % 2 else 0), x1, 0.6):
                if reg.contains(Point(x, y)):
                    out.append(Point(x, y).buffer(0.07, 8).exterior)
        return out

    textures = {"hide": body_hide, "hide_head": hide, "hide_muzzle": hide, "hide_jaw": hide, "hide_ear": hide,
                "hide_far": lambda p, c: hatch(p.buffer(-0.08), 0.32, 60) + hatch(p.buffer(-0.08), 0.32, -30),
                "hide_belly": lambda p, c: hatch(p.buffer(-0.1), 0.36, 90),
                "donkey": hide, "bundle": lambda p, c: hatch(p.buffer(-0.08), 0.34, 0),
                "blanket": lambda p, c: hatch(p.buffer(-0.08), 0.34, 90),
                "night": night, "starlight": starlight, "star": lambda p, c: [],
                "nile": nile, "sand": sand, "pyr_lit": pyr_lit_t,
                "fish": lambda p, c: [g for y in np.arange(p.bounds[1] + 0.35, p.bounds[3], 0.42)
                                      for g in flat(LineString(catmull([(p.bounds[0], y), ((p.bounds[0] + p.bounds[2]) / 2, y - 0.25),
                                                                        (p.bounds[2], y)], n=8)).intersection(p.buffer(-0.12)))],
                "sub_hide": sub_hide, "sub_far": lambda p, c: hatch(p.buffer(-0.1), 0.5, 0) + nile(p, c),
                "pyr_shade": lambda p, c: hatch(p.buffer(-0.1), 0.36, 60),
                "frond": lambda p, c: hatch(p.buffer(-0.08), 0.4, 45),
                "trunk": lambda p, c: hatch(p.buffer(-0.08), 0.36, 90)}

    details = [d.intersection(above) for d in H["details"]] + H["nails"]          # toenails on his walking feet
    details += [DT(D["mane"]), DT(D["nostril"]), gill]

    return Subject(
        name="behemoth-hippo-nile",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=[H["eye"], (DP(D["eye"][0]), D["eye"][1] * SC * DS), ((FC[0] - 0.33 * FL, FC[1] - 0.12), 0.14)],
        halo=halo,
        scenery=scenery,
        textures=textures,
        sky_rays=0,
    )
