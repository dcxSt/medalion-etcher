"""Pavo the Peacock - at the fountain of life (reverse of pavo-peacock).

The early Christians believed that the flesh of the peacock never decayed, and so carved him
beside the fountain of life on their tombs, as a sign of eternal life. Pavo considers this the
least they could have done.

A formal, symmetrical emblem, like a Byzantine carving on a gold mosaic ground. The fountain of
life is a deep chalice on a knopped stem, brimming with water; Pavo stands on its rim and bows
his neck to drink (rings spread on the water from his beak). Behind him his train is fanned
round the hole: the feathers radiate from behind the jewelled collar like the lights of a rose
window, each ending in an eye-spot, three rows of them laid out symmetrically about the axis, its
edge scalloped round the eyes. A vine springs from each side of the cup into the lower corners,
with a bunch of grapes, two leaves and a curling tendril.

The peacock comes from _pavo_peacock_common.py (the front draws the same bird). Design units are
mm on the medallion; the eye-spots are parts of the subject and sit close to the collar and the
ring, and the vines' leaves touch the ring, which pins the builder's placement at scale ~1. The
train and the ground are scenery drawn in mm (the train is centred on the hole itself). Y down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pavo_peacock_common import (HOLE, PAVO_TEXTURES, blade, catmull, eye_paint, pavo, pavo_role,  # noqa: E402
                                  place, seal_subject, seal_thin, shaft_to, smooth, train_eyes, train_outline)

from medallion_lib import Subject, tex_dots, tex_hatch  # noqa: E402

BIRD = dict(mirror=False, s=1.1, dx=8.75, dy=24.95)
Y_TOP = 9.0                    # above this the train fills the field right up to the ring
CORE_R = 9.9                   # the train's core round the hole (behind the bird's back)
CX = 17.5                      # the chalice's axis
YC, RX, RY = 25.9, 5.8, 1.0   # the mouth: an ellipse (the water inside it)
Y_G = 31.05                    # the ground (the foot of the chalice stands on it)


def chalice():
    """The chalice of the fountain of life: a deep round cup brimming with water (its mouth an ellipse, seen
    a little from above), a knopped stem and a flared foot standing on the ground (mm)."""
    mouth = affinity.scale(Point(CX, YC).buffer(1.0, 64), RX, RY)
    side = [(CX - RX, YC), (CX - RX + 0.12, YC + 0.95), (CX - RX + 0.75, YC + 1.9), (CX - RX + 1.9, YC + 2.6),
            (CX - 1.5, YC + 2.95), (CX - 0.62, YC + 3.05)]
    cup = Polygon(side + [(2 * CX - x, y) for x, y in side[::-1]]).buffer(0)
    cup = unary_union([cup, mouth])
    y_s0, y_s1 = YC + 2.9, Y_G - 1.0
    stem = Polygon([(CX - 0.55, y_s0), (CX + 0.55, y_s0), (CX + 0.5, y_s1), (CX - 0.5, y_s1)])
    knop = affinity.scale(Point(CX, (y_s0 + y_s1) / 2 + 0.05).buffer(1.0, 32), 1.05, 0.52)
    foot = smooth([(CX - 0.6, y_s1 - 0.1), (CX + 0.6, y_s1 - 0.1), (CX + 1.6, Y_G - 0.55), (CX + 2.9, Y_G - 0.12),
                   (CX + 3.0, Y_G), (CX - 3.0, Y_G), (CX - 2.9, Y_G - 0.12), (CX - 1.6, Y_G - 0.55)], n=8)
    foot = foot.intersection(box(0, 0, 40, Y_G))
    shape = unary_union([cup, stem, knop, foot]).buffer(0.06).buffer(-0.06)
    band = LineString([(CX - RX - 1, YC + 1.55), (CX + RX + 1, YC + 1.55)])     # a gilt band round the cup
    return dict(shape=shape, mouth=mouth, bowl=cup, stem=stem, knop=knop, foot=foot, band=band)


VINE = dict(stem=[(12.1, 27.55), (10.7, 27.45), (9.3, 26.85), (8.3, 25.75), (7.75, 24.35), (7.75, 22.9),
                  (8.2, 21.85), (8.95, 21.35)],
            stem_w=[0.36, 0.35, 0.33, 0.31, 0.29, 0.27, 0.25, 0.24],
            tendril=[(8.95, 21.35), (9.55, 21.4), (9.8, 21.85), (9.55, 22.25), (9.15, 22.05)],
            bunch=(10.75, 28.05), ped=[(10.7, 27.45), (10.75, 27.8)],
            leaves=[((7.75, 22.75), -150.0, 1.05), ((8.05, 24.95), 172.0, 1.0)])


def vine_leaf(base, ang, k):
    """A vine leaf (mm): three pointed lobes and two small ones at the base, its stalk at `base`, pointing
    along `ang` (deg, 0 = +x, y down). Returns the leaf and its three main veins."""
    half = [(0.0, 0.05), (0.6, 0.28), (1.12, 0.02), (0.98, -0.42), (1.35, -0.98), (0.8, -1.2), (0.55, -1.75),
            (0.0, -2.05)]
    pts = half + [(-x, y) for x, y in half[-2:0:-1]]
    a = np.radians(ang + 90.0)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    T = lambda q: [tuple(np.asarray(base) + R @ (np.array(p) * k)) for p in q]
    leaf = Polygon(catmull(T(pts), closed=True, n=6)).buffer(0)
    hub = (0.0, -0.45)
    veins = [LineString(T([hub, (0.0, -2.3)])), LineString(T([hub, (1.35, -1.05)])), LineString(T([hub, (-1.35, -1.05)]))]
    return leaf, veins


def vine(sg, V=None):
    """One vine springing from behind the cup (sg = +1 right, -1 left): a stem sweeping out and up into the
    lower corner and ending in a curling tendril, two vine leaves on its outer side and a bunch of grapes
    hanging from it beside the cup (mm). VINE is drawn for the left side; the right is its mirror image."""
    V = V or VINE
    X = lambda x: CX - sg * (x - CX)
    P = lambda pts: [(X(x), y) for x, y in pts]
    stem = blade(P(V["stem"]), V["stem_w"], n=10)
    tendril = blade(P(V["tendril"]), [0.24, 0.22, 0.2, 0.2, 0.18], n=8)
    grapes = []
    gx, gy = V["bunch"]
    for n_, dy in [(3, 0.0), (2, 0.92), (1, 1.84)]:
        for i in range(n_):
            grapes.append(Point(X(gx + (i - (n_ - 1) / 2) * 1.06), gy + dy).buffer(0.55, 24))
    bunch = unary_union(grapes)
    peduncle = blade(P(V["ped"]), [0.36, 0.36], n=3)
    leaves, veins = [], []
    for (bx, by), ang, k in V["leaves"]:
        a2 = ang if sg < 0 else 180.0 - ang
        lf, vn = vine_leaf((X(bx), by), a2, k)
        leaves.append(lf)
        veins += [v.intersection(lf) for v in vn]
    leaf = unary_union(leaves)
    shape = unary_union([stem, tendril, bunch, peduncle, leaf]).buffer(0.03).buffer(-0.03)
    return dict(shape=shape, grapes=grapes, bunch=bunch, leaf=leaf, veins=veins,
                lines=unary_union([stem, tendril, peduncle]))


def build(style):
    B = place(pavo("drink"), **BIRD)
    Z, M = B["zones"], B["marks"]
    CH = chalice()
    bird = unary_union(B["parts"])

    # the eye-spots of the train are parts of the subject (bold rings), clear of the bird, the chalice and the
    # vines; an eye is kept only if its mirror image is too, so the emblem stays symmetric
    VINES = [vine(1), vine(-1)]
    solid_parts = unary_union(B["parts"] + [CH["shape"]] + [v["shape"] for v in VINES])
    EYES = train_eyes(avoid=solid_parts, symmetric=True)
    eye_u = unary_union([e["poly"] for e in EYES])
    leaf_u = unary_union([v["leaf"] for v in VINES])
    bunch_u = unary_union([v["bunch"] for v in VINES])
    parts = B["parts"] + [CH["shape"]] + [v["shape"] for v in VINES] + [e["poly"] for e in EYES]
    leads = list(B["leads"]) + [CH["mouth"].exterior.difference(bird.buffer(-0.02)),
                                CH["knop"].exterior, CH["foot"].exterior,
                                CH["band"].intersection(CH["bowl"]).difference(CH["mouth"].buffer(0.3)),
                                CH["bowl"].boundary.intersection(unary_union([v["shape"] for v in VINES]).buffer(0.05)),
                                bird.exterior.intersection(CH["shape"].buffer(0.05))]
    for v in VINES:
        leads += [g.exterior for g in v["grapes"]]
        leads += [v["leaf"].boundary.difference(v["lines"].buffer(-0.02))]
    leads = [g for g in leads if not g.is_empty]

    def role_of(pt, pane):
        if eye_u.buffer(0.03).contains(pt):
            return "eye"
        if bird.buffer(0.03).contains(pt):
            return pavo_role(Z, pt)
        if CH["mouth"].contains(pt):
            return "water"
        if leaf_u.buffer(0.03).contains(pt):
            return "leaf"
        if bunch_u.buffer(0.03).contains(pt):
            return "grape"
        if CH["knop"].buffer(0.03).contains(pt):
            return "gold"
        if CH["bowl"].buffer(0.03).contains(pt):
            return "gold" if pt.y < YC + 1.55 else "cup"
        if CH["foot"].buffer(0.03).contains(pt):
            return "foot"
        return "stem"

    # ---------------- the train and the rest of the field (mm) ----------------
    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.array(fr["hole_c"])
        regs = [{"poly": Point(*fr["c0"]).buffer(20), "role": "mosaic_gold"}]
        # the train: a core round the hole and a lobe round every eye (its edge scalloped like the end of a
        # real train), a shaft from the hole to every eye; below his back it gives way to the gold ground,
        # so his outline reads clearly
        T_eyes = [dict(e, c=ctx.Tp(e["c"]), al=e["al"] * ctx.k, aw=e["aw"] * ctx.k) for e in EYES]
        fan = train_outline(T_eyes, hc, core_r=CORE_R)
        fan = unary_union([fan, box(0, 0, 35, Y_TOP)])          # at the top it runs into the ring
        shafts = [shaft_to(hc, e) for e in T_eyes]
        regs.append({"poly": fan, "role": "plume", "leads": shafts})
        # the ground the chalice stands on: level, from its foot down to the ring
        regs.append({"poly": box(-5, ctx.Tp([(0, Y_G)])[0][1], 40, 40), "role": "ground"})
        seal_thin(regs, fr)                 # hairlines where leads meet at shallow angles: fill with lead
        return regs

    # ---------------- textures (mm) ----------------
    def plume(pane, ctx):
        """A feather of the train: fine barbs running out along it (radial from the hole)."""
        c = pane.representative_point()
        a = np.degrees(np.arctan2(c.y - HOLE[1], c.x - HOLE[0]))
        return tex_hatch(pane, 0.45, a)

    def eye(pane, ctx):
        """The eye-spot: bright glass, its dark heart and a fine bronze ring."""
        pt = pane.representative_point()
        e = min(EYES, key=lambda e: Point(*ctx.Tp(e["c"])).distance(pt))
        return eye_paint(pane, ctx.Tp(e["c"]), e["a"], e["al"] * ctx.k, e["aw"] * ctx.k)

    def mosaic_gold(pane, ctx):
        """The ground of the window: gold (dots), like the gold ground of a Byzantine mosaic."""
        return tex_dots(pane, 0.6, 0.075)

    VEINS = [l for v in VINES for l in v["veins"]]

    def leaf_t(pane, ctx):
        """A vine leaf: green (diagonal lines) with its three main veins painted on."""
        reg = pane.buffer(-0.1)
        veins = [ctx.T(l).intersection(reg) for l in VEINS]
        return tex_hatch(pane.difference(unary_union([ctx.T(l) for l in VEINS]).buffer(0.16)), 0.42, 45) + \
            [g for g in veins if not g.is_empty]

    def cup(pane, ctx):
        """The cup below its gilt band: bright silver, fluted (curved lines running down round the bowl)."""
        reg = pane.buffer(-0.15)
        out = []
        for t in np.linspace(-0.8, 0.8, 7):
            xa, xb = CX + t * RX, CX + t * 1.4
            pts = ctx.Tp(catmull([(xa, YC + 1.2), ((xa + xb) / 2 + t * 0.6, YC + 2.3), (xb, YC + 3.4)], n=8))
            out.append(LineString(pts).intersection(reg))
        return [g for g in out if not g.is_empty and g.length > 0.25]

    def water(pane, ctx):
        """The water of life, brimming in the cup: level ripples, and rings spreading from where he drinks."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        tip = ctx.Tp(np.array(Z["beak"].exterior.coords)).max(axis=0)
        bc = np.array([ctx.Tp(np.array(Z["beak"].exterior.coords))[:, 0].mean(), tip[1]])
        ell = lambda r: affinity.scale(Point(*bc).buffer(r, 48), 1.0, 0.42)     # rings on a level surface
        rings = [ell(r).exterior.intersection(reg) for r in (0.8, 1.4, 2.0)]
        reg = reg.difference(ell(2.3))
        out = [g for g in rings if not g.is_empty]
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.42)):
            x = x0 - (0.55 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 1.1, y)]).intersection(reg))
                x += 1.5
        return out

    leads = leads + seal_subject(parts, leads)          # scraps of glass too small to etch: fill with lead

    return Subject(
        name="pavo-peacock-fountain",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=[M["eye"]],
        scenery=scenery,
        sky_rays=0,
        textures=dict(PAVO_TEXTURES, **{
            "plume": plume, "eye": eye, "mosaic_gold": mosaic_gold, "water": water, "cup": cup, "leaf": leaf_t,
            "foot": lambda p, c: [], "stem": lambda p, c: [], "grape": lambda p, c: [],     # bright silver, grapes
            "ground": lambda p, c: tex_hatch(p, 0.42, 0)}),                                  # a level floor
    )
