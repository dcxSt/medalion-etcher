"""Sergius the Dodo - the assumption of the dodo (reverse).

When the last of his kind died out on Mauritius in 1681, Sergius was taken up into heaven
bodily on a cloud, as a mercy, and given a better pair of wings.

The same dodo as on the front, now at rest and very pleased with himself: standing on a
little cloud that floats up into the opened heavens, chest out, head thrown back and beak in
the air, eye shut in bliss. His stub of a wing is gone; a great pair of angel's wings rises
from his shoulders in a V round the hole (gold coverts along each leading edge, long white
flight feathers with rounded tips). Light pours down out of the hole in a fan of alternating
shafts - streaked light and glowing sky - between the wings, over him, and past the cloud
into the sky beneath it.

The dodo's geometry lives in _sergius_dodo_common.py (pose "ascend": same head, beak, hood
and belly as the front). Design units are mm on the medallion. The cloud is a subject part
cut just inside the ring at both ends, and the wing tips come close to the ring and collar,
which pins the builder's placement at ~1:1 (K0, OFF0). Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _sergius_dodo_common import angel_wing, dodo, fan_angles, fringe  # noqa: E402

from medallion_lib import Subject, catmull, flat, tex_dots, tex_scales  # noqa: E402

K0, OFF0 = 1.0003, (0.054, -0.106)          # where the builder places this design (mm per unit, offset in mm)
# the cloud's underside: valleys between the scallops, left -> right (its ends run out past the ring)
CLOUD_UNDER = [(3.6, 27.3), (7.0, 28.7), (10.4, 29.65), (13.9, 30.2), (17.5, 30.35), (21.1, 30.2), (24.6, 29.65),
               (28.0, 28.7), (31.4, 27.3)]
WING = dict(le=[(15.3, 20.4), (13.6, 17.4), (12.0, 15.0), (10.3, 13.3), (9.15, 10.9), (8.8, 8.6), (8.85, 7.6)],
            # trailing edge, tip -> shoulder: broad where the primaries spread up top, narrow at the root
            valleys=[(8.85, 7.6), (7.3, 9.6), (6.75, 11.9), (6.65, 14.3), (7.15, 16.75), (8.35, 19.0), (10.25, 20.65),
                     (12.4, 21.6)],
            root=[(13.6, 21.6)], depth=1.0, sweep=0.18, rake=1.5,
            cov=[(8.85, 9.4), (8.75, 11.4), (9.35, 13.4), (10.35, 15.4), (11.65, 17.4), (12.95, 19.5), (14.4, 21.9)],
            cov_depth=0.5)
# the far wing, raised behind his head into the right shoulder: the near wing's mirror, its root hidden behind
# his head and its lowest feathers ending just above his beak
FAR_WING = dict(le=[(20.6, 18.6), (22.0, 16.2), (23.6, 14.4), (25.05, 12.6), (26.0, 10.4), (26.3, 8.4), (26.2, 7.4)],
                valleys=[(26.2, 7.4), (27.75, 9.3), (28.4, 11.5), (28.55, 13.8), (27.9, 15.7)],
                root=[(25.0, 16.6), (22.5, 18.4)], depth=-0.95, sweep=0.18, rake=1.3,
                cov=[(26.2, 9.2), (26.45, 11.2), (25.9, 13.2), (24.6, 15.2), (22.2, 17.9)], cov_depth=-0.45)


def build(style):
    G = dodo("ascend")
    P, Z, M = G["parts"], G["zones"], G["marks"]

    # ---------------- the new wings ----------------
    W = angel_wing(**WING)
    wing, coverts = W["wing"], W["coverts"]
    W2 = angel_wing(**FAR_WING)

    # ---------------- the cloud he rides on: floating, billowy on top, scalloped underneath ----------------
    puffs = [(5.3, 27.4, 1.5), (8.2, 26.8, 1.7), (11.4, 26.5, 1.8), (14.8, 26.1, 1.85), (18.4, 25.9, 1.95),
             (22.0, 26.2, 1.85), (25.3, 26.6, 1.75), (28.4, 27.1, 1.6), (31.0, 27.7, 1.4)]
    under = fringe(CLOUD_UNDER, 0.55, n=10)                     # left -> right, scallops hanging down
    core = Polygon([(CLOUD_UNDER[0][0], 26.4), (CLOUD_UNDER[-1][0], 26.4)] + under[::-1]).buffer(0)
    bank = unary_union([Point(x, y).buffer(r, 48) for x, y, r in puffs] + [core]).buffer(0.25).buffer(-0.25)
    bank = bank.intersection(Point(17.5, 17.5).buffer(14.705, 256))
    # lobes: leads from each valley between the top puffs down to a valley of the underside
    lobes = []
    for (x0, y0, r0), (x1, y1, r1) in zip(puffs[:-1], puffs[1:]):
        if not 7.0 < (x0 + x1) / 2 < 28.0:
            continue
        top = ((x0 + x1) / 2, min(y0, y1) - 1.6)          # starts above the outline (clipped to the cloud)
        v = min(CLOUD_UNDER, key=lambda q: abs(q[0] - (x0 + x1) / 2 + 0.6))
        lobes.append(LineString(catmull([top, ((top[0] + v[0]) / 2 - 0.35, (top[1] + v[1]) / 2), (v[0], v[1] + 0.3)],
                                        n=10)))

    bird_parts = list(P.values())
    bird = unary_union(bird_parts)
    far = W2["wing"].difference(unary_union(bird_parts).buffer(-0.05))
    far = max(getattr(far, "geoms", [far]), key=lambda g: g.area)
    parts = [wing, far, bank] + bird_parts

    # leads, front to back: the wing (over his back), then the bird, then the cloud he stands on
    leads = [l.intersection(bird.buffer(0.01)).difference(wing) for l in G["leads"]]
    leads += [bird.boundary.difference(wing.buffer(-0.02))]
    leads += [wing.boundary, W["cov_edge"].intersection(wing)]
    leads += [l.intersection(wing) for l in W["partings"]]
    leads += [bank.boundary.difference(unary_union([bird, wing]).buffer(-0.02))]
    leads += [l.intersection(bank).difference(bird.buffer(-0.02)) for l in lobes]
    # the far wing, behind him
    leads += [W2["wing"].boundary.difference(bird.buffer(-0.02)), W2["cov_edge"].intersection(far)]
    leads += [l.intersection(far) for l in W2["partings"]]

    def role_of(pt, pane):
        if Z["legs"].buffer(0.02).contains(pt):
            return "shank"
        if bank.buffer(0.03).contains(pt) and not bird.contains(pt) and pt.y > 24.5:
            return "cloud"
        if wing.buffer(0.03).contains(pt):
            return "coverts" if coverts.buffer(0.03).contains(pt) else "clear"
        if far.buffer(0.03).contains(pt) and not bird.contains(pt):
            return "coverts" if W2["coverts"].buffer(0.03).contains(pt) else "clear"
        if Z["hook"].buffer(0.02).contains(pt):
            return "dark"
        if Z["beak"].buffer(0.02).contains(pt):
            return "gold"
        if Z["tail"].buffer(0.02).contains(pt):
            return "clear"
        if Z["face"].buffer(0.02).contains(pt):
            return "clear"
        if Z["hood"].buffer(0.02).contains(pt):
            return "blue"
        if Z["belly"].buffer(0.02).contains(pt):
            return "belly"
        return "plumage"

    # ---------------- scenery: light pouring down from the opened heavens ----------------
    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.006 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.15:
            print(f"WARNING: placement moved (k={ctx.k:.4f}, off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})): the cloud "
                  "is cut for K0, OFF0 - re-check its ends against the ring and update K0, OFF0")
        hc = np.asarray(fr["hole_c"])
        regs = [{"poly": Point(17.5, 17.5).buffer(20), "role": "heaven"}]
        # the shafts' edges are chosen so none of them cuts a sliver out of the sky (the last wedge, up behind the
        # collar on the left, is left whole: an edge there cut a crumb from the corner by the ring)
        ANG = fan_angles(fr["avail"], hc, -58.0, 204.0, w_min=11.0, w_max=17.0) + [238.0]
        for i, (a0, a1) in enumerate(zip(ANG[:-1], ANG[1:])):
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                 for a in np.linspace(a0, a1, 8)]
            regs.append({"poly": Polygon(pts), "role": "beam" if i % 2 == 0 else "heaven"})
        return regs

    # ---------------- textures (mm) ----------------
    def beam(pane, ctx):
        """A shaft of light: fine streaks straight out of the hole."""
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        out = []
        for a in np.linspace(0, 2 * np.pi, 220, endpoint=False):
            out += flat(LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        return out

    def heaven(pane, ctx):
        """The glowing sky between the shafts: rings round the hole."""
        reg = pane.buffer(-0.1)
        hc = Point(*ctx.hole_c)
        out = []
        for r in np.arange(7.6, 30, 0.5):
            out += flat(hc.buffer(r, 200).exterior.intersection(reg))
        return out

    def cloud(pane, ctx):
        """Cloud: clear and bright, a few soft lines following the scallops of its underside."""
        reg = pane.buffer(-0.15)
        und = np.asarray(ctx.T(LineString(under)).coords)
        out = []
        for d in (0.45, 0.85, 1.25):
            out += [l for l in flat(LineString(und + [0, -d]).intersection(reg)) if l.length > 0.9]
        return out

    def belly(pane, ctx):
        """Soft breast and belly: a few lines following the round underside (as on the front)."""
        reg = pane.buffer(-0.12)
        body = ctx.T(P["body"])
        out = []
        for d in (0.45, 0.9, 1.4):
            out += flat(body.buffer(-d).exterior.intersection(reg))
        cy = body.centroid.y
        return [l for l in out if l.centroid.y > cy + 0.6 and l.length > 0.6]

    def plumage(pane, ctx):
        return [l for l in tex_scales(pane, 0.62) if l.length > 0.45]

    def coverts_tex(pane, ctx):
        """Gold coverts: a field of dots (the style's gold), without stray single dots in narrow necks."""
        dots = tex_dots(pane, 0.55, 0.08)
        cs = [np.array(d.centroid.coords[0]) for d in dots]
        return [d for d, c in zip(dots, cs) if sum(np.hypot(*(c - o)) < 0.8 for o in cs) >= 3]

    def shank(pane, ctx):
        """Scaly shanks: short rings across the leg."""
        reg = pane.buffer(-0.06)
        x0, y0, x1, y1 = pane.bounds
        return [LineString([(x0 - 1, yy - 0.15), (x1 + 1, yy + 0.15)]).intersection(reg) for yy in np.arange(y0 + 0.3, y1, 0.38)]

    return Subject(
        name="sergius-dodo-ascent",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=[],
        details=[M["lid"]],
        halo=None,
        scenery=scenery,
        sky_rays=0,
        textures={"beam": beam, "heaven": heaven, "cloud": cloud, "belly": belly, "plumage": plumage,
                  "coverts": coverts_tex, "shank": shank},
    )
