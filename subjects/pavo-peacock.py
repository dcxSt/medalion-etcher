"""Pavo the Peacock - arriving on one of Solomon's ships of Tarshish (1 Kings 10:22).

"Once every three years came the navy of Tharshish, bringing gold, and silver, ivory, and apes,
and peacocks." Pavo arrived in Jerusalem on one of Solomon's ships of Tarshish, and spent the
rest of his life displaying in the palace gardens.

A tubby Phoenician round ship runs in before the wind on a level sea, its square sail full, a
wicker fence along its rail, its stem and stern posts curling out in volutes. Pavo stands on the
foredeck at the bow, crest up, chest out, and has filled the whole sky with his train: the
feathers radiate from the hole of the medallion like the lights of a rose window, each shaft
ending in an eye-spot, the eyes fanning out behind him (some half hidden by his back, the sail
and the ship). Amidships stands a domed chest of gold; a small ape hangs by both arms from the
yard in front of the sail, looking out at us, its tail curled.

The peacock comes from _pavo_peacock_common.py (the reverse draws the same bird). Design units are
millimetres on the medallion; the hull touches the ring at both ends and the bird and the yard come
close to the collar, which pins the builder's placement at scale ~1. The train (sky), its eye-spots
and the sea are scenery drawn in mm (the train is centred on the hole itself). Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pavo_peacock_common import (HOLE, PAVO_TEXTURES, blade, catmull, eye_paint, pavo, pavo_role,  # noqa: E402
                                  place, seal_subject, seal_thin, shaft_to, smooth, train_eyes)

from medallion_lib import Subject, tex_dots, tex_hatch  # noqa: E402

BIRD = dict(mirror=False, s=0.92, dx=19.45, dy=23.32)
Y_W = 27.3                       # the waterline (level)
MX = 8.3                        # the mast
Y_YARD, Y_FOOT = 13.3, 18.6      # the yard and the foot of the sail


def hull():
    """The merchant ship's hull above the water (mm): a tubby round-bellied 'round ship', its sheer sweeping up
    at both ends into a stern post and a stem post that each end in an outward-curling volute (thin enough to
    fill solid with lead). A wicker fence runs along the rail to keep the cargo aboard."""
    sheer = [(6.3, 21.5), (7.7, 22.75), (10.5, 23.4), (15.0, 23.7), (19.0, 23.55), (21.5, 23.3), (25.2, 23.3),
             (27.2, 22.55), (28.3, 21.4)]
    bottom = [(28.3, 21.4), (29.05, 23.1), (28.6, 25.1), (27.1, Y_W), (8.4, Y_W), (6.5, 25.6), (5.6, 23.4)]
    body = Polygon(catmull(sheer + bottom[1:], closed=True, n=8)).buffer(0)
    body = body.buffer(0.1, join_style="round").buffer(-0.1, join_style="round")
    stern = blade([(6.1, 23.0), (5.6, 21.7), (5.45, 20.45), (5.0, 19.75), (4.5, 19.85), (4.4, 20.45), (4.8, 20.75)],
                  [0.44, 0.44, 0.44, 0.44, 0.44, 0.44, 0.44], n=8)
    prow = blade([(28.0, 22.1), (28.95, 21.0), (29.6, 20.35), (30.2, 20.45), (30.3, 21.0), (29.9, 21.25)],
                 [0.44, 0.44, 0.44, 0.44, 0.44, 0.44], n=8)
    shape = unary_union([body, stern, prow]).buffer(0.08).buffer(-0.08)
    sh = LineString(catmull(sheer, n=8))
    shx, shy = np.array(sh.coords).T
    rail_y = lambda x: np.interp(x, shx, shy)
    strakes = []
    for d in (1.2, 2.45):
        c = np.array(affinity.translate(sh, 0, d).coords)
        strakes.append(LineString(np.vstack([c[0] - (c[1] - c[0]) / np.linalg.norm(c[1] - c[0]) * 3, c,
                                             c[-1] + (c[-1] - c[-2]) / np.linalg.norm(c[-1] - c[-2]) * 3])))
    return dict(shape=shape, body=body, posts=unary_union([stern, prow]), strakes=strakes, sheer=sh, rail_y=rail_y)


def rig():
    """The mast, the yard and the square sail full of wind: straight leeches flaring a little toward a foot that
    bellies out, the sheets running down from its lower corners to the rail (mm)."""
    mast = Polygon([(MX - 0.23, 23.6), (MX + 0.23, 23.6), (MX + 0.2, Y_YARD - 0.7), (MX - 0.2, Y_YARD - 0.7)])
    x0, x1 = 5.5, 11.05
    yard = blade([(x0 - 0.3, Y_YARD), (x1 + 0.1, Y_YARD)], [0.5, 0.5], n=3)
    xl, xr = x0 - 0.3, x1 + 0.55                     # the lower corners (clews), a little wider than the head
    foot = catmull([(xr, Y_FOOT), ((x0 + x1) / 2 + 0.3, Y_FOOT + 1.0), (xl, Y_FOOT)], n=10)
    sail = Polygon([(x0, Y_YARD), (x1, Y_YARD)] + [tuple(p) for p in foot]).buffer(0)
    sheets = [LineString([(xl + 0.05, Y_FOOT), (6.15, 21.1)]), LineString([(xr - 0.05, Y_FOOT), (12.6, 23.3)])]
    return dict(mast=mast, yard=yard, sail=sail, sheets=sheets, x0=x0, x1=x1)


def ape():
    """A small ape seen from the front, hanging by both arms from the yard in front of the sail: a round dark
    head with round ears either side and a pale face, legs dangling, its long tail curled up beside it (mm)."""
    hc = np.array([7.15, 14.45])
    head = Point(*hc).buffer(0.74, 32)
    ears = [Point(*(hc + [-0.8, -0.15])).buffer(0.32, 16), Point(*(hc + [0.8, -0.15])).buffer(0.32, 16)]
    body = smooth([(6.55, 15.1), (7.75, 15.1), (7.95, 15.9), (7.6, 16.6), (6.7, 16.6), (6.35, 15.9)], n=6)
    arms = [blade([(6.55, 15.3), (6.35, 14.3), (6.2, Y_YARD + 0.05)], [0.42, 0.38, 0.36], n=5),
            blade([(7.75, 15.3), (7.95, 14.3), (8.1, Y_YARD + 0.05)], [0.42, 0.38, 0.36], n=5)]
    legs = [blade([(6.8, 16.45), (6.55, 17.0), (6.6, 17.45)], [0.42, 0.38, 0.36], n=4),
            blade([(7.5, 16.45), (7.75, 17.0), (7.7, 17.45)], [0.42, 0.38, 0.36], n=4)]
    tail = blade([(7.85, 16.3), (8.55, 16.75), (8.95, 16.3), (8.85, 15.7), (8.45, 15.65)],
                 [0.32, 0.3, 0.28, 0.26, 0.24], n=6)
    shape = unary_union([body, head, tail] + ears + arms + legs).buffer(0.04).buffer(-0.04)
    face = unary_union([Point(*(hc + [-0.24, -0.06])).buffer(0.3, 16), Point(*(hc + [0.24, -0.06])).buffer(0.3, 16),
                        affinity.scale(Point(*(hc + [0.0, 0.3])).buffer(0.34, 16), 1.15, 0.8)])
    eyes = [((hc[0] - 0.24, hc[1] - 0.1), 0.1), ((hc[0] + 0.24, hc[1] - 0.1), 0.1)]
    return dict(shape=shape, head=head, face=face, eyes=eyes)


def cargo():
    """On deck amidships: a domed chest of gold (mm)."""
    box_ = Polygon([(12.6, 23.75), (12.65, 22.3), (16.55, 22.3), (16.6, 23.75)])
    lid = smooth([(12.55, 22.35), (12.8, 21.65), (14.6, 21.35), (16.35, 21.65), (16.65, 22.35)], n=6)
    chest = unary_union([box_, lid])
    return dict(chest=chest, lid=lid, box=box_, shape=chest)


def build(style):
    B = place(pavo("proud"), **BIRD)
    Z, M = B["zones"], B["marks"]
    HU, RG, AP, CG = hull(), rig(), ape(), cargo()
    bird = unary_union(B["parts"])
    EYES = train_eyes()           # the train's eye-spots: scenery here, behind the ship, the ape and Pavo

    parts = B["parts"] + [HU["shape"], RG["mast"], RG["yard"], RG["sail"], AP["shape"], CG["shape"]]
    sail = RG["sail"]
    leads = list(B["leads"])
    post_only = HU["posts"].difference(HU["body"])
    leads += [s_.intersection(HU["shape"]).difference(post_only.buffer(-0.02)) for s_ in HU["strakes"]]
    leads += [HU["body"].boundary.intersection(HU["posts"].buffer(0.25))]
    leads += [sail.boundary.intersection(RG["yard"].buffer(0.05)), RG["yard"].boundary.intersection(sail.buffer(0.05))]
    leads += [AP["shape"].boundary.intersection(unary_union([sail, RG["yard"], RG["mast"]]).buffer(0.05))]
    leads += [CG["lid"].boundary, CG["box"].boundary]
    leads += [HU["body"].boundary.intersection(CG["chest"].buffer(0.05)),
              CG["chest"].boundary.intersection(HU["shape"].buffer(0.05)),
              HU["shape"].boundary.intersection(Z["legs"].buffer(0.05))]          # the deck under his feet
    leads = [g for g in leads if not g.is_empty]

    def role_of(pt, pane):
        if bird.buffer(0.03).contains(pt):
            return pavo_role(Z, pt)
        if AP["shape"].buffer(0.03).contains(pt):
            return "ape"
        if CG["chest"].buffer(0.03).contains(pt):
            return "gold" if CG["box"].buffer(0.02).contains(pt) else "gold_lid"
        if sail.buffer(0.03).contains(pt):
            return "sail"
        if HU["posts"].buffer(0.03).contains(pt) and not HU["body"].contains(pt):
            return "wood"
        if HU["body"].contains(pt):
            y = pt.y
            sh = np.interp(pt.x, *np.array(HU["sheer"].coords).T)
            return "rail" if y < sh + 1.3 else ("planks" if y < sh + 2.5 else "dark")
        return "wood"

    # ---------------- scenery (mm) ----------------
    VIS = []                      # the eye-spots shown (mm), filled in by scenery() for the eye texture

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.array(fr["hole_c"])
        # the whole sky is Pavo's train, fanned round the hole: a feather (a shaft from the hole) runs out to
        # every eye-spot and on past it to the ring. An eye is shown if most of it is clear of the ship, the ape
        # and Pavo (what is left of it must not be a sliver).
        SIL = fr["sil"].buffer(0.45)
        vis_eyes = []
        for e in EYES:
            v = e["poly"].difference(SIL)
            if v.area < 0.62 * e["poly"].area or v.buffer(-0.3).area < 0.35 * v.area:
                continue
            if e["poly"].bounds[3] > ctx.Tp([(0, 21.4)])[0][1]:
                continue                                  # (none resting on the deck)
            vis_eyes.append(e)
        shafts = [shaft_to(hc, e) for e in vis_eyes]
        regs = [{"poly": Point(*fr["c0"]).buffer(20), "role": "plume", "leads": shafts}]
        VIS[:] = vis_eyes
        for e in vis_eyes:
            regs.append({"poly": e["poly"], "role": "eye", "lead_mm": 0.45})
        yw = ctx.Tp([(0, Y_W)])[0][1]
        regs.append({"poly": box(-10, yw - 0.2 * ctx.k, 50, 50), "role": "sea"})     # just above the keel
        seal_thin(regs, fr)                 # hairlines where leads meet at shallow angles: fill with lead
        return regs

    # ---------------- textures (mm) ----------------
    def plume(pane, ctx):
        """The train: fine barbs running out along its feathers (radial from the hole)."""
        c = pane.representative_point()
        a = np.degrees(np.arctan2(c.y - HOLE[1], c.x - HOLE[0]))
        return tex_hatch(pane, 0.45, a)

    def eye(pane, ctx):
        """An eye-spot: bright glass, its dark heart and a fine bronze ring."""
        pt = pane.representative_point()
        e = min(VIS, key=lambda e: Point(*e["c"]).distance(pt))
        return eye_paint(pane, e["c"], e["a"], e["al"], e["aw"])

    def sea(pane, ctx):
        """Calm water: staggered level dashes."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.42)):
            x = x0 - (0.55 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 1.1, y)]).intersection(reg))
                x += 1.5
        return out

    def ape_t(pane, ctx):
        """The ape: dark fur (cross-hatched), its face left bare (clear glass)."""
        reg = pane.difference(ctx.T(AP["face"]).buffer(0.06))
        return tex_hatch(reg, 0.3, 45) + tex_hatch(reg, 0.3, -45)

    def sail_t(pane, ctx):
        """Plain sailcloth, bright against the train behind it: only the seams between its cloths, running down."""
        reg = pane.buffer(-0.2)
        out = []
        for t in (0.25, 0.5, 0.75):
            xa = RG["x0"] + t * (RG["x1"] - RG["x0"])
            pts = ctx.Tp([(xa, Y_YARD), (xa + (t - 0.5) * 1.6, Y_FOOT + 0.9)])
            out.append(LineString(pts).intersection(reg))
        return [g for g in out if not g.is_empty and g.length > 0.3]

    leads = leads + seal_subject(parts, leads)          # scraps of glass too small to etch: fill with lead

    return Subject(
        name="pavo-peacock",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=[M["eye"]] + AP["eyes"],
        details=RG["sheets"],
        scenery=scenery,
        sky_rays=0,
        textures=dict(PAVO_TEXTURES, **{
            "plume": plume, "eye": eye, "sea": sea, "sail": sail_t, "ape": ape_t,
            "rail": lambda p, c: tex_hatch(p, 0.4, 60) + tex_hatch(p, 0.4, 120),        # the wicker fence
            "planks": lambda p, c: tex_hatch(p, 0.42, 0),
            "dark": lambda p, c: tex_hatch(p, 0.34, 45) + tex_hatch(p, 0.34, -45),     # the dark lower hull
            "wood": lambda p, c: tex_hatch(p, 0.36, 90),
            "gold_lid": lambda p, c: tex_dots(p, 0.45, 0.075, inset=0.15),
        }),
    )
