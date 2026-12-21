"""Corvus the Raven - bread for Elijah at the brook Cherith (front).

"And the ravens brought him bread and flesh in the morning, and bread and flesh in the evening;
and he drank of the brook" (1 Kings 17:6). Years after the Ark, Corvus made amends: morning and
evening, all through the drought, he flew bread to the prophet hidden in the ravine of Cherith,
and never once ate any of it himself.

Morning in the rocky ravine. Corvus (the shared bird in _corvus_raven_common.py, pose "fly"), haloed,
comes in to land at the mouth of the prophet's cave: his near wing raised over his back with its graded,
fingered primaries spread against the light, the wedge of his tail fanned down to brake, one strong
black foot thrust forward, and a round loaf, scored with a cross, held in the tip of his great beak.
The cave is a dark rough arch at the foot of the faceted cliff that fills the right shoulder (lit
facets stippled, shadowed ones hatched; light from the upper left); the loaf hangs right in front of
its dark mouth. Elijah is only implied by his cave. Below, the brook Cherith runs out from under the
raven, its current lines winding down past the cave toward a pebbly near shore; a low faceted bank on
the left. Morning light pours down from the hole in a fan of shafts around the raised wing, so his
dark silhouette is seen against light. The motion here (the diagonal of his body, the raised wing, the
fanned rays and the running water) is the opposite of the still, level reverse.

Design units are ~mm on the medallion; the builder lands at ~1.010 mm/unit. Placement: the near shore
is a subject part cut just inside the ring (its ends cut radially while still ~0.8 mm deep), which
pins the scale; left free, the builder grew him until his wing pressed against the collar. The wing is
swung down about the shoulder (FLY["wing_rot"]) so it clears the collar by ~0.7 mm. All scenery is
drawn through ctx.T, so it follows him if the placement drifts. Notes:
  * the cliff's hidden edges run behind the collar, the halo and his head, so no strip of sky is
    left between them; the cave's left edge passes steeply behind the beak and loaf;
  * the halo is a full nimbus round his head (beak and loaf in front of it); its centre and radius
    were searched so its rims cut no scraps between the beak, the hackle tips and the cliff (a small
    halo showing only above the crown read as a crest); the sky fan's angles are chosen on the sky
    with narrow necks (the gaps between the fingers) opened away, since the leads pinch those off.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _corvus_raven_common import (curve, fan_angles, fly, hatch, raven_role, raven_textures,  # noqa: E402
                                  rock_facets, tidy, wedge)

from medallion_lib import Subject, catmull, flat  # noqa: E402

CAVE_FOOT = 26.75              # where the cave's mouth meets the water
WATER_Y = 28.6                 # the brook's far bank on the left
SHORE_Y, SHORE_HALF = 30.4, 5.4   # the near shore: a subject strip hugging the ring, which pins the placement
HALO = ((21.6, 16.8), 4.3)    # round his head, the beak and loaf in front (searched: its rim leaves no scraps)


def build(style):
    G = fly()
    P, M = G["parts"], G["marks"]
    rv_role = raven_role(G)
    # the near shore of the brook, pebbles at our feet: a subject part cut to the builder's allowed circle, so the
    # builder cannot grow him into the empty water (left free, it pushed his wing against the collar)
    xs_ = np.linspace(-5, 40, 240)
    band = Polygon(list(zip(xs_, SHORE_Y + 0.13 * np.sin(xs_ / 0.9))) + [(40, 40), (-5, 40)]).buffer(0).intersection(
        Point(17.5, 17.5).buffer(14.705, 256))
    # its ends cut radially while it is still ~0.8 mm deep (run out to the ring, they tapered into black commas)
    a = np.arcsin(SHORE_HALF / 14.705)
    fan = Polygon([(17.5, 17.5)] + [(17.5 + 30 * np.sin(t), 17.5 + 30 * np.cos(t)) for t in np.linspace(-a, a, 30)])
    shore = band.intersection(fan)

    def role_of(pt, pane):
        if shore.buffer(0.03).contains(pt):
            return "cr_shore"
        return rv_role(pt) or "rv_body"

    # ---------------- scenery (design units ~ mm, drawn through ctx.T) ----------------
    # the right wall of the ravine: faceted rock filling the right shoulder up to the collar and his halo,
    # its skyline at the top right
    cliff = Polygon([(22.0, 9.0), (23.5, 8.6), (25.2, 6.5), (26.5, 6.9), (27.7, 4.9), (29.0, 5.5), (30.6, 3.6),
                     (40, 2.0), (40, CAVE_FOOT), (24.9, CAVE_FOOT), (24.9, 22.4), (19.0, 22.4), (19.0, 18.6),
                     (22.0, 18.6)]).buffer(0)
    cliff_seeds = [(27.6, 7.4), (25.8, 12.0), (30.4, 10.8), (27.4, 15.4), (32.6, 16.0), (23.6, 20.6)]
    # the prophet's cave: a dark, rough arch at the cliff's foot
    mouth = Polygon([(24.9, CAVE_FOOT + 0.3), (24.7, 23.4), (25.0, 21.0), (25.6, 18.8), (26.5, 17.9), (26.9, 16.7),
                     (28.0, 16.4), (28.9, 15.7), (30.2, 16.5), (31.0, 16.4), (31.9, 17.8), (32.3, 19.4),
                     (32.9, 20.6), (33.2, CAVE_FOOT + 0.3)]).buffer(0)
    # the left bank: lower rocks from under the wing down to the water
    bank = Polygon([(-5, 19.0), (2.6, 18.9), (5.2, 20.3), (8.0, 21.4), (10.4, 22.4), (12.0, 22.4), (16.0, 21.0),
                    (17.0, WATER_Y + 1.0), (-5, WATER_Y + 1.0)]).buffer(0)
    bank_seeds = [(3.4, 21.6), (7.4, 23.4), (4.4, 26.2), (10.6, 26.4)]
    # the brook Cherith: one body of water running out from under him, past the cave, into the pool in front
    stream = Polygon(catmull([(14.2, 22.6), (13.6, 24.6), (12.0, 26.6), (8.8, WATER_Y + 0.2)], n=8).tolist()
                     + [(25.4, WATER_Y + 0.2), (25.2, 24.0), (25.0, 22.2), (18.6, 22.2)]).buffer(0)
    brook = unary_union([stream, box(-5, WATER_Y, 40, 40), box(24.6, CAVE_FOOT, 40, WATER_Y + 0.5)]).buffer(0.2).buffer(-0.2)
    # its current: two winding lines from under him, spreading into the pool (they also split the water)
    currents = [curve([(16.6, 22.0), (16.9, 23.6), (16.0, 25.0), (16.1, 26.6), (14.6, 28.0), (14.2, 29.6),
                       (13.6, 31.4)], n=8),
                curve([(19.6, 22.0), (20.6, 23.4), (20.4, 25.0), (21.8, 26.4), (22.2, 27.9), (24.2, 29.0),
                       (25.4, 30.4), (27.6, 31.4)], n=8)]

    def scenery(ctx, fr):
        T = ctx.T
        if os.environ.get("CR_DEBUG"):
            print(f"placement k={ctx.k:.4f} off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})")
        hc = fr["hole_c"]
        land = unary_union([T(cliff), T(bank), T(brook)])
        # morning light: a fan of shafts from the hole over the sky that shows; its angles are chosen on the sky
        # with narrow necks opened away (the leads pinch those off, so a ray across one cuts a sliver)
        sky = fr["avail"].difference(land).buffer(-0.35).buffer(0.35)
        angs = fan_angles(sky, hc, 90.0, 270.0, w_min=18, w_max=30)
        regs = [{"poly": Point(17.5, 17.5).buffer(20), "role": "cr_sky"}]
        for i, (a0, a1) in enumerate(zip(angs[:-1], angs[1:])):
            regs.append({"poly": wedge(hc, a0, a1), "role": "cr_beam" if i % 2 else "cr_sky"})
        for poly, r in rock_facets(T(cliff), [T(Point(*q)).coords[0] for q in cliff_seeds]):
            regs.append({"poly": poly, "role": "cr_" + r})
        regs.append({"poly": T(mouth), "role": "cr_cave"})
        for poly, r in rock_facets(T(bank), [T(Point(*q)).coords[0] for q in bank_seeds]):
            regs.append({"poly": poly, "role": "cr_" + r})
        regs.append({"poly": T(brook), "role": "cr_water", "leads": [T(c) for c in currents]})
        return tidy(regs, fr["avail"], hard=("cr_cave",))

    # ---------------- painted glass (mm) ----------------
    tex = raven_textures(G)

    def lit(pane, ctx):
        """A rock facet facing the light: a sparse grain of tiny stipples."""
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(abs(x0 * 100 + y0 * 37)))
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.62)):
            for x in np.arange(x0 + 0.3 + (0.34 if j % 2 else 0), x1, 0.68):
                q = Point(*(np.array([x, y]) + rng.uniform(-0.15, 0.15, 2)))
                if reg.contains(q):
                    out.append(LineString(q.buffer(0.055, 6).exterior.coords))
        return out

    def water(pane, ctx):
        """The brook: rows of small waves (whole waves only, no crumbs at the edges)."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.35, y1, 0.5)):
            xx = x0 - (0.55 if j % 2 else 0.0)
            while xx < x1:
                w = LineString(catmull([(xx, yy), (xx + 0.3, yy - 0.14), (xx + 0.6, yy), (xx + 0.9, yy)], n=6))
                if reg.contains(w):
                    out.append(w)
                xx += 1.2
        return out

    def beam(pane, ctx):
        """A shaft of morning light pouring from the hole: fine rays along it."""
        reg = pane.buffer(-0.12)
        c = np.array(ctx.hole_c)
        out = []
        for a in np.arange(0, 360, 2.2):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([c + d * 7.5, c + d * 40]).intersection(reg))
        return [g for g in out if g.length > 0.3]

    def pebbles(pane, ctx):
        """The near shore: a bed of rounded pebbles of all sizes, packed loosely."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(17)
        out, taken = [], []
        for _ in range(900):
            c = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            rx, ry = rng.uniform(0.17, 0.36), rng.uniform(0.12, 0.22)
            pb = affinity.rotate(affinity.scale(Point(*c).buffer(1.0, 20), rx, ry), rng.uniform(-25, 25))
            if reg.contains(pb) and all(pb.distance(q) > 0.08 for q in taken):
                taken.append(pb)
                out.append(LineString(pb.exterior.coords))
        return out

    tex.update({
        "cr_shore": pebbles,
        "cr_sky": lambda p, c: hatch(p.buffer(-0.08), 0.45, 0),               # clear morning sky (blue)
        "cr_beam": beam,
        "cr_lit": lit,
        "cr_shade": lambda p, c: hatch(p.buffer(-0.1), 0.5, 62),              # rock turned from the light
        "cr_cave": lambda p, c: hatch(p.buffer(-0.06), 0.3, 45) + hatch(p.buffer(-0.06), 0.3, -45),
        "cr_water": water,
    })
    hd = M["head"]
    return Subject(
        name="corvus-raven",
        parts=list(P.values()) + [shore],
        leads=G["leads"],
        role_of=role_of,
        eyes=M["eyes"],
        details=[hd["brow"], hd["gape"]],
        halo=HALO,
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
