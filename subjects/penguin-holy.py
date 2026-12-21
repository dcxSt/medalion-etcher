"""Holy penguin - an emperor penguin receiving blessings from the light above.

The penguin stands straight below the hole, so the sunburst rays fanning out of
the hole fall right onto its head. Its beak is lifted toward heaven and its
flippers are raised and spread in the orans posture (the early-Christian pose of
prayer). A nimbus sits behind its head.

Design units: about 60 wide by 64 tall. Three-quarter view facing right, y points down.
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from medallion_lib import Subject, catmull, curve


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def build(style):
    # ---- silhouette: head and body are ONE continuous outline (no circle-on-a-tube) ----
    body = smooth([
        (26.0, 5.0), (30.0, 3.4), (33.6, 4.4), (35.8, 6.6),               # crown -> forehead -> beak base (top)
        (37.2, 10.8), (37.8, 15.2), (40.6, 21.0), (44.6, 29.0),           # chin -> throat -> chest
        (47.0, 38.5), (46.4, 48.0), (42.4, 55.0), (35.0, 59.2),           # round belly
        (28.0, 59.6), (21.6, 57.4),                                       # under the belly
        (17.6, 51.0), (16.2, 41.0), (17.4, 31.0), (20.6, 22.0),           # back
        (23.4, 15.4), (23.6, 9.6),                                        # nape -> back of head
    ], n=24)
    # slender beak, slightly down-curved, tilted up toward the light
    beak = smooth([(35.2, 6.0), (39.6, 2.6), (44.0, -0.2), (47.4, -1.4), (45.2, 1.6),
                   (41.4, 5.8), (37.4, 10.6)], n=10)
    tail = smooth([(20.0, 54.6), (16.8, 59.6), (17.4, 61.0), (22.8, 59.6)], n=6)
    # flippers: flat tapered blades with a soft point, raised and spread (orans)
    flip_near = smooth([(38.6, 23.4), (44.6, 18.8), (50.6, 14.2), (55.4, 11.0), (57.0, 11.4),
                        (54.6, 15.8), (49.4, 21.8), (44.0, 28.0), (40.4, 30.2)], n=12)
    flip_far = smooth([(21.4, 23.0), (16.4, 19.4), (11.2, 15.6), (7.0, 12.8), (5.6, 13.4),
                       (8.2, 17.6), (12.8, 23.0), (17.6, 29.0), (20.0, 30.0)], n=12)
    foot_far = smooth([(23.4, 58.2), (29.4, 58.6), (30.0, 61.6), (26.6, 62.2), (22.6, 61.6)], n=8)
    foot_near = smooth([(31.8, 58.6), (38.6, 57.8), (42.4, 60.2), (40.4, 62.0), (32.2, 62.2)], n=8)
    parts = [body, beak, tail, flip_near, flip_far, foot_far, foot_near]

    # ---- markings ----
    # gold band: ear patch behind the eye, sweeping down the side of the neck onto the upper chest
    gold = smooth([(29.0, 9.6), (31.8, 10.0), (33.8, 12.8), (35.8, 16.6), (39.8, 21.0), (44.8, 27.4),
                   (41.0, 27.8), (35.4, 25.6), (32.4, 21.4), (30.4, 16.0)], n=12)
    # white front (belly) vs black back: one smooth curve from the gold band to the feet
    front_line = curve([(33.4, 22.6), (33.2, 30.0), (31.8, 40.0), (31.6, 50.0), (33.0, 62.0)], n=30)
    front = Polygon(list(front_line.coords) + [(60, 62), (60, 22)]).buffer(0).intersection(body).difference(gold)
    # belly panes: gentle arcs that follow the round belly
    belly_a = curve([(32.3, 36.0), (36.0, 39.6), (42.0, 40.0), (49.0, 37.0)], n=20)
    belly_b = curve([(31.5, 47.0), (36.0, 50.6), (42.0, 50.4), (48.0, 47.0)], n=20)
    # back: one long curve from under the far flipper to the feet (every lead ends on another lead)
    back_split = curve([(19.4, 28.0), (21.8, 34.0), (23.4, 40.0), (25.6, 49.0), (28.6, 60.0)], n=20)
    leads = [gold.exterior, front_line, belly_a, belly_b, back_split,
             beak.exterior, tail.exterior,
             flip_near.exterior, flip_far.exterior, foot_far.exterior, foot_near.exterior]

    flippers = flip_near.union(flip_far)
    feet = foot_far.union(foot_near).difference(body.buffer(-0.4))

    def role_of(pt, pane):
        if beak.contains(pt):
            return "gold"
        if feet.contains(pt) and not flippers.contains(pt):
            return "red"
        if flippers.contains(pt):
            return "dark"
        if gold.contains(pt):
            return "gold"
        if front.contains(pt):
            return "feathers"
        return "dark"

    def light_src(ctx):
        """Where the light comes from: well outside the rim, upper right, so the shafts are long and nearly parallel."""
        return np.asarray(ctx.c0) + 34.0 * np.array([np.cos(np.radians(-42)), np.sin(np.radians(-42))])

    # ---- the scene around him (drawn in mm on the medallion, after he is placed) ----
    def scenery(ctx, fr):
        c0, R = np.array(fr["c0"]), fr["ring_r"]
        X0, X1 = c0[0] - R - 1, c0[0] + R + 1
        Y_H = 24.4                                           # horizon
        Y_F = 28.9                                           # back edge of the ice floe he stands on
        bottom = c0[1] + R + 1
        regs = []

        # shafts of light from beyond the upper-right rim, fanning across the whole sky;
        # the shaft in the middle of the fan lands on his lifted face
        S = light_src(ctx)
        H = ctx.Tp([(34.0, 5.0)])[0]
        a_head = np.degrees(np.arctan2(H[1] - S[1], H[0] - S[0]))
        step = 5.0
        for i in range(-14, 15):
            a0, a1 = np.radians(a_head + (i - 0.5) * step), np.radians(a_head + (i + 0.5) * step)
            wedge = Polygon([tuple(S), tuple(S + 80 * np.array([np.cos(a0), np.sin(a0)])),
                             tuple(S + 80 * np.array([np.cos(a1), np.sin(a1)]))])
            regs.append({"poly": wedge, "role": "beam" if i % 2 == 0 else "sky_b"})

        # sea between the horizon and the floe
        regs.append({"poly": Polygon([(X0, Y_H), (X1, Y_H), (X1, bottom), (X0, bottom)]), "role": "sea"})

        # a whimsical iceberg on the left: twin peaks and a mouse-hole arch at the waterline
        # faceted (straight-edged) so it reads as ice; twin peaks, lit on the right, shadowed on the left
        berg = Polygon([(2.4, Y_H), (3.0, 22.8), (4.2, 21.6), (4.8, 19.8), (6.0, 17.2), (7.3, 14.6), (8.5, 16.8),
                        (8.9, 18.6), (10.1, 17.6), (11.2, 19.6), (12.3, 21.0), (13.0, 22.8), (13.7, Y_H),
                        ]).buffer(0)
        arch = Point(11.0, Y_H).buffer(1.0, 32)                          # a little arch worn through at the waterline
        arch = Polygon([(x, Y_H + (y - Y_H) * 1.35) for x, y in arch.exterior.coords])
        berg = berg.difference(arch)
        ridge = LineString([(7.3, 14.6), (7.0, 18.4), (7.6, 21.6), (8.0, Y_H + 0.4)])
        ridge2 = LineString([(4.8, 19.8), (5.2, 22.2), (5.0, Y_H + 0.4)])
        ridge3 = LineString([(10.1, 17.6), (9.9, 20.2), (9.6, 22.4), (9.7, Y_H + 0.4)])   # ends on the waterline
        lit = Polygon(list(ridge.coords) + [(14, Y_H + 1), (14, 10)]).buffer(0).intersection(berg)
        regs.append({"poly": berg.difference(lit), "role": "ice_shadow", "leads": [ridge2]})
        regs.append({"poly": lit, "role": "ice_lit", "leads": [ridge3]})

        # low distant ice on the right horizon
        far = Polygon([(23.6, Y_H), (25.0, 22.9), (26.2, 23.4), (27.8, 21.9), (29.2, 22.7), (30.4, 22.2),
                       (32.4, 23.6), (34.0, Y_H)]).buffer(0)
        regs.append({"poly": far, "role": "ice_far"})

        # the ice floe in front, broken into a few big slabs by cracks
        floe = Polygon(catmull([(X0, Y_F + 0.6), (6.0, Y_F + 0.2), (12.0, Y_F - 0.3), (18.0, Y_F), (24.0, Y_F - 0.4),
                                (30.0, Y_F + 0.1), (X1, Y_F + 0.5)], n=8).tolist() + [(X1, bottom), (X0, bottom)]).buffer(0)
        cracks = [LineString(catmull([(6.4, Y_F), (7.2, 30.8), (6.6, 32.6), (7.4, 35)], n=10)),
                  LineString(catmull([(27.6, Y_F), (27.0, 31.0), (28.0, 33.0), (27.4, 35)], n=10))]
        regs.append({"poly": floe, "role": "snow", "leads": cracks})
        return regs

    def beam(pane, ctx):
        """Light: fine streaks running along the shaft, away from the source."""
        reg = pane.buffer(-0.12)
        S = light_src(ctx)
        c = np.array(pane.centroid.coords[0])
        u = (c - S) / np.linalg.norm(c - S); n = np.array([-u[1], u[0]]); out = []
        for o in np.arange(-4, 4, 0.62):
            p0 = c + n * o
            out.append(LineString([p0 - u * 25, p0 + u * 25]).intersection(reg))
        return out

    def sea(pane, ctx):
        """Water: staggered horizontal dashes."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds; out = []
        for j, y in enumerate(np.arange(y0 + 0.25, y1, 0.42)):
            x = x0 - (0.7 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 1.1, y)]).intersection(reg))
                x += 1.5
        return out

    def ice_shadow(pane, ctx):
        reg = pane.buffer(-0.08); x0, y0, x1, y1 = pane.bounds; out = []
        for t in np.arange(-(y1 - y0), x1 - x0 + (y1 - y0), 0.38):
            out.append(LineString([(x0 + t, y1), (x0 + t + (y1 - y0) * 0.55, y0)]).intersection(reg))
        return out

    def snow(pane, ctx):
        """Snow on the floe: sparse, gentle drift lines."""
        reg = pane.buffer(-0.15); x0, y0, x1, y1 = pane.bounds; out = []
        for j, y in enumerate(np.arange(y0 + 0.5, y1, 0.8)):
            x = x0 + (1.2 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 0.8, y - 0.12), (x + 1.6, y)]).intersection(reg))
                x += 2.6
        return out

    return Subject(
        name="penguin-holy",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[curve([(37.6, 7.6), (41.6, 4.4), (46.0, 0.0)], n=8)],     # line between the mandibles
        eyes=[((31.2, 7.4), 0.8)],
        halo=((29.0, 9.0), 16.5),
        avoid=[LineString([(40, 26), (56, 11.5)]), LineString([(20, 26), (6, 13)]),
               LineString([(36.5, 8.5), (47, -1)])],
        scenery=scenery,
        sky_rays=0,                       # the light comes from the side shafts, not the hole
        textures={"beam": beam, "sea": sea, "ice_shadow": ice_shadow,
                  "snow": snow},
        # "ice_lit" and "ice_far" are not in the style's roles, so they render as clear (blank) glass: bright ice
    )
