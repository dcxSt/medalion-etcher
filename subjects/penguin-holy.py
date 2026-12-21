"""Holy penguin - an emperor penguin receiving blessings from the light above.

The penguin stands straight below the hole, so the sunburst rays fanning out of
the hole fall right onto its head. Its beak is lifted toward heaven and its
flippers are raised and spread in the orans posture (the early-Christian pose of
prayer). A nimbus sits behind its head.

Design units: about 60 wide by 64 tall. Three-quarter view facing right, y points down.
"""
from shapely.geometry import LineString, Polygon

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
    )
