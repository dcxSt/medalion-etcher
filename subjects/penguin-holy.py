"""Holy penguin - an emperor penguin receiving blessings from the light above.

The penguin stands straight below the hole, so the sunburst rays fanning out of
the hole fall right onto its head. Its beak is lifted to heaven and its flippers
are raised and spread in the orans posture (the early-Christian pose of prayer).
A nimbus sits behind its head.

Design units: about 60 wide by 64 tall. Three-quarter view facing right, y points down.
"""
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import Subject, blob, catmull, curve, tube


def build(style):
    # ---- silhouette ----
    head = Point(31, 11).buffer(7.2, 64)
    beak = Polygon(catmull([(35.0, 3.6), (40.0, 1.4), (46.8, -2.0), (42.0, 6.0), (37.6, 11.2)], closed=True, n=8)).buffer(0)
    body = blob([(24.0, 14.5), (37.0, 14.0), (42.0, 22.0), (46.5, 33.0), (48.5, 44.0), (45.5, 53.5), (38.0, 58.5),
                 (31.0, 59.5), (23.5, 58.5), (16.5, 53.5), (14.0, 44.0), (16.0, 33.0), (19.5, 22.0)], n=24)
    flip_r_c = [(40.0, 24.5), (47.0, 21.5), (53.0, 15.5), (56.5, 10.5)]
    flip_l_c = [(21.0, 24.5), (14.5, 21.5), (9.0, 16.0), (6.0, 11.5)]
    flip_r = tube(catmull(flip_r_c, n=20), 6.0, 3.8)
    flip_l = tube(catmull(flip_l_c, n=20), 5.4, 3.6)
    foot_l = blob([(22.5, 57.0), (29.5, 58.0), (30.0, 61.6), (21.0, 61.6)], n=10)
    foot_r = blob([(32.5, 58.0), (40.5, 56.8), (42.5, 61.4), (33.0, 61.8)], n=10)
    parts = [head, beak, body, flip_r, flip_l, foot_l, foot_r]

    # ---- leads ----
    # white front (chin -> belly) vs black back: a curve down the front of the body
    front_line = curve([(37.0, 12.5), (36.5, 17.5), (34.5, 23.0), (31.0, 31.0), (28.6, 42.0),
                        (28.8, 52.0), (31.0, 62.0)], n=30)
    front = Polygon(list(front_line.coords) + [(60, 62), (60, 10)]).buffer(0).intersection(body.union(head))
    # golden chest (upper) vs white belly (lower)
    chest_line = curve([(30.4, 31.6), (33.0, 30.0), (40.0, 27.5), (48.0, 24.0)], n=20)
    chest = Polygon(list(chest_line.coords) + [(48, 8), (24, 8)]).buffer(0).intersection(front)
    belly_split = curve([(28.6, 38.6), (34.0, 43.5), (42.0, 45.5), (51.0, 45.0)], n=20)   # two big belly panes
    back_split = curve([(13.0, 30.0), (19.0, 38.0), (24.0, 47.0), (27.5, 54.0)], n=20)    # wing-like back panel
    ear = blob([(29.0, 10.8), (32.4, 12.0), (34.6, 15.6), (35.2, 20.6), (32.4, 19.0), (29.6, 15.0)], n=12)   # ear patch, behind the eye
    leads = [front_line, chest_line, belly_split, back_split, ear.exterior,
             head.exterior.intersection(body.buffer(0.5)),            # neck seam
             beak.exterior, flip_r.exterior, flip_l.exterior, foot_l.exterior, foot_r.exterior,
             curve([(26.0, 58.4), (25.6, 61.8)], n=4), curve([(37.0, 58.0), (37.6, 61.8)], n=4)]   # toes

    flippers = flip_r.union(flip_l).difference(body)
    feet = foot_l.union(foot_r).difference(body.buffer(-0.3))

    def role_of(pt, pane):
        if beak.contains(pt):
            return "gold"
        if feet.contains(pt):
            return "red"
        if ear.contains(pt):
            return "gold"
        if flippers.contains(pt):
            return "dark"
        if chest.contains(pt):
            return "gold"
        if front.contains(pt):
            return "feathers"
        if head.contains(pt):
            return "dark"
        return "dark"

    return Subject(
        name="penguin-holy",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[curve([(38.2, 6.2), (44.6, 0.0)], n=6)],         # beak line
        eyes=[((33.6, 8.6), 0.75)],
        halo=((30.0, 13.0), 18.0),
        avoid=[LineString(catmull(flip_r_c, n=10)), LineString(catmull(flip_l_c, n=10))],
    )
