"""TEMPLATE subject - copy this file to subjects/<name>.py and redraw it.

It builds a small, plain bird so you can see every part of the API working:
    python scripts/build.py subjects/_template.py

Rules of thumb (the style file has the full art direction):
  * Work in any units you like (here ~70 units wide); the builder scales and places it.
  * Side view, y points DOWN. Keep the silhouette simple and readable at ~25 mm wide.
  * Thin parts must end up >= ~0.9 mm wide: at the usual scale (~0.3-0.4 mm/unit)
    that means >= ~2.5 units.
  * Leads: a modest number of flowing curves that split the subject into large pieces.
  * role_of() names each piece; names map to textures through the style's "roles"
    (e.g. clear, gold, red, green, blue, dark, skin, feathers, face), or to your
    own custom texture functions passed in Subject.textures.
"""
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import Subject, blob, curve, tube


def build(style):
    body = blob([(20, 40), (30, 30), (45, 27), (58, 32), (63, 42), (56, 52), (41, 56), (26, 52)])
    head = Point(60, 24).buffer(8.5, 64)
    beak = Polygon([(66.5, 20.5), (77, 24.5), (66.5, 28.5)])
    tail = blob([(24, 37), (13, 31), (8, 33), (12, 41), (22, 46)], n=12)
    leg_a_c = [(40, 54), (39.5, 60), (39, 66)]
    leg_b_c = [(48, 53), (49, 60), (50, 66)]
    legs = [tube(leg_a_c, 2.6, 2.2), tube(leg_b_c, 2.6, 2.2)]
    feet = [tube([(34, 66.5), (44, 66.5)], 2.2, 2.2), tube([(45, 66.5), (55, 66.5)], 2.2, 2.2)]
    parts = [body, head, beak, tail] + legs + feet

    wing = blob([(30, 36), (42, 31), (53, 35), (50, 44), (36, 46)], n=16)
    belly_line = curve([(16, 54), (30, 50), (42, 48), (56, 44), (67, 35)])   # runs past the outline so it splits the body
    leads = [
        wing.exterior,                                    # wing piece
        belly_line,                                       # belly vs back
        head.exterior, beak.exterior, tail.exterior,      # separate head, beak, tail
    ] + [l.exterior for l in legs + feet]

    belly = Polygon(list(belly_line.coords) + [(70, 70), (10, 70)]).buffer(0)

    def role_of(pt, pane):
        if beak.contains(pt):
            return "gold"
        if head.contains(pt):
            return "face"
        if tail.contains(pt):
            return "dark"
        if any(p.contains(pt) for p in legs + feet):
            return "red"
        if wing.contains(pt):
            return "feathers"
        if belly.contains(pt):
            return "clear"
        return "skin"

    return Subject(
        name="template-bird",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[curve([(63, 27.5), (66, 26.8)])],          # mouth line
        eyes=[((61.5, 22.0), 1.4)],
        halo=((59, 23), 13.0),
        avoid=[LineString(leg_a_c), LineString(leg_b_c)],
    )
