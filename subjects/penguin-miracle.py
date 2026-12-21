"""Penguin miracle - the holy penguin multiplies the fish for a crowd of penguins.

The holy emperor penguin (the same figure as penguin-holy) stands in the middle,
straight below the hole, haloed, in the sunburst. His flippers are raised and
fish leap out of them in two arcs, one toward each half of the crowd. The crowd
stands on the ice on both sides: smaller penguins (hierarchical scale, as in
medieval windows: the saint is drawn bigger), turned toward him, beaks lifted
in wonder. Two fish already lie on the ice at his feet, facing each other like
the early-Christian fish sign. Behind them: a level sea and the horizon.

Design units: the holy penguin's own (about 56 tall); the whole group is about
92 wide. Y points down.
"""
import numpy as np
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, curve

AXIS = 31.5          # the holy penguin's centre line; the scene is symmetric about it


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


# --- a penguin, in local coords: three-quarter view facing right, feet at y = 62 ---
BODY = [(26.0, 5.0), (30.0, 3.4), (33.6, 4.4), (35.8, 6.6), (37.2, 10.8), (37.8, 15.2), (40.6, 21.0),
        (44.6, 29.0), (47.0, 38.5), (46.4, 48.0), (42.4, 55.0), (35.0, 59.2), (28.0, 59.6), (21.6, 57.4),
        (17.6, 51.0), (16.2, 41.0), (17.4, 31.0), (20.6, 22.0), (23.4, 15.4), (23.6, 9.6)]
BEAK_UP = [(35.2, 6.0), (39.6, 2.6), (44.0, -0.2), (47.4, -1.4), (45.2, 1.6), (41.4, 5.8), (37.4, 10.6)]
FRONT = [(33.4, 22.6), (33.2, 30.0), (31.8, 40.0), (31.6, 50.0), (33.0, 62.0)]


def holy_penguin():
    """The saint: the penguin-holy figure, flippers raised."""
    body = smooth(BODY, n=24)
    beak = smooth(BEAK_UP, n=10)
    tail = smooth([(20.0, 54.6), (16.8, 59.6), (17.4, 61.0), (22.8, 59.6)], n=6)
    flip_near = smooth([(38.6, 23.4), (44.6, 18.8), (50.6, 14.2), (55.4, 11.0), (57.0, 11.4),
                        (54.6, 15.8), (49.4, 21.8), (44.0, 28.0), (40.4, 30.2)], n=12)
    flip_far = smooth([(21.4, 23.0), (16.4, 19.4), (11.2, 15.6), (7.0, 12.8), (5.6, 13.4),
                       (8.2, 17.6), (12.8, 23.0), (17.6, 29.0), (20.0, 30.0)], n=12)
    foot_far = smooth([(23.4, 58.2), (29.4, 58.6), (30.0, 61.6), (26.6, 62.2), (22.6, 61.6)], n=8)
    foot_near = smooth([(31.8, 58.6), (38.6, 57.8), (42.4, 60.2), (40.4, 62.0), (32.2, 62.2)], n=8)
    gold = smooth([(29.0, 9.6), (31.8, 10.0), (33.8, 12.8), (35.8, 16.6), (39.8, 21.0), (44.8, 27.4),
                   (41.0, 27.8), (35.4, 25.6), (32.4, 21.4), (30.4, 16.0)], n=12)
    front_line = curve(FRONT, n=30)
    front = Polygon(list(front_line.coords) + [(60, 62), (60, 22)]).buffer(0).intersection(body).difference(gold)
    leads = [gold.exterior, front_line,
             curve([(32.3, 36.0), (36.0, 39.6), (42.0, 40.0), (49.0, 37.0)], n=20),
             curve([(31.5, 47.0), (36.0, 50.6), (42.0, 50.4), (48.0, 47.0)], n=20),
             curve([(19.4, 28.0), (21.8, 34.0), (23.4, 40.0), (25.6, 49.0), (28.6, 60.0)], n=20),
             beak.exterior, tail.exterior, flip_near.exterior, flip_far.exterior,
             foot_far.exterior, foot_near.exterior]
    flippers = flip_near.union(flip_far)
    feet = foot_far.union(foot_near).difference(body.buffer(-0.4))

    def role(pt):
        if beak.contains(pt) or (gold.contains(pt) and not flippers.contains(pt)):
            return "gold"
        if feet.contains(pt) and not flippers.contains(pt):
            return "red"
        if flippers.contains(pt):
            return "dark"
        return "feathers" if front.contains(pt) else "dark"

    sil = unary_union([body, beak, tail, flip_near, flip_far, foot_far, foot_near])
    return dict(sil=sil, leads=leads, role=role, eye=((31.2, 7.4), 0.8),
                flip_tips=[(5.6, 13.2), (57.2, 11.2)])


def crowd_penguin(cx, feet_y, c, facing):
    """A smaller onlooker: same body, flippers down, beak lifted. facing = +1 (right) or -1 (left)."""
    def M(g):
        g = translate(g, -AXIS, -62.0)
        g = scale(g, c * facing, c, origin=(0, 0))
        return translate(g, cx, feet_y)

    body = smooth(BODY, n=20)
    beak = smooth(BEAK_UP, n=10)
    # no gold band at this size: the white front starts right under the beak, on the outline
    # (a front line starting mid-chest would dangle)
    front_line = curve([(36.6, 9.0), (35.4, 17.0), (33.6, 26.0), (32.2, 38.0), (31.6, 50.0), (33.0, 62.0)], n=24)
    front = Polygon(list(front_line.coords) + [(60, 62), (60, 0)]).buffer(0).intersection(body)
    body, beak, front, front_line = (M(g) for g in (body, beak, front, front_line))
    sil = unary_union([body, beak])

    def role(pt):
        if beak.contains(pt):
            return "gold"
        return "clear" if front.contains(pt) else "dark"     # plain white belly reads best this small

    eye = translate(scale(translate(LineString([(31.2, 7.4), (31.2, 7.41)]), -AXIS, -62.0), c * facing, c, origin=(0, 0)),
                    cx, feet_y).coords[0]
    return dict(sil=sil, leads=[sil.exterior, front_line, beak.exterior], role=role,
                eye=(eye, 0.8 * c))


def fish(x, y, angle, s=1.0):
    """A leaping fish centred at (x, y), heading `angle` degrees (y down)."""
    body = smooth([(-4.6, 0.0), (-2.0, -2.2), (1.6, -2.3), (4.6, -0.9), (5.6, 0.0), (4.6, 0.9), (1.6, 2.3), (-2.0, 2.1)], n=8)
    tail = smooth([(-3.8, 0.0), (-7.4, -3.0), (-6.4, 0.0), (-7.4, 3.0)], n=4)

    def P(g):
        return translate(rotate(scale(g, s, s, origin=(0, 0)), angle, origin=(0, 0)), x, y)

    body, tail = P(body), P(tail)
    a = np.radians(angle)
    eye = (x + s * (3.4 * np.cos(a) + 0.5 * np.sin(a)), y + s * (3.4 * np.sin(a) - 0.5 * np.cos(a)))
    gill = P(curve([(1.4, -1.6), (2.0, 0.0), (1.4, 1.6)], n=6))
    return dict(sil=unary_union([body, tail]), body=body, tail=tail, eye=(eye, 0.55 * s), gill=gill,
                axis=P(LineString([(-7, 0), (5.6, 0)])))


def build(style):
    holy = holy_penguin()

    # the crowd, painted back to front; the right half mirrors the left about the saint's axis
    # (centre x, feet y, scale) on the left. They face inward, so their white fronts are on the inner side:
    # the OUTER onlookers stand nearest (lower, bigger) and each one covers only the black back of the one
    # behind it, so every white belly stays visible (the other way round leaves dark lumps and slivers).
    crowd_spec = [(-3.6, 59.6, 0.42), (2.8, 57.8, 0.39), (8.8, 56.2, 0.36)]
    crowd = []
    for cx, fy, c in crowd_spec:
        crowd.append(crowd_penguin(cx, fy, c, +1))
        crowd.append(crowd_penguin(2 * AXIS - cx, fy, c, -1))
    crowd.sort(key=lambda p: p["sil"].bounds[3])          # lower feet = nearer = painted later

    # the miracle: fish leaping out of the raised flippers in two arcs down toward the crowd
    arc_l = [(-0.4, 2.4, 205), (-13.4, 15.0, 150)]           # two fish per side, clearly apart
    fishes = []
    for x, y, a in arc_l:
        fishes.append(fish(x, y, a, 1.2))
        fishes.append(fish(2 * AXIS - x, y, 180 - a, 1.2))
    # ...and the abundance: two fish already landed on the ice at his feet
    fishes.append(fish(AXIS - 9.0, 66.6, 8, 1.0))
    fishes.append(fish(AXIS + 9.0, 66.6, 172, 1.0))

    figures = crowd + [holy]                                # holy and the crowd don't overlap
    parts, leads, eyes = [], [], []
    for i, f in enumerate(figures):
        hidden = unary_union([g["sil"] for g in figures[i + 1:]]) if i + 1 < len(figures) else None
        vis = f["sil"] if hidden is None else f["sil"].difference(hidden)
        f["vis"] = vis
        parts.append(f["sil"])
        for l in f["leads"]:
            leads.append(l if hidden is None else l.difference(hidden))
        (ex, ey), er = f["eye"]
        if hidden is None or not hidden.buffer(er).contains(LineString([(ex, ey), (ex, ey + 0.01)])):
            eyes.append(((ex, ey), er))
    for fz in fishes:
        parts.append(fz["sil"])
        leads += [fz["tail"].exterior, fz["gill"]]
        eyes.append(fz["eye"])

    def role_of(pt, pane):
        for fz in fishes:
            if fz["sil"].buffer(0.2).contains(pt):
                return "clear" if fz["body"].contains(pt) else "fish_tail"
        for f in reversed(figures):
            if f["vis"].buffer(0.05).contains(pt):
                return f["role"](pt)
        return "dark"

    # ---- the scene: level sea, horizon behind the crowd, ice floe underfoot (design units -> mm) ----
    Y_H, Y_F = 45.0, 55.6

    def scenery(ctx, fr):
        big = 400
        sea = Polygon([(-big, Y_H), (big, Y_H), (big, big), (-big, big)])
        floe = Polygon(catmull([(-60, Y_F + 0.6), (-20, Y_F - 0.2), (10, Y_F + 0.4), (AXIS, Y_F - 0.3), (53, Y_F + 0.4),
                                (83, Y_F - 0.2), (123, Y_F + 0.6)], n=10).tolist() + [(123, big), (-60, big)])
        cracks = [LineString([(-12, Y_F), (-13, 62), (-11.5, 70)]), LineString([(2 * AXIS + 12, Y_F), (2 * AXIS + 13, 62),
                                                                              (2 * AXIS + 11.5, 70)])]
        return [{"poly": ctx.T(sea), "role": "sea"},
                {"poly": ctx.T(floe.buffer(0)), "role": "snow", "leads": [ctx.T(c) for c in cracks]}]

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

    def snow(pane, ctx):
        """Snow on the floe: sparse, gentle drift lines."""
        reg = pane.buffer(-0.15); x0, y0, x1, y1 = pane.bounds; out = []
        for j, y in enumerate(np.arange(y0 + 0.5, y1, 0.8)):
            x = x0 + (1.2 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 0.8, y - 0.12), (x + 1.6, y)]).intersection(reg))
                x += 2.6
        return out

    def fish_tail(pane, ctx):
        """Tail fin rays: a few fine lines fanning back from the tail root."""
        reg = pane.buffer(-0.06)
        fz = min(fishes, key=lambda f: f["tail"].distance(ctx.Tinv(pane).representative_point()))
        ax = ctx.T(fz["axis"]); p0, p1 = np.array(ax.coords[0]), np.array(ax.coords[-1])
        u = (p0 - p1) / np.linalg.norm(p0 - p1); n = np.array([-u[1], u[0]])
        root = p0 - u * 1.0
        return [LineString([root, root + (u + n * t) * 2]).intersection(reg) for t in (-0.6, -0.2, 0.2, 0.6)]

    return Subject(
        name="penguin-miracle",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[curve([(37.6, 7.6), (41.6, 4.4), (46.0, 0.0)], n=8)],
        eyes=[holy["eye"]] + eyes,
        halo=((29.0, 9.0), 16.5),
        avoid=[LineString([(40, 26), (56, 11.5)]), LineString([(20, 26), (6, 13)]), LineString([(36.5, 8.5), (47, -1)])]
              + [fz["axis"] for fz in fishes],
        scenery=scenery,
        textures={"sea": sea, "snow": snow, "fish_tail": fish_tail},
    )
