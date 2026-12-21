"""Caspar the Camel - the journey of the Magi, by night.

Tradition counts three wise men; the camels have always maintained there were four
wise beings and three passengers. Caspar navigated by the star and carried the gold.

The hole is the Star of Bethlehem: its rays fan out across a night sky of dark
(cross-hatched) glass scattered with small clear stars. Below a level horizon the
desert lies in long, low dune bands, and far ahead on the right, Bethlehem sits
small on the horizon. Caspar, a dromedary in profile, strides to the right with his
head lifted toward the star. He wears a tiny crown (he is the fourth magus), a
jewelled saddle cloth with tassels, a jewelled neck band, and carries the gift chest
on his back.

Design units are roughly mm at the expected scale (~1 mm/unit). Y points down.
"""
import numpy as np
from shapely.affinity import rotate, translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, curve


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def limb(joints, widths, n=12):
    """A tapered leg along a smooth centreline; widths given at each joint (knees bulge)."""
    c = catmull(joints, n=n)
    m = len(c)
    idx = np.linspace(0, len(joints) - 1, m)
    w = np.interp(idx, np.arange(len(joints)), widths)
    k = np.ones(5) / 5                                    # soften the knee/hock bulges
    w = np.convolve(np.r_[[w[0]] * 2, w, [w[-1]] * 2], k, mode="valid")
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    left, right = c + nrm * w[:, None] / 2, c - nrm * w[:, None] / 2
    return Polygon(np.vstack([left, right[::-1]])).buffer(0)


def foot(x, ground, facing=1.0):
    """A camel's broad, soft pad: flat underneath, toes a little forward."""
    f = facing
    return smooth([(x - 0.9 * f, ground - 0.05), (x - 0.75 * f, ground - 0.7), (x + 0.1 * f, ground - 0.95),
                   (x + 0.85 * f, ground - 0.55), (x + 1.15 * f, ground - 0.1)], n=8)


GROUND = 29.7
Y_H = 22.2           # horizon (above the belly, so no sky slivers between the legs)

# the head: built along its own axis, muzzle lifted toward the star
HEAD_BASE = np.array([25.3, 13.4])
HEAD_TILT = 35.0                                   # degrees above horizontal
_u = np.array([np.cos(np.radians(HEAD_TILT)), -np.sin(np.radians(HEAD_TILT))])
_n = np.array([-_u[1], _u[0]]) * -1               # "up" for the head (toward the poll)


def H(s, h):
    """A point s along the head (back of skull -> muzzle) and h above its axis."""
    return tuple(HEAD_BASE + _u * s + _n * h)


def build(style):
    # ---------------- Caspar: head, neck and body are ONE outline ----------------
    body = smooth([
        H(-0.3, 0.75), H(0.4, 1.2), H(1.4, 1.25), H(2.6, 0.95), H(3.8, 0.85),   # poll -> brow -> Roman nose
        H(4.85, 0.6), H(5.35, 0.0), H(5.35, -0.6),                              # nose -> soft muzzle
        H(5.05, -1.1), H(4.5, -1.5), H(3.9, -1.32),                             # droopy lower lip
        H(3.3, -0.95), H(2.2, -1.0), H(0.9, -1.35),                             # chin -> jaw
        (26.6, 15.6), (26.5, 17.6), (25.8, 19.8), (24.7, 21.6), (23.1, 22.7),    # front of the neck
        (21.5, 23.25), (19.6, 23.45), (16.0, 23.25), (12.4, 22.95),             # chest -> belly
        (9.6, 22.55), (7.8, 21.5), (7.0, 20.1), (7.2, 18.8), (8.3, 18.05),      # rump
        (9.7, 17.85), (10.9, 17.2), (11.9, 16.0), (13.4, 15.2), (15.2, 15.6), (16.9, 16.9),   # croup, hump
        (18.6, 17.9), (20.4, 18.7), (21.9, 18.2), (23.0, 16.6), (23.8, 14.7),   # withers -> top of the neck
        (24.5, 13.4),
    ], n=20)

    # legs: camels pace, so the near legs swing forward together and the far legs push back.
    # Tapered, with knobbly knees and hocks, broad soft pads.
    legs = {
        "front_near": limb([(20.5, 21.9), (21.0, 24.2), (21.45, 26.1), (21.8, 27.4), (22.2, 28.7)],
                           [1.7, 1.2, 1.7, 0.97, 1.0]),
        "front_far": limb([(18.7, 22.0), (18.5, 24.2), (18.3, 26.1), (17.9, 27.4), (17.4, 28.95)],
                          [1.6, 1.15, 1.65, 0.97, 1.0]),
        "rear_near": limb([(10.8, 21.0), (11.7, 23.8), (11.6, 25.9), (12.4, 27.3), (13.3, 28.7)],
                          [2.6, 1.5, 1.6, 0.97, 1.0]),
        "rear_far": limb([(9.9, 21.6), (10.1, 24.0), (9.6, 26.0), (9.7, 27.4), (10.1, 28.95)],
                         [1.9, 1.35, 1.55, 0.97, 1.0]),
    }
    feet = {"front_near": foot(22.55, GROUND - 0.5), "front_far": foot(17.4, GROUND),
            "rear_near": foot(13.6, GROUND - 0.5), "rear_far": foot(10.3, GROUND)}
    for k in legs:
        legs[k] = unary_union([legs[k], feet[k]]).buffer(0.25).buffer(-0.25)

    # thin tail with a tuft, swinging out from the rump
    # (so thin that the outline lead fills it: it etches as one solid stroke)
    tail = unary_union([limb([(7.8, 20.0), (6.7, 19.95), (5.85, 20.7), (5.45, 22.0)], [0.5, 0.46, 0.42, 0.42]),
                        smooth([(5.45, 21.8), (5.65, 22.35), (5.47, 22.95), (5.25, 22.35)], n=6)]).buffer(0)

    # the gift chest on his back, behind the hump: a casket with a domed lid
    chest_box = Polygon([(8.2, 18.6), (8.2, 16.95), (10.5, 16.95), (10.5, 18.4)])
    chest_lid = smooth([(8.2, 17.05), (8.4, 16.3), (9.35, 15.95), (10.3, 16.3), (10.5, 17.05)], n=8)
    chest = unary_union([chest_box, chest_lid]).buffer(0.1).buffer(-0.1)
    LID_Y = 16.95

    # the crown, sitting on the poll and tilted with the lifted head
    cr_band = Polygon([(-1.2, 0.0), (1.2, 0.0), (1.2, -0.85), (-1.2, -0.85)])
    cr_pts = Polygon([(-1.2, -0.8), (-1.45, -2.05), (-0.5, -1.3), (0.0, -2.35), (0.5, -1.3),
                      (1.45, -2.05), (1.2, -0.8)])
    crown_local = unary_union([cr_band, cr_pts]).buffer(0.12).buffer(-0.12)
    C_AT, C_ROT = H(1.3, 1.08), -HEAD_TILT

    def place_crown(g):
        return translate(rotate(g, C_ROT, origin=(0, 0)), *C_AT)

    crown = place_crown(crown_local)
    crown_band = place_crown(cr_band)
    pearl_pts = [np.array(place_crown(LineString([p, p])).coords[0]) for p in [(-1.45, -2.15), (0.0, -2.45), (1.45, -2.15)]]

    body_tail = unary_union([body, tail]).buffer(0.3, 32).buffer(-0.3, 32)     # fillet where the tail leaves the rump
    parts = [body_tail, chest, crown] + list(legs.values())

    # ---------------- leads that follow the form ----------------
    # head | neck: a soft curve from the back of the crown to under the jaw
    hl0 = np.array(place_crown(LineString([(-1.2, 0.0), (-1.2, 0.0)])).coords[0])
    head_line = LineString(np.vstack([[hl0], catmull([tuple(hl0), H(-0.2, 0.2), H(0.25, -0.8), H(0.55, -1.9)], n=12)[1:]]))
    head = Polygon(list(head_line.coords) + [(34, 18), (34, 6), tuple(hl0 + [0, -3])]).buffer(0).intersection(body)
    # a jewelled band round the neck (harness)
    band_a = curve([(21.6, 16.2), (23.3, 17.4), (25.2, 18.3), (27.4, 18.8)], n=12)
    band_b = curve([(21.05, 17.15), (22.75, 18.35), (24.65, 19.25), (26.85, 19.75)], n=12)
    band_mid = curve([(21.33, 16.68), (23.03, 17.88), (24.93, 18.78), (27.1, 19.27)], n=12)
    neck_band = Polygon(list(band_a.coords) + list(band_b.coords)[::-1]).buffer(0).intersection(body)
    # saddle cloth over the hump: field + border, hem with tassels
    cloth = Polygon([(10.75, 12.0), (18.2, 12.0), (18.0, 17.0), (18.25, 21.5), (14.3, 21.85),
                     (10.55, 21.5), (10.85, 17.0)]).buffer(0).intersection(body)
    cloth_in = Polygon([(11.6, 12.0), (17.3, 12.0), (17.2, 17.0), (17.35, 20.7), (14.3, 21.0),
                        (11.45, 20.7), (11.7, 17.0)]).buffer(0)
    cloth_mid = LineString([(11.15, 17.0), (11.0, 21.1), (14.3, 21.43), (17.8, 21.1), (17.6, 17.0), (17.6, 12.0)])
    cloth_field = cloth.intersection(cloth_in)
    lozenge = Polygon([(14.3, 17.15), (15.4, 18.6), (14.3, 20.05), (13.2, 18.6)])
    # base of the neck: from the neck band down to where the near foreleg leaves the chest
    neck_line = curve([(24.65, 19.0), (23.9, 20.5), (22.9, 21.7), (21.9, 22.8), (21.45, 23.9)], n=14)

    near = unary_union([legs["front_near"], legs["rear_near"]])
    far = unary_union([legs["front_far"], legs["rear_far"]])
    inner_body = body.buffer(-0.05)
    leads = [head_line, band_a, band_b, cloth.exterior.difference(chest), cloth_in.exterior, lozenge.exterior,
             neck_line,
             chest.exterior.difference(inner_body), LineString([(7.5, LID_Y), (10.45, LID_Y)]).intersection(chest),
             crown_band.exterior]
    for k in ("front_near", "rear_near"):
        leads.append(legs[k].exterior.difference(inner_body))
    for k in ("front_far", "rear_far"):
        leads.append(legs[k].exterior.difference(inner_body).difference(near))
        leads.append(body.exterior.intersection(legs[k].buffer(0.05)).difference(near))   # belly line over its top
    leads.append(body.exterior.intersection(chest.buffer(0.3)))

    def role_of(pt, pane):
        if crown.buffer(0.05).contains(pt):
            return "gold"
        if chest.buffer(0.05).contains(pt):
            return "chest_lid" if pt.y < LID_Y else "gold"
        if tail.contains(pt) and not body.contains(pt):
            return "clear"
        if neck_band.contains(pt):
            return "neck_band"
        if lozenge.contains(pt):
            return "clear"
        if cloth_field.contains(pt):
            return "cloth"
        if cloth.contains(pt):
            return "cloth_border"
        if far.contains(pt) and not near.contains(pt) and not body.buffer(-0.2).contains(pt):
            return "hide_far"
        if head.contains(pt):
            return "clear"
        if near.contains(pt) and not body.buffer(-0.2).contains(pt):
            return "clear"
        return "hide"

    # ---------------- the night scene (design units, mapped to mm) ----------------
    def scenery(ctx, fr):
        hc = np.array(fr["hole_c"])
        regs = []
        # Bethlehem, small on the right-hand horizon: flat roofs, two domes, a tower
        town = unary_union([
            Polygon([(23.6, Y_H), (23.6, 21.0), (27.9, 21.0), (27.9, Y_H)]),             # flat roofs
            Point(27.0, 21.0).buffer(0.8, 32).intersection(Polygon([(24, 21.0), (29, 21.0), (29, 18), (24, 18)])),
            Polygon([(27.8, Y_H), (27.8, 21.45), (29.2, 21.45), (29.2, Y_H)]),
            Polygon([(29.1, Y_H), (29.1, 20.6), (29.8, 20.6), (29.8, Y_H)]),             # tower
            Polygon([(29.05, 20.62), (29.45, 20.0), (29.85, 20.62)]),
            Polygon([(29.7, Y_H), (29.7, 21.3), (32.5, 21.3), (32.5, Y_H)]),
        ]).buffer(0)
        # the star's rays: narrow light wedges between wide wedges of dark, starry sky.
        # One broad beam falls on Bethlehem ("the star ... stood over where the young child was"),
        # one on Caspar's face; the rest repeat round the hole.
        def ang(p):
            return np.degrees(np.arctan2(p[1] - hc[1], p[0] - hc[0])) % 360

        town_mm = ctx.T(town).intersection(fr["field"])
        tang = [ang(c) for g in getattr(town_mm, "geoms", [town_mm]) for c in g.exterior.coords]
        beam = (min(min(tang) - 1.5, 34.0), max(tang) + 1.5)    # its edge dives into the halo (no sliver)
        face = ang(ctx.Tp([H(2.6, 0.2)])[0])
        lights = [(face - 6, face + 6), beam]
        c = beam[1] + 43                                       # keeps ray edges off the pocket under the tail
        while c + 6 < 360 + face - 6 - 20:
            lights.append((c - 6, c + 6))
            c += 36
        lights.sort()
        edges = []
        for i, (lo, hi) in enumerate(lights):
            nlo = lights[(i + 1) % len(lights)][0] + (360 if i + 1 == len(lights) else 0)
            edges += [(lo, hi, "starlight"), (hi, nlo, "night")]
        for lo, hi, role in edges:
            a_ = np.radians(np.linspace(lo, hi, 24))
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a_]
            regs.append({"poly": Polygon(pts), "role": role})

        big = 200
        # dune bands below a level horizon: long, low crests
        def band(y, amp, phase, wl=17.0):
            xs = np.linspace(-20, 60, 120)
            top = [(x, y + amp * np.sin(2 * np.pi * x / wl + phase)) for x in xs]
            return Polygon(top + [(60, big), (-20, big)])

        regs.append({"poly": ctx.T(band(Y_H, 0.0, 0.0)), "role": "dune_far"})
        regs.append({"poly": ctx.T(band(25.7, 0.55, 1.4, 16.0)), "role": "dune_mid"})
        regs.append({"poly": ctx.T(band(30.4, 0.45, 0.4, 17.0)), "role": "dune_front"})

        regs.append({"poly": ctx.T(town), "role": "town"})
        return regs

    # ---------------- painted textures (mm) ----------------
    def star_shape(c, r):
        pts = []
        for i in range(8):
            a = np.radians(-90 + i * 45)
            rr = r if i % 2 == 0 else r * 0.3
            pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
        return Polygon(pts)

    # candidate star positions: a fine jittered grid, in random order; each night pane keeps
    # the ones that fit, never closer than STAR_GAP to a star already placed (evenly scattered)
    rng = np.random.default_rng(11)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.6)):
        for gx in np.arange(0.3 + (0.3 if j % 2 else 0), 35, 0.6):
            p = np.array([gx, gy]) + rng.uniform(-0.2, 0.2, 2)
            r = rng.choice([0.0, 0.38, 0.48, 0.62], p=[0.3, 0.3, 0.25, 0.15])
            star_field.append((p, r))
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    STAR_GAP = 1.55
    placed = []

    def hatch(reg, pitch, angle, minlen=0.15):
        a = np.radians(angle)
        dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
        if reg.is_empty:
            return []
        c = np.array(reg.centroid.coords[0]); R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
        out = []
        for kk in np.arange(-R, R, pitch):
            p0 = c + nv * kk - dv * R
            out.append(LineString([p0, p0 + dv * 2 * R]).intersection(reg))
        return out

    def t_night(pane, ctx):
        """Dark glass (cross-hatch) with small clear stars."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.45).is_empty:                  # a thin piece: plain hatch, no stars
            return hatch(reg, 0.3, 45)
        inner = pane.buffer(-0.35)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p, r in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            rr = r if r > 0 else 0.3
            if not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < STAR_GAP for q in placed):
                continue
            placed.append(p)
            if r > 0:
                s = star_shape(p, r)
                out.append(s.exterior)
                holes.append(s.buffer(0.16, join_style="mitre"))
            else:                                       # a small round star
                out.append(Point(*p).buffer(0.11, 10).exterior)
                holes.append(Point(*p).buffer(0.3, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.34, 45) + hatch(reg, 0.34, -45)

    def t_starlight(pane, ctx):
        """The star's light: fine streaks running straight out from the hole."""
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        out = []
        for a in np.linspace(0, 2 * np.pi, 150, endpoint=False):
            d = np.array([np.cos(a), np.sin(a)])
            out.append(LineString([hc, hc + d * 40]).intersection(reg))
        return out

    def ripples(pane, pitch, seg, gap, lift):
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, pitch)):
            x = x0 - (seg + gap) * (0.5 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString(catmull([(x, y), (x + seg / 2, y - lift), (x + seg, y)], n=6)).intersection(reg))
                x += seg + gap
        return out

    srng = np.random.default_rng(5)

    def stipple(pane, pitch, r):
        """Sand: loosely scattered grains."""
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0, y1, pitch * 0.87)):
            for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
                q = Point(x + srng.uniform(-0.3, 0.3) * pitch, y + srng.uniform(-0.3, 0.3) * pitch)
                if reg.contains(q):
                    out.append(q.buffer(r, 6).exterior)
        return out

    def t_dune_far(pane, ctx):
        return ripples(pane, 0.42, 0.8, 0.5, 0.08)

    def t_dune_mid(pane, ctx):
        return stipple(pane, 0.6, 0.07)

    def t_dune_front(pane, ctx):
        return stipple(pane, 0.7, 0.08)

    def t_town(pane, ctx):
        """White houses with a few small dark arched windows."""
        out = []
        for (x, y) in [(25.6, 21.62), (26.4, 21.62), (27.3, 21.62), (28.5, 21.8), (29.45, 21.05), (30.4, 21.75)]:
            p = ctx.Tp([(x, y)])[0]
            w = Polygon([(p[0] - 0.08, p[1] + 0.14), (p[0] - 0.08, p[1] - 0.08), (p[0], p[1] - 0.16),
                         (p[0] + 0.08, p[1] - 0.08), (p[0] + 0.08, p[1] + 0.14)])
            if pane.buffer(-0.1).contains(w):
                out.append(w.exterior)
        return out

    def t_cloth(pane, ctx):
        """Rich saddle cloth: a lattice of diamonds with a jewel in each."""
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        P = 1.0
        out = hatch(reg, P, 55) + hatch(reg, P, -55)
        c = np.array(reg.centroid.coords[0])
        R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
        ns = [np.array([-np.sin(np.radians(a)), np.cos(np.radians(a))]) for a in (55, -55)]
        M = np.array(ns)
        inner = pane.buffer(-0.3)
        m = int(2 * R / P) + 2
        for i in range(m):
            for j in range(m):
                s = np.array([ns[0] @ c - R + (i + 0.5) * P, ns[1] @ c - R + (j + 0.5) * P])
                q = np.linalg.solve(M, s)
                if inner.contains(Point(*q)):
                    out.append(Point(*q).buffer(0.14, 8).exterior)
        return out

    def t_cloth_border(pane, ctx):
        """A row of pearls along the border."""
        reg = pane.buffer(-0.15)
        mid = ctx.T(cloth_mid)
        out = []
        for d in np.arange(0.2, mid.length, 0.5):
            q = mid.interpolate(d)
            if reg.contains(q.buffer(0.12)):
                out.append(q.buffer(0.11, 8).exterior)
        return out

    def t_neck_band(pane, ctx):
        """A row of jewels along the band."""
        reg = pane.buffer(-0.12)
        mid = ctx.T(band_mid)
        out = []
        for s in np.arange(0.35, mid.length, 0.6):
            p = mid.interpolate(s)
            if reg.contains(p.buffer(0.18)):
                out.append(p.buffer(0.16, 10).exterior)
        return out

    def t_chest_lid(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.36, 90)

    def t_hide_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.3, 75)

    def t_hide(pane, ctx):
        """Camel hide: clear glass, a few shading strokes on the side away from the light."""
        away = pane.difference(translate(pane, -0.5, -0.65))
        return hatch(away.buffer(-0.08), 0.32, -35)

    tassels = []
    for x in (11.5, 12.9, 14.3, 15.7, 17.1):
        yb = 21.5 + 0.35 * (1 - ((x - 14.3) / 4.0) ** 2)
        tassels.append(LineString([(x, yb), (x, yb + 0.25)]))
        tassels.append(smooth([(x, yb + 0.22), (x + 0.26, yb + 0.55), (x, yb + 0.85), (x - 0.26, yb + 0.55)], n=6).exterior)

    star_c = (14.3, 18.6)
    details = [
        curve([H(5.3, -0.82), H(4.7, -0.92), H(4.1, -0.9), H(3.7, -0.8)], n=6),  # mouth
        curve([H(4.55, 0.3), H(4.95, 0.1)], n=4),                               # nostril
        curve([H(0.9, 0.72), H(1.5, 0.85), H(2.2, 0.68)], n=6),                 # heavy brow
        star_shape(star_c, 0.75).exterior,                                      # the star on his saddle cloth
        curve([(8.4, 19.0), (8.9, 20.3), (9.6, 21.4), (10.35, 22.15)], n=10),    # painted: round of the thigh
        curve([(18.15, 19.3), (18.85, 20.6), (19.45, 21.8), (19.8, 22.7)], n=10),  # painted: back of the shoulder
    ] + tassels

    eyes = [(H(1.55, 0.3), 0.3), ((9.35, LID_Y), 0.22)] + [(tuple(p), 0.28) for p in pearl_pts]

    return Subject(
        name="caspar-camel",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=eyes,
        halo=(H(1.7, 0.45), 4.1),
        scenery=scenery,
        sky_rays=0,
        textures={"night": t_night, "starlight": t_starlight, "dune_far": t_dune_far, "dune_mid": t_dune_mid,
                  "dune_front": t_dune_front, "town": t_town, "cloth": t_cloth,
                  "cloth_border": t_cloth_border, "neck_band": t_neck_band, "chest_lid": t_chest_lid,
                  "hide_far": t_hide_far, "hide": t_hide},
    )
