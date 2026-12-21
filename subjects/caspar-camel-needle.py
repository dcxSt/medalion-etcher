"""Caspar the Camel - through the eye of a needle (the reverse of caspar-camel).

In old age Caspar gave away every coin he had ever carried, and in the 51st year of
our Lord, at Antioch, he became the first camel ever to pass through the eye of a
needle ("it is easier for a camel to go through the eye of a needle...", Mt 19:24).
He described it as "snug".

The medallion's hole is the needle's eye: the jewelled collar round the hole is the
rim of the eye, and the needle's steel shaft flares out from under it and runs down to
a fine point on the left. A thread runs through the eye: its loose end loops down the
left and tucks round behind the needle; the other end is tied round Caspar's neck - he
has been threaded through. Caspar is the same camel as on the front (Roman nose, droopy
lip, knobbly pacing legs, tufted tail, halo) strolling off to the right with his head
held high and his eyes shut in contentment. The crown, the jewels and the gift chest
are gone: he wears a plain rope halter and a patched blanket (sewn, presumably, with
that needle). It is daytime (the front is night): the sun blazes out of the eye in
rings and beams, and the walls of Antioch stand small on a level horizon.

Design units are those of caspar-camel.py (it lands at about 0.94 mm per unit). Y points down.

The needle's shaft is part of the subject (so the builder makes room for it and keeps
Caspar on the right), which means its position is given in design units: EYE is where
the hole's centre lands. If you change Caspar's outline the placement shifts, so re-tune
EYE until the build stops warning that the needle misses the eye.
"""
import warnings

import numpy as np
import shapely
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


def bold(pts, width, n=8, step=0.05):
    """A painted stroke `width` thick: a few parallel copies of a smooth curve."""
    c = curve(pts, n=n)
    return [c.offset_curve(o) for o in np.arange(-width / 2, width / 2 + 1e-9, step)]


GROUND = 29.7
Y_H = 22.2           # horizon (above the belly, so no sky slivers between the legs)

# the head: the front's head, carried higher (he is pleased with himself)
HEAD_BASE = np.array([24.55, 11.08])
HEAD_TILT = 40.25
NECK_FRONT = [(26.07, 13.35), (26.20, 16.10), (25.80, 19.12), (24.70, 21.38), (23.10, 22.70)]
NECK_BACK = [(21.75, 18.12), (22.62, 15.85), (23.20, 13.28), (23.75, 11.30)]
RUMP = [(9.6, 22.55), (7.8, 21.6), (7.1, 20.4), (7.3, 19.3), (8.3, 18.6), (9.7, 18.3), (10.9, 17.5)]
_u = np.array([np.cos(np.radians(HEAD_TILT)), -np.sin(np.radians(HEAD_TILT))])
_n = np.array([-_u[1], _u[0]]) * -1


def H(s, h):
    """A point s along the head (back of skull -> muzzle) and h above its axis."""
    return tuple(HEAD_BASE + _u * s + _n * h)


# ---- the needle, in design units. The builder places Caspar + the needle's shaft as one subject.
# EYE is where the hole's centre lands in design units (tuned so the shaft points straight out of
# the hole); K_EST is the expected mm per unit, so the needle's sizes below can be given in mm.
# The shaft starts just outside the collar's keep-clear ring (R_TOP_MM); the scenery bridges the gap.
K_EST = 0.945
EYE = np.array([15.495, 6.416])
THETA = -44.0                         # degrees from straight down; negative = toward the lower left
R_TOP_MM = 7.78                       # the needle (subject) starts just outside the collar's keep-clear ring
R_NECK_MM = 10.8                      # where its flare under the eye has narrowed to the shaft
R_TIP_MM = 18.0
THREAD_MM = 0.54                      # the thread's line weight (bolder than any lead)
SKY = "sky_a"                         # the sky: rings of light round the eye (the style's glow)
_d = np.array([np.sin(np.radians(THETA)), np.cos(np.radians(THETA))])      # along the needle, toward the tip
_nn = np.array([-_d[1], _d[0]])                                             # across it


def needle_hw(r):
    """Half-width (mm) of the needle at distance r (mm) from the eye's centre."""
    r = np.asarray(r, float)
    r_t = R_TIP_MM - 4.4                                   # where the point starts to taper
    shaft = np.interp(r, [R_NECK_MM, r_t], [0.68, 0.62])
    x = np.clip((r - r_t) / (R_TIP_MM - r_t), 0, 1)
    tip = 0.62 * (1 - x * x)                               # joins the shaft smoothly, ends in a sharp point
    flare = 0.68 + 0.95 * np.clip((R_NECK_MM - r) / (R_NECK_MM - 7.0), 0, 1) ** 2
    return np.where(r < R_NECK_MM, flare, np.where(r < r_t, shaft, tip))


def needle_poly(r0, r1, n=60, cap=None):
    """The needle outline between r0 and r1 (mm from the eye centre), in design units.
    cap: radius (mm) of an arc around the eye closing the r0 end (else a straight edge)."""
    rs = np.linspace(r0, r1, n)
    hw = needle_hw(rs)
    left = [EYE + (_d * r + _nn * w) / K_EST for r, w in zip(rs, hw)]
    right = [EYE + (_d * r - _nn * w) / K_EST for r, w in zip(rs, hw)]
    if cap:                                  # an arc round the eye, from the right edge to the left edge
        ax = np.arctan2(_d[1], _d[0])
        ph = np.arctan2(hw[0], r0)
        arc = [EYE + cap / K_EST * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(ax - ph, ax + ph, 16)]
        return Polygon(arc[1:-1] + left + right[::-1]).buffer(0)
    return Polygon(left + right[::-1]).buffer(0)


def build(style):
    # ---------------- Caspar: head, neck and body are ONE outline (as on the front) ----------------
    body = smooth([
        H(-0.3, 0.75), H(-0.35, 1.45), H(-0.15, 2.1), H(0.3, 2.05), H(0.55, 1.35),   # poll, small round ear
        H(1.4, 1.25), H(2.6, 0.95), H(3.8, 0.85),                               # brow -> Roman nose
        H(4.85, 0.6), H(5.35, 0.0), H(5.35, -0.6),                              # nose -> soft muzzle
        H(5.05, -1.1), H(4.5, -1.5), H(3.9, -1.32),                             # droopy lower lip
        H(3.3, -0.95), H(2.2, -1.0), H(0.9, -1.35),                             # chin -> jaw
        *NECK_FRONT,                                                            # front of the neck
        (21.5, 23.25), (19.6, 23.45), (16.0, 23.25), (12.4, 22.95),             # chest -> belly
        *RUMP,                                                                  # rump, croup
        (11.9, 16.2), (13.4, 15.2), (15.2, 15.6), (16.9, 16.9),                 # hump
        (18.6, 17.9), (20.4, 18.7), *NECK_BACK,                                  # withers -> top of the neck
    ], n=20)

    # legs: camels pace, so the near legs swing forward together and the far legs push back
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

    # thin tail with a tuft, swinging out from the rump as on the front
    # (so thin that the outline lead fills it: it etches as one solid stroke)
    tail = unary_union([limb([(7.8, 20.0), (6.7, 19.95), (5.85, 20.7), (5.45, 22.0)], [0.5, 0.46, 0.42, 0.42]),
                        smooth([(5.45, 21.8), (5.65, 22.35), (5.47, 22.95), (5.25, 22.35)], n=6)]).buffer(0)
    body_tail = unary_union([body, tail]).buffer(0.3, 32).buffer(-0.3, 32)

    # the needle's steel shaft, from just under the eye to its point
    shaft = needle_poly(R_TOP_MM, R_TIP_MM, n=110, cap=R_TOP_MM)
    parts = [body_tail, shaft] + list(legs.values())

    # ---------------- leads that follow the form ----------------
    # head | neck: the rope halter's headpiece, from behind the ear to under the jaw
    head_line = curve([H(-0.7, 1.9), H(-0.25, 0.3), H(0.2, -0.8), H(0.5, -1.9)], n=12)
    head = Polygon(list(head_line.coords) + [H(8, -6), H(8, 6), H(-0.7, 5)]).buffer(0).intersection(body)
    # the halter's noseband, round the muzzle behind the nostril
    noseband = curve([H(3.6, 1.6), H(3.5, 0.0), H(3.3, -1.8)], n=8)
    # the thread, tied round his neck
    knot_back, knot_front = np.array([21.6, 14.0]), np.array([27.0, 16.2])
    band_c = curve([knot_back, (knot_back + knot_front) / 2 + (0, 0.3), knot_front], n=10)
    band_dir = (knot_front - knot_back) / np.linalg.norm(knot_front - knot_back)
    tie_pt = np.array(min(band_c.intersection(body.exterior).geoms, key=lambda q: q.distance(Point(*knot_back))).coords[0])
    # a plain blanket over the hump (no jewels, no tassels), with one patch sewn on askew
    cloth = Polygon([(10.75, 12.0), (18.2, 12.0), (18.0, 17.0), (18.25, 21.4), (14.3, 21.7),
                     (10.55, 21.4), (10.85, 17.0)]).buffer(0).intersection(body)
    cloth_in = Polygon([(11.6, 12.0), (17.3, 12.0), (17.2, 17.0), (17.35, 20.6), (14.3, 20.85),
                        (11.45, 20.6), (11.7, 17.0)]).buffer(0)
    patch = rotate(Polygon([(12.6, 18.1), (14.8, 18.1), (14.8, 20.0), (12.6, 20.0)]), -9, origin=(13.7, 19.05))

    near = unary_union([legs["front_near"], legs["rear_near"]])
    far = unary_union([legs["front_far"], legs["rear_far"]])
    inner_body = body.buffer(-0.05)
    # the thread round his neck: two leads side by side, so it etches as one bold line like the thread outside
    tie_lines = [band_c.offset_curve(o) for o in (-0.13, 0.13)]
    leads = [head_line, noseband, *tie_lines, cloth.exterior, cloth_in.exterior, patch.exterior]
    for k in ("front_near", "rear_near"):
        leads.append(legs[k].exterior.difference(inner_body))
    for k in ("front_far", "rear_far"):
        leads.append(legs[k].exterior.difference(inner_body).difference(near))
        leads.append(body.exterior.intersection(legs[k].buffer(0.05)).difference(near))

    cloth_field = cloth.intersection(cloth_in)

    def role_of(pt, pane):
        if shaft.buffer(0.05).contains(pt):
            return "steel"
        if tail.contains(pt) and not body.contains(pt):
            return "clear"
        if patch.contains(pt):
            return "patch"
        if cloth_field.contains(pt):
            return "blanket"
        if cloth.contains(pt):
            return "blanket_border"
        if far.contains(pt) and not near.contains(pt) and not body.buffer(-0.2).contains(pt):
            return "hide_far"
        if head.contains(pt):
            return "clear"
        if near.contains(pt) and not body.buffer(-0.2).contains(pt):
            return "clear"
        return "hide"

    # ---------------- the thread's centre lines (mm on the medallion) ----------------
    def thread_lines(ctx):
        hc = np.asarray(ctx.hole_c)
        P = lambda a, r: hc + r * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        # the loose end: out of the eye on the upper left, a lazy loop down the left of the field that
        # tucks round behind the needle
        A = lambda along, across: hc + _d * along + _nn * across      # relative to the needle (across > 0: above it)
        loose = LineString(catmull([P(182, 6.0), P(182, 7.5), hc + (-9.3, 1.4), hc + (-10.6, 4.0),
                                    A(12.2, 2.6), A(13.2, 0.0)], n=16))
        # the other end: out of the eye on the lower right, sagging down to the knot on his neck
        tie = ctx.Tp([tie_pt])[0]
        into = ctx.Tp([tie_pt + band_dir * 0.9])[0]
        low = ctx.Tp([(18.9, 15.85)])[0]                       # the sag, clear above his withers
        tied = LineString(catmull([P(84, 6.0), P(84, 7.6), low, tie, into], n=14))
        return {"loose": loose, "tied": tied}

    # ---------------- the scene (mm on the medallion) ----------------
    def scenery(ctx, fr):
        regs = []
        big = 200
        hc = np.asarray(fr["hole_c"])
        miss = np.linalg.norm(ctx.Tp([EYE])[0] - hc)
        if miss > 0.15:
            warnings.warn(f"caspar-camel-needle: the needle misses the eye by {miss:.2f} mm - re-tune EYE")
        # the sun blazes out of the eye: rings of light round it (the style's glow) and three narrow
        # sunbeams toward Caspar. The needle and the thread's loose loop lie in one broad stretch of sky,
        # so no beam edge runs alongside the needle; no edge meets the knot or grazes the halo, and none
        # ends in the narrow tips where the collar meets the ring.
        ax = np.degrees(np.arctan2(_d[1], _d[0]))              # the needle's direction from the eye
        wedges = [(0, 360, SKY)] + [(ax + o - 6, ax + o + 6, "sunbeam") for o in (-32, -108, -155)]
        for lo, hi, role in wedges:
            a = np.radians(np.linspace(lo, hi, 24))
            regs.append({"poly": Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a]),
                         "role": role})

        def band(y, amp=0.0, wl=17.0, phase=0.0):
            xs = np.linspace(-20, 60, 120)
            return Polygon([(x, y + amp * np.sin(2 * np.pi * x / wl + phase)) for x in xs] + [(60, big), (-20, big)])

        # level ground below the horizon: far fields, then the road
        regs.append({"poly": ctx.T(band(Y_H)), "role": "field_far"})
        regs.append({"poly": ctx.T(band(26.2, 0.3, 15.0, 1.0)), "role": "field_mid"})
        regs.append({"poly": ctx.T(band(30.6, 0.3, 17.0, 0.4)), "role": "road"})
        # the walls of Antioch, small on the right-hand horizon: a wall, a gate between two towers, a dome
        town = unary_union([
            Polygon([(24.6, Y_H), (24.6, Y_H - 0.95), (33.0, Y_H - 0.95), (33.0, Y_H)]),
            Polygon([(26.4, Y_H), (26.4, Y_H - 2.0), (27.3, Y_H - 2.0), (27.3, Y_H)]),
            Polygon([(28.5, Y_H), (28.5, Y_H - 2.0), (29.4, Y_H - 2.0), (29.4, Y_H)]),
            Point(27.9, Y_H - 1.6).buffer(0.8, 32).intersection(Polygon([(20, Y_H - 1.6), (35, Y_H - 1.6), (35, 0), (20, 0)])),
            Polygon([(27.2, Y_H), (27.2, Y_H - 1.65), (28.6, Y_H - 1.65), (28.6, Y_H)]),
        ]).buffer(0)
        regs.append({"poly": ctx.T(town), "role": "town"})

        # the thread through the eye: one bold black line (a hair-thin region drawn as a single lead,
        # heavier than any other lead). Width 0.54 + 0.01 keeps the lead fill free of a centre hairline.
        th = thread_lines(ctx)
        for line in (th["loose"], th["tied"]):
            regs.append({"poly": shapely.set_precision(line.buffer(0.005, cap_style="flat"), 0.001),
                         "role": "thread", "lead_mm": THREAD_MM})

        # the needle's neck, joining the shaft to the eye's rim across the collar's keep-clear gap:
        # all lead (its outline plus two leads across), so the steel runs unbroken into the eye's rim
        neck = needle_poly(6.6, R_TOP_MM + 0.3, n=20)
        across = [LineString([hc + r * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
                              for a in np.linspace(ax - 25, ax + 25, 30)]) for r in (7.4, 7.6)]
        regs.append({"poly": shapely.set_precision(ctx.T(neck), 0.002), "role": "steel", "lead_mm": 0.45,
                     "leads": across})
        return regs

    # ---------------- painted textures (mm) ----------------
    def hatch(reg, pitch, angle):
        a = np.radians(angle)
        dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
        if reg.is_empty:
            return []
        c = np.array(reg.centroid.coords[0]); R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
        return [LineString([c + nv * kk - dv * R, c + nv * kk + dv * R]).intersection(reg)
                for kk in np.arange(-R, R, pitch)]

    def t_steel(pane, ctx):
        """Polished steel: one fine line along the shaded (lower right) side, running into the point."""
        hc = np.asarray(ctx.hole_c)
        tip = ctx.Tp([EYE + _d * R_TIP_MM / K_EST])[0]
        u = (tip - hc) / np.linalg.norm(tip - hc); n = np.array([u[1], -u[0]])
        if n @ np.array([1.0, 1.0]) < 0:
            n = -n                                         # n points to the shaded side (away from the light)
        reg = pane.buffer(-0.1)
        out = []
        rs = np.linspace(8.0, np.linalg.norm(tip - hc), 40)
        side = [hc + u * r + n * 0.45 * float(needle_hw(r * K_EST / ctx.k)) for r in rs]
        out.append(LineString(side).intersection(reg))
        return out

    def t_sunbeam(pane, ctx):
        """Sunlight: fine streaks running straight out from the eye."""
        reg = pane.buffer(-0.12)
        hc = np.asarray(ctx.hole_c)
        return [LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, 150, endpoint=False)]

    srng = np.random.default_rng(5)

    def stipple(pane, pitch, r):
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0, y1, pitch * 0.87)):
            for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
                q = Point(x + srng.uniform(-0.3, 0.3) * pitch, y + srng.uniform(-0.3, 0.3) * pitch)
                if reg.contains(q):
                    out.append(q.buffer(r, 6).exterior)
        return out

    def t_field_far(pane, ctx):
        """The far plain: rows of little arcs (crops, far off)."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.42)):
            x = x0 - (0.65 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString(catmull([(x, y), (x + 0.4, y - 0.08), (x + 0.8, y)], n=6)).intersection(reg))
                x += 1.3
        return out

    def t_field_mid(pane, ctx):
        """Nearer ground: rows of furrows (short dashes)."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.5)):
            x = x0 - (0.6 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 0.9, y)]).intersection(reg))
                x += 1.3
        return out

    def t_road(pane, ctx):
        return stipple(pane, 0.7, 0.08)

    def t_town(pane, ctx):
        """White walls, a dark arched gate between the towers, a window in each tower."""
        out = []
        reg = pane.buffer(-0.1)
        g0, g1 = ctx.Tp([(27.5, Y_H)])[0], ctx.Tp([(28.3, Y_H - 1.0)])[0]
        gx, gw = (g0[0] + g1[0]) / 2, (g1[0] - g0[0]) / 2
        gate = Point(gx, g1[1] + gw).buffer(gw, 24).union(Polygon([(g0[0], g0[1]), (g0[0], g1[1] + gw),
                                                                  (g1[0], g1[1] + gw), (g1[0], g0[1])]))
        gate = gate.intersection(reg)
        if not gate.is_empty:
            out += [gate.exterior] if gate.geom_type == "Polygon" else []
            out += hatch(gate.buffer(-0.05), 0.2, 45) + hatch(gate.buffer(-0.05), 0.2, -45)
        for (x, y) in [(26.85, Y_H - 1.45), (28.95, Y_H - 1.45)]:
            p = ctx.Tp([(x, y)])[0]
            w = Polygon([(p[0] - 0.08, p[1] + 0.16), (p[0] - 0.08, p[1] - 0.06), (p[0], p[1] - 0.15),
                         (p[0] + 0.08, p[1] - 0.06), (p[0] + 0.08, p[1] + 0.16)])
            if reg.contains(w):
                out.append(w.exterior)
        return out

    def t_blanket(pane, ctx):
        """A plain woven blanket: soft horizontal stripes."""
        return hatch(pane.buffer(-0.1), 0.45, 0)

    def t_patch(pane, ctx):
        """The patch: another cloth (cross-hatched)."""
        reg = pane.buffer(-0.12)
        return hatch(reg, 0.42, 36) + hatch(reg, 0.42, -54)

    def t_hide_far(pane, ctx):
        return hatch(pane.buffer(-0.08), 0.3, 75)

    def t_hide(pane, ctx):
        away = pane.difference(translate(pane, -0.5, -0.65))
        return hatch(away.buffer(-0.08), 0.32, -35)

    # big stitches round the patch, sewn with that needle
    stitches = []
    pe = patch.exterior
    for s in np.arange(0.25, pe.length, 0.55):
        p = np.array(pe.interpolate(s).coords[0])
        q = np.array(pe.interpolate(s + 0.05).coords[0])
        t = (q - p) / np.linalg.norm(q - p); n = np.array([-t[1], t[0]])
        stitches.append(LineString([p - n * 0.32, p + n * 0.32]))

    lashes = [LineString([H(s, -0.15 + 0.12 * abs(s - 1.55)), H(s - 0.12, -0.5 + 0.12 * abs(s - 1.55))])
              for s in (1.2, 1.55, 1.9)]
    details = [
        *bold([H(5.3, -0.82), H(4.7, -0.95), H(4.1, -0.88), H(3.75, -0.55)], 0.1, n=6),  # a smile
        curve([H(4.55, 0.3), H(4.95, 0.1)], n=4),                               # nostril
        *bold([H(1.05, 0.15), H(1.55, -0.12), H(2.05, 0.15)], 0.16),            # eye shut in contentment
        *lashes,
        curve([H(0.95, 0.75), H(1.55, 0.88), H(2.2, 0.72)], n=6),               # heavy brow
        curve([(8.4, 19.4), (8.9, 20.5), (9.6, 21.5), (10.35, 22.15)], n=10),    # painted: round of the thigh
        curve([(18.15, 19.3), (18.85, 20.6), (19.45, 21.8), (19.8, 22.7)], n=10),  # painted: back of the shoulder
    ] + stitches
    # the groove under the eye of the needle (painted)
    details.append(LineString([EYE + _d * 8.2 / K_EST, EYE + _d * 12.2 / K_EST]))

    return Subject(
        name="caspar-camel-needle",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=[(tuple(tie_pt + band_dir * 0.3), 0.5)],         # the knot
        halo=(H(1.7, 0.45), 4.1),
        scenery=scenery,
        sky_rays=0,                       # the scene brings its own sunburst (see scenery)
        textures={"sunbeam": t_sunbeam, "steel": t_steel, "field_far": t_field_far,
                  "field_mid": t_field_mid, "road": t_road, "town": t_town, "blanket": t_blanket,
                  "patch": t_patch, "hide_far": t_hide_far, "hide": t_hide},
        # "blanket_border" is not a style role or texture, so it renders as clear glass
    )
