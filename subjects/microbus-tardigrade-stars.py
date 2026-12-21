"""Microbus the Tardigrade - the stars fall from heaven (Revelation 6:12-14). Reverse of microbus-tardigrade.

"And the sun became black as sackcloth of hair, and the moon became as blood; and the stars of
heaven fell unto the earth, even as a fig tree casteth her untimely figs, when she is shaken of a
mighty wind. And the heaven departed as a scroll when it is rolled together."

Microbus intends to see out the end of the world, and here he is doing it: floating serenely in
the dark of space, tilted nose-up, legs hanging loose, eyes half shut, in no hurry. Round him the
stars fall (shooting stars, trailing their tails) and so do the figs (purple teardrops with a
curl of stem, streaks scratched behind them). In the left shoulder the sun has gone black, a dark
disc in a thin scratched corona, above the moon, a crescent red as blood. In the right shoulder
the sky itself is departing: its edge peels back as a ribbon (the sky's back, lined along the
curl) and rolls up into a scroll-end spiral, and behind it shines the light the sky was hiding.

Pinned layout: the design is drawn in mm. His rear claws on the ring (below), the moon on the
ring (left) and the scroll's roll on the ring (right) hold the builder at 1:1, so the scenery
(in mm) lines up. The tardigrade himself is in _microbus_tardigrade_common.py (the same figure
as the front, in its floating pose: the far legs foreshortened, hanging between the near ones).
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
from _microbus_tardigrade_common import Microbus, Pose, blade, catmull, hatch  # noqa: E402
from medallion_lib import Subject, flat  # noqa: E402

HOLE = np.array([17.5, 8.6])

S_FIG = 0.8                                    # Microbus's scale
AT = (17.56, 22.3)                             # his rear claws just touch the ring
TILT = 22.0                                    # nose up, floating

SUN = (8.35, 9.45, 1.4)                        # the black sun (x, y, r)
MOON = (5.249, 15.34, 2.25)                    # the blood moon (touches the ring: a pin)
CURL = (29.702, 15.348, 2.3)                   # the rolled-up edge of the sky (touches the ring: a pin)
EDGE = [(28.3, 13.05), (26.6, 11.9), (25.2, 10.6), (24.1, 9.0), (23.5, 7.4), (23.3, 6.2)]   # the sky's peeling edge, roll -> collar
FALL = np.array([-0.26, 1.0]) / np.hypot(0.26, 1.0)    # everything falls this way

# falling things: (kind, centre, size, spin in degrees)
FALLERS = [
    ("fig", (5.1, 21.7), 3.0, -16),
    ("star", (7.6, 26.6), 1.25, 10),
    ("fig", (29.7, 21.9), 2.9, 12),
    ("star", (26.9, 26.6), 1.25, 20),
    ("star", (11.2, 15.6), 1.1, -12),
]


def fig_shape(c, h, spin):
    """A fig: a teardrop, round and heavy at the bottom, drawn up to a point at the top where a
    short stem curls off. Returns (whole fig, its glint) placed at c and turned by spin."""
    w = h * 0.8
    pts = [(0, h * 0.5), (-w * 0.36, h * 0.43), (-w * 0.5, h * 0.18), (-w * 0.46, -h * 0.06), (-w * 0.3, -h * 0.26),
           (-w * 0.12, -h * 0.42), (0, -h * 0.5), (w * 0.12, -h * 0.42), (w * 0.3, -h * 0.26), (w * 0.46, -h * 0.06),
           (w * 0.5, h * 0.18), (w * 0.36, h * 0.43)]
    body = Polygon(catmull(pts, closed=True, n=10)).buffer(0)
    stem = blade([(0, -h * 0.44), (0.04 * h, -h * 0.62), (0.18 * h, -h * 0.74)], [0.46, 0.34, 0.24], n=6)
    glint = LineString(catmull([(-w * 0.3, -h * 0.02), (-w * 0.33, h * 0.14), (-w * 0.25, h * 0.3)], n=6))
    T = lambda g: affinity.translate(affinity.rotate(g, spin, origin=(0, 0)), *c)
    return T(unary_union([body, stem]).buffer(0)), T(glint)


def star_shape(c, r, spin, k=5, inner=0.48):
    pts = []
    for i in range(2 * k):
        a = np.radians(-90 + spin + i * 180.0 / k)
        rr = r if i % 2 == 0 else r * inner
        pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
    return Polygon(pts)


def build(style):
    M = Microbus(Pose(AT, angle=TILT, s=S_FIG), legs="float")
    fig_ = M.figure.union(M.claws)

    sx, sy, sr = SUN
    mx, my, mr = MOON
    moon = Point(mx, my).buffer(mr, 96).difference(Point(mx + 1.05, my - 0.7).buffer(mr * 0.82, 96)).buffer(0)
    sun = Point(sx, sy).buffer(sr, 64)

    # the scroll: the sky's edge curls into a roll; the spiral is the rolled sheet seen end-on
    cx, cy, cr = CURL
    roll = Point(cx, cy).buffer(cr, 96)
    turns = 1.55
    th = np.linspace(0, turns * 2 * np.pi, 500)
    rr = cr * (1 - 0.66 * (th / (turns * 2 * np.pi)) ** 0.85)   # an open spiral, tightening inward
    a0 = np.radians(232)                              # the outer turn starts where the peeling sheet comes in
    core_r = cr * 0.34                                 # the spiral ends on the core of the roll
    spiral = LineString(np.c_[cx + rr * np.cos(a0 + th), cy + rr * np.sin(a0 + th)]).intersection(roll.buffer(-0.02)) \
        .difference(Point(cx, cy).buffer(core_r - 0.02))
    core = Point(cx, cy).buffer(core_r, 32)
    # heaven's light, revealed where the sky has rolled away: the shoulder above the torn edge
    light = Polygon(list(catmull(EDGE, n=10)) + [(19.5, 2.0), (34.0, 2.0), (34.0, 14.9)]).buffer(0).difference(roll)
    # the peeling: along the edge the sky's pale back curls over, widening as it winds into the roll
    ec = catmull(EDGE, n=10)
    seg = np.diff(ec, axis=0); tg = np.vstack([seg, seg[-1:]]); tg /= np.linalg.norm(tg, axis=1)[:, None]
    nin = np.c_[tg[:, 1], -tg[:, 0]]                     # toward the dark sky (down-left)
    if nin[len(nin) // 2] @ np.array([-1.0, 1.0]) < 0:
        nin = -nin
    tt = np.linspace(0, 1, len(ec))
    wband = 2.4 - 1.3 * tt                               # wide at the roll, narrower at the collar
    band = Polygon(np.vstack([ec, (ec + nin * wband[:, None])[::-1]])).buffer(0).union(
        Point(*ec[0]).buffer(1.4, 32)).buffer(0)
    band_lines = [LineString(ec + nin * (wband * f)[:, None]) for f in np.arange(0.16, 0.95, 0.15)]

    falls = []
    for kind, c, size, spin in FALLERS:
        if kind == "fig":
            g, glint = fig_shape(c, size, spin)
            falls.append((g, "fig", [glint], None))
        else:
            st = star_shape(c, size, spin)
            back = -FALL
            nn = np.array([-back[1], back[0]])
            cc = np.asarray(c)
            tail = Polygon([tuple(cc + nn * size * 0.42), tuple(cc + back * size * 3.3), tuple(cc - nn * size * 0.42)])
            falls.append((unary_union([st, tail]).buffer(0), "star_fall", [], st))

    parts = M.parts + [moon, roll]
    leads = M.leads + [l for l in flat(spiral) if l.length > 0.1] + [LineString(core.exterior.coords)]

    def role_of(pt, pane):
        if fig_.buffer(0.02).contains(pt):
            return M.role(pt)
        if moon.buffer(0.05).contains(pt):
            return "blood_moon"
        return "scroll"

    def scenery(ctx, fr):
        regs = [{"poly": fr["field"], "role": "space"},
                {"poly": light, "role": "heaven"},
                {"poly": band.difference(light), "role": "curl_back"},
                {"poly": sun, "role": "black_sun"}]
        for g, role, _, _ in falls:
            regs.append({"poly": g, "role": role})
        return regs

    # ---------------- textures (mm) ----------------
    rng = np.random.default_rng(11)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.6)):
        for gx in np.arange(0.3 + (0.3 if j % 2 else 0), 35, 0.6):
            p = np.array([gx, gy]) + rng.uniform(-0.2, 0.2, 2)
            star_field.append(p)
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    placed = []
    avoid = unary_union([g for g, *_ in falls]).buffer(0.9)

    def space(pane, ctx):
        """Dark glass, with a few small stars still hanging on, each in a clear patch."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.45).is_empty:
            return hatch(reg, 0.34, 45) + hatch(reg, 0.34, -45)
        inner = pane.buffer(-0.4)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            if not inner.contains(Point(*p).buffer(0.3)) or avoid.contains(Point(*p)):
                continue
            if any(np.hypot(*(p - q)) < 2.2 for q in placed):
                continue
            placed.append(p)
            out.append(Point(*p).buffer(0.1, 10).exterior)
            holes.append(Point(*p).buffer(0.3, 12))
        # the black sun's thin corona: short rays scratched out of the dark round its disc
        for i in range(20):
            a = np.radians(i * 18 + 9)
            d = np.array([np.cos(a), np.sin(a)])
            ln = 0.95 if i % 2 else 0.6
            ray = LineString([np.array([sx, sy]) + d * (sr + 0.25), np.array([sx, sy]) + d * (sr + 0.25 + ln)])
            holes.append(ray.buffer(0.17))
            out += flat(ray.intersection(reg))
        # the streaks of the falling things, scratched out of the dark
        for g, role, *_ in falls:
            if role != "fig":
                continue
            c = np.array(g.centroid.coords[0])
            ext = max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]) / 2
            nrm = np.array([-FALL[1], FALL[0]])
            for k, off in enumerate((-0.55, 0.0, 0.55)):
                p0 = c - FALL * (ext + 0.45) + nrm * off
                ln = 2.4 if k == 1 else 1.6
                streak = LineString([p0, p0 - FALL * ln])
                holes.append(streak.buffer(0.2))
                out += flat(streak.intersection(reg))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.34, 45, 0.3) + hatch(reg, 0.34, -45, 0.3)

    def heaven(pane, ctx):
        """The light behind the sky: fine rays from the hole."""
        reg = pane.buffer(-0.12)
        out = []
        for a in np.linspace(0, 2 * np.pi, 160, endpoint=False):
            d = np.array([np.cos(a), np.sin(a)])
            out += flat(LineString([HOLE, HOLE + d * 40]).intersection(reg))
        return out

    def scroll(pane, ctx):
        """The rolled sky, seen end-on: fine lines winding with the sheet."""
        out = []
        reg = pane.buffer(-0.12)
        for f in (0.33, 0.66):
            t2 = np.linspace(0, turns * 2 * np.pi, 500)
            r2 = cr * (1 - 0.66 * (t2 / (turns * 2 * np.pi)) ** 0.85) - f * 0.62
            line = LineString(np.c_[cx + r2 * np.cos(a0 + t2), cy + r2 * np.sin(a0 + t2)])
            out += [l for l in flat(line.intersection(reg)) if l.length > 0.3]
        return out

    def curl_back(pane, ctx):
        """The sky's back as it curls over: fine lines running along the curl."""
        reg = pane.buffer(-0.14)
        return [l for b in band_lines for l in flat(b.intersection(reg)) if l.length > 0.3]

    def black_sun(pane, ctx):
        reg = pane.buffer(-0.06)
        return hatch(reg, 0.22, 45) + hatch(reg, 0.22, -45)

    def blood_moon(pane, ctx):
        return hatch(pane.buffer(-0.07), 0.36, 90)

    def fig(pane, ctx):
        """A ripe purple fig, a glint of light left clear on its shoulder."""
        g = min(falls, key=lambda f: f[0].distance(pane.representative_point()))
        reg = pane.buffer(-0.1)
        glint = g[2][0]
        return hatch(reg.difference(glint.buffer(0.3)), 0.4, -45)

    def star_fall(pane, ctx):
        return []

    return Subject(
        name="microbus-tardigrade-stars",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=M.details,
        eyes=M.eyes,
        halo=M.halo,
        avoid=M.avoid,
        sky_rays=0,
        scenery=scenery,
        textures={**M.textures(), "space": space, "heaven": heaven, "scroll": scroll, "curl_back": curl_back,
                  "black_sun": black_sun, "blood_moon": blood_moon, "fig": fig, "star_fall": star_fall},
    )
