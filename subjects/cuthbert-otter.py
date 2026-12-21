"""Cuthbert the Otter - the night vigil off Lindisfarne (front of cuthbert-otter-nets).

When the monk Cuthbert went down to the sea each night to pray, two otters came after him; the larger
took up the habit himself and prayed afloat on his back every night of his life, paws folded.

Night on the North Sea. Cuthbert (the shared figure in _cuthbert_otter_common.py) floats on his back the
way otters do, like a man lying back in a bath, filling the lower right of the coin: his head and the
round of his chest lifted out of the water, haloed, eyes closed; his slim forepaws pressed together in
prayer in front of his chin; his belly sloping away under the surface to the left, where his two webbed
hind feet stick up out of the sea, soles to the sky with their toe beans showing. Rings of ripples spread
from him over the still water. The hole is the full moon: narrow moonbeams fan out from it between wide
wedges of starry night, and the long, slow swells of the sea catch its light on their crests. Low on the
horizon to the left lies Holy Island with the ruin of Lindisfarne priory: the broken gable of the west
front with its round-headed door, and the nave's round arches standing free, moonlight through them.

Design units are mm on the medallion. The otter is drawn and then enlarged about a fixed point (SC, SC_O)
to the size the builder would give it, so the build lands at about 1:1 (his shoulder touches the ring on
the right and his nose the collar); the scenery is drawn with ctx.T, so it follows him if the placement
moves a little (set CUTHBERT_DEBUG to print it).
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cuthbert_otter_common as oc  # noqa: E402

from medallion_lib import Subject, catmull, flat, polys  # noqa: E402

Y_H = 13.9            # the horizon (level)
WL = 23.6             # the water's surface where he floats: nothing of him shows below it
WL_AMP, WL_LEN, WL_PH = 0.2, 15.0, 0.6        # ... a long, low swell


def wl_y(x):
    return WL + WL_AMP * np.sin(2 * np.pi * np.asarray(x) / WL_LEN + WL_PH)


def swell(y, amp, wl=15.0, ph=0.0):
    xs = np.linspace(-6, 41, 160)
    return [(x, y + amp * np.sin(2 * np.pi * x / wl + ph)) for x in xs]


# ---------------- Cuthbert, reclining on his back in the water (mm) ----------------
SPINE = [(11.0, 28.6), (14.5, 27.3), (18.5, 25.3), (22.5, 23.6), (25.8, 22.1), (27.9, 20.4), (29.0, 18.6)]
WIDTHS = [4.8, 5.6, 6.7, 6.8, 6.4, 5.4, 4.6]
# the round of his belly breaking the surface
BELLY = [(14.6, 24.6), (15.2, 22.9), (16.6, 21.6), (18.6, 20.8), (21.0, 20.4), (23.5, 20.6), (24.5, 24.6)]
HEAD = dict(base=(29.4, 16.75), theta=158.0, scale=1.15, mirror=True)
# his forepaws (otters have short forearms) are joined in prayer in front of his chin, held against his chest
# the joined paws seen from the side: the near paw in front, the far one just behind it (base, toward, length)
PAW_NEAR = ((22.35, 20.6), (0.14, -1.0), 4.05)
PAW_FAR = ((23.1, 20.4), (0.22, -1.0), 3.9)
MITTEN = [(-0.64, 0.0), (-0.68, 0.9), (-0.62, 1.55), (-0.47, 2.0), (-0.27, 2.32), (-0.06, 2.5), (0.08, 2.48),
          (0.27, 2.32), (0.46, 2.02), (0.6, 1.6), (0.68, 0.95), (0.64, 0.0), (0.0, -0.3)]
          # (across, along): a slim paw with a pointed tip, like a hand held up in prayer
# his hind feet stick up out of the water at the far end, soles to the sky
FEET = [((7.75, 25.6), (-0.12, -1.0), 5.6, 3.0), ((10.95, 25.4), (0.12, -1.0), 5.1, 2.75)]
# the back of his head and neck, one smooth convex curve from behind the ear down to the water
# (it is roundest at the shoulder, where it meets the ring at one point only)
BACK = [(29.45, 15.1), (29.8, 16.3), (30.15, 17.9), (30.37, 19.6), (30.2, 21.1), (29.65, 22.5), (29.2, 23.6),
        (28.9, 24.4), (26.5, 24.4), (26.0, 18.0), (27.5, 14.6)]
HALO = (2.9, 0.45), 2.85                                              # (s, h) on the head, radius (head units)
SC, SC_O = 1.1202, (24.14, 18.24)


def M(g):
    return affinity.scale(g, SC, SC, origin=SC_O)


def Mp(p):
    return tuple(np.asarray(SC_O) + (np.asarray(p, float) - SC_O) * SC)


def Minv(g):
    return affinity.scale(g, 1 / SC, 1 / SC, origin=SC_O)


def build(style):
    H = oc.HeadFrame(HEAD["base"], HEAD["theta"], HEAD["scale"], HEAD["mirror"])
    hd = oc.otter_head(H, eye="closed", mouth="smile", whiskers=0.62)
    xs = np.linspace(-5, 40, 200)
    above = Polygon([(x, wl_y(x)) for x in xs] + [(40, -5), (-5, -5)]).buffer(0)

    body = oc.blade(SPINE, WIDTHS)
    back = oc.smooth(BACK, n=10)
    belly = oc.smooth(BELLY, n=10)
    core = unary_union([body, hd["poly"], back, belly]).buffer(0.7, join_style="round").buffer(-0.7, join_style="round")
    core = oc.clean(core.intersection(above))
    core = max(polys(core), key=lambda g: g.area)
    def mitten(base, toward, length):
        d = np.asarray(toward, float) / np.linalg.norm(toward)
        nv = np.array([-d[1], d[0]])
        return oc.smooth([tuple(np.asarray(base) + d * a * length / 2.48 + nv * x) for x, a in MITTEN], n=8)
    pn = mitten(*PAW_NEAR)
    pf = mitten(*PAW_FAR).difference(pn.buffer(0.01))
    pf = max(polys(pf), key=lambda g: g.area)
    forelimbs = unary_union([pn, pf]).buffer(0.12, join_style="round").buffer(-0.12, join_style="round")
    forelimbs = oc.clean(Polygon(max(polys(forelimbs), key=lambda g: g.area).exterior))
    feet, pads = [], []
    for heel, d, ln, wd in FEET:
        f, pd = oc.webbed_foot(heel, d, ln, wd)
        feet.append(oc.clean(f.intersection(above)))
        pads += pd

    # ---------------- leads ----------------
    leads = []
    # the bib: his pale chin, throat and chest, from under the jaw down to the top of the chest
    bib = LineString(catmull([(24.2, 16.75), (25.4, 16.75), (26.3, 17.45), (26.4, 18.65), (25.8, 19.75),
                              (24.6, 20.45), (23.0, 20.6), (22.4, 20.4)], n=8))
    # the back of his head: from the nape, behind the ear, down to the bib at the throat
    face = LineString(catmull([(31.1, 15.3), (29.7, 15.75), (28.2, 16.35), (27.0, 17.25), (26.2, 17.95)], n=8))
    face = min(flat(face.difference(bib.buffer(0.001))), key=lambda g: Point(g.coords[0]).distance(Point(31.1, 15.3)))
    leads.append(face)
    # the forearm and paws in front of the chest (the arm rises out of the pale stripe); the near paw in
    # front of the far one
    leads.append(forelimbs.exterior.intersection(core.buffer(0.02)))
    bib = min(flat(bib.difference(forelimbs)), key=lambda g: Point(g.coords[0]).distance(Point(24.7, 16.75)))
    leads.append(bib)
    # his ribs: the curve of the chest from under the forearm down to the water, splitting chest from belly
    ribs = LineString(catmull([(22.5, 20.4), (23.6, 21.3), (24.9, 22.2), (25.6, 23.9)], n=8)).difference(forelimbs)
    leads.append(ribs)
    leads.append(pn.exterior.intersection(pf.buffer(0.12)))
    sil = oc.clean(unary_union([core, forelimbs] + feet))

    # ---------------- roles ----------------
    # regions of the body, cut out by the bib and face leads and labelled by a point known to lie in each
    pieces = polys(core.difference(unary_union([bib, face, forelimbs.exterior]).buffer(0.01)))

    def piece_at(x, y):
        return min(pieces, key=lambda g: g.distance(Point(x, y)))
    bib_reg = piece_at(25.75, 18.9)
    head_reg = piece_at(*H(2.5, 1.2))

    def role_of(pt, pane):
        pt = Minv(pt)
        if forelimbs.buffer(0.02).contains(pt):
            return "o_paw"
        for f in feet:
            if f.buffer(0.03).contains(pt):
                return "o_sole"
        if head_reg.buffer(0.03).contains(pt):
            return "o_head"
        if bib_reg.buffer(0.03).contains(pt):
            return "o_bib"
        return "o_fur"

    # ---------------- the priory (mm) ----------------
    # the west front: a broken gable with a round-headed door; then the nave: two round arches on slender
    # piers, standing free against the sky, the last pier broken off high
    PB = 12.75
    west = Polygon([(2.3, PB + 0.3), (2.3, 9.9), (3.5, 8.5), (4.25, 9.3), (4.8, 9.0), (5.4, 9.7), (5.4, PB + 0.3)])
    door = Polygon([(3.25, PB - 0.05), (3.25, 11.4)] + [(3.9 - 0.65 * np.cos(t), 11.4 - 0.65 * np.sin(t))
                                                        for t in np.linspace(0, np.pi, 16)] + [(4.55, PB - 0.05)])

    def arcade(x0, span, pier, y_spring, y_top):
        """Round arches on piers: x0 = left edge of the first pier."""
        shapes = []
        for i in range(len(span)):
            xa = x0 + sum(span[:i]) + i * pier
            xb = xa + pier + span[i]
            r_in = span[i] / 2
            cx = xa + pier + r_in
            th = np.linspace(np.pi, 0, 30)
            arch = Polygon([(xa, y_spring), (xa, y_top)] + [(xb + pier, y_top), (xb + pier, y_spring)]
                           + [(cx + r_in * np.cos(t), y_spring - r_in * np.sin(t)) for t in th[::-1]]).buffer(0)
            shapes.append(arch)
            shapes.append(box(xa, y_spring - 0.01, xa + pier, PB + 0.3))
            shapes.append(box(xb, y_spring - 0.01, xb + pier, PB + 0.3))
        return unary_union(shapes)
    nave = arcade(5.3, [1.75, 1.75], 0.95, 11.3, 9.55)
    broken = Polygon([(5.2, 9.0), (5.2, 9.75), (6.0, 9.75), (6.6, 9.25), (7.3, 9.6), (7.95, 9.95), (8.6, 9.55),
                      (9.3, 9.75), (10.1, 9.4), (10.1, 9.0)])
    nave = nave.difference(broken)
    stub = Polygon([(10.05, 9.6), (10.05, 8.3), (10.55, 7.9), (11.0, 8.6), (11.0, 9.6)])
    priory = oc.clean(unary_union([west, nave, stub]))
    openings = [door]
    through = [box(6.0, 9.0, 8.0, PB + 0.1), box(8.6, 9.0, 10.6, PB + 0.1)]      # moonlight through the arches

    # ---------------- scenery (mm) ----------------
    def scenery(ctx, fr):
        if os.environ.get("CUTHBERT_DEBUG"):
            print(f"placement: k={ctx.k:.4f} off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})")
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []
        # the sky: narrow moonbeams fanning from the moon (the hole) between wider wedges of starry night
        a, i = -84.0, 0
        while a < 270:
            w = 7.5 if i % 2 == 0 else 19.0
            regs.append({"poly": oc.wedge(hc, a, a + w), "role": "beam" if i % 2 == 0 else "night"})
            a += w
            i += 1
        big = 60
        # the sea: long, slow swells, each with a moonlit crest and a dark trough
        regs.append({"poly": T(box(-big, Y_H, big, big)), "role": "sea_far"})
        for j, (y, amp, crest) in enumerate([(16.1, 0.14, 0.8), (18.45, 0.2, 0.95)]):
            top = swell(y, amp, ph=2.1 * j)
            regs.append({"poly": T(Polygon(top + [(41, big), (-6, big)])), "role": "trough"})
            regs.append({"poly": T(Polygon(top + [(x, yy + crest) for x, yy in top[::-1]])), "role": "crest"})
        # the water round him, where his ripples spread; then two nearer swells
        regs.append({"poly": T(M(Polygon([(x, wl_y(x)) for x in xs] + [(40, big), (-5, big)]))), "role": "ripples"})
        for j, (y, amp, crest) in enumerate([(28.3, 0.42, 1.35)]):
            top = swell(y, amp, ph=1.3 + 2.4 * j)
            regs.append({"poly": T(Polygon(top + [(41, big), (-6, big)])), "role": "trough"})
            regs.append({"poly": T(Polygon(top + [(x, yy + crest) for x, yy in top[::-1]])), "role": "crest"})
        # behind his back, one piece of dark water down to the ring (no swell leads in the narrow gap there)
        xr = np.linspace(29.6, 40, 30)
        regs.append({"poly": T(M(Polygon([(29.6, Y_H + 0.1), (40, Y_H + 0.1)] + [(x, wl_y(x)) for x in xr[::-1]]))),
                     "role": "trough"})
        # Holy Island, low on the horizon to the left, and the priory on it
        isle = Polygon(catmull([(-4, Y_H + 0.35), (1.5, 12.85), (5.0, 12.4), (9.5, 12.5), (12.6, 12.9),
                                (15.6, Y_H + 0.35)], n=10).tolist()).buffer(0)
        regs.append({"poly": T(isle), "role": "isle"})
        for t in through:
            regs.append({"poly": T(t), "role": "beam"})
        regs.append({"poly": T(priory), "role": "stone"})
        for o in openings:
            regs.append({"poly": T(o), "role": "opening"})
        return oc.tidy(regs, fr["avail"], hard=("stone", "opening"))

    # ---------------- textures (mm) ----------------
    def MT(ctx, pts):
        return LineString(ctx.Tp([Mp(q) for q in catmull(pts, n=10)]))

    body_guide = SPINE[:-1]
    head_guide = [H(0.3, 0.3), H(2.5, 0.3), H(5.0, 0.3)]

    def fur(pane, ctx):
        """Glossy body fur: strokes along his spine, with a gleam of wet fur along the top of his belly."""
        return oc.flow_lines(pane, MT(ctx, body_guide), pitch=0.42, dash=(0.5, 0.34), gap=(2.15, 2.8))

    def head_tex(pane, ctx):
        """Glossy head: strokes along the head, a gleam over the crown."""
        return oc.flow_lines(pane, MT(ctx, head_guide), pitch=0.4, dash=(0.45, 0.32), gap=(-1.5, -0.9))

    claw_lines = [LineString([(22.45, 17.35), (22.55, 18.4)]), LineString([(23.55, 17.25), (23.66, 18.1)])]

    def paw(pane, ctx):
        return oc.toe_lines(pane, ctx, [M(l) for l in claw_lines])

    def star_shape(c, r, k=4, inner=0.38, rot=-90.0):
        pts = []
        for i in range(2 * k):
            a = np.radians(rot + i * 180.0 / k)
            rr = r if i % 2 == 0 else r * inner
            pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
        return Polygon(pts)

    rng = np.random.default_rng(11)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.5)):
        for gx in np.arange(0.3 + (0.25 if j % 2 else 0), 35, 0.5):
            p = np.array([gx, gy]) + rng.uniform(-0.17, 0.17, 2)
            r = rng.choice([0.0, 0.4, 0.52, 0.66], p=[0.25, 0.3, 0.27, 0.18])
            star_field.append((p, r))
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    placed = []

    def night(pane, ctx):
        """Dark glass (cross-hatch) with small clear stars."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.45).is_empty:
            return oc.hatch(reg, 0.32, 45) + oc.hatch(reg, 0.32, -45)
        inner = pane.buffer(-0.24)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p, r in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            rr = r if r > 0 else 0.26
            if not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < 0.95 for q in placed):
                continue
            placed.append(p)
            if r > 0:
                s = star_shape(p, r)
                out.append(s.exterior)
                holes.append(s.buffer(0.15, join_style="mitre"))
            else:
                out.append(Point(*p).buffer(0.1, 10).exterior)
                holes.append(Point(*p).buffer(0.26, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + oc.hatch(reg, 0.34, 45) + oc.hatch(reg, 0.34, -45)

    def beam(pane, ctx):
        """Moonbeams: fine streaks radiating from the moon."""
        reg = pane.buffer(-0.12)
        c = np.array(ctx.hole_c)
        out = []
        for a in np.radians(np.arange(0, 360, 1.6)):
            out += flat(LineString([c, c + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        return [l for l in out if l.length > 0.2]

    def sea(pane, ctx, pitch=0.26, dash=3.0, gap=0.25):
        """Dark water: close level dashes."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.2, y1, pitch)):
            x = x0 - (1.2 if j % 2 else 0.2)
            while x < x1:
                out += flat(LineString([(x, y), (x + dash, y)]).intersection(reg))
                x += dash + gap
        return [l for l in out if l.length > 0.15]

    def crest(pane, ctx):
        """A moonlit crest: bright glass with a few short glints along it."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        y = (y0 + y1) / 2
        x = x0 + 0.4
        while x < x1:
            ln = 0.4 + 0.5 * oc.hash01(x * 3.1)
            out += flat(LineString([(x, y), (x + ln, y)]).intersection(reg))
            x += ln + 1.3 + 1.0 * oc.hash01(x * 1.7)
        return [l for l in out if l.length > 0.15]

    RIP_C = (20.0, WL + 0.2)

    def ripples(pane, ctx):
        """The water round him: rings of ripples spreading from where he floats, flattened by the view."""
        reg = pane.buffer(-0.12)
        c = ctx.Tp([Mp(RIP_C)])[0]
        th = np.linspace(0, 2 * np.pi, 361)
        out = []
        for a in np.arange(2.0, 30, 0.62):
            out += flat(LineString(np.c_[c[0] + a * np.cos(th), c[1] + a / 4.6 * np.sin(th)]).intersection(reg))
        return [l for l in out if l.length > 0.2]

    def isle(pane, ctx):
        reg = pane.buffer(-0.08)
        return oc.hatch(reg, 0.3, 45) + oc.hatch(reg, 0.3, -45)

    def stone(pane, ctx):
        """Moonlit stone, coursed."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.5, y1, 0.55)):
            out += flat(LineString([(x0 - 1, yy), (x1 + 1, yy)]).intersection(reg))
            for xx in np.arange(x0 - 1 + (0.55 if j % 2 else 0), x1 + 1, 1.1):
                out += flat(LineString([(xx, yy), (xx, yy + 0.55)]).intersection(reg))
        return [l for l in out if l.length > 0.12]

    def opening(pane, ctx):
        reg = pane.buffer(-0.06)
        return oc.hatch(reg, 0.26, 45) + oc.hatch(reg, 0.26, -45)

    textures = {"o_fur": fur, "o_head": head_tex, "o_paw": paw,
                "o_sole": lambda p, c: [], "o_bib": lambda p, c: [],
                "night": night, "beam": beam, "sea_far": lambda p, c: sea(p, c, 0.28, 3.0, 0.28),
                "trough": sea, "crest": crest, "ripples": ripples, "isle": isle, "stone": stone,
                "opening": opening}

    return Subject(
        name="cuthbert-otter",
        parts=[M(sil)],
        leads=[M(l) for l in leads],
        role_of=role_of,
        details=[M(d) for d in hd["details"]],
        eyes=[(Mp(c), r * SC) for c, r in hd["eyes"] + pads],
        halo=(Mp(H(*HALO[0])), HALO[1] * SC * HEAD["scale"]),
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
