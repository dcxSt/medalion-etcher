"""Cuthbert the Otter - the miraculous draught of fishes (reverse of cuthbert-otter).

"And when they had this done, they inclosed a great multitude of fishes: and their net brake. And they
beckoned unto their partners, which were in the other ship, that they should come and help them"
(Luke 5:6-7). On a pilgrimage east Cuthbert helped the fishermen of Galilee haul in a net so full it
began to break, and was paid in fish, which he considers the only sensible currency.

Broad day on the Sea of Galilee: the hole is the sun, its rays fanning over the hills of the far shore.
Cuthbert (the shared figure in _cuthbert_otter_common.py) stands upright on the foredeck of a fishing boat
on the right, haloed, laughing with his eyes shut, his thick tapering tail swept out behind him, hauling
on the rope paw over paw. The rope runs down to the net in the water between the boats: a bag of cords
crammed with fish, one of them bursting out through the bottom, and a fountain of three more leaping out
of its mouth. On the left the fishermen of the partners' boat haul on the other rope: only their two fists
and dark sleeves show, reaching in from beyond the rim, with the nose of their boat below.

Design units are mm on the medallion. The subject (Cuthbert, the net and its fish) is laid out here and
then enlarged about a fixed point (SC, SC_O) to the size the builder would give it, so the build lands at
about 1:1; Cuthbert alone can be sized and moved against the collar and rim with CK, CX (see C). The boat,
the fists, the ropes, the lake and the shore are scenery drawn through the same transform.
"""
import os
import sys

import numpy as np
import shapely.ops as so
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cuthbert_otter_common as oc  # noqa: E402

from medallion_lib import Subject, catmull, flat, polys  # noqa: E402

Y_H = 15.0            # the far shore (level)
Y_W = 21.2            # the surface of the water where the boat floats and the net hangs
DECK = 20.0           # the boat's foredeck, where Cuthbert stands
# Cuthbert is drawn below with his feet on a deck at 19.6 and then enlarged by CK about his feet, moved by CX
# and set down on the deck (C, below), so he can be sized against the collar and the rim in one place
CK, CX, DECK0 = 1.08, 0.35, 19.6


def C(p):
    return (25.5 + (p[0] - 25.5) * CK + CX, DECK + (p[1] - DECK0) * CK)


def Cs(pts):
    return [C(p) for p in pts]


def surface(x):
    return Y_W + 0.16 * np.sin(2 * np.pi * np.asarray(x) / 3.4)


# ---------------- Cuthbert, standing on the bow and hauling (mm) ----------------
SPINE = [(25.4, 18.5), (25.9, 16.6), (26.7, 14.6), (27.6, 12.9)]           # hips -> neck, leaning back
WIDTHS = [4.6, 4.9, 4.4, 3.3]
HEAD = dict(base=(28.75, 12.0), theta=166.0, scale=0.84, mirror=True)
# his paws grip the rope against his chest, one above the other: (centre, heading of the paw, degrees)
PAWS = [((23.1, 16.9), 205.0), ((24.15, 15.6), 208.0)]
FEET = [((24.9, DECK0 + 0.05), -1), ((27.3, DECK0 + 0.05), -1)]               # (heel, toes direction: -1 = left)
TAIL = ([(26.6, 18.3), (28.4, 18.55), (30.1, 18.0), (31.35, 16.9)], [2.6, 2.1, 1.45, 0.6])

# ---------------- the net and the catch ----------------
NET = [(8.8, 21.0), (14.5, 21.0), (19.9, 20.9), (20.4, 23.6), (19.6, 26.6), (17.2, 28.8), (13.5, 29.5),
       (10.4, 28.2), (8.6, 25.5), (8.3, 23.0)]
# fish crammed in the net, two of them bursting out through it: (centre, heading degrees, size, flip)
CATCH = [((11.7, 23.3), 192, 0.82, False), ((17.1, 23.4), -8, 0.82, False), ((12.3, 26.8), 35, 0.76, False),
         ((16.3, 26.7), 168, 0.8, True), ((15.9, 29.0), -25, 0.74, False)]
# a fountain of fish leaping out of the net's mouth
LEAP = [((11.3, 18.4), 122, 0.78, True), ((15.2, 17.3), 172, 0.76, False), ((18.9, 18.3), 58, 0.74, False)]
SC, SC_O = 0.9849, (8.38, 142.10)

# ---------------- the ropes and the fishermen's fists (scenery, mm) ----------------
ROPE_L = [(9.0, 21.0), (2.2, 12.9)]               # from the net's left end up to the partners beyond the rim
ROPE_R = [(19.7, 21.0), (24.15, 15.6)]            # from the net's right end up to Cuthbert's paws
# the fists on the left rope: (fraction along ROPE_L from the net, size, direction the forearm runs off to)
FISTS = [(0.22, 1.2, (-1.0, 0.42)), (0.5, 1.2, (-1.0, 0.02))]


def M(g):
    return affinity.scale(g, SC, SC, origin=SC_O)


def Mp(p):
    return tuple(np.asarray(SC_O) + (np.asarray(p, float) - SC_O) * SC)


def Minv(g):
    return affinity.scale(g, 1 / SC, 1 / SC, origin=SC_O)


# a fist gripping a rope, in its own frame: a = along the rope toward the hauler, c = across it (+ = the
# thumb side): the curled fingers, three creases between them, and the thumb lying along the rope.
FIST = [(0.95, 0.85), (0.3, 0.98), (-0.45, 0.95), (-0.95, 0.62), (-1.08, 0.0), (-0.98, -0.62), (-0.72, -0.9),
        (-0.45, -0.82), (-0.2, -0.95), (0.08, -0.86), (0.36, -0.96), (0.64, -0.86), (0.92, -0.8), (1.05, -0.3),
        (1.05, 0.4)]
FIST_LINES = [[(-0.45, -0.8), (-0.42, -0.12)], [(0.08, -0.84), (0.1, -0.1)], [(0.64, -0.84), (0.62, -0.12)],
              [(-0.85, 0.45), (-0.4, 0.32), (0.2, 0.4)]]


def build(style):
    # ---------------- Cuthbert ----------------
    H = oc.HeadFrame(C(HEAD["base"]), HEAD["theta"], HEAD["scale"] * CK, HEAD["mirror"])
    hd = oc.otter_head(H, eye="joy", mouth="grin", whiskers=0.8)
    body = oc.blade(Cs(SPINE), [w * CK for w in WIDTHS])
    tail = oc.blade(Cs(TAIL[0]), [w * CK for w in TAIL[1]])
    core = unary_union([body, hd["poly"], tail]).buffer(0.5, join_style="round").buffer(-0.5, join_style="round")

    def side_foot(heel, d, L=2.0 * CK, T=1.05 * CK):
        """A webbed hind foot flat on the deck, seen from the side: toes (three rounded tips) at its front."""
        x, y = heel
        pts = [(0.0, 0.0), (0.0, -T * 0.85), (0.6, -T), (1.2, -T * 0.92), (1.45, -T * 0.66), (1.62, -T * 0.72),
               (1.8, -T * 0.42), (1.95, -T * 0.4), (2.05, -0.05), (2.0, 0.0)]
        return oc.smooth([(x + d * px * L / 2.0, y + py) for px, py in pts], n=5)
    feet = [side_foot(C(h), d) for h, d in FEET]

    def mitten(c, ang, L=1.3 * CK, W=1.0 * CK):
        g = oc.smooth([(-L / 2, -W / 2), (L * 0.2, -W / 2), (L / 2, -W * 0.25), (L / 2, W * 0.25), (L * 0.2, W / 2),
                       (-L / 2, W / 2)], n=6)
        return affinity.translate(affinity.rotate(g, -ang, origin=(0, 0)), *c)
    paws = [mitten(C(c), a) for c, a in PAWS]
    otter = oc.clean(unary_union([core] + feet + paws).buffer(0.1, join_style="round")
                     .buffer(-0.1, join_style="round"))
    otter = otter.intersection(box(-5, -5, 45, DECK + 0.05))
    otter = oc.clean(max(polys(otter), key=lambda g: g.area))

    # ---------------- the net and the fish ----------------
    net = oc.smooth(NET, n=10)
    catch = [oc.fish(c, a, s, f) for c, a, s, f in CATCH]
    leap = [oc.fish(c, a, s, f) for c, a, s, f in LEAP]
    fish_u = unary_union([f["poly"] for f in catch])
    mesh = oc.net_mesh(net, fish_u, pitch=2.05, angle=40.0, phase=(0.0, 0.0))     # a phase with no stepped cords
    net_sil = oc.clean(unary_union([net] + [f["poly"] for f in catch]))

    parts = [otter, net_sil] + [f["poly"] for f in leap]

    # ---------------- leads ----------------
    leads = []
    leads += [paws[0].exterior, paws[1].exterior]
    # the rope where it crosses in front of him: two leads side by side, merging into one heavy cord
    rope_on = LineString([ROPE_R[0], C(ROPE_R[1])])
    for k in (-0.13, 0.13):
        leads += [g for g in flat(rope_on.offset_curve(k).intersection(otter.buffer(0.05))
                                  .difference(unary_union(paws).buffer(0.02)))]
    leads += [f.exterior.intersection(box(-5, -5, 45, DECK - 0.02)) for f in feet]
    leads.append(LineString(catmull(Cs([(28.75, 16.9), (28.15, 18.0), (27.75, 19.0), (27.6, 20.2)]), n=6)))  # tail root
    # the bib: his pale throat, a strip just inside the front of his neck from under the jaw down to his paws
    ring = otter.exterior
    A0, B0 = C((25.65, 12.45)), C((23.95, 15.4))
    da, db = ring.project(Point(*A0)), ring.project(Point(*B0))
    edge = so.substring(ring, min(da, db), max(da, db))
    if edge.length > ring.length / 2:
        edge = so.substring(ring, max(da, db), ring.length + min(da, db))
    inner = edge.offset_curve(0.85) if otter.contains(edge.offset_curve(0.85).interpolate(0.5, normalized=True)) \
        else edge.offset_curve(-0.85)
    ic = list(inner.coords)
    if Point(ic[0]).distance(Point(*A0)) > Point(ic[-1]).distance(Point(*A0)):
        ic = ic[::-1]
    a0 = ring.interpolate(da).coords[0]
    bib = LineString([a0] + ic + [(ic[-1][0] - 0.8, ic[-1][1] + 1.0)])
    bib = min(flat(bib.difference(paws[1].buffer(0.01)).difference(paws[0].buffer(0.01))),
              key=lambda g: Point(g.coords[0]).distance(Point(a0)))
    leads.append(bib)
    leads += mesh
    for f in catch:
        leads.append(f["poly"].exterior.intersection(net.buffer(0.02)))
        leads.append(f["gill"])
    for f in leap:
        leads.append(f["gill"])

    # ---------------- roles ----------------
    pieces = polys(otter.difference(unary_union([bib] + [p.exterior for p in paws]).buffer(0.01)))
    mid_in = np.asarray(inner.interpolate(0.4, normalized=True).coords[0])
    mid_out = np.asarray(edge.interpolate(edge.project(Point(*mid_in))).coords[0])
    bib_reg = min(pieces, key=lambda g: g.distance(Point(*((mid_in + mid_out) / 2))))

    def role_of(pt, pane):
        pt = Minv(pt)
        if bib_reg.buffer(0.02).contains(pt) and not any(p.buffer(0.03).contains(pt) for p in paws):
            return "o_bib"
        for f in catch + leap:
            if f["poly"].buffer(0.03).contains(pt):
                return "fish"
        if net.buffer(0.03).contains(pt):
            return "net"
        if any(p.buffer(0.03).contains(pt) for p in paws) or any(f.buffer(0.03).contains(pt) for f in feet):
            return "o_paw"
        if tail.buffer(0.02).contains(pt) and pt.x > C((27.0, 0))[0]:
            return "o_tail"
        return "o_fur"

    # ---------------- the boat, ropes and fists (mm) ----------------
    dd = DECK - DECK0
    hull = Polygon(catmull([(21.3, 18.9 + dd), (22.6, DECK), (27.0, DECK + 0.05), (31.5, DECK - 0.1), (36, 19.3 + dd),
                            (36, 25.0), (31.0, 25.2), (26.0, 24.8), (22.8, 23.6), (21.2, 21.0 + dd / 2),
                            (20.9, 19.8 + dd)], closed=True, n=8).tolist()).buffer(0)
    rope_l = LineString(ROPE_L).buffer(0.07, cap_style=2)       # so narrow its two leads merge: a solid cord
    # the bow of the partners' boat, nosing in from beyond the rim on the left
    hull2 = Polygon(catmull([(-3, 20.0), (3.6, 20.4), (5.3, 20.0), (5.0, 21.3), (4.0, 23.0), (-3, 24.2)],
                            closed=True, n=8).tolist()).buffer(0)
    rope_r = LineString([ROPE_R[0], C(ROPE_R[1])]).buffer(0.07, cap_style=2)
    d_l = np.subtract(ROPE_L[1], ROPE_L[0]) / np.linalg.norm(np.subtract(ROPE_L[1], ROPE_L[0]))
    n_l = np.array([d_l[1], -d_l[0]])             # the thumb side: above the rope
    fists, sleeves, cuffs, fist_lines = [], [], [], []
    for t, s, away in FISTS:
        c = np.asarray(ROPE_L[0]) + np.subtract(ROPE_L[1], ROPE_L[0]) * t

        def F(a, cc):
            return tuple(c + d_l * a * s + n_l * cc * s)
        fist = oc.smooth([F(a, cc) for a, cc in FIST], n=6)
        fists.append(fist)
        fist_lines += [LineString(catmull([F(a, cc) for a, cc in ln], n=6)) for ln in FIST_LINES]
        # the forearm, in its sleeve, runs off out of the window toward the other boat; a cuff at the wrist
        aw = np.asarray(away, float) / np.linalg.norm(away)
        nw = np.array([-aw[1], aw[0]])
        root = np.asarray(F(0.55, 0.55))
        w = 0.78 * s
        arm = Polygon([tuple(root + nw * w), tuple(root + aw * 14 + nw * w), tuple(root + aw * 14 - nw * w),
                       tuple(root - nw * w)]).buffer(0).difference(fist.buffer(0.02))
        band = Polygon([tuple(root + nw * 3 + aw * 0.0), tuple(root + nw * 3 + aw * 1.15),
                        tuple(root - nw * 3 + aw * 1.15), tuple(root - nw * 3 + aw * 0.0)])
        cuff = arm.intersection(band.union(fist.buffer(0.45))).buffer(0)
        sleeves.append(arm)
        cuffs.append(max(polys(cuff), key=lambda g: g.area))

    # ---------------- scenery (mm) ----------------
    def scenery(ctx, fr):
        if os.environ.get("CUTHBERT_DEBUG"):
            print(f"placement: k={ctx.k:.4f} off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})")
        def T(g):                     # the scenery is tied to the subject, so it is placed with it
            return ctx.T(M(g))
        big = 60
        regs = []
        # the hills of Galilee beyond the lake
        hills = Polygon(catmull([(-5, 14.2), (0.5, 13.2), (3.0, 12.7), (5.5, 13.1), (7.5, 13.9), (9.5, 13.6),
                                 (11.5, 14.2), (14.0, 14.6), (21.0, 14.6), (25.0, 14.0), (28.5, 12.9), (31.5, 13.0),
                                 (40, 13.8)], n=10).tolist()
                        + [(40, Y_H + 0.1), (-5, Y_H + 0.1)]).buffer(0)
        regs.append({"poly": T(hills), "role": "hills"})
        # the lake: far water, then the near water with its wavelets
        regs.append({"poly": T(box(-big, Y_H, big, big)), "role": "lake_far"})
        xs = np.linspace(-6, 41, 200)
        regs.append({"poly": T(Polygon([(x, surface(x)) for x in xs] + [(41, big), (-6, big)])), "role": "lake"})
        # the boat, the ropes, the fishermen's sleeves, cuffs and fists
        regs.append({"poly": T(hull), "role": "hull"})
        # the wale: a dark band along the top of the boat's side, under the sheer
        wale_bot = [(x, DECK + 0.02 * (x - 27.0) ** 2 / 9 + 1.05) for x in np.linspace(18.0, 37, 40)]
        regs.append({"poly": T(Polygon(wale_bot + [(37, 0), (18, 0)]).intersection(hull)), "role": "wale"})
        regs.append({"poly": T(hull2), "role": "hull"})
        regs.append({"poly": T(rope_l), "role": "rope"})
        regs.append({"poly": T(rope_r), "role": "rope"})
        for s_, c_ in zip(sleeves, cuffs):
            regs.append({"poly": T(s_), "role": "sleeve"})
            regs.append({"poly": T(c_), "role": "cuff"})
        for f_ in fists:
            regs.append({"poly": T(f_), "role": "hand"})
        return oc.tidy(regs, fr["avail"], hard=("rope", "hand", "sleeve", "cuff", "hull", "wale"))

    # ---------------- textures (mm) ----------------
    def MT(ctx, pts):
        return LineString(ctx.Tp([Mp(q) for q in catmull(pts, n=10)]))

    def fur(pane, ctx):
        return oc.flow_lines(pane, MT(ctx, Cs(SPINE) + [H(2.5, 0.2), H(5.0, 0.2)]), pitch=0.36, dash=(0.45, 0.3))

    def tail_tex(pane, ctx):
        return oc.flow_lines(pane, MT(ctx, Cs(TAIL[0])), pitch=0.3, dash=(0.45, 0.25))

    def lake(pane, ctx, pitch=0.42):
        """Sunlit water: little wavelets."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.25, y1, pitch)):
            x = x0 - (0.5 if j % 2 else 0.0)
            while x < x1:
                t = np.linspace(0, 1, 7)
                out += flat(LineString(np.c_[x + 0.7 * t, y - 0.09 * np.sin(np.pi * t)]).intersection(reg))
                x += 1.2
        return [l for l in out if l.length > 0.15]

    def net_tex(pane, ctx):
        """The water inside the net: level lines, a little darker than the lake."""
        return oc.hatch(pane.buffer(-0.08), 0.36, 0)

    def hull_tex(pane, ctx):
        """Planks along the boat's side."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        return [g for y in np.arange(y0 + 0.5, y1, 0.55)
                for g in flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))]

    def hand(pane, ctx):
        reg = pane.buffer(-0.1)
        return [g for ln in fist_lines for g in flat(ctx.T(M(ln)).intersection(reg)) if g.length > 0.15]

    textures = {"o_fur": fur, "o_tail": tail_tex, "o_paw": lambda p, c: [], "o_bib": lambda p, c: [],
                "fish": lambda p, c: [],
                "net": net_tex, "lake": lake, "lake_far": lambda p, c: lake(p, c, 0.36),
                "hills": lambda p, c: oc.hatch(p.buffer(-0.1), 0.4, 45),
                "hull": hull_tex, "rope": lambda p, c: oc.solid(p, 0.045),
                "wale": lambda p, c: oc.hatch(p.buffer(-0.08), 0.3, 45) + oc.hatch(p.buffer(-0.08), 0.3, -45),
                "hand": hand, "sleeve": lambda p, c: oc.hatch(p.buffer(-0.08), 0.3, 45) + oc.hatch(p.buffer(-0.08), 0.3, -45),
                "cuff": lambda p, c: []}

    eyes = hd["eyes"] + [f["eye"] for f in catch + leap]
    return Subject(
        name="cuthbert-otter-nets",
        parts=[M(p) for p in parts],
        leads=[M(l) for l in leads],
        role_of=role_of,
        details=[M(d) for d in hd["details"]],
        eyes=[(Mp(c), r * SC) for c, r in eyes],
        halo=(Mp(H(2.4, 0.75)), 2.85 * SC * CK),
        scenery=scenery,
        sky_rays=None,
        textures=textures,
    )
