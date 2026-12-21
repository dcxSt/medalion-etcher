"""Ambrose the Mole - the mustard seed (Matthew 13:31-32).

"The kingdom of heaven is like to a grain of mustard seed ... which indeed is the least of all seeds: but
when it is grown, it is the greatest among herbs, and becometh a tree, so that the birds of the air come and
lodge in the branches thereof."

Ambrose planted the seed and tended its roots for thirty years until the birds nested in its branches,
though he never saw them himself. A cut-away. Above the level ground the great mustard tree rises behind
the hole: two limbs, a crown of leaf-clumps dotted with the mustard's little four-petalled (cross-shaped)
flowers, and in each shoulder a bird sitting on its nest, facing the light. Below the ground its roots
spread like dark cames through the layers of soil - turf, topsoil, clay, gravel and stones - and the
taproot hangs down into Ambrose's burrow. There, haloed, his burrow glowing with the light of his halo, he
lifts his long pink snout to the root and reaches out one huge pink claw to tend it, quite unaware of the
birds overhead.

Layout: design units are mm on the medallion. The subject is Ambrose, his halo, his burrow, the stone at
the bottom and the two birds; everything else is scenery mapped through ctx.T. The birds' beaks just reach
the collar's clearance and the lowest stone rests on the ring, so the builder places the design at about
1:1 (the printed placement); nothing of the subject lies along the ring (the builder's 0.15 mm offset grid
would leave a hairline there), so the grass band and the soil are scenery and fill to the ring.

Generator notes (worked around here; the library is unchanged):
  * The roots are painted solid (like cames) into the soil and burrow textures, not leaded: as subject parts
    their 0.45 mm outline would leave hairline glass channels in the thicker roots.
  * The halo is drawn inside the subject (its own rim and glory textures): the frame's halo only shows where
    nothing of the subject is in front of it, and here the burrow is.
  * Ambrose's outline is doubled with two offset leads so it is as heavy as a subject outline over the burrow.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ambrose_mole_common import (HandPose, Mole, Pose, blade, catmull, flat, hatch, smooth, snap,  # noqa: E402
                                  solid, tidy)
from medallion_lib import Subject  # noqa: E402

GROUND = (17.4, 18.6)                # the grass band: top and bottom (level)
HALO_RIM = 0.8                       # the halo's pearl rim

MOLE = Pose((14.6, 25.4), angle=4.0, s=0.88)


def mirror(pts):
    return [(35.0 - x, y) for x, y in pts]


# the burrow: a long tunnel swelling into his chamber, its two passages ending in rounded dead ends
BURROW = [(6.3, 25.2), (6.8, 23.2), (8.6, 21.4), (11.6, 20.25), (15.6, 19.95), (19.8, 20.5), (23.6, 21.5),
          (26.4, 22.6), (28.4, 23.4), (29.0, 24.9), (28.3, 26.6), (26.2, 28.0), (22.2, 29.3), (17.4, 29.7),
          (12.6, 29.4), (9.2, 28.4), (7.1, 27.0)]

# the tree (left half; the right mirrors it): a limb from behind the collar under the nest and up into the
# crown, a mass of round leaf-clumps filling the shoulder above
LIMB = [(14.6, 13.9), (12.6, 14.55), (10.4, 14.65), (8.2, 14.45), (6.3, 13.4), (5.1, 11.6), (4.6, 10.0)]
LIMB_W = [1.75, 1.65, 1.55, 1.42, 1.3, 1.15, 1.0]
BIRD = (7.25, 13.25)                 # the bird on its nest, facing the hole; its beak just reaches the collar
BIRD_S = 1.0
LOBES = [((4.25, 9.45), 2.0), ((7.2, 8.75), 2.45), ((5.2, 7.0), 1.8), ((9.9, 5.9), 2.0), ((7.9, 4.6), 1.7),
         ((10.9, 3.2), 1.5)]
FLOWERS = [(4.0, 9.4), (7.4, 8.6), (9.9, 5.7), (5.0, 6.8), (7.7, 4.4)]
SKY_EDGES = [-90, -62, -38, -14, 14, 38, 62, 100, 128, 152, 166, 194, 218, 242]   # ray wedges (deg, y down)

# the roots (painted solid, like cames): (centre line, widths) in mm, fanning down from under the trunk
ROOTS = [
    ([(16.0, 18.4), (13.6, 19.3), (10.6, 19.8), (7.6, 20.6), (4.8, 21.7), (2.6, 23.0)], [1.0, 0.8, 0.65, 0.5, 0.38, 0.25]),
    ([(19.0, 18.4), (21.4, 19.3), (24.4, 19.8), (27.4, 20.6), (30.2, 21.7), (32.4, 23.0)], [1.0, 0.8, 0.65, 0.5, 0.38, 0.25]),
    # the taproot: down from the trunk and forward into the burrow, where he holds it
    ([(17.5, 18.4), (17.9, 19.7), (19.3, 20.8), (21.5, 21.7), (23.6, 22.8), (24.8, 24.3), (25.2, 26.0)],
     [1.15, 0.95, 0.8, 0.7, 0.6, 0.5, 0.36]),
    ([(16.6, 18.6), (15.4, 20.0), (13.6, 20.9), (12.2, 22.4)], [0.75, 0.6, 0.48, 0.3]),
    ([(18.6, 18.6), (19.8, 19.6), (21.4, 20.2)], [0.6, 0.5, 0.3]),
    # rootlets
    ([(10.6, 19.8), (9.8, 20.9), (9.5, 22.6)], [0.42, 0.34, 0.22]),
    ([(7.6, 20.6), (7.2, 21.8), (7.4, 23.4)], [0.38, 0.32, 0.22]),
    ([(4.8, 21.7), (4.3, 23.0), (4.5, 24.5)], [0.34, 0.3, 0.22]),
    ([(24.4, 19.8), (25.2, 20.9), (25.6, 22.9)], [0.42, 0.34, 0.22]),
    ([(27.4, 20.6), (27.8, 21.9), (27.6, 23.9)], [0.38, 0.32, 0.22]),
    ([(30.2, 21.7), (30.7, 23.0), (30.5, 24.4)], [0.34, 0.3, 0.22]),
    ([(13.6, 19.3), (12.6, 20.2)], [0.36, 0.22]),
    ([(21.4, 19.3), (22.6, 20.0)], [0.36, 0.22]),
]
# stones: the one under the burrow rests on the ring (a subject part); the rest lie in the soil (scenery)
STONE = (17.4, 31.4, 1.15, 0.66, 2.0)
SOIL_STONES = [(12.4, 30.85, 0.85, 0.5, 0.0), (22.5, 30.95, 0.95, 0.5, 1.0)]


def pebble(x, y, rx, ry, a):
    return smooth([(x + rx * np.cos(t) * (1 + 0.08 * np.sin(3 * t + a)), y + ry * np.sin(t) * (1 + 0.08 * np.cos(2 * t + a)))
                   for t in np.linspace(0, 2 * np.pi, 9)[:-1]], n=6)


def bird(c, facing=1, s=1.0):
    """A small songbird sitting on its nest, in profile, facing +x (facing=1) or -x: one piece of clear glass
    with a slim dark beak and its folded wing painted on. Returns the bird, the wing line, the eye, the nest."""
    f = facing
    P = lambda pts: [(c[0] + f * x * s, c[1] + y * s) for x, y in pts]
    body = smooth(P([(-1.5, 0.3), (-1.3, -0.55), (-0.4, -1.0), (0.55, -1.05), (0.95, -1.55), (1.55, -1.95),
                     (2.2, -1.85), (2.55, -1.5), (2.55, -1.05), (2.4, -0.55), (1.8, 0.3)]), n=8)
    beak = blade(P([(2.35, -1.38), (2.85, -1.32), (3.35, -1.24)]), [0.42, 0.3, 0.12], n=6)
    tail = blade(P([(-1.0, -0.3), (-1.95, -0.8), (-2.75, -1.1)]), [1.05, 0.85, 0.66], n=6)
    nest = Polygon(catmull(P([(-1.9, -0.05), (-1.35, 0.85), (0.0, 1.2), (1.35, 0.85), (1.9, -0.05)]), n=8)).buffer(0)
    bd = unary_union([body, tail]).buffer(0.08).buffer(-0.08).union(beak).difference(nest)
    wing = LineString(catmull(P([(-1.15, -0.45), (-0.3, -0.72), (0.65, -0.58), (1.25, -0.12)]), n=8))
    return bd, wing, P([(1.85, -1.5)])[0], nest


def build(style):
    # ================================================================== Ambrose in his burrow
    M = Mole(MOLE,
             hands=[(HandPose((6.0, 2.6), -4), True)],             # his near hand: reaching out to the taproot
             feet=[((-4.0, 3.75), (-2.4, 4.2))],
             tail=[(-6.5, 0.2), (-7.5, -0.3), (-8.2, -0.75)], head_tilt=14.0)

    burrow = smooth(BURROW, n=12)
    halo = Point(*M.halo_c).buffer(M.halo_r, 128)
    halo_in = Point(*M.halo_c).buffer(M.halo_r - HALO_RIM, 128)
    roots = unary_union([blade(cl, w, n=10) for cl, w in ROOTS])
    stones = [pebble(*STONE)]
    birds = []
    for side in (0, 1):
        f = 1 if side == 0 else -1
        c = BIRD if side == 0 else (35.0 - BIRD[0], BIRD[1])
        birds.append(bird(c, facing=f, s=BIRD_S))
    bird_u = unary_union([b[0] for b in birds])

    parts = [burrow, halo] + M.parts + stones + [b[0] for b in birds]
    leads = list(M.leads)
    leads.append(M.all.boundary)                                # Ambrose, over the burrow and the halo
    leads += flat(M.all.boundary.buffer(0.08).boundary.intersection(M.all.buffer(0.2)))
    leads.append(halo.exterior.difference(M.all.buffer(-0.01)))
    leads.append(halo_in.exterior.difference(M.all.buffer(-0.01)))

    def role_of(pt, pane):
        if M.all.buffer(0.02).contains(pt):
            return M.role(pt)
        if halo.buffer(0.02).contains(pt):
            return "nimbus" if halo_in.contains(pt) else "nimbus_rim"
        if any(s_.buffer(0.02).contains(pt) for s_ in stones):
            return "stone"
        if bird_u.buffer(0.02).contains(pt):
            return "songbird"
        return "burrow_glow"

    # ================================================================== scenery (design mm -> coin mm)
    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))

        def T(g):
            return snap(ctx.T(g))
        hc = np.asarray(fr["hole_c"])
        big = 60
        regs = []
        for i, a0 in enumerate(SKY_EDGES):
            a1 = SKY_EDGES[(i + 1) % len(SKY_EDGES)] + (360 if i + 1 == len(SKY_EDGES) else 0)
            a = np.radians(np.linspace(a0, a1, 12))
            regs.append({"poly": Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a]),
                         "role": "sky_a" if i % 2 else "sky_b"})

        # the tree: trunk, two limbs, the crown and the nests (the left half mirrored)
        trunk = smooth([(13.6, 18.6), (14.6, 17.7), (15.3, 16.9), (15.6, 15.4), (15.7, 12.0), (19.3, 12.0),
                        (19.4, 15.4), (19.7, 16.9), (20.4, 17.7), (21.4, 18.6)], n=8)
        regs.append({"poly": T(trunk), "role": "bark"})
        for side in (0, 1):
            m = (lambda q: q) if side == 0 else mirror
            regs.append({"poly": T(blade(m(LIMB), LIMB_W, n=10)), "role": "bark"})
            for c, r in sorted(LOBES, key=lambda l: -l[0][1]):         # lower clumps first: upper ones overlap them
                regs.append({"poly": T(Point(*m([c])[0]).buffer(r, 64)), "role": "crown"})
            regs.append({"poly": T(birds[side][3]), "role": "nest"})

        def layer(y, amp, ph):
            xs = np.linspace(-5, 40, 40)
            return Polygon([(x, y + amp * np.sin(x * 0.55 + ph)) for x in xs] + [(40, big), (-5, big)])
        regs.append({"poly": T(box(-5, GROUND[0], 40, big)), "role": "grass"})
        regs.append({"poly": T(box(-5, GROUND[1], 40, big)), "role": "topsoil"})
        regs.append({"poly": T(layer(22.4, 0.25, 0.4)), "role": "subsoil"})
        regs.append({"poly": T(layer(28.2, 0.3, 1.9)), "role": "deepsoil"})
        for st in SOIL_STONES:
            regs.append({"poly": T(pebble(*st)), "role": "stone"})
        return tidy(regs, fr["avail"])

    # ================================================================== textures (coin mm)
    def root_paint(pane, ctx):
        r = ctx.T(roots).intersection(pane.buffer(0.05))
        return (solid(r, grow=0.0) if not r.is_empty else []), ctx.T(roots).buffer(0.18)

    def stipple(pane, pitch, radii, seed, avoid):
        rng = np.random.default_rng(seed)
        reg = pane.buffer(-0.2).difference(avoid)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, pitch * 0.86)):
            for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
                rr = rng.choice(radii)
                q = Point(x + rng.uniform(-0.2, 0.2) * pitch, y + rng.uniform(-0.2, 0.2) * pitch)
                if reg.contains(q.buffer(rr)):
                    out.append(q.buffer(rr, 6).exterior)
        return out

    def t_topsoil(pane, ctx):
        """Topsoil: fine crumbs, and the roots running through it."""
        rp, av = root_paint(pane, ctx)
        return rp + stipple(pane, 0.5, [0.05, 0.07], 5, av)

    def t_subsoil(pane, ctx):
        """Clay: short level strokes."""
        rp, av = root_paint(pane, ctx)
        reg = pane.buffer(-0.15).difference(av)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.25, y1, 0.5)):
            x = x0 - (0.6 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 0.7, y)]).intersection(reg))
                x += 1.2
        return rp + [l for l in out if l.length > 0.2]

    def t_deepsoil(pane, ctx):
        """Gravel: bigger, looser pebbles."""
        rp, av = root_paint(pane, ctx)
        return rp + stipple(pane, 0.75, [0.1, 0.14, 0.18], 7, av)

    def t_stone(pane, ctx):
        """Stones: dark glass."""
        reg = pane.buffer(-0.1)
        return hatch(reg, 0.34, 45) + hatch(reg, 0.34, -45)

    def t_grass(pane, ctx):
        """Turf: short blades of grass standing on the band."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(3)
        out = []
        for x in np.arange(x0, x1, 0.32):
            h = rng.uniform(0.35, 0.6)
            lean = rng.uniform(-0.12, 0.12)
            out += flat(LineString([(x, y1), (x + lean, y1 - h)]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def t_burrow_glow(pane, ctx):
        """The burrow, lit by his halo: rings of light round it; the root tips hanging in, painted solid."""
        rp, av = root_paint(pane, ctx)
        c = ctx.Tp([M.halo_c])[0]
        reg = pane.buffer(-0.08).difference(av)
        out = []
        for r in np.arange(M.halo_r * ctx.k + 0.3, 20, 0.45):
            out += flat(Point(*c).buffer(r, 128).exterior.intersection(reg))
        return rp + [l for l in out if l.length > 0.15]

    def t_nimbus_rim(pane, ctx):
        c = ctx.Tp([M.halo_c])[0]
        r = (M.halo_r - HALO_RIM / 2) * ctx.k
        reg = pane.buffer(-0.12)
        out = []
        for a in np.arange(0, 360, 9.0):
            p = c + r * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            if reg.contains(Point(*p)):
                out.append(Point(*p).buffer(0.09, 10).exterior)
        return out

    def t_nimbus(pane, ctx):
        c = ctx.Tp([M.halo_c])[0]
        reg = pane.buffer(-0.08)
        out = []
        for a in np.arange(0, 360, 7.0):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([c, c + d * 12]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    wood_axes = [LineString(catmull(LIMB, n=10)), LineString(catmull(mirror(LIMB), n=10)),
                 LineString([(17.5, 19.5), (17.5, 12.0)])]

    def t_bark(pane, ctx):
        """Bark: lines running along the wood (following each limb's curve), close enough that the tree's
        limbs stand out dark against the sky."""
        reg = pane.buffer(-0.1)
        c = pane.representative_point()
        axis = min((ctx.T(a) for a in wood_axes), key=lambda a: a.distance(c))
        out = []
        for o in np.arange(-1.6, 1.61, 0.27):
            seg = axis.offset_curve(o)
            if not seg.is_empty:
                out += flat(seg.intersection(reg))
        return [l for l in out if l.length > 0.25]

    flowers = FLOWERS + mirror(FLOWERS)

    def t_crown(pane, ctx):
        """Leaves: rows of little scalloped arcs, and the mustard's four-petalled flowers (crosses) among them."""
        reg = pane.buffer(-0.12)
        fl = [ctx.Tp([f])[0] for f in flowers]
        fl = [p for p in fl if pane.buffer(-0.6).contains(Point(*p))]
        free = reg.difference(unary_union([Point(*p).buffer(0.68) for p in fl])) if fl else reg
        out = []
        x0, y0, x1, y1 = pane.bounds
        th = np.linspace(0, np.pi, 10)
        P = 0.62
        for j, y in enumerate(np.arange(y0 - P, y1 + P, P * 0.62)):
            for x in np.arange(x0 - P + (P / 2 if j % 2 else 0), x1 + P, P):
                out += flat(LineString(np.c_[x + P / 2 * np.cos(th), y + P / 2 * np.sin(th)]).intersection(free))
        for p in fl:                                                  # four pointed petals in a cross
            for k in range(4):
                a = np.radians(90 * k)
                d = np.array([np.cos(a), np.sin(a)]); n = np.array([-d[1], d[0]])
                out.append(LineString([p + d * 0.08, p + d * 0.3 + n * 0.15, p + d * 0.5, p + d * 0.3 - n * 0.15,
                                       p + d * 0.08]))
        return [l for l in out if l.length > 0.15]

    def t_nest(pane, ctx):
        """Woven twigs: a loose cross-hatch."""
        reg = pane.buffer(-0.1)
        return hatch(reg, 0.34, 20) + hatch(reg, 0.34, -20)

    def t_bird(pane, ctx):
        """Clear glass: the eye, and the folded wing painted on."""
        out = []
        for b in birds:
            p = ctx.Tp([b[2]])[0]
            if pane.buffer(-0.1).contains(Point(*p)):
                out += solid(Point(*p).buffer(0.17, 12), grow=0.0)
            out += flat(ctx.T(b[1]).intersection(pane.buffer(-0.12)))
        return out

    tex = M.textures()
    tex.update({"topsoil": t_topsoil, "subsoil": t_subsoil, "deepsoil": t_deepsoil, "stone": t_stone,
                "grass": t_grass, "burrow_glow": t_burrow_glow, "nimbus_rim": t_nimbus_rim, "nimbus": t_nimbus,
                "bark": t_bark, "crown": t_crown, "nest": t_nest, "songbird": t_bird})
    return Subject(
        name="ambrose-mole",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[M.mouth, M.nostril],
        eyes=[(M.eye, M.eye_r)],
        halo=None,
        sky_rays=0,
        scenery=scenery,
        textures=tex,
    )
