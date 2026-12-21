"""Saint Bonifacius the Sloth - at the east gate of Eden (reverse of bonifacius-sloth).

When Adam and Eve were driven out and the cherub set a flaming sword "which turned every way"
at the east gate of Eden (Genesis 3:24), Bonifacius was still making his way down the tree, and
so became the last creature to leave Eden. Some say he hasn't finished leaving yet.

A low garden wall crosses the coin; in it stands Eden's east gate, a round arch of alternating
gold and clear voussoirs on two piers with gold imposts, on a stone threshold. Through the gate
shines the clear light of Eden over its grass and a daisy; outside lies bare earth. Bonifacius -
the sloth of the front coin, with the same face mask, eye stripes, smile, long hanging fur,
hooked claws and halo - hangs upside down from the arch, fore claws hooked over the voussoir
beside the keystone and hind claws over the arch's outer edge, halfway out of Eden and in no
hurry. On the left the flaming sword stands point-up in the air before the gate: blade, gold
crossguard and pommel, wrapped grip, and one fire of tall S-shaped tongues rising round the blade
(red inner tongues, gold outer ones, a gold crown of flame over the point). The Tree of Eden,
hung with apples as on the front, looks over the wall on the right.

Design units are mm on the medallion. Two things pin the builder's placement at scale ~1,
offset ~0, so the scenery (drawn through ctx.T) lines up: the threshold stone runs from ring
to ring (below), and the keystone rises to a point just under the collar's cross (above). The
arch itself stays clear of the collar, so there is no heavy bar. Y points down.

Notes:
  * The claws are painted solid over whatever pane they cross (as on the front).
  * The eye stripes are a touch bolder than the front's (+0.08 mm), so each stays one solid
    pane at this smaller scale; the halo is sized so its pearl rim's inner lead merges with
    the head outline.
  * The sky is painted as hand-placed wedges from the hole (sky_rays=0); one wedge spans the
    band between the arch and the collar, so no ray cuts it.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, curve, flat, tex_dots, tex_hatch

C0 = np.array([17.5, 17.5])
HOLE = np.array([17.5, 8.6])
COLF = 7.69                                   # the subject's limit outside the collar (builder: 7.67)
RIM = 14.69                                   # the subject's limit inside the ring (builder allows 14.71)

GX, RI, RE = 17.5, 5.8, 7.8                   # the gate: centre line, intrados / extrados radius
YS = 25.0                                     # springing line (arch centre height)
G = 30.2                                      # ground: bottom of the threshold stone
SILL = 29.0                                   # top of the threshold stone (the doorway's floor)
IMP = 26.2                                    # bottom of the imposts (they run YS..IMP)
WT = 22.0                                     # top of the garden wall
KA = 8.0                                      # keystone half-angle, degrees
VOUS_L = [8.0, 28.5, 49.0, 69.5, 90.0]        # voussoir joints, left half (degrees from the crown)
VOUS_R = [8.0, 31.0, 90.0]                    # right half: the sloth hides most of it; joints clear of his limbs


def P(g):
    return shapely.set_precision(g.buffer(0), 0.002)


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def blade(cl, widths, n=12):
    """Tapered blade along a smooth centreline; widths are interpolated along it."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]]); t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]; s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12):
    """Staggered short curved strokes (fur) over a region, all in direction d."""
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    sd = np.array([-d[1], d[0]])
    out = []
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pb)):
        for x in np.arange(x0 - 0.5 + (pa / 2 if j % 2 else 0), x1 + 0.5, pa):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            ln = length * rng.uniform(0.85, 1.15)
            b = rng.uniform(-curl, curl)
            out.append(LineString([p + d * ln * t + sd * b * t * t for t in np.linspace(0, 1, 6)]).intersection(reg))
    return out


def solid(pane, step=0.035):
    """Fill a shape solid black with nested lines (like a lead)."""
    out, g = [], pane.buffer(0.03)
    while not g.is_empty:
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            if p.geom_type == "Polygon":
                out.append(LineString(p.exterior.coords))
        g = g.buffer(-step)
    return out


def ring_pt(r, deg):
    """Point on a circle round the arch centre; deg measured from the crown, + to the right."""
    t = np.radians(deg)
    return np.array([GX + r * np.sin(t), YS - r * np.cos(t)])


def apple_shape(c, r):
    """An apple, as on the front coin: round, with a dimple where the stem goes."""
    c = np.array(c, float)
    b = Point(*c).buffer(r, 48).difference(Point(*(c + (0, -1.12 * r))).buffer(0.3 * r, 24))
    return b.buffer(0.08 * r).buffer(-0.08 * r)


def start_near(ring, others):
    """Re-start a closed ring at the vertex nearest to other leads, so its two ends lie on a lead."""
    c = list(ring.coords)[:-1]
    i = int(np.argmin([others.distance(Point(*q)) for q in c]))
    return LineString(c[i:] + c[:i + 1])


def lines_of(g):
    return [l for l in flat(g) if l.length > 0.05]


def build(style):
    rim = Point(*C0).buffer(RIM, 256)
    arch_c = Point(GX, YS)
    up = box(-5, -5, 40, YS)

    # ================================================================ the gate
    ring = arch_c.buffer(RE, 180).difference(arch_c.buffer(RI, 180)).intersection(up)
    piers = box(GX - RE, YS, GX - RI, SILL).union(box(GX + RI, YS, GX + RE, SILL))
    imposts = box(GX - RE - 0.5, YS, GX - RI, IMP).union(box(GX + RI, YS, GX + RE + 0.5, IMP))
    sill = box(0, SILL, 35, G).intersection(rim)                   # the threshold stone, ring to ring
    gate = unary_union([ring, piers, imposts, sill])
    opening = arch_c.buffer(RI, 180).intersection(up).union(box(GX - RI, YS - 0.01, GX + RI, SILL))
    # the keystone rises to a point just under the collar's cross: a point contact (no bar), and it
    # pins the builder's placement from above while the threshold pins it from below
    finial = Polygon([tuple(ring_pt(RE - 0.05, -KA)), (GX, HOLE[1] + COLF), tuple(ring_pt(RE - 0.05, KA))])
    gate = gate.union(finial)
    joints = ([LineString([ring_pt(RI - 0.2, -a), ring_pt(RE + 0.2, -a)]) for a in VOUS_L[:-1]]
              + [LineString([ring_pt(RI - 0.2, a), ring_pt(RE + 0.2, a)]) for a in VOUS_R[:-1]])
    gate_leads = joints + [
        LineString([(GX - RE - 0.6, YS), (GX - RI + 0.1, YS)]), LineString([(GX + RI - 0.1, YS), (GX + RE + 0.6, YS)]),
        LineString([(0, SILL), (35, SILL)]),
        LineString([(GX - RE - 0.6, IMP), (GX - RI + 0.1, IMP)]), LineString([(GX + RI - 0.1, IMP), (GX + RE + 0.6, IMP)]),
        LineString([(GX - RI, SILL - 0.2), (GX - RI, G + 0.3)]), LineString([(GX + RI, SILL - 0.2), (GX + RI, G + 0.3)])]

    # ================================================================ the flaming sword
    tilt = np.radians(7)
    ax = np.array([np.sin(tilt), -np.cos(tilt)])      # along the blade, toward the point
    px = np.array([np.cos(tilt), np.sin(tilt)])       # across the blade, to the right
    Q = np.array([7.0, 22.5])                          # centre of the crossguard (it covers the wall's coping)
    S = lambda x, y: tuple(Q + x * px + y * ax)
    BL = 12.3                                          # blade length
    blade_poly = Polygon([S(-0.82, 0.3), S(-0.74, BL - 1.7), S(0, BL), S(0.74, BL - 1.7), S(0.82, 0.3)])
    guard = blade([S(-1.6, -0.26), S(-0.8, 0.02), S(0, 0.1), S(0.8, 0.02), S(1.6, -0.26)],
                  [1.0, 1.0, 1.0, 1.0, 1.0]).union(Point(*S(-1.6, -0.26)).buffer(0.5, 32)).union(
        Point(*S(1.6, -0.26)).buffer(0.5, 32))
    grip = Polygon([S(-0.58, -0.3), S(-0.52, -2.45), S(0.52, -2.45), S(0.58, -0.3)])
    pommel = Point(*S(0, -3.1)).buffer(0.8, 48)
    hilt = unary_union([guard, grip, pommel])
    sword = unary_union([blade_poly, hilt])

    # the fire: a fan of tall S-shaped tongues rising from one body of flame above the guard, painted
    # back to front; each visible tongue is a pane. The outer right tongue licks up toward the collar.
    a_pin = np.radians(141)
    pin = tuple(HOLE + (COLF + 0.75) * np.array([np.cos(a_pin), np.sin(a_pin)]))
    T = [  # centreline (mm), widths, texture
        ([(6.85, 21.3), (5.4, 20.4), (4.55, 18.9), (4.45, 17.6), (3.8, 16.6)], [1.3, 2.1, 1.9, 1.1, 0.1], "fire_gold"),
        ([(7.85, 21.2), (9.2, 20.1), (10.3, 18.4), (10.4, 16.4), pin], [1.3, 2.0, 2.0, 1.1, 0.1], "fire_gold"),
        ([(8.5, 12.6), (8.45, 10.8), (9.1, 9.2), (8.85, 7.9), (9.55, 6.8)], [1.2, 1.9, 1.5, 0.8, 0.1], "fire_gold"),
        ([(6.8, 20.8), (5.6, 18.0), (5.1, 15.0), (5.7, 12.6), (5.1, 10.8)], [1.5, 2.3, 2.2, 1.2, 0.1], "fire_red"),
        ([(7.6, 20.6), (9.15, 17.8), (9.45, 15.0), (8.95, 12.9), (9.7, 11.5)], [1.5, 2.3, 2.3, 1.3, 0.1], "fire_red"),
    ]
    tongues = [blade(cl, w, n=14) for cl, w, _ in T]
    base = blade([S(0, 0.55), S(0, 3.4)], [3.1, 2.3])
    fire = unary_union(tongues + [base]).difference(sword)
    fire_vis = []                                      # visible part of each tongue
    for i, t in enumerate(tongues):
        v = t.difference(unary_union(tongues[i + 1:])) if i + 1 < len(tongues) else t
        fire_vis.append(v.difference(sword))
    rest = fire.difference(unary_union(tongues))       # the body of flame round the foot of the blade
    axis_split = Polygon([S(0, -2), S(0, 20), S(-9, 20), S(-9, -2)])
    fire_vis[0] = fire_vis[0].union(rest.intersection(axis_split))
    fire_vis[1] = fire_vis[1].union(rest.difference(axis_split))
    fire_vis = [P(v) for v in fire_vis]
    fire_tex = [t for _, _, t in T]
    fire_leads = [l for v in fire_vis for l in lines_of(v.boundary)]

    # ================================================================ the sloth (the front coin's)
    s = 0.94                                           # front units -> mm here
    H = np.array([16.6, 24.1])
    hx, hy = H
    HR = 2.45 * s
    HALO_R = 3.115                                     # its pearl rim's inner lead merges with the head outline
    head_pts = [(hx + 1.5 * s, hy + 2.1 * s), (hx, hy + HR + 0.05), (hx - 1.8 * s, hy + 1.75 * s), (hx - HR, hy),
                (hx - 1.8 * s, hy - 1.75 * s), (hx - 0.2 * s, hy - HR), (hx + 1.3 * s, hy - 2.2 * s)]
    body_pts = [(18.5, 21.95), (20.3, 21.9), (21.9, 22.3), (23.3, 23.0), (24.7, 23.55), (26.0, 24.25), (26.6, 25.3),
                (26.0, 26.4), (24.3, 27.1), (21.9, 27.35), (19.6, 27.0)]
    body = smooth(body_pts + head_pts, n=16)

    RM = (RI + RE) / 2
    GA, GL = 19.5, 50.5                                # grips on the arch (degrees from the crown)

    def frame(deg):
        t = np.radians(deg)
        m = ring_pt(RM, deg)
        tan = np.array([np.cos(t), np.sin(t)]); nin = np.array([-np.sin(t), np.cos(t)])   # inward = toward the opening
        return lambda u, v: tuple(m + u * tan + v * nin)

    fa, fl = frame(GA), frame(GL)
    shoulder_c, hip_c = (19.8, 22.6), (24.75, 24.3)
    arm = blade([(19.85, 22.8), (19.85, 21.0), (19.8, 19.7), fa(0, 0.45)], [1.95, 1.45, 1.25, 1.15])
    KL = -0.85                                         # the hind hand sits on the arch's outer edge
    leg = blade([(24.95, 24.4), (24.95, 22.4), (24.35, 21.2), fl(0, KL)], [2.1, 1.6, 1.35, 1.2])
    shoulder = Point(*shoulder_c).buffer(1.0, 48)
    hip = Point(*hip_c).buffer(1.1, 48)
    limb_arm, limb_leg = arm.union(shoulder), leg.union(hip)

    def knuckles(f, deg, v=-0.6):
        c = np.array(f(0, v))
        e = affinity.scale(Point(0, 0).buffer(1.0, 48), 0.8, 0.56)
        e = affinity.rotate(e, deg, origin=(0, 0))
        return affinity.translate(e, *c)

    hands = unary_union([knuckles(fa, GA), knuckles(fl, GL, KL)])

    def claw_set(f, dv=0.0):
        out = []
        for k in (-1, 0, 1):
            a0 = k * 0.37
            out.append(blade([f(a0, dv - 0.3), f(a0 + 0.05 * k, dv), f(a0 + 0.08 * k + 0.05, dv + 0.3),
                              f(a0 + 0.1 * k + 0.19, dv + 0.55), f(a0 + 0.1 * k + 0.35, dv + 0.62)],
                             [0.4, 0.38, 0.31, 0.2, 0.1], n=10))
        return unary_union(out)

    claws = unary_union([claw_set(fa), claw_set(fl, KL + 0.6)])
    head = Point(hx, hy).buffer(HR, 64)
    face = smooth([(hx + 0.86 * s * dx, hy + 0.86 * s * dy) for dx, dy in
                   [(-1.75, -0.2), (-1.2, -1.45), (0, -1.8), (1.2, -1.45), (1.75, -0.2), (1.25, 1.35), (0, 1.75),
                    (-1.25, 1.35)]], n=12)
    sl = [(-0.4, -0.42), (-0.9, -0.72), (-1.45, -0.55), (-2.05, -0.1), (-2.8, 0.2), (-2.8, 0.8), (-1.95, 0.55),
          (-1.35, 0.25), (-0.75, 0.1)]
    hdisc = Point(hx, hy).buffer(HR, 64)
    # the eye mask, a touch bolder than the front's so each stripe stays one solid piece at this size
    stripe_l = smooth([(hx + s * x, hy + s * y) for x, y in sl], n=8).buffer(0.08).intersection(hdisc)
    stripe_r = smooth([(hx - s * x, hy + s * y) for x, y in sl], n=8).buffer(0.08).intersection(hdisc)
    stripes = stripe_l.union(stripe_r)
    animal = unary_union([body, arm, leg, shoulder, hip])
    front = unary_union([animal, hands])               # everything of him (in front of the gate)

    # ================================================================ assemble
    parts = [P(gate), P(sword), P(fire), P(animal), P(hands)]
    occl = front.buffer(0.01)
    leads = ([l.difference(occl) for l in gate_leads]
             + [l.difference(sword.buffer(0.01)) for l in fire_leads]
             + lines_of(blade_poly.boundary) + lines_of(guard.boundary) + lines_of(grip.boundary)
             + lines_of(pommel.boundary)
             + lines_of(animal.boundary.difference(hands)) + lines_of(hands.boundary)
             + lines_of(limb_arm.boundary.difference(hands)) + lines_of(limb_leg.boundary.difference(hands))
             + [head.exterior, face.exterior, stripe_l.exterior, stripe_r.exterior])
    leads = [l for g in leads for l in lines_of(g)]
    face_ring = [head.exterior, face.exterior, stripe_l.exterior, stripe_r.exterior]
    leads = [l for l in leads if not any(l.equals(LineString(r.coords)) for r in face_ring)]
    leads += [start_near(LineString(r.coords), unary_union([LineString(q.coords) for q in face_ring if q is not r]
                                                          + [animal.boundary]))
              for r in face_ring if r is not face.exterior]
    leads += lines_of(face.exterior.difference(stripes.buffer(-0.02)))

    def vous(pt):
        ang = np.degrees(np.arctan2(pt.x - GX, -(pt.y - YS)))
        return int(np.searchsorted(VOUS_L if ang < 0 else VOUS_R, abs(ang)))   # 0 = keystone

    def role_of(pt, pane):
        if stripes.contains(pt):
            return "solid"
        if face.contains(pt):
            return "clear"
        if head.contains(pt):
            return "hood"
        if hands.buffer(0.03).contains(pt) and not animal.contains(pt):
            return "knuckle"
        if animal.buffer(0.05).contains(pt):
            return "fur"
        if blade_poly.buffer(0.03).contains(pt):
            return "blade"
        if guard.buffer(0.03).contains(pt) or pommel.buffer(0.03).contains(pt):
            return "gold_hilt"
        if grip.buffer(0.03).contains(pt):
            return "grip"
        if fire.buffer(0.05).contains(pt):
            i = next((i for i, v in enumerate(fire_vis) if v.buffer(0.05).contains(pt)), 0)
            return fire_tex[i]
        if pt.y > SILL - 0.05:
            return "threshold"
        if imposts.buffer(0.03).contains(pt):
            return "gold"
        if pt.y > YS:
            return "pier"
        return "vous_gold" if vous(pt) % 2 == 0 else "vous_clear"

    # ================================================================ scenery (mm)
    # sky wedges from the hole, placed by hand: one wedge spans the band over the arch,
    # none of the edges cut a flame tip
    RAYS = [-98, -25, 5, 35, 66, 120, 205, 262]
    lobes = [(27.05, 18.15, 1.9), (30.9, 17.95, 2.3), (28.55, 15.0, 2.3), (31.35, 14.15, 1.9)]   # bottom row first
    apples = [(26.55, 17.15), (29.85, 15.85)]
    trunk = Polygon(catmull([(27.9, 23.5), (28.35, 21.6), (28.4, 18.5), (29.55, 18.5), (29.55, 21.6), (30.1, 23.5)], n=8))

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.array(fr["hole_c"])
        regs = []
        for i, a0 in enumerate(RAYS[:-1]):
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]))
                                 for t in np.linspace(a0, RAYS[i + 1], 8)]
            regs.append({"poly": Polygon(pts), "role": "glow" if i % 2 else "horiz"})
        regs.append({"poly": ctx.T(trunk), "role": "bark"})
        for x, y, r in lobes:                                         # Eden's tree beyond the wall
            regs.append({"poly": ctx.T(Point(x, y).buffer(r, 72)), "role": "green"})
        for a in apples:                                              # with apples, as on the front coin
            regs.append({"poly": ctx.T(apple_shape(a, 0.8)), "role": "apple"})
        regs.append({"poly": ctx.T(box(-1, WT + 1.0, 36, SILL)), "role": "wall"})
        regs.append({"poly": ctx.T(box(-1, WT, 36, WT + 1.0)), "role": "coping"})
        # Eden through the gate: clear light, and grass with daisies
        regs.append({"poly": ctx.T(opening), "role": "eden"})
        regs.append({"poly": ctx.T(box(GX - RI, 26.85, GX + RI, SILL)), "role": "grass"})
        # outside the gate: bare earth
        regs.append({"poly": ctx.T(box(-1, G, 36, 40)), "role": "earth"})
        return regs

    # ================================================================ textures (mm)
    def claws_mm(ctx):
        return ctx.T(claws)

    def with_claws(lines, pane, ctx):
        """Paint the hooked claws solid over whatever pane they cross."""
        cm = claws_mm(ctx)
        if not pane.buffer(0.02).intersects(cm):
            return lines
        keep = cm.buffer(0.14)
        out = [l.difference(keep) for l in lines]
        out += solid(cm.intersection(pane.buffer(0.1)))
        return out

    down = np.array([0.1, 1.0]); down /= np.linalg.norm(down)

    def fur(pane, ctx):
        """Long shaggy strokes hanging down, as on the front."""
        reg = pane.buffer(-0.12)
        if reg.is_empty:
            return with_claws([], pane, ctx)
        return with_claws(strokes(reg, down, 0.5, 0.85, 1.4, 7, curl=0.3), pane, ctx)

    def hood(pane, ctx):
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        return strokes(reg, down, 0.42, 0.6, 0.72, 9, curl=0.2, jitter=0.08)

    def solid_tex(pane, ctx):
        return solid(pane)

    def knuckle(pane, ctx):
        return with_claws([], pane, ctx)

    def vous_gold(pane, ctx):
        return with_claws(tex_dots(pane, 0.55, 0.08), pane, ctx)

    def vous_clear(pane, ctx):
        """Clear stone with two shading lines along the intrados (the side away from the light)."""
        reg = pane.buffer(-0.12)
        c = ctx.Tp([(GX, YS)])[0]
        out = [Point(*c).buffer(ctx.k * r, 128).exterior.intersection(reg) for r in (RI + 0.45, RI + 0.8)]
        return with_claws(out, pane, ctx)

    def pier(pane, ctx):
        """Clear stone, shaded on its right edge."""
        x0, y0, x1, y1 = pane.bounds
        reg = pane.buffer(-0.12)
        return [LineString([(x, y0), (x, y1)]).intersection(reg) for x in (x1 - 0.42, x1 - 0.74)]

    def threshold(pane, ctx):
        """The worn threshold stone: a few long horizontal scratches."""
        x0, y0, x1, y1 = pane.bounds
        reg = pane.buffer(-0.14)
        rng = np.random.default_rng(int(x0 * 10) % 97)
        out = []
        x = x0 + rng.uniform(0.2, 1.2)
        while x < x1:
            ln = rng.uniform(1.4, 2.6)
            out.append(LineString([(x, (y0 + y1) / 2), (x + ln, (y0 + y1) / 2)]).intersection(reg))
            x += ln + rng.uniform(0.7, 1.4)
        return out

    def blade_tex(pane, ctx):
        """The fuller down the middle of the blade."""
        c = LineString([S(0, 0.5), S(0, BL - 2.3)])
        return [c.intersection(pane.buffer(-0.12))]

    def gold_hilt(pane, ctx):
        return tex_dots(pane, 0.5, 0.075, inset=0.12)

    def grip_tex(pane, ctx):
        return tex_hatch(pane, 0.36, -45, inset=0.05)

    def fire_red(pane, ctx):
        return tex_hatch(pane, 0.42, 90)

    def fire_gold(pane, ctx):
        return tex_dots(pane, 0.55, 0.08)

    def wall(pane, ctx):
        """Ashlar: courses of long stones, staggered joints."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        top = ctx.Tp([(0, WT + 1.0)])[0][1]
        h = 1.05
        for j, y in enumerate(np.arange(top, y1, h)):
            if j:
                out.append(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
            for x in np.arange(-1 + (1.15 if j % 2 else 0), 37, 2.3):
                out.append(LineString([(x, y + 0.12), (x, y + h - 0.12)]).intersection(reg))
        return out

    def coping(pane, ctx):
        return []

    def eden(pane, ctx):
        return []

    def grass(pane, ctx):
        """Tufts of grass and a daisy, as in the front coin's Eden."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(11)
        daisies = [np.array(ctx.Tp([d])[0]) for d in [(13.0, SILL - 0.75)]]
        free = reg.difference(unary_union([Point(*d).buffer(0.75) for d in daisies]))
        out = []
        for x in np.arange(x0 + 0.3, x1, 0.75):
            b = np.array([x, y1 - 0.12]) + rng.uniform(-0.12, 0.12, 2)
            for dx, h, lean in ((-0.18, 0.55, -0.12), (0.0, 0.9, 0.0), (0.18, 0.6, 0.12)):
                out.append(LineString([b + (dx + lean * t * t, -h * t) for t in np.linspace(0, 1, 5)]).intersection(free))
        for d in daisies:
            if not reg.buffer(0.3).contains(Point(*d)):
                continue
            for k in range(6):
                a = np.radians(k * 60 + 15)
                v = np.array([np.cos(a), np.sin(a)]); w = np.array([-v[1], v[0]])
                out.append(LineString([d + v * 0.2, d + v * 0.4 + w * 0.14, d + v * 0.6, d + v * 0.4 - w * 0.14,
                                       d + v * 0.2]))
            out.append(LineString(Point(*d).buffer(0.11, 12).exterior.coords))
        return out

    def earth(pane, ctx):
        """Bare ground outside the gate: scattered grit and a few stones."""
        reg = pane.buffer(-0.18)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(4)
        stones = [(12.0, 30.6, 0.42), (20.6, 31.3, 0.36), (24.2, 30.4, 0.3), (15.6, 31.9, 0.3)]
        stones = [(ctx.Tp([(x, y)])[0], r) for x, y, r in stones]
        out = []
        for c, r in stones:
            e = affinity.scale(Point(*c).buffer(r, 24), 1.5, 1.0)
            if reg.contains(e):
                out.append(LineString(e.exterior.coords))
        free = reg.difference(unary_union([Point(*c).buffer(r * 1.6 + 0.25) for c, r in stones]))
        for y in np.arange(y0 + 0.45, y1, 0.55):
            for x in np.arange(x0 + rng.uniform(0, 0.6), x1, 0.95):
                p = np.array([x, y]) + rng.uniform(-0.2, 0.2, 2)
                if free.contains(Point(*p)):
                    out.append(LineString(Point(*p).buffer(0.06, 8).exterior.coords))
        return out

    def bark(pane, ctx):
        """Bark: a few long vertical strokes."""
        x0, y0, x1, y1 = pane.bounds
        reg = pane.buffer(-0.14)
        return [LineString([(x, y0), (x + 0.05, y1)]).intersection(reg) for x in np.arange(x0 + 0.45, x1, 0.45)]

    def apple_tex(pane, ctx):
        x0, y0, x1, y1 = pane.bounds
        cx = (x0 + x1) / 2
        return tex_hatch(pane, 0.42, 90) + [LineString(catmull([(cx, y0 + 0.2), (cx + 0.1, y0 - 0.15),
                                                                 (cx + 0.35, y0 - 0.3)], n=6))]

    return Subject(
        name="bonifacius-sloth-gate",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[curve([(hx - 0.76, hy + 0.9), (hx, hy + 1.19), (hx + 0.76, hy + 0.9)], n=8)],
        eyes=[((hx, hy + 0.47), 0.32)],
        halo=(tuple(H), HALO_R),
        avoid=[],
        sky_rays=0,                          # the sky is painted as wedges in `scenery`
        scenery=scenery,
        textures={"fur": fur, "hood": hood, "knuckle": knuckle, "solid": solid_tex, "vous_gold": vous_gold, "vous_clear": vous_clear,
                  "pier": pier, "threshold": threshold, "blade": blade_tex, "gold_hilt": gold_hilt, "grip": grip_tex,
                  "fire_red": fire_red, "fire_gold": fire_gold, "wall": wall, "coping": coping, "eden": eden,
                  "grass": grass, "earth": earth, "apple": apple_tex,
                  "bark": bark},
    )
