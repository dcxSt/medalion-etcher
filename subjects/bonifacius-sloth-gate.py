"""Saint Bonifacius the Sloth - at the east gate of Eden (reverse of bonifacius-sloth).

When Adam and Eve were driven out and the cherub set a flaming sword at the east gate
(Genesis 3:24), Bonifacius was still making his way down the tree, and so became the last
creature to leave Eden. Some say he hasn't finished leaving yet.

A low garden wall runs across the coin with a round-arched gate in the middle; its
voussoirs alternate gold and clear glass, and the keystone rises to the hole collar.
Bonifacius (the front's sloth: same face mask, eye stripes, smile, hanging fur, hooked
claws, halo) hangs from the arch, unhurried, smiling out at us. On the left the flaming
sword stands point-up, wreathed in tongues of fire. Through the gate: Eden's grass.

Design units are mm on the medallion. The wall's ends follow the ring (RIM) and the keystone
reaches the collar clearance, which pins the builder's placement at scale ~1, offset ~0.
FIRST DRAFT (time-boxed): needs further zoom passes.
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, curve, tex_hatch, tex_rings

C0 = np.array([17.5, 17.5]); HOLE = np.array([17.5, 8.6])
RIM, COLF = 14.66, 7.72
GX, YS, RI, RE = 17.5, 24.8, 5.8, 7.8      # gate: centre x, springing, intrados / extrados radius
WT, G = 22.4, 28.6                          # wall top, ground


def P(g):
    return shapely.set_precision(g.buffer(0), 0.002)


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def blade(cl, widths, n=12):
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]]); t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]; s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def strokes(reg, d, pa, pb, length, seed, curl=0.15, jitter=0.12):
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed); out = []
    sd = np.array([-d[1], d[0]])
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pb)):
        for x in np.arange(x0 - 0.5 + (pa / 2 if j % 2 else 0), x1 + 0.5, pa):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            ln = length * rng.uniform(0.85, 1.15); b = rng.uniform(-curl, curl)
            out.append(LineString([p + d * ln * t + sd * b * t * t for t in np.linspace(0, 1, 6)]).intersection(reg))
    return out


def solid(pane, step=0.045):
    out, g = [], pane.buffer(0.03)
    while not g.is_empty:
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            out.append(LineString(p.exterior.coords))
        g = g.buffer(-step)
    return out


def build(style):
    ring_fit = Point(*C0).buffer(RIM, 256)
    collar_fit = Point(*HOLE).buffer(COLF, 256)
    arch_c = Point(GX, YS)
    # ---------------- gate and wall
    upper = box(0, 0, 35, YS)
    gate_outer = arch_c.buffer(RE, 128).intersection(upper).union(box(GX - RE, YS, GX + RE, G))
    opening = arch_c.buffer(RI, 128).intersection(upper).union(box(GX - RI, YS - 0.01, GX + RI, G + 3))
    KA = np.radians(8)
    key = Polygon([(GX + RI * np.sin(-KA), YS - RI * np.cos(KA)), (GX - 9 * np.sin(KA) * 1.15, YS - 9),
                   (GX + 9 * np.sin(KA) * 1.15, YS - 9), (GX + RI * np.sin(KA), YS - RI * np.cos(KA))])
    key = key.difference(collar_fit).difference(opening)
    gate = gate_outer.difference(opening).union(key)
    wall = box(-1, WT, 36, G).intersection(ring_fit).difference(gate_outer).difference(opening)
    joints = []
    for a in [8, 28.5, 49, 69.5]:
        for sg in (-1, 1):
            t = np.radians(sg * a); v = np.array([np.sin(t), -np.cos(t)])
            joints.append(LineString([(GX, YS) + v * (RI - 0.3), (GX, YS) + v * (RE + 0.3)]))
    joints.append(LineString([(GX - RE, YS), (GX - RI + 0.3, YS)]))
    joints.append(LineString([(GX + RI - 0.3, YS), (GX + RE, YS)]))

    # ---------------- sword (point up) and flames
    tilt = np.radians(6)
    a = np.array([np.sin(tilt), -np.cos(tilt)]); p = np.array([np.cos(tilt), np.sin(tilt)])
    Q = np.array([6.9, 20.6])
    S = lambda x, y: tuple(Q + x * p + y * a)
    blade_poly = Polygon([S(-0.85, 0.4), S(-0.75, 11.4), S(0, 13.1), S(0.75, 11.4), S(0.85, 0.4)])
    guard = blade([S(-2.0, 0.35), S(-1.0, 0.05), S(0, 0), S(1.0, 0.05), S(2.0, 0.35)], [1.0, 1.1, 1.15, 1.1, 1.0])
    grip = Polygon([S(-0.6, -0.4), S(-0.55, -3.4), S(0.55, -3.4), S(0.6, -0.4)])
    pommel = Point(*S(0, -4.1)).buffer(0.85, 48)
    hilt = unary_union([guard, grip, pommel])
    sword = unary_union([blade_poly, hilt])
    tongues = []
    for sg in (-1, 1):
        for y0, out_, h in ([(1.2, 2.7, 4.6), (5.0, 2.6, 4.4), (8.6, 1.9, 4.0)] if sg < 0 else
                            [(1.6, 2.4, 4.2), (5.6, 2.2, 4.0), (9.2, 1.5, 3.6)]):
            cl = [S(0, y0), S(sg * out_ * 0.6, y0 + h * 0.25), S(sg * out_, y0 + h * 0.6), S(sg * out_ * 0.85, y0 + h * 0.85),
                  S(sg * out_ * 1.1, y0 + h)]
            tongues.append(blade(cl, [2.2, 2.0, 1.4, 0.7, 0.12]))
    tongues.append(blade([S(0, 10.5), S(0.2, 12.5), S(0.7, 14.0), S(1.2, 15.2)], [2.4, 2.0, 0.9, 0.12]))
    flames = unary_union(tongues).difference(collar_fit.buffer(0.3)).intersection(ring_fit.buffer(-0.3))
    flame_leads = []
    for i, t in enumerate(tongues):
        above = unary_union(tongues[i + 1:]) if i + 1 < len(tongues) else Polygon()
        flame_leads.append(t.difference(above).boundary)

    # ---------------- the sloth (front's geometry, scaled 0.95, pose adapted to the arch)
    s = 0.95
    H = np.array([18.0, 24.0]); hx, hy = H; HR = 2.45 * s; HALO_R = 3.05
    rot = lambda pts, deg: [tuple(H + np.array([[np.cos(np.radians(deg)), -np.sin(np.radians(deg))],
                                               [np.sin(np.radians(deg)), np.cos(np.radians(deg))]]) @ (np.array(q) * s))
                            for q in pts]
    body_rel = [(1.8, -2.3), (4.6, -2.7), (6.8, -2.6), (8.4, -2.0), (9.5, -0.9), (9.4, 0.6), (8.4, 1.7), (6.6, 2.4), (4.2, 2.6)]
    head_rel = [(1.5, 2.1), (0, 2.5), (-1.8, 1.75), (-2.45, 0), (-1.8, -1.75), (-0.2, -2.45), (1.3, -2.2)]
    sloth = smooth(rot(body_rel, 8) + rot(head_rel, 0), n=16)
    RM = (RI + RE) / 2

    def grip_frame(deg):
        t = np.radians(deg)
        Pm = np.array([GX + RM * np.sin(t), YS - RM * np.cos(t)])
        tan = np.array([np.cos(t), np.sin(t)]); n = np.array([-np.sin(t), np.cos(t)])
        return lambda u, v: tuple(Pm + u * tan + v * n), t

    GA, GL = 16.0, 52.0
    fa, ta = grip_frame(GA); fl, tl = grip_frame(GL)
    sh = rot([(3.1, -1.0)], 8)[0]; hp = rot([(7.6, -1.3)], 8)[0]
    arm = blade([sh, ((sh[0] + fa(0, 0.6)[0]) / 2 + 0.2, (sh[1] + fa(0, 0.6)[1]) / 2), fa(0, 1.4), fa(0, 0.5)], [2.0, 1.45, 1.25, 1.15])
    leg = blade([hp, ((hp[0] + fl(0, 0.6)[0]) / 2 + 0.3, (hp[1] + fl(0, 0.6)[1]) / 2), fl(0, 1.4), fl(0, 0.5)], [2.1, 1.5, 1.3, 1.2])
    shoulder = Point(*sh).buffer(1.1, 48); hip = Point(*hp).buffer(1.15, 48)
    limb_arm, limb_leg = arm.union(shoulder), leg.union(hip)

    def knuckles(f, t):
        c = np.array(f(0, -0.5))
        e = shapely.affinity.scale(Point(0, 0).buffer(1.0, 48), 0.8, 0.58)
        e = shapely.affinity.rotate(e, np.degrees(t), origin=(0, 0))
        return shapely.affinity.translate(e, *c)

    hands = [knuckles(fa, ta), knuckles(fl, tl)]

    def claw_set(f):
        out = []
        for k in (-1, 0, 1):
            a0 = k * 0.38
            out.append(blade([f(a0, -0.85), f(a0 + 0.06 * k, -0.4), f(a0 + 0.1 * k + 0.06, 0.1),
                              f(a0 + 0.12 * k + 0.2, 0.45), f(a0 + 0.12 * k + 0.36, 0.55)], [0.4, 0.38, 0.31, 0.2, 0.1], n=10))
        return unary_union(out)

    claw_sets = [claw_set(fa), claw_set(fl)]
    head = Point(hx, hy).buffer(HR + 0.05, 64)
    face = smooth([(hx + 0.9 * s * dx, hy + 0.9 * s * dy) for dx, dy in
                   [(-1.75, -0.2), (-1.2, -1.45), (0, -1.8), (1.2, -1.45), (1.75, -0.2), (1.25, 1.35), (0, 1.75),
                    (-1.25, 1.35)]], n=12)
    sl = [(-0.4, -0.42), (-0.9, -0.72), (-1.45, -0.55), (-2.05, -0.1), (-2.8, 0.2), (-2.8, 0.8), (-1.95, 0.55),
          (-1.35, 0.25), (-0.75, 0.1)]
    stripe_l = smooth([(hx + s * x, hy + s * y) for x, y in sl], n=8).intersection(Point(hx, hy).buffer(HR, 64))
    stripe_r = smooth([(hx - s * x, hy + s * y) for x, y in sl], n=8).intersection(Point(hx, hy).buffer(HR, 64))
    stripes = stripe_l.union(stripe_r)
    animal = unary_union([sloth, arm, leg])

    parts = [P(wall), P(gate.union(unary_union(hands))), P(sword), P(flames), P(sloth), P(arm), P(leg)]
    leads = [gate_outer.exterior, key.exterior] + joints + [sword.exterior, sword.buffer(-0.15).exterior,
             blade_poly.exterior, grip.exterior, pommel.exterior] + flame_leads + [
             animal.exterior, animal.buffer(-0.15).exterior, limb_arm.exterior, limb_leg.exterior,
             head.exterior, face.exterior, stripe_l.exterior, stripe_r.exterior]
    leads = [l for g in leads for l in ([g] if g.geom_type in ("LineString", "LinearRing") else
                                        [LineString(x.coords) for x in getattr(g, "geoms", [])] if hasattr(g, "geoms")
                                        else [g.exterior])]

    def vous_index(pt):
        v = np.array([pt.x - GX, pt.y - YS]); ang = np.degrees(np.arctan2(v[0], -v[1]))
        return int((abs(ang) - 8) // 20.5)

    def role_of(pt, pane):
        if stripes.contains(pt):
            return "solid"
        if face.contains(pt):
            return "clear"
        if head.contains(pt):
            return "hood"
        if animal.buffer(0.05).contains(pt):
            return "fur"
        if blade_poly.contains(pt):
            return "blade"
        if hilt.buffer(0.05).contains(pt):
            return "gold"
        if flames.buffer(0.02).contains(pt):
            i = max(i for i, t in enumerate(tongues) if t.buffer(0.05).contains(pt)) if any(
                t.buffer(0.05).contains(pt) for t in tongues) else 0
            return "fire_a" if i % 2 == 0 else "fire_b"
        if key.buffer(0.05).contains(pt):
            return "stone_gold"
        if gate.buffer(0.05).contains(pt):
            if pt.y > YS:
                return "pier"
            return "stone_gold" if vous_index(pt) % 2 else "stone_clear"
        return "wall"

    # ---------------- scenery
    RAYS = [-200, -175, -150, -128, -108, -72, -52, -30, -10, 10, 30, 55]

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.array(fr["hole_c"]); regs = []
        for i, a0 in enumerate(RAYS[:-1]):
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]))
                                 for t in np.linspace(a0, RAYS[i + 1], 6)]
            regs.append({"poly": Polygon(pts), "role": "glow" if i % 2 else "horiz"})
        for x, y, r in [(26.4, 21.0, 2.3), (29.6, 20.2, 2.5), (32.0, 18.0, 2.2), (27.6, 17.4, 2.2), (30.6, 15.0, 2.3)]:
            regs.append({"poly": ctx.T(Point(x, y).buffer(r, 64)), "role": "green"})
        regs.append({"poly": ctx.T(box(GX - RI - 1, 26.6, GX + RI + 1, G)), "role": "grass"})
        regs.append({"poly": ctx.T(box(-1, G, 36, 40)), "role": "earth", "lead_mm": 0.45})
        # fill the hairline between the keystone and the collar lead
        gap = Point(*hc).buffer(COLF + 0.05, 256).difference(Point(*hc).buffer(7.045, 256)).intersection(
            box(GX - 2.2, 0, GX + 2.2, 40))
        regs.append({"poly": gap, "role": "blank",
                     "leads": [Point(*hc).buffer(7.38, 256).exterior, Point(*hc).buffer(7.55, 256).exterior]})
        return regs

    # ---------------- textures (mm)
    def fur(pane, ctx):
        reg = pane.buffer(-0.12)
        if reg.is_empty:
            return []
        d = np.array([0.12, 1.0]); d /= np.linalg.norm(d)
        return strokes(reg, d, 0.5, 0.85, 1.5, 7, curl=0.3)

    def hood(pane, ctx):
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        d = np.array([0.12, 1.0]); d /= np.linalg.norm(d)
        return strokes(reg, d, 0.42, 0.6, 0.75, 9, curl=0.2, jitter=0.08)

    claws_mm = lambda ctx: [ctx.T(c) for c in claw_sets]

    def with_claws(lines, pane, ctx):
        cm = claws_mm(ctx)
        free = pane.difference(unary_union([c.buffer(0.16) for c in cm]))
        out = [l.intersection(free) for l in lines]
        for c in cm:
            if pane.buffer(0.05).intersects(c.centroid.buffer(0.3)):
                out += solid(c.intersection(pane.buffer(0.2)))
        return out

    def stone_gold(pane, ctx):
        from medallion_lib import tex_dots
        return with_claws(tex_dots(pane, 0.55, 0.08), pane, ctx)

    def stone_clear(pane, ctx):
        return with_claws([], pane, ctx)

    def pier(pane, ctx):
        x0, y0, x1, y1 = pane.bounds
        return [LineString([(x, y0), (x, y1)]).intersection(pane.buffer(-0.12)) for x in np.arange(x1 - 0.25, x1 - 0.8, -0.3)]

    def wall_tex(pane, ctx):
        reg = pane.buffer(-0.1); x0, y0, x1, y1 = pane.bounds; out = []
        for j, y in enumerate(np.arange(WT + 1.2, y1, 1.2)):
            out.append(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
        for j, y in enumerate(np.arange(WT, y1, 1.2)):
            for x in np.arange(x0 - 2 + (1.1 if j % 2 else 0), x1 + 1, 2.2):
                out.append(LineString([(x, y), (x, y + 1.2)]).intersection(reg))
        return out

    def blade_tex(pane, ctx):
        c = ctx.T(LineString([S(0, 0.6), S(0, 11.2)]))
        return [c.intersection(pane.buffer(-0.1))]

    def fire_a(pane, ctx):
        return tex_hatch(pane, 0.42, 90)

    def fire_b(pane, ctx):
        from medallion_lib import tex_dots
        return tex_dots(pane, 0.55, 0.08)

    def solid_tex(pane, ctx):
        return solid(pane)

    def earth(pane, ctx):
        reg = pane.buffer(-0.15); x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(5); out = []
        for y in np.arange(y0 + 0.6, y1, 0.9):
            for x in np.arange(x0 + rng.uniform(0, 1.5), x1, 2.4):
                out.append(LineString([(x, y), (x + 0.7, y)]).intersection(reg))
        return out

    def grass(pane, ctx):
        reg = pane.buffer(-0.12); x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(11); out = []
        for j, y in enumerate(np.arange(y0 + 0.9, y1 + 1, 0.95)):
            for x in np.arange(x0 + (0.8 if j % 2 else 0), x1, 1.6):
                b = np.array([x, y]) + rng.uniform(-0.2, 0.2, 2)
                for dx, h, lean in ((-0.3, 0.5, -0.15), (0, 0.8, 0), (0.3, 0.5, 0.15)):
                    out.append(LineString([b + (dx + lean * t * t, -h * t) for t in np.linspace(0, 1, 5)]).intersection(reg))
        return out

    return Subject(
        name="bonifacius-sloth-gate",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[curve([(hx - 0.76, hy + 0.9), (hx, hy + 1.19), (hx + 0.76, hy + 0.9)], n=8)],
        eyes=[((hx, hy + 0.48), 0.32)],
        halo=(tuple(H), HALO_R),
        avoid=[],
        sky_rays=0,
        scenery=scenery,
        textures={"fur": fur, "hood": hood, "stone_gold": stone_gold, "stone_clear": stone_clear, "pier": pier,
                  "wall": wall_tex, "blade": blade_tex, "fire_a": fire_a, "fire_b": fire_b, "solid": solid_tex,
                  "earth": earth, "grass": grass},
    )
