"""Saint Bonifacius the Sloth - Garden of Eden.

The only creature in Eden offered the apple who said no - not from virtue, but
because reaching for it looked like a lot of effort. The serpent spent eleven
years offering; Bonifacius took eleven years to decline.

The Tree of Knowledge rises on the left; its canopy wraps the upper field around
the hole collar like a green arch, hung with apples. Bonifacius, a three-toed
sloth, hangs upside down from a branch by his hooked claws, haloed, his face
turned to us with the sloth's dark eye-mask and gentle smile. The serpent coils
up the trunk and holds out an apple to him; his claws stay on the branch.
Below: a level river and the grass and flowers of Eden.

Design units are roughly millimetres (the builder places the design at about
1.07 mm per unit). The canopy, apples, sky rays and daisies are laid out
directly in medallion mm, because they have to fit the frame. Y points down.

Generator notes (worked around here, the library is unchanged):
  * The three claws per hand are painted solid from the branch texture: a subject
    part that thin would disappear under its own 0.45 mm outline lead.
  * The sunburst is painted as scenery wedges (sky_rays=0) so each ray can be
    placed by hand, clear of the serpent's head, the apple and the hands.
  * The trunk and branch are cut where they enter the leaves, which needs the
    builder's placement (K0, OFF0 below); `scenery` warns if it moves.
"""
import numpy as np
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, curve, tex_hatch, tex_rings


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


def strokes(reg, field_dir, pitch_a, pitch_b, length, seed, curl=0.15, jitter=0.12):
    """Staggered short curved strokes over a region; field_dir(p) -> unit direction (mm)."""
    x0, y0, x1, y1 = reg.bounds
    rng = np.random.default_rng(seed)
    out = []
    for j, y in enumerate(np.arange(y0 - length, y1 + 0.3, pitch_b)):
        for x in np.arange(x0 - 0.5 + (pitch_a / 2 if j % 2 else 0), x1 + 0.5, pitch_a):
            p = np.array([x, y]) + rng.uniform(-jitter, jitter, 2)
            d = field_dir(p)
            sd = np.array([-d[1], d[0]])
            ln = length * rng.uniform(0.85, 1.15)
            bend = rng.uniform(-curl, curl)
            out.append(LineString([p + d * ln * t + sd * bend * t * t for t in np.linspace(0, 1, 6)]).intersection(reg))
    return out


def solid(pane, step=0.045):
    """Fill a pane solid black with nested lines (like a lead)."""
    out, g = [], pane.buffer(0.03)
    while not g.is_empty:
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            out.append(LineString(p.exterior.coords))
        g = g.buffer(-step)
    return out


def apple_shape(c, r):
    """An apple: round, with a dimple where the stem goes."""
    c = np.array(c, float)
    body = Point(*c).buffer(r, 48).difference(Point(*(c + (0, -1.12 * r))).buffer(0.3 * r, 24))
    return body.buffer(0.08 * r).buffer(-0.08 * r)


K0, OFF0 = 1.0696, (-1.026, -1.524)   # where the builder places this design (mm per unit, offset in mm)


def build(style):
    # ================================================================ the tree
    # the trunk runs out of the frame at the bottom; its roots spread along the ground to the frame on the left
    trunk = smooth([(4.0, 33.0), (4.0, 28.75), (9.0, 28.75), (10.2, 28.3), (10.6, 27.4), (10.5, 25.0), (10.2, 21.5),
                    (9.8, 18.0), (9.2, 15.0), (8.3, 12.0), (6.8, 9.8), (9.0, 9.2), (10.3, 12.2), (11.5, 15.3), (12.2, 18.4), (12.6, 21.8),
                    (12.8, 25.2), (13.0, 27.8), (13.4, 29.2), (13.7, 30.6), (13.8, 33.5), (8.0, 34.0)], n=14)
    branch_cl = [(11.8, 19.6), (13.8, 18.7), (17.5, 18.0), (21.5, 17.1), (25.5, 16.0), (28.4, 14.5), (30.0, 12.8)]
    branch = blade(branch_cl, [2.2, 1.9, 1.7, 1.55, 1.4])
    bcl = LineString(catmull(branch_cl, n=20))
    trunk_cl = LineString([(11.8, 31), (11.4, 22), (10.6, 15), (8.6, 8)])

    def on_branch(x):
        xs = np.array(bcl.coords)
        i = np.searchsorted(xs[:, 0], x)
        p = xs[i - 1] + (xs[i] - xs[i - 1]) * (x - xs[i - 1, 0]) / (xs[i, 0] - xs[i - 1, 0])
        u = xs[i] - xs[i - 1]
        return p, u / np.linalg.norm(u)

    # canopy: big rounded leaf-clumps wrapping the upper field around the collar, laid out in medallion mm
    # (symmetric about the hole) and painted as scenery, bottom row first so every clump shows its rounded
    # lower edge over the one below
    # (left and right mirror each other, except that the right side hangs higher, clear of his hind foot)
    lobes_mm = [(3.0, 15.4, 2.3), (6.8, 15.9, 2.3), (10.6, 15.0, 2.3), (32.4, 15.2, 2.3),       # bottom row
                (5.2, 12.2, 2.5), (9.4, 11.8, 2.4), (30.6, 11.0, 2.5), (25.4, 11.0, 2.4),
                (7.6, 8.8, 2.9), (27.4, 8.8, 2.9), (9.8, 5.9, 2.3), (25.2, 5.9, 2.3),
                (10.8, 2.9, 2.6), (24.2, 2.9, 2.6)]                                            # horn tips
    apples_mm = [(5.4, 13.4), (8.8, 8.0), (26.2, 8.0), (28.6, 10.0)]
    # the trunk and branch disappear into the leaves: cut them by the canopy, mapped to design units
    # through the placement the builder settles on (checked in `scenery`). The cut is 0.2 mm generous, so
    # the builder's +-0.15 mm placement jitter only merges the trunk's end lead into the leaf lead.
    canopy = unary_union([Point((x - OFF0[0]) / K0, (y - OFF0[1]) / K0).buffer((r + 0.2) / K0, 72)
                          for x, y, r in lobes_mm])

    # ================================================================ the sloth
    O, u = on_branch(20.6)                            # front grip on the branch
    nrm = np.array([-u[1], u[0]])                     # points down, away from the branch

    def L(a, b):
        return tuple(O + a * u + b * nrm)

    H = np.array(L(-1.4, 6.0))                         # head centre (the face is drawn upright)
    hx, hy = H
    HR = 2.45
    HALO_R = 3.25
    body_pts = [L(0.4, 3.7), L(3.2, 3.3), L(5.4, 3.3), L(7.2, 3.7), L(8.5, 4.9), L(8.6, 6.5),
                L(7.5, 7.8), L(5.4, 8.6), L(2.8, 8.6)]
    head_pts = [(hx + 1.5, hy + 2.1), (hx, hy + HR + 0.05), (hx - 1.8, hy + 1.75), (hx - HR, hy),
                (hx - 1.8, hy - 1.75), (hx - 0.2, hy - HR), (hx + 1.3, hy - 2.2)]
    sloth = smooth(body_pts + head_pts, n=16)

    # limbs: long and splayed up to the branch like a hammock
    GRIPS = [(0.45, -1), (6.5, 1)]                   # (position along the branch, which way the hand faces)
    arm_cl = [L(1.7, 4.8), L(0.7, 2.9), L(0.4, 1.6), L(0.45, 0.6)]
    leg_cl = [L(6.8, 4.8), L(6.9, 2.9), L(6.6, 1.6), L(6.5, 0.6)]
    arm = blade(arm_cl, [2.2, 1.55, 1.3, 1.2])        # the limbs reach up behind the branch ...
    leg = blade(leg_cl, [2.3, 1.6, 1.35, 1.25])
    # ... from a rounded shoulder and hip inside the body (one lead each), so they read as limbs
    shoulder = Point(*L(1.85, 4.75)).buffer(1.2, 48)
    hip = Point(*L(6.85, 4.75)).buffer(1.25, 48)
    limb_arm, limb_leg = arm.union(shoulder), leg.union(hip)

    def knuckles(a):                                  # ... and the hand curls over its top
        c = np.array(L(a, -0.72))
        e = Point(0, 0).buffer(1.0, 48)
        e = scale(e, 0.85, 0.62)
        e = rotate(e, np.degrees(np.arctan2(u[1], u[0])), origin=(0, 0))
        return translate(e, *c)

    hands = [knuckles(a) for a, _ in GRIPS]

    # three long claws per hand, hooked down over the front of the branch: painted solid (see `bark`),
    # because a subject part this thin would vanish under its own 0.45 mm outline lead
    def claw_set(a, sgn):
        out = []
        for k in (-1, 0, 1):
            a0 = a + k * 0.4
            out.append(blade([L(a0, -1.12), L(a0 + 0.06 * k, -0.6), L(a0 + 0.1 * k + 0.06 * sgn, -0.05),
                              L(a0 + 0.12 * k + 0.2 * sgn, 0.3), L(a0 + 0.12 * k + 0.38 * sgn, 0.42)],
                             [0.42, 0.4, 0.33, 0.22, 0.1], n=10))
        return unary_union(out)

    claw_sets = [claw_set(a, sgn) for a, sgn in GRIPS]

    head = Point(hx, hy).buffer(HR + 0.05, 64)
    face = smooth([(hx + 0.9 * dx, hy + 0.9 * dy) for dx, dy in
                   [(-1.75, -0.2), (-1.2, -1.45), (0, -1.8), (1.2, -1.45), (1.75, -0.2), (1.25, 1.35), (0, 1.75),
                    (-1.25, 1.35)]], n=12)
    # the eye-stripes run from beside the nose back through the eyes to the edge of the head
    sl = [(hx - 0.4, hy - 0.42), (hx - 0.9, hy - 0.72), (hx - 1.45, hy - 0.55), (hx - 2.05, hy - 0.1),
          (hx - 2.8, hy + 0.2), (hx - 2.8, hy + 0.8), (hx - 1.95, hy + 0.55), (hx - 1.35, hy + 0.25),
          (hx - 0.75, hy + 0.1)]
    stripe_l = smooth(sl, n=8).intersection(Point(hx, hy).buffer(HR, 64))
    stripe_r = smooth([(2 * hx - x, y) for x, y in sl], n=8).intersection(Point(hx, hy).buffer(HR, 64))
    stripes = stripe_l.union(stripe_r)

    # ================================================================ the serpent
    # one coil across the front of the trunk, then a second that rises up the trunk's right side as the
    # neck; the head turns toward the sloth like a question mark, the apple in its jaws
    W_S = 1.5
    coil_cls = [[(10.0, 27.6), (11.8, 27.3), (13.5, 26.0)]]
    neck_cl = [(9.8, 25.1), (11.6, 24.7), (12.9, 23.8), (13.45, 22.6), (13.35, 21.7), (13.55, 21.05), (13.95, 20.9)]
    snake_lines = [LineString(catmull(c, n=14)) for c in coil_cls] + [LineString(catmull(neck_cl, n=14))]
    neck_band = blade(neck_cl, [W_S, W_S, W_S, 1.4, 1.3, 1.25, 1.2]).union(Point(*neck_cl[0]).buffer(W_S / 2, 24))
    snake_bands = [snake_lines[0].buffer(W_S / 2, 24), neck_band]
    # head: broad at the jaw, narrowing to a rounded snout, pointing at the sloth
    sh, ang = np.array([13.95, 21.0]), np.radians(22)
    R2 = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    hd = lambda pts: [tuple(sh + R2 @ np.array(p)) for p in pts]
    s_head = smooth(hd([(-1.2, -0.62), (-0.4, -0.82), (0.5, -0.72), (1.25, -0.42), (1.6, 0.05), (1.3, 0.45),
                        (0.3, 0.68), (-0.6, 0.72), (-1.3, 0.55)]), n=10)
    s_eye = hd([(0.3, -0.3)])[0]
    s_mouth = LineString(catmull(hd([(1.45, 0.2), (0.6, 0.3), (-0.2, 0.2)]), n=8))
    apple_c = np.array(hd([(2.2, 0.5)])[0])
    apple = apple_shape(apple_c, 0.95)
    serpent = unary_union(snake_bands + [s_head])

    # ================================================================ assemble
    # the tree as subject stops where it enters the leaves and at the frame; the same shapes are painted again
    # as scenery under the canopy, so any small placement mismatch shows bark, never a gap of sky
    tree_full = unary_union([trunk, branch])
    ring_fit = Point((17.5 - OFF0[0]) / K0, (17.5 - OFF0[1]) / K0).buffer(14.69 / K0, 256)   # roots run out of frame
    tree = tree_full.difference(canopy).intersection(ring_fit).union(unary_union(hands))
    parts = [tree, sloth, arm, leg, serpent, apple]

    leads = [trunk.exterior.difference(serpent), limb_arm.exterior, limb_leg.exterior, head.exterior,
             face.exterior, stripe_l.exterior, stripe_r.exterior, apple.exterior,
             serpent.boundary.intersection(tree_full.buffer(0.01))]          # the serpent where it lies over the tree

    animal = unary_union([sloth, arm, leg])

    def role_of(pt, pane):
        if apple.buffer(0.05).contains(pt):
            return "red"
        if serpent.buffer(0.05).contains(pt):
            return "snake"
        if stripes.contains(pt):
            return "solid"
        if face.contains(pt):
            return "clear"
        if head.contains(pt):
            return "hood"
        if animal.buffer(0.05).contains(pt):
            return "fur"
        return "bark"

    # ================================================================ scenery (design units -> mm)
    Y_RIVER, Y_GRASS = 27.7, 29.0
    # ray angles (deg, y down) around the hole, placed by hand: none in the strip of sky between the branch
    # and the right-hand leaves (22-45 deg), none on his front hand or rump, the serpent's head and apple
    # between two rays, and none in the corner under the left leaves (so none from 18 to 86 deg at all)
    RAYS = [-94, -74, -54, -34, -14, 6, 18, 86, 108, 126, 150, 166, 186, 206, 226, 246, 266]

    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.006 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.15:
            print("WARNING: placement moved - set K0, OFF0 to the values below so the leaves meet the tree")
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        big = 80
        hc = np.array(fr["hole_c"])
        regs = []
        for i, a0 in enumerate(RAYS[:-1]):           # sunburst from the hole, rays placed by hand
            a1 = RAYS[i + 1]
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                 for a in np.linspace(a0, a1, 6)]
            regs.append({"poly": Polygon(pts), "role": "glow_x" if i % 2 else "horiz_x"})
        regs += [{"poly": ctx.T(Polygon([(-big, Y_RIVER), (big, Y_RIVER), (big, big), (-big, big)])), "role": "water"}]
        grass = Polygon(catmull([(-5, Y_GRASS + 0.15), (8, Y_GRASS), (17.5, Y_GRASS + 0.12), (27, Y_GRASS - 0.05),
                                 (40, Y_GRASS + 0.15)], n=10).tolist() + [(40, big), (-5, big)])
        regs.append({"poly": ctx.T(grass.buffer(0)), "role": "grass"})
        regs.append({"poly": ctx.T(tree_full), "role": "bark"})     # the tree beyond the subject
        for x, y, r in lobes_mm:
            regs.append({"poly": Point(x, y).buffer(r, 72), "role": "green"})
        for a in apples_mm:
            regs.append({"poly": apple_shape(a, 1.0), "role": "apple"})
        return regs

    # ================================================================ painted textures (mm)
    def fur(pane, ctx):
        """Long shaggy strokes hanging down: a sloth's hair parts on the belly and falls toward the back,
        which is downward when he hangs upside down."""
        reg = pane.buffer(-0.12)
        if reg.is_empty:
            return []
        down = np.array([0.12, 1.0]); down /= np.linalg.norm(down)
        return strokes(reg, lambda p: down, 0.5, 0.85, 1.5, 7, curl=0.3)

    def hood(pane, ctx):
        """The fur framing the face: short hanging strokes, like the body's (radial ticks read as a clock)."""
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        down = np.array([0.12, 1.0]); down /= np.linalg.norm(down)
        return strokes(reg, lambda p: down, 0.42, 0.6, 0.75, 9, curl=0.2, jitter=0.08)

    def bark(pane, ctx):
        """Broken bark lines running along the trunk or the branch."""
        reg = pane.buffer(-0.1)
        if reg.is_empty:
            return []
        c = pane.representative_point()
        claws_mm = [ctx.T(cs) for cs in claw_sets]
        reg = reg.difference(unary_union([cm.buffer(0.16) for cm in claws_mm]))
        cb, ct = ctx.T(bcl), ctx.T(trunk_cl)
        line = cb if cb.distance(c) < ct.distance(c) - 0.2 else ct
        rng = np.random.default_rng(int(c.x * 100) % 997)
        out = []
        for o in np.arange(-3.0, 3.01, 0.5):
            off = line.offset_curve(o)
            if off.is_empty:
                continue
            Lo = off.length; s = rng.uniform(0, 1.2)
            while s < Lo:
                seg = rng.uniform(1.4, 3.0)
                pts = [off.interpolate(t).coords[0] for t in np.linspace(s, min(s + seg, Lo), 8)]
                out.append(LineString(pts).intersection(reg))
                s += seg + rng.uniform(0.35, 0.6)
        for cm in claws_mm:                            # the claws, painted solid over the branch
            if pane.buffer(0.05).contains(cm.centroid):
                out += solid(cm)
        return out

    def snake(pane, ctx):
        """The serpent's back: a zigzag running along the body (not over the head)."""
        reg = pane.buffer(-0.08).difference(ctx.T(s_head).buffer(0.05))
        if reg.is_empty:
            return []
        c = pane.representative_point()
        lm = min((ctx.T(l) for l in snake_lines), key=lambda l: l.distance(c))
        n_z = int(lm.length / 0.36)
        pts = []
        for i in range(n_z + 1):
            s = i * lm.length / n_z
            p = np.array(lm.interpolate(s).coords[0])
            q = np.array(lm.interpolate(min(s + 0.05, lm.length)).coords[0])
            if s + 0.05 > lm.length:
                q = p + (p - np.array(lm.interpolate(s - 0.05).coords[0]))
            t = (q - p) / np.linalg.norm(q - p); nv = np.array([-t[1], t[0]])
            pts.append(p + nv * (0.28 if i % 2 else -0.28))
        return [LineString(pts).intersection(reg)]

    def sky_clear(pane, ctx):
        return pane.difference(unary_union([ctx.T(cs).buffer(0.2) for cs in claw_sets]))

    def glow_x(pane, ctx):
        """The style's glow rings around the hole, kept clear of the claws."""
        return tex_rings(sky_clear(pane, ctx), ctx.hole_c, 0.45)

    def horiz_x(pane, ctx):
        """The style's horizontal sky lines, kept clear of the claws."""
        return tex_hatch(sky_clear(pane, ctx), 0.45, 0)

    def apple_tex(pane, ctx):
        """An apple of the tree: red glass (vertical lines) and a little stem out of the dimple."""
        x0, y0, x1, y1 = pane.bounds
        cx = (x0 + x1) / 2
        stem = LineString(catmull([(cx + 0.05, y0 + 0.25), (cx + 0.15, y0 - 0.2), (cx + 0.4, y0 - 0.4)], n=6))
        return tex_hatch(pane, 0.42, 90) + [stem]

    def solid_tex(pane, ctx):
        return solid(pane)

    def water(pane, ctx):
        """The river: gently wavy lines."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.32, y1, 0.42)):
            xs = np.arange(x0 - 1, x1 + 1, 0.05)
            out.append(LineString(np.c_[xs, y + 0.07 * np.sin(xs * 4.2 + j * 1.9)]).intersection(reg))
        return out

    def grass(pane, ctx):
        """Tufts of grass blades and a few daisies."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(11)
        out = []
        daisies = [np.array(p) for p in [(15.4, 31.0), (18.5, 31.7), (21.2, 30.7), (23.6, 30.15)]]   # mm
        free = reg.difference(unary_union([Point(*d).buffer(0.85) for d in daisies]))
        for j, y in enumerate(np.arange(y0 + 1.0, y1 + 1, 0.95)):
            for x in np.arange(x0 + (0.8 if j % 2 else 0), x1, 1.6):
                b = np.array([x, y]) + rng.uniform(-0.2, 0.2, 2)
                for dx, h, lean in ((-0.36, 0.5, -0.18), (-0.12, 0.85, -0.06), (0.12, 0.8, 0.07), (0.36, 0.5, 0.2)):
                    pts = [b + (dx + lean * t * t, -h * t) for t in np.linspace(0, 1, 5)]
                    out.append(LineString(pts).intersection(free))
        for d in daisies:
            if not reg.contains(Point(*d)):
                continue
            for k in range(6):
                a = np.radians(k * 60 + 15)
                v = np.array([np.cos(a), np.sin(a)]); w = np.array([-v[1], v[0]])
                out.append(LineString([d + v * 0.22, d + v * 0.45 + w * 0.16, d + v * 0.68, d + v * 0.45 - w * 0.16,
                                       d + v * 0.22]))
            out.append(LineString(Point(*d).buffer(0.13, 12).exterior.coords))
        return out

    return Subject(
        name="bonifacius-sloth",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[curve([(hx - 0.8, hy + 0.95), (hx, hy + 1.25), (hx + 0.8, hy + 0.95)], n=8)]
                + [curve([(ax + 0.05, ay - 0.75), (ax + 0.15, ay - 1.15), (ax + 0.4, ay - 1.35)], n=6)
                   for ax, ay in [tuple(apple_c)]] + [s_mouth],
        eyes=[((hx, hy + 0.5), 0.34), (s_eye, 0.18)],
        halo=(tuple(H), HALO_R),
        avoid=[],
        sky_rays=0,                       # the sunburst is painted in `scenery`, with rays placed by hand
        scenery=scenery,
        textures={"fur": fur, "hood": hood, "bark": bark, "snake": snake, "solid": solid_tex, "water": water,
                  "grass": grass, "glow_x": glow_x, "horiz_x": horiz_x,
                  "apple": apple_tex},
    )
