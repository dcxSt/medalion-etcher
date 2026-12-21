"""Prudence the Pig - with Saint Anthony in the desert. Reverse of prudence-pig.

Having lost her entire family in one afternoon, Prudence took up the religious life and joined Saint Anthony
the Abbot in the Egyptian desert, wearing a bell so that he could always find her; the bell and the pig
have appeared beside him in every picture since.

Night in the desert. Prudence (the shared figure, _prudence_pig_common.py, here facing right) lies at her
ease on a plaited palm-leaf mat in front of the hermit's door, head up, the same calm half-closed eye and
small smile, a leather collar round her neck with a little bell hanging at her throat. Behind her on the
left stands the hermit's cell, mud-brick walls under a little dome, its round-headed doorway lit from
inside (the hermit himself is only implied, at home); Anthony's T-shaped tau staff leans against it. Before
her snout a small fire of crossed sticks burns, red and gold, and a date palm rises behind it on the right.
The desert runs back to a level horizon and a low line of faceted hills. The hole is the full moon: its glow
rings the collar, and the sky beyond is dark glass full of small clear stars.

Design units are mm on the medallion: the cell, the staff and the palm are part of the figure, and they meet
the ring and the collar so the builder lands at ~1:1 (FOLD folds in any small remainder of its fit). Y points
down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _prudence_pig_common import (EYE_R, blade, catmull, clean, flat, hatch, lighten, pig,  # noqa: E402
                                  pig_eye, pig_textures, place, seal_field, seal_slivers, tidy)

from medallion_lib import Subject  # noqa: E402


def curl(root, entry, centre, r, start_deg, sweep_deg, n=28):
    """A curly tail's centreline: from root to entry, then round a circle (y down, + sweep = clockwise)."""
    th = np.radians(start_deg + np.linspace(0, sweep_deg, n))
    return [root, entry] + [(centre[0] + r * np.cos(t), centre[1] + r * np.sin(t)) for t in th]


POSE = dict(
    tilt=12.0, lean=0.0, drop=1.9,           # lying down, her head up
    legs={},                                 # (her legs are tucked under her)
    tail=curl((1.0, -7.9), (0.35, -8.65), (0.15, -9.5), 0.82, 80, 255),
    shoulder_line=[(8.2, -10.4), (8.0, -8.2), (8.2, -5.6), (8.9, -3.5), (9.5, -2.0)],
    ham_line=[(3.0, -10.2), (3.55, -7.8), (3.95, -5.3), (3.75, -3.3), (3.3, -1.6)],
    collar=(0.95, (11.75, -1.55), 1.25),
)
PK = 1.15                      # she is drawn a little larger here: lying down, she has the room
OX, G = 5.55, 28.95            # her own frame's origin lands at (OX, G): the mat under her
HY = 22.0                      # the desert horizon
# the hermit's cell, behind her on the left: mud-brick walls (x0, x1, top, base), a little dome on them (radius),
# a round-headed doorway (x0, x1, top of its arch)
CELL = (7.81, 12.90, 16.09, 22.46)
DOME_R = 1.90
DOOR = (9.33, 11.23, 17.61)
# the tau staff leaning on the cell from the right: foot, head (the crossbar sits square across the head)
STAFF = ((13.99, 21.13), (12.54, 16.63))
STAFF_W, TAU_W, TAU_H = 0.95, 2.4, 0.95
# the date palm behind the fire on the right: crown, foot of the trunk; fronds (angle, length, droop)
CROWN, FOOT = (27.25, 12.91), (29.86, 20.08)
FRONDS = [(-172, 3.2, 2.4), (-133, 2.9, 1.3), (-92, 2.3, 0.15), (-49, 2.9, 1.3), (-8, 3.2, 2.4)]
# the small fire before her snout: its heart (x, base y), and its size
FIRE = (27.75, 26.05)
FIRE_K = 0.95
# the plaited mat she lies on (Anthony wove them): its front edge (y), the ends of that edge, how far its sides
# lean in toward the back
MAT = (30.35, 10.0, 25.4, 1.5)
MOON_GLOW = 0.85               # how far the moon's glow reaches out beyond the collar
# mm = k * design + d: the builder's own fit, folded in (see the docstring)
FOLD = (1.0732, -1.020, -1.347)


def frond(base, ang, L, w, droop):
    """A palm frond: a tapered blade arching down from the crown."""
    a = np.radians(ang)
    d = np.array([np.cos(a), np.sin(a)])
    t = np.linspace(0, 1, 30)
    c = np.asarray(base, float)[None, :] + np.outer(t * L, d) + np.outer(droop * t ** 2, [0.0, 1.0])
    seg = np.diff(c, axis=0)
    tg = np.vstack([seg, seg[-1:]])
    tg /= np.linalg.norm(tg, axis=1)[:, None]
    nn = np.c_[-tg[:, 1], tg[:, 0]]
    wd = (0.5 + (w - 0.5) * np.sin(np.pi * t ** 0.8)) / 2
    wd[-1] = 0.1
    return Polygon(np.vstack([c + nn * wd[:, None], (c - nn * wd[:, None])[::-1]])).buffer(0)


def palm_shapes():
    """A date palm: a slender trunk leaning a little, a round crown, and five fronds drooping from it, each its
    own piece of glass. Returns (trunk, crown, fronds as seen, ribs)."""
    cx, cy = CROWN
    fx, fy = FOOT
    trunk = Polygon(np.vstack([catmull([(fx - 0.55, fy), (fx - 0.55, (fy + cy) / 2 + 1.5), (cx - 0.3, cy + 2.5), (cx - 0.4, cy)], n=8),
                               catmull([(cx + 0.4, cy), (cx + 0.75, cy + 2.5), (fx + 0.55, (fy + cy) / 2 + 1.5), (fx + 0.55, fy)], n=8)])).buffer(0)
    hub = Point(cx, cy).buffer(0.62, 32)
    fronds = [frond(CROWN, a, L, 1.25, dr) for a, L, dr in FRONDS]
    seen = []
    for i, f in enumerate(fronds):                        # each frond as seen: under the hub and the ones after it
        v = f.difference(hub)
        for g in fronds[i + 1:]:
            v = v.difference(g)
        seen.append(clean(v))
    ribs = []
    for a, L, dr in FRONDS:
        aa = np.radians(a)
        t = np.linspace(0.0, 1.0, 16)
        ribs.append(LineString(np.c_[cx + t * L * np.cos(aa), cy + t * L * np.sin(aa) + dr * t ** 2]))
    return clean(trunk.difference(unary_union(fronds + [hub]))), hub, seen, ribs


def cell_shapes():
    """The hermit's cell: mud-brick walls, a little dome on them, a round-headed doorway. Returns (walls, dome,
    door)."""
    x0, x1, top, base = CELL
    walls = box(x0, top, x1, base)
    cx = (x0 + x1) / 2
    dome = Point(cx, top).buffer(DOME_R, 64).intersection(box(0, 0, 40, top)).buffer(0)
    d0, d1, dtop = DOOR
    r = (d1 - d0) / 2
    door = unary_union([box(d0, dtop + r, d1, base + 1), Point((d0 + d1) / 2, dtop + r).buffer(r, 32)])
    return walls, dome, door.intersection(walls).buffer(0)


def staff_shapes():
    """St Anthony's tau staff: a pole with a crossbar square across its head (a T)."""
    (fx, fy), (hx, hy) = STAFF
    d = np.array([hx - fx, hy - fy])
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    f, h = np.array([fx, fy]), np.array([hx, hy])
    pole = Polygon([tuple(f + n * STAFF_W / 2), tuple(h + n * STAFF_W / 2), tuple(h - n * STAFF_W / 2),
                    tuple(f - n * STAFF_W / 2)])
    bar = Polygon([tuple(h + n * TAU_W / 2), tuple(h + n * TAU_W / 2 + d * TAU_H), tuple(h - n * TAU_W / 2 + d * TAU_H),
                   tuple(h - n * TAU_W / 2)])
    return unary_union([pole, bar]).buffer(0)


def fire_shapes():
    """A small fire: two short crossed sticks, one bold red flame of three tongues leaning a little away from her
    snout, and a gold flame inside it. Returns (sticks as seen, red as seen, gold)."""
    x, y = FIRE
    K = FIRE_K
    sc = lambda g: affinity.scale(g, K, K, origin=(x, y))
    sticks = [blade([(x - 1.9, y + 0.45), (x, y - 0.1), (x + 1.8, y - 0.5)], [0.95, 0.95, 0.85], n=6),
              blade([(x + 1.9, y + 0.45), (x, y - 0.1), (x - 1.8, y - 0.5)], [0.95, 0.95, 0.85], n=6)]
    red = unary_union([
        blade([(x, y - 0.1), (x - 0.15, y - 1.9), (x + 0.6, y - 3.6), (x + 0.55, y - 5.4)], [3.0, 2.7, 1.4, 0.1], n=10),
        blade([(x - 0.85, y - 0.1), (x - 1.25, y - 1.5), (x - 1.15, y - 3.0)], [1.7, 1.2, 0.1], n=8),
        blade([(x + 0.85, y - 0.1), (x + 1.55, y - 1.5), (x + 1.95, y - 3.3)], [1.7, 1.2, 0.1], n=8)]).buffer(0.12).buffer(-0.12)
    gold = blade([(x + 0.05, y - 0.1), (x - 0.05, y - 1.5), (x + 0.4, y - 3.1)], [1.5, 1.15, 0.1], n=8)
    sticks = clean(unary_union([sc(g) for g in sticks]))
    red, gold = sc(red), sc(gold)
    return [clean(sticks.difference(red))], clean(red.difference(gold)), gold


def sketch_extra():
    walls, dome, door = cell_shapes()
    trunk, hub, fronds_v, ribs = palm_shapes()
    sticks, red, gold = fire_shapes()
    return [walls, dome, staff_shapes(), trunk, hub, red] + fronds_v + sticks


def build(style):
    fk, fdx, fdy = FOLD
    F = lambda g: affinity.affine_transform(g, [fk, 0, 0, fk, fdx, fdy])
    Fp = lambda p: (fk * p[0] + fdx, fk * p[1] + fdy)
    P = place(pig(POSE), k=PK, off=(OX, G))
    walls, dome, door = cell_shapes()
    staff = staff_shapes()
    trunk, hub, fronds_v, ribs = palm_shapes()
    crown = unary_union([hub] + fronds_v)
    sticks, red, gold = fire_shapes()

    # ---- the figure, painted back to front: the cell, the staff leaning on it, the palm; Prudence in front ----
    pig_sil = unary_union(P["parts"])
    cell = unary_union([walls, dome])
    staff_v = clean(staff.difference(pig_sil.buffer(0.02)))
    cell_v = clean(cell.difference(pig_sil.buffer(0.02)).difference(staff.buffer(0.02)))
    palm = unary_union([trunk, crown])
    parts = [F(g) for g in list(P["parts"]) + [cell_v, staff_v, palm]]
    sil = unary_union(parts).buffer(0.02, 16).buffer(-0.02, 16)
    x0, x1, top, base = CELL
    fig_leads = [cell_v.boundary, staff_v.boundary, door.boundary.intersection(cell_v.buffer(-0.01)),
                 LineString([(x0 - 1, top), (x1 + 1, top)]).intersection(cell_v), hub.boundary] + \
        [f.boundary for f in fronds_v]
    leads = [F(l) for l in P["leads"] + fig_leads]
    leads = [l.difference(sil.boundary.buffer(0.03)) for l in leads]
    leads += seal_slivers(sil, leads)
    staff_f, pig_f, door_f, dome_f = F(staff_v), F(pig_sil), F(door), F(dome)
    trunk_f, crown_f, cell_f, hub_f = F(trunk), F(crown), F(cell_v), F(hub)

    def role_of(pt, pane):
        if pig_f.contains(pt):
            return P["role"](Point((pt.x - fdx) / fk, (pt.y - fdy) / fk))
        if staff_f.buffer(0.03).contains(pt):
            return "staff"
        if hub_f.buffer(0.03).contains(pt):
            return "trunk"
        if crown_f.buffer(0.03).contains(pt):
            return "fronds"
        if trunk_f.buffer(0.03).contains(pt):
            return "trunk"
        if door_f.buffer(0.03).contains(pt):
            return "doorway"
        if dome_f.buffer(0.03).contains(pt):
            return "dome"
        if cell_f.buffer(0.03).contains(pt):
            return "walls"
        return P["role"](Point((pt.x - fdx) / fk, (pt.y - fdy) / fk))

    # ---------------- the desert by night (mm on the medallion) ----------------
    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = lambda g: ctx.T(F(g))
        hc = np.asarray(fr["hole_c"])
        big = 60
        regs = [{"poly": box(-big, -big, big, big), "role": "night"}]
        regs.append({"poly": Point(*hc).buffer(7.045 + MOON_GLOW, 128), "role": "moonglow"})
        # a low line of faceted hills on the horizon
        hills = [[(17.5, HY), (20.0, HY - 1.3), (21.8, HY - 0.9), (24.3, HY - 1.9), (27.5, HY - 0.7), (40, HY)]]
        for prof in hills:
            g = Polygon(prof + [(prof[-1][0], HY + 1), (prof[0][0], HY + 1)]).buffer(0)
            regs.append({"poly": T(g), "role": "hill"})
        regs.append({"poly": T(box(-big, HY, big, big)), "role": "sand_far"})
        regs.append({"poly": T(box(-big, HY + 3.6, big, big)), "role": "sand"})
        my, mx0, mx1, lean = MAT
        regs.append({"poly": T(Polygon([(mx0, my), (mx1, my), (mx1 - lean, my - 5.0), (mx0 + lean, my - 5.0)])),
                     "role": "mat"})
        # the fire before her snout
        for st in sticks:
            regs.append({"poly": T(st), "role": "stick"})
        regs.append({"poly": T(red), "role": "flame_red"})
        regs.append({"poly": T(gold), "role": "flame_gold"})
        return tidy(regs, fr["avail"], hard=("mat", "stick", "flame_red", "flame_gold"), grow=0.02) + \
            seal_field(fr["avail"])

    # ---------------- painted glass (mm) ----------------
    def star_shape(c, r):
        pts = []
        for i in range(8):
            a = np.radians(-90 + i * 45)
            rr = r if i % 2 == 0 else r * 0.3
            pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
        return Polygon(pts)

    rng = np.random.default_rng(11)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.6)):
        for gx in np.arange(0.3 + (0.3 if j % 2 else 0), 35, 0.6):
            p = np.array([gx, gy]) + rng.uniform(-0.2, 0.2, 2)
            r = rng.choice([0.0, 0.38, 0.48, 0.6], p=[0.35, 0.3, 0.22, 0.13])
            star_field.append((p, r))
    star_field = [star_field[i] for i in rng.permutation(len(star_field))]
    placed = []

    def night(pane, ctx):
        """Dark glass (cross-hatch) scattered with small clear stars."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.45).is_empty:
            return hatch(reg, 0.32, 45)
        inner = pane.buffer(-0.35)
        out, holes = [], []
        x0_, y0_, x1_, y1_ = pane.bounds
        for p, r in star_field:
            if not (x0_ < p[0] < x1_ and y0_ < p[1] < y1_):
                continue
            rr = r if r > 0 else 0.3
            if not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < 1.6 for q in placed):
                continue
            placed.append(p)
            if r > 0:
                s_ = star_shape(p, r)
                out.append(s_.exterior)
                holes.append(s_.buffer(0.16, join_style="mitre"))
            else:
                out.append(Point(*p).buffer(0.1, 10).exterior)
                holes.append(Point(*p).buffer(0.3, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.34, 45, 0.3) + hatch(reg, 0.34, -45, 0.3)

    def moonglow(pane, ctx):
        """The moon's glow: rings round the hole."""
        reg = pane.buffer(-0.1)
        hcp = Point(*ctx.hole_c)
        out = []
        for r in np.arange(7.3, 7.045 + MOON_GLOW + 1, 0.42):
            out += flat(hcp.buffer(r, 128).exterior.intersection(reg))
        return [l for l in out if l.length > 0.2]

    srng = np.random.default_rng(5)

    def stipple(pane, pitch, r, inset=0.2):
        reg = pane.buffer(-inset)
        x0_, y0_, x1_, y1_ = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0_, y1_, pitch * 0.87)):
            for x in np.arange(x0_ + (pitch / 2 if j % 2 else 0), x1_, pitch):
                q = Point(x + srng.uniform(-0.3, 0.3) * pitch, y + srng.uniform(-0.3, 0.3) * pitch)
                if reg.contains(q):
                    out.append(q.buffer(r, 6).exterior)
        return out

    def bricks(pane, ctx):
        """The cell's mud-brick walls: courses of bricks, every other one offset."""
        reg = pane.buffer(-0.14)
        if reg.is_empty:
            return []
        out = []
        h = 0.9
        for i, y in enumerate(np.arange(top + h, base + 1, h)):
            ym = ctx.Tp([Fp((0, y))])[0][1]
            out += flat(LineString([(0, ym), (40, ym)]).intersection(reg))
            off = 0.0 if i % 2 else 0.85
            for x in np.arange(x0 + off, x1, 1.7):
                xm = ctx.Tp([Fp((x, 0))])[0][0]
                out += flat(LineString([(xm, ym - h * ctx.k * fk), (xm, ym)]).intersection(reg))
        return [l for l in out if l.length > 0.2]

    def weave(pane, ctx):
        """The mat: plaited palm leaf, a basket weave of short strips."""
        reg = pane.buffer(-0.15)
        if reg.is_empty:
            return []
        x0_, y0_, x1_, y1_ = reg.bounds
        out = []
        c = 0.9
        for j, y in enumerate(np.arange(y1_ - 0.1, y0_, -c)):
            for i, x in enumerate(np.arange(x0_ - c, x1_ + c, c)):
                if (i + j) % 2:
                    seg = [LineString([(x + 0.12, y - t), (x + c - 0.12, y - t)]) for t in (0.22, 0.45, 0.68)]
                else:
                    seg = [LineString([(x + t, y - 0.12), (x + t, y - c + 0.12)]) for t in (0.22, 0.45, 0.68)]
                for g in seg:
                    out += flat(g.intersection(reg))
        return [l for l in out if l.length > 0.2]

    def fronds(pane, ctx):
        """A palm frond: its midrib, and leaflets slanting out from it toward the tip (a chevron)."""
        reg = pane.buffer(-0.14)
        if reg.is_empty:
            return []
        rib = min((ctx.T(F(rb)) for rb in ribs), key=lambda l: l.distance(pane.representative_point()))
        out = flat(rib.intersection(reg))
        L = rib.length
        for d in np.arange(0.5, L, 0.45):
            p = np.array(rib.interpolate(d).coords[0])
            q = np.array(rib.interpolate(min(d + 0.05, L)).coords[0]) - np.array(rib.interpolate(d - 0.05).coords[0])
            t = q / np.linalg.norm(q)
            n = np.array([-t[1], t[0]])
            for sgn in (1, -1):
                out += flat(LineString([tuple(p), tuple(p + sgn * n * 0.7 + t * 0.35)]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    def staff_tex(pane, ctx):
        (fx, fy), (hx, hy) = STAFF
        return hatch(pane.buffer(-0.1), 0.3, np.degrees(np.arctan2(hy - fy, hx - fx)))

    def stick(pane, ctx):
        c = pane.representative_point()
        return hatch(pane.buffer(-0.1), 0.3, 20 if c.x < ctx.Tp([Fp(FIRE)])[0][0] else -20)

    tex = pig_textures(P)
    tex.update({
        "night": night,
        "moonglow": moonglow,
        "hill": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.34, 45),
        "sand_far": lambda pane, ctx: stipple(pane, 0.5, 0.06),
        "sand": lambda pane, ctx: stipple(pane, 0.75, 0.085),
        "trunk": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.38, 0),
        "fronds": fronds,
        "walls": bricks,
        "mat": weave,
        "dome": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.36, 90),
        "doorway": lambda pane, ctx: stipple(pane, 0.48, 0.075, 0.15),
        "staff": staff_tex,
        "stick": stick,
        "flame_red": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.4, 90),
        "flame_gold": lambda pane, ctx: stipple(pane, 0.5, 0.075, 0.15),
        "seal": lambda pane, ctx: [],
    })

    details = [F(d) for d in P["details"] + pig_eye(P["eye_c"], EYE_R * PK, tilt=P["tilt"], facing=1)]
    eyes = [(Fp(nc), 0.15) for nc in P["nostrils"]] + [(Fp(P["clapper"][0]), P["clapper"][1] * fk)]

    return lighten(Subject(
        name="prudence-pig-anthony",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=eyes,
        halo=(Fp(P["halo_c"]), 3.9 * PK * fk),
        textures=tex,
        scenery=scenery,
        sky_rays=0,
    ))
