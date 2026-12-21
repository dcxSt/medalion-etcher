"""Hezekiah the Hedgehog - the parting of the Red Sea.

Small, prickly and chronically underestimated, Hezekiah was walking point when
Moses raised the staff. Here he stands on the dry seabed with his own little
shepherd's crook held high, nose lifted to the light, haloed. The sea stands
up in two walls of water, left and right, their crests curling inward; fish
hang in the walls. Between them the dry path runs back to the horizon and the
light from the hole pours down it.

Design units: the hedgehog and crook are about 55 wide by 56 tall (it lands at
about 0.355 mm per unit), facing right with the nose lifted, y points down,
ground at y = 40. The scene (walls, crests, fish, seabed) is built in mm on the
medallion around a vanishing point behind his back.
"""
import numpy as np
import shapely
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, curve, flat, polys, spiral_dot, tube


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def spiky_band(back_pts, n_spikes, height, sweep, root_depth=1.2):
    """A band of spines along a back curve: tips outward (left of travel), swept back toward the start.

    The spikes are shorter at both ends (rump and brow) so the coat tapers naturally."""
    c = curve(back_pts, n=40)
    L = c.length
    out_pts, in_pts = [], []
    for i in range(2 * n_spikes + 1):
        s = L * i / (2 * n_spikes)
        p = np.array(c.interpolate(s).coords[0])
        q = np.array(c.interpolate(min(L, s + 0.01)).coords[0]) - np.array(c.interpolate(max(0, s - 0.01)).coords[0])
        t = q / np.linalg.norm(q)
        nrm = np.array([t[1], -t[0]])                      # left of travel (outward for a clockwise back)
        f = 0.5 + 0.5 * np.sin(np.pi * s / L) ** 0.6
        if i % 2:                                          # tip
            out_pts.append(p + nrm * height * f - t * sweep * f)
        else:                                              # valley
            out_pts.append(p)
        in_pts.append(p - nrm * root_depth)
    return Polygon(out_pts + in_pts[::-1]).buffer(0)


def build(style):
    # ---------------- the hedgehog ----------------
    # one continuous outline: nose -> chin -> throat -> chest -> belly -> rump -> back (dome) -> brow -> bridge
    body = smooth([
        (45.6, 9.4), (45.8, 10.6), (45.0, 11.8), (42.8, 14.6), (40.2, 18.0), (38.0, 22.0),   # snout tip, chin, throat
        (37.0, 27.0), (35.6, 31.4), (30.0, 34.8), (21.0, 36.0),                 # chest, belly
        (12.0, 35.4), (6.0, 33.0), (2.6, 28.4), (2.0, 22.4),                    # rump
        (4.4, 16.4), (9.4, 11.4), (16.0, 8.4), (23.0, 7.6), (29.0, 8.8),        # back
        (33.4, 11.0), (36.6, 12.0), (39.4, 11.4), (42.2, 9.6), (44.2, 8.6),     # crown, brow, bridge
    ], n=20)
    back = [(4.0, 31.4), (2.4, 27.6), (2.2, 22.0), (4.8, 16.0), (9.8, 11.0), (16.2, 8.0), (23.0, 7.2),
            (29.0, 8.4), (33.4, 10.6), (36.4, 11.6), (38.6, 11.2)]
    back_c = curve(back, n=40)
    spines = spiky_band(back, 23, 2.8, 2.6)
    # little dark paws, toes forward
    foot_hind = smooth([(9.0, 33.6), (13.6, 34.2), (15.8, 37.4), (16.2, 39.4), (13.0, 39.9), (9.6, 39.6), (8.4, 37.0)], n=8)
    foot_front = smooth([(28.0, 34.0), (32.2, 33.8), (34.6, 37.0), (35.6, 39.2), (32.2, 39.9), (28.6, 39.6), (27.4, 37.0)], n=8)
    # the shepherd's crook, raised high like Moses' rod
    st0, st1 = np.array([44.0, 39.6]), np.array([51.0, -12.0])
    hook_r = 4.4
    u_st = (st1 - st0) / np.linalg.norm(st1 - st0)
    rt = np.array([-u_st[1], u_st[0]])                              # perpendicular, pointing right
    side = -1.0                                                     # +1: hook curls right, -1: left
    hook_c = st1 + rt * hook_r * side
    a0 = np.arctan2(st1[1] - hook_c[1], st1[0] - hook_c[0])
    hook_pts = [tuple(hook_c + hook_r * np.array([np.cos(a), np.sin(a)]))
                for a in np.linspace(a0, a0 + side * np.radians(200), 30)]
    staff_line = [tuple(st0 + (st1 - st0) * u) for u in np.linspace(0, 1, 14)] + hook_pts[1:]
    staff = tube(staff_line, 2.7, 2.6)
    paw_at = st0 + (st1 - st0) * 0.34
    pu, pn = u_st, rt
    # the raised foreleg: one dark tapered limb from the chest, its paw wrapped round the staff
    arm = smooth([(34.2, 23.0), (36.0, 21.2), (38.6, 20.6), (41.8, 20.8), tuple(paw_at - pn * 1.0 + pu * 1.2),
                  tuple(paw_at + pu * 1.7 + pn * 0.6), tuple(paw_at + pu * 1.0 + pn * 2.0), tuple(paw_at - pu * 1.2 + pn * 1.9),
                  tuple(paw_at - pu * 1.9 - pn * 0.9), (42.8, 25.2), (38.4, 27.0), (35.6, 27.4), (34.0, 25.4)], n=10)
    paw = arm

    # ---- markings ----
    # the spiny cape stops at the pale face (a cone from the brow to the throat) and at the pale belly
    face_line = curve([(39.8, 9.2), (38.0, 12.8), (37.6, 16.4), (38.6, 19.4), (40.6, 21.6)], n=24)
    belly_line = curve([(38.6, 27.2), (34.4, 30.4), (27.0, 31.8), (19.0, 32.2), (11.0, 31.2), (5.0, 28.6), (0.0, 25.4)], n=30)
    face = Polygon(list(face_line.coords) + [(60, 30), (60, -20), (39.8, -20)]).buffer(0)
    belly = Polygon(list(belly_line.coords) + [(-10, 25.4), (-10, 50), (60, 50), (60, 27.2)]).buffer(0)
    mantle = Polygon([(-20, -30), (80, -30), (80, 60), (-20, 60)]).difference(face).difference(belly)
    ear = Point(37.6, 14.6).buffer(2.2, 32).difference(face.buffer(-0.01))
    # quill layers: crescents sweeping up and back from the cape's lower edge to the spiny back
    flow = [curve([(37.9, 17.8), (32.0, 14.4), (25.0, 12.0), (19.0, 10.6), (15.0, 8.0)], n=30),
            curve([(37.4, 21.6), (31.0, 20.6), (23.0, 19.4), (14.0, 19.2), (7.0, 20.8), (1.0, 23.0)], n=30)]
    staff_lead = staff.exterior.difference(arm.buffer(0.05))
    leads = [face_line, belly_line, ear.exterior, foot_hind.exterior, foot_front.exterior]
    leads += [f.intersection(mantle) for f in flow]
    leads = [l.difference(arm.buffer(0.05)) for l in leads] + [staff_lead, arm.exterior]     # the foreleg is in front
    face_detail = []

    def role_of(pt, pane):
        if paw.buffer(0.05).contains(pt) or foot_hind.contains(pt) or foot_front.contains(pt):
            return "dark"
        if staff.buffer(0.1).contains(pt) and not body.contains(pt):
            return "clear"
        if ear.contains(pt):
            return "clear"
        if belly.contains(pt):
            return "fur"
        if face.contains(pt):
            return "clear"
        if mantle.contains(pt) or spines.contains(pt):
            return "quills"
        return "clear"

    def quills(pane, ctx):
        """Quills: short strokes on a staggered grid, each pointing back and out from the nearest point of the back."""
        reg = pane.buffer(-0.12)
        if reg.is_empty:
            return []
        bc = ctx.T(back_c)
        pts = np.array(bc.coords)
        tang = np.gradient(pts, axis=0); tang /= np.linalg.norm(tang, axis=1)[:, None]
        x0, y0, x1, y1 = reg.bounds
        ca, sa = np.cos(np.radians(40)), np.sin(np.radians(40))
        out = []
        for j, y in enumerate(np.arange(y0, y1 + 0.5, 0.5)):
            for x in np.arange(x0 - 0.5 + 0.23 * (j % 2), x1 + 0.5, 0.46):
                p = np.array([x, y])
                i = int(np.argmin(np.sum((pts - p) ** 2, axis=1)))
                t = tang[i]; nrm = np.array([t[1], -t[0]])
                d = -t * ca + nrm * sa
                out.append(LineString([p - d * 0.3, p + d * 0.3]).intersection(reg))
        return out

    # ---------------- the scene (mm on the medallion) ----------------
    VP = np.array([17.2, 20.6])                    # vanishing point: the far end of the path, on the horizon

    def unit(v):
        v = np.asarray(v, float)
        return v / np.linalg.norm(v)

    # each wall is a wedge from the VP: its foot runs along the seabed, its top edge up to the shoulder
    DIRS = {"l": (unit([-1.0, 0.34]), unit([-13.0, -11.0])), "r": (unit([1.0, 0.34]), unit([14.0, -5.4]))}
    CRESTS_L = [(8.0, 1.1), (13.6, 2.0)]           # (distance from the VP, size), far to near
    CRESTS_R = []

    def ang(v):
        return np.arctan2(v[1], v[0])

    def wall_rays(side, n):
        """n+1 directions from the foot (i=0) to the top (i=n) of a wall, evenly spaced in angle."""
        b, t = DIRS[side]
        a0, a1 = ang(b), ang(t)
        if side == "l" and a1 < a0:
            a1 += 2 * np.pi
        if side == "r" and a1 > a0:
            a1 -= 2 * np.pi
        return [np.array([np.cos(a0 + (a1 - a0) * i / n), np.sin(a0 + (a1 - a0) * i / n)]) for i in range(n + 1)]

    def wall_poly(side):
        """The wall wedge; the right wall (its crests hidden behind the staff) gets a swelling, wavy top edge."""
        rays = wall_rays(side, 12)
        pts = [tuple(VP)] + [tuple(VP + r * 40) for r in rays]
        if side == "r":
            top = wave_line(rays[-1], 0.5, 40, amp=0.03, wl=0.42)
            pts = [tuple(VP)] + [tuple(VP + r * 40) for r in rays[:-1]] + [tuple(p) for p in list(top.coords)[::-1]]
        return Polygon(pts).buffer(0)

    def wave_line(dvec, d0, d1, amp=0.016, wl=0.3):
        """A wave line running out from the VP along dvec; the ripple grows with distance (perspective)."""
        nv = np.array([-dvec[1], dvec[0]])
        rr = np.linspace(d0, d1, 300)
        off = amp * rr * np.sin(2 * np.pi * np.log(rr) / wl)
        return LineString(VP + np.outer(rr, dvec) + np.outer(off, nv))

    def crest(side, d, s):
        """A breaking-wave crest on a wall's top edge at distance d from the VP, rolling toward the path.

        Returns the hump and its curl lead: the curl rises from the wall's top edge, rolls over and
        closes back on itself (a "6"), so it ends on a lead and leaves a round barrel under the lip."""
        b, t = DIRS[side]
        fwd = -t                                                 # toward the VP (the way the wave rolls)
        up = np.array([t[1], -t[0]])
        if up[1] > 0:
            up = -up
        P = VP + t * d
        L = lambda x, y: tuple(P + fwd * x * s + up * y * s)
        hump = smooth([L(-3.0, -1.0), L(-2.4, 0.1), L(-1.4, 0.75), L(-0.4, 1.35), L(0.55, 1.68), L(1.35, 1.55),
                       L(1.82, 1.12), L(1.92, 0.6), L(1.75, 0.38), L(1.6, -1.0)], n=10)
        above = Polygon([L(-4, 0), L(4, 0), L(4, 4), L(-4, 4)])        # the crest stands on the wall's top edge
        # the barrel: a round bite out of the front, under the overhanging lip (open at the bottom)
        bc = np.array(L(1.05, 0.78))
        barrel = Point(*bc).buffer(0.5 * s, 32).union(Polygon([L(0.55, 0.78), L(1.55, 0.78), L(1.75, 0.5), L(3.0, 0.5),
                                                                 L(3.0, -0.7), L(0.55, -0.7)]))
        hump_hull = hump.intersection(above).convex_hull
        hump = max(polys(hump.intersection(above).difference(barrel)), key=lambda g: g.area)
        # the foam lip: a band along the top of the crest, from the back down to the barrel
        foam = catmull([L(-2.0, -0.1), L(-1.2, 0.35), L(-0.3, 0.86), L(0.5, 1.1), L(1.05, 1.28)], n=12)
        lip = Polygon(list(map(tuple, foam)) + [L(1.05, -1.0), L(3, -1.0), L(3, 4), L(-3, 4), L(-3, -0.4)]).buffer(0)
        pieces = (lip.intersection(hump), barrel.intersection(above).intersection(hump_hull))
        CREST_CENTRES.append((bc, 0.5 * s))
        return hump, pieces

    CREST_CENTRES = []

    def fish_shape(x, y, a, L):
        body = smooth([(-4.6, 0.0), (-2.0, -2.0), (1.6, -2.1), (4.6, -0.9), (5.6, 0.0), (4.6, 0.9), (1.6, 2.1), (-2.0, 1.9)], n=8)
        tail = smooth([(-3.8, 0.0), (-7.2, -2.8), (-6.3, 0.0), (-7.2, 2.8)], n=4)
        sc = L / 12.8
        P = lambda g: translate(rotate(scale(g, sc, sc, origin=(0, 0)), a, origin=(0, 0)), x, y)
        return P(body), P(tail), P(curve([(1.4, -1.5), (2.0, 0.0), (1.4, 1.5)], n=6))

    def fish_at(side, i, d, L, toward):
        """A fish in a wall: centred on wall ray i (of 12) at distance d from the VP, swimming along the wall."""
        r = wall_rays(side, 12)[i]
        x, y = VP + r * d
        a = np.degrees(np.arctan2(r[1], r[0])) + (180 if toward else 0)
        return (x, y, a, L)

    FISH = [fish_at("l", 6, 11.6, 3.3, True), fish_at("l", 2, 10.6, 2.8, False), fish_at("r", 6, 13.0, 2.3, True)]
    fish_geo = [fish_shape(*f) for f in FISH]
    PEBBLES = [(8.6, 27.4, 1.1, 0.5), (6.4, 25.6, 0.7, 0.34)]

    def scenery(ctx, fr):
        regs = []
        bl, br = DIRS["l"][0], DIRS["r"][0]
        ground = Polygon([tuple(VP), tuple(VP + bl * 40), (-5, 45), (40, 45), tuple(VP + br * 40)]).buffer(0)
        path = Polygon([tuple(VP), (VP[0] - 8.0, 40), (VP[0] + 8.0, 40)]).buffer(0)
        regs.append({"poly": ground, "role": "gold"})
        regs.append({"poly": path, "role": "sand"})
        for side in ("l", "r"):
            rays = wall_rays(side, 12)
            wl = [wave_line(rays[4], 2.0, 40), wave_line(rays[8], 2.0, 40)]
            regs.append({"poly": wall_poly(side), "role": "water", "leads": wl})
            for d, sz in (CRESTS_L if side == "l" else CRESTS_R):
                poly, (lip, hollow) = crest(side, d, sz)
                regs.append({"poly": hollow, "role": "dark"})
                regs.append({"poly": poly, "role": "roll"})
                regs.append({"poly": lip, "role": "clear"})
        for (x, y, rx, ry) in PEBBLES:
            regs.append({"poly": scale(Point(x, y).buffer(1.0, 32), rx, ry), "role": "face"})
        for (body_f, tail_f, gill), f in zip(fish_geo, FISH):
            regs.append({"poly": tail_f, "role": "fish_tail"})
            regs.append({"poly": body_f, "role": "fish", "leads": [gill] if f[3] >= 3.0 else []})   # small fish: no gill
        for r in regs:                                 # snap to a fine grid so the frame's boolean ops stay robust
            r["poly"] = shapely.set_precision(r["poly"].buffer(0), 0.002)
        return regs

    def water(pane, ctx):
        """Wave lines running along the wall toward the vanishing point; lines drop out as they converge."""
        reg = pane.buffer(-0.1)
        c = np.array(pane.representative_point().coords[0])
        side = "l" if c[0] < VP[0] else "r"
        rays = wall_rays(side, 48)
        out = []
        for i, dv in enumerate(rays[1:-1], start=1):
            d0 = 3.0 if i % 4 == 0 else (6.0 if i % 2 == 0 else 11.0)
            out.append(wave_line(dv, d0, 40).intersection(reg))
        return out

    def roll(pane, ctx):
        """The body of a breaking crest: water lines wrapping round its barrel."""
        reg = pane.buffer(-0.1)
        c = pane.representative_point()
        bc, br = min(CREST_CENTRES, key=lambda cr: Point(*cr[0]).distance(c))
        out = []
        for r in np.arange(br + 0.35, br + 8, 0.42):
            out.append(Point(*bc).buffer(r, 128).exterior.intersection(reg))
        return out

    def fur(pane, ctx):
        """Soft belly fur: short strokes hanging down from the spiny cape."""
        reg = pane.buffer(-0.1)
        bl = ctx.T(belly_line)
        out, sd = [], 0.3
        while sd < bl.length:
            p = np.array(bl.interpolate(sd).coords[0])
            out.append(LineString([p + (0.05, 0.25), p + (-0.1, 0.75)]).intersection(reg))
            sd += 0.42
        return out

    def sand(pane, ctx):
        """Ripples in the sand: level dashes that get closer together toward the horizon."""
        reg = pane.buffer(-0.15)
        out = []
        y = 40.0
        j = 0
        while y > VP[1] + 0.6:
            gap = max(0.45, 0.11 * (y - VP[1]))
            x = -2.0 + (0.9 if j % 2 else 0.0) * gap
            while x < 38:
                w = gap * 1.1
                out.append(LineString([(x, y), (x + w * 0.5, y - gap * 0.12), (x + w, y)]).intersection(reg))
                x += w * 1.9
            y -= gap; j += 1
        return out

    def fish_tex(pane, ctx):
        """A fish: an eye near the head and a few scale arcs."""
        reg = pane.buffer(-0.1)
        f = min(range(len(FISH)), key=lambda i: fish_geo[i][0].distance(pane.representative_point()))
        x, y, ang, L = FISH[f]
        a = np.radians(ang); u = np.array([np.cos(a), np.sin(a)]); nv = np.array([-u[1], u[0]])
        sc = L / 12.8
        eye = np.array([x, y]) + u * 3.5 * sc - nv * 0.4 * sc
        out = [spiral_dot(eye, max(0.55 * sc, 0.16))]
        return out

    textures = {"fur": fur, "roll": roll, "quills": quills, "water": water, "sand": sand, "fish": fish_tex}

    return Subject(
        name="hezekiah-hedgehog",
        parts=[body, spines, foot_hind, foot_front, staff, arm, paw],
        leads=leads,
        role_of=role_of,
        details=face_detail,
        eyes=[((41.0, 13.4), 0.95), ((45.0, 10.0), 1.0)],
        halo=((40.0, 13.0), 10.5),
        avoid=[LineString([tuple(st0), tuple(st1)])],
        scenery=scenery,
        textures=textures,
    )
