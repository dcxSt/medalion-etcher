"""Hezekiah the Hedgehog - the manna in the wilderness of Sin (reverse of hezekiah-hedgehog).

When bread fell from heaven (Exodus 16), Hezekiah gathered more manna than anyone,
by the simple method of rolling in it, and fed his whole tribe from his spines for
forty years.

Here he sits half-curled on the desert floor at dawn, a round ball of spines with his
pale face peeking out, nose lifted to the falling bread, smiling, haloed. His spiny
back is stuck all over with round white wafers of manna. The hole is heaven: small
wafers tumble down out of the sunburst, growing as they fall, and a wide wedge of
light falls on him. Below a level horizon the desert lies white with manna "like
hoarfrost"; the tents of the camp stand small on the horizon, and two quail fly over
them (Exodus 16:13).

Design units: the hedgehog is about 46 wide by 40 tall (the front's head, spines and
markings; the head drawn 15% larger because he is curled up), facing right, y points
down, ground at y = 40. The scene (sunburst, falling manna, desert, tents, quail) is
built in mm on the medallion. All the manna is painted (fine outlines with the texture
cleared round it), so it reads as small white wafers rather than leaded rings.
"""
import numpy as np
import shapely
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, curve


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def spine_frame(c, s):
    """Point, tangent, outward normal and taper factor at arc length s along the back curve c."""
    L = c.length
    p = np.array(c.interpolate(s).coords[0])
    q = np.array(c.interpolate(min(L, s + 0.01)).coords[0]) - np.array(c.interpolate(max(0, s - 0.01)).coords[0])
    t = q / np.linalg.norm(q)
    nrm = np.array([t[1], -t[0]])                          # left of travel (outward for a clockwise back)
    f = 0.5 + 0.5 * max(0.0, np.sin(np.pi * s / L)) ** 0.6   # shorter at the rump and the brow
    return p, t, nrm, f


def spine_tips(back_pts, n_spikes, height, sweep):
    """(tip, outward normal, tangent) of every spine."""
    c = curve(back_pts, n=40)
    out = []
    for j in range(n_spikes):
        p, t, nrm, f = spine_frame(c, c.length * (j + 0.5) / n_spikes)
        out.append((p + nrm * height * f - t * sweep * f, nrm, t))
    return out


def spiky_band(back_pts, n_spikes, height, sweep, base=1.0, root_depth=1.2):
    """A band of spines along a back curve: tips swept back toward the start, shorter at both ends.

    `base` is the width of a spine's foot as a share of the spacing (1.0: a zigzag, as on the front)."""
    c = curve(back_pts, n=40)
    L = c.length
    sp = L / n_spikes
    tips = spine_tips(back_pts, n_spikes, height, sweep)
    out_pts, in_pts = [], []
    for j in range(n_spikes):
        sc = sp * (j + 0.5)
        for s_ in (sp * j, sc - base * sp / 2):
            out_pts.append(spine_frame(c, s_)[0])
        out_pts.append(tips[j][0])
        out_pts.append(spine_frame(c, sc + base * sp / 2)[0])
    out_pts.append(spine_frame(c, L)[0])
    for s_ in np.linspace(0, L, 4 * n_spikes):
        p, t, nrm, f = spine_frame(c, s_)
        in_pts.append(p - nrm * root_depth)
    return Polygon(out_pts + in_pts[::-1]).buffer(0)


def wafer(c, length, tilt, aspect=0.6):
    """A round wafer of manna seen at an angle: an ellipse `length` long, tilted `tilt` degrees."""
    e = scale(Point(0, 0).buffer(1.0, 40), length / 2, length / 2 * aspect, origin=(0, 0))
    return translate(rotate(e, tilt, origin=(0, 0)), *c)


def quail(x, y, s=1.0, tilt=0.0):
    """A quail in flight, side view, heading right: plump round body, small head, stub tail, round wing raised (mm)."""
    body = Polygon(catmull([(-1.1, 0.15), (-0.8, -0.5), (0.0, -0.75), (0.85, -0.6), (1.25, -0.15), (1.05, 0.45),
                            (0.2, 0.8), (-0.7, 0.65)], closed=True, n=8))
    head = Point(1.2, -0.6).buffer(0.45, 24)
    beak = Polygon([(1.58, -0.74), (1.92, -0.56), (1.58, -0.42)])
    tail = Polygon([(-1.0, -0.12), (-1.5, -0.3), (-1.45, 0.22), (-1.0, 0.32)])
    wing = Polygon(catmull([(-0.5, -0.45), (-0.95, -1.2), (-1.15, -1.8), (-0.6, -1.85), (0.1, -1.25), (0.6, -0.6)],
                           closed=True, n=8))
    g = unary_union([body, head, beak, tail, wing]).buffer(0)
    return translate(rotate(scale(g, s, s, origin=(0, 0)), tilt, origin=(0, 0)), x, y)


def hatch(reg, pitch, angle, minlen=0.15):
    if reg.is_empty:
        return []
    a = np.radians(angle)
    dv = np.array([np.cos(a), np.sin(a)]); nv = np.array([-dv[1], dv[0]])
    c = np.array(reg.centroid.coords[0]); R = np.hypot(reg.bounds[2] - reg.bounds[0], reg.bounds[3] - reg.bounds[1])
    out = []
    for kk in np.arange(-R, R, pitch):
        p0 = c + nv * kk - dv * R
        out.append(LineString([p0, p0 + dv * 2 * R]).intersection(reg))
    return out


HS, HP = 1.15, np.array([37.6, 14.6])        # the front's head, drawn 15% larger about the ear (he is curled up)


def hd(*pts):
    """Head points from the front's design, scaled about the ear."""
    return [tuple(HP + (np.asarray(p, float) - HP) * HS) for p in pts]


def build(style):
    # ---------------- Hezekiah, half-curled ----------------
    # one continuous outline: nose -> chin -> throat -> chest -> round belly -> rump -> domed back -> brow -> bridge
    body = smooth(
        hd((45.6, 9.4), (45.8, 10.6), (45.0, 11.8), (42.8, 14.6), (40.4, 17.8))   # snout tip, chin (the front's cone)
        + [(39.2, 20.4), (39.2, 23.4),                                             # throat, chest
           (38.6, 26.8), (36.8, 30.8), (32.6, 34.4), (26.0, 36.6),                 # chest, round belly
           (18.0, 36.4), (11.0, 34.0), (6.4, 29.2), (4.6, 22.6),                   # under, rump
           (5.8, 15.6), (9.6, 9.8), (15.6, 5.6), (22.6, 3.8), (29.0, 4.6),         # the domed back
           (33.6, 7.2), (36.6, 10.6)]                                              # crown
        + hd((39.4, 11.2), (42.2, 9.6), (44.2, 8.6)),                              # brow, bridge
        n=20)
    back = [(9.6, 33.4), (6.0, 29.0), (4.2, 22.6), (5.4, 15.4), (9.2, 9.4), (15.4, 5.2), (22.6, 3.4),
            (29.2, 4.2), (33.8, 6.8), (36.4, 9.8), (38.0, 11.0)]
    back_c = curve(back, n=40)
    N_SP, SP_H, SP_SW = 34, 2.9, 2.2
    spines = spiky_band(back, N_SP, SP_H, SP_SW)
    # little dark paws peeping out under the ball
    foot_hind = smooth([(12.6, 34.6), (16.8, 35.4), (18.4, 38.0), (18.6, 39.6), (15.2, 40.0), (12.0, 39.7), (11.4, 37.4)], n=8)
    foot_front = smooth([(27.6, 35.4), (31.6, 34.6), (34.0, 37.4), (34.8, 39.4), (31.4, 40.0), (28.0, 39.7), (27.2, 37.6)], n=8)

    # ---- manna stuck all over his spiny back: white wafers caught among the quills (painted, like all the manna) ----
    MANNA_IN = [((28.8, 7.6), 3.0, 15), ((20.4, 9.8), 3.6, -25), ((14.2, 10.2), 2.8, 40), ((24.0, 16.4), 3.2, -10),
                ((30.6, 18.6), 2.8, 25), ((9.0, 19.6), 3.4, 80), ((16.6, 21.0), 3.0, 30), ((23.6, 25.4), 3.6, -20),
                ((28.4, 27.6), 2.6, 10), ((11.0, 28.0), 3.2, -40), ((17.8, 29.8), 2.8, 15)]
    manna_in = [wafer(c, ln, tl, 0.72) for c, ln, tl in MANNA_IN]

    # ---- markings: the front's pale face cone and pale belly under a spiny cape ----
    face_line = curve(hd((39.8, 9.2), (38.0, 12.8), (37.6, 16.4), (38.6, 19.4), (40.6, 21.6)), n=24)
    belly_line = curve([(40.6, 23.2), (36.4, 27.6), (30.6, 30.9), (22.0, 32.5), (14.0, 31.6), (8.6, 29.4), (4.0, 26.6)], n=30)
    face = Polygon(list(face_line.coords) + [(60, 30), (60, -20), (39.8, -20)]).buffer(0)
    belly = Polygon(list(belly_line.coords) + [(-10, 26.6), (-10, 50), (60, 50), (60, 23.2)]).buffer(0)
    under = face.union(belly)
    mantle = Polygon([(-20, -30), (80, -30), (80, 60), (-20, 60)]).difference(under)
    ear = Point(*hd((37.6, 14.6))[0]).buffer(2.2 * HS, 32).difference(face.buffer(-0.01))
    # quill layers: crescents sweeping up and back from the cape's lower edge to the spiny back
    # (each starts inside the pale face or belly and runs out past the spines, so it is cut exactly on both leads)
    flow = [curve([(39.6, 19.2), (37.7, 17.8), (33.4, 13.6), (28.6, 10.0), (23.4, 6.6), (18.6, 2.0)], n=30),
            curve([(35.8, 30.6), (33.6, 27.6), (29.4, 23.4), (24.0, 19.6), (17.2, 15.8), (10.4, 13.2), (3.0, 12.0)], n=30),
            curve([(24.6, 33.0), (20.4, 29.0), (15.0, 25.8), (9.6, 24.0), (3.0, 23.6)], n=30)]
    leads = [face_line, belly_line, ear.exterior, foot_hind.exterior, foot_front.exterior]
    leads += [f.intersection(mantle) for f in flow]

    # the silhouette as one clean shape: close hairline gaps between spines and body, snap to a fine grid
    sil = unary_union([body, spines, foot_hind, foot_front])
    sil = shapely.set_precision(sil.buffer(0.08, 16).buffer(-0.08, 16), 0.004)

    def role_of(pt, pane):
        if pane.area < 2.5 and not body.buffer(-0.2).contains(pt):
            return "clear"                                   # the little core of a spine
        if foot_hind.contains(pt) or foot_front.contains(pt):
            return "dark"
        if ear.contains(pt) or face.contains(pt):
            return "clear"
        if belly.contains(pt):
            return "fur"
        return "quills"

    def quills(pane, ctx):
        """Quills: short strokes pointing back and out from the back; wafers of manna caught among them."""
        wf = [ctx.T(w) for w in manna_in]
        reg = pane.buffer(-0.12)
        out = []
        for w in wf:
            if pane.buffer(-0.1).contains(w):
                out.append(LineString(w.exterior.coords))
                reg = reg.difference(w.buffer(0.18))
        if reg.is_empty:
            return out
        bc = ctx.T(back_c)
        pts = np.array(bc.coords)
        tang = np.gradient(pts, axis=0); tang /= np.linalg.norm(tang, axis=1)[:, None]
        x0, y0, x1, y1 = reg.bounds
        ca, sa = np.cos(np.radians(40)), np.sin(np.radians(40))
        for j, y in enumerate(np.arange(y0, y1 + 0.5, 0.5)):
            for x in np.arange(x0 - 0.5 + 0.23 * (j % 2), x1 + 0.5, 0.46):
                p = np.array([x, y])
                i = int(np.argmin(np.sum((pts - p) ** 2, axis=1)))
                t = tang[i]; nrm = np.array([t[1], -t[0]])
                d = -t * ca + nrm * sa
                out.append(LineString([p - d * 0.3, p + d * 0.3]).intersection(reg))
        return out

    def fur(pane, ctx):
        """Soft belly fur: short strokes hanging from the edge of the spiny cape into the pale belly."""
        reg = pane.buffer(-0.1)
        cl = ctx.T(belly_line)
        out, sd = [], 0.3
        while sd < cl.length:
            p = np.array(cl.interpolate(sd).coords[0])
            q = np.array(cl.interpolate(sd + 0.05).coords[0]) - p
            t = q / np.linalg.norm(q); n = np.array([t[1], -t[0]])       # into the pale belly
            d = n * 0.8 + np.array([0, 0.45]); d /= np.linalg.norm(d)
            out.append(LineString([p + d * 0.28, p + d * 0.78]).intersection(reg))
            sd += 0.42
        return out

    # ---------------- the wilderness at dawn (mm on the medallion) ----------------
    Y_H = 22.0                                         # the horizon
    Y_N = 26.8                                         # front edge of the far plain
    # the sunburst: wedge edges every 20 degrees from the hole, but none just above his back (they would be
    # stubs between the collar and his spines): one wide wedge of light falls on him. The tents sit in one wedge.
    EDGES = [20.0 * k for k in range(18) if not 70 < 20.0 * k < 110]
    EDGES[EDGES.index(120.0)] = 118.5                  # meets a spine tip squarely there (no sliver beside it)
    # manna falling out of heaven: (angle from the hole's centre, distance mm, tilt); bigger as it falls
    FALL = [(-9, 8.7, -60), (8, 8.5, 15), (12, 11.6, 55), (29, 9.0, -40), (31, 12.9, 20), (50, 8.6, 70),
            (189, 8.7, -35), (171, 12.0, -15), (150, 8.5, 70), (129, 8.8, 30), (127, 12.4, -20)]
    # tents of the camp on the horizon: (centre x, width, height)
    TENTS = [(4.75, 1.9, 1.45), (7.35, 2.5, 1.85)]
    # quail over the camp (Exodus 16:13): (sunburst wedge from, to (deg), distance from the hole's centre mm, size,
    # tilt); each sits wholly inside its wedge, so no ray runs into a bird
    QUAIL = [(140, 160, 11.9, 0.95, -6), (160, 180, 9.8, 0.85, 4)]

    def fall_wafers(hc):
        out = []
        for a, d, tl in FALL:
            a = np.radians(a)
            c = hc + d * np.array([np.cos(a), np.sin(a)])
            out.append(wafer(c, 0.8 + 0.1 * (d - 7.8), tl, 0.62))      # small as it leaves heaven, bigger as it falls
        return out

    def scenery(ctx, fr):
        c0, R, hc = np.array(fr["c0"]), fr["ring_r"], np.array(fr["hole_c"])
        X0, X1, bottom = c0[0] - R - 1, c0[0] + R + 1, c0[1] + R + 1
        regs = []
        # the sunburst: wedges from the hole, alternating glow and plain sky, the glow falling on him
        # (the one place the alternation slips is straight up, hidden behind the collar)
        start = next(i for i, e in enumerate(EDGES) if e > 90) - 1
        for j in range(len(EDGES)):
            i = (start + j) % len(EDGES)
            e0, e1 = EDGES[i], EDGES[(i + 1) % len(EDGES)] + (360 if i + 1 == len(EDGES) else 0)
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in np.radians(np.linspace(e0, e1, 8))]
            regs.append({"poly": Polygon(pts), "role": "sky_plain" if j % 2 else "sky_glow"})
        # the desert: a far plain to the horizon, a nearer band with a gently uneven edge
        regs.append({"poly": Polygon([(X0, Y_H), (X1, Y_H), (X1, bottom), (X0, bottom)]), "role": "plain_far"})
        near = catmull([(X0, Y_N + 0.2), (8, Y_N - 0.15), (17, Y_N + 0.2), (26, Y_N - 0.15), (X1, Y_N + 0.15)], n=10)
        regs.append({"poly": Polygon(near.tolist() + [(X1, bottom), (X0, bottom)]), "role": "plain_near"})
        # the tents: plain cloth, a dark open door, a pole tip
        keep_out = fr["sil"].buffer(0.5)
        if fr["halo"] is not None:
            keep_out = keep_out.union(fr["halo"].buffer(0.4))
        field_in = fr["field"].buffer(-0.35)
        for (x, w, h) in TENTS:
            apex = np.array([x, Y_H - h])
            sag = lambda p, q: (p[0] + (q[0] - p[0]) * 0.55, p[1] + (q[1] - p[1]) * 0.55 + 0.07)   # the canvas sags
            bl, br = (x - w / 2, Y_H + 0.25), (x + w / 2, Y_H + 0.25)
            tent = Polygon([bl, sag(bl, tuple(apex)), tuple(apex), sag(br, tuple(apex)), br])
            if tent.intersects(keep_out) or not field_in.contains(tent.buffer(0.15)):
                print("tent skipped", x)
                continue
            pole = Polygon([tuple(apex + (-0.09, 0.3)), tuple(apex + (0.0, -0.42)), tuple(apex + (0.09, 0.3))])
            regs.append({"poly": tent.union(pole), "role": "tent"})
        for (e0, e1, d, sz, tl) in QUAIL:
            best = None
            a0, a1 = np.radians(e0), np.radians(e1)
            for u in np.linspace(0.2, 0.8, 25):
                a = a0 + (a1 - a0) * u
                q = quail(*(hc + d * np.array([np.cos(a), np.sin(a)])), sz, tl)
                edges = [LineString([tuple(hc), tuple(hc + 40 * np.array([np.cos(t), np.sin(t)]))]) for t in (a0, a1)]
                m = min(q.distance(e) for e in edges)
                if not q.intersects(keep_out) and field_in.contains(q) and (best is None or m > best[0]):
                    best = (m, q)
            if best is None or best[0] < 0.4:
                print("quail skipped", e0, d)
                continue
            regs.append({"poly": best[1], "role": "dark", "lead_mm": 0.24})
        for r in regs:
            r["poly"] = shapely.set_precision(r["poly"].buffer(0), 0.002)
        return regs

    def with_wafers(pane, ctx, wafers, margin=0.17):
        """Paint the wafers that fit inside the pane; return (lines, pane minus the wafers)."""
        inner = pane.buffer(-0.12)
        out, holes = [], []
        for w in wafers:
            if inner.contains(w.buffer(margin)):
                out.append(LineString(w.exterior.coords))
                holes.append(w.buffer(margin))
        return out, (pane.difference(unary_union(holes)) if holes else pane)

    def sky_glow(pane, ctx):
        """Dawn light: rings round the hole, with manna falling through it."""
        out, reg = with_wafers(pane, ctx, fall_wafers(np.asarray(ctx.hole_c)))
        reg = reg.buffer(-0.07)
        hc = Point(*ctx.hole_c)
        r0 = hc.distance(reg)
        for r in np.arange(np.ceil(r0 / 0.45) * 0.45, 30, 0.45):
            out.append(hc.buffer(r, 256).exterior.intersection(reg))
        return out

    def sky_plain(pane, ctx):
        """Plain sky: level lines, with manna falling through it."""
        out, reg = with_wafers(pane, ctx, fall_wafers(np.asarray(ctx.hole_c)))
        return out + hatch(reg.buffer(-0.07), 0.45, 0)

    def ground(pane, ctx, y0, y1, w0, w1, gap0, gap1, row0, row1, seed):
        """Sand stippled with dots; manna lying on it like hoarfrost: small flat wafers, larger toward the front."""
        reg = pane.buffer(-0.15)
        if reg.is_empty:
            return []
        rng = np.random.default_rng(seed)
        out, flakes = [], []
        y, j = y0, 0
        while y < y1:
            u = (y - y0) / max(y1 - y0, 1e-6)
            w, gap = w0 + (w1 - w0) * u, gap0 + (gap1 - gap0) * u
            x = 0.4 + (gap / 2 if j % 2 else 0.0)
            while x < 35:
                e = wafer((x + rng.uniform(-0.2, 0.2) * gap, y + rng.uniform(-0.08, 0.08)), w, rng.uniform(-6, 6), 0.4)
                if reg.contains(e.buffer(0.12)):
                    flakes.append(e)
                    out.append(LineString(e.exterior.coords))
                x += gap
            y += row0 + (row1 - row0) * u
            j += 1
        fl = unary_union(flakes).buffer(0.2) if flakes else None
        bx0, by0, bx1, by1 = reg.bounds
        for jj, yy in enumerate(np.arange(by0, by1, 0.6 * 0.866)):
            for xx in np.arange(bx0 + (0.3 if jj % 2 else 0.0), bx1, 0.6):
                p = Point(xx + rng.uniform(-0.1, 0.1), yy)
                if reg.contains(p) and (fl is None or not fl.contains(p)):
                    out.append(LineString(p.buffer(0.065, 8).exterior.coords))
        return out

    def tent(pane, ctx):
        """Tent cloth left clear; the open door dark (dense cross-hatch)."""
        c = pane.centroid
        x, w, h = min(TENTS, key=lambda t: abs(t[0] - c.x))
        reg = pane.buffer(-0.08)
        door = Polygon([(x - w * 0.16, Y_H + 1), (x - w * 0.16, Y_H), (x + w * 0.01, Y_H - h * 0.52),
                        (x + w * 0.18, Y_H), (x + w * 0.18, Y_H + 1)]).intersection(reg)
        return [LineString(door.exterior.coords)] + hatch(door, 0.09, 90) + hatch(door, 0.09, 0)

    def plain_far(pane, ctx):
        return ground(pane, ctx, Y_H + 0.55, Y_N, 0.42, 0.7, 1.1, 1.8, 0.5, 0.9, 7)

    def plain_near(pane, ctx):
        return ground(pane, ctx, Y_N + 0.75, 33.0, 0.85, 1.1, 1.6, 2.0, 0.95, 1.15, 8)

    return Subject(
        name="hezekiah-hedgehog-manna",
        parts=[sil],
        leads=leads,
        role_of=role_of,
        details=[curve(hd((45.0, 11.1), (44.2, 12.1), (43.4, 12.6), (43.0, 12.3)), n=8)],     # the smile
        eyes=[(hd((41.0, 13.4))[0], 0.95 * HS), (hd((45.0, 10.0))[0], 1.0 * HS)],          # eye, nose
        halo=(hd((40.0, 13.0))[0], 10.5 * HS),
        scenery=scenery,
        sky_rays=0,
        textures={"quills": quills, "fur": fur, "sky_glow": sky_glow, "sky_plain": sky_plain,
                  "plain_far": plain_far, "plain_near": plain_near, "tent": tent},
    )
