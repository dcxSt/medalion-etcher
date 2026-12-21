"""Prudentia the Spider - the web over the cave (front).

When Herod's soldiers were searching for the child, the Holy Family hid in a cave by
the road, and Prudentia spun a web across the entrance so quickly and so thickly that
the soldiers took one look and said nobody could have gone in there for weeks.

The hole is the full moon over the hill. In the dark mouth of the cave hangs Prudentia's
web, a rose window of silk: sixteen spokes running out to the rock and a capture spiral,
held across the two lower corners by straight frame threads. She sits at its hub (seen
from above, as you see a garden spider in her web), haloed, the white cross on her back,
her big eyes turned up to heaven, every foot on a spoke. Beyond the web, in the open lower
corners of the cave: the donkey's long ears and head (left) and the family's oil lamp in
its glow (right). On the crest of the hill the soldiers pass in the night, seen only as
spear tips and torches; a few stars in the dark sky. Faceted rock: a dark inner wall round
the mouth, moonlit and shadowed facets on the hillside.

Design units are mm on the medallion. Her two front feet reach up to the collar, and the donkey's
neck and the lamp touch the ring in the cave's lower corners: that pins the builder's placement at
scale ~1, offset ~0.
"""
import os
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _prudentia_spider_common import LEG_ANGLES, halves, make_spider  # noqa: E402

from medallion_lib import Subject, catmull, flat, tex_dots, tex_hatch, tex_rings  # noqa: E402

C0 = np.array([17.5, 17.5])
HOLE = np.array([17.5, 8.6])
COLLAR_R = 7.045                               # outer radius of the hole's collar band (mm)
RIM = 14.66
HUB = np.array([17.5, 21.8])
S = 0.78
HALO_R = 3.9
R0, PITCH = 4.95, 0.95                          # capture spiral: first turn, pitch (mm)
Y_T = 30.2                                     # the cave floor (top edge)
LAMP = np.array([24.9, 29.55])                 # the oil lamp inside the cave (lower right)


def snap(g):
    return shapely.set_precision(g.buffer(0), 0.002)


def smooth(pts, n=12):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def dirv(deg):
    """Unit vector deg clockwise from straight up (y points down)."""
    a = np.radians(deg)
    return np.array([np.sin(a), -np.cos(a)])


def ang_of(p):
    d = np.asarray(p) - HUB
    return np.degrees(np.arctan2(d[0], -d[1])) % 360


def solid(pane, step=0.045):
    out, g = [], pane.buffer(-0.02)
    while not g.is_empty:
        out += [l for l in flat(g.boundary) if l.length > 0.05]
        g = g.buffer(-step)
    return out


# ---------------------------------------------------------------------------
# the hill, the cave mouth and the rock
# ---------------------------------------------------------------------------
MOUTH = [(8.0, 31.0), (7.7, 27.6), (6.8, 24.5), (7.2, 21.3), (8.3, 18.5), (10.2, 15.5), (13.1, 12.7),
         (17.5, 9.0),
         (21.8, 12.6), (24.7, 15.3), (26.6, 18.2), (27.7, 21.1), (28.3, 24.3), (27.8, 27.4), (27.3, 31.0)]
# the jagged outer edge of the cave's shadowed inner wall (the jamb)
JAMB = [(5.4, 31.0), (5.0, 28.7), (5.7, 26.6), (4.3, 24.9), (4.8, 22.4), (4.3, 20.3), (5.9, 18.4),
        (6.1, 16.3), (7.9, 14.6), (8.5, 12.5), (12.0, 11.0), (17.5, 6.5),
        (23.0, 10.9), (26.5, 12.4), (27.3, 14.7), (28.9, 16.2), (29.2, 18.5), (30.7, 20.2), (30.3, 22.5),
        (30.8, 24.8), (29.4, 26.8), (30.1, 28.8), (29.7, 31.0)]
JAMB_CUTS = [((6.8, 24.5), (4.3, 24.9)), ((7.2, 21.3), (4.3, 20.3)),
             ((8.3, 18.5), (6.1, 16.3)), ((10.2, 15.5), (8.5, 12.5)),
             ((24.7, 15.3), (26.5, 12.4)), ((26.6, 18.2), (28.9, 16.2)), ((27.7, 21.1), (30.7, 20.2)),
             ((28.3, 24.3), (30.8, 24.8))]
CREST_L = [(0.5, 17.6), (3.0, 15.6), (5.2, 13.8), (7.6, 12.8), (9.9, 10.9), (12.0, 10.1)]
CREST_R = [(34.5, 18.0), (32.0, 15.6), (29.8, 13.8), (27.4, 12.8), (25.1, 10.9), (23.0, 10.1)]
RIDGES = [  # straight ridges that cut the moonlit hillside into facets
    [(5.2, 13.8), (6.1, 16.3)], [(5.9, 18.4), (1.6, 20.9)], [(4.8, 22.4), (1.0, 24.3)],
    [(5.7, 26.6), (3.4, 29.0)], [(29.8, 13.8), (28.9, 16.2)], [(29.2, 18.5), (33.4, 20.9)],
    [(30.3, 22.5), (34.0, 24.0)], [(29.4, 26.8), (31.6, 29.0)],
]
SHADE = {1, 4, 6}                              # hillside facets in shadow (the rest are moonlit)

# ---------------------------------------------------------------------------
# the web: its spokes run out to the rock all round the top; across the two lower corners
# of the cave, straight frame threads hold it, and the corners beyond them are open
# ---------------------------------------------------------------------------
SPOKES = np.arange(0, 360, 22.5)
FRAME_R = {a: 12.0 for a in SPOKES}
FRAME_R.update({112.5: 8.5, 135.0: 7.15, 157.5: 9.5, 180.0: 9.7, 202.5: 9.5, 225.0: 7.15, 247.5: 8.5})


def spear(base, tip, L=2.4, W=1.15):
    base, tip = np.asarray(base, float), np.asarray(tip, float)
    u = (tip - base) / np.linalg.norm(tip - base)
    n = np.array([-u[1], u[0]])
    h0 = tip - u * L
    P = lambda x, y: tuple(h0 + n * x + u * y)
    shaft = Polygon([base - n * 0.14, h0 + u * 0.3 - n * 0.14, h0 + u * 0.3 + n * 0.14, base + n * 0.14])
    head = Polygon([P(0, L), P(W / 2, 0.3 * L), P(0.22, 0.0), P(-0.22, 0.0), P(-W / 2, 0.3 * L)])
    return shaft, head


def torch(base, top, lean=-0.4):
    """A soldier's torch: a pole, a dark wrapped head, and a flame streaming as he walks."""
    base, top = np.asarray(base, float), np.asarray(top, float)
    u = (top - base) / np.linalg.norm(top - base)
    n = np.array([-u[1], u[0]])
    h0 = top - u * 0.95
    shaft = Polygon([base - n * 0.14, h0 + u * 0.1 - n * 0.14, h0 + u * 0.1 + n * 0.14, base + n * 0.14])
    head = Polygon([h0 - n * 0.36, top - n * 0.55, top + n * 0.55, h0 + n * 0.36])
    P = lambda x, y: tuple(top + n * (x + lean * (y / 3.6) ** 2) + u * y)
    flame = Polygon(catmull([P(-0.5, 0.0), P(-0.95, 0.65), P(-1.05, 1.35), P(-0.8, 2.05), P(-0.95, 2.75),
                             P(-0.45, 2.35), P(-0.22, 3.0), P(0.08, 4.0), P(0.38, 2.85), P(0.8, 1.95),
                             P(1.0, 1.15), P(0.88, 0.45), P(0.5, 0.0)], closed=True, n=6)).buffer(0)
    tongue = LineString(catmull([P(0.15, 0.35), P(0.05, 1.4), P(-0.05, 2.5)], n=8))
    return shaft, head, flame, tongue, np.array(P(0, 1.5))


def build(style):
    sp = make_spider(HUB, S)
    rim = Point(*C0).buffer(RIM, 256)
    eyes = unary_union(sp["eye_discs"])

    # ------------------------------------------------------------------ rock
    hill = Polygon(CREST_L + [(17.5, 6.0)] + CREST_R[::-1] + [(34.5, 40), (0.5, 40)]).buffer(0)
    mouth = Polygon(MOUTH).buffer(0)
    jamb_poly = Polygon(JAMB).buffer(0)
    jamb = jamb_poly.intersection(hill).difference(mouth)
    side = hill.difference(jamb_poly)
    jamb_pcs = [f for f in polygonize(unary_union([jamb.boundary] + [LineString(c) for c in JAMB_CUTS]))
                if f.area > 0.05 and jamb.contains(f.representative_point())]
    facets = [f for f in polygonize(unary_union([side.boundary] + [LineString(r) for r in RIDGES]))
              if f.area > 0.05 and side.contains(f.representative_point())]

    # ------------------------------------------------------------------ the web
    feet = {round((sgn * LEG_ANGLES[name]) % 360, 2): np.array(tip) for name, sgn, tip in sp["feet"]}
    frame_pts = [tuple(HUB + dirv(a) * FRAME_R[a]) for a in SPOKES]
    frame = Polygon(frame_pts).buffer(0)
    web = frame.intersection(mouth)
    # the spiral starts where it disappears under her right front leg
    hit = sp["legs"][0].exterior.intersection(Point(*HUB).buffer(R0, 256).exterior)
    TH0 = max(ang_of(np.array(g.coords[0])) for g in getattr(hit, "geoms", [hit])) - 0.3

    # a spiral thread runs spoke to spoke; a thread that would come too close to the frame, the
    # collar or the floor is left out (real webs leave a margin of bare spokes round the spiral)
    keep = (web.buffer(-0.45).difference(Point(*HOLE).buffer(COLLAR_R + 0.6, 128))
            .difference(box(0, Y_T - 0.5, 35, 40)))

    sil = unary_union(sp["parts"])
    foot_r = {a: np.linalg.norm(p - HUB) for a, p in feet.items()}
    leg_cl = {}
    for (name, sgn, tip), cl in zip(sp["feet"], sp["leg_lines"]):
        leg_cl[round((sgn * LEG_ANGLES[name]) % 360, 2)] = cl

    def sil_exit(a):
        """How far out spoke a finally leaves her outline (0 if it never meets her)."""
        hit = LineString([HUB, HUB + dirv(a) * 9.0]).intersection(sil.boundary)
        pts = [np.array(g.coords[0]) for g in getattr(hit, "geoms", [hit]) if not g.is_empty]
        return max((np.linalg.norm(q - HUB) for q in pts), default=0.0)

    exit_r = {round(a % 360, 2): sil_exit(a) for a in SPOKES}

    def spiral_pt(a, r):
        """Where the spiral thread at radius r is hung on spoke a, and whether that is on anything.
        Inside her reach a leg is the spoke: the thread is hung on the leg itself (the kink is hidden
        under it). A free spoke is drawn only from where it finally leaves her outline."""
        k = round(a % 360, 2)
        if k in foot_r and r < foot_r[k]:
            hit = leg_cl[k].intersection(Point(*HUB).buffer(r, 256).exterior)
            pts = [np.array(g.coords[0]) for g in getattr(hit, "geoms", [hit]) if not g.is_empty]
            if pts:
                return max(pts, key=lambda q: leg_cl[k].project(Point(*q))), True
            return HUB + dirv(a) * r, False
        p = HUB + dirv(a) * r
        ex = exit_r.get(k, 0.0)
        return p, (k in foot_r or ex < HALO_R or r >= ex + 1.5 or sil.buffer(-0.05).contains(Point(*p)))

    def web_leads():
        out = []
        angs = [TH0] + [a for a in np.arange(0, 3600, 22.5) if a > TH0]
        pts = [(a, R0 + PITCH * (a - TH0) / 360) for a in angs]
        pts = [p for p in pts if p[1] < 12]
        line, first_r = [], {}
        for (a0, ra), (a1, rb) in zip(pts[:-1], pts[1:]):
            (pa, oka), (pb, okb) = spiral_pt(a0, ra), spiral_pt(a1, rb)
            sag = HUB + ((pa + pb) / 2 - HUB) * 0.95
            seg = LineString(catmull([tuple(pa), tuple(sag), tuple(pb)], n=6))
            if keep.contains(seg) and oka and okb:
                line += list(seg.coords) if not line else list(seg.coords)[1:]
                for a, r in ((a0, ra), (a1, rb)):
                    k = round(a % 360, 2)
                    if not sil.contains(Point(*(HUB + dirv(a) * r))):
                        first_r[k] = min(first_r.get(k, 99), r)
            else:
                if len(line) > 1:
                    out.append(LineString(line))
                line = []
        if len(line) > 1:
            out.append(LineString(line))
        for a, fp in zip(SPOKES, frame_pts):
            k = round(a % 360, 2)
            if k in feet:
                r0 = foot_r[k] + 0.07                             # a leg's spoke starts at her foot
            elif k in first_r:
                r0 = min(first_r[k] - 0.02, max(exit_r[k], 0.0) if exit_r[k] > HALO_R else first_r[k] - 0.02)
            elif exit_r[k] > HALO_R:
                r0 = exit_r[k] - 0.02                             # where it leaves her outline
            else:
                r0 = 0.0                                          # behind the halo, to her body
            out.append(LineString([HUB + dirv(a) * r0, fp]))
        # every thread ends exactly on her outline where it passes under her
        return [g for l in out for g in flat(l.difference(sil)) if g.length > 0.05]

    # ------------------------------------------------------------------ the soldiers on the crest
    soldiers, flames, tongues = [], [], []
    for base, tip in [((5.3, 16.0), (5.05, 9.75)), ((29.6, 15.5), (30.0, 9.85))]:
        sh, hd = spear(base, tip)
        soldiers += [(sh, "shaft"), (hd, "steel")]
    for base, top, lean in [((7.7, 15.0), (7.75, 10.9), -0.5), ((26.7, 14.5), (26.6, 10.1), -0.5)]:
        sh, hd, fl, tg, fc = torch(base, top, lean)
        soldiers += [(sh, "shaft"), (hd, "torch_head"), (fl, "flame")]
        flames.append(fc)
        tongues.append(tg)

    # ------------------------------------------------------------------ inside the cave
    # the donkey, in profile behind the floor's edge: a long head lowered, nose down, one tall ear
    # with a dark tip, a pale muzzle
    donkey_head = smooth([(7.75, 31.0), (7.8, 29.0), (8.35, 27.55), (9.2, 27.0), (10.1, 27.05), (11.1, 27.6),
                          (12.0, 28.25), (12.55, 28.9), (12.7, 29.6), (12.55, 30.7), (11.0, 30.8),
                          (10.0, 30.8), (9.3, 31.0)], n=8)
    muzzle_cut = LineString(catmull([(11.55, 27.5), (11.2, 28.8), (11.4, 30.9)], n=8))
    muzzle = donkey_head.intersection(Polygon(list(muzzle_cut.coords) + [(14, 31), (14, 27)]).buffer(0))

    def ear(base, tip, w):
        base, tip = np.asarray(base, float), np.asarray(tip, float)
        u = (tip - base) / np.linalg.norm(tip - base)
        n = np.array([-u[1], u[0]])
        L = np.linalg.norm(tip - base)
        shape = smooth([tuple(base - n * w * 0.4), tuple(base + u * L * 0.45 - n * w / 2), tuple(tip),
                        tuple(base + u * L * 0.45 + n * w / 2), tuple(base + n * w * 0.4)], n=8)
        cut = LineString([base + u * L * 0.5 - n * 2, base + u * L * 0.5 + n * 2])
        tip_pc = shape.intersection(Polygon([tuple(base + u * L * 0.5 - n * 2), tuple(base + u * L * 0.5 + n * 2),
                                             tuple(tip + u + n * 2), tuple(tip + u - n * 2)]))
        inner = LineString([tuple(base + u * L * 0.15), tuple(base + u * L * 0.6)])
        return shape, cut, tip_pc, inner

    near = ear((8.75, 27.6), (8.15, 24.25), 1.3)
    far = ear((10.3, 27.3), (9.0, 25.5), 1.05)                    # the far ear, just behind the near one
    donkey = unary_union([donkey_head, near[0], far[0]])
    ear_tips = near[2]
    donkey_leads = (flat(near[0].exterior.difference(donkey_head.buffer(-0.02))) + [near[1]]
                    + flat(far[0].exterior.difference(donkey_head.buffer(-0.02)).difference(near[0].buffer(-0.02)))
                    + halves(donkey_head.exterior.coords) + [muzzle_cut])
    inner_ears = [near[3]] + [
        LineString(catmull([(12.15, 28.85), (12.3, 29.05), (12.35, 29.3)], n=5)),       # nostril
        LineString(catmull([(11.85, 29.95), (12.15, 29.88), (12.45, 29.78)], n=5)),     # mouth
        LineString([(8.1, 27.9), (7.85, 28.4)]), LineString([(7.95, 28.75), (7.8, 29.2)])]   # mane
    lx, ly = LAMP
    lamp = smooth([(lx - 1.35, Y_T + 0.05), (lx - 1.4, ly + 0.1), (lx - 0.6, ly - 0.25), (lx + 0.55, ly - 0.25),
                   (lx + 1.45, ly - 0.55), (lx + 1.35, ly + 0.05), (lx + 0.7, Y_T + 0.05)], n=6)
    lamp_flame = smooth([(lx + 0.8, ly - 0.45), (lx + 1.6, ly - 1.25), (lx + 1.25, ly - 2.6),
                         (lx + 0.55, ly - 1.25)], n=6)
    glow_c = np.array([lx + 1.1, ly - 1.2])
    inside = mouth.difference(frame)

    # ------------------------------------------------------------------ the subject
    # Prudentia, plus the donkey and the lamp (they sit in the cave's lower corners, behind the floor's
    # edge, and touch the ring only along short arcs there: with her front feet at the collar they pin
    # the placement). The floor itself is scenery, so it meets the ring with a single lead.
    above_floor = rim.intersection(box(0, 0, 35, Y_T)).difference(frame)
    donkey_s = snap(donkey.intersection(above_floor))
    lamp_s = snap(lamp.intersection(above_floor))
    parts = [donkey_s, lamp_s] + [snap(p) for p in sp["parts"]]
    leads = list(sp["leads"]) + donkey_leads

    def role_of(pt, pane):
        if donkey_s.buffer(0.02).contains(pt):
            if ear_tips.contains(pt):
                return "ear_tip"
            if muzzle.contains(pt):
                return "muzzle"
            return "donkey"
        if lamp_s.buffer(0.02).contains(pt):
            return "lamp"
        if sp["cross"].contains(pt) or eyes.contains(pt):
            return "clear"
        if sp["ceph"].buffer(0.02).contains(pt):
            return "ceph"
        return "abdomen"

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = [{"poly": Point(*hc).buffer(40), "role": "night"}]
        for g, role in soldiers:
            regs.append({"poly": T(snap(g)), "role": role})
        for i, f in enumerate(facets):
            regs.append({"poly": T(snap(f)), "role": "rock_shade" if i in SHADE else "rock_lit"})
        for i, f in enumerate(jamb_pcs):
            regs.append({"poly": T(snap(f)), "role": "jamb" if i % 2 else "jamb2"})
        regs.append({"poly": T(snap(mouth)), "role": "cave"})
        regs.append({"poly": T(snap(web)), "role": "web", "leads": [T(l) for l in web_leads()]})
        regs.append({"poly": T(snap(lamp_flame)), "role": "lamp_flame"})
        regs.append({"poly": T(box(-1, Y_T, 36, 40)), "role": "threshold"})       # the cave floor
        return regs

    # ------------------------------------------------------------------ textures (mm)
    def hatch(reg, pitch, angle):
        return tex_hatch(reg, pitch, angle) if not reg.is_empty else []

    def stipple(pane, pitch=0.62, r=0.055):
        reg = pane.buffer(-0.25)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(abs(x0 * 100 + y0 * 37)))
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, pitch)):
            for x in np.arange(x0 + 0.3 + (0.36 if j % 2 else 0), x1, pitch * 1.16):
                p = Point(*(np.array([x, y]) + rng.uniform(-0.17, 0.17, 2)))
                if reg.contains(p):
                    out.append(LineString(p.buffer(r, 6).exterior.coords))
        return out

    def t_rock_shade(pane, ctx):
        return hatch(pane, 0.4, 55 if pane.centroid.x < 17.5 else 125)

    def t_jamb(pane, ctx):
        return hatch(pane, 0.34, 45) + hatch(pane, 0.34, -45)

    def t_jamb2(pane, ctx):
        return hatch(pane, 0.3, 65 if pane.centroid.x < 17.5 else 115)

    star_rng = np.random.default_rng(7)

    def star(c, r):
        pts = []
        for i in range(8):
            a = np.radians(-90 + i * 45)
            rr = r if i % 2 == 0 else r * 0.32
            pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
        return Polygon(pts)

    def t_night(pane, ctx):
        """Dark glass with a few small clear stars; round each torch the dark gives way to its glow."""
        reg = pane.buffer(-0.08)
        out = []
        fl = [ctx.Tp(f) for f in flames]
        lit = unary_union([Point(*f).buffer(2.6, 64) for f in fl])
        for f in fl:
            near = reg.intersection(Point(*f).buffer(2.6, 64))
            if not near.is_empty:
                out += tex_rings(near, f, 0.42)
        reg = reg.difference(lit)
        holes = []
        inner = pane.buffer(-0.5).difference(lit.buffer(0.3))
        if not inner.is_empty:
            x0, y0, x1, y1 = inner.bounds
            for _ in range(60):
                p = np.array([star_rng.uniform(x0, x1), star_rng.uniform(y0, y1)])
                s = star(p, 0.42)
                if inner.contains(s) and all(np.linalg.norm(p - q) > 1.8 for q, _ in holes):
                    holes.append((p, s))
            out += [s.exterior for _, s in holes]
            if holes:
                reg = reg.difference(unary_union([s.buffer(0.15, join_style="mitre") for _, s in holes]))
        return out + hatch(reg, 0.36, 45) + hatch(reg, 0.36, -45)

    def t_cave(pane, ctx):
        """The dark inside of the cave; round the lamp, its glow."""
        g = ctx.Tp(glow_c)
        lit = Point(*g).buffer(3.4, 64)
        reg = pane.buffer(-0.08)
        near = reg.intersection(lit)
        out = tex_rings(near, g, 0.42) if not near.is_empty else []
        rest = reg.difference(lit)
        return out + hatch(rest, 0.34, 45) + hatch(rest, 0.34, -45)

    return Subject(
        name="prudentia-spider",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=sp["eyes"] + [((9.7, 27.95), 0.2)],
        details=sp["details"] + inner_ears,
        halo=(tuple(HUB), HALO_R),
        scenery=scenery,
        sky_rays=0,
        textures={"rock_lit": lambda p, c: stipple(p), "rock_shade": t_rock_shade, "jamb": t_jamb,
                  "jamb2": t_jamb2, "web": lambda p, c: [], "night": t_night, "cave": t_cave,
                  "ceph": lambda p, c: [], "abdomen": lambda p, c: tex_dots(p, 0.5, 0.08),
                  "threshold": lambda p, c: tex_dots(p, 0.7, 0.06), "flame": lambda p, c: tex_dots(p, 0.42, 0.075, inset=0.16),
                  "torch_head": lambda p, c: tex_hatch(p, 0.3, 45, inset=0.05) + tex_hatch(p, 0.3, -45, inset=0.05),
                  "flame_core": lambda p, c: tex_hatch(p, 0.34, 90, inset=0.05), "steel": lambda p, c: [],
                  "shaft": lambda p, c: solid(p), "donkey": lambda p, c: tex_hatch(p, 0.38, 70, inset=0.1), "muzzle": lambda p, c: [], "ear_tip": lambda p, c: solid(p),
                  "lamp": lambda p, c: tex_hatch(p, 0.3, 0, inset=0.05), "lamp_flame": lambda p, c: []},
    )
