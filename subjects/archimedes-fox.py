"""Archimedes the arctic fox - in the lions' den with Daniel.

A geometer of the far north who wandered south looking for a perfect circle,
and found one in the mouth of a Babylonian lions' den. Thrown in with Daniel,
he spent the night explaining the area of a circle to the lions until they all
fell asleep.

Inside the den: faceted rock walls curve round both sides like an arch; the
hole is the den's opening to the sky and its light pours down onto the fox.
Archimedes sits upright in the middle, haloed, his big plush tail wrapped round
his feet. Two lions sleep on either side, a little further back (heraldic
'lion dormant': face turned to us, chin on the paws, eyes closed), their manes
rings of radiating petals and a Romanesque whorl on each haunch. On a flagstone
in front of him: a circle with its radius and an inscribed square (Archimedes'
squeeze), scratched in the dust.

The lowest parts (fox's tail, lions' rumps) follow a circle of radius RIM about
the medallion centre, so they sit snugly on the rim and leave no sliver of
floor or rock between them and the ring.

Design units are roughly mm on the medallion (the builder still scales and
places the group). Y points down.
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, substring, unary_union

from medallion_lib import Subject, catmull, curve, flat

DIAG = ((24.5, 28.3), 1.12)   # the circle scratched on the floor: centre, radius
MID = 17.5          # the scene is symmetric about this line (the lions mirror)
C0 = np.array([17.5, 17.5])
RIM = 14.86         # design-unit radius the lowest parts follow, so they sit snugly on the rim
Y_F = 23.6          # back edge of the den floor


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def mirror(g):
    return affinity.scale(g, -1, 1, origin=(MID, 0))


# ---------------------------------------------------------------------------
# Archimedes: arctic fox sitting upright, side view facing right
# ---------------------------------------------------------------------------
# centre line of the tail, for the fur strokes
TAIL_C = [(14.0, 29.6), (14.6, 30.5), (15.9, 31.0), (17.6, 31.05), (19.4, 30.85), (20.7, 30.1), (21.3, 29.2)]


def fox():
    body = smooth([
        (17.2, 17.6), (18.3, 17.75), (19.0, 18.2), (20.0, 18.7), (21.3, 19.15),    # crown -> stop -> bridge -> nose
        (21.2, 19.55), (20.1, 19.8), (19.4, 20.0), (18.7, 20.4),                    # under the muzzle -> chin -> jaw
        (18.25, 21.15), (18.85, 21.55), (19.55, 22.7), (19.85, 24.0), (19.55, 25.4),   # jowl tuft -> fluffy chest
        (19.3, 26.6), (19.35, 28.4), (19.7, 29.3), (19.3, 29.65), (15.2, 29.75),    # forelegs -> paws -> base
        (14.0, 28.8), (13.75, 26.9), (14.15, 24.6), (14.9, 22.6), (15.55, 20.9), (15.9, 19.3), (16.4, 18.2),
    ], n=20)
    ear_near = smooth([(16.3, 18.3), (16.3, 17.3), (16.6, 16.55), (17.1, 16.65), (17.7, 17.6)], n=8)
    ear_far = smooth([(17.6, 17.7), (17.75, 16.9), (18.15, 16.45), (18.5, 16.8), (18.4, 17.9)], n=8).difference(ear_near)
    # the big plush tail, wrapped round the front of the feet; its underside follows the rim
    tail = smooth([(20.9, 28.4), (20.3, 29.0), (19.4, 29.75), (17.5, 30.0), (16.0, 29.9), (14.9, 29.5),
                   (14.2, 28.9), (13.65, 29.5), (13.75, 30.6), (14.35, 31.55), (15.2, 32.12), (16.4, 32.3),
                   (17.5, 32.34), (18.6, 32.3), (19.8, 32.12), (20.9, 31.5), (21.75, 30.4), (22.0, 29.25),
                   (21.6, 28.5)], n=12)
    torso = body.difference(tail)
    leads = [
        curve([(14.2, 24.6), (15.6, 25.0), (16.6, 26.4), (16.8, 28.2), (16.6, 30.0)], n=20).intersection(torso),  # haunch
        curve([(19.7, 25.0), (18.5, 25.9), (18.2, 27.8), (18.3, 30.0)], n=16).intersection(torso),            # foreleg
        curve([(15.7, 19.9), (16.5, 20.7), (17.5, 21.2), (18.4, 21.2)], n=16),                 # ruff under the head
        ear_far.exterior, ear_near.exterior, tail.exterior,
        curve([(19.3, 32.6), (20.0, 30.6), (19.6, 29.0)], n=10),                               # the tail's tip
    ]
    sil = unary_union([body, ear_far, ear_near, tail])
    tip = tail.difference(Polygon(list(curve([(19.3, 32.6), (20.0, 30.6), (19.6, 29.0)], n=10).coords) + [(10, 26), (10, 34)]).buffer(0))
    return dict(sil=sil, body=body, ears=ear_far.union(ear_near), tail=tail, tip=tip, leads=leads,
                eyes=[((19.15, 18.75), 0.23), ((21.15, 19.33), 0.27)],
                details=[curve([(20.9, 19.68), (20.2, 19.82), (19.7, 19.82)], n=6),       # mouth
                         curve([(18.95, 18.68), (18.5, 18.5), (18.15, 18.48)], n=6),      # eye line, swept back
                         curve([(16.78, 16.95), (16.78, 17.5), (17.05, 17.9)], n=6)])     # inner ear


# ---------------------------------------------------------------------------
# a sleeping lion (lion dormant, face turned to us), left side, lying on the floor
# facing in toward the fox; his mane is a ring of petals round the face
# ---------------------------------------------------------------------------
NP = 10                    # mane petals


def lion():
    Fc = np.array([10.0, 22.55])                    # face centre = mane centre
    X, Y = Fc
    th = np.linspace(0, 2 * np.pi, 721)[:-1]
    ph = np.pi / 2                                  # a petal tip straight down (under the paws), valleys between
    rr = 2.45 + 0.46 * np.abs(np.cos(NP * (th - ph) / 2)) ** 0.6
    mane = Polygon(np.c_[X + rr * np.cos(th), Y - 0.12 + rr * np.sin(th)]).buffer(0)
    fpts = [(0, -1.62), (1.06, -1.38), (1.5, -0.5), (1.34, 0.42), (0.88, 1.15), (0.39, 1.58), (0, 1.68)]
    fpts = fpts + [(-x, y) for x, y in fpts[-2:0:-1]]
    face = smooth([tuple(Fc + p) for p in fpts], n=10)
    # two forepaws side by side under the chin (seen from the front), the chin resting on them
    paw_l = smooth([(X - 2.05, 23.85), (X - 0.4, 23.7), (X + 0.02, 24.4), (X - 0.05, 25.1), (X - 0.3, 25.45),
                    (X - 1.75, 25.5), (X - 2.15, 24.9)], n=8)
    paw_r = affinity.scale(paw_l, -1, 1, origin=(X, 0))
    paws = paw_l.union(paw_r)
    # the rump curls round against the rim (no sliver of rock or floor is left between them)
    body = smooth([(9.0, 20.6), (7.6, 20.75), (6.3, 20.4), (5.1, 20.1), (4.0, 20.5), (3.4, 21.25),
                   (3.29, 21.84), (3.72, 23.07), (4.26, 24.25), (4.7, 24.85), (5.3, 25.05), (7.0, 25.05),
                   (7.9, 25.0), (8.4, 24.7), (8.9, 24.2)], n=12)
    hind = smooth([(4.8, 24.2), (5.9, 23.75), (7.0, 23.8), (7.7, 24.2), (7.6, 24.85), (6.5, 25.05), (5.0, 24.9)], n=8)
    mane_vis = mane.difference(face).difference(paws)
    petal = []
    for i in range(NP):
        a = ph + (2 * i + 1) * np.pi / NP
        d = np.array([np.cos(a), np.sin(a)])
        petal.append(LineString([Fc + d * 0.5, Fc + d * 3.4]).intersection(mane_vis))
    leads = petal + [face.exterior, paw_l.exterior.difference(face), paw_r.exterior.difference(face),
                     mane.exterior.difference(paws.union(face)), hind.exterior.difference(mane)]
    sil = unary_union([mane, face, paws, body, hind])
    details = [
        curve([(X - 0.92, Y - 0.37), (X - 0.6, Y - 0.14), (X - 0.28, Y - 0.37)], n=6),     # closed eyes
        curve([(X + 0.28, Y - 0.37), (X + 0.6, Y - 0.14), (X + 0.92, Y - 0.37)], n=6),
        LineString([(X - 0.2, Y - 0.5), (X - 0.26, Y + 0.23)]),                         # long nose bridge
        LineString([(X + 0.2, Y - 0.5), (X + 0.26, Y + 0.23)]),
        LineString([(X, Y + 0.5), (X, Y + 0.87)]),                                      # mouth
        curve([(X - 0.5, Y + 0.97), (X - 0.23, Y + 1.06), (X, Y + 0.87)], n=6),
        curve([(X + 0.5, Y + 0.97), (X + 0.23, Y + 1.06), (X, Y + 0.87)], n=6),
        LineString([(X - 1.4, 25.0), (X - 1.4, 25.42)]), LineString([(X - 0.8, 25.0), (X - 0.8, 25.45)]),  # toes
        LineString([(X + 1.4, 25.0), (X + 1.4, 25.42)]), LineString([(X + 0.8, 25.0), (X + 0.8, 25.45)]),
        LineString([(7.15, 24.2), (7.55, 24.25)]), LineString([(7.15, 24.6), (7.55, 24.6)]),      # hind toes
    ]
    haunch = body.difference(hind).difference(mane)
    return dict(sil=sil, mane=mane_vis, head=face, paws=paws.union(hind.difference(mane)), body=haunch,
                hip=np.array([4.9, 22.6]),
                M=Fc, leads=leads, details=details, eyes=[((X, Y + 0.35), 0.25)])


def xform_lion(L, fg, fp, fr=1.0):
    R = {}
    for k_, v in L.items():
        if k_ in ("leads", "details"):
            R[k_] = [fg(g) for g in v]
        elif k_ == "eyes":
            R[k_] = [(fp(c), r * fr) for c, r in v]
        elif k_ in ("M", "hip"):
            R[k_] = np.array(fp(v))
        else:
            R[k_] = fg(v)
    return R


def mirror_lion(L):
    return xform_lion(L, mirror, lambda p: (2 * MID - p[0], p[1]))


# ---------------------------------------------------------------------------
# the den walls: faceted rock, left side (the right is its mirror image)
# ---------------------------------------------------------------------------
# the den's mouth: a jagged edge of rock from the collar down to the floor
EDGE = [(13.2, 12.0), (10.0, 13.5), (9.7, 13.9), (7.9, 15.0), (8.4, 17.2), (7.2, 19.0), (8.6, 20.6),
        (10.6, 23.0), (11.0, Y_F)]
# rock masses: Voronoi cells round these seeds, each split by a ridge into a lit and a shadow facet
SEEDS = [(10.4, 5.9), (7.6, 7.6), (9.4, 11.4), (5.0, 10.6), (7.6, 14.2), (3.4, 14.8), (6.2, 17.6),
         (3.0, 19.0), (9.0, 22.6)]
HOLE = np.array([17.5, 8.6])


def rock_facets():
    from shapely.geometry import MultiPoint
    from shapely.ops import voronoi_diagram
    wall = Polygon(EDGE + [(-6, Y_F), (-6, -6), (12.6, -6)]).buffer(0)
    cells = voronoi_diagram(MultiPoint(SEEDS), envelope=Polygon([(-20, -20), (40, -20), (40, 50), (-20, 50)]))
    out = []
    cells = sorted([c.intersection(wall) for c in cells.geoms], key=lambda c: c.centroid.y)
    for i, cell in enumerate(cells):
        if cell.is_empty or cell.area < 0.05:
            continue
        c = np.array(cell.centroid.coords[0])
        r = c - HOLE; r /= np.linalg.norm(r)
        a = np.radians(34 if i % 2 else -22)          # ridges zig-zag, so the facets don't line up like rays
        d = np.array([r[0] * np.cos(a) - r[1] * np.sin(a), r[0] * np.sin(a) + r[1] * np.cos(a)])
        ridge = LineString([c - d * 30, c + d * 30])
        net = unary_union([cell.exterior, ridge.intersection(cell)])
        halves = [h for h in polygonize(net) if h.area > 0.01]
        nrm = np.array([-d[1], d[0]])
        for h in halves:
            hc = np.array(h.centroid.coords[0])
            # the half on the side toward the medallion's centre line faces the light
            lit = ((hc - c) @ nrm) * (nrm @ np.array([1.0, 0.0])) > 0
            out.append((h, "rock_lit" if lit else "rock_shade"))
    return out


def merge_slivers(items, avail, min_w=1.0):
    """Clip facets to what shows, then fold every visible piece thinner than min_w (mm) into the
    neighbouring piece it shares the longest edge with, so no sliver of rock is left."""
    from medallion_lib import polys
    items = [[c, r] for p, r in items for c in polys(p.intersection(avail).buffer(0)) if c.area > 0.01]
    changed = True
    while changed:
        changed = False
        for i, (p, r) in enumerate(items):
            if not p.buffer(-min_w / 2).is_empty:
                continue
            shared = [(p.buffer(0.08).intersection(q).area, j) for j, (q, _) in enumerate(items) if j != i]
            if not shared:
                continue
            a, j = max(shared)
            if a <= 1e-4:
                continue
            items[j][0] = unary_union([items[j][0], p.buffer(0.01)]).buffer(0)
            del items[i]
            changed = True
            break
    return items


def build(style):
    F = fox()
    LL = lion()
    LR = mirror_lion(LL)
    lions = [LL, LR]

    parts = [F["sil"], LL["sil"], LR["sil"]]
    leads = F["leads"] + LL["leads"] + LR["leads"]
    eyes = F["eyes"] + LL["eyes"] + LR["eyes"]
    details = F["details"] + LL["details"] + LR["details"]

    def role_of(pt, pane):
        if F["sil"].buffer(0.05).contains(pt):
            if F["tip"].contains(pt):
                return "foxtail_tip"
            if F["tail"].contains(pt):
                return "foxtail"
            if F["ears"].contains(pt) and not F["body"].contains(pt):
                return "clear"
            return "fur"
        for L in lions:
            if L["head"].contains(pt) or L["paws"].contains(pt):
                return "clear"
            if L["mane"].contains(pt):
                return "mane"
            if L["body"].contains(pt):
                return "haunch"                     # tawny haunch
            if L["sil"].buffer(0.05).contains(pt):
                return "clear"                      # pale belly
        return "clear"

    rock_regions = rock_facets()

    def scenery(ctx, fr):
        big = 200
        regs = []
        floor = Polygon([(-big, Y_F), (big, Y_F), (big, big), (-big, big)])
        V = np.array([MID, 6.0])                     # vanishing point of the floor joints
        joints = [LineString([(-big, y), (big, y)]) for y in (26.6, 29.9)]
        for x in (MID - 7.6, MID + 7.6):
            p = np.array([x, Y_F]); d = (p - V) / np.linalg.norm(p - V)
            joints.append(LineString([p, p + d * 20]))
        regs.append({"poly": ctx.T(floor), "role": "floor", "leads": [ctx.T(j) for j in joints]})
        rocks = [(ctx.T(p), role) for p, role in rock_regions] + \
                [(ctx.T(mirror(p)), role + "_r") for p, role in rock_regions]
        for p, role in merge_slivers(rocks, fr["avail"]):
            regs.append({"poly": p, "role": role})
        return regs

    def fur(pane, ctx):
        """Soft fur: a few contour strokes just inside the edge, on the side turned away from the light."""
        out = []
        shadow = -np.asarray(ctx.light)
        for depth, thresh in ((0.3, 0.25), (0.6, 0.6)):
            for ln in flat(pane.buffer(-depth)):
                c = np.asarray(ln.coords)
                if len(c) < 4:
                    continue
                area2 = np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1])     # >0: counter-clockwise (y down)
                keep = []
                for i in range(len(c) - 1):
                    t = c[i + 1] - c[i]
                    L = np.linalg.norm(t)
                    if L < 1e-9:
                        continue
                    n_out = np.array([t[1], -t[0]]) / L
                    if area2 < 0:
                        n_out = -n_out
                    keep.append((i, n_out))
                run, prev = [], None
                for i, n_out in keep:
                    if n_out @ shadow > thresh:
                        if prev is not None and run and n_out @ prev < 0.75:     # sharp turn: end the stroke
                            if len(run) > 1:
                                out.append(LineString(run))
                            run = []
                        run.append(c[i]); prev = n_out; continue
                    if len(run) > 1:
                        out.append(LineString(run + [c[i]]))
                    run = []
                if len(run) > 1:
                    out.append(LineString(run))
        # break long strokes into soft pieces
        res = []
        for l in out:
            L = l.length
            if L < 0.35:
                continue
            s0 = 0.0
            while s0 < L:
                seg = min(1.6, L - s0)
                if seg > 0.3:
                    res.append(substring(l, s0, s0 + seg))
                s0 += 2.0
        return res

    def foxtail(pane, ctx):
        """Plush tail: little strokes combed along the tail toward its tip, fanning out to the edges."""
        reg = pane.buffer(-0.18)
        c = LineString(ctx.Tp(catmull(TAIL_C, n=14)))
        out = []
        ang = np.radians(24)
        for j, sd in enumerate(np.arange(0.3, c.length, 0.5)):
            p = np.array(c.interpolate(sd).coords[0])
            q = np.array(c.interpolate(min(sd + 0.05, c.length)).coords[0])
            t = (q - p) / max(np.linalg.norm(q - p), 1e-9)
            n = np.array([-t[1], t[0]])
            for o in ((-0.8, 0.0, 0.8) if j % 2 == 0 else (-0.4, 0.4)):
                sgn = np.sign(o) if o else 0.0
                d = t * np.cos(ang * abs(sgn)) + n * sgn * np.sin(ang)
                p0 = p + n * o
                st = LineString([p0, p0 + d * 0.45])
                if any(st.distance(o2) < 0.12 for o2 in out):
                    continue
                out.append(st)
        return [o.intersection(reg) for o in out]

    def mane(pane, ctx):
        """Lion's mane: fine strands radiating from the head."""
        reg = pane.buffer(-0.1)
        L = min(lions, key=lambda L: L["sil"].distance(ctx.Tinv(pane).representative_point()))
        m = ctx.Tp(L["M"])
        out = []
        for a in np.arange(0, 2 * np.pi, np.radians(6.0)):
            d = np.array([np.cos(a), np.sin(a)])
            out.append(LineString([m, m + d * 6]).intersection(reg))
        return out

    def rock_shade(pane, ctx, flip=False):
        """Shadowed rock facet: close slanted hatching."""
        reg = pane.buffer(-0.08)
        x0, y0, x1, y1 = pane.bounds
        out = []
        sl = -0.7 if flip else 0.7
        for t in np.arange(-(y1 - y0) * 2 - 2, (x1 - x0) + (y1 - y0) * 2 + 2, 0.38):
            out.append(LineString([(x0 + t, y1), (x0 + t + sl * (y1 - y0), y0)]).intersection(reg))
        return out

    def rock_lit(pane, ctx):
        """Lit rock facet: a sparse sandstone grain of tiny stipples."""
        reg = pane.buffer(-0.25)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(abs(x0 * 100 + y0 * 37)))
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.62)):
            for x in np.arange(x0 + 0.3 + (0.36 if j % 2 else 0), x1, 0.72):
                p = Point(*(np.array([x, y]) + rng.uniform(-0.17, 0.17, 2)))
                if reg.contains(p):
                    out.append(LineString(p.buffer(0.055, 6).exterior.coords))
        return out

    def haunch(pane, ctx):
        """Lion's haunch: broken arcs of fur round the hip, so it reads round and muscular."""
        reg = pane.buffer(-0.16)
        L = min(lions, key=lambda L: L["sil"].distance(ctx.Tinv(pane).representative_point()))
        hc = ctx.Tp(L["hip"])
        out = []
        for i, r in enumerate(np.arange(0.55, 4.0, 0.42)):
            arc = Point(*hc).buffer(r, 96).exterior
            Ln = arc.length
            off = (i % 2) * 0.35
            for s0 in np.arange(off, Ln, 0.95):
                out.append(substring(arc, s0, min(s0 + 0.55, Ln)).intersection(reg))
        return out

    def floor(pane, ctx):
        """Packed earth on the flags: sparse short dashes. The flag with the diagram is left plain."""
        if pane.contains(Point(*ctx.Tp(DIAG[0]))):
            return []
        reg = pane.buffer(-0.15); x0, y0, x1, y1 = pane.bounds; out = []
        for j, y in enumerate(np.arange(y0 + 0.4, y1, 0.7)):
            x = x0 + (0.9 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 0.7, y)]).intersection(reg))
                x += 1.8
        return out

    (dx, dy), dr = DIAG
    circ = Point(dx, dy).buffer(dr, 64).exterior
    sq = [(dx + dr * np.cos(a), dy + dr * np.sin(a)) for a in np.radians([0, 90, 180, 270, 0])]
    diagram = [LineString(circ.coords), LineString(sq),
               LineString([(dx, dy), (dx + dr, dy)])]          # the radius
    details += diagram
    eyes.append(((dx, dy), 0.11))

    return Subject(
        name="archimedes-fox",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=eyes,
        halo=((18.5, 18.95), 3.75),
        avoid=[],
        scenery=scenery,
        textures={"fur": fur, "foxtail": foxtail, "foxtail_tip": lambda p, c: [],     # the tip: plain white
                  "mane": mane, "floor": floor, "haunch": haunch,
                  "rock_shade": rock_shade, "rock_shade_r": lambda p, c: rock_shade(p, c, True),
                  "rock_lit": rock_lit, "rock_lit_r": rock_lit},
    )
