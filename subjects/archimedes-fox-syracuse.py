"""Archimedes the arctic fox - the martyrdom at Syracuse (reverse of archimedes-fox).

After the lions' den, Archimedes settled at last on the beach at Syracuse, drawing
circles in the wet sand, and was martyred there in the 287th year of our Lord by a
Roman soldier who stepped on his diagrams. His last words: "Do not disturb my circles."

The scene is open and bright, unlike the cave on the front: the hole is the Sicilian
sun over a level sea, a small Doric temple stands on a faceted headland to the left,
and wet sand fills the foreground. Archimedes (the same fox as on the front: head,
ears, plush tail wrapped round his feet, halo) sits on the sand with his head bowed,
absorbed, drawing with a stick in his lifted forepaw: a circle (not quite closed yet -
the stick is still on it) with its radius and inscribed hexagon, and a sphere in a
cylinder. He does not look up. The persecutor is shown only by his huge leg in a
hobnailed caliga, laced criss-cross up the shin, striding in from beyond the rim on the
right with the sole about to come down on the circles. The crown of martyrdom comes
down from the sun in the shoulder above.

Design units are mm on the medallion. Three things pin the builder's placement at
scale ~1, offset ~0: the tail's underside and the soldier's leg follow the rim circle
(RIM), and the fox's ear tips just reach the hole collar's clearance. So the tail and
the leg sit exactly on the ring, and the scenery (drawn with ctx.T) lines up. Y points down.
"""
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, substring, unary_union

from medallion_lib import Subject, catmull, curve, flat

C0 = np.array([17.5, 17.5])
RIM = 14.70                 # radius the outermost parts follow: the ring's inner limit for the subject
Y_H = 18.6                  # sea horizon
Y_S = 21.9                  # where the wet sand begins

D1 = ((22.4, 28.0), 2.0)    # circle with radius and inscribed hexagon: centre, radius
D2 = ((26.6, 27.0), 1.0)    # sphere in a cylinder: centre, half-size


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def rim_arc(a0, a1, n=40, r=RIM):
    """Points on the rim circle from angle a0 to a1 (degrees, y down)."""
    a = np.radians(np.linspace(a0, a1, n))
    return [tuple(C0 + r * np.array([np.cos(t), np.sin(t)])) for t in a]


def rot(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


# ---------------------------------------------------------------------------
# Archimedes: the fox of the front, sitting on the sand, head bowed over his circles
# ---------------------------------------------------------------------------
# the body is the front's, moved left by DX; the head is the front's head, bowed by HEAD_BOW
# degrees about the back of the skull, which goes to HEAD_AT. The ears turn with it only by EAR_TILT.
DX = -3.6
HEAD_BOW = 34.0
HEAD_AT = np.array([15.45, 18.28])
FS = 1.05                           # the whole fox, a little larger, about FS_AT (his seat on the rim)
FS_AT = (14.0, 31.6)
EAR_TILT = 14.0
_P0 = np.array([16.4, 18.2])        # back of the skull on the front
_E0 = np.array([17.0, 18.0])        # where the ears sit on the front


def HT(p):
    return tuple(HEAD_AT + rot(HEAD_BOW) @ (np.asarray(p, float) - _P0))


def HTs(pts):
    return [HT(p) for p in pts]


def ET(pts):
    e = np.array(HT(_E0))
    return [tuple(e + rot(EAR_TILT) @ (np.asarray(p, float) - _E0)) for p in pts]


def BX(pts):
    return [(x + DX, y) for x, y in pts]


# centre line of the tail, for the fur strokes (from the root behind the haunch to the tip)
TAIL_C = [(10.4, 29.6), (11.0, 30.5), (12.3, 31.0), (14.0, 31.05), (15.8, 30.85), (17.1, 30.1), (17.7, 29.2)]
_a = np.radians(165)
STICK = [(18.25, 25.0), (D1[0][0] + D1[1] * np.cos(_a), D1[0][1] + D1[1] * np.sin(_a))]   # tip on the circle


def fox():
    body = smooth(HTs([(17.2, 17.6), (18.3, 17.75), (19.0, 18.2), (20.0, 18.7), (21.3, 19.15),   # crown -> nose
                       (21.2, 19.55), (20.1, 19.8), (19.4, 20.0), (18.7, 20.4)])                   # -> chin -> jaw
                  + [(15.6, 22.55), (16.2, 23.45), (16.6, 24.5)]                                   # throat -> chest
                  + BX([(19.55, 25.4), (19.3, 26.6), (19.35, 28.4), (19.7, 29.3), (19.3, 29.65),   # far foreleg -> paw
                        (15.2, 29.75), (14.0, 28.8), (13.75, 26.9), (14.15, 24.6), (14.9, 22.6)])  # base -> haunch -> back
                  + [(12.15, 20.85), (13.15, 19.45)]                                               # withers -> neck
                  + HTs([(15.9, 19.3), (16.4, 18.2)]), n=20)                                       # nape -> skull
    ear_near = smooth(ET([(16.3, 18.3), (16.3, 17.3), (16.6, 16.55), (17.1, 16.65), (17.7, 17.6)]), n=8)
    ear_far = smooth(ET([(17.6, 17.7), (17.75, 16.9), (18.15, 16.45), (18.5, 16.8), (18.4, 17.9)]), n=8).difference(ear_near)
    # the near forearm, lifted forward from the elbow, the paw closed round the stick
    leg = smooth([(14.45, 24.65), (15.7, 24.75), (16.9, 25.05), (17.85, 25.4), (18.5, 25.5), (19.0, 25.95),
                  (18.95, 26.6), (18.4, 26.85), (17.6, 26.5), (16.6, 26.15), (15.5, 26.15), (14.55, 25.95)], n=10)
    # the big plush tail wrapped round the front of the feet; its underside follows the rim
    under = rim_arc(119.5, 84.5, 36)
    tail = smooth(BX([(20.9, 28.9), (20.2, 29.4), (19.4, 29.85), (17.5, 30.0), (16.0, 29.9),
                      (14.9, 29.5), (14.2, 28.9), (13.65, 29.5)])
                  + under[::4] + BX([(21.75, 30.6), (21.95, 29.6), (21.6, 28.95)]), n=10)
    tip_cut = curve(BX([(19.3, 32.6), (20.0, 30.6), (19.6, 29.0)]), n=10)
    sc = lambda g: affinity.scale(g, FS, FS, origin=FS_AT)
    scp = lambda p: tuple(np.asarray(FS_AT) + FS * (np.asarray(p, float) - FS_AT))
    rimdisc = Point(*C0).buffer(RIM, 256)
    body, ear_near, ear_far, leg, tip_cut = map(sc, (body, ear_near, ear_far, leg, tip_cut))
    tail = sc(tail).intersection(rimdisc)
    stick = LineString([scp(STICK[0]), STICK[1]]).buffer(0.185, cap_style="round")   # etches as one solid stroke
    torso = body.difference(tail)
    leads = [
        sc(curve(BX([(14.2, 24.6), (15.6, 25.0), (16.6, 26.4), (16.8, 28.2), (16.6, 30.0)]), n=20)).intersection(torso),
        sc(curve(BX([(19.7, 25.0), (18.5, 25.9), (18.2, 27.8), (18.3, 30.0)]), n=16)).intersection(torso.difference(leg)),
        sc(curve([(12.6, 19.9), (13.6, 20.75), (14.7, 21.3), (15.9, 21.45)], n=12)),                 # ruff under the head
        ear_far.exterior, ear_near.exterior, tail.exterior, leg.exterior.difference(stick.buffer(0.02)),
        tip_cut,
    ]
    sil = unary_union([body, ear_far, ear_near, tail, leg, stick])
    tip = tail.difference(Polygon(list(tip_cut.coords) + [(5, 26), (5, 34)]).buffer(0))
    return dict(sil=sil, body=body, ears=ear_far.union(ear_near), tail=tail, tip=tip, leg=leg, stick=stick,
                leads=leads,
                eyes=[(scp(HT((19.15, 18.75))), 0.24), (scp(HT((21.15, 19.33))), 0.28)],
                details=[sc(curve(HTs([(20.9, 19.68), (20.2, 19.82), (19.7, 19.82)]), n=6)),        # mouth
                         sc(curve(HTs([(18.95, 18.68), (18.5, 18.5), (18.15, 18.48)]), n=6)),       # eye line
                         sc(curve(ET([(16.78, 16.95), (16.78, 17.5), (17.05, 17.9)]), n=6))],       # inner ear
                halo=(scp((16.75, 19.25)), 4.45))


# ---------------------------------------------------------------------------
# the Roman soldier: only his leg and hobnailed caliga, striding in from beyond the rim on the right
# ---------------------------------------------------------------------------
_HEEL = np.array([29.0, 23.85])
_U = np.array([-7.8, 1.0]) / np.hypot(7.8, 1.0)       # along the sole, toward the toe (tipped a little toe-down)
_N = np.array([-_U[1], _U[0]])                       # up from the sole (y points down)
_A = np.array([27.0, 20.2])                          # the ankle
_D = np.array([0.64, -0.77])                        # up the leg, toward the knee (beyond the rim, upper right)
_D = _D / np.linalg.norm(_D)
_W = np.array([_D[1], -_D[0]])                       # across the leg, toward the shin (front)


def FP(s, h):
    """A point s mm along the sole from the heel toward the toe, h mm above the sole's bottom."""
    return tuple(_HEEL + _U * s + _N * h)


def LP(t, w):
    """A point t mm up the leg from the ankle, w mm toward the shin (negative: toward the calf)."""
    return tuple(_A + _D * t + _W * w)


def caliga():
    """The soldier's leg and caliga as ONE outline: heel -> sole -> toes -> instep -> shin, and back down the calf.
    The leg strides in from beyond the rim at the right."""
    shoe = smooth([FP(0.3, 0.0), FP(2.5, -0.12), FP(5.4, -0.08), FP(7.15, 0.1), FP(7.95, 0.42), FP(8.15, 0.95),  # sole -> toe
                   FP(7.85, 1.65), FP(6.7, 2.1), FP(4.9, 2.75), FP(3.6, 3.6), FP(2.6, 4.4),                      # toes -> instep
                   LP(1.0, 1.25), LP(4.0, 1.4), LP(8.0, 1.55), LP(13.0, 1.7), LP(13.0, -2.0),                    # shin
                   LP(9.0, -3.0), LP(5.5, -3.2), LP(4.3, -2.75), LP(3.0, -1.95), LP(1.2, -1.2),                  # calf -> Achilles
                   FP(-0.3, 1.8), FP(-0.15, 0.55)], n=12)
    shoe = shoe.intersection(Point(*C0).buffer(RIM, 256))
    # hobnails: little studs along the bottom of the sole
    nails = [Point(*FP(s_, -0.02)).buffer(0.3, 16) for s_ in np.arange(0.8, 7.4, 1.2)]
    shoe = unary_union([shoe] + nails).buffer(0)
    sole_line = curve([FP(-1.0, 0.85), FP(2.5, 0.75), FP(5.5, 0.78), FP(7.3, 0.92), FP(9.0, 1.2)], n=12)
    sole = Polygon(list(sole_line.coords) + [FP(9, -2), FP(-1, -2)]).buffer(0).intersection(shoe)

    SW = 0.25                     # strap width: its two leads merge into one solid black strap
    leads, straps = [sole_line], []
    # the laces, criss-crossed up the shin to beyond the rim; each turn sits on the leg's outline
    def edge(t, side):
        ray = LineString([LP(t, 0), LP(t, 6 * side)])
        hit = ray.intersection(shoe.exterior)
        pts = [np.array(g.coords[0]) for g in getattr(hit, "geoms", [hit]) if not g.is_empty]
        if not pts:
            return np.array(LP(t, 3.0 * side))
        p = min(pts, key=lambda q: np.linalg.norm(q - np.array(LP(t, 0))))
        return p + (p - np.array(LP(t, 0))) / np.linalg.norm(p - np.array(LP(t, 0))) * 0.05
    for ph in (0, 1):
        zz = [tuple(edge(0.7 + 2.4 * i, 1 if (i + ph) % 2 else -1)) for i in range(1 - ph, 6)]
        band = LineString(zz).buffer(SW / 2, cap_style="flat", join_style="mitre", mitre_limit=4)
        leads.append(band.exterior)
        straps.append(band)
    # two straps over the foot, from the sole up over the instep toward the ankle, and one round the heel
    for s0, s1 in ((4.3, 3.7), (6.1, 5.6)):
        c = [FP(s0, 0.5), FP(s0 - 0.05, 2.0), FP(s1, 4.4), FP(s1 - 0.2, 5.6)]
        straps.append(LineString(catmull(c, n=10)).buffer(SW / 2, cap_style="flat"))
    straps.append(LineString(catmull([FP(-1.0, 2.45), FP(0.25, 2.25), FP(1.3, 1.7), FP(2.1, 0.5)], n=10))
                  .buffer(SW / 2, cap_style="flat"))
    leads += [g.exterior for g in straps[-3:]]
    straps = unary_union(straps).intersection(shoe).difference(sole)
    # bare toes in front of the last strap: the toenail and the line between the big toe and the next
    toes = [curve([FP(7.55, 1.05), FP(7.8, 1.25), FP(7.85, 1.5)], n=6),
            curve([FP(7.05, 0.95), FP(7.15, 1.45), FP(7.0, 1.85)], n=6)]
    return dict(sil=shoe, sole=sole, leads=leads, straps=straps, details=toes)


# ---------------------------------------------------------------------------
# the crown of martyrdom, coming down from the sun in the shoulder above the soldier's leg
# ---------------------------------------------------------------------------
CROWN = {"center": (28.0, 12.25), "scale": 0.26, "rot_deg": -22.0}


def crown():
    CC, CS = np.array(CROWN["center"]), CROWN["scale"]
    R = rot(CROWN["rot_deg"])
    cv = lambda pts: [tuple(CC + CS * (R @ np.array(p, float))) for p in pts]
    band = Polygon(catmull(cv([(-6.2, 0.0), (0, 0.6), (6.2, 0.0), (6.0, 3.6), (0, 4.4), (-6.0, 3.6)]), closed=True)).buffer(0)
    points = Polygon(cv([(-6.2, 0.4), (-7.4, -6.2), (-3.4, -2.2), (0, -8.2), (3.4, -2.2), (7.4, -6.2), (6.2, 0.4), (0, 1.0)])).buffer(0)
    pearls = [Point(*cv([q])[0]).buffer(1.35 * CS, 32) for q in [(-7.4, -6.6), (0, -8.8), (7.4, -6.6)]]
    sil = unary_union([band, points] + pearls).buffer(0.05).buffer(-0.05)
    jewels = [(cv([q])[0], 0.2 * CS / 0.3) for q in [(-3.4, 2.2), (0, 2.6), (3.4, 2.2)]]
    return dict(sil=sil, band=band, pearls=pearls, leads=[band.exterior] + [p.exterior for p in pearls], jewels=jewels,
                axis=LineString(cv([(0, 4.4), (0, -9.0)])))


# ---------------------------------------------------------------------------
# the diagrams in the sand
# ---------------------------------------------------------------------------
def diagrams():
    (cx, cy), r = D1
    # the circle is still being drawn: it runs round from the stick's tip and stops a little short of it
    a = np.radians(np.linspace(165, 165 + 335, 160))
    circ = LineString(np.c_[cx + r * np.cos(a), cy + r * np.sin(a)])
    hexa = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.radians(np.arange(0, 361, 60) + 30)]
    rad = LineString([(cx, cy), (cx + r * np.cos(np.radians(-30)), cy + r * np.sin(np.radians(-30)))])
    (sx, sy), h = D2
    sq = [(sx - h, sy - h), (sx + h, sy - h), (sx + h, sy + h), (sx - h, sy + h), (sx - h, sy - h)]
    sph = Point(sx, sy).buffer(h, 64).exterior
    equ = LineString([(sx - h, sy), (sx + h, sy)])
    return [circ, LineString(hexa), rad, LineString(sq), LineString(sph.coords), equ]


def diagram_area():
    (cx, cy), r = D1
    (sx, sy), h = D2
    return unary_union([Point(cx, cy).buffer(r + 0.3), Polygon([(sx - h, sy - h), (sx + h, sy - h), (sx + h, sy + h),
                                                                (sx - h, sy + h)]).buffer(0.3)])


# ---------------------------------------------------------------------------
# the scene: sea, headland with temple, wet sand
# ---------------------------------------------------------------------------
HEAD_TOP = 15.2             # the headland's plateau, where the temple stands
Y_W = 20.6                  # the headland's foot at the waterline


def headland():
    return Polygon([(-4, Y_W), (-4, HEAD_TOP + 0.5), (2.5, HEAD_TOP + 0.25), (4.2, HEAD_TOP),
                    (10.4, HEAD_TOP), (11.3, 15.9), (12.3, 17.3), (13.6, 18.7), (14.6, Y_W)]).buffer(0)   # runs in behind the halo


def headland_facets():
    """Cliff facets: ridges run from the plateau down to the waterline; lit on the left, shadowed on the right."""
    land = headland()
    ridges = [LineString([(6.9, 14.0), (6.3, 17.0), (6.9, 19.3), (6.1, 23)]),
              LineString([(9.7, 14.0), (9.2, 17.6), (9.8, 19.8), (9.4, 23)]),
              LineString([(-5.0, 18.2), (3.4, 17.3), (6.3, 17.0)]), LineString([(6.9, 19.3), (9.8, 19.8)])]
    net = unary_union([land.exterior] + [r.intersection(land.buffer(0.01)) for r in ridges])
    out = []
    for f in polygonize(net):
        if not land.buffer(0.01).contains(f.representative_point()):
            continue
        c = f.representative_point()
        # strips between the ridges alternate lit / shadowed, and the cross ridges swap them again
        k = sum(1 for xr in (6.6, 9.5) if c.x > xr + 0.2 * (c.y - 17))
        row = 1 if c.y > (17.3 if k < 1 else 19.6) else 0
        out.append((f, "rock_lit" if (k + row) % 2 == 0 else "rock_shade"))
    return out


def temple():
    """A small Doric temple front: steps, four columns, architrave, pediment (design mm)."""
    x0, x1 = 4.55, 10.05
    y_base = HEAD_TOP + 0.05
    st = Polygon([(x0 - 0.25, y_base), (x1 + 0.25, y_base), (x1 + 0.25, y_base - 0.75), (x0 - 0.25, y_base - 0.75)])
    y_col0, y_col1 = y_base - 0.75, y_base - 3.15
    ent = Polygon([(x0 - 0.1, y_col1), (x1 + 0.1, y_col1), (x1 + 0.1, y_col1 - 0.75), (x0 - 0.1, y_col1 - 0.75)])
    ped = Polygon([(x0 - 0.3, y_col1 - 0.75), (x1 + 0.3, y_col1 - 0.75), ((x0 + x1) / 2, y_col1 - 2.0)])
    back = Polygon([(x0, y_col0), (x1, y_col0), (x1, y_col1), (x0, y_col1)])
    gap = 0.25                      # narrower than a lead: the gaps between the columns etch solid black
    cw = (x1 - x0 - 3 * gap) / 4
    cols = []
    for i in range(4):
        a = x0 + i * (cw + gap)
        cols.append(Polygon([(a, y_col0), (a + cw, y_col0), (a + cw, y_col1), (a, y_col1)]))
    return dict(steps=st, ent=ent, ped=ped, back=back, cols=cols)


def build(style):
    F = fox()
    K = caliga()
    diag = diagrams()

    CR = crown()
    parts = [F["sil"], K["sil"], CR["sil"]]
    leads = F["leads"] + K["leads"] + CR["leads"]
    eyes = F["eyes"] + CR["jewels"]
    keep_off = unary_union([F["sil"], K["sil"]]).buffer(0.12)
    details = F["details"] + K["details"] + [d.difference(keep_off) for d in diag]

    def role_of(pt, pane):
        if CR["sil"].buffer(0.05).contains(pt):
            if any(q.contains(pt) for q in CR["pearls"]):
                return "clear"
            return "red" if CR["band"].contains(pt) else "gold"
        if K["sil"].buffer(0.05).contains(pt):
            if K["sole"].contains(pt):
                return "sole"
            if K["straps"].contains(pt):
                return "dark"
            return "clear"                          # bare skin between the straps
        if F["stick"].contains(pt) and not F["leg"].contains(pt):
            return "clear"
        if F["tip"].contains(pt):
            return "foxtail_tip"
        if F["tail"].contains(pt):
            return "foxtail"
        if F["ears"].contains(pt) and not F["body"].contains(pt):
            return "clear"
        return "fur"

    T_ = temple()
    rocks = headland_facets()

    def scenery(ctx, fr):
        big = 60
        regs = []
        sea = Polygon([(-big, Y_H), (big, Y_H), (big, big), (-big, big)])
        waves = [LineString([(x, y + 0.13 * np.sin(x * 1.9 + ph)) for x in np.arange(13.0, 38, 0.2)])   # starts behind the fox
                 for y, ph in ((20.25, 0.0),)]
        regs.append({"poly": ctx.T(sea), "role": "sea", "leads": [ctx.T(w) for w in waves]})
        for p, role in rocks:
            regs.append({"poly": ctx.T(p), "role": role})
        regs.append({"poly": ctx.T(T_["back"]), "role": "dark"})       # shows only as the black gaps between the columns
        for c in T_["cols"]:
            regs.append({"poly": ctx.T(c), "role": "marble"})
        regs.append({"poly": ctx.T(T_["steps"]), "role": "marble"})
        regs.append({"poly": ctx.T(T_["ent"]), "role": "marble"})
        regs.append({"poly": ctx.T(T_["ped"]), "role": "marble"})
        shore = [(x, Y_S + 0.12 * np.sin(x * 0.9) + 0.08 * np.sin(x * 2.3 + 1)) for x in np.arange(-2, 38, 0.25)]
        sand = Polygon(shore + [(38, big), (-2, big)]).buffer(0)
        regs.append({"poly": ctx.T(sand), "role": "sand"})
        for r in regs:
            r["poly"] = shapely.set_precision(r["poly"].buffer(0), 0.002)
        return regs

    # ---------------- textures (mm) ----------------
    def fur(pane, ctx):
        """Soft fur: a few contour strokes just inside the edge, on the side turned away from the light."""
        out = []
        shadow = -np.asarray(ctx.light)
        for depth, thresh in ((0.3, 0.25), (0.6, 0.6)):
            for ln in flat(pane.buffer(-depth)):
                c = np.asarray(ln.coords)
                if len(c) < 4:
                    continue
                area2 = np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1])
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
                        if prev is not None and run and n_out @ prev < 0.75:
                            if len(run) > 1:
                                out.append(LineString(run))
                            run = []
                        run.append(c[i]); prev = n_out; continue
                    if len(run) > 1:
                        out.append(LineString(run + [c[i]]))
                    run = []
                if len(run) > 1:
                    out.append(LineString(run))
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

    def sea(pane, ctx):
        """Gentle waves: rows of shallow wave dashes."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.48)):
            x = x0 - (0.75 if j % 2 else 0.0)
            while x < x1:
                xs = np.linspace(x, x + 1.1, 8)
                out.append(LineString(np.c_[xs, y - 0.09 * np.sin((xs - x) / 1.1 * np.pi)]).intersection(reg))
                x += 1.55
        return out

    def sand(pane, ctx):
        """Wet sand: a sparse, even stipple, kept clear of the diagrams."""
        reg = pane.buffer(-0.2)
        clear = ctx.T(diagram_area())
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(abs(x0 * 100 + y0 * 37)))
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.62)):
            for x in np.arange(x0 + 0.3 + (0.38 if j % 2 else 0), x1, 0.76):
                p = Point(*(np.array([x, y]) + rng.uniform(-0.15, 0.15, 2)))
                if reg.contains(p) and not clear.contains(p):
                    out.append(LineString(p.buffer(0.05, 6).exterior.coords))
        return out

    def rock_shade(pane, ctx):
        """Shadowed rock facet: close slanted hatching."""
        reg = pane.buffer(-0.08)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for t in np.arange(-(y1 - y0) * 2 - 2, (x1 - x0) + (y1 - y0) * 2 + 2, 0.38):
            out.append(LineString([(x0 + t, y1), (x0 + t + 0.7 * (y1 - y0), y0)]).intersection(reg))
        return out

    def rock_lit(pane, ctx):
        """Lit rock facet: a sparse grain of tiny stipples."""
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(abs(x0 * 100 + y0 * 37)))
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.55)):
            for x in np.arange(x0 + 0.25 + (0.32 if j % 2 else 0), x1, 0.64):
                p = Point(*(np.array([x, y]) + rng.uniform(-0.15, 0.15, 2)))
                if reg.contains(p):
                    out.append(LineString(p.buffer(0.055, 6).exterior.coords))
        return out

    return Subject(
        name="archimedes-fox-syracuse",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=eyes,
        halo=F["halo"],
        avoid=[LineString(STICK), CR["axis"]],
        scenery=scenery,
        textures={"fur": fur, "foxtail": foxtail, "foxtail_tip": lambda p, c: [],
                  "sea": sea, "sand": sand, "rock_shade": rock_shade, "rock_lit": rock_lit,
                  "sole": lambda p, c: [], "marble": lambda p, c: []},
    )
