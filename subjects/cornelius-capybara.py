"""Brother Cornelius the Capybara - Jonah's whale carries him to Nineveh.

The calmest creature in the Levant went along with Jonah as moral support (or was
mistaken for luggage). In the belly of the whale he founded the Order of the Damp
Contemplatives; the whale, deeply moved, carried him to Nineveh.

A great whale, side view, fills the lower field. Its head is one outline with its
body: the forehead runs on under the hole collar into the raised upper jaw, round
the open mouth to the lower jaw, the throat and the belly. The mouth is a dark
cavity (cross-hatched glass); in it Brother Cornelius sits perfectly serene on the
red tongue, his nimbus glowing against the dark. The whale's eye sits just behind
the corner of the mouth; its back is dark, its throat light with pleats curving
back along the belly to the long flipper; the tail curls up into the left
shoulder with the flukes spread and the blow rises as a little fountain under
the collar. Around and under it: a level sea with wave crests.

Capybara, not bear/pig/mouse: a long, flat-topped head with a deep square muzzle,
the eye and the small round ear set high and far back, a barrel body sitting on
its haunch, a short straight foreleg.

Design units are roughly mm (the builder rescales). Facing right, y points down.
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, curve


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def blade(center, w0, w1, n=12):
    """A tapered blade along a smooth centreline: w0 wide at the root, w1 at the soft tip."""
    c = catmull(center, n=n)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    nrm = np.c_[-d[:, 1], d[:, 0]]
    t = np.linspace(0, 1, len(c))[:, None]
    w = (w0 + (w1 - w0) * t) / 2
    return Polygon(np.vstack([c + nrm * w, (c - nrm * w)[::-1]])).buffer(0)


def below(line, far=60):
    cs = list(line.coords)
    return Polygon(cs + [(cs[-1][0], far), (cs[0][0], far)]).buffer(0)


def right_of(line, far=60):
    """Everything right of a roughly vertical line (its ends are carried on straight up and down)."""
    cs = list(line.coords)
    cs = [(cs[0][0], cs[0][1] - far)] + cs + [(cs[-1][0], cs[-1][1] + far)]
    return Polygon(cs + [(far, cs[-1][1]), (far, cs[0][1])]).buffer(0)


def biggest(g):
    return g if g.geom_type == "Polygon" else max(g.geoms, key=lambda p: p.area)


# ---- Brother Cornelius, local coords: sitting, facing right, seat at y = 0, rump at x = 0 ----
CAPY_ORIGIN, CAPY_S = (18.6, 26.45), 1.0
NIM_LOCAL, NIM_R, NIM_RIM = (6.6, -8.2), 3.5, 0.62      # his nimbus: centre (Cornelius' local coords), radius, rim
NIM_OVER_JAW = True                                     # the nimbus lies over the edge of the upper jaw (a disc
                                                        # clipped behind the jaw leaves slivers and pearl stubs)


def C(pts):
    return [(CAPY_ORIGIN[0] + CAPY_S * x, CAPY_ORIGIN[1] + CAPY_S * y) for x, y in pts]


def build(style):
    # ---------------- the whale: ONE outline - head, jaws, mouth opening, throat, belly, tail ----------------
    whale = smooth([
        (28.8, 10.4), (30.1, 11.0), (30.7, 12.1), (30.3, 13.1), (29.5, 13.6),   # tip of the upper jaw, overhanging
        (29.2, 15.0), (29.4, 16.9), (29.7, 18.8), (29.9, 21.0),           # the open mouth (front of the cavity)
        (29.9, 23.2), (29.8, 24.6),
        (29.6, 25.6), (29.0, 26.7), (28.4, 27.9), (27.3, 29.2), (25.2, 30.7),   # lower lip, chin, throat
        (22.0, 31.6), (18.5, 31.9), (15.0, 31.4), (11.8, 30.0),           # belly
        (9.2, 28.0), (7.2, 25.6), (5.9, 22.8),
        (5.2, 19.8), (5.1, 16.8), (5.5, 14.3), (6.0, 13.0),               # tail stock, outer edge
        (7.6, 13.0), (7.6, 15.0), (8.0, 17.0), (8.8, 18.4),               # tail stock, inner edge
        (10.0, 19.1), (11.6, 19.0), (13.4, 17.8),                         # back, blowhole
        (15.5, 16.75), (17.5, 16.5), (19.6, 16.15), (21.6, 15.25),        # forehead under the collar ...
        (23.4, 13.95), (24.8, 12.45), (26.4, 11.05),                      # ... running on into the upper jaw
    ], n=12)
    flukes = smooth([(6.6, 13.6), (5.6, 12.6), (4.6, 12.1), (4.0, 11.5), (5.0, 11.0), (6.2, 11.4),
                     (6.8, 12.0), (7.4, 11.2), (8.4, 10.2), (9.4, 9.8), (9.2, 11.0), (8.2, 12.4), (7.2, 13.6)], n=10)
    flipper = smooth([(15.2, 27.6), (13.6, 27.5), (12.0, 28.1), (10.4, 28.8), (9.0, 29.4), (8.6, 29.9),
                      (9.6, 30.0), (11.4, 29.9), (13.4, 29.6), (15.2, 29.2), (16.2, 28.5)], n=10)

    # the mouth: an arched mouth line under the upper jaw, a level lower lip
    MOUTH_LINE = [(31.5, 13.9), (29.6, 13.9), (27.8, 14.3), (25.8, 15.0), (23.6, 16.2), (21.6, 17.6),
                  (19.6, 19.4), (18.0, 21.6), (16.9, 23.8), (16.4, 25.5)]
    LIP = [(16.4, 25.5), (18.0, 26.1), (21.0, 26.35), (24.5, 26.3), (27.5, 26.0), (29.4, 25.6), (31.5, 25.2)]
    mouth_line, lip = curve(MOUTH_LINE, n=12), curve(LIP, n=12)
    cavity = biggest(whale.intersection(Polygon(list(mouth_line.coords) + list(lip.coords)[1:]
                                                + [(33, 25.2), (33, 13.3)]).buffer(0)))
    tongue = biggest(smooth([(16.8, 25.6), (17.2, 24.4), (18.2, 23.7), (19.4, 23.8), (20.4, 24.6), (21.0, 26.4),
                             (18.0, 26.8)], n=10).intersection(cavity))       # its tip runs on under Cornelius

    # ---------------- Brother Cornelius: one outline ----------------
    capy = smooth(C([
        (5.3, -8.1), (6.6, -8.35), (8.2, -8.3), (9.6, -8.05), (10.7, -7.7),      # long, nearly straight top of the head
        (11.2, -7.4), (11.45, -6.9), (11.5, -6.2), (11.35, -5.6), (11.0, -5.35), # deep, square, blunt muzzle
        (10.3, -5.2), (9.0, -5.1), (7.8, -4.95), (6.9, -4.75), (6.4, -4.35),     # jaw line, jowl
        (6.1, -3.9), (6.2, -3.0), (6.15, -1.8), (5.9, -0.6),                     # throat, chest
        (4.6, -0.05), (2.0, -0.05), (0.8, -0.3),                                 # seat
        (0.15, -1.6), (0.3, -3.2), (1.2, -4.7), (2.4, -6.0), (3.6, -6.9), (4.6, -7.4),   # rump, back, nape
    ]), n=12)
    ear = Point(*C([(5.6, -8.1)])[0]).buffer(0.46 * CAPY_S, 24)
    leg = unary_union([blade(C([(5.9, -3.2), (6.15, -1.6), (6.3, -0.2)]), 1.3 * CAPY_S, 1.0 * CAPY_S),
                       smooth(C([(5.4, -0.6), (6.3, -0.7), (6.9, -0.3), (6.8, 0.05), (5.4, 0.05)]), n=6)])   # leg and forepaw
    capy_all = unary_union([capy, ear, leg])

    parts = [whale, flukes, flipper, capy_all]

    # ---------------- whale leads ----------------
    # dark back vs light throat and belly: from the corner of the mouth back to the tail
    back_line = curve([(16.6, 25.4), (15.0, 25.9), (12.6, 25.7), (10.0, 24.6), (7.6, 22.7), (5.9, 20.4),
                       (4.4, 18.6)], n=16)
    head_body = curve([(12.2, 18.2), (12.5, 20.6), (13.0, 23.0), (13.4, 25.9)], n=12)          # head vs body
    chin_root = curve([(16.4, 25.4), (16.5, 27.0), (16.8, 28.8), (17.1, 30.4), (17.3, 32.6)], n=8)                         # throat vs belly
    # throat pleats: low on the throat, curving with the belly from under the chin back to the flipper
    belly_ref = [(30.4, 26.0), (29.0, 28.0), (27.0, 29.6), (24.0, 30.9), (20.5, 31.6), (17.0, 31.6), (14.0, 31.0)]
    pleat_curves = [curve([(30.6, 25.9), (28.6, 26.45), (26.6, 28.05), (23.6, 29.35), (20.1, 29.9), (17.4, 29.7),
                           (15.2, 29.0)], n=16)]
    pleats = [p.difference(flipper) for p in pleat_curves]

    # ---------------- his nimbus, glowing against the dark mouth. Painted here: the frame's halo only
    # shows outside the subject, and the mouth is part of the subject. Placement searched for no slivers. ----
    NIM_C = np.array(C([NIM_LOCAL])[0])
    disc = Point(*NIM_C).buffer(NIM_R, 128)
    belly_zone = Polygon(list(back_line.coords) + [(0, 18.6), (0, 60), (40, 60), (40, 25.4)]).buffer(0)
    nimbus = disc.intersection(whale.buffer(-0.01).difference(belly_zone)) if NIM_OVER_JAW \
        else disc.intersection(cavity)
    nimbus = biggest(nimbus.difference(capy_all).buffer(0))

    front = capy_all.buffer(0.05)
    belly_zone = Polygon(list(back_line.coords) + [(0, 18.6), (0, 60), (40, 60), (40, 25.4)]).buffer(0)
    whale_leads = [head_body.difference(belly_zone), back_line, chin_root.difference(flipper)] + pleats + \
                  [cavity.exterior, tongue.exterior, flukes.exterior, flipper.exterior]
    leads = [l.difference(front).difference(nimbus.buffer(0.02)) for l in whale_leads]
    leads += [nimbus.exterior.difference(front),
              Point(*NIM_C).buffer(NIM_R - NIM_RIM, 128).exterior.intersection(nimbus).difference(front)]

    # ---------------- Cornelius' leads ----------------
    neck = curve(C([(4.8, -8.4), (5.1, -6.8), (5.5, -5.2), (6.3, -3.8)]), n=10)             # head vs body
    haunch = curve(C([(-0.2, -3.35), (0.35, -3.4), (2.0, -3.9), (3.6, -3.0), (4.2, -1.4), (4.2, 0.3)]), n=12)
    leg_back = curve(C([(6.4, -4.0), (5.55, -2.6), (5.55, -1.2), (5.5, 0.3)]), n=10)      # back of the foreleg
    leads += [capy_all.exterior] + [l.intersection(capy_all) for l in (neck, haunch, leg_back)]

    # ---------------- roles ----------------
    head_c = Polygon(list(neck.coords) + [(32, 22), (32, 14)]).buffer(0)
    haunch_zone = below(haunch)

    def role_of(pt, pane):
        if capy_all.buffer(0.05).contains(pt):
            if head_c.contains(pt):
                return "fur_head"
            if right_of(leg_back).contains(pt) and pt.y > C([(0, -3.0)])[0][1]:
                return "fur_leg"
            if haunch_zone.contains(pt):
                return "fur_haunch"
            return "fur"
        if nimbus.buffer(0.02).contains(pt):
            return "nimbus_rim" if pt.distance(Point(*NIM_C)) > NIM_R - NIM_RIM else "nimbus_glory"
        if tongue.buffer(0.02).contains(pt):
            return "red"
        if cavity.buffer(0.02).contains(pt):
            return "dark"                                       # the open mouth
        if flukes.contains(pt):
            return "whale_skin"
        if flipper.contains(pt):
            return "clear"
        if not belly_zone.contains(pt):
            return "whale_skin"                                 # dark back and head
        if below(pleat_curves[0]).contains(pt) and right_of(chin_root).contains(pt):
            return "grooves"                                    # the pleated throat
        return "clear"                                          # light lower jaw and belly

    # ---------------- textures (mm) ----------------
    back_ref = catmull([(-5, 21.0), (3.4, 18.4), (10.0, 19.1), (13.4, 17.8), (17.5, 16.5), (21.6, 15.25),
                        (24.8, 12.45), (28.0, 10.2), (31, 9.6)], n=20)

    def whale_skin(pane, ctx):
        """Long calm lines that follow the whale's back and head."""
        reg = pane.buffer(-0.1)
        ref = ctx.Tp(back_ref)
        return [LineString(ref + [0, dy]).intersection(reg) for dy in np.arange(-12, 20, 0.5)]

    def grooves(pane, ctx):
        """Throat pleats: fine grooves following the curve of the throat."""
        reg = pane.buffer(-0.12)
        ref = catmull(belly_ref, n=20)
        return [LineString(ctx.Tp(ref + [-0.3 * f, -f])).intersection(reg) for f in np.arange(0.35, 2.0, 0.42)]

    def nimbus_rim(pane, ctx):
        c = ctx.Tp(NIM_C); r = (NIM_R - NIM_RIM / 2) * ctx.k
        reg = pane.buffer(-0.12)
        out = []
        for a in np.arange(0, 360, 9.0):
            p = c + r * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            if reg.contains(Point(*p)):
                out.append(LineString(Point(*p).buffer(0.09, 10).exterior.coords))
        return out

    def nimbus_glory(pane, ctx):
        c = ctx.Tp(NIM_C)
        reg = pane.buffer(-0.08)
        dirs = [np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) for a in np.arange(0, 360, 7.0)]
        return [LineString([c + d * 0.9, c + d * 12]).intersection(reg) for d in dirs]     # rays start off the centre

    def fur_lines(pane, ctx, ang_deg, pitch=0.55, dash=0.42, gap=0.62):
        """Short staggered strokes: fur."""
        reg = pane.buffer(-0.12)
        if reg.is_empty:
            return []
        a = np.radians(ang_deg)
        u = np.array([np.cos(a), np.sin(a)]); n = np.array([-u[1], u[0]])
        c = np.array(reg.centroid.coords[0]); R = 7.0
        out = []
        for j, o in enumerate(np.arange(-R, R, pitch)):
            s = -R + (j % 2) * (dash + gap) / 2
            while s < R:
                p0 = c + n * o + u * s
                out.append(LineString([p0, p0 + u * dash]).intersection(reg))
                s += dash + gap
        return out

    def sea(pane, ctx):
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.42)):
            x = x0 - (0.7 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 1.1, y)]).intersection(reg))
                x += 1.5
        return out

    textures = {
        "whale_skin": whale_skin,
        "grooves": grooves,
        "nimbus_rim": nimbus_rim,
        "nimbus_glory": nimbus_glory,
        "fur": lambda p, ctx: fur_lines(p, ctx, 25),
        "fur_haunch": lambda p, ctx: fur_lines(p, ctx, 60),
        "fur_head": lambda p, ctx: fur_lines(p, ctx, 8, pitch=0.6),
        "fur_leg": lambda p, ctx: fur_lines(p, ctx, 80),
        "sea": sea,
    }

    # ---------------- scenery: the sea and the blow (design units -> mm) ----------------
    def scenery(ctx, fr):
        big = 200
        Y_H = 22.0
        xs = np.arange(-20, 60, 0.1)
        crest = Y_H + 0.45 * np.abs(np.sin(np.pi * xs / 2.4)) - 0.45      # a row of little wave crests
        sea_poly = Polygon(list(zip(xs, crest)) + [(60, big), (-20, big)]).buffer(0)
        # the blow: a fountain rising from the blowhole and falling away on both sides
        jet = blade([(11.9, 19.8), (11.8, 17.6), (11.7, 15.6)], 1.25, 1.0)
        left = blade([(11.8, 15.5), (10.9, 14.5), (9.8, 14.3), (9.1, 14.9), (8.9, 15.8)], 1.2, 0.95)
        right = blade([(11.7, 15.5), (12.6, 14.8), (13.4, 15.0), (13.9, 15.6)], 1.2, 0.95)
        tips = [Point(8.9, 15.8).buffer(0.47, 16), Point(13.9, 15.6).buffer(0.47, 16)]     # round, >= 0.9 mm
        spout = unary_union([jet, left, right] + tips).buffer(0.05).buffer(-0.05)
        # the spray falling under each arc closes the pockets beside the jet (no ray crosses them)
        pocket_l = Polygon([(11.8, 15.5), (10.9, 14.5), (9.8, 14.3), (9.1, 14.9), (8.9, 15.8),
                            (7.4, 16.6), (7.4, 21.0), (11.8, 21.0)])
        pocket_r = Polygon([(11.7, 15.5), (12.6, 14.8), (13.4, 15.0), (13.9, 15.6), (14.1, 21.0), (11.7, 21.0)])
        return [{"poly": ctx.T(sea_poly), "role": "sea"},
                {"poly": ctx.T(pocket_l), "role": "sky_b"}, {"poly": ctx.T(pocket_r), "role": "sky_b"},
                {"poly": ctx.T(spout), "role": "spray"}]          # "spray" has no texture: clear, bright water

    return Subject(
        name="cornelius-capybara",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[curve(C([(11.1, -7.25), (10.8, -6.95)]), n=4),                   # nostril
                 curve(C([(11.3, -5.8), (10.85, -5.6), (10.4, -5.58)]), n=6)],     # mouth
        eyes=[(C([(7.4, -7.5)])[0], 0.28 * CAPY_S), ((15.1, 24.1), 0.45)],
        halo=None,                        # his nimbus is painted inside the subject (see above)
        avoid=[],
        scenery=scenery,
        textures=textures,
    )
