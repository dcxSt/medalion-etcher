"""Patmos the Eagle - on eagles' wings (Deuteronomy 32:11; Exodus 19:4). Reverse of patmos-eagle.

"As an eagle stirreth up her nest, fluttereth over her young, spreadeth abroad her wings, taketh them,
beareth them on her wings." Before the inkpot, Patmos carried his own children up the mountains on his back,
and he says the second job was easier.

Daylight over the mountains. Patmos soars away from us toward the sun (the hole), seen from behind and above,
his great wings spread round the hole like a rose window's tracery: a scalloped band of coverts along each
leading edge, six broad secondaries with rounded ends, and five long fingered primaries fanning up along the
rim - every flight feather its own pane, painted with a shaft and barbs. His head is the front's (hooked beak,
heavy brow, golden head, halo), turned in profile, and his golden hackles lie over his dark back. On his back,
between the wings, rides an eaglet in white down - a big round head with a tuft, a dark eye and a little
hooked beak, one stubby wing raised - looking up at him. His barred tail fans out below. Down on the left the
nest sits on its crag, where the next in line peeps over the woven rim waiting his turn; on the right stand
faceted snowy peaks; shafts of sunlight fan across the sky.

Design units are mm on the medallion. His crown just clears the collar, his wingtips follow the rim and the
middle tail feather reaches it, so the builder lands at about k = 1 (K0, OFF0); the scenery goes through
ctx.T. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _patmos_eagle_common import (HeadFrame, blade, eagle_head, fan_angles, fluffy, hatch,  # noqa: E402
                                  herringbone, lance, round_fringe, scale_rows, smooth, solid, strokes, tidy, unit,
                                  wedge)

from medallion_lib import Subject, catmull, flat  # noqa: E402

K0, OFF0 = 1.0013, (-0.047, 0.036)   # where the builder places this design (mm per unit, offset in mm)
MID = 17.5
HF = HeadFrame((19.2, 17.7), -5, 1.15, 1)
# ---- the left wing (the right one is its mirror) ----
LEAD = [(14.2, 20.7), (12.5, 19.25), (11.0, 17.65), (9.95, 15.95), (9.4, 14.25)]       # shoulder -> wrist
COV = [(15.4, 23.1), (13.9, 22.0), (12.4, 20.85), (11.05, 19.6), (9.85, 18.4), (8.8, 17.4)]   # coverts' scallops
HAND = [(8.8, 17.4), (8.2, 16.5), (8.2, 15.4), (8.7, 14.6), (9.4, 14.25)]             # round the primaries' roots
P_TIP = [(3.3, 15.45), (3.7, 13.2), (4.6, 11.25), (5.9, 9.75), (7.45, 8.75), (9.15, 8.5)]   # trailing -> leading
P_W = 1.28
TRAIL = [(16.3, 25.3), (14.5, 24.4), (12.5, 23.3), (10.5, 22.05), (8.65, 20.7), (7.05, 19.25), (5.8, 17.55)]


def mirror(g):
    return affinity.scale(g, -1, 1, origin=(MID, 0))


def left_wing():
    """The left wing: one outline (leading edge, five fingered primaries, scalloped trailing edge), the coverts'
    lower edge (scalloped along the arm, then round the primaries' roots), and the partings between the flight
    feathers - each running from the coverts' edge to a valley of the trailing edge or out between two fingers."""
    hand = LineString(catmull(HAND, n=10))
    fingers, bases = [], []
    for i, t in enumerate(P_TIP):
        b = np.array(hand.interpolate((i + 0.5) / len(P_TIP), normalized=True).coords[0])
        t = np.asarray(t)
        d = unit(t - b)
        n = np.array([-d[1], d[0]])
        ln = np.linalg.norm(t - b)
        r = 0.36                                         # the rounded end of the tapered tip
        f = blade([tuple(b - d * 1.5), tuple(b + d * ln * 0.45 + n * 0.06), tuple(b + d * ln * 0.8 + n * 0.08),
                   tuple(t - d * r)], [P_W, P_W, P_W * 0.9, r * 2], n=10)
        fingers.append(unary_union([f, Point(*(t - d * r)).buffer(r, 24)]).buffer(0.15).buffer(-0.15))
        bases.append(b)
    trail = round_fringe(TRAIL, -0.62, sweep=0.1)
    arm = Polygon(catmull(LEAD, n=8).tolist() + [(9.0, 15.0), (7.4, 16.6), (6.2, 17.3)] + trail[::-1]
                  + [(17.0, 24.0), (17.0, 20.6)]).buffer(0)
    wing = unary_union([arm] + fingers).buffer(0.08).buffer(-0.08)
    cov_pts = round_fringe(COV, 0.46, sweep=0.15) + catmull(HAND, n=10).tolist()[1:]
    cov_line = LineString([(16.6, 23.9)] + cov_pts + [(9.9, 13.6)])
    coverts = Polygon(cov_pts + [(10.0, 13.0), (17.5, 19.0), (17.5, 24.5)]).buffer(0).intersection(wing)
    partings = []
    for (b0, t0), (b1, t1) in zip(zip(bases[:-1], P_TIP[:-1]), zip(bases[1:], P_TIP[1:])):
        m0, m1 = (b0 + b1) / 2, np.add(t0, t1) / 2
        d = unit(m1 - m0)
        partings.append(LineString([tuple(m0 - d * 2.5), tuple(m1)]))
    for v in TRAIL[1:-1]:
        v = np.asarray(v)
        q = np.array(LineString(cov_pts).interpolate(LineString(cov_pts).project(Point(*v))).coords[0])
        partings.append(LineString([tuple(v + (v - q) * 0.15), tuple(q + (q - v) * 0.6)]))
    # the outermost secondary against the last finger
    partings.append(LineString([tuple(bases[0] + (1.2, 0.0)), (5.2, 17.9)]))
    flights = wing.difference(coverts)
    out = []
    for k, p_ in enumerate(partings):
        g = p_.intersection(flights.buffer(0.01))
        if k < len(P_TIP) - 1:                          # between two fingers: only the piece out at the tips
            end = Point(*p_.coords[-1])
            g = min(flat(g), key=lambda q: q.distance(end)) if not g.is_empty else g
        out.append(g)
    partings = out
    dirs = [unit(np.asarray(t) - b) for t, b in zip(P_TIP, bases)]
    return dict(wing=wing, coverts=coverts, cov_line=cov_line, partings=partings, fingers=fingers, dirs=dirs)


def build(style):
    hd = eagle_head(HF)
    H = HF
    L = left_wing()
    wings = [L["wing"], mirror(L["wing"])]
    coverts = [L["coverts"], mirror(L["coverts"])]
    # the back, seen from behind: the head in profile on its neck, broad shoulders, tapering to the rump
    right_side = round_fringe([(20.4, 20.4), (21.05, 22.0), (20.95, 23.8), (20.25, 25.35), (18.9, 26.65)], 0.42,
                              sweep=0.1)
    left_side = [(2 * MID - x, y) for x, y in right_side][::-1]
    back = Polygon(catmull(hd["top"] + hd["low"] + [(20.1, 19.6)], n=10).tolist() + right_side
                   + [(17.5, 27.0)] + left_side + catmull([(14.9, 19.4), (15.5, 18.5), hd["top"][0]], n=6).tolist()
                   ).buffer(0).buffer(0.06).buffer(-0.06)
    # the golden hackles of his nape, hanging over his shoulders in lanceolate tongues (as on the front)
    hk_base = Polygon([H(1.0, 1.1), H(0.3, 1.75), H(-1.2, 2.05), H(-2.6, 1.8), H(-3.6, 1.0), H(-4.5, -3),
                       H(3, -3)]).buffer(0)
    hk_tongues = [lance(H(-0.2, 1.6), (18.6, 20.5), 1.1), lance(H(-1.6, 1.8), (16.5, 21.0), 1.2),
                  lance(H(-2.9, 1.4), (14.95, 20.5), 1.1)]
    head_zone = unary_union([hk_base] + hk_tongues).buffer(0.05).buffer(-0.05)
    # the fanned tail: five broad feathers radiating from the rump, the middle one longest
    T_ROOT = np.array([17.5, 25.2])
    T_TIPS = [(13.95, 29.75), (15.5, 31.35), (17.5, 32.12), (19.5, 31.35), (21.05, 29.75)]
    tail_f = []
    for t in T_TIPS:
        t = np.asarray(t)
        d = unit(t - T_ROOT)
        tail_f.append(unary_union([blade([tuple(T_ROOT), tuple(t - d * 0.85)], [1.0, 1.75], n=8),
                                   Point(*(t - d * 0.85)).buffer(0.86, 32)]))
    tail = unary_union(tail_f).buffer(0.1).buffer(-0.1)
    tail_partings = []
    for t0, t1 in zip(T_TIPS[:-1], T_TIPS[1:]):
        m = (np.asarray(t0) + np.asarray(t1)) / 2
        tail_partings.append(LineString([tuple(T_ROOT), tuple(T_ROOT + (m - T_ROOT) * 1.3)]))
    # the eaglet riding on his back, looking up at his father: a fluffy round body and a big round head, a
    # little hooked beak, a tuft of down on top and a stub of a wing raised
    CH = HeadFrame((17.95, 22.5), -26, 0.62, 1)
    c_head = Point(*CH(-0.2, -0.1)).buffer(1.6 * 0.62, 48)
    c_body = smooth([(15.95, 23.8), (16.6, 23.15), (17.7, 23.05), (18.9, 23.5), (19.3, 24.45), (18.85, 25.4),
                     (17.55, 25.75), (16.3, 25.45), (15.75, 24.7)], n=10)
    tuft = [blade([CH(-0.55, -1.45), CH(-0.8, -2.3)], [0.42, 0.0], n=4),
            blade([CH(0.05, -1.5), CH(0.15, -2.3)], [0.4, 0.0], n=4)]
    chick = fluffy(unary_union([c_head, c_body]).buffer(0.25).buffer(-0.25), amp=0.12, wave=0.62)
    chick = unary_union([chick] + tuft).buffer(0.04).buffer(-0.04)
    c_wing = smooth([(16.55, 24.35), (16.0, 23.55), (15.45, 22.75), (15.2, 22.2), (15.55, 22.15), (16.35, 22.6),
                     (17.2, 23.55)], n=8)
    chick_beak = smooth([CH(0.9, -0.55), CH(1.85, -0.55), CH(2.45, -0.18), CH(2.58, 0.32), CH(2.35, 0.82),
                         CH(2.16, 0.42), CH(1.8, 0.34), CH(0.9, 0.4)], n=6)
    chick_all = unary_union([chick, c_wing])

    parts = wings + [back, tail, hd["beak"], chick, c_wing]
    # leads, front to back: the eaglet on top, then his body and head, then the tail and wings beneath
    over_back = chick_all.buffer(-0.02)
    over_wing = unary_union([back, chick_all, tail]).buffer(-0.02)
    leads = [chick.exterior, c_wing.exterior]
    leads += [hd["beak"].exterior, head_zone.boundary.intersection(back).difference(over_back),
              back.exterior.difference(over_back)]
    leads += [tail.exterior.difference(back.buffer(-0.02))]
    leads += [p_.intersection(tail).difference(back.buffer(-0.02)) for p_ in tail_partings]
    for w, side in ((wings[0], 0), (wings[1], 1)):
        f = (lambda g: g) if side == 0 else mirror
        leads += [w.exterior.difference(over_wing), f(L["cov_line"]).intersection(w).difference(over_wing)]
        leads += [f(p).intersection(w).difference(over_wing) for p in L["partings"]]

    def role_of(pt, pane):
        if hd["beak"].buffer(0.02).contains(pt):
            return "pe_beak"
        if c_wing.buffer(0.02).contains(pt):
            return "pe_down_wing"
        if chick.buffer(0.02).contains(pt):
            return "pe_down"
        if back.buffer(0.02).contains(pt):
            return "pe_nape" if head_zone.contains(pt) else "pe_back"
        if tail.buffer(0.02).contains(pt):
            return "pe_tail"
        if any(c.buffer(0.02).contains(pt) for c in coverts):
            return "pe_coverts"
        return "pe_flight"

    # ---- the land below: the nest on its crag (left), snowy peaks (right) ----
    CRAG = Polygon([(6.0, 40), (6.2, 28.8), (6.7, 27.1), (7.6, 26.15), (11.3, 26.15), (12.3, 26.9), (14.4, 28.2),
                    (17.0, 30.5), (18.0, 40)])
    CRAG_RIDGE = LineString([(9.5, 25.8), (9.8, 28.2), (9.3, 30.5), (9.6, 40)])
    NEST = affinity.translate(smooth([(7.4, 24.0), (8.3, 23.75), (9.2, 23.95), (10.1, 23.7), (11.0, 23.95),
                                      (11.9, 23.75), (12.7, 24.05), (12.55, 24.9), (11.7, 25.65), (10.0, 25.95),
                                      (8.3, 25.65), (7.5, 24.9)], n=8), -0.6, 0.85)
    # the next in line, waiting in the nest for his turn: a fluffy head peeping over the rim, looking up
    SH = HeadFrame((9.55, 24.25), -40, 0.5, 1)
    SIB = fluffy(Point(*SH(-0.2, -0.05)).buffer(1.45 * 0.5, 40).union(
        box(SH(-0.2, 0)[0] - 0.75, SH(0, 0)[1], SH(-0.2, 0)[0] + 0.75, 24.3)), amp=0.11, wave=0.45)
    SIB_BEAK = smooth([SH(0.65, -0.62), SH(1.2, -0.62), SH(1.85, -0.52), SH(2.35, -0.15), SH(2.45, 0.32),
                       SH(2.25, 0.72), SH(2.1, 0.38), SH(1.8, 0.3), SH(1.1, 0.42), SH(0.65, 0.42)], n=6)
    TWIGS = []
    for x0_, ang_, ln_ in ((7.6, 200, 0.9), (8.6, 245, 0.7), (11.7, 300, 0.75), (12.5, 340, 0.95), (7.9, 160, 0.8),
                           (12.3, 25, 0.8)):
        near = Point(x0_ - 0.6, 24.85 if ang_ > 180 else 26.25)
        p0 = np.array(NEST.exterior.interpolate(NEST.exterior.project(near)).coords[0])
        d_ = np.array([np.cos(np.radians(ang_)), np.sin(np.radians(ang_))])
        TWIGS.append(blade([tuple(p0 - d_ * 0.35), tuple(p0 + d_ * ln_)], [0.3, 0.16], n=3))

    # peaks: apex, left foot, right foot, ridge (apex -> down), snow line (left -> right, below the apex)
    PEAKS = [((4.3, 21.2), (-2.0, 28.0), (8.0, 25.5), [(4.3, 21.2), (4.9, 23.6), (4.6, 26.0)],
              [(2.6, 22.8), (3.4, 22.5), (4.2, 23.2), (5.0, 22.4), (5.8, 23.2)]),
             ((28.6, 21.3), (23.2, 28.0), (36.0, 26.5), [(28.6, 21.3), (28.0, 24.0), (28.6, 27.0), (28.2, 40)],
              [(26.6, 23.1), (27.5, 22.6), (28.2, 23.5), (29.0, 22.5), (29.9, 23.3), (30.9, 23.0)]),
             ((24.0, 24.6), (15.5, 33.0), (29.0, 30.5), [(24.0, 24.6), (23.4, 27.0), (24.0, 29.5), (23.6, 40)],
              [(22.4, 26.2), (23.2, 25.9), (23.9, 26.6), (24.7, 25.8), (25.6, 26.5)])]

    def peak(apex, lf, rf, ridge, snow):
        body_ = Polygon([apex, rf, (rf[0], 40), (lf[0], 40), lf]).buffer(0)
        lit = Polygon(list(ridge) + [(ridge[-1][0] - 30, ridge[-1][1]), (apex[0] - 30, apex[1])]).buffer(0)
        cap = Polygon(catmull(snow, n=4).tolist() + [(snow[-1][0] + 2, apex[1] - 5),
                                                     (snow[0][0] - 2, apex[1] - 5)]).buffer(0)
        return body_, lit.intersection(body_), cap.intersection(body_)

    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.01 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.3:
            print(f"WARNING: placement moved (k={ctx.k:.4f}, off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})): re-check "
                  "the land and the sky against the wings and update K0, OFF0")
        T = ctx.T
        hc = np.array(fr["hole_c"])
        land = unary_union([T(CRAG)] + [T(Polygon([a, rf, (rf[0], 40), (lf[0], 40), lf]))
                                        for a, lf, rf, _, _ in PEAKS])
        sky = fr["avail"].difference(land)
        ANG = fan_angles(sky, hc, -62.0, 242.0, w_min=14.0, w_max=24.0)
        regs = []
        for i, (a0, a1) in enumerate(zip(ANG[:-1], ANG[1:])):
            regs.append({"poly": wedge(hc, a0, a1), "role": "sky_a" if i % 2 else "sky_b"})
        for apex, lf, rf, ridge, snow in PEAKS:
            body_, lit, cap = peak(apex, lf, rf, ridge, snow)
            regs.append({"poly": T(body_), "role": "pe_rock_shade"})
            regs.append({"poly": T(lit), "role": "pe_rock_lit"})
            regs.append({"poly": T(cap), "role": "pe_snow"})
        crag_l = Polygon(list(CRAG_RIDGE.coords) + [(0, 40), (0, 25)]).buffer(0).intersection(CRAG)
        regs.append({"poly": T(CRAG), "role": "pe_rock_shade"})
        regs.append({"poly": T(crag_l), "role": "pe_rock_lit"})
        regs.append({"poly": T(NEST), "role": "pe_nest"})
        regs.append({"poly": T(SIB), "role": "pe_sib"})
        return tidy(regs, fr["avail"], min_w=0.8, min_area=0.8, hard=("pe_nest", "pe_sib"))

    def nest_tex(pane, ctx):
        """A nest of woven sticks: bold short twigs criss-crossing, like a basket."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.42)):
            for x in np.arange(x0 - 0.3 + (0.35 if j % 2 else 0), x1, 0.7):
                a_ = np.radians(22 if (j + int(x * 1.43)) % 2 else -22)
                d_ = np.array([np.cos(a_), np.sin(a_)]) * 0.34
                out += flat(LineString([(x - d_[0], y - d_[1]), (x + d_[0], y + d_[1])]).intersection(reg))
        return [l for l in out if l.length > 0.2]

    fing_l = [(f, d) for f, d in zip(L["fingers"], L["dirs"])]
    fing = fing_l + [(mirror(f), np.array([-d[0], d[1]])) for f, d in fing_l]

    def flight(pane, ctx):
        """Flight feathers: a shaft down the middle and barbs slanting back to the edges, pointing the way the
        feather grows (out along a finger; down and out across the secondaries)."""
        q = ctx.Tinv(pane.representative_point())
        d = None
        for f, fd in fing:
            if f.contains(q) and not any(c.buffer(0.02).contains(q) for c in coverts):
                d = fd
        if d is None:
            d = np.array([-0.62, 0.78]) if q.x < MID else np.array([0.62, 0.78])
        return herringbone(pane, angle=np.degrees(np.arctan2(d[1], d[0])), pitch=0.46, barb=38.0)

    def tail_tex(pane, ctx):
        """Tail feathers: shaft and barbs, pointing away from the rump."""
        v = np.asarray(pane.representative_point().coords[0]) - ctx.Tp([T_ROOT])[0]
        return herringbone(pane, angle=np.degrees(np.arctan2(v[1], v[0])), pitch=0.5, barb=40.0)

    def nape(pane, ctx):
        """His golden head and hackles: short streaks combed down the neck, kept clear of the eye and brow."""
        eye = ctx.T(Point(*HF(0.15, -0.15)).buffer(0.95))
        d = unit(HF.v * 1.0 - HF.u * 0.45)
        return strokes(pane.buffer(-0.12).difference(eye), d, 0.42, 0.4, 0.5, 7, curl=0.08, jitter=0.08)

    tex = {
        "pe_beak": lambda p, c: [],
        "pe_down": lambda p, c: [],
        "pe_down_wing": lambda p, c: scale_rows(p.buffer(-0.12), 0.45, 0),
        "pe_coverts": lambda p, c: scale_rows(p.buffer(-0.1), 0.5, 0),
        "pe_flight": flight,
        "pe_tail": tail_tex,
        "pe_nape": nape,
        "pe_back": lambda p, c: scale_rows(p.buffer(-0.1), 0.5, 0) + hatch(p.buffer(-0.1), 0.3, 45),
        "pe_rock_lit": lambda p, c: strokes(p.buffer(-0.2), (0.3, 1.0), 1.0, 0.85, 0.6, 17, curl=0.05,
                                            jitter=0.15),
        "pe_rock_shade": lambda p, c: hatch(p.buffer(-0.1), 0.36, 60),
        "pe_snow": lambda p, c: [],
        "pe_nest": nest_tex,
        "pe_sib": lambda p, c: [],
    }
    details = list(hd["details"])
    for t_ in TWIGS + [chick_beak, SIB_BEAK]:
        details += solid(t_, step=0.04, inset=0.0)
    return Subject(name="patmos-eagle-wings", parts=parts, leads=leads, role_of=role_of,
                   eyes=[hd["eye"], (CH(0.15, -0.2), 0.3), (SH(-0.4, 0.05), 0.22)], details=details,
                   scenery=scenery, sky_rays=0, halo=(HF(-1.0, -0.4), 3.4), textures=tex)
