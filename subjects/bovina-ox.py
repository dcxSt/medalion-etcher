"""Bovina the Ox - Saint Isidore's angel plough (front; the reverse is bovina-ox-evangelist).

Bovina belonged to Isidore, a farmer outside Madrid who went to Mass every morning and was therefore always
late to the field; each morning, his neighbours swore, an angel took the plough and Bovina did the work of
three oxen without being asked. She considered this ordinary.

Sunrise over the field. Bovina, a sturdy red-pied ox (wide lyre horns, pale muzzle, heavy dewlap, tufted
tail), walks to the right in her padded collar, haloed, pulling a wooden ard by herself: its rope trace runs
back from her collar to the beam, its iron share digs into the furrow. Nobody walks behind it - only an
angel's hand grips the handle, its gold-cuffed sleeve reaching in from the edge of the window, and the angel's
great wing arches along the rim above it (gold coverts, white flight feathers, the far wing in shadow beyond).
Far ahead on the horizon stands the little chapel where the farmer is at Mass, the sun coming up behind it in
a ring of glow and a fan of rays. The ploughed field runs to the chapel in converging furrows: leaded strips in
the near field, halving at two headlands as they recede, painted furrows only in the far field.

The ox is shared with the reverse (_bovina_ox_common.py). Design units are mm, drawn a size up and shrunk by
pose_scale; the builder lands at about 1.08 mm/unit. The plough, hand and chapel go through ctx.T and stay
registered to her; the wing is drawn directly in mm on arcs round the coin's centre (it belongs to the frame).
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bovina_ox_common import (angel_wing, blade, curve, fan_angles, flat, hatch, lead_fill, lighten, ox,  # noqa: E402
                               ox_textures, pose_scale, seal_field, smooth, tidy, wing_textures)

from medallion_lib import Subject, catmull, tex_dots  # noqa: E402

G = 29.2          # the ground under her near hooves (mm)
Y_H = 13.6        # the horizon
SUN = (np.array([27.9, Y_H]), 3.2)
CORONA = 2.4       # a ring of glow round the rising sun; the rays fan out beyond it
VP = SUN[0]       # the furrows run to the chapel, where the sun comes up
FURROW_W = 2.7    # the furrow strips' width at the bottom of the coin
HEADLAND = (11.0, 13.8)     # depths below the horizon where the furrow strips halve (the far field above the first)

POSE = dict(
    head=((24.15, 17.45), -30.0, 1.31),
    horn_turn=0.6,
    horn_scale=0.82,
    ear=dict(root=(-0.25, -1.0), tip=(-1.6, -2.7), width=0.85),
    under=[(24.85, 23.6), (24.55, 24.85), (23.8, 25.85), (22.9, 26.1), (21.9, 25.7), (20.3, 25.5), (17.6, 25.6),
           (15.4, 25.1), (14.2, 24.1), (12.8, 23.6), (11.7, 22.5)],
    over=[(11.2, 20.6), (11.25, 18.7), (11.85, 17.4), (13.0, 17.1), (14.2, 16.75), (15.5, 17.15), (17.4, 17.1),
          (19.3, 16.6), (20.9, 15.75), (22.15, 15.75), (23.35, 16.4)],
    dewlap_line=[(23.4, 22.9), (22.8, 24.3), (22.5, 26.0)],
    patches=[
        [(16.0, 15.6), (19.6, 15.2), (19.9, 17.6), (19.3, 19.8), (19.7, 22.0), (18.6, 23.4), (16.9, 23.0),
         (16.2, 21.0), (15.0, 19.6), (15.3, 17.6)],
        [(10.4, 16.5), (13.0, 15.8), (13.6, 17.8), (12.9, 19.6), (12.9, 21.3), (11.6, 22.6), (10.2, 21.0)],
    ],
    legs=dict(
        fore_far=dict(joints=[(19.4, 24.0), (19.25, 26.0), (19.2, 28.4)], widths=[2.3, 1.45, 1.3], hoof=(19.25, G - 0.35, 0)),
        hind_far=dict(joints=[(16.2, 23.6), (16.6, 25.9), (16.35, 28.4)], widths=[2.4, 1.5, 1.3], hoof=(16.35, G - 0.35, 0)),
        fore_near=dict(joints=[(21.0, 23.0), (21.45, 25.0), (21.95, 26.6), (22.45, 28.7)], widths=[3.2, 2.1, 1.45, 1.35],
                       hoof=(22.55, G, 0)),
        hind_near=dict(joints=[(13.2, 22.0), (13.4, 24.2), (12.15, 26.4), (12.5, 28.7)], widths=[3.7, 2.4, 1.45, 1.35],
                       hoof=(12.55, G, 0)),
    ),
    tail=dict(cl=[(11.95, 17.3), (11.0, 17.55), (10.25, 18.75), (9.9, 20.8), (9.8, 22.4)], w=0.5,
              tuft=[(9.8, 22.0), (9.65, 23.4), (9.75, 25.0)], tuft_w=[0.5, 1.55, 0.3]),
)
POSE = pose_scale(POSE, 0.95, (31.0, G))         # (drawn a size up; shrunk about her muzzle and the ground)

# her collar (a padded band round the neck) and the trace (a rope) from it back to the plough's beam
COLLAR = [(22.75, 15.6), (22.7, 17.8), (22.45, 20.3), (22.1, 23.2), (21.85, 25.0)]
TRACE = [(22.0, 22.9), (17.8, 24.0), (13.4, 25.0)]
# the wooden plough (an ard), standing a little behind her in the field: the sole along the ground with its iron
# share digging in at the front, the stilt rising back to the angel's hand, the beam reaching forward to the rope
SOLE = [(7.6, 27.45), (7.9, 26.85), (9.4, 26.95), (10.45, 27.15), (10.45, 28.3), (9.3, 28.3), (7.85, 28.15)]
# the iron share: a pointed blade on the front of the sole, digging into the furrow (solid dark iron)
SHARE = [(10.3, 27.1), (10.95, 27.4), (11.75, 28.35), (10.3, 28.35)]
STILT = [(8.2, 27.1), (7.65, 24.0), (7.25, 21.0), (6.96, 18.2), (6.82, 16.1)]
BEAM = [(8.9, 27.0), (10.7, 25.6), (13.7, 24.9)]
# the angel's fist round the stilt (part of the figure), seen from the thumb side: four fingers curled round its
# front (knuckles toward the ox), the thumb wrapped across them; the handle's end shows above the fist (so it reads
# as a grip, not a thumbs-up). Points are (along the stilt, across it toward the ox).
GRIP = (np.array([7.3, 18.9]), np.array([-0.1, -0.995]), np.array([0.995, -0.1]))
HAND = [(-1.35, -0.6), (-1.45, 0.3), (-1.2, 1.0), (-0.75, 1.35), (-0.45, 1.15), (-0.2, 1.45), (0.1, 1.25),
        (0.35, 1.5), (0.65, 1.3), (0.95, 1.45), (1.3, 1.05), (1.45, 0.35), (1.35, -0.35), (1.0, -0.9),
        (0.35, -1.2), (-0.5, -1.25)]
# the finger partings at the knuckles, and the thumb wrapped across the front of the fist
HAND_LINES = [[(-0.45, 1.1), (-0.5, 0.55)], [(0.1, 1.2), (0.05, 0.6)], [(0.65, 1.25), (0.6, 0.65)],
              [(1.0, -0.55), (0.75, 0.05), (0.45, 0.6), (0.05, 0.75)]]
# the sleeve comes in from outside the window to the wrist, a wide angel's sleeve with a gold cuff
SLEEVE = [(1.6, 17.2), (3.7, 18.0), (5.95, 19.4)]
CUFF = (0.66,)               # the cuff: where it starts along the sleeve (0..1); it runs to the wrist


def grip(pts):
    T, U, N = GRIP
    return [tuple(T + U * a + N * b) for a, b in pts]


# the angel's near wing arches along the rim of the window (it belongs to the frame: drawn in mm on the coin, on
# arcs round the coin's centre): gold coverts along its leading edge just inside the rim, long white feathers whose
# rounded ends face into the picture; the far wing shows beyond it as a second, shadowed row of feather ends.
C0 = np.array([17.5, 17.5])
WING_ARC = (180.0, 233.0)       # from the root (left, behind the sleeve) to the tip (up by the collar), deg round C0
WING_R = dict(lead=15.4, cov=12.5, tips=9.7, tip_taper=0.6)   # radii: leading edge, coverts' edge, feather ends
WING_N = 5                      # flight feathers
FAR_SHIFT = (0.95, 0.7)        # the far wing: the near one moved this far (mm)


def arc_pt(a_deg, r):
    a = np.radians(a_deg)
    return C0 + r * np.array([np.cos(a), np.sin(a)])


def wing_mm():
    """The near wing (mm): its outline, coverts, the feather partings and the coverts' edge."""
    a0, a1 = WING_ARC
    R = WING_R
    # the radius of the feather ends tapers toward the tip (the wing narrows to a point by the collar)
    def r_tip(t):
        return R["tips"] + (R["lead"] - R["tips"]) * R["tip_taper"] * t ** 2.2
    def r_cov(t):
        return R["cov"] + (R["lead"] - R["cov"]) * 0.45 * t ** 2
    le = [tuple(arc_pt(a, R["lead"])) for a in np.linspace(a0, a1, 12)]
    tt = np.linspace(1.0, 0.0, WING_N + 1)                     # tip -> root
    valleys = [tuple(arc_pt(a0 + (a1 - a0) * t, r_tip(t))) for t in tt]
    valleys[0] = tuple(arc_pt(a1 + 0.5, R["lead"] - 0.2))
    tc = np.linspace(0.93, 0.0, WING_N + 2)
    cov = [tuple(arc_pt(a0 + (a1 - a0) * t, r_cov(t))) for t in tc]
    W = angel_wing(le=le, valleys=valleys, root=[tuple(arc_pt(a0 - 3, R["lead"]))], cov=cov,
                   depth=-1.0, cov_depth=-0.42, sweep=0.2, rake=-6.5, skip=1)
    return W


HALO_AT, HALO_R = (1.7, 0.45), 3.7    # her nimbus: centre in the head frame (s, h), radius (mm)

# the chapel on the horizon (a nave with a bell-gable on its west end), in front of the rising sun
CHAPEL = dict(nave=[(26.35, Y_H + 0.1), (26.35, 12.55), (27.5, 11.6), (29.1, 12.55), (29.1, Y_H + 0.1)],
              belfry=[(25.55, Y_H + 0.1), (25.55, 11.0), (26.05, 10.45), (26.55, 11.0), (26.55, Y_H + 0.1)],
              cross=(26.05, 9.75), door=(27.95, Y_H + 0.1, 0.42, 1.05))


def build(style):
    O = ox(POSE)
    body = O["body"]

    collar = blade(COLLAR, [1.15, 1.2, 1.2, 1.15, 1.1], n=8).intersection(body)
    trace = curve(TRACE, n=10)
    sole = smooth(SOLE, n=4)
    share = Polygon(SHARE).buffer(0.12, 8).buffer(-0.12, 8)
    stilt = blade(STILT, [1.05, 1.0, 0.98, 0.95, 0.95], n=8)
    beam = blade(BEAM, [1.05, 1.0, 0.95], n=8)
    plough = unary_union([sole, share, stilt, beam]).buffer(0.1).buffer(-0.1)
    hand = smooth(grip(HAND), n=6)
    trace_g = trace.buffer(0.27, 8)

    parts = O["parts"] + [plough, hand, trace_g]
    # the beam passes in front of her near hind leg; the rope is solid lead, so what it crosses doesn't matter
    leads = [l.difference(beam.buffer(-0.02)) for l in O["leads"]]
    leads += [collar.boundary.intersection(body)]
    leads += [g.difference(beam).difference(collar) for g in (trace, LineString(catmull(np.array(TRACE) + [0, 0.22], n=10)))]
    leads += [sole.boundary.difference(stilt.buffer(-0.02)).difference(beam.buffer(-0.02)), share.boundary,
              stilt.boundary.difference(hand.buffer(-0.02)), beam.boundary, hand.boundary]
    leads += lead_fill(share.buffer(-0.05), 0.15)            # the iron share is solid dark

    def role_of(pt, pane):
        if hand.buffer(0.02).contains(pt):
            return "hand"
        if collar.buffer(0.02).contains(pt):
            return "collar"
        if share.buffer(0.02).contains(pt):
            return "iron"
        if beam.buffer(0.02).contains(pt):
            return "wood_beam"
        if stilt.buffer(0.02).contains(pt):
            return "wood_stilt"
        if plough.buffer(0.02).contains(pt):
            return "wood"
        return O["role"](pt)

    Wg = wing_mm()
    # (the near wing is painted over it; it stops short of the collar, where it would only leave crumbs of sky)
    far_wing = affinity.translate(Wg["wing"], *FAR_SHIFT).difference(Point(17.5, 8.6).buffer(8.4, 64))
    sleeve = blade(SLEEVE, [2.2, 2.3, 2.6], n=8).difference(hand)
    # the cuff: a band of gold braid across the sleeve just above the wrist
    sl = curve(SLEEVE, n=10)
    c0 = np.array(sl.interpolate(sl.length * CUFF[0]).coords[0])
    dv = np.array(sl.interpolate(sl.length * CUFF[0] + 0.1).coords[0]) - c0
    dv /= np.linalg.norm(dv)
    nv = np.array([-dv[1], dv[0]])
    c1 = c0 + dv * 6.0                                  # (to the end of the sleeve, at the wrist)
    cuff = Polygon([tuple(c0 + nv * 3), tuple(c1 + nv * 3), tuple(c1 - nv * 3), tuple(c0 - nv * 3)]).intersection(sleeve)

    def scenery(ctx, fr):
        T = ctx.T
        sc, sr = ctx.Tp([SUN[0]])[0], SUN[1] * ctx.k
        yh = sc[1]
        above = box(-5, -5, 40, yh)
        regs = [{"poly": above, "role": "dawn"}]
        # the sunrise: a fan of rays from the sun across the sky
        corona = Point(*sc).buffer(sr + CORONA * ctx.k, 64).intersection(above)
        angel = unary_union([Wg["wing"], far_wing, T(sleeve)])
        sky = fr["avail"].intersection(above).difference(corona).difference(angel)
        ANG = fan_angles(sky, sc, -180.0, 0.0, w_min=11.0, w_max=19.0, step=0.5)
        for i, (a0, a1) in enumerate(zip(ANG[:-1], ANG[1:])):
            pts = [tuple(sc)] + [tuple(sc + 40 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                 for a in np.linspace(a0, a1, 6)]
            regs.append({"poly": Polygon(pts), "role": "ray" if i % 2 else "dawn"})
        regs.append({"poly": corona, "role": "corona"})
        regs.append({"poly": Point(*sc).buffer(sr, 64).intersection(above), "role": "sun"})
        # the chapel
        nave = T(Polygon(CHAPEL["nave"]))
        belfry = T(Polygon(CHAPEL["belfry"]))
        cx, cy = CHAPEL["cross"]
        cross = T(unary_union([box(cx - 0.17, cy - 0.45, cx + 0.17, cy + 0.75), box(cx - 0.45, cy - 0.17, cx + 0.45, cy + 0.17)]))
        dx, dy, dw, dh = CHAPEL["door"]
        door = T(unary_union([box(dx - dw, dy - dh + dw, dx + dw, dy), Point(dx, dy - dh + dw).buffer(dw, 16)]))
        # (the little iron cross on the bell-gable is too slender for glass: solid lead)
        regs += [{"poly": nave, "role": "wall"},
                 {"poly": unary_union([belfry, cross]), "role": "wall", "leads": lead_fill(cross.buffer(-0.02), 0.12)},
                 {"poly": door, "role": "door"}]
        # the field: strips of furrows running to the chapel. Near the horizon the strips would be too thin to
        # lead, so they merge as they recede: every furrow lead in the near field, every other one in the middle
        # field (above a headland), none in the far field (painted furrows only)
        regs.append({"poly": box(-5, yh, 40, 40), "role": "furrow_far"})
        xs = np.arange(-40.0, 70.0, FURROW_W)            # where the furrow leads cross the bottom of the coin
        yb = 32.6

        def wedge(x0, x1, y0):
            pa = sc + (np.array([x0, yb]) - sc) * 3
            pb = sc + (np.array([x1, yb]) - sc) * 3
            return Polygon([tuple(sc), tuple(pa), tuple(pb)]).intersection(box(-5, y0, 40, 40))

        for i in range(0, len(xs) - 2, 2):
            regs.append({"poly": wedge(xs[i], xs[i + 2], yh + HEADLAND[0]), "role": "furrow_a" if i % 4 else "furrow_b"})
        for i in range(len(xs) - 1):
            regs.append({"poly": wedge(xs[i], xs[i + 1], yh + HEADLAND[1]), "role": "furrow_a" if i % 2 else "furrow_b"})
        # the angel, just outside the window: the far wing, the near wing and its coverts, the sleeve
        regs.append({"poly": far_wing, "role": "feather_far"})
        hand_mm = T(hand)        # (a parting that would meet the hand at a slant is left out: that feather is wider)
        partings = [l for l in Wg["partings"] if l.distance(hand_mm) > 0.6]
        regs.append({"poly": Wg["wing"], "role": "feather", "leads": [Wg["cov_edge"]] + partings})
        regs.append({"poly": Wg["coverts"], "role": "coverts"})
        regs.append({"poly": T(sleeve), "role": "sleeve"})
        regs.append({"poly": T(cuff), "role": "cuff"})
        regs = tidy(regs, fr["avail"], min_w=1.05, hard=("sun", "wall", "door", "sleeve", "cuff", "feather",
                                                         "feather_far", "coverts"))
        return regs + seal_field(fr["avail"])

    # ---------------- textures (mm) ----------------
    def t_furrow(pane, ctx, dark):
        """Ploughed earth: furrow lines running to the chapel. They converge, but drop out in turn as they close
        in (every other line stops where its neighbours would come closer than `gap`), so they never crowd."""
        reg = pane.buffer(-0.12)
        sc = ctx.Tp([VP])[0]
        gap = 0.42 if dark else 1.1
        da = np.radians(0.25)
        out = []
        for j in range(0, int(np.pi / da) + 1):
            a = j * da
            lv = 0
            while j and j % (2 ** (lv + 1)) == 0 and lv < 12:
                lv += 1
            r0 = gap / (da * 2 ** lv) if j else 0.0           # this line's neighbours are 2^lv steps away
            d = np.array([np.cos(a), np.sin(a)])
            out += flat(LineString([sc + d * max(r0, 1.0), sc + d * 50]).intersection(reg))
        return [l for l in out if l.length > 0.3]

    def t_corona(pane, ctx):
        """The glow round the rising sun: rings."""
        sc = Point(*ctx.Tp([SUN[0]])[0])
        reg = pane.buffer(-0.1)
        out = []
        for r in np.arange(SUN[1] * ctx.k + 0.4, (SUN[1] + CORONA) * ctx.k + 0.5, 0.4):
            out += flat(sc.buffer(r, 128).exterior.intersection(reg))
        return [l for l in out if l.length > 0.3]

    def t_ray(pane, ctx):
        sc = ctx.Tp([SUN[0]])[0]
        reg = pane.buffer(-0.12)
        out = []
        for a in np.linspace(np.pi, 2 * np.pi, 140):
            out += flat(LineString([sc, sc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        return out

    def t_sleeve(pane, ctx):
        """The angel's white sleeve: soft folds of drapery running down the arm."""
        sl = ctx.T(curve(SLEEVE, n=10))
        reg = pane.buffer(-0.12)
        out = []
        for d in np.arange(-1.4, 1.41, 0.3):
            out += flat(sl.parallel_offset(abs(d), "left" if d > 0 else "right").intersection(reg)) if d else flat(sl.intersection(reg))
        return [l for l in out if l.length > 0.3]

    def t_cuff(pane, ctx):
        """Gold braid: a row of beads across the cuff."""
        sl = ctx.T(curve(SLEEVE, n=10))
        reg = pane.buffer(-0.16)
        c = reg.centroid if not reg.is_empty else pane.centroid
        p0 = sl.interpolate(sl.project(c))
        dv = np.array(sl.interpolate(sl.project(c) + 0.1).coords[0]) - np.array(p0.coords[0])
        nv = np.array([-dv[1], dv[0]]) / np.linalg.norm(dv)
        out = []
        for t in np.arange(-1.5, 1.51, 0.45):
            q = Point(*(np.array(c.coords[0]) + nv * t))
            if reg.contains(q.buffer(0.1)):
                out.append(LineString(q.buffer(0.1, 10).exterior.coords))
        return out

    tex = ox_textures(O)
    tex.update(wing_textures(lambda ctx: Wg["cov_edge"]))
    tex.update({"furrow_a": lambda p, c: t_furrow(p, c, True), "furrow_b": lambda p, c: t_furrow(p, c, False),
                "furrow_far": lambda p, c: t_furrow(p, c, True),
                "ray": t_ray, "corona": t_corona, "dawn": lambda p, c: hatch(p.buffer(-0.1), 0.45, 0),
                "sun": lambda p, c: tex_dots(p, 0.55, 0.08),                        # gold
                "wall": lambda p, c: [],
                "door": lambda p, c: hatch(p.buffer(-0.04), 0.2, 45) + hatch(p.buffer(-0.04), 0.2, -45),
                "feather_far": lambda p, c: hatch(p.buffer(-0.08), 0.34, 60),
                "hand": lambda p, c: [], "seal": lambda p, c: [], "sleeve": t_sleeve, "cuff": t_cuff,
                "collar": lambda p, c: hatch(p.buffer(-0.08), 0.28, 0),
                "wood": lambda p, c: hatch(p.buffer(-0.1), 0.32, 8),
                "wood_beam": lambda p, c: hatch(p.buffer(-0.1), 0.32, -26),
                "wood_stilt": lambda p, c: hatch(p.buffer(-0.1), 0.32, 70),
                "iron": lambda p, c: hatch(p.buffer(-0.06), 0.25, 45) + hatch(p.buffer(-0.06), 0.25, -45)})
    return lighten(Subject(
        name="bovina-ox",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=O["details"] + [O["brow"]] + [LineString(grip(k)) for k in HAND_LINES],
        eyes=[O["eye"]],
        halo=(O["H"](*HALO_AT), HALO_R),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    ), scenery=False)
