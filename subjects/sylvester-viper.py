"""Sylvester the Viper - Malta, after the shipwreck (Acts 28:1-6). Front; reverse: sylvester-viper-ireland.

"When Paul had gathered a bundle of sticks, and laid them on the fire, there came a viper out of the heat,
and fastened on his hand ... And he shook off the beast into the fire, and felt no harm." Sylvester had only
crawled into the sticks to get warm.

On the beach of Malta after the wreck, Sylvester (the shared figure in _sylvester_viper_common.py) sits
coiled on the brushwood of the campfire, haloed, unharmed in the middle of the flames, his neck raised
in an arch and his head turned up toward the hand that has just shaken him off: a big round eye glancing
up under a worried brow, a blush, an awkward grin, the forked tongue out. Paul's hand, palm down with the
fingers still spread from the flick, reaches in from the right out of a sleeve and cuff. Red and gold
tongues of flame rise round him (a tall blaze on the left, one inside the arch of his neck, one under his
head), the sticks of the fire criss-cross under the coil on the sand, and the wrecked ship lies heeled over
on a rock out to sea on the right, its bow up and its mast snapped. The sky is wedges of light from the hole.

Design units are mm on the medallion. Two long sticks of the fire run out to the ring (cut by it) and pin the
builder's placement at about 1:1. Y points down.

Generator notes (worked around here, the library is unchanged):
  * The coil is drawn as stretches of tube cut where the body turns (see Body in the common file): each
    stretch is one depth, painted far to near, so every lead ends on another lead.
  * Narrow wedges of sand where a stick slides under the coil at a shallow angle are closed into the stick.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _sylvester_viper_common import (Body, HeadFrame, blade, body_textures, catmull, clean, flat, hatch,  # noqa: E402
                                     resample, smooth, tidy, viper_head, wedge)

from medallion_lib import Subject, polys, tex_dots  # noqa: E402

C0, HOLE = np.array([17.5, 17.5]), np.array([17.5, 8.6])
RIM = 14.69                       # the subject's limit inside the ring

# ---- Sylvester, coiled on the brushwood: a flat spiral of 1.3 turns seen from a little above (24 deg), the
# tail tip tucked in at the front, the neck rising out of the middle in an arch, the head turned up ----
COIL = dict(cx=15.2, cy=26.0, R0=7.2, pitch=3.0, elev=24, t0=0.62 * np.pi, turns=1.3, dome=1.0)
HEAD_AT, HEAD_ANG, HEAD_K = (21.6, 19.4), 24, 1.2
NECK = [(16.2, 21.8), (16.0, 19.6), (17.4, 18.0), (19.8, 18.1)]
W_BODY, W_NECK, TAIL = 3.0, 2.5, 5.0

Y_H = 20.6                        # the sea's horizon
Y_B = 27.0                        # the top of the beach


def sylvester():
    """Sylvester coiled (mm). Returns (Body, head dict, HeadFrame)."""
    E = np.radians(COIL["elev"])
    t0 = COIL["t0"]
    t = np.linspace(t0, t0 + COIL["turns"] * 2 * np.pi, 1500)
    R = COIL["R0"] - COIL["pitch"] * (t - t0) / (2 * np.pi)
    z = COIL["dome"] * (t - t0) / (t[-1] - t0)
    helix = np.c_[COIL["cx"] + R * np.cos(t), COIL["cy"] - z + np.sin(E) * R * np.sin(t)]
    dep = R * np.sin(t) * np.cos(E) + z * np.sin(E)
    # the neck: continue smoothly out of the inner loop, rising to the head
    lead_in = [tuple(helix[-60]), tuple(helix[-30]), tuple(helix[-1])]
    neck = catmull(lead_in + NECK + [HEAD_AT], n=30)[2 * 30 + 1:]
    c = np.vstack([helix, neck])
    nd = np.interp(np.linspace(0, 1, len(neck)), [0, 0.2, 1], [dep[-1], dep.max() + 1, dep.max() + 4])
    s_orig = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    c2, ss = resample(c, 0.06)
    d2 = np.interp(ss, s_orig, np.r_[dep, nd])
    Lh, Lt = s_orig[len(helix) - 1], ss[-1]
    w = np.interp(ss, [0, TAIL, Lh, Lt - 1.5, Lt], [0.45, W_BODY, W_BODY * 0.94, W_NECK, W_NECK])
    H = HeadFrame(HEAD_AT, HEAD_ANG, HEAD_K, 1)
    hd = viper_head(H, gaze=(0.2, -0.26))
    B = Body(c2, w, d2, head=hd["head"], turns=Lh, diamonds=(TAIL * 0.8, Lt - 2.2), dlen=1.15, back=0.0,
             fill_holes=True)
    return B, hd, H


# ---- the campfire: brushwood under him (two long sticks reach the ring and pin the layout at 1:1),
# tongues of flame round him ----
def ring_pt(deg, r=RIM + 2):
    a = np.radians(deg)
    return (C0[0] + r * np.cos(a), C0[1] + r * np.sin(a))


STICKS = [  # centreline (mm), width: two long sticks reach the ring and lie under him; two cross in front
    ([ring_pt(131), (12.6, 28.0), (17.6, 27.0)], 1.15),
    ([ring_pt(49), (22.4, 28.0), (17.4, 27.0)], 1.15),
    ([(11.0, 31.2), (16.2, 28.9), (22.4, 26.3)], 1.05),
    ([(24.0, 31.2), (18.8, 28.9), (12.6, 26.3)], 1.05),
]
FLAMES = [  # centreline (from the fire's heart up to the tip), widths, glass; painted back to front.
    # Each tongue is widest where it leaves him and tapers all the way to a curling tip.
    # the blaze on the left, rising into the left shoulder
    ([(10.6, 28.4), (8.4, 24.8), (8.8, 21.0), (7.4, 17.6), (8.0, 14.6), (7.0, 12.2)], [6.0, 5.6, 4.6, 3.2, 1.6, 0.1], "fire_red"),
    ([(12.4, 28.4), (12.0, 25.0), (12.9, 21.6), (12.2, 18.8), (13.2, 16.6)], [4.0, 3.8, 3.0, 1.6, 0.1], "fire_red"),
    ([(7.6, 28.6), (5.8, 26.2), (5.6, 23.6), (4.6, 21.6)], [3.4, 3.2, 2.0, 0.1], "fire_red"),
    ([(10.0, 28.4), (9.0, 25.4), (9.6, 22.0), (8.8, 19.0), (9.6, 16.6)], [3.2, 3.2, 2.6, 1.4, 0.1], "fire_gold"),
    ([(12.4, 28.4), (12.2, 25.6), (12.8, 23.0), (12.4, 20.8)], [1.8, 1.8, 1.2, 0.1], "fire_gold"),
    # one rising inside the arch of his neck
    ([(16.6, 28.0), (15.8, 25.0), (17.0, 22.4), (16.4, 20.6), (17.2, 19.4)], [4.4, 4.4, 3.4, 1.8, 0.1], "fire_red"),
    ([(16.8, 28.0), (16.4, 25.6), (17.2, 23.6), (16.8, 22.0)], [2.6, 2.6, 1.8, 0.1], "fire_gold"),
    # and under his head, to the right
    ([(22.8, 28.4), (24.6, 26.4), (24.4, 24.8), (25.4, 23.6), (26.9, 23.3)], [4.0, 3.6, 2.6, 1.3, 0.1], "fire_red"),
    ([(23.4, 28.4), (24.8, 26.8), (24.6, 25.6), (25.3, 24.8)], [2.0, 1.8, 1.2, 0.1], "fire_gold"),
]

# ---- Paul's hand: reaching in from the right, palm down, fingers spread: he has just shaken the
# viper off into the fire ----
HAND_AT, HAND_DIR, HAND_K, HAND_SPREAD = (28.8, 12.0), 148, 0.9, 1.4


def hand_shapes():
    """A right hand seen from the back, palm down, fingers spread in a fan (local: x along the hand from
    the wrist, y across it, + = thumb side). Returns (hand, sleeve, cuff, knuckle lines) in mm."""
    a = np.radians(HAND_DIR)
    U = np.array([np.cos(a), np.sin(a)]) * HAND_K
    V = np.array([-np.sin(a), np.cos(a)]) * HAND_K
    T = lambda pts: [tuple(np.asarray(HAND_AT) + U * x + V * y) for x, y in pts]
    k = max(HAND_K, 1.0)                           # fingers and thumb keep their width (>= 0.9 mm) when small
    palm = smooth(T([(-0.3, -1.15), (0.8, -1.4), (2.0, -1.55), (2.75, -1.3), (3.0, -0.3), (2.95, 0.8), (2.6, 1.45),
                     (1.6, 1.55), (0.6, 1.3), (-0.3, 1.1)]), n=10)
    fingers = []
    for (bx, by), dg, ln, wd in [((2.55, -1.0), -22, 2.15, 0.98), ((2.85, -0.33), -7, 2.55, 1.0),
                                 ((2.85, 0.38), 8, 2.4, 1.0), ((2.55, 1.05), 23, 1.95, 0.95)]:
        d = np.array([np.cos(np.radians(dg * HAND_SPREAD)), np.sin(np.radians(dg * HAND_SPREAD))])
        p0, p1 = np.array([bx, by]) - d * 0.7, np.array([bx, by]) + d * ln
        cl = [tuple(p0), (bx, by), tuple((np.array([bx, by]) + p1) / 2), tuple(p1)]
        f = blade(T(cl), [wd * k, wd * k, wd * 0.96 * k, wd * 0.86 * k], n=8)
        fingers.append(f.union(Point(*T([tuple(p1)])[0]).buffer(wd * 0.43 * k, 20)))
    tcl = [(0.9, 0.9), (1.7, 1.75), (2.4, 2.45), (2.85, 2.8)]
    thumb = blade(T(tcl), [1.15 * k, 1.05 * k, 0.98 * k, 0.9 * k], n=8).union(Point(*T([tcl[-1]])[0]).buffer(0.45 * k, 20))
    hand = unary_union([palm, thumb] + fingers).buffer(0.12).buffer(-0.12)
    sleeve = Polygon(T([(-0.25, -1.3), (-0.25, 1.25), (-7.0, 3.0), (-7.0, -3.2)]))
    cuff = Polygon(T([(0.4, -1.3), (0.4, 1.25), (-1.6, 1.75), (-1.6, -1.8)]))      # tucked under the palm
    knuckles = [LineString(T([(2.35, -1.25), (2.7, -0.65), (2.85, 0.05), (2.8, 0.75), (2.5, 1.35)]))]
    return hand, sleeve, cuff, knuckles


# ---- the wreck on its rock, out to sea on the right ----
def wreck_shapes():
    """The ship run aground (Acts 27:41), on a rock off the right of the beach: heeled over, the bow stuck fast
    and curling up toward the beach, the stern broken off by the waves (beyond the rim), the mast snapped, a rag
    of sail on it."""
    dx, dy = 0.5, 1.7
    sh = lambda pts: [(x + dx, y + dy) for x, y in pts]
    rocks = Polygon(sh([(26.0, 21.2), (26.6, 19.9), (27.6, 19.4), (28.8, 19.2), (29.9, 19.5), (30.8, 19.9),
                        (33.0, 20.4), (34.0, 21.2)]))
    hull = Polygon(catmull(sh([(34.0, 18.4), (30.2, 18.0), (28.6, 17.6), (27.4, 16.9), (26.9, 16.3), (26.5, 16.6),
                               (26.6, 17.6), (27.6, 18.9), (29.4, 19.6), (34.0, 19.9)]), closed=True, n=8)).buffer(0)
    mast = blade(sh([(29.4, 18.2), (29.9, 16.6), (30.5, 15.4)]), [0.9, 0.85, 0.85], n=6)
    sail = Polygon(sh([(30.2, 15.9), (31.3, 16.4), (30.9, 16.9), (31.1, 17.5), (30.2, 17.2)]))
    return rocks, hull, mast, sail


def build(style):
    B, hd, H = sylvester()
    hand, sleeve, cuff, knuckles = hand_shapes()
    rim = Point(*C0).buffer(RIM, 256)
    sticks = [blade(cl, [w, w, w * 0.95], n=10).intersection(rim) for cl, w in STICKS]
    # each stick as seen: under him, and under the sticks laid after it
    seen = []
    for i, st in enumerate(sticks):
        v = st.difference(B.sil)
        for later in sticks[i + 1:]:
            v = v.difference(later)
        seen.append(clean(v))
    # where a stick slides under him at a shallow angle, the wedge of sand between them would be a sliver:
    # close such gaps into the stick beside them
    sw = unary_union(sticks + [B.sil])
    gaps = sw.buffer(0.5).buffer(-0.5).difference(sw).intersection(rim)
    stick_u = unary_union(sticks)
    for g in polys(gaps):
        if g.area < 0.03 or g.distance(stick_u) > 0.02:
            continue
        i = max(range(len(seen)), key=lambda j: g.buffer(0.05).intersection(seen[j]).area)
        seen[i] = clean(unary_union([seen[i], g.buffer(0.01)]).difference(B.sil))
    wood = clean(unary_union(seen))
    parts = [clean(unary_union([B.sil, hand, wood]).buffer(0.005).buffer(-0.005))]
    leads = list(B.leads) + [l for v in seen for l in flat(v.boundary)]
    rocks, hull, mast, sail = wreck_shapes()
    stick_lines = [LineString(catmull(cl, n=10)) for cl, _ in STICKS]

    def role_of(pt, pane):
        if hd["head"].buffer(-0.05).contains(pt):
            return "v_head"
        if hand.buffer(0.02).contains(pt):
            return "palm"
        if B.sil.buffer(0.02).contains(pt):
            return B.role(pt)
        return "wood"

    RAYS = [-100, -76, -52, -28, -6, 16, 60, 130, 162, 186, 208, 232, 256, 280]

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.array(fr["hole_c"])
        regs = []
        for i, (a0, a1) in enumerate(zip(RAYS[:-1], RAYS[1:])):
            regs.append({"poly": wedge(hc, a0, a1), "role": "sky_clear" if i % 2 else "sky"})
        big = 60
        regs.append({"poly": ctx.T(box(-big, Y_H, big, big)), "role": "sea"})
        regs.append({"poly": ctx.T(rocks), "role": "rock"})
        regs.append({"poly": ctx.T(mast), "role": "spar"})
        regs.append({"poly": ctx.T(sail), "role": "sail"})
        regs.append({"poly": ctx.T(hull), "role": "hull"})
        regs.append({"poly": ctx.T(box(-big, Y_B, big, big)), "role": "sand"})
        for cl, ws, tex in FLAMES:
            regs.append({"poly": ctx.T(blade(cl, ws, n=14)), "role": tex, "lead_mm": 0.36})
        regs.append({"poly": ctx.T(sleeve), "role": "sleeve"})
        regs.append({"poly": ctx.T(cuff), "role": "cuff"})
        return tidy(regs, fr["avail"], hard=("sleeve", "cuff", "hull", "spar", "sail", "rock"))

    tex = body_textures()

    def fire_red(pane, ctx):
        return hatch(pane.buffer(-0.07), 0.42, 90)

    def fire_gold(pane, ctx):
        return tex_dots(pane, 0.55, 0.08)

    def sea(pane, ctx):
        """The sea: staggered level dashes."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.25, y1, 0.42)):
            x = x0 - (0.7 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 1.1, y)]).intersection(reg))
                x += 1.5
        return out

    def sand(pane, ctx):
        """Sand: a sparse, irregular stipple (the gold flames have the regular dots)."""
        reg = pane.buffer(-0.18)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(7)
        out = []
        for y in np.arange(y0 + 0.3, y1, 0.62):
            for x in np.arange(x0 + rng.uniform(0, 0.5), x1, 0.9):
                p = np.array([x, y]) + rng.uniform(-0.25, 0.25, 2)
                if reg.contains(Point(*p)):
                    out.append(LineString(Point(*p).buffer(0.05, 6).exterior.coords))
        return out

    def sky(pane, ctx):
        """Sky wedges between the clear ones: plain horizontal lines (blue)."""
        return hatch(pane.buffer(-0.08), 0.5, 0)

    def wood(pane, ctx):
        """Brushwood: grain lines running along each stick."""
        c = pane.representative_point()
        cl = min((ctx.T(l) for l in stick_lines), key=lambda l: l.distance(c))
        p0, p1 = np.array(cl.coords[0]), np.array(cl.coords[-1])
        ang = np.degrees(np.arctan2(*(p1 - p0)[::-1]))
        return hatch(pane.buffer(-0.12), 0.34, ang, 0.3)

    tex.update({"fire_red": fire_red, "fire_gold": fire_gold, "sea": sea, "sand": sand, "wood": wood,
                "palm": lambda p, c: [], "sky": sky, "sky_clear": lambda p, c: [],
                "rock": lambda p, c: hatch(p.buffer(-0.08), 0.3, 45) + hatch(p.buffer(-0.08), 0.3, -45),
                "hull": lambda p, c: hatch(p.buffer(-0.08), 0.34, -24),
                "spar": lambda p, c: hatch(p.buffer(-0.06), 0.3, 80), "sail": lambda p, c: [],
                "sleeve": lambda p, c: hatch(p.buffer(-0.08), 0.42, 45), "cuff": lambda p, c: tex_dots(p, 0.5, 0.07)})
    return Subject(
        name="sylvester-viper",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=hd["details"] + knuckles,
        halo=(tuple(H(1.7, -0.3)), 3.55),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
