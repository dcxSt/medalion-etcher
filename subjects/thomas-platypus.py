"""Thomas the Platypus - Adam names the animals (Genesis 2:19-20). Front of the pair (reverse:
thomas-platypus-doubt).

"Thomas was the last animal brought to Adam to be named, because nobody, including Adam, could decide what he was.
Duck? Beaver? Otter? Adam eventually gave up and left him unnamed for some thousands of years."

Eden at the first morning: light fans from the hole in wedges; the Tree of Life stands in the left shoulder, hung
with fruit, a hedge of bushes runs along the far bank, and the river that waters the garden runs level across the
middle distance. The animals Adam has just named walk away to the left, each one clean dark silhouette with clear
gaps between: the elephant (domed head, hanging trunk, pillar legs) and the lion (shaggy mane, S-curved tail with a
tuft) along the near bank, and the rabbit, already far ahead, sitting up on the far bank with its long ears. Thomas,
last in the queue and much the biggest (hierarchical scale, as in medieval windows), stands in the foreground,
haloed, presenting himself: bill raised toward Adam, the broad cross-hatched beaver's tail held out behind, webbed
feet planted, eye half-lidded and patient. Adam is only his bare right forearm, rising from the lower right edge:
the hand hovers above Thomas with its index finger raised (the knuckles of the curled fingers in a row along the top
of the fist, so it can't read as a thumbs-up), the "ah - one moment" of a man who has named every beast in the
garden and has just met this one. The finger stays raised. Thomas waits, with dignity.

Design units are mm on the medallion; the builder lands at about 1:1. All scenery is drawn in design units and
mapped through ctx.T, so it follows the placement. Thomas is the shared figure of _thomas_platypus_common.py.
The two contacts that set the fit: Thomas's tail and feet on the ring at the bottom, Adam's hand at the right.
Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _thomas_platypus_common as tp  # noqa: E402
import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject  # noqa: E402

# ---------------- Thomas ----------------
POSE = dict(
    head=((11.0, -4.9), 26.0),
    legs={
        "fore_near": {"joints": [(8.4, -3.0), (8.6, -1.6), (9.0, -0.9)], "widths": [2.2, 1.5, 1.2], "foot": (8.6, 0.0)},
        "hind_near": {"joints": [(2.6, -3.4), (2.9, -1.8), (3.2, -0.9)], "widths": [2.6, 1.7, 1.2], "foot": (2.8, 0.0)},
    },
    tail_lift=26.0,
    belly_line=tp.curve([(14.0, -2.2), (11.0, -2.8), (8.6, -2.8), (6.0, -2.6), (3.6, -2.75), (1.4, -3.3),
                         (-0.5, -4.4)], n=12),
    face_line=tp.curve([(9.9, -7.0), (10.2, -5.2), (10.5, -3.2), (10.7, -1.0)], n=8),
    thigh_line=tp.curve([(4.4, -6.5), (4.6, -4.4), (4.35, -3.2), (4.1, -2.75)], n=8),     # ends on the belly line
    look=(0.7, -0.7),
    lid=0.42,
)
PLACE = dict(k=0.97, off=(11.8, 31.0))   # Thomas's scale and where his rump and feet land (x, ground y)

FAR_BANK, NEAR_BANK = 18.6, 22.6         # the river runs level behind the procession (mm)
PROC_Y = 23.6                            # the procession walks along the near bank (mm)
RABBIT_AT = (10.6, 0.76)                 # the rabbit, far ahead on the far bank: x, scale
TREE_LOBES = [(4.9, 12.6, 1.9), (8.7, 12.7, 1.8), (6.7, 10.2, 2.4), (3.7, 8.7, 1.9), (9.3, 9.1, 1.6), (6.9, 6.9, 1.9)]
TREE_FRUIT = [(6.6, 11.7), (8.4, 8.9), (4.7, 13.3)]


# ---------------- the animals already named, walking away to the left (mm, facing left) ----------------
# Each is ONE pane of dark glass with no inner leads: a clean silhouette that reads by its outline alone.
def solid_sil(g):
    """The silhouette with any pinholes filled (a gap pinched between legs would be a sliver of glass)."""
    return unary_union([Polygon(p.exterior) for p in ml.polys(g)])


def elephant(x, y, k=1.0):
    """An elephant walking left: a high domed head, the trunk hanging and curling forward at the tip, a sloping back,
    two pairs of pillar legs (each pair notched between its feet), a thin tail with a tuft. Local units: x from the
    trunk, y up from the ground (-). Returns {"sil"}."""
    P = lambda pts: [(x + k * a, y + k * b) for a, b in pts]
    body = tp.smooth(P([(1.05, -4.3), (1.5, -5.1), (2.4, -5.45), (3.2, -5.25), (3.6, -5.0), (4.7, -4.85), (5.9, -4.6),
                        (6.8, -4.1), (7.2, -3.2), (7.05, -2.3), (6.5, -1.95), (5.0, -1.85), (3.4, -1.9), (2.3, -2.2),
                        (1.7, -2.7), (1.15, -3.3)]), n=10)
    trunk = tp.blade(P([(1.35, -3.7), (0.75, -2.8), (0.5, -1.7), (0.55, -0.8), (0.15, -0.3)]),
                     [1.45, 1.2, 1.05, 0.95, 0.9], n=8)
    legs = []
    for a in (2.75, 5.85):                       # each pair: one pillar, a notch between the near and far foot
        pair = tp.smooth(P([(a - 0.95, -2.3), (a + 0.95, -2.3), (a + 1.0, -0.02), (a + 0.12, -0.02), (a, -0.55),
                            (a - 0.12, -0.02), (a - 1.0, -0.02)]), n=3)
        legs.append(pair)
    tail = tp.blade(P([(7.1, -3.6), (7.45, -2.9), (7.55, -2.2)]), [0.5, 0.42, 0.4], n=6)
    tuft = Point(*P([(7.55, -2.05)])[0]).buffer(0.26 * k, 12)          # small enough to etch solid
    return dict(sil=solid_sil(unary_union([body, trunk, tail, tuft] + legs).buffer(0.06).buffer(-0.06)))


def lion(x, y, k=1.0):
    """A lion walking left: a big shaggy mane (a disc with a scalloped edge) round a square muzzle, a lean body, two
    pairs of slim legs striding, the tail curving up in an S to a tuft. Returns {"sil"}."""
    P = lambda pts: [(x + k * a, y + k * b) for a, b in pts]
    mane_c, mane_r = np.array([1.85, -3.25]), 1.6
    rim = [mane_c + mane_r * 0.86 * np.array([np.cos(t), np.sin(t)]) for t in np.radians(np.arange(100, 400, 33))]
    mane = unary_union([Point(*P([tuple(mane_c)])[0]).buffer(mane_r * k * 0.86, 32)] +
                       [Point(*P([tuple(c)])[0]).buffer(0.42 * k, 16) for c in rim])        # a scalloped edge
    muzzle = tp.smooth(P([(-0.25, -2.55), (-0.2, -3.25), (0.6, -3.5), (0.9, -2.6), (0.5, -2.2)]), n=6)
    body = tp.smooth(P([(2.5, -3.7), (4.0, -3.45), (5.3, -3.55), (6.0, -3.3), (6.2, -2.6), (5.9, -2.0), (4.5, -1.9),
                        (3.0, -1.95), (2.0, -2.2)]), n=10)
    legs = [tp.blade(P([(a, -2.4), (a + da * 0.5, -1.2), (a + da, -0.03)]), [0.95, 0.85, 0.9], n=6)
            for a, da in ((2.55, -0.85), (3.05, 0.75), (5.15, -0.75), (5.65, 0.8))]     # striding: feet well apart
    tail = tp.blade(P([(6.0, -3.1), (6.7, -2.9), (7.15, -3.4), (7.0, -4.1), (7.15, -4.55)]),
                    [0.45, 0.42, 0.4, 0.4, 0.4], n=6)
    tuft = Point(*P([(7.3, -4.85)])[0]).buffer(0.66 * k, 16)
    return dict(sil=solid_sil(unary_union([body, mane, muzzle, tail, tuft] + legs).buffer(0.06).buffer(-0.06)))


def rabbit(x, y, k=1.0):
    """A rabbit sitting up, facing left (the classic silhouette): a big round haunch, a round head with a short
    muzzle, two long ears in a V (the near one upright, the far one leaning back), a cotton tail. Returns {"sil"}."""
    P = lambda pts: [(x + k * a, y + k * b) for a, b in pts]
    body = tp.smooth(P([(1.15, -2.3), (1.9, -2.85), (2.9, -2.75), (3.6, -2.0), (3.75, -1.0), (3.4, -0.2), (2.6, 0.0),
                        (1.4, 0.0), (0.55, -0.05), (0.55, -0.45), (1.05, -0.65), (1.0, -1.5)]), n=10)
    head = tp.smooth(P([(-0.05, -2.75), (0.25, -3.3), (0.95, -3.6), (1.65, -3.35), (1.8, -2.75), (1.4, -2.3),
                        (0.6, -2.2), (0.1, -2.4)]), n=8)
    ear_near = tp.blade(P([(0.9, -3.35), (0.82, -4.6), (0.75, -5.85)]), [1.05, 1.05, 0.85], n=8)
    ear_far = tp.blade(P([(1.55, -3.3), (2.2, -4.4), (2.95, -5.35)]), [1.0, 1.0, 0.8], n=8)
    tail = Point(*P([(3.75, -1.7)])[0]).buffer(0.6 * k, 16)
    return dict(sil=solid_sil(unary_union([body, head, ear_near, ear_far, tail]).buffer(0.06).buffer(-0.06)))


# ---------------- Adam's hand (mm): his forearm raised, index finger up ----------------
HAND_AT = (28.0, 14.6)     # the wrist
HAND_ANG = -8.0            # lean of the hand from upright (deg, - = top leaning toward Thomas)
FOREARM_ANG = 6.0          # the forearm runs down to the rim at the lower right (deg from straight down)
HAND_K = 1.1


def adam_hand(at, ang, k=1.0):
    """Adam's right forearm rising bare from below the right edge, the hand held up in line with it, seen from the
    back: the index finger straight up from the top of the fist, and beside its root the knuckles of the other three
    fingers, curled into the palm, in a row along the top of the fist (the row on top is what makes it a raised
    index and not a thumbs-up, whose curled fingers stack down the front); the thumb tucked out of sight in front,
    showing as a soft bulge low on the front edge. Local units: wrist at (0, 0), the hand pointing up (-y).
    Returns (forearm, hand, painted lines) in mm."""
    a = np.radians(ang)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    at = np.asarray(at, float)
    T = lambda pts: [tuple(at + k * (R @ np.array(p))) for p in pts]
    fist = tp.smooth(T([(-1.2, 0.25), (-1.45, -0.45), (-1.6, -1.1), (-1.45, -1.7), (-1.45, -2.4), (-1.2, -2.95),
                        (-0.35, -3.05),
                        (0.0, -3.35), (0.42, -3.05),          # middle finger's knuckle
                        (0.72, -3.15), (1.05, -2.8),          # ring finger's
                        (1.28, -2.75), (1.5, -2.25),          # little finger's
                        (1.45, -1.2), (1.25, 0.25)]), n=8)
    # the index finger: long and slim (a thumb would be short and stubby), straight up
    finger = tp.smooth(T([(-1.45, -2.5), (-1.45, -4.3), (-1.35, -6.1), (-1.0, -6.75), (-0.5, -6.7), (-0.25, -6.1),
                          (-0.3, -4.3), (-0.3, -2.65)]), n=8)
    hand = unary_union([fist, finger]).buffer(0.08).buffer(-0.08)
    fa = np.radians(FOREARM_ANG - ang)                 # the forearm runs down from the wrist to the rim
    d = np.array([np.sin(fa), np.cos(fa)])
    nv = np.array([d[1], -d[0]])
    w0, w1 = 1.25, 1.45
    forearm = Polygon(T([tuple(-nv * w0 + d * 0.2), tuple(nv * w0 + d * 0.2), tuple(d * 12 + nv * w1),
                         tuple(d * 12 - nv * w1)])).buffer(0)
    lines = [LineString(T([(0.22, -2.95), (0.27, -2.4)])),                        # between the knuckles
             LineString(T([(0.88, -2.82), (0.9, -2.35)]))]
    # (no nail or joint on the finger: inside its lead the glass is only ~0.7 mm wide, too narrow for marks)
    return forearm, hand, lines


def build(style):
    P0 = tp.platypus(POSE)
    P = tp.place(P0, **PLACE)
    animals = [elephant(4.65, PROC_Y, 0.93), lion(12.85, PROC_Y, 0.9),
               rabbit(RABBIT_AT[0], FAR_BANK + 0.05, RABBIT_AT[1])]
    forearm, hand, finger_lines = adam_hand(HAND_AT, HAND_ANG, HAND_K)
    parts = [P["sil"]] + [a["sil"] for a in animals] + [hand]
    leads = list(P["leads"])

    def role_of(pt, pane):
        if P["sil"].buffer(0.02).contains(pt):
            return P["role"](pt)
        if hand.buffer(0.05).contains(pt):
            return "hand"
        return "named"                                    # the animals already named: dark silhouettes

    # ---------------- Eden (design units, through ctx.T so it follows the placement) ----------------
    RAYS = [-100, -80, -58, -36, -16, 4, 24, 44, 66, 90, 114, 136, 156, 176, 198, 220, 240, 260, 280]

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        hc = np.asarray(fr["hole_c"])
        big = 60
        regs = []
        for i, a0 in enumerate(RAYS[:-1]):
            a1 = RAYS[i + 1]
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                 for a in np.linspace(a0, a1, 6)]
            regs.append({"poly": Polygon(pts), "role": "sky_a" if i % 2 else "sky_b"})
        trunk = tp.smooth([(5.9, FAR_BANK - 0.4), (6.6, FAR_BANK - 1.3), (6.95, 15.0), (7.1, 12.0), (7.95, 12.0),
                           (8.0, 15.0), (8.35, FAR_BANK - 1.3), (9.1, FAR_BANK - 0.3)], n=6)
        regs.append({"poly": ctx.T(trunk), "role": "bark"})
        for i, (x, y, r) in enumerate(TREE_LOBES):
            regs.append({"poly": ctx.T(Point(x, y).buffer(r, 64)), "role": "leaves_a" if i % 2 else "leaves_b"})
        for c in TREE_FRUIT:
            regs.append({"poly": ctx.T(Point(*c).buffer(0.75, 24)), "role": "fruit"})
        hedge = unary_union([box(-big, FAR_BANK - 0.9, big, FAR_BANK)] +
                            [Point(x, FAR_BANK - 0.9).buffer(0.85 + 0.25 * ((i * 7) % 3) / 2, 32)
                             for i, x in enumerate(np.arange(-2.0, 40, 1.6))])
        regs.append({"poly": ctx.T(hedge), "role": "far_meadow"})
        regs.append({"poly": ctx.T(box(-big, FAR_BANK, big, NEAR_BANK)), "role": "river"})
        regs.append({"poly": ctx.T(box(-big, NEAR_BANK, big, big)), "role": "grass"})
        # Adam's forearm and hand
        regs.append({"poly": ctx.T(forearm), "role": "arm", "lead_mm": 0.45})
        return tp.tidy(regs, fr["avail"], hard=("arm", "fruit"))

    # ---------------- painted glass (mm) ----------------
    def water(pane, ctx):
        """The river: gently wavy lines."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.4)):
            xs = np.arange(x0 - 1, x1 + 1, 0.05)
            out.append(LineString(np.c_[xs, y + 0.07 * np.sin(xs * 4.0 + j * 1.9)]).intersection(reg))
        return out

    def grass(pane, ctx):
        """The meadow of Eden: little three-blade tufts of grass, scattered."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(11)
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.9, y1 + 1, 0.95)):
            for xx in np.arange(x0 + (0.8 if j % 2 else 0), x1, 1.6):
                b = np.array([xx, yy]) + rng.uniform(-0.2, 0.2, 2)
                for dx, h, lean in ((-0.25, 0.45, -0.12), (0, 0.7, 0), (0.25, 0.45, 0.12)):
                    blade = LineString([b + (dx + lean * t * t, -h * t) for t in np.linspace(0, 1, 5)])
                    out.append(blade.intersection(reg))
        return out

    def leaves_a(pane, ctx):
        """Clumps of leaves: rows of little scalloped arcs."""
        return ml.tex_scales(pane, 0.55)

    def leaves_b(pane, ctx):
        return tp.hatch(pane.buffer(-0.1), 0.42, 45)

    def far_meadow(pane, ctx):
        """The far bank's hedge of bushes: rows of little leaf arcs."""
        return ml.tex_scales(pane, 0.5)

    def bark(pane, ctx):
        return tp.hatch(pane.buffer(-0.1), 0.34, 90)

    def fruit(pane, ctx):
        return tp.hatch(pane.buffer(-0.1), 0.32, 90)

    def arm(pane, ctx):
        """Adam's bare forearm: a few shading strokes along its lower edge (light from the upper left)."""
        away = pane.difference(affinity.translate(pane, -0.5, -0.7)).buffer(-0.12)
        return tp.hatch(away, 0.3, -52)

    def hand_tex(pane, ctx):
        return [l.intersection(pane.buffer(-0.1)) for l in finger_lines]

    def named(pane, ctx):
        """Dark glass: a close cross-hatch, so each named animal reads as a clean silhouette."""
        reg = pane.buffer(-0.06)
        return tp.hatch(reg, 0.3, 45) + tp.hatch(reg, 0.3, -45)

    tex = tp.platypus_textures(P, 1, tail_axis_deg=-6.0)
    tex.update({"river": water, "grass": grass, "leaves_a": leaves_a, "leaves_b": leaves_b, "far_meadow": far_meadow,
                "bark": bark, "fruit": fruit, "arm": arm, "hand": hand_tex, "named": named})

    eye = [P["f"](e) for e in tp.eye_lines(P0["eye_c"], P0["eye_r"], P0["look"], P0["lid"], 1, tilt=POSE["head"][1])]
    details = P["details"] + eye
    halo_c = P["Hp"](2.0, 0.9)
    return Subject(
        name="thomas-platypus",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=P["nostrils"],
        halo=(halo_c, 2.45),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
