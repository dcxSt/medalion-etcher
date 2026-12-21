"""Fidelis the Dog - Saint Roch's dog (1317). Front of the pair (reverse: fidelis-dog-tobias).

When the pilgrim Roch caught the plague in 1317 and crawled into the forest to die, a dog he had never
met brought him a loaf of bread from his master's table, every day, until he recovered. That was Fidelis.

Fidelis (the shared figure in _fidelis_dog_common.py: a scruffy brown-and-white spaniel-ish hound with a
long floppy liver ear, a liver saddle, a studded red collar, a feathered sickle tail with a white tip and an
earnest raised brow), haloed, trots to the right along a beaten path through the wood with a round country
loaf in his mouth (domed crust, three bold scores). The path leads to the hermit's hut at the right: log
walls, a steep thatched gable, a dark arched doorway (the sick saint is inside, unseen), and by the door
the pilgrim's things - his broad black hat with the scallop badge hung on a peg over the door, and his
knobbed staff leaning against the wall. A great beech stands at the left edge of the wood, its leafy crown
filling the left shoulder; a fir rises behind the dog. Light falls through the trees as narrow bright
shafts from the hole between wider bands of shade.

Design units are about mm on the medallion; the builder lands at ~1.04 mm/unit (the dog's hind heel
rests on the ring at the lower left, the staff's foot near it at the lower right). All scenery is drawn
through ctx.T, so it follows the figure if the placement drifts. The hat etches solid black (nested closed
fill leads) with the scallop as its one clear piece; the staff is thinner than the outline lead, so it
etches as one solid stroke. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fidelis_dog_common import (blade, dog, dog_textures, dots, frill, hatch, leaf_crown, loaf_scores,  # noqa: E402
                                 loaf_shape, smooth, solid, tidy, transform, wedge)

from medallion_lib import Subject, catmull, flat  # noqa: E402

POSE = dict(
    head=((20.0, 17.6), 0.0, 1.05),
    ear_swing=8.0,
    torso=dict(
        front=frill([(20.9, 21.5), (21.4, 22.5), (21.2, 23.6), (20.3, 24.6)], amp=0.2, n=3),
        belly=frill([(19.6, 24.95), (17.5, 25.0), (15.3, 24.6), (13.4, 24.0)], amp=0.22, n=4),
        rear=[(12.0, 23.9), (10.4, 23.5)] + frill([(9.4, 22.8), (8.75, 21.8), (8.6, 20.8)], amp=0.18, n=2),
        back=[(8.75, 20.0), (9.6, 19.2), (11.5, 18.85), (14.0, 18.9), (16.2, 18.6), (17.6, 18.1), (18.5, 17.65)],
    ),
    legs={
        "fore_near": {"joints": [(19.6, 22.8), (19.9, 25.3), (21.3, 26.4), (21.9, 27.6)],
                      "widths": [2.6, 1.55, 1.2, 1.25]},
        "fore_far": {"joints": [(17.8, 23.2), (17.7, 25.8), (17.3, 27.9), (17.2, 28.9)],
                     "widths": [2.2, 1.4, 1.15, 1.15], "paw": (16.9, 29.4, 1.55, 0)},
        "hind_near": {"joints": [(10.8, 21.0), (12.4, 24.2), (10.7, 26.6), (10.0, 28.9)],
                      "widths": [3.6, 2.2, 1.3, 1.15], "paw": (9.8, 29.4, 1.55, 0)},
        "hind_far": {"joints": [(12.8, 21.8), (14.3, 24.3), (13.4, 26.4), (14.0, 28.0)],
                     "widths": [2.8, 1.8, 1.15, 1.05], "paw": (13.8, 28.7, 1.5, 12)},
    },
    tail=dict(cl=[(9.2, 19.5), (8.2, 18.0), (7.8, 16.2), (8.5, 14.6), (9.9, 13.9), (11.0, 14.4)],
              widths=[2.0, 1.8, 1.6, 1.3, 0.95, 0.5], tip=0.25),
    saddle=[(10.0, 18.2), (13, 18.0), (16.4, 17.9), (17.6, 18.5), (17.6, 20.0), (16.7, 21.6), (14.9, 22.1),
            (13.1, 21.5), (11.3, 21.9), (9.7, 21.2), (9.3, 19.8)],
    collar=((18.3, 17.75), (19.75, 21.0), 0.95),
    mouth="loaf",
)
LOAF = ((26.6, 21.2), 3.5, 2.5, -6.0)
KD, OFFD = 0.9, (0.68, 3.34)            # the dog's placement on the coin (scale, offset)

Y_H = 24.4             # the forest floor at the hut, further back (he trots on the path in front, at ~29.4)
STAFF = ((30.0, Y_H), (31.15, 15.9))    # foot, top: it leans against the wall right of the door
DOOR_X = (26.75, 28.95)
DOOR_TOP = 20.1
WALL_X, EAVE_Y = 23.9, 15.05
APEX = (28.5, 8.6)
HAT_AT, HAT_ROT, HAT_K = (27.45, 17.55), -5.0, 1.12    # hung on a peg over the door
FIRS = [(13.6, 10.8, 5.6)]   # the firs of the wood behind him: centre x, height, width
SEED_LEAVES = 7


def fir(cx, base, h, w):
    """A fir in silhouette: a tall cone with gently hollow sides, its lowest branches swept out, on a stub
    of trunk."""
    top = base - h
    side = [(cx + w * 0.5 * t ** 1.15, top + (h - 0.7) * t) for t in np.linspace(0, 1, 12)]
    pts = side + [(cx, base - 0.5)] + [(2 * cx - x, y) for x, y in side[::-1]]
    return Polygon(pts).buffer(0)


def lobed(cx, cy, r, k, n=7, amp=0.12):
    """A clump of foliage: a round with a softly scalloped edge."""
    th = np.linspace(0, 2 * np.pi, 241)
    rr = r * (1 - amp + amp * np.abs(np.sin(n / 2 * th + k)) ** 0.6)
    return Polygon(np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)]).buffer(0)


def build(style):
    D = transform(dog(POSE), KD, OFFD)
    tf = lambda g: affinity.affine_transform(g, [KD, 0, 0, KD, OFFD[0], OFFD[1]])
    loaf = tf(loaf_shape(*LOAF))
    scores = [tf(g) for g in loaf_scores(*LOAF)]

    # ---------------- the pilgrim's staff by the door, and his broad hat on a peg over it ----------------
    (sx0, sy0), (sx1, sy1) = STAFF
    staff = blade([(sx0, sy0), (sx1, sy1)], [0.42, 0.42])            # thinner than the outline: solid black
    knob = Point(sx1, sy1).buffer(0.5, 24)
    staff_all = unary_union([staff, knob]).buffer(0)
    hat_c = np.array(HAT_AT)
    crown_l = smooth([(-1.0, 0.2), (-1.0, -0.8), (-0.7, -1.38), (0.0, -1.55), (0.7, -1.38), (1.0, -0.8), (1.0, 0.2)], n=8)
    brim_l = smooth([(-2.3, 0.32), (-1.5, 0.02), (0.0, -0.02), (1.5, 0.02), (2.3, 0.32), (1.5, 0.36), (0.0, 0.33),
                     (-1.5, 0.36)], n=8)                               # thinner than the outline: solid black
    put = lambda g: affinity.translate(affinity.rotate(affinity.scale(g, HAT_K, HAT_K, origin=(0, 0)), HAT_ROT,
                                                       origin=(0, 0)), *hat_c)
    hat = put(unary_union([crown_l, brim_l]).buffer(0.08).buffer(-0.08))
    # the scallop badge on the front of the crown, a little to the left
    sh_c = np.array([-0.18, -0.4])
    sh_pts = [(0.0, 0.42)]
    for t in np.linspace(np.radians(-155), np.radians(-25), 64):
        kk = (t + np.radians(155)) / np.radians(130) * 5
        r = 0.74 * (1 - 0.12 * (1 - abs(np.sin(np.pi * kk))))
        sh_pts.append((r * np.cos(t), r * np.sin(t) + 0.42))
    shell = put(affinity.translate(Polygon(sh_pts).buffer(0.02), *sh_c))
    shell_ribs = [put(LineString([tuple(sh_c + [0, 0.42]), tuple(sh_c + [0, 0.42] + 0.6 * np.array([np.cos(a), np.sin(a)]))]))
                  for a in np.radians([-135, -112, -90, -68, -45])]
    parts = [D["sil"], loaf, staff_all, hat]
    # the felt hat etches solid black (nested closed leads), leaving the scallop badge as the one clear glass
    felt = hat.difference(shell.buffer(0.02))
    brim_fill = []
    d = 0.1
    while not felt.buffer(-d).is_empty:
        brim_fill += flat(felt.buffer(-d, join_style="round").boundary)
        d += 0.12
    leads = list(D["leads"]) + [loaf.exterior, shell.exterior] + brim_fill

    def role_of(pt, pane):
        if shell.buffer(0.02).contains(pt):
            return "shell"
        if hat.buffer(0.02).contains(pt):
            return "hat"
        if staff_all.buffer(0.02).contains(pt):
            return "staff"
        if loaf.buffer(0.02).contains(pt):
            return "fd_loaf"
        return D["role"](pt)

    # ---------------- the forest (design units, drawn through ctx.T) ----------------
    def scenery(ctx, fr):
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []
        # light falling through the wood: narrow bright shafts from the hole, wider bands of green shade
        a = -205.0
        for i in range(14):                                # all round the hole: 14 x 26 deg = 364
            regs.append({"poly": wedge(hc, a - 5.5, a + 5.5), "role": "ray"})
            regs.append({"poly": wedge(hc, a + 5.5, a + 20.5), "role": "shade"})
            a += 26.0
        # the firs of the wood behind him
        for cx, h, w in FIRS:
            regs.append({"poly": T(fir(cx, Y_H, h, w)), "role": "fir"})
        # the forest floor, and the path to the door
        regs.append({"poly": T(box(-5, Y_H, 40, 40)), "role": "floor"})
        path = Polygon(catmull([(DOOR_X[0] - 0.1, Y_H - 0.01), (24.0, 26.2), (19.0, 28.4), (12.0, 31.0), (6.0, 34)], n=8).tolist()
                       + catmull([(4.0, 40), (20.0, 33.2), (25.5, 29.0), (28.6, 26.2), (DOOR_X[1] + 0.1, Y_H - 0.01)], n=8).tolist()
                       ).buffer(0)
        regs.append({"poly": T(path), "role": "path"})
        # a great beech on the left
        trunk = Polygon(catmull([(-2, Y_H + 2.0), (7.4, Y_H + 0.9), (5.9, Y_H - 0.4), (5.2, 21.6), (5.15, 18.5),
                                 (5.6, 15.5), (6.6, 12.8), (7.8, 10.6), (3.0, 7.0), (-2, 8.0)], n=8).tolist()).buffer(0)
        crown_l = unary_union([lobed(3.2, 10.6, 3.2, 0.4), lobed(6.4, 7.0, 3.4, 1.3), lobed(9.9, 8.9, 2.6, 2.0, n=6),
                               lobed(7.6, 11.8, 2.4, 0.9, n=6), Point(5.6, 9.6).buffer(2.4)])
        regs.append({"poly": T(trunk), "role": "bark"})
        regs.append({"poly": T(crown_l), "role": "leaves"})
        # the hut: log walls, a thatched gable, a dark arched doorway
        wall = box(WALL_X, EAVE_Y, 40, Y_H)
        roof = Polygon([(WALL_X - 1.0, EAVE_Y + 0.35), APEX, (2 * APEX[0] - WALL_X + 1.0, EAVE_Y + 0.35)])
        dw = DOOR_X[1] - DOOR_X[0]
        door = unary_union([box(DOOR_X[0], DOOR_TOP + dw / 2, DOOR_X[1], Y_H),
                            Point(DOOR_X[0] + dw / 2, DOOR_TOP + dw / 2).buffer(dw / 2, 24)])
        regs.append({"poly": T(wall), "role": "logs"})
        regs.append({"poly": T(roof), "role": "thatch"})
        regs.append({"poly": T(door), "role": "doorway"})
        return tidy(regs, fr["avail"], hard=("logs", "thatch", "doorway", "bark", "fir", "leaves"))

    # ---------------- textures (mm) ----------------
    def floor(pane, ctx):
        """Forest floor: little fallen leaves scattered."""
        reg = pane.buffer(-0.2)
        rng = np.random.default_rng(4)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.4, y1, 0.7)):
            for x in np.arange(x0 + (0.55 if j % 2 else 0), x1, 1.1):
                c = np.array([x, y]) + rng.uniform(-0.2, 0.2, 2)
                a = rng.uniform(-0.7, 0.7) + (np.pi / 2 if rng.random() < 0.3 else 0)
                d = np.array([np.cos(a), np.sin(a)]) * 0.27
                nn = np.array([-d[1], d[0]]) * 0.35
                lf = Polygon([tuple(c - d), tuple(c + nn), tuple(c + d), tuple(c - nn)])
                if reg.contains(lf):
                    out.append(lf.exterior)
        return out

    def path_tex(pane, ctx):
        """The beaten path: sparse staggered dashes."""
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.45, y1, 0.7)):
            xx = x0 + (0.8 if j % 2 else 0.0)
            while xx < x1:
                out += flat(LineString([(xx, yy), (xx + 0.6, yy)]).intersection(reg))
                xx += 1.6
        return out

    def bark(pane, ctx):
        """Beech bark: long, gently wavering lines up the trunk."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for i, x in enumerate(np.arange(x0 + 0.25, x1, 0.42)):
            ys = np.linspace(y0 - 1, y1 + 1, 40)
            out += flat(LineString([(x + 0.08 * np.sin(y * 1.7 + i), y) for y in ys]).intersection(reg))
        return [l for l in out if l.length > 0.3]

    def leaves(pane, ctx):
        """A dark leafy crown with small clear leaves."""
        return leaf_crown(pane, SEED_LEAVES)

    def fir_tex(pane, ctx):
        """A fir: its branches drooping from the trunk in a herringbone, both sides."""
        reg = pane.buffer(-0.09)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for (cx, h, w) in FIRS:
            c = ctx.Tp([(cx, Y_H)])[0]
            if x0 - 0.5 < c[0] < x1 + 0.5:
                break
        cx = c[0]
        for y in np.arange(y0 - 3, y1 + 1, 0.5):
            for sg in (-1, 1):
                out += flat(LineString([(cx, y), (cx + sg * 4.0, y + 4.0 * 0.62)]).intersection(reg))
        return out

    def logs(pane, ctx):
        """Log walls: the courses of logs."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.6, y1, 0.6)):
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
        return out

    def thatch(pane, ctx):
        """Thatch: short straws in staggered rows."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(2)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.7)):
            for x in np.arange(x0 + (0.17 if j % 2 else 0), x1, 0.34):
                ln = rng.uniform(0.45, 0.7)
                out += flat(LineString([(x, y), (x + 0.03, y + ln)]).intersection(reg))
        return out

    def ray(pane, ctx):
        """A shaft of light: a couple of fine streaks running out from the hole."""
        reg = pane.buffer(-0.25)
        c0 = np.asarray(ctx.hole_c)
        cen = np.array(pane.centroid.coords[0])
        a0 = np.degrees(np.arctan2(cen[1] - c0[1], cen[0] - c0[0]))
        out = []
        for a in (a0 - 2.2, a0 + 2.2):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([c0 + d * 3, c0 + d * 40]).intersection(reg))
        return out

    tex = dog_textures(+1)
    dark = lambda p, c: hatch(p.buffer(-0.07), 0.3, 45) + hatch(p.buffer(-0.07), 0.3, -45)
    tex.update({
        "fd_loaf": lambda p, c: dots(p, 0.5, 0.07, 0.16),
        "staff": lambda p, c: [],
        "hat": dark,
        "shell": lambda p, c: [],
        "ray": ray, "shade": lambda p, c: hatch(p.buffer(-0.08), 0.42, 0),
        "floor": floor, "path": path_tex, "bark": bark, "leaves": leaves, "fir": fir_tex, "logs": logs,
        "thatch": thatch, "doorway": dark,
    })
    details = D["details"] + [l for g in scores for l in solid(g)] + shell_ribs + solid(knob)
    return Subject(
        name="fidelis-dog",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=D["eyes"],
        halo=(D["Hp"](1.2, 1.2), 3.6 * KD),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
