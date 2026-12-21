"""Ursus the Bear - Saint Gall and the bear. Reverse; front: ursus-bear.

Released with a blessing, Ursus wandered north into the forests of Switzerland, where he carried
firewood for the hermit Gall in exchange for a loaf of bread a day, and so founded, in a manner of
speaking, the Abbey of St Gall.

Night in a fir-forest clearing. Ursus (the same head, coat and claws as the front, from
_ursus_bear_common.py) stands up on his hind legs on the right, haloed, walking left with a log tucked
under his near arm, its cut end dipping toward the campfire, his head bowed over it with the same
resigned half-shut eye and turned-up mouth. In the middle the campfire burns: red and gold tongues of
flame over crossed sticks, its light lying on the dark ground round it as a pool of fine rays. On the
left stands the hermit Gall's little log cell (shingled gable with a cross, an arched door, one lit
window), and in front of it, on a stump, the loaf of bread waiting as his wages. Behind, the dark wall
of the forest with a saw of fir tips, taller firs rising into the shoulders of the window (those nearest
the fire catch its light), and a dark night sky of cross-hatched glass with a few clear stars.

Design units are mm on the medallion (the builder lands at k ~ 1.025, offset ~ (0.07, -1.57)); the
scenery goes through ctx.T, so it stays registered to him whatever the exact fit. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ursus_bear_common import (HEAD_JAW, HEAD_NOSE, HEAD_TOP, HeadFrame, bear_head, bear_textures,  # noqa: E402
                                blade, catmull, claw_hooks, hatch, paw, smooth, solid, stipple, strokes, tidy,
                                unit)

from medallion_lib import Subject, flat  # noqa: E402

GY = 29.0                       # the clearing floor under his feet
FC = np.array([13.0, 26.2])     # the heart of the campfire

# the head: facing left, bowed toward the fire (nose 28 deg below level)
HF = HeadFrame((28.0, 14.3), 28, 1.2, -1)


def zone(line, far_pts):
    return Polygon(list(line.coords) + list(far_pts)).buffer(0)


def limb(joints, widths, n=12):
    c = catmull(joints, n=n)
    m = len(c)
    idx = np.linspace(0, len(joints) - 1, m)
    w = np.interp(idx, np.arange(len(joints)), widths)
    k = np.ones(5) / 5
    w = np.convolve(np.r_[[w[0]] * 2, w, [w[-1]] * 2], k, mode="valid")
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    left, right = c + nrm * w[:, None] / 2, c - nrm * w[:, None] / 2
    return Polygon(np.vstack([left, right[::-1]])).buffer(0)


def bear():
    """Ursus standing upright, walking left with a log tucked under his near arm (mm)."""
    hd = bear_head(HF)
    JAW_CUT = 3.6                                 # the jaw is drawn back to here; the chest fills in under the chin
    jaw = [p for p in HEAD_JAW if p[0] >= JAW_CUT]
    head_pts = HF.pts(HEAD_TOP + HEAD_NOSE + jaw)
    outline = (head_pts
               + [(23.7, 18.4), (22.6, 19.7), (21.9, 21.6), (21.9, 23.6), (22.8, 25.0), (24.6, 25.4),
                  (27.6, 25.2), (29.0, 24.0), (29.9, 21.6), (30.2, 18.6), (29.7, 15.6), (28.4, 12.8)])
    body = smooth(outline, n=12)
    ear = hd["ear"]
    legs = {
        "hind_near": unary_union([limb([(24.5, 23.4), (24.3, 26.1), (24.0, 28.0)], [3.8, 3.1, 2.8]),
                                  paw(25.5, 21.8, GY)]).buffer(0.3).buffer(-0.3),
        "hind_far": unary_union([limb([(26.6, 23.4), (26.9, 26.0), (26.3, 27.8)], [3.4, 2.8, 2.4]),
                                 paw(27.2, 24.9, GY - 0.25, h=1.1)]).buffer(0.3).buffer(-0.3),
    }
    # the head | neck lead: from behind the ear, round the back of the cheek, to the throat
    notch = np.array(HF(*[p for p in HEAD_JAW if p[0] >= JAW_CUT][-1]))
    neck_line = LineString(np.vstack([catmull(HF.pts([(-0.9, -2.9), (-0.25, -1.2), (0.45, 0.45), (1.5, 1.45)])
                                              + [tuple(notch)], n=10), [notch + (-2.0, 0.4)]]))
    SHOULDER = (26.5, 15.0)
    upper = limb([SHOULDER, (26.7, 18.6), (26.3, 21.8)], [2.8, 2.7, 2.3])
    fore = limb([(26.5, 21.9), (24.6, 21.5), (22.8, 20.6)], [2.2, 2.1, 2.0])
    pw = smooth([(23.3, 19.5), (22.0, 19.4), (21.0, 19.9), (20.8, 20.9), (21.5, 21.6), (23.0, 21.5)], n=10)
    arm = unary_union([upper, fore, pw]).buffer(0.6).buffer(-0.6)
    head_zone = zone(neck_line, [(0, notch[1] + 0.25), (0, 0), (30, 0)])
    arm_line = arm.exterior.difference(head_zone)
    return dict(hd=hd, body=body, ear=ear, legs=legs, arm=arm, paw=pw, arm_line=arm_line, neck_line=neck_line,
                head_zone=head_zone)


# ---- the hermit's cell: a little log hut with a shingled roof and a cross on the gable ----
CELL_X0, CELL_X1, CELL_TOP, CELL_BASE = 1.2, 10.0, 19.8, 24.6
ROOF = [(1.0, 20.2), (2.5, 20.2), (6.65, 14.8), (10.8, 20.2)]
DOOR = (7.15, 9.05, 21.2)                    # x0, x1, top of the jambs (arched above)
WINDOW = (4.3, 5.75, 20.8, 22.15)

# ---- the loaf on its stump, in front of the cell ----
STUMP = (4.5, 9.0, 25.9, 28.9)               # x0, x1, top, base
LOAF = smooth([(5.45, 25.95), (5.55, 25.2), (6.3, 24.55), (7.3, 24.5), (8.0, 25.05), (8.1, 25.95), (6.8, 26.15)], n=10)
LOAF_SCORES = [[(6.05, 24.95), (6.35, 25.6)], [(6.75, 24.8), (7.05, 25.5)], [(7.45, 24.95), (7.7, 25.55)]]

# ---- the campfire ----
STICKS = [([(9.3, 29.6), (13.0, 27.9), (16.7, 29.5)], 1.05), ([(9.5, 27.4), (13.2, 29.0), (16.9, 27.5)], 1.05)]
FLAMES = [  # centreline (from the fire's heart up to the tip), widths, glass; painted back to front
    ([(13.0, 28.0), (12.0, 25.8), (12.9, 23.4), (12.0, 21.2), (12.8, 19.4)], [4.0, 3.7, 2.8, 1.5, 0.1], "fire_red"),
    ([(14.1, 28.0), (15.1, 26.2), (14.5, 24.0), (15.4, 22.2)], [3.0, 2.7, 1.7, 0.1], "fire_red"),
    ([(11.8, 28.2), (10.9, 26.6), (11.1, 24.8), (10.4, 23.4)], [2.4, 2.2, 1.3, 0.1], "fire_red"),
    ([(13.1, 28.1), (12.6, 26.2), (13.3, 24.3), (12.8, 22.6)], [2.2, 2.0, 1.2, 0.1], "fire_gold"),
]


def fir(x, base, top, w, tiers=3):
    """A fir: stacked tiers with drooping points, narrowing to a spire."""
    pts_l, pts_r = [], []
    H = base - top
    for i in range(tiers):
        t0 = i / tiers
        yb = base - H * t0 * 0.92
        ww = w * (1 - 0.55 * t0) / 2
        pts_l += [(x - ww, yb), (x - ww * 0.45, yb - H / tiers * 0.35)]
        pts_r += [(x + ww, yb), (x + ww * 0.45, yb - H / tiers * 0.35)]
    return Polygon(pts_l + [(x, top)] + pts_r[::-1]).buffer(0)


def build(style):
    B = bear()
    hd, body, ear, arm, legs = B["hd"], B["body"], B["ear"], B["arm"], B["legs"]
    # the log, tucked under his near arm, its cut end dipping toward the fire
    LY0, LY1 = 20.4, 22.6
    LM = (LY0 + LY1) / 2
    LX0, LX1 = 16.6, 26.6
    log = smooth([(LX0 + 0.6, LY0 + 0.05), (22.0, LY0), (LX1 - 1.0, LY0 - 0.05), (LX1, LM), (LX1 - 1.0, LY1 - 0.05),
                  (22.0, LY1), (LX0 + 0.6, LY1 - 0.05), (LX0, LM)], n=10)
    log_end = smooth([(LX0 + 0.6, LY0 + 0.05), (LX0 + 1.25, LY0 + 0.5), (LX0 + 1.45, LM), (LX0 + 1.25, LY1 - 0.5),
                      (LX0 + 0.6, LY1 - 0.05), (LX0, LM)], n=10)
    TILT = -8
    log = affinity.rotate(log, TILT, origin=(24.0, LM))
    log_end = affinity.rotate(log_end, TILT, origin=(24.0, LM))
    parts = [body, ear, log, arm] + list(legs.values())
    sil = unary_union(parts)
    inner = body.buffer(-0.05)
    leads = [B["neck_line"].intersection(sil), hd["muzzle_line"].intersection(B["head_zone"]), hd["nose"].exterior,
             ear.exterior.difference(body.buffer(-0.02)), body.exterior.intersection(ear.buffer(0.02)),
             log.exterior.difference(arm.buffer(-0.02)), log_end.exterior.intersection(log.buffer(0.02)),
             B["arm_line"].difference(legs["hind_near"].buffer(-0.02)).difference(sil.exterior.buffer(0.04)),
             legs["hind_near"].exterior.difference(inner).difference(log.buffer(-0.02)),
             legs["hind_far"].exterior.difference(inner).difference(legs["hind_near"]).difference(log.buffer(-0.02)),
             body.exterior.intersection(legs["hind_far"].buffer(0.4)).difference(legs["hind_near"]).difference(log)]
    head_zone = B["head_zone"]
    muzzle_zone = zone(hd["muzzle_line"], [(0, 32), (0, 0)])

    def role_of(pt, pane):
        if ear.contains(pt) and not body.buffer(-0.05).contains(pt):
            return "ub_ear"
        if arm.buffer(0.02).contains(pt):
            return "ub_leg"
        if log_end.contains(pt):
            return "ub_logend"
        if log.buffer(0.02).contains(pt):
            return "ub_bark"
        if legs["hind_far"].contains(pt) and not legs["hind_near"].contains(pt) and not body.buffer(-0.2).contains(pt):
            return "ub_coat_dark"
        if legs["hind_near"].contains(pt) and not body.buffer(-0.2).contains(pt):
            return "ub_leg"
        if head_zone.contains(pt):
            return "ub_muzzle" if muzzle_zone.contains(pt) else "ub_face"
        if pt.y < 19.5:
            return "ub_ruff"
        return "ub_coat"

    details = list(hd["details"]) + solid(hd["nose"])
    ax, ay = ROOF[2][0], ROOF[2][1] + 2.5
    cross = unary_union([box(ax - 0.17, ay - 0.95, ax + 0.17, ay + 0.95), box(ax - 0.62, ay - 0.5, ax + 0.62, ay - 0.16)])
    details += solid(cross, step=0.04, inset=0.0)
    for sc in LOAF_SCORES:                                       # the scored crust
        details += [LineString(sc), LineString(np.array(sc) + (0.05, 0.0))]
    # the claws of the gripping paw hook down over the top of the log
    claw_shapes = claw_hooks([(21.95, 19.9), (21.75, 20.45), (21.7, 21.0)], -1, reach=0.55, drop=0.42, width=0.24)
    for c in claw_shapes:
        details += solid(c, step=0.04, inset=0.0)
    claw_zone = unary_union(claw_shapes).buffer(0.18)

    # ---------------- the clearing at night (mm) ----------------
    Y_C = 24.6                                   # the far edge of the clearing, at the foot of the forest

    POOL = (FC[0], 28.3, 7.4, 3.6)               # the pool of firelight on the ground: centre, half-axes

    def scenery(ctx, fr):
        T = ctx.T
        regs = []
        # the night sky
        regs.append({"poly": box(-5, -5, 40, 40), "role": "ub_night"})
        # the dark wall of the forest behind the clearing, its top a saw of distant fir tips
        xs = np.arange(-2.0, 37.5, 1.5)
        saw = [(x, 18.6 if i % 2 == 0 else 17.5) for i, x in enumerate(xs)]
        wall = Polygon(saw + [(37.5, Y_C + 0.5), (-2.0, Y_C + 0.5)]).buffer(0)
        regs.append({"poly": T(wall), "role": "ub_forest"})
        # taller firs: dark in the shoulders of the window, lit by the fire nearer to it
        for (x, base, top, w), role in [((4.1, 19.6, 8.4, 5.0), "ub_forest"), ((30.2, 19.4, 6.2, 6.4), "ub_forest"),
                                        ((9.6, 19.2, 11.0, 4.2), "ub_fir_lit"), ((16.6, 19.0, 15.0, 3.4), "ub_fir_lit"),
                                        ((21.2, 19.4, 14.6, 3.4), "ub_fir_lit")]:
            regs.append({"poly": T(fir(x, base, top, w)), "role": role})
        # the clearing floor, and the pool of firelight lying on it
        regs.append({"poly": T(box(-2, Y_C, 37, 40)), "role": "ub_ground"})
        cx, cy, ra, rb = POOL
        pool = Polygon([(cx + ra * np.cos(t), cy + rb * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 120)])
        regs.append({"poly": T(pool.intersection(box(-2, Y_C, 37, 40))), "role": "ub_ground_lit"})
        # the hermit's cell
        walls = box(CELL_X0, CELL_TOP, CELL_X1, CELL_BASE)
        roof = Polygon(ROOF)
        door = unary_union([box(DOOR[0], DOOR[2], DOOR[1], CELL_BASE),
                            Point((DOOR[0] + DOOR[1]) / 2, DOOR[2]).buffer((DOOR[1] - DOOR[0]) / 2, 32)])
        win = box(WINDOW[0], WINDOW[2], WINDOW[1], WINDOW[3])
        logs = [T(LineString([(CELL_X0 - 1, y), (CELL_X1 + 1, y)])) for y in (21.0, 22.2, 23.4)]
        regs.append({"poly": T(walls), "role": "ub_cell", "leads": logs})
        regs.append({"poly": T(roof), "role": "ub_roof"})
        regs.append({"poly": T(door), "role": "ub_door"})
        regs.append({"poly": T(win), "role": "ub_window"})
        # the stump, and the loaf lying on it
        x0, x1, top, base = STUMP
        stump = Polygon([(x0 - 0.5, base), (x0 + 0.2, base - 0.8), (x0 + 0.3, top + 0.45), (x0 + 0.35, top),
                         (x1 - 0.35, top), (x1 - 0.3, top + 0.45), (x1 - 0.2, base - 0.8), (x1 + 0.5, base)]).buffer(0)
        cut = Polygon([((x0 + x1) / 2 + ((x1 - x0) / 2 - 0.35) * np.cos(t), top + 0.5 * np.sin(t))
                       for t in np.linspace(0, 2 * np.pi, 60)]).buffer(0)
        regs.append({"poly": T(unary_union([stump, cut])), "role": "ub_stump"})
        regs.append({"poly": T(cut), "role": "ub_stump_top"})
        regs.append({"poly": T(LOAF), "role": "ub_loaf"})
        # the campfire: tongues of flame rising from behind the crossed sticks
        for cl, wd, role in FLAMES:
            regs.append({"poly": T(blade(cl, wd)), "role": role})
        for cl, w in STICKS:
            regs.append({"poly": T(blade(cl, [w, w, w])), "role": "ub_stick"})
        return tidy(regs, fr["avail"], min_w=0.8, min_area=0.7,
                    hard=("ub_loaf", "fire_red", "fire_gold", "ub_door", "ub_window"))

    tex = bear_textures(-1, head_angle=28)
    _leg = tex["ub_leg"]
    tex["ub_leg"] = lambda pane, ctx: _leg(pane.difference(ctx.T(claw_zone)), ctx)

    def bark(pane, ctx):
        """Bark: long rough strokes along the log."""
        a = np.radians(TILT)
        return strokes(pane.buffer(-0.14), unit([np.cos(a), np.sin(a)]), 1.2, 0.42, 1.0, 31, curl=0.06, jitter=0.15)

    def logend(pane, ctx):
        """The cut end: growth rings."""
        reg = pane.buffer(-0.12)
        c = np.array(reg.centroid.coords[0])
        out = []
        for r in (0.25, 0.55, 0.85):
            e = affinity.scale(Point(*c).buffer(r, 32), 0.5, 1.0)
            out += flat(e.exterior.intersection(reg))
        return out

    placed = []                                   # stars already placed (any pane): keep them apart

    def night(pane, ctx):
        """Night sky: dark glass with a few small stars, evenly scattered."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.4).is_empty:                    # a thin piece: a finer, single hatch, no stars
            return hatch(reg, 0.2, 45, minlen=0.08)
        out, holes = [], []
        rng = np.random.default_rng(5)
        x0, y0, x1, y1 = pane.bounds
        inner = pane.buffer(-0.5)
        for yy in np.arange(y0 + 0.8, y1, 1.6):
            for xx in np.arange(x0 + 0.8, x1, 1.6):
                p = np.array([xx, yy]) + rng.uniform(-0.45, 0.45, 2)
                if rng.uniform() > 0.5 or not inner.contains(Point(*p)):
                    continue
                if any(np.hypot(*(p - q)) < 1.9 for q in placed):
                    continue
                placed.append(p)
                r = rng.choice([0.28, 0.36])
                st = Polygon([(p[0] + r * np.cos(a) * (1 if i % 2 == 0 else 0.3),
                               p[1] + r * np.sin(a) * (1 if i % 2 == 0 else 0.3))
                              for i, a in enumerate(np.linspace(-np.pi / 2, 1.5 * np.pi, 9)[:-1])])
                out.append(LineString(st.exterior.coords))
                holes.append(st.buffer(0.14))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.34, 45) + hatch(reg, 0.34, -45)

    def pool_light(pane, ctx):
        """The firelight lying on the ground: rays spreading out from the fire, flattened onto the ground."""
        reg = pane.buffer(-0.12)
        cx, cy, ra, rb = POOL
        c = ctx.Tp([(cx, cy)])[0]
        out = []
        for t in np.linspace(0, 2 * np.pi, 64, endpoint=False):
            d = np.array([ra * np.cos(t), rb * np.sin(t)]) * ctx.k
            out += flat(LineString([c, c + d * 1.2]).intersection(reg))
        return [g for g in out if g.length > 0.25]

    def forest(pane, ctx):
        """Dark firs: cross-hatched glass."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.4).is_empty:
            return hatch(reg, 0.2, 60, minlen=0.08)
        return hatch(reg, 0.3, 60) + hatch(reg, 0.3, -30)

    tex.update({
        "ub_bark": bark, "ub_logend": logend, "ub_night": night, "ub_forest": forest,
        "ub_ground": lambda p, c: hatch(p.buffer(-0.08), 0.3, 45),
        "ub_ground_lit": pool_light,
        "ub_fir_lit": lambda p, c: hatch(p.buffer(-0.1), 0.34, 60),
        "ub_cell": lambda p, c: hatch(p.buffer(-0.1), 0.34, 90),
        "ub_roof": lambda p, c: hatch(p.buffer(-0.1).difference(c.T(cross).buffer(0.3)), 0.34, 0),
        "ub_door": lambda p, c: hatch(p.buffer(-0.08), 0.3, 45) + hatch(p.buffer(-0.08), 0.3, -45),
        "ub_window": lambda p, c: [],
        "ub_stump": lambda p, c: hatch(p.buffer(-0.1), 0.32, 90),
        "ub_stump_top": lambda p, c: [],
        "ub_loaf": lambda p, c: stipple(p.buffer(-0.2).difference(unary_union([c.T(LineString(sc)) for sc in LOAF_SCORES]).buffer(0.2)), 0.5, 0.07, 9),
        "ub_stick": lambda p, c: hatch(p.buffer(-0.08), 0.3, 45) + hatch(p.buffer(-0.08), 0.3, -45),
        "fire_red": lambda p, c: hatch(p.buffer(-0.1), 0.36, 90),
        "fire_gold": lambda p, c: stipple(p.buffer(-0.15), 0.45, 0.07, 3),
    })
    return Subject(
        name="ursus-bear-firewood",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        halo=(HF(0.9, -3.3), 3.7),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
