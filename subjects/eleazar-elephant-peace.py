"""Eleazar the Elephant - the elephant who would not fight (1 Maccabees 6).
Reverse of the pair (front: eleazar-elephant).

"And upon the beasts were there strong towers of wood." Much later, under King Antiochus, Eleazar was
put in armour, fitted with a fighting tower and driven into battle against the Maccabees; he knelt down
in the middle of the field and refused to move, and the battle had to be called off for the day.

A quiet evening on the battlefield. Eleazar (the shared elephant of _eleazar_elephant_common.py, now
facing right) has knelt down where he stood: forelegs folded with the knee forward and the foot tucked
back, haunch settled on the folded hind foot, head bowed, eyes closed, trunk lowered and curled on the
grass; his halo shines behind his head in the right shoulder. He is still in war harness: a blanket of
scale armour with a riveted border and a scalloped hem, and on his back the wooden fighting tower,
planked and bound with iron bands, a rail of round shields on its side and battlements on top, rising
into the left shoulder. Two spears lie in the grass in front of him, heads pointing opposite ways. The
hills of Judaea lie low along the horizon; the sky is calm, wedges of plain blue glass and soft rings of
light from the hole.

Mirror of the front's layout (tower left, howdah right; kneeling, not walking; blue and green, not gold),
so the two sides read as a pair but never as the same picture.

Design units are mm on the medallion at about 1:1 (the builder lands at ~1.03); the scenery goes through
ctx.T, so it stays registered to him. y points down.
"""
import os
import sys

import numpy as np
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _eleazar_elephant_common import elephant, elephant_role, hatch, place, tidy  # noqa: E402

from medallion_lib import Subject, flat  # noqa: E402

S, DX, GY = 1.0, 5.9, 26.5            # elephant scale, x of the rump, ground line (mm)
HALO = ((23.3, 18.6), 5.6)             # above his bowed head, in the open right shoulder


def clean(g):
    return set_precision(g.buffer(0), 0.002)


def spear(butt, ang, length, head_len=3.0, head_w=1.25, shaft_w=0.2):
    """A spear lying in the grass: a thin shaft (so narrow its outline lead fills it: one solid stroke),
    a socket, and a leaf-shaped iron head with a sharp point."""
    d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    nrm = np.array([-d[1], d[0]])
    b = np.asarray(butt, float)
    socket = b + d * length
    shaft = Polygon([b + nrm * shaft_w / 2, socket + nrm * shaft_w / 2, socket - nrm * shaft_w / 2,
                     b - nrm * shaft_w / 2]).buffer(0)
    t = np.linspace(0, 1, 18)
    half = head_w / 2 * np.where(t < 0.35, 0.55 + 0.45 * np.sin(np.pi / 2 * t / 0.35), (1 - (t - 0.35) / 0.65) ** 0.9)
    c = socket[None, :] + np.outer(t * head_len, d)
    head = Polygon(np.vstack([c + nrm * half[:, None], (c - nrm * half[:, None])[::-1]])).buffer(0)
    return shaft, head, LineString([socket + d * 0.35, socket + d * (head_len - 0.45)])


def build(style):
    E = place(elephant("kneel"), S, DX, GY)
    body = E["body"]

    # ---------------- the fighting tower: a wooden castle strapped on his back ----------------
    TX0, TX1 = 7.45, 11.4
    TT = 14.3                                   # top of the tower wall (foot of the battlements)
    TB = 19.4                                   # its foot, sitting down into the war blanket
    tower = Polygon([(TX0, TT), (TX1, TT), (TX1, TB), (TX0, TB)])
    MW = 0.98
    merl = [box(x0, TT - 0.95, x0 + MW, TT + 0.05) for x0 in (TX0, (TX0 + TX1) / 2 - MW / 2, TX1 - MW)]
    bands = [box(TX0, y0, TX1, y0 + 0.95) for y0 in (15.25, 17.75)]
    castle = clean(unary_union([tower] + merl).buffer(0.05).buffer(-0.05))
    tower = clean(tower.intersection(castle))
    bands = [clean(b.intersection(castle)) for b in bands]
    SH_Y = (16.2 + 17.75) / 2 + 0.03
    shields = [(x, SH_Y) for x in np.linspace(TX0 + 0.78, TX1 - 0.78, 3)]     # a rail of round shields on its side

    # ---------------- war harness: a blanket of scale armour under the tower ----------------
    HEM = 22.25                                 # the hem at the shoulder; it follows his settled back down to the rump

    def hem_y(x):
        return HEM + (18.6 - x) * 0.105

    xs = np.linspace(5.3, 18.6, 9)
    hem = []
    for a, b_ in zip(xs[:-1], xs[1:]):
        th = np.linspace(np.pi, 0, 12)
        r = (b_ - a) / 2
        hem += [((a + b_) / 2 + r * np.cos(t), hem_y((a + b_) / 2 + r * np.cos(t)) + 0.6 * np.sin(t)) for t in th]
    blanket = Polygon([(18.6, 10.0), (18.6, HEM)] + hem[::-1] + [(4.0, hem_y(4.0)), (4.0, 10.0)]).buffer(0)
    blanket = clean(blanket.intersection(body).difference(E["ear"].buffer(0.02)))
    BW = 0.95
    blanket_in = Polygon([(18.6 - BW, 10.0), (18.6 - BW, hem_y(18.6 - BW) - BW + 0.3), (4.0, hem_y(4.0) - BW + 0.3),
                          (4.0, 10.0)]).buffer(0)
    blanket_field = clean(blanket.intersection(blanket_in))
    blanket_border = clean(blanket.difference(blanket_in))
    border_mid = LineString([(18.6 - BW / 2, 17.0), (18.6 - BW / 2, hem_y(18.6 - BW / 2) - BW / 2 + 0.2),
                             (4.5, hem_y(4.5) - BW / 2 + 0.2)])

    parts = [E["silhouette"], castle]
    under = blanket.buffer(-0.05)
    leads = [l.difference(under) for l in E["leads"]] + [tower.exterior] + [m.exterior for m in merl] + [b.exterior for b in bands]
    leads += [blanket.exterior.difference(tower.buffer(0.02)), blanket_in.exterior.intersection(blanket).difference(tower.buffer(0.02))]

    def role_of(pt, pane):
        if castle.buffer(0.02).contains(pt) and (not body.buffer(-0.3).contains(pt) or tower.contains(pt)):
            if any(b.buffer(0.02).contains(pt) for b in bands):
                return "iron"
            return "wood"
        if blanket_field.buffer(0.02).contains(pt):
            return "armour"
        if blanket_border.buffer(0.02).contains(pt):
            return "armour_border"
        r = elephant_role(E, pt)
        return {"hide": "hide", "head": "hide_lit", "trunk": "trunk", "ear": "ear", "tusk": "clear",
                "leg": "hide", "leg_far": "leg_far"}.get(r, "clear")

    # ---------------- the battlefield ----------------
    SPEARS = [spear((8.0, 27.85), 3.0, 12.0), spear((26.4, 29.75), 178.0, 10.4)]

    def scenery(ctx, fr):
        T = ctx.T
        regs = []
        hc = np.array(fr["hole_c"])

        def wedge(lo, hi, role):
            a_ = np.radians(np.linspace(lo, hi, 24))
            pts = [tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a_]
            return {"poly": Polygon(pts), "role": role}
        edges = [-40, -5, 30, 65, 100, 135, 170, 205, 240, 320]
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append(wedge(lo, hi, "glow" if i % 2 else "blue"))
        # the hills of Judaea, low along the horizon
        xs_ = np.linspace(-5, 40, 90)
        hills = Polygon([(x, 21.4 - 0.9 * np.sin(x / 4.2) ** 2 - 0.5 * np.sin(x / 2.3 + 1.0) ** 2) for x in xs_]
                        + [(40, GY), (-5, GY)]).buffer(0)
        regs.append({"poly": T(hills), "role": "hills"})
        regs.append({"poly": T(box(-5, GY, 40, 40)), "role": "grass"})
        for sh, hd, rib in SPEARS:
            regs.append({"poly": T(sh), "role": "shaft"})
            regs.append({"poly": T(hd), "role": "iron_head"})
        return tidy(regs, fr["avail"], hard=("iron_head", "shaft"))

    # ---------------- textures ----------------
    def scales(pane, pitch=0.62):
        """Scale armour: rows of overlapping arcs; an arc cut short by the edge is left out (no stray ticks)."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = reg.bounds
        out = []
        th = np.linspace(0, np.pi, 12)
        for row, y in enumerate(np.arange(y0 - pitch, y1 + pitch, pitch * 0.72)):
            for x in np.arange(x0 - pitch + (pitch / 2 if row % 2 else 0), x1 + pitch, pitch):
                arc = LineString(np.c_[x + pitch / 2 * np.cos(th), y + pitch / 2 * np.sin(th)])
                cut = arc.intersection(reg)
                if cut.length > 0.6 * arc.length:
                    out += flat(cut)
        return [l for l in out if l.length > 0.15]

    def wood(pane, ctx):
        """Planks (vertical grain); round shields hung on the side, painted, with the grain stopping round them."""
        out, holes = [], []
        for (x, y) in shields:
            c = ctx.T(Point(x, y))
            if pane.buffer(-0.3).contains(c):
                r = 0.55 * ctx.k
                out += [c.buffer(r, 32).exterior, c.buffer(0.15 * ctx.k, 16).exterior]
                holes.append(c.buffer(r + 0.12))
        reg = pane.buffer(-0.1)
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + hatch(reg, 0.38, 90)

    def rivets(pane, ctx):
        reg = pane.buffer(-0.12)
        mid = ctx.T(border_mid)
        out = []
        for d in np.arange(0.3, mid.length, 0.6):
            q = mid.interpolate(d)
            if reg.contains(q.buffer(0.12)):
                out.append(q.buffer(0.1, 8).exterior)
        return out

    blade_rng = np.random.default_rng(4)

    def grass(pane, ctx):
        """The field: short blades of grass in staggered rows, leaning a little this way and that."""
        reg = pane.buffer(-0.14)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.5, y1, 0.62)):
            for x in np.arange(x0 + (0.22 if j % 2 else 0.0), x1, 0.44):
                lean = blade_rng.uniform(-0.12, 0.12)
                h = blade_rng.uniform(0.32, 0.46)
                out += flat(LineString([(x, y), (x + lean, y - h)]).intersection(reg))
        return [l for l in out if l.length > 0.15]

    textures = {
        "wood": wood,
        "iron": lambda p, c: [],
        "armour": lambda p, c: scales(p),
        "armour_border": rivets,
        "hide": lambda p, c: [],
        "hide_lit": lambda p, c: [],
        "trunk": lambda p, c: [],
        "ear": lambda p, c: [],
        "leg_far": lambda p, c: hatch(p.buffer(-0.1), 0.34, 45),
        "hills": lambda p, c: hatch(p.buffer(-0.1), 0.42, 0),
        "grass": grass,
        "iron_head": lambda p, c: [],
        "shaft": lambda p, c: [],
    }

    return Subject(
        name="eleazar-elephant-peace",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=E["details"] + [rib for sh, hd, rib in SPEARS],
        eyes=[],
        halo=HALO,
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
