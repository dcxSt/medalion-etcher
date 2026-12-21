"""Agnes the Lamb - the lost sheep (Luke 15:4).

Agnes was the hundredth sheep, the one who wandered. She got herself stuck on a ledge above a ravine
for most of an afternoon, chewing a thistle and admiring the view, until the shepherd left the
ninety-nine to come and fetch her, which she maintains was the plan all along.

Dusk. Agnes (the same lamb as the reverse, from _agnes_lamb_common.py) stands on a rock ledge at the
brink of a ravine, head down, contentedly munching the thistle that grows there, while the shepherd's
hand lets his crook down over the clifftop above her to hook her by the scruff (the hand and its sleeve
are all we see of him). Behind her, across the ravine, the sun is going down behind a far hill where
the ninety-nine graze, small and patient; its last rays fan across the sky, which darkens toward
night at the top. The reverse has a radiant, frontal icon instead.

Design units are about mm on the medallion (the builder lands at ~1.03 mm/unit). The foreground
scenery (ledge, chasm, cliff, crook, hand) is drawn in design units and mapped through ctx.T, so it
stays put round her whatever scale the builder settles on; the far background (sky, sun, far hill)
is drawn in mm. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _agnes_lamb_common import (hatch, lamb, lamb_textures, lighten, outline_inside, place,  # noqa: E402
                                seal_slivers, solid, tidy)

from medallion_lib import Subject, catmull  # noqa: E402

POSE = dict(
    head=((13.1, -8.7), -44.0, 1.2),
    ear=(168.0, 2.25, 1.15),
    close=0.06,
    tufts=[
        [(11.9, -9.3, 1.85)],
        [(2.0, -8.6, 1.8), (5.4, -8.85, 1.92), (8.9, -8.8, 1.92)],
        [(0.15, -6.7, 1.65), (3.6, -6.85, 1.95), (7.1, -6.95, 1.95), (10.45, -6.9, 1.9)],
        [(2.4, -4.95, 1.75, -3.8), (5.75, -5.0, 1.8, -3.72), (9.1, -5.05, 1.75, -3.85)],
    ],
    legs={
        "fore_near": {"joints": [(10.6, -5.3), (10.8, -3.1), (10.9, -2.0), (10.95, -0.9), (11.0, -0.5)],
                      "widths": [1.5, 1.25, 1.25, 0.98, 0.98], "hoof": (11.15, 0.0, 1.3, 0.95, 0)},
        "fore_far": {"joints": [(9.0, -5.3), (8.85, -3.1), (8.75, -2.0), (8.75, -0.9), (8.8, -0.5)],
                     "widths": [1.45, 1.2, 1.2, 0.97, 0.97], "hoof": (8.95, 0.0, 1.3, 0.95, 0)},
        "hind_near": {"joints": [(2.0, -5.3), (1.5, -3.5), (1.25, -2.2), (1.45, -1.0), (1.6, -0.5)],
                      "widths": [1.8, 1.35, 1.15, 0.98, 0.98], "hoof": (1.8, 0.0, 1.3, 0.95, 0)},
        "hind_far": {"joints": [(4.0, -5.3), (3.5, -3.5), (3.25, -2.2), (3.45, -1.0), (3.6, -0.5)],
                     "widths": [1.7, 1.3, 1.1, 0.95, 0.95], "hoof": (3.8, 0.0, 1.3, 0.95, 0)},
    },
    tail=[(-0.5, -7.7), (-1.7, -7.45), (-2.45, -6.4), (-2.4, -5.0), (-1.75, -4.25), (-0.95, -4.6), (-0.55, -5.9)],
    eye="open",
)

PLACE = dict(k=1.164, off=(6.73, 28.79))
LEDGE = 28.79                # the soles of her hooves: the ledge's top (design units)
SUN = np.array([6.3, 13.7])  # the setting sun, on the far hill's skyline (mm)
BRINK = 6.5                  # where her ledge ends and the ravine falls away (design units)


def thistle(base, top):
    """A heraldic thistle growing from base up to top (the tips of its florets): a stem with two spiny leaves,
    a round bulb of bracts, and a flared brush of florets on top. Returns (stem and leaves, bulb, florets)."""
    base, top = np.asarray(base, float), np.asarray(top, float)
    up = (top - base) / np.linalg.norm(top - base)
    rt = np.array([-up[1], up[0]]) * -1                     # to the right of the plant
    H = np.linalg.norm(top - base)
    P = lambda u, r: tuple(base + up * u + rt * r)           # u along the plant, r to its right
    hb, hf = 1.75, 1.45                                      # bulb and floret heights
    ub = H - hf - hb                                         # bottom of the bulb
    stem = LineString([P(0, 0), P(ub + 0.3, 0)]).buffer(0.24, 8, cap_style="flat")

    def spiny_leaf(u0, side, L, rise):
        """A thistle leaf: a blade from the stem, out and up, with three spiny lobes along its upper edge."""
        sd = side
        base_lo, base_hi = P(u0 - 0.28, 0.2 * sd), P(u0 + 0.28, 0.2 * sd)
        pts = [base_hi]
        for t, lobe in ((0.3, 0.42), (0.62, 0.38), (1.0, 0.0)):
            uu, rr = u0 + rise * t, sd * (0.2 + L * t)
            if lobe:
                pts.append(P(uu + 0.32, rr - sd * 0.12))
                pts.append(P(uu + 0.32 + lobe, rr + sd * 0.12))   # spine tip
                pts.append(P(uu + 0.18, rr + sd * 0.05))
            else:
                pts.append(P(uu, rr))                              # the leaf's point
        pts += [P(u0 + rise * 0.55 - 0.18, sd * (0.2 + L * 0.55)), P(u0 + rise * 0.2 - 0.25, sd * (0.2 + L * 0.2)), base_lo]
        return Polygon(pts).buffer(0)
    leaves = [spiny_leaf(0.45, 1, 2.0, 1.0), spiny_leaf(1.05, -1, 1.75, 0.95)]
    bulb = Polygon(catmull([P(ub, 0.0), P(ub + 0.25, 0.78), P(ub + 0.95, 0.95), P(ub + hb, 0.58), P(ub + hb, -0.58),
                            P(ub + 0.95, -0.95), P(ub + 0.25, -0.78)], closed=True, n=8)).buffer(0)
    u0 = ub + hb - 0.15
    florets = Polygon([P(u0, -0.55), P(H - 0.2, -1.05), P(H - 0.05, -0.62), P(H - 0.3, -0.42), P(H, -0.2),
                       P(H - 0.25, 0.0), P(H, 0.2), P(H - 0.3, 0.42), P(H - 0.05, 0.62), P(H - 0.2, 1.05), P(u0, 0.55)])
    return unary_union([stem] + leaves).buffer(0), bulb, florets.buffer(0)


CROOK_AT = (25.5, 13.55)     # the middle of the crook's hook (design units, ~mm)
CROOK_TILT = 16.0            # the staff leans this far from upright, toward the upper right


def crook_shape(at, tilt, r=1.45, w=0.92, L=20.0, sweep=245.0, flick=0.55):
    """A shepherd's crook let down from above: the staff hangs from the upper right and its hook curls
    under and up toward her, its tip turned out a little, as a crook's is. at = the hook's centre."""
    at = np.asarray(at, float)
    th = np.linspace(0, np.radians(sweep), 48)              # from the staff's foot, down round the bottom, up
    arc = [(r * np.cos(t), r * np.sin(t)) for t in th]
    te = th[-1]                                              # the tip turns outward, away from the hook's middle
    tip = (r * np.cos(te) + flick * np.cos(te) + 0.25 * np.sin(te), r * np.sin(te) + flick * np.sin(te) - 0.25 * np.cos(te))
    pts = [(r, -L)] + arc + [tip]                            # local: staff straight up from the hook's right side
    g = LineString(pts).buffer(w / 2, 16)
    g = affinity.rotate(g, tilt, origin=(0, 0))
    return affinity.translate(g, *at)


def shepherd_hand(at, tilt, r=1.45, grip=2.55):
    """The shepherd's hand (all we see of him): a fist round the staff, `grip` above the hook, and his sleeved
    forearm reaching in from beyond the rim at the upper right. Returns (fist, sleeve, finger lines)."""
    at = np.asarray(at, float)
    place = lambda g: affinity.translate(affinity.rotate(g, tilt, origin=(0, 0)), *at)
    fist = Polygon(catmull([(r - 1.0, -grip + 0.75), (r - 1.05, -grip - 0.7), (r - 0.2, -grip - 0.95), (r + 0.75, -grip - 0.85),
                            (r + 1.05, -grip - 0.2), (r + 0.95, -grip + 0.65), (r + 0.1, -grip + 0.95)], closed=True, n=8))
    d = np.array([1.0, -0.35]); d /= np.linalg.norm(d)            # the forearm runs out, beyond the rim
    nn = np.array([-d[1], d[0]])
    b = np.array([r + 0.55, -grip - 0.25])
    sleeve = Polygon([tuple(b + nn * 0.62), tuple(b + nn * 0.85 + d * 9), tuple(b - nn * 0.85 + d * 9), tuple(b - nn * 0.62)])
    fingers = [LineString([(r - 0.95, -grip + y), (r + 0.25, -grip + y)]) for y in (-0.45, 0.0, 0.45)]
    return place(fist), place(sleeve), [place(f) for f in fingers]


def build(style):
    L = place(lamb(POSE), **PLACE)
    lamb_sil = L["sil"]

    # ---------------- the thistle she is eating: its flower is in her mouth ----------------
    mouth = np.array(L["Hp"](3.55, -0.72))
    th_x = mouth[0] + 0.35
    th_stem, th_bulb, th_tuft = thistle((th_x, LEDGE), mouth + np.array([0.15, 0.25]))
    th_top_y = th_bulb.bounds[3] - 0.2                     # just inside the bottom of the flower
    th_bulb = th_bulb.difference(lamb_sil)
    th_tuft = th_tuft.difference(lamb_sil)
    th_stem = th_stem.difference(lamb_sil).difference(th_bulb)
    plant = unary_union([th_stem, th_bulb, th_tuft])

    parts = L["parts"] + [plant]
    leads = list(L["leads"]) + [g.difference(lamb_sil.buffer(-0.02)) for g in
                                (th_bulb.exterior, th_tuft.exterior.difference(th_bulb.buffer(-0.02)),
                                 th_stem.boundary.difference(th_bulb.buffer(-0.02)))]
    leads.append(outline_inside(L, parts))
    leads += seal_slivers(unary_union(parts), leads)

    def role_of(pt, pane):
        if lamb_sil.contains(pt):
            return L["role"](pt)
        if th_tuft.buffer(0.02).contains(pt):
            return "floret"
        if th_bulb.buffer(0.02).contains(pt):
            return "bracts"
        if th_stem.buffer(0.02).contains(pt):
            return "leaf"
        return "clear"

    # ---------------- the scene at dusk ----------------
    def scenery(ctx, fr):
        regs = []
        big = 60
        # the sky darkening to night at the top
        regs.append({"poly": Polygon([(-20, -20), (60, -20), (60, 60), (-20, 60)]), "role": "dusk_dark"})
        # the sun's last rays fan up across the sky from behind the far hill; lower wedges are brighter
        roles = ["dusk_dark", "dusk_ray", "dusk_blue", "dusk_ray", "dusk_blue", "dusk_ray", "dusk_glow", "dusk_ray",
                 "dusk_glow", "dusk_ray"]
        lo, hi = -100.0, 15.0
        n = len(roles)
        for i in range(n):
            a0, a1 = np.radians(lo + (hi - lo) * i / n), np.radians(lo + (hi - lo) * (i + 1) / n)
            regs.append({"poly": Polygon([tuple(SUN), tuple(SUN + 60 * np.array([np.cos(a0), np.sin(a0)])),
                                          tuple(SUN + 60 * np.array([np.cos(a1), np.sin(a1)]))]), "role": roles[i]})
        regs.append({"poly": Point(*SUN).buffer(1.75, 64), "role": "sun"})
        # the far hill where the ninety-nine graze, across the ravine
        far = Polygon(catmull([(-2, 14.6), (2.5, 13.9), (6.0, 13.75), (9.5, 14.0), (13.0, 15.0), (18.0, 16.6), (40, 18.0)],
                              n=10).tolist() + [(40, big), (-2, big)])
        regs.append({"poly": far, "role": "far_hill"})
        # below it the far side of the ravine drops away in shadow (seen behind her legs)
        slope = Polygon(catmull([(-2, 18.9), (4.0, 18.7), (10.0, 19.3), (18.0, 20.3), (40, 20.8)], n=10).tolist()
                        + [(40, big), (-2, big)])
        regs.append({"poly": slope, "role": "far_slope"})
        # ---- the foreground is drawn in design units (about mm) and mapped with her, so it fits at any scale ----
        T = ctx.T
        g = LEDGE - 0.18                                   # the ledge's top: just above her soles
        # the chasm itself, beyond the brink of her ledge and under its lip
        chasm = Polygon([(-2, 21.5), (3.2, 21.4), (5.6, 23.0), (BRINK, g), (BRINK + 0.6, 31.0), (BRINK + 2.0, big), (-2, big)])
        regs.append({"poly": T(chasm), "role": "chasm"})
        # the ledge she stands on: a lit shelf with a cracked lip
        ledge = Polygon([(BRINK, g), (40, g), (40, big), (BRINK + 2.0, big), (BRINK + 0.6, 31.0)])
        regs.append({"poly": T(ledge), "role": "rock_lit",
                     "leads": [T(LineString([(BRINK + 0.25, g + 1.3), (13.0, g + 1.65), (20.0, g + 1.2),
                                             (26.0, g + 1.45), (40, g + 1.1)])),
                               T(LineString([(16.5, g + 1.45), (17.2, 40)]))]})
        # the cliff rising behind her on the right, lit by the low sun, up to the clifftop the shepherd leans over;
        # its edge comes up behind the thistle's stem to its flower
        wall = Polygon([(th_x, g), (th_x, th_top_y), (27.9, 21.0), (28.8, 17.8), (30.8, 15.0), (33.0, 13.2), (40, 11.5),
                        (40, g)])
        regs.append({"poly": T(wall), "role": "rock_lit",
                     "leads": [T(LineString([(28.8, 17.8), (29.4, 21.6), (28.9, g + 0.5)])),
                               T(LineString([(29.4, 21.6), (40, 22.6)]))]})
        # the shepherd's crook, let down over the clifftop by his hand: its hook hangs open just above her head
        crook = T(crook_shape(CROOK_AT, CROOK_TILT))
        regs.append({"poly": crook, "role": "wood", "lead_mm": 0.45})
        fist, sleeve, _ = shepherd_hand(CROOK_AT, CROOK_TILT)
        regs.append({"poly": T(sleeve), "role": "sleeve", "lead_mm": 0.45})
        regs.append({"poly": T(fist), "role": "hand", "lead_mm": 0.45})
        return tidy(regs, fr["avail"], hard=("wood", "hand", "sleeve"))

    # ---------------- painted glass (mm) ----------------
    def dusk_ray(pane, ctx):
        """The sun's last light: fine streaks running straight out from it."""
        reg = pane.buffer(-0.12)
        return [LineString([SUN, SUN + np.array([np.cos(a), np.sin(a)]) * 40]).intersection(reg)
                for a in np.linspace(-np.pi, np.pi, 260, endpoint=False)]

    # the ninety-nine, far off on the hill: little white sheep with dark heads and legs, spaced apart
    FLOCK = [(3.75, 15.25, 1), (5.65, 14.95, -1), (7.55, 15.1, 1), (9.4, 15.45, -1), (4.6, 16.95, -1), (6.6, 16.6, 1)]

    def far_hill(pane, ctx):
        """Green hill, and on it the flock: each sheep a white oval body, a dark head, two legs."""
        reg = pane.buffer(-0.08)
        out, sheep = [], []
        for x, y, f in FLOCK:
            body = Polygon([(x + 0.55 * np.cos(t), y + 0.34 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 28)])
            if not pane.buffer(-0.12).contains(body.buffer(0.2)):
                continue
            sheep.append(body.buffer(0.16))
            out.append(LineString(body.exterior.coords))
            out += solid(Point(x + f * 0.6, y - 0.14).buffer(0.18, 12))
            out += [LineString([(x + dx, y + 0.3), (x + dx, y + 0.64)]) for dx in (-0.3, 0.3)]
        if sheep:
            reg = reg.difference(unary_union(sheep))
        return out + hatch(reg, 0.42, 45)

    def rock(pane, ctx):
        """Sunlit stone: sparse broken strata, tilted a little, and a scatter of grit."""
        reg = pane.buffer(-0.2)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = reg.bounds
        rng = np.random.default_rng(int(abs(x0 * 13 + y0 * 7)) % 997)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.45, y1, 0.85)):
            x = x0 - rng.uniform(0, 1.2)
            while x < x1:
                L = rng.uniform(0.9, 1.8)
                out.append(LineString([(x, y), (x + L, y - 0.12 * L)]).intersection(reg))
                x += L + rng.uniform(0.6, 1.3)
        for _ in range(int(reg.area / 1.6)):
            q = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
            if reg.buffer(-0.1).contains(q):
                out.append(LineString(q.buffer(0.07, 6).exterior.coords))
        return [g for g in out if not g.is_empty]

    def hand_tex(pane, ctx):
        """The fingers curled round the staff."""
        _, _, fingers = shepherd_hand(CROOK_AT, CROOK_TILT)
        return [ctx.T(f).intersection(pane.buffer(-0.12)) for f in fingers]

    tex = lamb_textures(1)
    tex.update({
        "dusk_ray": dusk_ray,
        "dusk_blue": lambda pane, ctx: hatch(pane.buffer(-0.1), 0.45, 0),
        "dusk_glow": lambda pane, ctx: [],
        "dusk_dark": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.36, 45) + hatch(pane.buffer(-0.08), 0.36, -45),
        "sun": lambda pane, ctx: [],
        "far_hill": far_hill,
        "far_slope": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.34, -45),
        "chasm": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.3, 45) + hatch(pane.buffer(-0.08), 0.3, -45),
        "rock_lit": rock,
        "bracts": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.3, 60) + hatch(pane.buffer(-0.08), 0.3, -60),
        "wood": lambda pane, ctx: [],
        "hand": hand_tex,
        "sleeve": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.32, 90),
        "leaf": lambda pane, ctx: hatch(pane.buffer(-0.06), 0.3, 45),
        "floret": lambda pane, ctx: hatch(pane.buffer(-0.06), 0.26, 90),
    })

    return lighten(Subject(
        name="agnes-lamb",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=L["details"],
        eyes=L["eyes"],
        halo=(L["Hp"](1.2, 1.1), 2.7),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    ))
