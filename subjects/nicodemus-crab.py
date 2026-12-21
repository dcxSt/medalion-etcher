"""Nicodemus the Hermit Crab - born again, by night (John 3:3-4).

"How can a man be born when he is old? can he enter the second time into his mother's womb?"
Nicodemus came to the teacher by night to ask how a grown creature could be born again; he was told,
and went straight back to the beach and moved into a new shell.

Night on the beach. Nicodemus (the shared figure in _nicodemus_crab_common.py: googly eyes on two
stalks, long whip antennae, a red shield, one big dotted claw and one small one, banded jointed legs)
is climbing out of the mouth of his new house, a big turban shell standing on the sand behind him: a
cone of whorls with slanted sutures and spiral cords, its panes in a checker of gold, clear and
corded glass, the dark inside of its mouth showing under him. His big claw rests over the old shell he
has outgrown, lying empty on the sand at his feet, its mouth dark. His lantern stands on the beach
on the left in a disc of glow rings; the crescent moon hangs over the sea in the left shoulder, and
its light breaks the water into short glints below it. The sky is a fan of dark starry wedges round
the hole; his own nimbus (see nimbus_regions) is round his eyes.

Layout: drawn in mm. The builder places the group at about k = 1.10; the beach and the sea are drawn
for that placement (PIN) and follow the figure through follower() if it ever drifts. The crab is
posed in coin mm (MM, drawn for his waist at REF) and moved, all of a piece, to the shell's mouth.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

sys.path.insert(0, os.path.dirname(__file__))
from _nicodemus_crab_common import (Crab, Pose, StarField, crosshatch, dots, extend_ends, follower, hatch,  # noqa: E402
                                    nimbus_regions, nimbus_textures, panes_of, plug_slivers, pose_dict, rings,
                                    role_lookup, smooth, stack, tidy, wedge, whelk)

from medallion_lib import Subject, flat  # noqa: E402

SHELL_AT, SHELL_TILT, SHELL_S = (12.2, 23.3), 15.0, 1.12        # the new shell: where, tipped back, size
SHELL_KW = dict(slant=1.1, bulge=0.18, mouth=(0.72, 0.52, 0.44, 0.5, -12.0))
OLD_AT, OLD_TILT, OLD_S, OLD_MIRROR = (25.3, 27.8), -88.0, 0.43, False   # the old one, lying on its side
LANTERN_AT = (6.1, 19.0)          # the top of its ring; it stands on the sand
REF, TILT = (17.4, 23.9), 5.0     # MM below is drawn for his waist at REF; he is moved to the shell's mouth
Y_HOR, Y_SHORE = 18.35, 23.2    # the horizon and the shore line (mm, for the placement PIN)
PIN = (1.0965, (-1.094, -3.794))  # the builder's placement (k, off) when the scene was laid out
MOON = (7.4, 10.2)               # the crescent moon's centre (mm), in the left shoulder
GLOW_R = 3.3                     # the lantern's glow
STAR_GAP = 1.5                   # stars no closer than this (mm)
# limb joints in coin mm (converted to his local frame below)
MM = dict(
    small=((20.0, 23.3), (21.2, 22.8), (22.4, 22.2), -24.0, 10.0),
    big=((19.6, 23.9), (21.1, 24.9), (22.5, 23.8), -12.0, 12.0),
    antennae=([(20.9, 22.1), (22.6, 20.4), (24.6, 17.4), (26.2, 13.6), (26.0, 11.4)],
              [(20.7, 21.9), (21.9, 19.6), (22.9, 16.7), (23.6, 13.6)]),
    stalk_near=[(20.1, 21.4), (20.4, 20.0), (20.7, 18.75)],
    stalk_far=[(18.9, 21.3), (18.4, 19.9), (18.0, 18.45)],
    legs=[[(19.4, 24.8), (20.3, 26.4), (20.4, 28.2), (21.2, 30.0)],
          [(18.2, 24.9), (18.6, 26.8), (18.4, 28.6), (18.9, 30.4)]],
    halo=((20.0, 20.9), 3.8),        # his nimbus: centre (coin mm, like the rest of MM) and radius
    eye_r=(0.86, 0.8),
)


def lantern_shape():
    """A pilgrim's lantern standing on the sand (local: the top of its ring at the origin, y down): a
    hanging ring, a pointed cap, the glass with its flame, two side posts, a broad foot."""
    ring = Point(0, 0.55).buffer(0.2, 24)          # small enough to etch solid
    cap = Polygon([(0, 0.7), (1.45, 1.75), (1.6, 2.05), (-1.6, 2.05), (-1.45, 1.75)]).buffer(0)
    body = Polygon([(-1.2, 2.0), (1.2, 2.0), (1.1, 4.75), (-1.1, 4.75)])
    base = Polygon([(-1.55, 4.7), (1.55, 4.7), (1.4, 5.65), (-1.4, 5.65)]).buffer(0)
    flame = smooth([(0, 2.45), (0.45, 3.35), (0.38, 3.95), (0, 4.2), (-0.38, 3.95), (-0.45, 3.35)], n=8)
    return {"ring": ring, "cap": cap, "body": body, "base": base, "flame": flame}


def build(style):
    SP = Pose(SHELL_AT, angle=SHELL_TILT, s=SHELL_S)
    W = pose_dict(SP, whelk(**SHELL_KW))
    waist = W["mouth_c"] + np.array([1.0, -0.6])      # half out of its mouth, the dark inside showing
    dv = waist - np.array(REF)
    P = Pose(tuple(waist), angle=TILT, s=1.0)
    loc = lambda pts: [P.inv(np.asarray(p) + dv) for p in pts]
    cfg = {"small": tuple(loc(MM["small"][:3])) + (MM["small"][3] + TILT, MM["small"][4]),
           "big": tuple(loc(MM["big"][:3])) + (MM["big"][3] + TILT, MM["big"][4]),
           "antennae": tuple(loc(a) for a in MM["antennae"]),
           "stalk_near": loc(MM["stalk_near"]), "stalk_far": loc(MM["stalk_far"]),
           "legs": [loc(l) for l in MM["legs"]],
           "halo": (P.inv(np.asarray(MM["halo"][0]) + dv), MM["halo"][1]), "eye_r": MM["eye_r"]}
    C = Crab(P, **cfg)
    OP = Pose(OLD_AT, angle=OLD_TILT, s=OLD_S, mirror=OLD_MIRROR)
    O = pose_dict(OP, whelk(N=4, Hs=5.0, cuts=0, body_cuts=((), ()), cords=(), slant=1.1, bulge=0.18,
                            mouth=(0.7, 0.52, 0.44, 0.5, -12.0)))
    LT = {k: affinity.translate(v, *LANTERN_AT) for k, v in lantern_shape().items()}

    shell_body = W["sil"].difference(W["aperture"])
    shell_leads = W["sutures"] + W["cords"] + W["cuts"]
    shell_roles = panes_of(shell_body, shell_leads, W["whorls"], ["lira", "clear", "lira", "gold"])
    old_body = O["sil"].difference(O["aperture"])
    old_roles = panes_of(old_body, O["sutures"], O["whorls"], ["old", "clear"])

    shell_role = role_lookup(shell_roles, "lira")
    old_role = role_lookup(old_roles, "old")

    layers = []
    layers.append({"poly": C.big["dactyl"], "role": "claw"})
    layers.append({"poly": C.big["pollex"], "role": "claw"})
    layers.append({"poly": C.big["palm"], "role": "claw"})
    layers.append({"poly": C.big["carpus"], "role": "red"})
    layers.append({"poly": C.big["merus"], "role": "red"})
    layers.append({"poly": O["aperture"], "role": "dark"})          # the old shell, empty, in front of his legs
    layers.append({"poly": old_body, "role": old_role, "leads": O["sutures"]})
    for lg in C.legs:
        layers.append({"poly": lg["poly"], "role": lg["role"], "leads": lg["joints"]})
    for a in C.antennae:
        layers.append({"poly": a, "role": "dark"})
    layers.append({"poly": C.bulb_near, "role": "clear"})
    layers.append({"poly": C.bulb_far, "role": "clear"})
    layers.append({"poly": C.stalk_near, "role": "stalk"})
    layers.append({"poly": C.stalk_far, "role": "stalk"})
    for k in ("dactyl", "pollex", "palm", "carpus", "merus"):
        layers.append({"poly": C.small[k], "role": "claw"})
    layers.append({"poly": LT["ring"], "role": "dark"})
    layers.append({"poly": LT["flame"], "role": "clear"})
    layers.append({"poly": LT["cap"], "role": "dark"})
    layers.append({"poly": LT["base"], "role": "lamp_foot"})
    layers.append({"poly": LT["body"], "role": "lamp"})
    layers.append({"poly": C.carapace, "role": "shield"})
    layers.append({"poly": shell_body, "role": shell_role, "leads": shell_leads})
    layers.append({"poly": W["aperture"], "role": "dark"})
    parts, leads, role = stack(layers)
    # tidy the figure for etching: fill the pockets of sky shut in between its parts, run lead ends on to
    # the outline, then fill with lead any piece of glass too small to etch
    _, pockets = plug_slivers(parts, leads, k=1.12, style=style)
    parts += pockets
    leads = extend_ends(leads, parts)
    plugs, more = plug_slivers(parts, leads, k=1.12, style=style)
    parts += more
    leads += plugs

    def role_of(pt, pane):
        return role(pt) or "clear"

    flame_c = np.array(LT["flame"].centroid.coords[0])

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        hc = np.asarray(fr["hole_c"])
        big = 60
        regs = []
        # the night sky: wedges round the hole, dark starry glass and blue by turns
        edges = [-90 + 22.5 * i for i in range(17)]
        for i in range(16):
            regs.append({"poly": wedge(hc, edges[i], edges[i + 1]), "role": "night" if i % 2 else "night_blue"})
        F = follower(ctx, *PIN)                       # the beach and the sea stay in register with him
        regs.append({"poly": F(box(-big, Y_HOR, big, big)), "role": "sea"})
        xs = np.linspace(-2, 37, 80)
        shore = [(x, Y_SHORE + 0.22 * np.sin(2 * np.pi * x / 8.0 + 0.6)) for x in xs]
        sand = F(Polygon(shore + [(37, big), (-2, big)]))
        regs.append({"poly": sand, "role": "sand"})
        # the lantern's glow, above the beach it stands on
        regs.append({"poly": Point(*ctx.Tp(flame_c)).buffer(GLOW_R, 96).difference(sand), "role": "glow"})
        moon = Point(*MOON).buffer(2.5, 96).difference(Point(MOON[0] + 1.25, MOON[1] - 0.75).buffer(2.15, 96))
        regs.append({"poly": moon, "role": "moon"})
        # his nimbus, painted on top of the sky (the halo is ours, not the builder's: see nimbus_regions)
        regs += nimbus_regions(ctx.Tp(C.halo[0]), C.halo[1] * ctx.k)
        return tidy(regs, fr["avail"], keep=("moon", "nimbus", "nimbus_rim"))

    stars = StarField(seed=11, gap=STAR_GAP, y_max=22)

    def night(pane, ctx, base):
        return stars.paint(pane, base)

    def sea(pane, ctx):
        """Night water: rows of long dashes; under the moon they break into short bright glints."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        h = np.random.default_rng(5)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.2, y1, 0.34)):
            half = 1.0 + 0.3 * (y - Y_HOR)
            x = x0 - (1.1 if j % 2 else 0.3)
            while x < x1:
                if abs(x - MOON[0]) < half + 0.3 * h.uniform():
                    ln, gap = 0.3 + 0.4 * h.uniform(), 0.8 + 0.8 * h.uniform()
                else:
                    ln, gap = 2.4 + 0.8 * h.uniform(), 0.3
                out += flat(LineString([(x, y), (x + ln, y)]).intersection(reg))
                x += ln + gap
        return [l for l in out if l.length > 0.15]

    def shield(pane, ctx):
        """His red shell: vertical lines, with a shine left clear along the edge toward the light."""
        reg = pane.buffer(-0.08)
        lit = pane.difference(affinity.translate(pane, 0.55, 0.7)).buffer(0.05)
        return hatch(reg.difference(lit), 0.38, 90)

    lirae = W["lirae"]

    def lira(pane, ctx):
        """Spiral cords: fine lines following the coil, between one suture and the next."""
        reg = pane.buffer(-0.09)
        out = []
        for l in lirae:
            out += flat(ctx.T(l).intersection(reg))
        return [l for l in out if l.length > 0.2]

    return Subject(
        name="nicodemus-crab",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=C.eyes,
        halo=None,
        avoid=C.ant_lines + C.stalk_lines,
        scenery=scenery,
        sky_rays=0,
        textures={**nimbus_textures(lambda c: c.Tp(C.halo[0]), C.halo[1]),
                  "claw": lambda p, c: dots(p.buffer(-0.2), 0.7, 0.12),
                  "lira": lira,
                  "old": lambda p, c: hatch(p.buffer(-0.08), 0.42, 45),
                  "leg": lambda p, c: hatch(p.buffer(-0.08), 0.42, 90),
                  "leg_band": lambda p, c: [],
                  "lamp_foot": lambda p, c: hatch(p.buffer(-0.08), 0.36, 90),
                  "stalk": lambda p, c: [],
                  "lamp": lambda p, c: rings(p.buffer(-0.08), c.Tp(flame_c), 0.3),
                  "night": lambda p, c: night(p, c, lambda r: crosshatch(r, 0.34)),
                  "night_blue": lambda p, c: night(p, c, lambda r: hatch(r, 0.42, 0)),
                  "sea": sea, "shield": shield,
                  "sand": lambda p, c: dots(p.buffer(-0.15), 0.6, 0.07, jitter=0.15, seed=2),
                  "glow": lambda p, c: rings(p.buffer(-0.08), c.Tp(flame_c), 0.42),
                  "moon": lambda p, c: []},
    )
