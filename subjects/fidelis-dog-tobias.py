"""Fidelis the Dog - the road to Media (Tobit 5-6, 11:4). Reverse of fidelis-dog.

Long before Roch, as a young dog, Fidelis walked to Media and back with Tobias and a stranger who turned
out to be the archangel Raphael - "and the dog went with them" - the only dog in all of scripture who went
anywhere on purpose.

Fidelis (the shared figure in _fidelis_dog_common.py, mirrored to face left: the same floppy liver ear,
liver saddle, studded collar, feathered sickle tail with its white tip and earnest brow), haloed, walks
the road along the river Tigris with his head up and his tail wagging, leading the way. Ahead of him, on
the left, the archangel walks as his guide, shown only as his great wing sweeping up the left-hand rim
(gold coverts along the rim, long white flight feathers with round ends) and his tall knobbed staff
planted on the road. Behind him, on the right, young Tobias's hand hangs down out of his red sleeve and
embroidered cuff, holding the big fish from the Tigris on a cord: head up, scaled body, fins, forked tail.
Beyond the river roll the hills, a nearer range and a far one; even wedges of light fan from the hole,
alternating glow rings and plain glass. The scene is open and airy where the front is a dense wood.

Design units are about mm on the medallion; the builder lands at ~1.10 mm/unit (K0, OFF0 below). The
subject (dog, staff, hand and fish) and all the landscape go through ctx.T; only the wing is drawn
directly on the frame, along the rim, and scenery() warns if the placement moves away from K0, OFF0 so
the wing can be re-checked against the staff and the dog's nose. The cord is a subject part thinner than
the outline lead, so it etches as one solid black stroke. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fidelis_dog_common import (blade, catmull, curve, dog, dog_textures, dots, frill, hatch, rim_wing,  # noqa: E402
                                 smooth, tidy, transform, wedge)

from medallion_lib import Subject, flat, tex_scales  # noqa: E402

# Fidelis walking, head carried high (drawn facing right, then mirrored to face left: he leads the way)
WALK = dict(
    head=((20.1, 17.9), 5.0, 1.05),
    ear_swing=2.0,
    torso=dict(
        front=frill([(20.9, 21.5), (21.4, 22.5), (21.2, 23.6), (20.3, 24.6)], amp=0.2, n=3),
        belly=frill([(19.6, 24.95), (17.5, 25.0), (15.3, 24.6), (13.4, 24.0)], amp=0.22, n=4),
        rear=[(12.0, 23.9), (10.4, 23.5)] + frill([(9.4, 22.8), (8.75, 21.8), (8.6, 20.8)], amp=0.18, n=2),
        back=[(8.75, 20.0), (9.6, 19.2), (11.5, 18.85), (14.0, 18.9), (16.2, 18.7), (17.6, 18.3), (18.6, 17.95)],
    ),
    legs={
        "fore_near": {"joints": [(19.6, 22.8), (20.3, 25.3), (21.1, 27.2), (21.5, 28.2)],
                      "widths": [2.6, 1.5, 1.15, 1.15], "paw": (21.1, 28.95, 1.55, -14)},
        "fore_far": {"joints": [(17.8, 23.2), (17.6, 25.8), (17.4, 27.9), (17.3, 28.9)],
                     "widths": [2.2, 1.4, 1.15, 1.15], "paw": (17.0, 29.4, 1.55, 0)},
        "hind_near": {"joints": [(10.8, 21.0), (12.3, 24.0), (11.2, 26.6), (10.9, 28.9)],
                      "widths": [3.6, 2.2, 1.3, 1.15], "paw": (10.6, 29.4, 1.55, 0)},
        "hind_far": {"joints": [(12.8, 21.8), (14.5, 24.3), (14.0, 26.5), (14.5, 28.9)],
                     "widths": [2.8, 1.8, 1.15, 1.05], "paw": (14.2, 29.4, 1.5, 0)},
    },
    tail=dict(cl=[(9.4, 19.4), (8.7, 17.7), (8.6, 15.8), (9.5, 14.3), (11.0, 13.8), (12.0, 14.6)],
              widths=[2.0, 1.8, 1.6, 1.3, 0.95, 0.5], tip=0.25),
    saddle=[(10.0, 18.2), (13, 18.0), (16.4, 17.9), (17.6, 18.5), (17.6, 20.0), (16.7, 21.6), (14.9, 22.1),
            (13.1, 21.5), (11.3, 21.9), (9.7, 21.2), (9.3, 19.8)],
    collar=((18.3, 17.6), (19.75, 20.9), 0.95),
    mouth="closed",
)
KD, MX, OFFD = 0.86, 15.8, (0.0, 4.42)      # the dog's placement: scale, mirror line, offset (x' = 2 MX - KD x)
K0, OFF0 = 1.1023, (-1.653, -3.095)          # where the builder places this design (mm per unit, offset in mm)

Y_RIV = (22.6, 25.6)  # the river Tigris: far bank, near bank (the road runs in front of it)
STAFF = ((7.4, 26.75), (6.55, 12.4))      # Raphael's staff, planted ahead of the dog
HAND = (27.7, 15.2)                       # Tobias's hand (the knuckles), hanging at his side from above
FISH_MOUTH = (27.35, 17.55)               # the fish hangs head up from a cord in his fingers
FISH_K, FISH_W = 1.0, 3.1


def fish_shape(W=FISH_W):
    """A big river fish hanging head up (local: mouth at the origin, body down +y). Returns body, tail fin,
    dorsal fin."""
    hw = W / 2
    right = [(0.25, 0.0), (0.72, 0.32), (1.08, 1.05), (1.3, 1.95), (hw, 3.1), (hw * 0.96, 4.3), (1.1, 5.4),
             (0.6, 6.3), (0.36, 6.75)]
    left = [(-x * 0.92, y) for x, y in right[::-1]]
    body = smooth([(0.0, -0.05)] + right + left, n=8)
    tail = Polygon([(0.33, 6.5), (1.35, 7.7), (1.25, 8.35), (0.45, 7.7), (0.0, 7.55), (-0.45, 7.7), (-1.25, 8.35),
                    (-1.35, 7.7), (-0.33, 6.5)]).buffer(0.12).buffer(-0.12)
    dorsal = Polygon([(1.2, 2.25), (2.65, 2.85), (2.45, 4.4), (1.3, 4.75)]).buffer(0.15).buffer(-0.15)
    return body, tail, dorsal


def build(style):
    D = transform(dog(WALK), KD, OFFD, mirror_x=MX)

    # ---------------- Raphael's staff ----------------
    (sx0, sy0), (sx1, sy1) = STAFF
    staff = unary_union([blade([(sx0, sy0), (sx1, sy1)], [1.05, 0.95]), Point(sx1, sy1).buffer(0.75, 24)])

    # ---------------- Tobias: his hand, and the fish on a cord ----------------
    hx, hy = HAND
    # his right hand hangs from his sleeve (from above): the back of the hand, the thumb along its front
    # (left) edge, the fingers curled under at the bottom round a loop of cord (local: knuckles at the origin)
    back = smooth([(-0.8, -2.35), (0.85, -2.35), (1.1, -1.4), (1.35, -0.3), (1.25, 0.45), (0.95, 0.78),
                   (0.62, 0.6), (0.3, 0.92), (0.0, 0.98), (-0.3, 0.92), (-0.58, 0.62), (-0.9, 0.78), (-1.2, 0.45),
                   (-1.25, -0.4), (-1.05, -1.5)], n=8)
    thumb = blade([(-0.95, -1.5), (-1.45, -0.55), (-1.75, 0.25), (-1.65, 0.75)], [0.78, 0.72, 0.62, 0.5])
    put = lambda g: affinity.translate(g, hx, hy)
    hand = put(unary_union([back, thumb]).buffer(0.1).buffer(-0.1))
    thumb_w = put(thumb)
    knuckles = [put(curve(pts, n=5)) for pts in ([(-0.58, 0.55), (-0.5, 0.15), (-0.4, -0.2)],
                                                   [(0.62, 0.55), (0.55, 0.15), (0.45, -0.2)])]
    cord = LineString([(hx, hy + 0.8), (FISH_MOUTH[0], FISH_MOUTH[1] + 0.25)]).buffer(0.2, cap_style="flat")
    hand_cord = unary_union([hand, cord]).buffer(0)          # the cord is thinner than the outline: solid
    # the sleeve and its cuff, from the wrist straight up out of the window (scenery, design units)
    sleeve = Polygon([(hx - 1.3, hy - 3.1), (hx - 1.55, hy - 14), (hx + 1.85, hy - 14), (hx + 1.5, hy - 3.1)])
    cuff = Polygon([(hx - 1.2, hy - 1.9), (hx - 1.3, hy - 3.2), (hx + 1.5, hy - 3.2), (hx + 1.35, hy - 1.9)])
    body, tail, dorsal = (affinity.translate(affinity.scale(g, FISH_K, FISH_K, origin=(0, 0)), *FISH_MOUTH)
                          for g in fish_shape())
    fish = unary_union([body, tail, dorsal]).buffer(0.08).buffer(-0.08)
    fm = lambda x, y: (FISH_MOUTH[0] + FISH_K * x, FISH_MOUTH[1] + FISH_K * y)
    eye_c = fm(0.42, 1.15)
    gill = curve([fm(-1.15, 1.6), fm(-0.1, 2.2), fm(1.25, 1.65)], n=8)
    parts = [D["sil"], staff, hand_cord, fish]
    leads = list(D["leads"]) + [body.exterior.intersection(tail.buffer(-0.02)),
                                body.exterior.intersection(dorsal.buffer(0.05)),
                                gill,
                                thumb_w.exterior.intersection(hand.buffer(-0.03))]

    def role_of(pt, pane):
        if hand.buffer(0.02).contains(pt):
            return "skin_pale"
        if staff.buffer(0.02).contains(pt):
            return "r_staff"
        if fish.buffer(0.02).contains(pt):
            if body.buffer(-0.02).contains(pt) and not tail.contains(pt):
                return "fish_head" if pt.y < FISH_MOUTH[1] + 2.05 * FISH_K else "fish_body"
            return "fish_fin"
        return D["role"](pt)

    # the archangel's great wing up the left-hand rim, ahead of the dog (mm on the frame)
    r_tips = lambda t: float(np.interp(t, [0.0, 0.3, 0.6, 0.86, 1.0], [11.6, 10.0, 9.0, 8.5, 12.0]))
    WING = rim_wing(a_root=176.0, a_tip=246.0, lead=15.4, cov=13.5, r_tips=r_tips, n=7, depth=1.25,
                    cov_depth=0.45, rake=-3.0)

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.01 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.2:
            print(f"WARNING: placement moved (k={ctx.k:.4f}, off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})): the wing is "
                  "drawn on the frame - re-check it against the staff and the dog's nose, and update K0, OFF0")
        T = ctx.T
        hc = np.array(fr["hole_c"])
        regs = []
        edges = np.linspace(-270, 90, 17)                 # 16 even wedges of light all round the hole
        for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
            regs.append({"poly": wedge(hc, a0, a1), "role": "sky_a" if i % 2 else "sky_b"})
        # the hills beyond the river: a far range, and nearer rolling hills in front of it
        far_hill = Polygon(catmull([(-5, 14.0), (4.0, 13.2), (9.0, 15.5), (14.0, 18.6), (19.0, 18.0),
                                    (24.0, 14.6), (28.0, 12.6), (32.0, 12.4), (40, 13.5)], n=10).tolist()
                           + [(40, Y_RIV[0] + 0.01), (-5, Y_RIV[0] + 0.01)])
        hills = Polygon(catmull([(-5, 18.0), (3.0, 17.0), (8.0, 18.6), (13.0, 21.0), (18.0, 21.3), (23.0, 19.6),
                                 (27.0, 17.6), (31.0, 17.4), (40, 18.0)], n=10).tolist()
                        + [(40, Y_RIV[0] + 0.01), (-5, Y_RIV[0] + 0.01)])
        regs.append({"poly": T(far_hill), "role": "hill_far"})
        regs.append({"poly": T(hills), "role": "hill"})
        # the river Tigris, and the road along it
        regs.append({"poly": T(box(-5, Y_RIV[0], 40, Y_RIV[1])), "role": "river"})
        regs.append({"poly": T(box(-5, Y_RIV[1], 40, 40)), "role": "road"})
        # the archangel's wing, over the landscape
        regs.append({"poly": WING["wing"], "role": "feather", "leads": WING["partings"]})
        regs.append({"poly": WING["coverts"], "role": "coverts"})
        # Tobias's red sleeve and cuff, from his hand up out of the window
        regs.append({"poly": T(sleeve), "role": "sleeve"})
        regs.append({"poly": T(cuff), "role": "cuff"})
        return tidy(regs, fr["avail"], hard=("feather", "coverts", "sleeve", "cuff"))

    # ---------------- textures (mm) ----------------
    def sky_glow(pane, ctx):
        """Glow rings round the hole."""
        reg = pane.buffer(-0.1)
        hcp = Point(*ctx.hole_c)
        return [l for r in np.arange(7.6, 30, 0.5) for l in flat(hcp.buffer(r, 128).exterior.intersection(reg))
                if l.length > 0.15]

    def river(pane, ctx):
        """The Tigris: rows of small waves (blue)."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.42)):
            x = x0 - (0.55 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString(catmull([(x, y), (x + 0.3, y - 0.12), (x + 0.6, y), (x + 0.9, y)], n=6)).intersection(reg))
                x += 1.15
        return out

    def road(pane, ctx):
        """The dusty road: sparse staggered dashes."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.45, y1, 0.65)):
            xx = x0 + (0.9 if j % 2 else 0.0)
            while xx < x1:
                out += flat(LineString([(xx, yy), (xx + 0.7, yy)]).intersection(reg))
                xx += 1.8
        return out

    def feather_tex(pane, ctx):
        """A white flight feather: a quill down its middle."""
        edge = WING["cov_edge"]
        ring = np.asarray(pane.exterior.coords)
        d = np.array([edge.distance(Point(*q)) for q in ring])
        tip_p = ring[np.argmax(d)]
        root_pts = ring[d < d.min() + 0.25]
        root_p = root_pts.mean(axis=0) if len(root_pts) else ring[np.argmin(d)]
        v = tip_p - root_p
        L = np.linalg.norm(v)
        if L < 1.2:
            return []
        v /= L
        return flat(LineString([tuple(root_p + v * 0.35), tuple(tip_p - v * 0.55)]).intersection(pane.buffer(-0.2)))

    tex = dog_textures(-1)
    tex.update({
        "sky_a": sky_glow, "sky_b": lambda p, c: hatch(p.buffer(-0.08), 0.45, 0),
        "hill": lambda p, c: hatch(p.buffer(-0.08), 0.42, 45),
        "hill_far": lambda p, c: hatch(p.buffer(-0.08), 0.42, -45),
        "river": river, "road": road,
        "sleeve": lambda p, c: hatch(p.buffer(-0.08), 0.34, 90),              # red
        "cuff": lambda p, c: [],
        "feather": feather_tex, "coverts": lambda p, c: dots(p, 0.5, 0.075, 0.14),
        "skin_pale": lambda p, c: [],
        "r_staff": lambda p, c: [],
        "fish_head": lambda p, c: [], "fish_body": lambda p, c: tex_scales(p, 0.55),
        "fish_fin": lambda p, c: hatch(p.buffer(-0.08), 0.28, 90),
    })
    details = D["details"] + knuckles
    return Subject(
        name="fidelis-dog-tobias",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=D["eyes"] + [(eye_c, 0.28)],
        halo=(D["Hp"](1.0, 0.9), 3.6 * KD),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
