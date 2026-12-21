"""Frater Lupo the Wolf - the wolf in sheep's clothing (Matthew 7:15), in retirement. Reverse of lupo-wolf.

In later life, worried that his reputation still frightened the lambs, Lupo took to wearing a
sheepskin to the pasture; the sheep were not fooled for a moment, but they appreciated the effort.

Lupo (the same figure as the front, from _lupo_wolf_common.py, mirrored to face left) stands in a
green pasture, haloed, nose lifted into a shaft of light, eyes closed in serene good intentions.
He wears a big woolly coat whose lamb's-head hood is pushed back onto his nape: a little sheep's face
with its eyes shut and its ears hanging limp (it is only a hood). His long muzzle, upright ears,
lean legs and dark-tipped bushy tail all stick out. At his feet a real sheep, facing us, gives the
viewer a flat, half-lidded, unimpressed look. Behind them a rail fence crosses the hill with a
shepherd's crook leaning on it. Long shafts of light come in from beyond the upper-left rim
(the front has wedges from the hole instead).

Design units: the wolf is built facing right in the shared design frame, then mirrored and placed
by PLACE; everything else is in mm (the builder lands at ~1.0 mm/unit). Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _lupo_wolf_common import hatch, smooth, solid, tidy, transform, wolf, wolf_textures  # noqa: E402

from medallion_lib import Subject, catmull, curve  # noqa: E402

POSE = dict(
    head=((24.0, 16.5), 13.0, 1.12),
    eyes_closed=True,
    legs={
        "fore_near": {"outline": [(20.6, 20.4), (22.4, 20.6), (22.5, 23.4), (22.3, 25.4), (22.15, 27.2),
                                  (22.25, 28.4), (22.3, 29.3), (21.25, 29.3), (21.15, 28.4), (21.05, 26.8),
                                  (20.9, 25.0), (20.55, 23.4)], "paw": (21.05, 29.6, 1.6, 0)},
        "fore_far": {"outline": [(18.6, 20.4), (20.4, 20.6), (20.25, 23.4), (20.0, 25.4), (19.85, 27.2),
                                 (19.95, 28.4), (20.0, 29.3), (18.95, 29.3), (18.85, 28.4), (18.75, 26.8),
                                 (18.6, 25.0), (18.25, 23.4)], "paw": (18.75, 29.6, 1.6, 0)},
        "hind_near": {"outline": [(10.6, 19.6), (12.8, 20.0), (13.6, 22.3), (13.1, 23.9), (12.1, 25.3),
                                  (11.6, 26.6), (11.65, 28.3), (11.7, 29.3), (10.6, 29.3), (10.5, 28.3),
                                  (10.25, 26.6), (9.75, 25.1), (9.2, 23.6), (8.95, 22.0), (9.2, 20.4)],
                      "paw": (10.55, 29.6, 1.6, 0)},
        "hind_far": {"outline": [(12.4, 19.8), (14.6, 20.3), (15.4, 22.5), (15.0, 24.0), (14.3, 25.3),
                                 (14.0, 26.6), (14.1, 28.3), (14.15, 29.25), (13.05, 29.25), (12.95, 28.3),
                                 (12.7, 26.6), (12.2, 25.1), (11.6, 23.6)], "paw": (13.0, 29.55, 1.6, 0)},
    },
    tail=[(10.0, 18.2), (8.7, 18.5), (7.5, 19.6), (6.8, 21.3), (6.65, 23.2), (7.1, 24.9), (8.0, 26.1),
          (9.1, 26.85), (10.1, 26.75), (10.0, 24.6), (10.2, 22.4), (10.6, 20.4)],
    tail_tip=[(6.0, 24.2), (7.4, 24.55), (9.2, 24.2), (10.3, 24.0)],
    tail_tip_close=[(10.6, 30.0), (6.0, 30.0)],
    # (the saddle, shoulder and thigh markings are under the coat; they still split the haunch and tail)
    saddle_line=curve([(20.05, 19.8), (17.6, 20.2), (15.0, 20.0), (12.5, 19.4), (10.3, 19.2), (8.9, 19.9)], n=16),
    shoulder_line=curve([(19.5, 17.1), (20.0, 18.9), (20.1, 20.9), (20.6, 23.5)], n=12),
    thigh_line=curve([(13.8, 19.1), (14.3, 20.6), (14.0, 21.6), (13.6, 22.4)], n=12),
    hock_line=curve([(9.6, 26.5), (10.8, 26.2), (12.2, 26.1)], n=6),
)

# where the wolf lands: scale, shift, then mirrored about x = mirror_x so he faces left
PLACE = dict(k=0.93, off=(0.5, 2.25), mirror_x=17.5)
LIGHT_DEG = -140.0           # direction of the light's source from the medallion centre (upper left)


def woolly(pts, bump=0.32, step=0.85, n=10):
    """A fleece outline: a smooth closed curve through pts, with round wool bumps all along it."""
    base = Polygon(catmull(pts, closed=True, n=n)).buffer(0)
    ring = base.exterior
    L = ring.length
    m = max(int(L / step), 6)
    curls = [ring.interpolate(L * i / m).buffer(bump, 12) for i in range(m)]
    return unary_union([base] + curls).buffer(0.05).buffer(-0.05)


def sheep_face(cx, cy, s=1.0, droopy=False):
    """A sheep's face seen from the front: a long face with its ears straight out to the sides, or
    (droopy: the empty hood) slim ears hanging out and down, thin enough that the lead fills them."""
    P = lambda pts: [(cx + s * x, cy + s * y) for x, y in pts]
    face = smooth(P([(-0.95, -1.0), (0.0, -1.35), (0.95, -1.0), (0.8, 0.4), (0.45, 1.25), (0.0, 1.45),
                     (-0.45, 1.25), (-0.8, 0.4)]), n=8)
    if droopy:
        ear_r = Polygon(P([(0.5, -0.86), (1.3, -0.68), (2.0, -0.2), (2.18, 0.1), (2.0, 0.12), (1.24, -0.4),
                           (0.5, -0.56)]))
    else:
        ear_r = smooth(P([(0.4, -0.85), (1.9, -1.0), (2.35, -0.6), (1.9, -0.2), (0.4, -0.1)]), n=6)
    ear_l = affinity.scale(ear_r, -1, 1, origin=(cx, 0))
    return face, ear_r, ear_l


def build(style):
    W = transform(wolf(POSE), **PLACE)
    place = lambda g: affinity.affine_transform(g, [-PLACE["k"], 0, 0, PLACE["k"],
                                                    2 * PLACE["mirror_x"] - PLACE["off"][0], PLACE["off"][1]])

    # ---- the sheepskin, drawn in the wolf's own (facing-right) frame: a woolly coat from the shoulders
    # to the rump and down over the belly; his head, ruff, legs and tail stick out ----
    fleece = place(woolly([(22.7, 19.0), (21.7, 17.3), (19.3, 16.45), (15.8, 16.2), (12.4, 16.6), (10.2, 17.6),
                           (9.2, 19.4), (9.3, 21.7), (10.6, 23.6), (13.0, 24.5), (16.4, 24.65), (19.7, 24.45),
                           (21.9, 23.3), (22.9, 21.2)], bump=0.36, step=0.9))

    # the lamb's-head hood, pushed back onto his nape (mm): its face looks out at us, eyes shut and ears
    # limp. A rim of wool round it joins it to the coat.
    HX, HY = 15.55, 18.1
    hood_face, hood_er, hood_el = sheep_face(HX, HY, 0.8, droopy=True)
    hood_ears = unary_union([hood_er, hood_el])
    hood = unary_union([hood_face, hood_ears, unary_union([hood_face, hood_ears]).buffer(0.34)])
    coat = unary_union([fleece, hood])

    # ---- a sheep at his feet, facing us, with a flat, unimpressed look ----
    SX, SY = 9.15, 24.1                        # centre of its face
    face_s, ear_r, ear_l = sheep_face(SX, SY)
    sheep_body = woolly([(SX - 2.5, SY + 0.6), (SX - 2.2, SY - 1.3), (SX - 0.9, SY - 2.0), (SX + 0.9, SY - 2.0),
                         (SX + 2.2, SY - 1.3), (SX + 2.5, SY + 0.6), (SX + 1.8, SY + 2.0), (SX, SY + 2.3),
                         (SX - 1.8, SY + 2.0)], bump=0.4, step=0.95)
    sheep_legs = [Polygon([(x - 0.52, SY + 1.6), (x + 0.52, SY + 1.6), (x + 0.5, SY + 4.0), (x - 0.5, SY + 4.0)])
                  for x in (SX - 1.2, SX + 1.2)]
    sheep = unary_union([sheep_body, face_s, ear_r, ear_l] + sheep_legs)

    # ---- the shepherd's crook leaning on the fence; its foot is hidden behind the wolf ----
    st0, st1 = np.array([25.25, 22.8]), np.array([28.6, 9.6])
    u = (st1 - st0) / np.linalg.norm(st1 - st0)
    rt = np.array([-u[1], u[0]])
    hook_r = 1.35
    hc = st1 - rt * hook_r
    a0 = np.arctan2(st1[1] - hc[1], st1[0] - hc[0])
    hook = [tuple(hc + hook_r * np.array([np.cos(a), np.sin(a)])) for a in np.linspace(a0, a0 - np.radians(210), 24)]
    crook = LineString([tuple(st0 + (st1 - st0) * t) for t in np.linspace(0, 1, 10)] + hook[1:]).buffer(0.5, 16)

    parts = [W["sil"], coat, sheep, crook]
    leads = [l.difference(coat.buffer(-0.02)) for l in W["leads"]]
    # the hood's face and ears as one noded set of lines, so every piece ends on another lead
    leads += [coat.boundary, unary_union([hood_face.exterior] + [e.exterior.difference(hood_face)
                                                                 for e in (hood_er, hood_el)])]
    leads += [face_s.exterior, sheep_body.exterior.difference(unary_union([ear_r, ear_l]).buffer(-0.02))] + \
             [e.exterior.difference(face_s) for e in (ear_r, ear_l)]

    def role_of(pt, pane):
        if crook.buffer(0.02).contains(pt):
            return "pale"
        if sheep.buffer(0.02).contains(pt):
            if face_s.buffer(0.02).contains(pt):
                return "pale"
            if sheep_body.buffer(-0.05).contains(pt):
                return "wool"
            return "solid"                                   # the sheep's dark legs
        if hood_face.buffer(0.02).contains(pt):
            return "pale"
        if hood_ears.buffer(0.02).contains(pt):
            return "solid"
        if coat.buffer(0.02).contains(pt):
            return "wool"
        return W["role"](pt)

    # ---------------- the pasture (mm) ----------------
    def light_src(c0):
        return np.asarray(c0) + 34.0 * np.array([np.cos(np.radians(LIGHT_DEG)), np.sin(np.radians(LIGHT_DEG))])

    def scenery(ctx, fr):
        regs = []
        # long shafts of light from beyond the upper-left rim; the middle one falls on his lifted face
        S = light_src(fr["c0"])
        face = np.asarray(W["Hp"](4.5, 0.2))
        a_face = np.degrees(np.arctan2(face[1] - S[1], face[0] - S[0]))
        step = 6.0
        for i in range(-10, 11):
            a0, a1 = np.radians(a_face + (i - 0.5) * step), np.radians(a_face + (i + 0.5) * step)
            regs.append({"poly": Polygon([tuple(S), tuple(S + 80 * np.array([np.cos(a0), np.sin(a0)])),
                                          tuple(S + 80 * np.array([np.cos(a1), np.sin(a1)]))]),
                         "role": "beam" if i % 2 == 0 else "sky_b"})
        big = 60
        # rolling green hills behind, a level meadow in front
        far_hill = Polygon(catmull([(-5, 18.5), (6, 17.4), (14, 18.6), (22, 17.2), (30, 15.8), (40, 15.6)],
                                   n=10).tolist() + [(40, big), (-5, big)])
        regs.append({"poly": far_hill, "role": "hill"})
        meadow = Polygon(catmull([(-5, 22.6), (8, 22.2), (18, 22.6), (28, 21.9), (40, 22.2)], n=10).tolist()
                         + [(40, big), (-5, big)])
        regs.append({"poly": meadow, "role": "meadow"})
        # the rail fence along the hill on the right: two rails, two posts clear of the crook
        rails = [Polygon([(22.0, 16.6), (34, 15.6), (34, 16.5), (22.0, 17.5)]),
                 Polygon([(22.0, 18.6), (34, 17.8), (34, 18.7), (22.0, 19.5)])]
        posts = [Polygon([(x - 0.45, 20.5), (x - 0.45, 15.2), (x + 0.45, 15.0), (x + 0.45, 20.5)]) for x in (22.6, 29.6)]
        regs.append({"poly": unary_union(rails), "role": "wood"})
        regs.append({"poly": unary_union(posts), "role": "wood"})
        return tidy(regs, fr["avail"], hard=("wood",))

    # ---------------- textures (mm) ----------------
    def wool(pane, ctx):
        """Wool: little curls, loosely scattered, each turned its own way."""
        reg = pane.buffer(-0.16)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(abs(x0 * 97 + y0 * 31)) % 9999)
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.3, y1, 0.56)):
            for xx in np.arange(x0 + (0.33 if j % 2 else 0) + 0.2, x1, 0.66):
                c = np.array([xx, yy]) + rng.uniform(-0.09, 0.09, 2)
                a = rng.uniform(0, 2 * np.pi)
                th = np.linspace(a, a + 2 * np.pi * 0.8, 14)
                r = rng.uniform(0.16, 0.21)
                g = LineString(np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th)])
                if reg.contains(g):
                    out.append(g)
        return out

    def meadow(pane, ctx):
        """Grass: little three-blade tufts."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(11)
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.9, y1 + 1, 0.95)):
            for xx in np.arange(x0 + (0.8 if j % 2 else 0), x1, 1.6):
                b = np.array([xx, yy]) + rng.uniform(-0.2, 0.2, 2)
                for dx, h, lean in ((-0.3, 0.5, -0.15), (0, 0.8, 0), (0.3, 0.5, 0.15)):
                    out.append(LineString([b + (dx + lean * t * t, -h * t) for t in np.linspace(0, 1, 5)]).intersection(reg))
        return out

    def beam(pane, ctx):
        """Light: fine streaks running along the shaft, away from the source."""
        reg = pane.buffer(-0.12)
        S = light_src(ctx.c0)
        c = np.array(pane.centroid.coords[0])
        u = (c - S) / np.linalg.norm(c - S)
        n = np.array([-u[1], u[0]])
        return [LineString([c + n * o - u * 25, c + n * o + u * 25]).intersection(reg) for o in np.arange(-5, 5, 0.6)]

    tex = wolf_textures(-1, W["mask"])
    tex.update({"wool": wool, "pale": lambda pane, ctx: [], "solid": lambda pane, ctx: solid(pane.buffer(0.02)),
                "meadow": meadow, "hill": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.42, 45),
                "wood": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.3, 90), "beam": beam})

    # the sheep's flat look: eyes half shut under level lids; a small nose and a straight mouth.
    # The hood's eyes are shut, with a faint smile.
    def half_eye(x, y, r=0.2):
        th = np.linspace(0, np.pi, 16)
        return solid(Polygon(np.c_[x + r * np.cos(th), y + r * np.sin(th)]), step=0.045) + \
            [LineString([(x - r - 0.12, y), (x + r + 0.12, y)])]

    details = W["details"] + half_eye(SX - 0.42, SY - 0.32) + half_eye(SX + 0.42, SY - 0.32) + [
        curve([(SX - 0.25, SY + 0.75), (SX, SY + 0.9), (SX + 0.25, SY + 0.75)], n=4),
        LineString([(SX - 0.28, SY + 1.12), (SX + 0.28, SY + 1.12)]),
        curve([(HX - 0.52, HY - 0.32), (HX - 0.32, HY - 0.2), (HX - 0.12, HY - 0.32)], n=6),
        curve([(HX + 0.12, HY - 0.32), (HX + 0.32, HY - 0.2), (HX + 0.52, HY - 0.32)], n=6),
        curve([(HX - 0.18, HY + 0.6), (HX, HY + 0.72), (HX + 0.18, HY + 0.6)], n=4)]

    return Subject(
        name="lupo-wolf-sheepskin",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=W["eyes"],
        halo=(W["Hp"](2.9, 0.8), 4.0 * PLACE["k"]),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
