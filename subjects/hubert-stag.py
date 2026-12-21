"""Hubert the Stag - the vision in the Ardennes, Good Friday 683 (front; the reverse is hubert-stag-brook).

On Good Friday a nobleman called Hubert went hunting in the Ardennes instead of going to church, and
cornered a great stag, who turned, looked him in the eye, and showed a shining cross between his antlers.

Deep in a forest glade the stag (the shared figure, _hubert_stag_common.py) stands facing us, his body
at three-quarters receding to the left, the classic pose of the Hubert vision. His great antlers rise
either side of the hole like tracery, twelve points in all, solid black. Between them, rising from behind
his brow, stands the cross in clear glass, and the light streams out of it: narrow shafts of bright
glass alternate with wider bands of dusk all round the window. A beech stands at each side of the glade,
dark leafy crown on a grey trunk. The hunter is not shown, only what he dropped: his hunting horn lies in
the bracken on the right (curved, its dark bell up, two metal bands and the baldric looping between
them; the strap is what makes it read as a hunting horn and not a tusk), and his longbow leans where it
was flung against the left-hand beech, its string a lead line. The floor of the glade is bracken.

The light comes from the cross, not the hole (sky_rays=0): the cross's own sunburst is scenery wedges
from where its arms meet. No halo: the cross is his glory. The stag's mane is drawn in rounded tufts;
pointed ones read as fangs under the face, and a lead across the muzzle read as an open mouth.

Design units are about mm on the medallion; the builder lands at ~1.03 mm/unit. All scenery is drawn
through ctx.T, so it moves with the stag if the placement drifts. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hubert_stag_common import (antler, blade, clean, curve, fern_sprigs, hatch, leaf, lobed, mirror,  # noqa: E402
                                 mirror_pts, smooth, solid, stag_textures, strokes, tidy, unit, wedge)

from medallion_lib import Subject, catmull, flat  # noqa: E402

CX = 17.5
BAR = 17.6                     # the cross's crossbar; the light streams from where its arms meet
CROSS_C = (CX, BAR)
Y_M = 28.45                    # the glade floor (bracken), level


def cross_shape():
    """A Latin cross with gently flared ends; its foot rises from behind the stag's brow."""
    a, f, L = 0.6, 0.84, 0.45          # half-width of an arm, half-width at the flared end, flare length
    top, bot, span = 16.45, 20.9, 1.75
    arms = [
        Polygon([(CX - a, BAR), (CX - a, top + L), (CX - f, top), (CX + f, top), (CX + a, top + L), (CX + a, BAR)]),
        box(CX - a, BAR, CX + a, bot),
        Polygon([(CX, BAR - a), (CX - span + L, BAR - a), (CX - span, BAR - f), (CX - span, BAR + f),
                 (CX - span + L, BAR + a), (CX, BAR + a)]),
    ]
    arms.append(mirror(arms[2]))
    return clean(unary_union(arms))


# ---- the stag: head facing us (symmetric), body at three-quarters, receding to the left ----
HEAD_R = [(17.5, 20.15), (18.45, 20.2), (19.2, 20.5), (19.6, 21.1), (19.7, 21.75), (19.5, 22.5), (19.1, 23.3),
          (18.8, 24.1), (18.6, 24.85), (18.3, 25.45), (17.5, 25.7)]
EAR_R = [(19.35, 20.75), (20.6, 20.05), (21.9, 19.75), (22.95, 19.85), (22.45, 20.65), (21.3, 21.35), (19.6, 22.2)]
EYE_R = (19.0, 21.85)
MUZZLE = [(15.8, 23.75), (16.7, 24.2), (17.5, 24.35), (18.3, 24.2), (19.2, 23.75)]   # painted pale (no lead)
NOSE = [(16.85, 24.85), (17.5, 24.7), (18.15, 24.85), (18.2, 25.25), (17.5, 25.5), (16.8, 25.25)]
# neck, chest and barrel in one outline; the neck's top rises under both ears (no notch between them)
BODY = [(16.0, 21.9), (15.1, 22.35), (14.2, 22.6), (12.9, 22.85), (11.9, 23.1), (11.1, 23.5), (10.65, 24.2),
        (10.5, 25.0), (10.7, 25.8), (11.2, 26.4), (12.1, 26.75), (13.3, 26.85), (14.6, 26.75), (15.7, 27.0),
        (16.6, 27.45), (18.1, 27.75), (19.6, 27.6), (20.6, 27.0), (21.05, 25.9), (21.0, 24.8), (20.7, 23.6),
        (20.3, 22.55), (19.6, 21.95), (18.7, 21.8)]
# the mane hangs under his chin: rounded shaggy tufts, never pointed (pointed ones read as teeth)
MANE = [(15.95, 23.7), (15.55, 24.6), (15.5, 25.5), (15.85, 26.25), (16.55, 26.5), (17.2, 26.75), (17.9, 26.8),
        (18.6, 26.6), (19.3, 26.45), (19.85, 26.05), (20.05, 25.3), (19.85, 24.5), (19.35, 23.7)]
# legs: centreline and widths; the hind feet stand a little higher (further back)
LEGS = {
    "fore_near": ([(20.15, 26.3), (20.3, 28.5), (20.2, 29.8), (20.3, 31.0)], [1.4, 0.95, 0.78, 0.9]),
    "fore_far": ([(17.2, 26.9), (17.0, 28.8), (16.9, 30.0), (16.85, 31.0)], [1.25, 0.92, 0.76, 0.88]),
    "hind_near": ([(11.75, 25.3), (11.6, 26.7), (11.15, 28.3), (11.35, 29.4), (11.5, 30.3)],
                  [2.2, 1.6, 0.92, 0.78, 0.88]),
    "hind_far": ([(13.9, 26.4), (13.8, 28.5), (14.0, 29.5), (14.1, 30.4)], [1.15, 0.86, 0.76, 0.86]),
}
SHOULDER = [(16.0, 22.0), (15.9, 23.8), (15.4, 25.4), (15.8, 26.8), (16.4, 28.0)]
THIGH = [(12.8, 22.4), (13.25, 24.2), (13.3, 25.8), (12.9, 27.4)]
# right antler (the left is its mirror): the beam leaves the burr up and out, then rises beside the collar
# to a cupped crown; brow, bez and trez rise from it. The brow tines keep clear of the cross's arms.
BEAM_R = [(18.9, 20.6), (20.1, 19.4), (21.6, 18.25), (23.4, 16.95), (25.0, 15.1), (26.05, 12.8), (26.55, 10.4),
          (26.7, 8.6), (26.8, 7.4)]
TINES_R = [[(19.85, 19.65), (20.55, 18.7), (20.95, 17.7), (21.0, 16.85)],
           [(21.3, 18.5), (22.0, 17.3), (22.15, 16.2), (22.1, 15.4)],
           [(24.3, 16.2), (24.75, 14.8), (24.85, 13.6), (24.75, 12.7)]]
CROWN_R = [[(26.55, 10.2), (26.0, 9.1), (25.6, 8.0)],
           [(26.6, 10.1), (27.6, 9.3), (28.2, 8.3)]]

# ---- the hunter's things: his horn dropped in the bracken on the right, his bow flung against the beech ----
HORN_CL = [(21.85, 27.7), (23.0, 28.95), (24.8, 28.8), (26.3, 27.2), (27.3, 25.0)]     # mouthpiece -> bell
HORN_W = [0.45, 0.95, 1.12, 1.45, 2.2]
STRAP = [(22.55, 28.2), (22.75, 26.8), (24.1, 25.65), (25.6, 26.0), (26.25, 26.85)]    # the baldric, band to band
BOW_CL = [(5.6, 21.9), (7.6, 23.5), (8.9, 25.6), (10.15, 29.4)]                      # the bow's limb, tip to tip


def build(style):
    # ---------------- the stag ----------------
    head = smooth(HEAD_R + mirror_pts(HEAD_R[-2:0:-1]), n=12)
    ear_r = smooth(EAR_R, n=10)
    ears = [mirror(ear_r), ear_r]
    body = smooth(BODY, n=12)
    mane = smooth(MANE, n=8).difference(head)
    legs = {k: blade(c, w) for k, (c, w) in LEGS.items()}
    ar, fill_r = antler(BEAM_R, TINES_R, CROWN_R)
    antlers = [mirror(ar), ar]
    antler_fill = fill_r + [mirror(f) for f in fill_r]
    cross = cross_shape()

    # ---------------- the horn ----------------
    horn_body = blade(HORN_CL, HORN_W)
    end, prev = np.array(HORN_CL[-1]), np.array(HORN_CL[-2])
    ax = np.degrees(np.arctan2(*(end - prev)[::-1]))
    bell = affinity.rotate(affinity.scale(Point(*end).buffer(1.0, 32), 0.6, 1.25), ax, origin=tuple(end))
    hc = LineString(catmull(HORN_CL, n=16))

    def band(sn, half):
        """A metal band across the horn at fraction sn of its length."""
        p = np.array(hc.interpolate(sn, normalized=True).coords[0])
        q = np.array(hc.interpolate(sn + 0.01, normalized=True).coords[0])
        t = (q - p) / np.linalg.norm(q - p)
        nrm = np.array([-t[1], t[0]])
        return LineString([p - nrm * half, p + nrm * half])

    bands = [band(0.3, 0.8), band(0.72, 1.2)]
    strap_cl = curve(STRAP, n=10)
    strap = strap_cl.buffer(0.2).difference(horn_body.buffer(-0.05))      # solid: thinner than the outline lead
    horn = clean(unary_union([horn_body, bell, strap]))

    # ---------------- the bow: a longbow limb, solid lead; its string is the edge of a scenery pane ----------------
    bow = clean(blade(BOW_CL, [0.36, 0.6, 0.68, 0.6, 0.36]))
    bow_cl = LineString(catmull(BOW_CL, n=16))
    bow_d = Polygon(list(bow_cl.coords) + [BOW_CL[0]]).buffer(0)

    # the head, ears, antlers and cross get a small fillet where they meet; the legs do not, so each leg's
    # outline lead ends exactly on the silhouette
    top = unary_union([head] + ears + antlers + [cross]).buffer(0.2).buffer(-0.2)
    stag = clean(unary_union([top, body, mane] + list(legs.values())))
    stag = clean(stag.difference(horn.buffer(0.02)))
    parts = [stag, horn, bow]

    # ---------------- leads ----------------
    near = unary_union([legs["fore_near"], legs["hind_near"]])
    far = unary_union([legs["fore_far"], legs["hind_far"]])
    inner = body.buffer(-0.05)
    leads = [head.exterior, cross.exterior.difference(head.buffer(-0.05)), mane.exterior]
    leads += [e.exterior.difference(head.buffer(-0.05)) for e in ears]
    leads += [a.exterior for a in antlers] + antler_fill
    leads += [legs[k].exterior.difference(inner) for k in ("fore_near", "hind_near")]
    leads += [legs[k].exterior.difference(inner).difference(near.buffer(0.02)) for k in ("fore_far", "hind_far")]
    leads += [body.exterior.intersection(legs[k].buffer(0.05)).difference(near) for k in ("fore_far", "hind_far")]
    body_only = body.difference(head).difference(mane)
    leads += [curve(SHOULDER, n=10).intersection(body_only), curve(THIGH, n=10).intersection(body_only)]
    leads.append(body.exterior.intersection(legs["fore_near"].buffer(0.05)))     # the chest over the near foreleg
    for k, (cl, w) in LEGS.items():          # solid black hooves: two leads through the hoof, with the outline
        x, y = cl[-1]
        for dy in (0.15, 0.42):
            leads.append(LineString([(x - 1, y - dy), (x + 1, y - dy)]).intersection(legs[k]))
    leads += [horn_body.exterior.difference(bell.buffer(0.03)), bell.exterior]
    leads += [b.intersection(horn_body) for b in bands]
    leads += [strap_cl.difference(horn_body.buffer(-0.05))]
    leads += [bow_cl, bow_cl.offset_curve(0.15), bow_cl.offset_curve(-0.15)]

    haunch = Polygon(list(curve(THIGH, n=10).coords)[::-1] + [(5, 29), (5, 22)]).buffer(0)
    chest = Polygon(list(curve(SHOULDER, n=10).coords) + [(25, 29), (25, 21)]).buffer(0)
    muzzle = Polygon(list(curve(MUZZLE, n=8).coords) + [(20, 27), (15, 27)]).buffer(0)
    legs_only = unary_union(list(legs.values())).difference(body.buffer(-0.1))

    def role_of(pt, pane):
        if horn.buffer(0.05).contains(pt):
            if bell.contains(pt):
                return "horn_mouth"
            return "st_dark" if strap.contains(pt) else "horn"
        if bow.buffer(0.05).contains(pt):
            return "st_dark"
        if cross.buffer(0.05).contains(pt) and not head.contains(pt):
            return "clear"
        if any(a.contains(pt) for a in antlers):
            return "st_antler"
        if any(e.contains(pt) for e in ears) and not head.contains(pt):
            return "st_ear"
        if head.contains(pt):
            return "st_face"
        if mane.contains(pt):
            return "st_ruff"
        if far.contains(pt) and legs_only.contains(pt):
            return "st_coat_dark"
        if legs_only.contains(pt):
            return "st_leg"
        if haunch.contains(pt) or chest.contains(pt):
            return "st_coat"
        return "st_coat_dark"

    # ---------------- the glade (design units, drawn through ctx.T) ----------------
    trees = []
    for sgn in (-1, 1):
        X = (lambda x: x) if sgn < 0 else (lambda x: 35 - x)
        trunk = blade([(X(5.0), 31.5), (X(6.2), 28.6), (X(5.3), 25.6), (X(5.1), 22.0), (X(5.5), 18), (X(6.0), 14)],
                      [8.0, 6.4, 3.2, 2.4, 1.9, 1.5])                  # its roots flare to the floor
        crown = unary_union([lobed(X(4.2), 15.0, 2.6, 0.3 * sgn), lobed(X(6.8), 17.6, 2.2, 1.1 * sgn),
                             lobed(X(3.0), 19.4, 2.3, 2.0 * sgn)])
        trees.append((trunk, crown))

    def scenery(ctx, fr):
        T = ctx.T
        c = ctx.Tp([CROSS_C])[0]
        regs = []
        # the cross's glory: narrow shafts of light, wider bands of dusk between, all round the window
        a = -90.0
        while a < 270:
            regs.append({"poly": wedge(c, a - 5, a + 5), "role": "ray"})
            regs.append({"poly": wedge(c, a + 5, a + 17.5), "role": "dusk"})
            a += 22.5
        for trunk, crown in trees:
            regs.append({"poly": T(trunk), "role": "bark"})
            regs.append({"poly": T(crown), "role": "leaves"})
        regs.append({"poly": T(box(-5, Y_M, 40, 40)), "role": "bracken"})
        regs.append({"poly": T(bow_d), "role": "dusk"})          # between the bow and its string
        return tidy(regs, fr["avail"])

    # ---------------- painted glass (mm) ----------------
    tex = stag_textures(+1)

    def ray(pane, ctx):
        """A shaft of light: a couple of fine streaks running out from the cross."""
        reg = pane.buffer(-0.25)
        c0 = ctx.Tp([CROSS_C])[0]
        cen = np.array(pane.centroid.coords[0])
        a0 = np.degrees(np.arctan2(cen[1] - c0[1], cen[0] - c0[0]))
        out = []
        for a in (a0 - 2.0, a0 + 2.0):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([c0 + d * 3, c0 + d * 40]).intersection(reg))
        return out

    def bark(pane, ctx):
        """Grey beech bark: broken vertical lines."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(x0 * 10))
        out = []
        for x in np.arange(x0 + 0.3, x1, 0.5):
            y = y0 + rng.uniform(0, 1.0)
            while y < y1:
                ln = rng.uniform(0.8, 1.8)
                out += flat(LineString([(x, y), (x + 0.05, y + ln)]).intersection(reg))
                y += ln + rng.uniform(0.4, 0.8)
        return out

    def leaves(pane, ctx):
        """A dark leafy crown: dark glass crowded with small leaves left clear (leaves, so it is no cloud)."""
        reg = pane.buffer(-0.14)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = pane.bounds
        r2 = np.random.default_rng(int(abs(x0 * 977 + y0 * 31)) % 9999)
        lvs = []
        for i, x in enumerate(np.arange(x0 + 0.2, x1, 0.9)):
            for j, y in enumerate(np.arange(y0 + 0.1 + (0.35 if i % 2 else 0), y1, 0.7)):
                cc = np.array([x, y]) + r2.uniform(-0.08, 0.08, 2)
                lf = leaf(cc, (-50 if j % 2 else -130) + r2.uniform(-10, 10), 0.95, 0.5)
                if reg.contains(lf) and not any(lf.buffer(0.1).intersects(o) for o in lvs):
                    lvs.append(lf)
        bg = reg.difference(unary_union([l.buffer(0.12) for l in lvs])) if lvs else reg
        return [l.exterior for l in lvs] + hatch(bg, 0.34, 45) + hatch(bg, 0.34, -45)

    muzzle_mm = []

    def face(pane, ctx):
        """Fine hair on the face, lying down toward the nose; the muzzle is left pale."""
        if not muzzle_mm:
            muzzle_mm.append(ctx.T(muzzle))
        reg = pane.buffer(-0.16).difference(muzzle_mm[0])
        return strokes(reg, unit([0.0, 1.0]), 0.6, 0.5, 0.34, 9, curl=0.05, jitter=0.08)

    tex.update({
        "st_face": face,
        "ray": ray,
        "dusk": lambda p, c: hatch(p.buffer(-0.08), 0.36, 0),
        "bracken": fern_sprigs,
        "leaves": leaves,
        "bark": bark,
        "horn": lambda p, c: [],                                           # pale horn
        "horn_mouth": lambda p, c: hatch(p.buffer(-0.06), 0.28, 45) + hatch(p.buffer(-0.06), 0.28, -45),
    })
    return Subject(
        name="hubert-stag",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=solid(smooth(NOSE, n=6)),                                  # the dark nose
        eyes=[(EYE_R, 0.27), (mirror_pts([EYE_R])[0], 0.27)],
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
