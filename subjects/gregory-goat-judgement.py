"""Gregory the Goat - the sheep and the goats (Matthew 25:32-33). Reverse of gregory-goat.

Being a goat he lived long, and being Gregory he spent his last decade practising for the Last
Judgement, where he intends to slip into the queue of sheep wearing a woolly jumper. Theologians are
divided on whether this will work.

The flock is being sorted. The sheep go to the left (the Judge's right hand, Matthew 25:33), the goats
to the right. Gregory (the same goat as the front, from _gregory_goat_common.py, mirrored to face
left) has slipped into the queue behind a sheep, in a fluffy wool jumper: a hood of curls over his
head, sleeves with ribbed cuffs down his forelegs, a ribbed waistband round his middle. His ridged horn
pokes up out of the hood, his beard hangs out under it, and the jumper only reaches halfway: his
shaggy hindquarters, short upright tail and bare goat's legs stick out behind. He wears an innocent
smile, with one eye sliding back toward the great hand that reaches down out of the glory of heaven
(the hole) and points him, gently, to the other side, where a goat waits small on the horizon. The
sky is a rose window of concentric rings of glory round the hole (the front has the noon sun's
wedges instead); below a level horizon, a green pasture.

Design units are about mm on the medallion. The goat is built facing right in the shared frame (ground
at y = 0), dressed in that frame, then mirrored and placed by PLACE; the sheep, the hand and the
scenery are drawn in the placed frame (the builder lands at ~0.88 mm/unit). Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gregory_goat_common import (EYE_R, curve, goat, goat_eye, goat_textures, hatch,  # noqa: E402
                                  lead_fill, lighten, place, seal_slivers, smooth, solid, tidy)

from medallion_lib import Subject, catmull  # noqa: E402

# the same goat as the front: same head, neck and torso; here he stands in the queue, walking slowly
POSE = dict(
    head=((24.2, -14.2), -36.0, 1.0),
    far_horn=False,
    horn_len=1.0,
    horn_rot=55.0,
    horn_ridges=1.25,
    horn_ridge_stop=4.3,
    throat=[(23.7, -11.2), (23.1, -9.8), (22.4, -8.6)],
    torso=[(21.9, -7.4), (21.1, -6.1), (19.3, -5.6), (16.5, -5.45), (13.8, -5.7), (12.2, -6.3), (10.8, -7.4),
           (10.2, -9.0), (10.4, -10.3), (11.3, -10.9), (13.0, -11.0), (15.4, -10.75), (17.4, -10.75), (18.9, -11.2)],
    neck=[(20.8, -12.6), (22.6, -14.2)],
    fringe=[(10.35, -8.4, 1.5, 128, 1.2)],     # a shaggy breech at the back of the thigh
    legs={
        "fore_near": {"joints": [(20.3, -6.8), (20.9, -4.4), (21.0, -2.6), (21.05, -1.2), (21.1, -0.6)],
                      "widths": [2.0, 1.4, 1.32, 1.08, 1.06], "hoof": (21.2, 0.0, 0)},
        "fore_far": {"joints": [(18.8, -6.8), (18.5, -4.3), (18.2, -2.6), (18.05, -1.2), (18.0, -0.6)],
                     "widths": [1.9, 1.3, 1.28, 1.07, 1.06], "hoof": (18.1, 0.0, 0)},
        "hind_near": {"joints": [(12.9, -7.9), (12.4, -5.6), (11.0, -3.1), (11.35, -1.3), (11.5, -0.6)],
                      "widths": [2.6, 1.8, 1.2, 1.07, 1.06], "hoof": (11.6, 0.0, 0)},
        "hind_far": {"joints": [(14.9, -7.4), (14.8, -5.2), (14.0, -3.2), (14.3, -1.3), (14.4, -0.6)],
                     "widths": [2.3, 1.5, 1.2, 1.07, 1.06], "hoof": (14.5, 0.0, 0)},
    },
    tail=[(11.65, -10.6), (11.4, -11.5), (11.0, -12.35), (10.5, -12.6), (10.2, -12.15), (10.25, -11.25), (10.45, -10.5)],
    beard=(26.4, -8.3),
    ear=None,
    shoulder_line=curve([(19.5, -12.6), (19.2, -10.0), (19.6, -7.7), (20.6, -6.0), (21.0, -5.0)], n=12),
    thigh_line=curve([(17.6, -12.0), (17.9, -9.0), (17.6, -6.9), (17.0, -5.2)], n=12),   # (under the jumper)
)

GROUND = 30.5
HORIZON = 24.6               # the meadow's far edge (placed design units): behind the flock, above their bellies
PLACE = dict(k=1.0, off=(-2.0, GROUND), mirror_x=17.5)          # facing left, toward the head of the queue

# ---- the jumper, drawn in the goat's own facing-right frame (ground at y = 0) ----
# the hood's edge round his face, in head-frame units (s along the head, h up): just behind the eye
HOOD_EDGE = [(1.75, 2.6), (1.6, 1.3), (1.3, 0.45), (1.25, -0.4), (1.55, -1.05), (2.3, -1.35), (2.7, -2.6)]
WAIST = [(14.6, -12.4), (14.9, -10.0), (15.3, -7.6), (15.7, -4.6)]   # the back edge of the waistband (top -> belly)
WAIST_W = 1.3                # width of the ribbed waistband
CUFFS = {"fore_near": (-5.05, -4.15), "fore_far": (-5.55, -4.75)}   # the sleeves' ribbed cuffs (heights)
# wool tufts round the jumper's edge (centre x, y, r) - the fluffy outline - and inside it (painted back to front)
EDGE_TUFTS = [(24.5, -15.25, 0.85), (23.3, -14.45, 0.9), (22.0, -13.45, 0.95), (20.6, -12.4, 0.95), (19.2, -11.65, 0.95),
              (17.4, -11.45, 1.0), (24.0, -11.5, 0.8), (23.5, -10.1, 0.85), (22.8, -8.7, 0.85)]
TUFTS = [
    [(23.5, -14.3, 1.1), (22.0, -13.05, 1.3), (20.3, -11.85, 1.45), (18.1, -10.5, 1.6)],
    [(23.35, -11.5, 1.15), (22.3, -9.75, 1.45), (20.4, -8.4, 1.6), (18.0, -7.85, 1.75)],
    [(22.3, -7.3, 1.25), (20.3, -6.25, 1.3), (17.6, -5.9, 1.35)],
]


# the sheep ahead of him in the queue: (x of the front hooves, ground y, scale), facing left (placed frame)
SHEEP = [(7.4, 28.8, 1.05)]


def snap_ends(lines, target, maxd=0.35):
    """Join each loose end of each line to the nearest point of `target` (lines) when it is within maxd: a short
    straight extension, so a lead that stops just short of another ends on it."""
    from shapely.ops import nearest_points
    out = []
    for g in lines:
        for l in (getattr(g, "geoms", [g]) if not g.is_empty else []):
            if l.geom_type != "LineString" or l.length < 1e-6:
                continue
            c = [tuple(p) for p in l.coords]
            for end in (0, -1):
                e = Point(c[end])
                d = e.distance(target)
                if 1e-6 < d < maxd:
                    q = nearest_points(e, target)[1]
                    if end == 0:
                        c = [(q.x, q.y)] + c
                    else:
                        c = c + [(q.x, q.y)]
            out.append(LineString(c))
    return out


def sheep(x0, ground, k):
    """A sheep facing left: a fleece of round tufts, a cap of wool on its poll, a white face with a round dark eye and
    an ear drooping from under the cap, short thin dark legs. Local units (k = 1): x from the front hooves toward the
    tail, y up from the ground (negative). Returns a dict (placed design units)."""
    P = lambda pts: [(x0 + k * x, ground + k * y) for x, y in pts]
    pt = lambda x, y: (x0 + k * x, ground + k * y)
    rows = [[(0.4, -4.85, 0.78)],                                                    # the cap of wool on its poll
            [(1.75, -4.4, 1.05), (3.5, -4.6, 1.15), (5.15, -4.3, 1.05)],
            [(1.25, -3.0, 1.05), (2.95, -2.85, 1.15), (4.7, -2.9, 1.15)]]
    tufts = [Point(*pt(x, y)).buffer(r * k, 48) for row in rows for x, y, r in row]
    fleece = unary_union(tufts).buffer(0.06).buffer(-0.06)
    head = smooth(P([(0.5, -5.0), (-0.3, -5.15), (-1.1, -4.75), (-1.75, -4.15), (-1.95, -3.7), (-1.8, -3.35),
                     (-1.35, -3.15), (-0.55, -3.15), (0.3, -3.5), (0.75, -4.2)]), n=10)
    face = head.difference(fleece)                         # the wool cap and the fleece are over the back of its head
    a = np.radians(28.0)                                   # the ear droops back and down from under the cap
    v = np.array([np.cos(a), np.sin(a)]); w = np.array([-v[1], v[0]])
    R = np.array([0.15, -4.35])
    ear = smooth(P([tuple(R + w * 0.3), tuple(R + v * 0.5 + w * 0.36), tuple(R + v * 1.15 + w * 0.22), tuple(R + v * 1.45),
                    tuple(R + v * 1.1 - w * 0.25), tuple(R + v * 0.45 - w * 0.32), tuple(R - w * 0.3)]), n=8)
    ear = ear.difference(face)
    legs = [Polygon(P([(x - 0.3, -2.1), (x + 0.3, -2.1), (x + 0.27, dy), (x - 0.27, dy)]))
            for x, dy in ((0.15, -0.25), (1.7, 0.0), (3.55, -0.25), (5.05, 0.0))]          # far, near, far, near
    tail = Point(*pt(6.15, -3.75)).buffer(0.58 * k, 32)
    sil = unary_union([fleece, face, ear, tail] + legs).buffer(0.04).buffer(-0.04)
    wool = fleece.difference(ear)
    leads = []
    for i, t in enumerate(tufts):
        later = unary_union(tufts[i + 1:]) if i + 1 < len(tufts) else None
        arc = t.exterior if later is None else t.exterior.difference(later.buffer(-1e-3))
        leads.append(arc.intersection(wool.buffer(-0.05)))
    leads += [face.boundary, ear.boundary, tail.exterior.intersection(fleece.buffer(0.3)).difference(sil.boundary.buffer(0.04))]
    leads += [fleece.exterior.intersection(l.buffer(0.03)) for l in legs]           # the wool's edge over the legs
    leads += [l.exterior.difference(fleece.buffer(-0.02)) for l in legs]
    leads = snap_ends(leads, unary_union([fleece.boundary, face.boundary, ear.boundary, tail.exterior]))
    eye = pt(-0.7, -4.45)
    details = [LineString(P([(-1.72, -3.95), (-1.6, -3.85), (-1.62, -3.7)])),          # nostril
               LineString(P([(-1.85, -3.42), (-1.6, -3.4), (-1.4, -3.48)]))]           # mouth
    return dict(sil=sil, fleece=wool, head=face, ear=ear, legs=unary_union(legs), far_legs=unary_union([legs[0], legs[2]]),
                tail=tail, leads=leads, eye=eye, k=k, details=details)


# the great hand (mm on the medallion): its wrist, the way its finger points (deg, 0 = right, + = down), its size
HAND_AT = (25.0, 14.3)
HAND_DIR = 38.0
HAND_K = 1.0
# the goats on the other side, far off on the horizon at the right: (x of the front hooves mm, scale)
FAR_GOATS = [(28.55, 0.26)]
GLORY_R = (9.6, 12.3)        # the rings of glory round the hole (mm from its centre), inside the field's own ring
GLORY_N = (16, 20, 24)       # pieces per ring (inner ring, middle ring, outer field)
HOLE_C = (17.5, 8.6)          # the hole's centre (mm), from config/medallion.json


def hand_shapes(at, ang, k=1.0):
    """The hand of God pointing, seen from the back: a right hand, palm down, its index finger out straight and the
    other fingers folded under; a jewelled cuff and the sleeve behind it reaching back into the glory of the hole.
    Local units: x along the finger, y across (+ = down). Returns (sleeve, cuff, hand, finger lines) in mm."""
    a = np.radians(ang)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    at = np.asarray(at, float)
    T = lambda pts: [tuple(at + k * (R @ np.array(p))) for p in pts]
    back = smooth(T([(0.0, -1.2), (1.4, -1.35), (2.7, -1.3), (3.4, -1.15), (3.6, -0.3), (3.4, 0.75), (2.4, 1.3),
                     (1.0, 1.35), (0.0, 1.25)]), n=10)
    index = smooth(T([(2.9, -1.25), (4.6, -1.3), (6.3, -1.15), (7.0, -0.8), (6.95, -0.35), (6.3, -0.15), (4.6, -0.2),
                      (2.9, -0.2)]), n=8)
    folded = smooth(T([(2.9, -0.25), (4.0, -0.25), (4.55, 0.15), (4.6, 0.85), (4.15, 1.35), (3.2, 1.45), (2.6, 1.2)]), n=8)
    hand = unary_union([back, index, folded]).buffer(0.05).buffer(-0.05)
    lines = [LineString(T([(3.3, -0.22), (4.5, -0.2), (5.2, -0.18)])),          # the index finger over the folded ones
             LineString(T([(3.5, 0.3), (4.2, 0.32), (4.6, 0.36)])),              # between the folded fingers
             LineString(T([(3.4, 0.85), (4.1, 0.9), (4.5, 0.92)])),
             LineString(T([(2.5, -0.6), (2.95, -0.25), (3.0, 0.4), (2.75, 1.0)]))]   # the knuckles
    cuff = Polygon(T([(-1.55, -1.85), (0.15, -1.65), (0.15, 1.7), (-1.55, 1.9)]))
    # the sleeve: from the cuff back into the hole's glory, its sides running straight at the hole's centre, so they
    # meet the collar square (no wedges of glass where they meet it)
    c0, c1 = np.array(T([(-1.4, -1.95)])[0]), np.array(T([(-1.4, 2.0)])[0])
    hc = np.array(HOLE_C)
    sleeve = Polygon([tuple(c0), tuple(hc + (c0 - hc) * 0.2), tuple(hc + (c1 - hc) * 0.2), tuple(c1)]).buffer(0)
    sides = [np.degrees(np.arctan2(*(p - hc)[::-1])) % 360 for p in (c0, c1)]
    return sleeve, cuff, hand, lines, sides


def mini_goat(x, ground, k):
    """A little goat far off (mm): the same goat, tiny, standing facing left, as one dark silhouette."""
    P = dict(POSE)
    P["legs"] = {n: dict(v) for n, v in POSE["legs"].items()}
    g = goat(P)
    sil = unary_union(g["parts"]).buffer(0.25).buffer(-0.25)
    # mirror (face left) and place: his front hooves (x ~ 21, design) land on x, his soles on the ground
    return affinity.affine_transform(sil, [-k, 0, 0, k, x + 21.2 * k, ground])


def build(style):
    G0 = goat(POSE)
    H = G0["H"]
    body = G0["body"]
    big = 40

    # ---- the jumper (facing-right frame): a hood over his head, the neck, chest and the front half of him, and
    # sleeves down his forelegs; it ends in a ribbed waistband, and behind that he is his own shaggy self ----
    edge = LineString(catmull(H.pts(HOOD_EDGE), n=12))
    ec = list(edge.coords)
    face_zone = Polygon(ec + [(ec[-1][0] + big, ec[-1][1]), (ec[-1][0] + big, ec[0][1] - big), (ec[0][0], ec[0][1] - big)]).buffer(0)
    wl = list(LineString(catmull(WAIST, n=10)).coords)
    front_zone = Polygon([(wl[0][0], -big)] + wl + [(wl[-1][0], big), (big, big), (big, -big)]).buffer(0)
    face = body.intersection(face_zone)
    knit = body.intersection(front_zone).difference(face_zone)
    edge_tufts = [Point(x, y).buffer(r, 48) for x, y, r in EDGE_TUFTS]
    fluffy = unary_union([knit.buffer(0.25)] + edge_tufts).intersection(front_zone).difference(face_zone)
    fluffy = fluffy.buffer(0.1).buffer(-0.1)
    sleeves = []
    for name in ("fore_near", "fore_far"):
        leg = G0["legs"][name]
        top = Polygon([(-big, -big), (big, -big), (big, CUFFS[name][1]), (-big, CUFFS[name][1])])
        sleeves.append(leg.intersection(top).buffer(0.3).intersection(top))
    sleeves[1] = sleeves[1].difference(sleeves[0].buffer(0.02))          # the far sleeve is behind the near one
    jumper = unary_union([fluffy] + sleeves).buffer(0.05).buffer(-0.05)
    jumper = max(getattr(jumper, "geoms", [jumper]), key=lambda g: g.area)
    # its ribbed trims: the waistband round his middle and the cuffs of the sleeves
    band_zone = front_zone.difference(affinity.translate(front_zone, WAIST_W, 0))
    waistband = jumper.intersection(band_zone).difference(unary_union(sleeves).buffer(0.01))
    cuffs = [s_.intersection(Polygon([(-big, CUFFS[n][0]), (big, CUFFS[n][0]), (big, CUFFS[n][1]), (-big, CUFFS[n][1])]))
             for s_, n in zip(sleeves, ("fore_near", "fore_far"))]

    # what shows of the goat: his face, horn, beard, his shaggy back half with its tail, his legs below the jumper
    horn = G0["horn_near"]
    beard = G0["beard"].difference(jumper)
    tail = G0["tail"]
    rear = body.difference(front_zone).difference(jumper)
    legs = {k: g.difference(jumper) for k, g in G0["legs"].items()}
    face = face.difference(jumper)

    parts0 = [jumper, face, horn, beard, tail, rear] + list(legs.values())
    sil0 = unary_union(parts0).buffer(0.02).buffer(-0.02)

    # leads (facing-right frame)
    leads0 = []
    tufts = [Point(x, y).buffer(r, 64) for row in TUFTS for x, y, r in row]
    body_knit = jumper.difference(unary_union([waistband] + cuffs).buffer(0.01))
    for i, t in enumerate(tufts):
        later = unary_union(tufts[i + 1:]) if i + 1 < len(tufts) else None
        arc = t.exterior if later is None else t.exterior.difference(later.buffer(-1e-3))
        leads0.append(arc.intersection(body_knit.buffer(-0.05)))
    leads0 += [jumper.boundary, waistband.boundary] + [c.boundary for c in cuffs]
    leads0 += [horn.boundary, tail.boundary, beard.boundary, face.boundary]
    for k, hoof in G0["hooves"].items():
        leads0.append(hoof.exterior.intersection(G0["legs"][k].buffer(-0.01)))
    # the goat's own leads (horn ridges; the thigh, the tops of the hind legs) where he shows
    bare = unary_union([horn, rear] + list(legs.values()))
    for l in G0["leads"]:
        leads0.append(l.intersection(bare.buffer(0.02)).difference(jumper.buffer(-0.02)))
    leads0 = [l.difference(sil0.boundary.buffer(0.03)) for l in leads0]

    # ---- place everything (mirrored to face left) ----
    G = place(G0, **PLACE)
    f = G["f"]
    J = dict(jumper=f(jumper), face=f(face), horn=f(horn), beard=f(beard), tail=f(tail), waist=f(waistband), rear=f(rear),
             cuffs=[f(c) for c in cuffs], legs={k: f(g) for k, g in legs.items()},
             hooves={k: f(g) for k, g in G0["hooves"].items()})
    goat_sil = unary_union([J["jumper"], J["face"], J["horn"], J["beard"], J["tail"], J["rear"]] + list(J["legs"].values()))
    flock = [sheep(*sp) for sp in SHEEP]
    parts = [J["jumper"], J["face"], J["horn"], J["beard"], J["tail"], J["rear"]] + list(J["legs"].values())
    leads = [f(l) for l in leads0]
    cover = goat_sil
    for sh in flock:                                        # each sheep is behind Gregory (and the ones before it)
        vis = sh["sil"].difference(cover)
        parts.append(vis)
        leads += snap_ends([l.difference(cover.buffer(0.02)) for l in sh["leads"]], cover.boundary, maxd=0.2)
        leads.append(cover.boundary.intersection(sh["sil"].buffer(0.02)))      # the one in front, against it
        leads += [g.difference(cover.buffer(0.02)) for g in lead_fill(sh["legs"].buffer(-0.02))]   # thin dark legs
        cover = unary_union([cover, sh["sil"]])
    sil = unary_union(parts).buffer(0.02, 16).buffer(-0.02, 16)
    leads += seal_slivers(sil, leads)

    rib_zone = unary_union([J["waist"]] + J["cuffs"])
    hooves = unary_union(list(J["hooves"].values()))

    def role_of(pt, pane):
        if not goat_sil.buffer(-0.02).contains(pt):
            for sh in flock:
                if sh["sil"].buffer(0.02).contains(pt):
                    if sh["head"].buffer(0.02).contains(pt):
                        return "s_face"
                    if sh["ear"].buffer(0.02).contains(pt):
                        return "s_ear"
                    if sh["legs"].buffer(0.02).contains(pt) and not sh["fleece"].buffer(-0.05).contains(pt):
                        return "s_leg_far" if sh["far_legs"].buffer(0.02).contains(pt) else "s_leg"
                    return "knit"
        if J["horn"].buffer(0.02).contains(pt):
            return "g_horn"
        if J["beard"].buffer(0.02).contains(pt):
            return "g_beard"
        if J["tail"].buffer(0.02).contains(pt) and not J["jumper"].buffer(-0.05).contains(pt):
            return "g_tail"
        if J["face"].buffer(0.02).contains(pt):
            return "g_head"
        if J["waist"].buffer(0.02).contains(pt):
            return "rib_across"
        if rib_zone.buffer(0.02).contains(pt):
            return "rib"
        if J["jumper"].buffer(0.02).contains(pt):
            return "knit"
        if hooves.buffer(0.02).contains(pt):
            return "g_hoof"
        return G["role"](pt)

    tex = goat_textures(G, facing=-1)

    def curl(c, r, turns=1.45, start=0.0, sense=1):
        th = np.linspace(0, 2 * np.pi * turns, int(40 * turns))
        rr = r * (0.18 + 0.82 * th / th[-1])
        return LineString(np.c_[c[0] + rr * np.cos(start + sense * th), c[1] + rr * np.sin(start + sense * th)])

    def knit_tex(pane, ctx):
        """Fluffy wool: one big curl at the heart of each tuft."""
        from shapely.ops import polylabel
        reg = pane.buffer(-0.15)
        if reg.is_empty:
            return []
        bigp = max([g for g in getattr(reg, "geoms", [reg])], key=lambda g: g.area)
        pole = polylabel(bigp, 0.01)
        r = min(pole.distance(bigp.exterior) * 0.8, 0.75)
        if r < 0.25:
            return []
        return [curl(np.array(pole.coords[0]), r, start=np.radians(-80), sense=-1).intersection(reg)]

    def rib_tex(pane, ctx):
        """Knitted rib: close lines across the band."""
        return hatch(pane.buffer(-0.08), 0.3, 90)

    def s_face(pane, ctx):
        """The sheep's white face: clear glass."""
        return []

    def rib_across(pane, ctx):
        """The waistband's rib runs across the band (it stands upright round his middle), tilted with it."""
        return hatch(pane.buffer(-0.08), 0.3, 7)

    tex.update({"knit": knit_tex, "rib": rib_tex, "rib_across": rib_across, "s_face": s_face,
                "s_ear": lambda pane, ctx: hatch(pane.buffer(-0.07), 0.28, 0),
                "s_leg": lambda pane, ctx: solid(pane.buffer(0.02)),
                "s_leg_far": lambda pane, ctx: solid(pane.buffer(0.02))})

    # ---------------- the Last Judgement (mm on the medallion) ----------------
    sleeve_mm, cuff_mm, hand_mm, finger_lines, sleeve_sides = hand_shapes(HAND_AT, HAND_DIR, HAND_K)

    def snap(a_deg):
        """A glory edge too close to the sleeve's sides runs along that side instead (no hairline wedge between)."""
        for sd in sleeve_sides:
            d = (a_deg - sd + 180) % 360 - 180
            if abs(d) < 6.0:
                return sd
        return a_deg

    def scenery(ctx, fr):
        hc = np.asarray(fr["hole_c"])
        regs = []
        # the glory of heaven round the hole: concentric rings of glass, cut into pieces like a rose window
        radii = [0.0, GLORY_R[0], GLORY_R[1], 60.0]
        for j in range(3):
            n = GLORY_N[j]
            ph = 0.5 * (j % 2)
            for i in range(n):
                a0 = np.radians(snap(np.degrees(2 * np.pi * (i + ph) / n - np.pi / 2) % 360))
                a1 = np.radians(snap(np.degrees(2 * np.pi * (i + 1 + ph) / n - np.pi / 2) % 360))
                if (a1 - a0) % (2 * np.pi) > np.pi:
                    a1 = a0
                a1 = a0 + (a1 - a0) % (2 * np.pi)
                wedge = Polygon([tuple(hc)] + [tuple(hc + 80 * np.array([np.cos(t), np.sin(t)]))
                                               for t in np.linspace(a0, a1, 8)])
                ring = Point(*hc).buffer(radii[j + 1], 128).difference(Point(*hc).buffer(radii[j], 128))
                role = ["glory_gold", "glory_ray", "glory_blue"][j] if i % 2 == 0 else \
                       ["glory_ray", "glory_blue", "glory_ray"][j]
                regs.append({"poly": wedge.intersection(ring), "role": role})
        # the meadow, level, below a horizon behind the flock
        y_h = ctx.Tp([(0.0, HORIZON)])[0][1]
        regs.append({"poly": Polygon([(-5, y_h), (40, y_h), (40, 60), (-5, 60)]), "role": "meadow"})
        # the goats waiting on the other side: little dark figures on the far horizon, looking back at him
        for gx, gk in FAR_GOATS:
            regs.append({"poly": mini_goat(gx, y_h + 0.1, gk), "role": "far_goat", "lead_mm": 0.3})
        # the great hand, reaching out of the glory
        regs.append({"poly": sleeve_mm, "role": "sleeve", "lead_mm": 0.45})
        regs.append({"poly": cuff_mm, "role": "cuff", "lead_mm": 0.45})
        regs.append({"poly": hand_mm, "role": "hand", "lead_mm": 0.45})
        return tidy(regs, fr["avail"], hard=("sleeve", "cuff", "hand", "far_goat"))

    def streaks(pane, center, count=170, inset=0.12):
        reg = pane.buffer(-inset)
        c = np.asarray(center)
        return [LineString([c, c + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, count, endpoint=False)]

    def dots(pane, pitch=0.6, r=0.08, inset=0.18):
        reg = pane.buffer(-inset)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0, y1, pitch * 0.866)):
            for x in np.arange(x0 + (pitch / 2 if j % 2 else 0), x1, pitch):
                if reg.contains(Point(x, y)):
                    out.append(Point(x, y).buffer(r, 8).exterior)
        return out

    def meadow(pane, ctx):
        """The pasture: little three-blade tufts of grass, scattered."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(11)
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.9, y1 + 1, 0.95)):
            for xx in np.arange(x0 + (0.8 if j % 2 else 0), x1, 1.6):
                b = np.array([xx, yy]) + rng.uniform(-0.2, 0.2, 2)
                for dx, h, lean in ((-0.25, 0.45, -0.12), (0, 0.7, 0), (0.25, 0.45, 0.12)):
                    out.append(LineString([b + (dx + lean * t * t, -h * t) for t in np.linspace(0, 1, 5)]).intersection(reg))
        return out

    def hand_tex(pane, ctx):
        return [l.intersection(pane.buffer(-0.12)) for l in finger_lines]

    def cuff_tex(pane, ctx):
        """A jewelled cuff: a row of pearls."""
        c = cuff_mm.centroid
        a = np.radians(HAND_DIR + 90)
        d = np.array([np.cos(a), np.sin(a)])
        out = []
        for t in np.linspace(-1.2, 1.2, 4):
            p = Point(c.x + d[0] * t * HAND_K, c.y + d[1] * t * HAND_K)
            if pane.buffer(-0.15).contains(p.buffer(0.2)):
                out.append(p.buffer(0.2, 12).exterior)
        return out

    tex.update({
        "glory_gold": lambda pane, ctx: dots(pane),
        "glory_ray": lambda pane, ctx: streaks(pane, ctx.hole_c),
        "glory_blue": lambda pane, ctx: hatch(pane.buffer(-0.1), 0.45, 0),
        "meadow": meadow,
        "sleeve": lambda pane, ctx: hatch(pane.buffer(-0.08), 0.34, 90),
        "cuff": cuff_tex,
        "hand": hand_tex,
        "far_goat": lambda pane, ctx: solid(pane.buffer(0.02)),
    })

    details = G["details"] + goat_eye(G["eye_c"], EYE_R, look=-0.55, facing=-1)
    for sh in flock:                                        # the sheep's round, mild eyes, nostril and mouth
        details += solid(Point(*sh["eye"]).buffer(0.24 * sh["k"], 16), step=0.04) + sh["details"]

    return lighten(Subject(
        name="gregory-goat-judgement",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=G["eyes"],
        halo=(G["Hp"](0.7, 1.2), 3.0),
        textures=tex,
        scenery=scenery,
        sky_rays=0,
    ))
