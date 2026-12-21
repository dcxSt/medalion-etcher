"""Hopkins the Frog - on Pharaoh's throne (Exodus 8:3).

"And the river shall bring forth frogs abundantly, which shall go up and come into thine house,
and into thy bedchamber, and upon thy bed..." Hopkins was one of the frogs of the second plague
and the only one to reach the throne room, where he sat on Pharaoh's own seat for a whole
afternoon wearing the double crown before anyone could bring themselves to pick him up.

Pharaoh's throne room. Hopkins sits on the golden throne in profile, facing left, very upright,
chin up, eyes half shut, haloed, wearing Pharaoh's striped nemes (the royal headcloth, blue and
gold bands, its lappet falling behind his mouth). The brief offered a nemes or the double crown:
the double crown was tried first, but its tall white cone either hit the hole's collar or floated
off the back of his head and read as a bottle; the striped nemes reads as "Pharaoh" at once and
stays on his head. The throne is Egyptian, not Solomon's: a long low gilded seat on lion legs with
paws on drums, a lion's head in profile (a ruff of mane round a clear face) at its front corner, a
slanted back. Two more frogs of the plague sit on stone steps rising to the left, one per step,
big-eyed, looking up at him. Two lotus columns with open bell capitals frame the hall; the hole
is the sun and its rays fill the hall. Gold everywhere (dots), a dark shadow under the throne.

The frog is shared with the reverse (_hopkins_frog_common.py). Design units are mm on the
medallion; the builder lands at a scale of about 1 and all scenery goes through ctx.T.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hopkins_frog_common import (clean, fit_spots, frog, frog_role, frog_textures, hatch, limb, place,  # noqa: E402
                                  small_frog, smooth, tidy_leads)

from medallion_lib import Subject, catmull, flat, tex_dots  # noqa: E402

FS, FX, SEAT = 1.02, 29.65, 27.0         # Hopkins: scale, mirror x (his rump), seat height (mm)
FLOOR = 30.7                             # the floor of the hall (level)
SEAT_X = (15.8, 26.0)                    # the seat slab, front to back
STEPS = [(11.2, 28.0), (7.5, 25.2)]      # steps rising to the left: (x where the tread ends, tread y)
SMALL = [(7.45, 0.29), (4.75, 0.25)]     # the other frogs: rump x, scale (one on each step)
LION = (14.75, 25.85)                    # the lion's head on the front of the seat (centre of its mane)
COLS = [7.6, 27.6]                       # the two lotus columns (centre x)
COL_W, CAP_Y = 2.2, 10.2                 # shaft width; top of the capital (the abacus sits on it)

# the nemes, in the frog's own (unposed) frame, facing right: over the skull behind the eye, flaring
# out behind the head, its lappet hanging down over the chest
NEMES_TOP = [(9.2, -9.55), (8.1, -9.5), (6.8, -9.1), (5.8, -8.4), (5.25, -7.5), (5.15, -6.75)]
NEMES_BOT = [(5.15, -6.75), (6.2, -6.4), (7.3, -5.95), "MOUTH", (8.75, -6.3),
             (8.85, -7.3), (8.95, -8.4), (9.2, -9.55)]
NEMES_PITCH, NEMES_N = 0.84, 5             # stripe width, number of stripes up to the crown of the head


def lion_head(c, s=1.0):
    """An Egyptian furniture lion's head in profile, facing left; c = the centre of its mane.
    A round scalloped mane split into locks like a sunburst, a blunt face jutting out in front."""
    c = np.asarray(c, float)

    def P(pts):
        return [tuple(c + s * np.array(p)) for p in pts]
    th = np.linspace(0, 2 * np.pi, 241)[:-1]
    rr = 2.1 * (0.88 + 0.12 * np.abs(np.cos(4.5 * th)))
    mane = Polygon(np.c_[c[0] + s * rr * np.cos(th), c[1] + s * rr * np.sin(th)]).buffer(0)
    face = smooth(P([(0.45, -1.0), (0.6, -0.15), (0.4, 0.7), (-0.35, 0.95), (-1.2, 0.85), (-1.75, 0.5),
                     (-1.95, 0.0), (-1.85, -0.45), (-1.3, -0.8), (-0.5, -1.05)]), n=8)
    locks = [LineString(P([(0.3 * np.cos(a), 0.3 * np.sin(a)), (2.6 * np.cos(a), 2.6 * np.sin(a))]))
             for a in np.radians([-75, -15, 45])]
    eye = (tuple(c + s * np.array((-0.85, -0.38))), 0.2 * s)
    nose = (tuple(c + s * np.array((-1.78, -0.22))), 0.2 * s)
    mouth = LineString(P([(-1.78, -0.05), (-1.62, 0.3), (-1.25, 0.42)]))
    return mane, face, eye, nose, mouth, locks


def lion_leg(x, top, bottom, w=1.4):
    """An Egyptian lion leg: thick at the top, a slim ankle, a paw (toes forward = left) on a drum."""
    h = bottom - top
    leg = limb([(x + 0.1, top - 0.1), (x + 0.15, top + h * 0.4), (x, bottom - 0.75)], [w, w * 0.72, w * 0.6])
    paw = smooth([(x + 0.42, bottom - 0.45), (x + 0.3, bottom - 0.95), (x - 0.35, bottom - 1.02),
                  (x - 0.95, bottom - 0.8), (x - 1.2, bottom - 0.52), (x - 1.05, bottom - 0.42),
                  (x + 0.42, bottom - 0.4)], n=8)
    drum = box(x - 0.95, bottom - 0.44, x + 0.55, bottom)
    return clean(unary_union([leg, paw, drum]).buffer(0.08).buffer(-0.08)), drum


def build(style):
    # ---------------------------------------------------------------- Hopkins (facing left) and his nemes
    R = frog("throne")
    L = R["L"]

    def wh(y):                               # how much a point of the nemes turns with the head
        return float(np.clip((-y - 3.5) / 5.0, 0.25, 1.0))

    top = catmull(NEMES_TOP, n=8)
    mc = R["mouth"].coords[-1]                       # the corner of his mouth (posed local)
    nem_pts = [tuple(p) for p in top] + NEMES_BOT[1:]
    nemes_l = Polygon([mc if p == "MOUTH" else L([(p[0], p[1], 1, wh(p[1]))])[0] for p in nem_pts]).buffer(0)
    # the stripes run parallel to the lappet's lower edge (from the back corner to the mouth corner)
    b0 = np.array(L([(NEMES_BOT[0][0], NEMES_BOT[0][1], 1, wh(NEMES_BOT[0][1]))])[0])
    b1 = np.array(mc)
    bu = (b1 - b0) / np.linalg.norm(b1 - b0)
    bn = np.array([bu[1], -bu[0]])                               # perpendicular, pointing up the head
    if bn[1] > 0:
        bn = -bn

    def stripe(k):
        o = b0 + bn * NEMES_PITCH * k
        return [tuple(o - bu * 6), tuple(o + bu * 9)]
    stripes_l = [LineString(stripe(k)) for k in range(1, NEMES_N)]

    F = place(R, FS, FX, SEAT, mirror=True)
    Pt, G = F["Pt"], F["G"]
    nemes = clean(G(nemes_l).difference(F["dome"].buffer(0.02)))
    stripes = [G(l) for l in stripes_l]
    hop = clean(unary_union([F["silhouette"], nemes]))
    back_l = Polygon(L([(x, y, 1, 0) for x, y in [(-1, -12), (12, -12), (12, -1), (-1, -1)]])).buffer(0)
    back_vis = F["body"].difference(F["head"]).difference(F["belly"]).difference(unary_union(
        [F["thigh"], F["shin"], F["arm"], F["dome"]]).buffer(0.25)).difference(nemes.buffer(0.25))
    F["back_spots"] = fit_spots(back_vis.buffer(-0.05), n=3, rmax=0.4, rmin=0.22, margin=0.32, gap=0.35)
    # the stripes as regions (for the alternating blue and gold glass)
    bands = []
    for k in range(NEMES_N + 4):
        lo, hi = stripe(k - 1 if k else -3), stripe(k)
        bands.append(G(Polygon(lo + hi[::-1]).buffer(0)))

    # ---------------------------------------------------------------- the throne (profile, facing left)
    sx0, sx1 = SEAT_X
    seat = box(sx0, SEAT, sx1, SEAT + 1.15)
    leg_f, drum_f = lion_leg(sx0 + 1.2, SEAT + 1.1, FLOOR)
    leg_b, drum_b = lion_leg(23.2, SEAT + 1.1, FLOOR)
    # the back: a board leaning back from the rear of the seat
    back = smooth([(25.6, SEAT - 0.6), (26.55, 18.4), (26.95, 17.6), (27.75, 17.5), (28.2, 18.2), (27.0, SEAT - 0.6)], n=6)
    # the lion's head on the front of the seat, under Hopkins's hand
    mane, face, lion_eye, lion_nose, lion_mouth, locks = lion_head(LION, 0.95)
    lion = clean(unary_union([mane, face]))
    throne = clean(unary_union([seat, leg_f, leg_b, back, lion]))
    # the throne as a partition, front to back: lion, seat, legs, back
    seat_p = seat.difference(lion)
    legs_p = unary_union([leg_f, leg_b]).difference(seat).difference(lion)
    back_p = back.difference(seat)

    # ---------------------------------------------------------------- the two other frogs (on the steps, facing right)
    small = [small_frog(s, x0, ty) for (xr, ty), (x0, s) in zip(STEPS, SMALL)]

    parts = [hop, throne] + [f["silhouette"] for f in small]

    # ---------------------------------------------------------------- leads
    in_nemes = nemes.buffer(-0.03)
    leads = [l.difference(in_nemes) for l in F["leads"]]
    # head | body below the nemes: from the lappet's lower corner down to the top of the foreleg
    nb = np.array(L([(7.3, -5.95, 1, wh(-5.95))])[0])
    n0 = tuple(np.array(mc) + 0.45 * (nb - np.array(mc)))         # on the nemes' lower edge, behind the corner
    leads.append(G(LineString([n0] + catmull([n0] + L([(8.7, -4.6, 1, 0.1), (10.9, -3.45, 1, 0), (12.1, -2.85, 1, 0)]),
                                             n=10).tolist()[1:])))
    leads += [nemes.exterior] + [l.intersection(nemes) for l in stripes]
    leads.append(hop.exterior)
    front = hop.buffer(0.05)
    for g in (seat_p, legs_p, back_p, lion):
        leads.append(g.boundary.difference(front))
    leads.append(face.exterior.difference(front))
    leads += [l.intersection(mane).difference(face.buffer(-0.06)).difference(front) for l in locks]
    for f in small:
        leads += f["leads"]
    leads = tidy_leads(leads, unary_union(parts))

    def role_of(pt, pane):
        if nemes.buffer(0.02).contains(pt) and not F["dome"].contains(pt):
            i = next((k for k, b in enumerate(bands) if b.contains(pt)), 0)
            return "nemes_gold" if i % 2 else "nemes_blue"
        if hop.buffer(0.03).contains(pt):
            return frog_role(F, pt)
        for f in small:
            if f["silhouette"].buffer(0.03).contains(pt):
                if f["eye_disc"].buffer(-0.02).contains(pt):
                    return "clear"
                return "small_thigh" if f["thigh"].contains(pt) else "small_frog"
        if face.buffer(0.02).contains(pt):
            return "lion_face"
        if lion.buffer(0.02).contains(pt):
            return "lion_mane"
        if back.buffer(0.02).contains(pt):
            return "throne_back"
        if seat.buffer(0.02).contains(pt):
            return "seat"
        return "lion_leg"

    # ---------------------------------------------------------------- the hall (scenery, mm)
    def column(cx):
        c0, c1 = cx - COL_W / 2, cx + COL_W / 2
        out = [(box(c0, CAP_Y + 3.1, c1, FLOOR), "column", []),
               (box(c0 - 0.05, CAP_Y + 2.1, c1 + 0.05, CAP_Y + 3.1), "bands", [])]
        # an open lotus: a bell flaring out from the neck, its rim scalloped into petals
        y_rim = CAP_Y
        rim = [(cx - 2.6 + 5.2 * t, y_rim - 0.3 * np.abs(np.sin(np.pi * 3 * t))) for t in np.linspace(0, 1, 61)]
        side_l = catmull([(c0, CAP_Y + 2.15), (c0 - 0.8, CAP_Y + 1.2), (cx - 2.6, y_rim)], n=8).tolist()
        side_r = catmull([(cx + 2.6, y_rim), (c1 + 0.8, CAP_Y + 1.2), (c1, CAP_Y + 2.15)], n=8).tolist()
        cap = Polygon(side_l + rim[1:-1] + side_r).buffer(0)
        petals = [LineString([(cx + dx * 0.3, CAP_Y + 2.1), (cx + dx * 1.15, y_rim - 0.8)]) for dx in (-1.75, 1.75)]
        out.append((cap, "capital", petals))
        out.append((box(cx - 1.5, CAP_Y - 1.2, cx + 1.5, CAP_Y - 0.25), "abacus", []))
        return out

    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        regs = []
        for cx in COLS:
            for poly, role, ls in column(cx):
                regs.append({"poly": T(poly), "role": role, "leads": [T(l) for l in ls]})
        # floor, the shadow under the throne, steps
        regs.append({"poly": T(box(-5, FLOOR, 40, 40)), "role": "floor"})
        regs.append({"poly": T(box(SEAT_X[0] + 1.0, SEAT, 40, FLOOR)), "role": "shadow"})
        for xr, ty in STEPS:
            regs.append({"poly": T(box(-5, ty, xr, 40)), "role": "step"})
        return regs

    # ---------------------------------------------------------------- textures (mm)
    def t_masonry(p, ctx):
        """Stone steps: courses of blocks with staggered joints."""
        reg = p.buffer(-0.12)
        x0, y0, x1, y1 = p.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.9, y1, 0.9)):
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
        for j, y in enumerate(np.arange(y0, y1, 0.9)):
            for x in np.arange(x0 + (0.8 if j % 2 else 0.0), x1, 1.6):
                out += flat(LineString([(x, y + 0.12), (x, y + 0.78)]).intersection(reg))
        return out

    def t_mane(p, ctx):
        """The lion's mane: strands radiating from its face."""
        reg = p.buffer(-0.12)
        c = np.array(ctx.T(face).centroid.coords[0])
        return [LineString([c, c + 4 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, 56, endpoint=False)]

    green = lambda p, c: hatch(p.buffer(-0.1), 0.42, 45)                    # noqa: E731
    gold = lambda p, c: tex_dots(p, 0.45, 0.07, inset=0.15)                 # noqa: E731
    textures = dict(frog_textures(F))
    textures.update({
        "nemes_blue": lambda p, c: hatch(p.buffer(-0.1), 0.3, 0), "nemes_gold": gold,
        "small_frog": green, "small_thigh": green,
        "lion_face": lambda p, c: [], "lion_mane": t_mane,
        "throne_back": gold, "seat": gold, "lion_leg": gold,
        "floor": lambda p, c: tex_dots(p, 0.6, 0.07, inset=0.2), "step": t_masonry,
        "shadow": lambda p, c: hatch(p.buffer(-0.1), 0.36, 45) + hatch(p.buffer(-0.1), 0.36, -45),
        "column": lambda p, c: hatch(p.buffer(-0.1), 0.5, 90), "capital": lambda p, c: [],
        "bands": lambda p, c: hatch(p.buffer(-0.1), 0.3, 0), "abacus": gold,
    })

    eyes = [F["nostril"], lion_eye, lion_nose] + [f["eye"] for f in small]
    details = F["toe_lines"] + [lion_mouth] + [d for f in small for d in f["details"]]

    return Subject(
        name="hopkins-frog",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=eyes,
        halo=(Pt((8.3, -8.6)), 4.3),
        scenery=scenery,
        textures=textures,
    )
