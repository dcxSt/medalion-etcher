"""Theodora the Cat - the Nativity (reverse of theodora-cat).

"Theodora was born in a stable in Bethlehem on the same night as the most famous baby in history, and curled
up beside him in the straw to keep him warm. His mother stroked her forehead in thanks, and every tabby cat
since has carried the letter M there."

The stable at night. The hole is the star of Bethlehem: rays of starlight (fine streaks) stream from it
across a night sky of dark glass with small clear stars. Below, a low plank wall, and in front of it the
manger, a plank trough heaped with hay. In the hay lies the child, shown only as swaddling (a cocoon with a
hood and a band) and his cruciform halo (gold, with the three arms of the cross, a pearl rim and rays of
glory): no face, no figure. Theodora lies curled in the hay right beside him to keep him warm, chin against
his feet, eyes shut, a contented smile, the M plain on her forehead (where Mary stroked it), haloed; her
ringed tail comes out from under her and hangs over the manger's front. The ox (left: square pale muzzle,
lyre of horns, an ear held out) and the ass (right: long head, round pale muzzle, two tall ears) lean in over
them from the edges. Straw covers the stable floor.

Same cat as the front (_theodora_cat_common.py), here curled up: a rounded back with two tapering stripes
from the spine, a stripe arcing round the haunch, the ringed tail.

Design units are mm on the medallion; the builder lands at about 1.09 mm/unit. Two contacts set the fit: the
trough's bottom corner on the ring and the tip of her left ear under the collar; all scenery is drawn in
design units and mapped through ctx.T, so it follows the placement. Notes:
  * Overlaps are handled by hand (vis()): the hay covers her body and the tail's root, the tail lies over
    the trough, the trough over the cat's lower body, her head over the child's feet.
  * The starlight rays are placed (LIGHT) to avoid cutting thin pieces off the two heads; a plank joint that
    would leave a thin plank against the ring is dropped.
  * Scenery goes through tc.tidy and tc.snap (see SKILL.md, GEOS errors); the wall height WALL_Y is nudged
    off a value where the wall's corner and the ring met in a GEOS "non-noded intersection".
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _theodora_cat_common as tc  # noqa: E402
import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject  # noqa: E402

HC = np.array([19.1, 21.45])     # her head (between the eyes)
HS = 0.86                        # her head's scale (the builder's ~1.09 makes it the front's size)
TILT = -8.0                      # her head resting, tipped toward the child

OX_AT = ((6.3, 15.1), 38.0, 1.0)         # the ox's poll, how far his head is bowed toward the child, his size
ASS_AT = ((28.6, 13.5), -30.0, 0.95)     # the ass's poll, his bow, his size (he faces left)
LIGHT = [(-168, 7), (-140, 6), (-40, 6), (-12, 7), (177, 5), (17, 5)]   # starlight rays: (direction, half-width) deg
WALL_Y, FLOOR_Y = 22.47, 26.2            # the top of the stable's plank wall; the straw floor
RIM_Y, RIM_B, TROUGH_B = 24.4, 25.35, 29.0       # the manger: rim plank top / bottom, trough bottom
TROUGH_X = (7.0, 28.0, 8.5, 26.5)                # its top-left, top-right, bottom-left, bottom-right x
STRAW_Y = 23.55                                  # the hay heaped in the manger comes up to about here
HOOD = np.array([10.7, 21.75])                   # the child's swaddled head, in the middle of his halo
CHILD_TILT = 13.0                                # the cocoon slopes down from his head to his feet
NIMBUS_R = 2.55


def band(cl, w, n=10):
    return tc.blade(cl, [w] * len(cl), n=n)


def tongue(cl, w0):
    """A tabby stripe: broad where it leaves the spine, tapering to a round tip down the flank."""
    return tc.blade(cl, [w0, w0 * 0.8, w0 * 0.5], n=10).union(Point(*cl[-1]).buffer(w0 * 0.25, 16)).buffer(0)


def frame(origin, ang_deg, scale=1.0, mirror=False):
    """Local -> design: scale, mirror x if asked, rotate by ang_deg (clockwise on the coin, y down), then move."""
    a = np.radians(ang_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    o = np.asarray(origin, float)

    def f(pts):
        P = np.asarray(pts, float) * ([-scale, scale] if mirror else [scale, scale])
        return [tuple(o + R @ p) for p in P]
    return f


def ox_head(F):
    """The ox in profile (local: facing +x, poll at the origin): a short, deep head with a big square muzzle, a lyre
    of two thick horns sweeping up and forward, an ear held out sideways; the neck runs off behind. Returns region
    polygons (in paint order) and the eye centre."""
    head = tc.smooth(F([(-5.0, -0.3), (-2.4, -0.1), (-0.6, -0.2), (0.4, -0.4), (1.5, -0.25), (2.9, 0.15), (3.9, 0.6),
                        (4.45, 1.1), (4.65, 1.9), (4.55, 2.95), (3.95, 3.6), (2.9, 3.6), (1.8, 3.85), (0.7, 4.25),
                        (-0.8, 4.9), (-5.0, 6.8)]), n=8)
    muzzle = tc.smooth(F([(3.25, 0.25), (5.6, 0.4), (5.6, 4.2), (3.35, 4.0), (3.05, 2.0)]), n=6).intersection(head)
    horn_far = tc.blade(F([(-0.25, 0.6), (-0.55, -0.6), (-0.85, -1.45), (-0.5, -2.05)]), [1.0, 0.9, 0.62, 0.3], n=8)
    horn = tc.blade(F([(0.75, 0.6), (1.05, -0.6), (1.35, -1.5), (1.05, -2.15)]), [1.15, 1.0, 0.7, 0.32], n=8)
    ear = tc.smooth(F([(-0.15, 0.55), (-1.2, 0.2), (-2.55, 0.3), (-1.65, 1.25), (-0.2, 1.7)]), n=8)
    return [(horn_far, "horn_far"), (horn, "horn"), (head, "ox"), (muzzle, "muzzle"), (ear, "ox_ear")], \
        F([(1.75, 1.05)])[0]


def ass_head(F):
    """The ass in profile (local: facing +x after mirroring, poll at the origin): a long head ending in a big round
    pale muzzle, two tall leaf-shaped ears; the neck runs off behind."""
    head = tc.smooth(F([(-5.0, -0.5), (-2.4, -0.25), (-0.5, -0.15), (0.5, -0.3), (1.6, -0.15), (3.4, 0.3), (5.0, 0.8),
                        (5.85, 1.15), (6.35, 1.75), (6.3, 2.55), (5.7, 3.0), (4.7, 2.8), (3.4, 2.85), (2.1, 3.2),
                        (0.9, 3.75), (-0.7, 4.6), (-5.0, 6.6)]), n=8)
    muzzle = tc.smooth(F([(4.7, 0.45), (7.0, 0.6), (7.0, 3.5), (4.85, 3.3), (4.6, 1.8)]), n=6).intersection(head)
    ear_far = tc.smooth(F([(0.6, 0.6), (1.2, -1.3), (1.95, -2.75), (2.45, -2.6), (2.0, -1.2), (1.6, 0.6)]), n=8)
    ear = tc.smooth(F([(-0.6, 0.6), (-0.75, -1.6), (-0.65, -3.25), (-0.1, -3.4), (0.3, -1.6), (0.5, 0.6)]), n=8)
    return [(ear_far, "ass_ear_far"), (ear, "ass_ear"), (head, "ass"), (muzzle, "muzzle")], F([(2.05, 1.0)])[0]


def build(style):
    OX_F, ASS_F = frame(*OX_AT), frame(*ASS_AT, mirror=True)
    head = tc.Head(HC, s=HS, tilt=TILT, eyes="shut")
    x0t, x1t, x0b, x1b = TROUGH_X

    # ---------------- the manger: a plank trough, straw heaped along its rim ----------------
    trough = Polygon([(x0t, RIM_Y), (x1t, RIM_Y), (x1b, TROUGH_B), (x0b, TROUGH_B)])
    rim_line = LineString([(x0t - 1, RIM_B), (x1t + 1, RIM_B)])
    seam = LineString([(x0t - 1, (RIM_B + TROUGH_B) / 2), (x1t + 1, (RIM_B + TROUGH_B) / 2)])
    xs = np.linspace(x0t + 0.25, x1t - 0.25, 80)
    tops = [(x, STRAW_Y + 0.22 * np.sin((x - x0t) * 2.2) + 0.1 * np.sin((x - x0t) * 5.3)
             - 0.75 * max(0.0, 1 - (x - x0t) / 2.6) ** 1.5) for x in xs]       # a tuft heaped at the left end
    straw = Polygon([(x0t + 0.1, RIM_Y + 0.05)] + tops + [(x1t - 0.1, RIM_Y + 0.05)]).buffer(0)

    # ---------------- Theodora, curled up in the manger's straw beside the child ----------------
    body = tc.smooth([(17.0, 19.0), (19.4, 18.2), (22.2, 17.95), (24.9, 18.45), (26.8, 19.8), (27.7, 21.7),
                      (27.8, 23.6), (27.2, 25.2), (20.0, 25.2), (16.5, 24.8), (16.2, 20.9)], n=12)
    thigh_line = tc.curve([(23.4, 16.8), (22.8, 18.5), (22.7, 20.9), (23.2, 23.0), (24.0, 24.8)], n=12)
    thigh = Polygon(list(thigh_line.coords) + [(30, 26), (30, 16)]).buffer(0).intersection(body)
    tail = tc.Tail([(25.1, 22.6), (25.55, 24.2), (25.6, 25.8), (25.1, 27.15), (24.0, 28.0), (22.95, 27.75)],
                   [1.45, 1.45, 1.4, 1.35, 1.3, 1.25], n=6, start=1.9, first_dark=True)
    back_stripes = [tongue([(20.4, 17.2), (20.65, 18.9), (20.7, 20.3)], 1.05),
                    tongue([(25.4, 17.8), (24.9, 19.3), (24.6, 20.7)], 0.95)]
    thigh_stripes = [band([(24.75, 17.25), (24.35, 18.9), (24.3, 20.9), (24.7, 22.7), (25.5, 24.6)], 0.9)]

    # ---------------- the child: swaddling and a halo, no figure: a cocoon with its hood in the halo ------------
    # propped on the hay, head end up at the left, feet down toward Theodora's chin (local frame along the cocoon)
    CF = frame(HOOD, CHILD_TILT)
    bundle = tc.smooth(CF([(-1.0, 0.0), (-0.72, -0.72), (0.0, -1.0), (1.0, -1.02), (2.6, -0.98), (4.6, -0.75),
                           (6.3, -0.4), (6.9, 0.35), (6.4, 1.15), (4.4, 1.3), (2.4, 1.22), (0.6, 1.0),
                           (-0.72, 0.72)]), n=10)
    swaddle = [tc.curve(CF([(1.15, -1.3), (1.35, 0.0), (1.15, 1.4)]), n=6)]                    # the hood's edge
    sw_band = Polygon(CF([(2.75, -1.6), (3.6, -1.6), (4.3, 1.8), (3.45, 1.8)]))             # the swaddling band
    swaddle += [LineString(CF([(2.75, -1.6), (3.45, 1.8)])), LineString(CF([(3.6, -1.6), (4.3, 1.8)]))]
    nimbus = Point(*HOOD).buffer(NIMBUS_R, 64)

    body_seen = body.difference(straw).difference(trough)
    tail_vis = tail.shape.difference(straw).difference(body_seen)   # out from under her, through the hay
    cat = unary_union([body, head.sil, tail.shape]).buffer(0)
    child = unary_union([bundle, nimbus]).buffer(0)
    parts = [cat, child, trough, straw]

    # who is in front of whom: hay > tail > trough > her head > her body > the child
    # (her tail comes out from under her in the hay and hangs down over the manger's front)
    def vis(line, *front):
        f = unary_union(list(front))
        return line.difference(f.buffer(-0.04)) if not f.is_empty else line
    leads = [vis(tail.shape.exterior, straw, body_seen)] + [vis(c.intersection(tail.shape), straw, body_seen)
                                                            for c in tail.cuts]
    leads.append(straw.exterior)
    leads += [vis(trough.exterior, tail_vis, straw), vis(rim_line.intersection(trough), tail_vis),
              vis(seam.intersection(trough), tail_vis)]
    leads += [vis(ln, tail_vis, straw, trough) for ln in head.leads()]
    covering = [straw, trough, head.sil]
    leads += [vis(body.exterior, *covering), vis(thigh_line, *covering)]
    flank = body.difference(thigh).difference(unary_union(covering))
    for b_ in back_stripes:
        leads.append(b_.exterior.intersection(flank))
    for b_ in thigh_stripes:
        leads.append(b_.exterior.intersection(thigh.difference(unary_union(covering))))
    covering += [body]
    leads += [vis(bundle.exterior, *covering), vis(nimbus.exterior, bundle, *covering)]
    leads += [vis(s_.intersection(bundle), *covering) for s_ in swaddle]

    def role_of(pt, pane):
        if straw.buffer(0.02).contains(pt):
            return "straw"
        if tail_vis.buffer(0.02).contains(pt):
            return "c_stripe" if tail.dark(pt) else "c_coat"
        if trough.buffer(0.02).contains(pt):
            return "rim" if pt.y < RIM_B else "wood"
        r = head.role(pt)
        if r:
            return r
        if body.contains(pt):
            if thigh.contains(pt):
                return "c_stripe" if any(b_.contains(pt) for b_ in thigh_stripes) else "c_coat"
            return "c_stripe" if any(b_.contains(pt) for b_ in back_stripes) else "c_coat"
        if bundle.buffer(0.02).contains(pt):
            return "band" if sw_band.contains(pt) else "swaddling"
        return "nimbus"

    # ---------------- the stable at night (design units -> mm through ctx.T) ----------------
    def scenery(ctx, fr):
        big = 60
        hc = np.array(ctx.Tinv(Point(*fr["hole_c"])).coords[0])

        def wedge(lo, hi):
            a_ = np.radians(np.linspace(lo, hi, 16))
            return Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a_])
        # the night sky, with rays of starlight streaming from the star (the hole)
        regs = [{"poly": box(-big, -big, big, big), "role": "night"}]
        regs += [{"poly": wedge(c - w, c + w), "role": "starlight"} for c, w in LIGHT]
        # the stable's low plank wall behind the manger (the night sky open above it)
        edge = ctx.Tinv(fr["field"]).exterior
        joints = [LineString([(x, WALL_Y - 1), (x + 0.15, 40)]) for x in np.arange(1.4, 35, 2.4)]
        regs.append({"poly": box(-big, WALL_Y, big, big), "role": "planks",
                     "leads": [j for j in joints if j.distance(edge) > 1.6]})       # no thin plank against the ring
        # the ox (left) and the ass (right), heads bowed over the two of them
        ox_regs, _ = ox_head(OX_F)
        ass_regs, _ = ass_head(ASS_F)
        regs += [{"poly": g, "role": r} for g, r in ox_regs + ass_regs]
        # straw on the stable floor
        regs.append({"poly": box(-big, FLOOR_Y, big, big), "role": "floor_straw"})
        regs = [{"poly": tc.snap(ctx.T(r["poly"])), "role": r["role"],
                 "leads": [ctx.T(ln) for ln in r.get("leads", [])]} for r in regs]
        return tc.tidy(regs, fr["avail"], min_w=1.3, min_area=1.0,
                       hard=("ox", "ass", "horn", "horn_far", "ass_ear", "ass_ear_far", "ox_ear", "muzzle"))

    # ---------------- painted glass (mm) ----------------
    def night(pane, ctx):
        """Dark glass (cross-hatch) with a few small clear four-pointed stars."""
        reg = pane.buffer(-0.08)
        inner = pane.buffer(-0.55)
        stars, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(x0 * 7 + y0 * 13) % 1000)
        for _ in range(80):
            p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            if not inner.contains(Point(*p)) or any(np.hypot(*(p - q)) < 1.9 for q in stars):
                continue
            stars.append(p)
            if len(stars) >= 3:
                break
        out = []
        for p in stars:
            r = 0.42
            pts = [tuple(p + (r if i % 2 == 0 else r * 0.3) * np.array([np.cos(a), np.sin(a)]))
                   for i, a in enumerate(np.radians(np.arange(-90, 270, 45)))]
            st = Polygon(pts)
            out.append(st.exterior)
            holes.append(st.buffer(0.15, join_style="mitre"))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + tc.hatch(reg, 0.34, 45) + tc.hatch(reg, 0.34, -45)

    def starlight(pane, ctx):
        """The star's light: fine streaks running straight out from the hole."""
        hc = np.asarray(ctx.hole_c)
        reg = pane.buffer(-0.12)
        return [LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.linspace(0, 2 * np.pi, 150, endpoint=False)]

    def straw_tex(pane, ctx):
        rng = np.random.default_rng(4)
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for y in np.arange(y0, y1, 0.42):
            for x in np.arange(x0 - 0.5, x1, 0.7):
                a = np.radians(rng.uniform(-35, 35))
                p = np.array([x + rng.uniform(0, 0.5), y + rng.uniform(0, 0.3)])
                out.append(LineString([p, p + 0.6 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        return out

    def hay(pane, ctx):
        """The hay in the manger: stalks lying every which way."""
        rng = np.random.default_rng(9)
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for x in np.arange(x0, x1, 0.38):
            for y in (y0 + 0.25, y0 + 0.6):
                a = np.radians(rng.uniform(-40, 40) + (0 if rng.uniform() < 0.5 else 180))
                p = np.array([x + rng.uniform(-0.1, 0.1), y + rng.uniform(-0.1, 0.1)])
                out.append(LineString([p, p + 0.55 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        return out

    def nimbus_tex(pane, ctx):
        """The child's halo: gold, with the arms of the cross standing out round his head."""
        c = ctx.Tp([HOOD])[0]
        r1 = NIMBUS_R * ctx.k
        def arm(a):                                                   # a flared arm (cross pattee)
            d = np.array([np.cos(a), np.sin(a)])
            n = np.array([-d[1], d[0]])
            r0, r2 = 0.9, r1 - 0.28
            return Polygon([c + d * r0 + n * 0.2, c + d * r2 + n * 0.62, c + d * r2 - n * 0.62, c + d * r0 - n * 0.2])
        arms = unary_union([arm(a) for a in np.radians([-90, 180, 90])])
        arms = arms.intersection(pane.buffer(-0.1))
        out = tc.solid(arms)
        free = pane.buffer(-0.08).difference(arms.buffer(0.14))
        for a in np.arange(0, 360, 13.0):                               # a rim of pearls, as on her own halo
            q = Point(*(c + (r1 - 0.36) * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])))
            if free.buffer(-0.1).contains(q):
                out.append(LineString(q.buffer(0.085, 10).exterior.coords))
        glory = free.intersection(Point(*c).buffer(r1 - 0.62, 64))
        out += [LineString([c, c + 6 * np.array([np.cos(a), np.sin(a)])]).intersection(glory)
                for a in np.radians(np.arange(0, 360, 9.0))]                # and rays of glory
        return out

    tex = tc.cat_textures([head])
    tex.update({
        "night": night,
        "starlight": starlight,
        "planks": lambda p, c: tc.hatch(p.buffer(-0.08), 0.3, 90),
        "beam_wood": lambda p, c: tc.hatch(p.buffer(-0.1), 0.3, 0),
        "ox": lambda p, c: tc.hatch(p.buffer(-0.1), 0.36, 90),
        "ox_ear": lambda p, c: tc.hatch(p.buffer(-0.1), 0.3, 45) + tc.hatch(p.buffer(-0.1), 0.3, -45),
        "muzzle": lambda p, c: [],
        "horn": lambda p, c: [],
        "horn_far": lambda p, c: ml.tex_dots(p, 0.45, 0.06),
        "ass": lambda p, c: tc.hatch(p.buffer(-0.1), 0.38, 30),
        "ass_ear": lambda p, c: tc.hatch(p.buffer(-0.1), 0.38, 30),
        "ass_ear_far": lambda p, c: tc.hatch(p.buffer(-0.1), 0.3, 30) + tc.hatch(p.buffer(-0.1), 0.3, -60),
        "floor_straw": straw_tex,
        "straw": hay,
        "rim": lambda p, c: tc.hatch(p.buffer(-0.1), 0.3, 0),
        "wood": lambda p, c: tc.hatch(p.buffer(-0.1), 0.34, 90),
        "swaddling": lambda p, c: [],
        "band": lambda p, c: tc.hatch(p.buffer(-0.08), 0.26, 90),
        "nimbus": nimbus_tex,
    })

    return Subject(name="theodora-cat-manger", parts=parts, leads=leads, role_of=role_of,
                   details=[d.difference(unary_union([straw, trough]).buffer(0.15)) for d in head.details()],
                   eyes=[(ox_head(OX_F)[1], 0.24), (ass_head(ASS_F)[1], 0.24)],
                   halo=(tuple(np.array(head.p(0, -1.3))), 4.9),
                   scenery=scenery, sky_rays=0, textures=tex)
