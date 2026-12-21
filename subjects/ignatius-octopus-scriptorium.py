"""Ignatius the Octopus - the scriptorium (reverse of ignatius-octopus).

After the sermon at Rimini Ignatius entered a monastery as a scribe. He copied
four gospels at once in his own ink, never needing an inkpot, and produced more
manuscripts than the rest of the scriptorium together. He signed none of them.

Night in the scriptorium. Ignatius sits between two tall two-tier lecterns, haloed,
lids lowered in concentration, each eye minding its own side, a small contented
smile. Four open books lie on the four desks, and four of his arms each curl round
a quill whose nib, dark with his own ink, is halfway along a line of the near page
(the lines are ornament, never letters); the two upper books open on an
illuminated initial, a framed spiral. His other four arms rest on the flagstones.
Behind him an ashlar wall with two round-arched windows onto the night, a candle
burning in each.

It is the same octopus as the front (shared in _ignatius_octopus_common.py), a
little smaller so his arms reach all four desks.

Design units are mm on the medallion, and the placement is pinned at 1:1 by three
contacts: the top of his mantle on the collar and the two lectern feet on the ring
(the ring's lowest stretch is left to the floor scenery). If you change the outline,
check the build stays at k = 1 (scenery() warns if the placement moves).
"""
import os
import sys

import numpy as np
import shapely
from shapely.affinity import scale as sscale
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
from medallion_lib import Subject, catmull, flat  # noqa: E402
import _ignatius_octopus_common as oc  # noqa: E402

MID = 17.5                     # the scene is (nearly) symmetric about this line
S = 0.72                       # his scale on this side
H = (MID, 23.94)               # his head (between the eyes), mm
Y_FLOOR = 26.6                 # where the back wall meets the floor


def mirror(g):
    return sscale(g, -1, 1, origin=(MID, 0))


def mp(p):
    return np.array([2 * MID - p[0], p[1]])


# ---------------- a desk with an open book (left side; the right side mirrors it) ----------------
class Desk:
    """A slanted desk top with an open book lying on it, drawn face-on as in a manuscript painting.
    u runs along the desk from its outer (high) end, v up off it."""

    def __init__(self, center, ang, length, book_h, thick=0.9):
        a = np.radians(ang)
        self.d = np.array([np.cos(a), np.sin(a)])
        self.n = np.array([self.d[1], -self.d[0]])
        c = np.asarray(center, float)
        self.A = c - self.d * length / 2
        self.L, self.h = length, book_h
        P = self.P
        self.board = Polygon([P(0, 0), P(length, 0), P(length, -thick), P(0, -thick)]).buffer(0)
        u0, u1, h = 0.15, length - 1.0, book_h
        um = (u0 + u1) / 2
        self.u0, self.u1, self.um = u0, u1, um
        top = lambda u: h + 0.32 * np.sin(np.pi * (u - u0) / (um - u0)) if u <= um else \
            h + 0.32 * np.sin(np.pi * (u - um) / (u1 - um))
        us_l = np.linspace(u0, um, 12)
        us_r = np.linspace(um, u1, 12)
        # the pages bow up from the gutter; the cover's edge shows as a band under them
        self.page_l = Polygon([P(u0, 0.0), P(um, 0.08)] + [P(u, top(u)) for u in us_l[::-1]]).buffer(0)
        self.page_r = Polygon([P(um, 0.08), P(u1, 0.0)] + [P(u, top(u)) for u in us_r[::-1]]).buffer(0)
        self.cover = Polygon([P(u0 - 0.12, -0.05), P(u1 + 0.12, -0.05), P(u1 + 0.12, 0.35), P(u0 - 0.12, 0.35)]).buffer(0)
        self.gutter = LineString([P(um, -0.3), P(um, h + 0.6)])

    def P(self, u, v):
        return tuple(self.A + self.d * u + self.n * v)


def quill_feather(nib, t, L, f0):
    """The feather of a goose quill, from f0 along the quill to its tip L: long and slender, sweeping out
    on one side, its tip curving over."""
    nrm = np.array([-t[1], t[0]])
    m = L - f0
    pts = [nib + t * (f0 - 0.15), nib + t * (f0 + 0.5) + nrm * 0.42, nib + t * (f0 + 0.55 * m) + nrm * 0.52,
           nib + t * (L - 0.45) + nrm * 0.42, nib + t * L + nrm * 0.62, nib + t * (L - 0.5) - nrm * 0.05,
           nib + t * (f0 + 0.5 * m) - nrm * 0.33, nib + t * (f0 + 0.5) - nrm * 0.33]
    return Polygon(catmull([tuple(p) for p in pts], closed=True, n=6)).buffer(0)


def ink_stroke(a, b, w=0.36, step=0.05):
    """A painted solid stroke from a to b (the quill's shaft and nib, wet with his ink)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (b - a) / np.linalg.norm(b - a)
    nrm = np.array([-t[1], t[0]])
    out = []
    for o in np.arange(-w / 2, w / 2 + 1e-9, step):
        out.append(LineString([a + nrm * o, b + nrm * o * 0.15]))        # narrows to a point at the nib
    return out


UPD = Desk((8.5, 19.0), 15, 6.0, 3.0)
LOD = Desk((9.6, 25.55), 12, 5.6, 2.7)
# one turned post carries both desks (it runs down behind the lower book) on a foot
POST = Polygon([(7.95, 19.4), (9.05, 19.4), (9.05, 27.0), (7.95, 27.0)])
FOOT = Polygon([(6.86, 27.62), (10.05, 27.62), (9.5, 26.0), (7.5, 26.0)])
# (desk, u of the nib on the inner page, v of the nib, quill heading in degrees, quill length, grip distance)
QUILLS = [(UPD, 4.0, 1.0, -80, 5.0, 2.0), (LOD, 3.85, 0.95, -98, 4.35, 1.95)]
WIN_C, WIN_R, WIN_SILL = (7.2, 11.0), 2.0, 12.95         # the left window: arch centre, radius, foot of the opening
CANDLE = box(6.7, 11.15, 7.7, WIN_SILL + 0.05)
FLAME = [(7.2, 9.6), (7.62, 10.5), (7.55, 11.0), (7.2, 11.28), (6.85, 11.0), (6.78, 10.5)]


def build(style):
    items = []                     # (name, polygon, role), back to front
    quills = []                    # (nib, direction, length, grip distance)
    pages = []                     # (page polygon, desk, "outer"/"inner", side, nib or None)
    for side in ("l", "r"):
        M = (lambda g: g) if side == "l" else mirror
        Mp = (lambda p: np.asarray(p, float)) if side == "l" else mp
        items.append((side + "_post", M(POST), "wood"))
        items.append((side + "_foot", M(FOOT), "wood"))
        for desk, qu, qv, qang, qlen, qgrip in QUILLS:
            tag = side + ("up" if desk is UPD else "lo")
            items.append((tag + "_board", M(desk.board), "wood"))
            items.append((tag + "_cover", M(desk.cover), "cover"))
            items.append((tag + "_pageL", M(desk.page_l), "page"))
            items.append((tag + "_pageR", M(desk.page_r), "page"))
            # mirroring keeps page_l the far (outer) page and page_r the near (inner) one on both sides
            pages.append((M(desk.page_l), desk, "outer", side, None))
            pages.append((M(desk.page_r), desk, "inner", side, Mp(desk.P(qu, qv))))
            nib = Mp(desk.P(qu, qv))
            a = np.radians(qang)
            t = np.array([np.cos(a), np.sin(a)])
            if side == "r":
                t = np.array([-t[0], t[1]])
            quills.append((nib, t, qlen, qgrip))
        items.append((side + "_candle", M(CANDLE), "candle"))
        items.append((side + "_flame", M(Polygon(catmull(FLAME, closed=True, n=6)).buffer(0)), "flame"))
    for i, (nib, t, L, gd) in enumerate(quills):
        if i % 2 == 0:                     # the upper quills show their feathers; the lower ones are held at the top
            items.append(("quill%d" % i, quill_feather(nib, t, L, gd + 0.6), "quill"))

    # ---- Ignatius: four arms hold the quills, four curl on the floor ----
    g = [tuple(nib + t * gd) for nib, t, L, gd in quills]     # lu, ll, ru, rl
    ARMS = [
        dict(grip=((16.0, 24.1), g[0], 0.5, -230, 8), w0=2.4, w1=1.25),
        dict(grip=((16.1, 25.0), g[1], 0.5, -230, -4), w0=2.4, w1=1.25),
        dict(grip=((19.0, 24.1), g[2], 0.5, 230, -8), w0=2.4, w1=1.25),
        dict(grip=((18.9, 25.0), g[3], 0.5, 230, 4), w0=2.4, w1=1.25),
        dict(curl=((16.3, 25.6), 152, 3.0, 0, 0.9, 110), w0=2.4, w1=1.25),
        dict(curl=((16.9, 25.9), 114, 3.9, 0, 0.9, 110), w0=2.4, w1=1.25),
        dict(curl=((18.1, 25.9), 74, 3.3, 0, 0.9, 110), w0=2.4, w1=1.25),
        dict(curl=((18.7, 25.6), 34, 3.2, 0, 0.9, 110), w0=2.4, w1=1.25),
    ]
    octo = oc.Octopus(H, S, lean=0, arms=ARMS, gaze=((-0.75, 0.55), (0.75, 0.55)), lid=0.4, lid_sag=0.12)

    osil = octo.silhouette()
    parts = [shapely.set_precision(unary_union([gg for _, gg, _ in items]).union(osil).buffer(0), 0.002)]
    leads = list(octo.leads())
    vis_items = []
    for i, (nm, gg, role) in enumerate(items):
        front = unary_union([h for _, h, _ in items[i + 1:]] + [osil])
        leads.append(gg.exterior.difference(front))
        vis_items.append((nm, gg.difference(front), role))
    for side in ("l", "r"):                                      # the gutters
        M = (lambda gg: gg) if side == "l" else mirror
        for desk in (UPD, LOD):
            covered = unary_union([h for nm, h, _ in items if nm.startswith("quill")] + [osil])
            leads.append(M(desk.gutter).intersection(M(desk.page_l).union(M(desk.page_r)).buffer(0.01)).difference(covered))

    def role_of(pt, pane):
        r = octo.role(pt)
        if r:
            return r
        for nm, v, role in reversed(vis_items):
            if v.buffer(0.03).contains(pt):
                return role
        return "clear"

    details = octo.mouth("smile", at=(0.0, 1.15))
    for nib, t, L, gd in quills:                                       # each quill's shaft and inky nib
        details += [l for st in ink_stroke(nib + t * gd, nib) for l in flat(st.difference(osil.buffer(0.15)))]
    eyes = list(octo.pupils)

    # ---------------- scenery (mm) ----------------
    def window_parts(side):
        """The left window (or its mirror): a round-arched opening onto the night, and its stone sill."""
        cx, cy = WIN_C
        R0 = WIN_R
        open_ = Polygon([(cx - R0, WIN_SILL)] + [(cx + R0 * np.cos(a), cy - R0 * np.sin(a)) for a in np.linspace(np.pi, 0, 48)]
                        + [(cx + R0, WIN_SILL)]).buffer(0)
        sill = box(cx - R0 - 0.35, WIN_SILL, cx + R0 + 0.35, WIN_SILL + 0.95)
        M = (lambda g: g) if side == "l" else mirror
        return M(open_), M(sill)

    def scenery(ctx, fr):
        if abs(ctx.k - 1) > 0.004 or np.hypot(*ctx.off) > 0.12:
            print("WARNING: placement moved: k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        regs = []
        big = 60
        regs.append({"poly": T(box(-big, -big, big, Y_FLOOR)), "role": "wall"})
        regs.append({"poly": T(box(-big, Y_FLOOR, big, big)), "role": "floor"})
        for side in ("l", "r"):
            open_, sill = window_parts(side)
            regs.append({"poly": T(open_), "role": "night"})
            regs.append({"poly": T(sill), "role": "arch_stone"})
        for r in regs:
            r["poly"] = shapely.set_precision(r["poly"].buffer(0), 0.002)
        return regs

    def wall(pane, ctx):
        """Ashlar: courses of squared stones, the joints staggered (painted, not leaded)."""
        reg = pane.buffer(-0.18)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = reg.bounds
        out = []
        pitch, blk = 1.25, 2.3
        k0 = int(np.floor((y0 - 0.3) / pitch))
        for k in range(k0, int(np.ceil(y1 / pitch)) + 1):
            y = k * pitch + 0.3
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
            off = (blk / 2) * (k % 2)
            for x in np.arange(np.floor((x0 - off) / blk) * blk + off, x1 + blk, blk):
                out += flat(LineString([(x, y), (x, y + pitch)]).intersection(reg))
        return [l for l in out if l.length > 0.25]

    def page(pane, ctx):
        """Lines of writing (no letters), parallel to the desk; the page being written stops part-way."""
        reg = pane.buffer(-0.32)
        if reg.is_empty:
            return []
        c = ctx.Tinv(pane.representative_point())
        hit = [pg for pg in pages if pg[0].buffer(0.05).contains(c)]
        if not hit:
            return []
        pg, desk, which, side, nib = hit[0]
        initial = []
        if desk is UPD and which == "outer":
            # the initial opens the page at its top left: by the outer edge on the left lectern, by the
            # gutter on the right one (which is drawn as the left one's mirror image)
            u0 = desk.u0 + 0.35 if side == "l" else desk.um - 0.35 - 1.05
            corner = [desk.P(u0, desk.h - 0.35), desk.P(u0 + 1.05, desk.h - 0.35), desk.P(u0 + 1.05, desk.h - 1.4),
                      desk.P(u0, desk.h - 1.4)]
            sq = Polygon(corner)
            if side == "r":
                sq = mirror(sq)
            sq = ctx.T(sq)
            cc = np.array(sq.centroid.coords[0])
            initial = [LineString(list(sq.exterior.coords))] + [l for l in flat(sq.buffer(-0.07).exterior)]
            th = np.linspace(0, 3.2 * np.pi, 60)
            rr = 0.06 + 0.11 * th / (3.2 * np.pi)
            initial.append(LineString(np.c_[cc[0] + rr * np.cos(th), cc[1] + rr * np.sin(th)]))
            reg = reg.difference(sq.buffer(0.18))
        d = desk.d.copy() if side == "l" else np.array([desk.d[0], -desk.d[1]])    # along the page, rightward
        nrm = np.array([d[1], -d[0]])                                                # up off the page
        p0 = np.array(reg.centroid.coords[0])
        nib_mm = ctx.Tp([nib])[0] if nib is not None else None
        out = []
        for k, o in enumerate(np.arange(-1.6, 1.7, 0.42)):
            a, b = p0 + nrm * o - d * 4, p0 + nrm * o + d * 4
            if nib_mm is not None:
                on = (nib_mm - p0) @ nrm                 # the nib's height on the page
                if o < on - 0.21:
                    continue                             # not written yet
                if o < on + 0.21:                        # the line being written runs left to right, up to the nib
                    along = (nib_mm - p0) @ d
                    a, b = p0 + nrm * o - d * 4, p0 + nrm * o + d * along
            out += flat(LineString([a, b]).intersection(reg))
        return [l for l in out if l.length > 0.3] + initial

    def wood(pane, ctx):
        """Wood: grain lines running along the length of each piece (boards along, posts up)."""
        r = pane.minimum_rotated_rectangle
        c = np.array(r.exterior.coords)[:4]
        e1, e2 = c[1] - c[0], c[2] - c[1]
        ax = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        return oc.hatch(pane, np.degrees(np.arctan2(ax[1], ax[0])), 0.3)

    textures = {
        "octo_mantle": lambda p, c: oc.skin_spots(p, c),
        "octo_shade": lambda p, c: oc.hatch(p, -55, 0.36),
        "octo_arm": lambda p, c: oc.suckers(p, c, octo),
        "octo_eye": lambda p, c: [],
        "octo_lid": lambda p, c: oc.hatch(p, 0, 0.3),
        "octo_face": lambda p, c: [],
        "wood": wood,
        "cover": lambda p, c: oc.hatch(p, 45, 0.3),
        "page": page,
        "quill": lambda p, c: [],                 # plain white feather
        "candle": lambda p, c: [],
        "flame": lambda p, c: [],
        "wall": wall,
        "night": lambda p, c: oc.hatch(p, 45, 0.36) + oc.hatch(p, -45, 0.36),
        "arch_stone": lambda p, c: [],
        "floor": lambda p, c: oc.hatch(p, 45, 0.4),
    }

    return Subject(
        name="ignatius-octopus-scriptorium",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=eyes,
        halo=(octo.P((0.0, -5.6)), 4.9),
        avoid=[],
        scenery=scenery,
        sky_rays=0,
        textures=textures,
    )
