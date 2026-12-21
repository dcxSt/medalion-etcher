"""Ambrose the Mole - the walls of Jericho (Joshua 6:20). Reverse of ambrose-mole.

"So the people shouted when the priests blew with the trumpets ... and the wall fell down flat."

Ambrose claims, on no evidence whatsoever, that the walls fell at the seventh trumpet because he had
been digging under them for the previous six days. The great wall of Jericho, courses of big dressed
stones with merlons on top, stands on the left; its broken end is coming apart block by block, five blocks
flying loose with clear sky between them, and beyond the breach the wall is simply gone. From the right
edge two rams'-horn trumpets (shofars: curled horns, thin at the mouthpiece, flared at the bell, held by
priests out of the picture) blast at it, arcs of sound spreading from their bells. And right in the breach,
at the foot of the wall, Ambrose has popped up out of his molehill - haloed, eyes shut, smirking, long pink
nose in the air - flicking the dust off one huge claw: smug.

Layout: design units are mm on the medallion. The subject is Ambrose, his molehill, the loose blocks and the
two horns; the wall, the sky and the plain are scenery. The molehill sits on the level ground, the upper
horn's bell just clears the collar and the horns' mouthpieces run on behind the ring, so the builder places
the design at about 1:1 (the printed placement). Ambrose is in _ambrose_mole_common.py.

Generator notes (worked around here; the library is unchanged):
  * The horns are subject parts that stop 0.8 mm short of the ring; the same horns are painted again as
    scenery under them, so they run on out of the picture whatever the placement.
  * The bells' open mouths, the arcs of the blast and the dust are painted solid: as leaded pieces they were
    too small and left slivers.
  * The sky is hand-placed wedges (sky_rays=0) with their edges kept off the horns, the head and the blocks.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _ambrose_mole_common import (HandPose, Mole, Pose, blade, catmull, flat, hatch, smooth, snap,  # noqa: E402
                                  solid, tidy)
from medallion_lib import Subject  # noqa: E402

C0 = np.array([17.5, 17.5])
HOLE = np.array([17.5, 8.6])
G_Y = 31.0                            # the level ground (the plain before the walls)

MOLE = dict(at=(17.9, 28.8), angle=58.0, s=1.15)
HEAD_TILT = -12.0                     # he leans up out of the hill, nose in the air
# his hand, on the coin: (wrist, the way the claws point in degrees (y down), near?)
HANDS = [((23.1, 25.4), -6.0, True)]
HAND_S = 0.9
# the dust he flicks off his claws: specks flying off past the claw tips (offset from a tip along the claw, across
# it, radius), painted into the sky
SPECKS = [(0.55, -0.15, 0.13), (1.05, 0.2, 0.1), (1.55, -0.1, 0.08), (0.75, 0.45, 0.09), (1.3, -0.45, 0.07)]

# the molehill: a low mound of loose earth on the level ground
MOUND = [(11.78, G_Y + 0.05), (12.4, 30.1), (13.4, 29.3), (14.8, 28.75), (16.4, 28.45), (17.6, 28.4),
         (18.8, 28.45), (20.3, 28.75), (21.7, 29.3), (22.6, 30.1), (23.22, G_Y + 0.05)]

# the walls: courses of dressed stone (block height, block length)
BH, BL = 1.7, 2.9
WALL_L_TOP = 13.6                     # the standing stretch on the left: its top (below the merlons)

# blocks tumbling out of the breach: (centre, angle in degrees)
TUMBLE = [((11.4, 15.2), 22.0), ((8.6, 17.4), -14.0), ((12.4, 19.0), 38.0), ((9.4, 21.4), 8.0),
          ((15.0, 17.55), -30.0)]
SKY_EDGES = [-62, -20, 12, 75, 105, 150, 190, 228]     # the light from the hole: wedge edges (deg, y down)
# the shofars: (where the mouthpiece leaves the ring, direction (deg, y down) the horn runs in from there, scale)
SHOFARS = [((32.9, 13.0), 176.0, 0.82), ((33.0, 18.0), 174.0, 0.97)]


def allowed_region(style):
    """Where the builder lets subject parts go, built exactly as medallion_lib builds it."""
    F, W = style["frame"], style["leads_mm"]
    col_out = 5.0 + 0.6 + W["border"] / 2 + 0.02 + F["collar_band_mm"]
    r_ring = 35.0 / 2 - 0.95 - W["border"] / 2 - 0.02 - F["ring_band_mm"]
    return Point(*C0).buffer(r_ring, 256).buffer(-(W["ring"] / 2 + F["subject_gap_to_ring_mm"])).difference(
        Point(*HOLE).buffer(col_out, 256).buffer(W["ring"] / 2 + F["subject_gap_to_collar_mm"]))


def block(c, ang, l=BL, h=BH):
    b = box(c[0] - l / 2, c[1] - h / 2, c[0] + l / 2, c[1] + h / 2)
    return affinity.rotate(b, ang, origin=tuple(c))


def shofar(start, ang, s=1.0):
    """A ram's horn trumpet (shofar): a horn that runs in from `start` (off-picture, at the priest's lips),
    thin at the mouthpiece and widening steadily as it sweeps round in a crescent to its flared bell.
    Returns (horn, bell mouth, centre line)."""
    a = np.radians(ang)
    u = np.array([np.cos(a), np.sin(a)])
    n = np.array([-u[1], u[0]])                  # the side the horn curls toward (up, for a horn running left)
    P = lambda pts: [tuple(np.asarray(start) + s * (x * u + y * n)) for x, y in pts]
    cl = P([(-1.2, -0.3), (0.8, 0.0), (2.6, 0.35), (4.2, 0.95), (5.5, 1.9), (6.4, 3.1), (6.8, 4.3)])
    horn = blade(cl, [0.55 * s, 0.7 * s, 0.95 * s, 1.25 * s, 1.6 * s, 2.0 * s, 2.35 * s], n=12)
    # the bell: a lip flaring out past the horn's end
    end, prev = np.array(cl[-1]), np.array(cl[-2])
    d = (end - prev) / np.linalg.norm(end - prev)
    nn = np.array([-d[1], d[0]])
    lip = smooth([tuple(end + d * 0.05 + nn * 1.55 * s), tuple(end + d * 0.55 * s + nn * 1.45 * s),
                  tuple(end + d * 0.75 * s), tuple(end + d * 0.55 * s - nn * 1.45 * s),
                  tuple(end + d * 0.05 - nn * 1.55 * s), tuple(end - d * 0.4 * s)], n=6)
    mouth = smooth([tuple(end + d * 0.25 * s + nn * 0.95 * s), tuple(end + d * 0.55 * s),
                    tuple(end + d * 0.25 * s - nn * 0.95 * s), tuple(end - d * 0.05 * s)], n=6)
    bell = unary_union([horn, lip]).buffer(0.1).buffer(-0.1)
    return bell, mouth, LineString(catmull(cl, n=10))


def build(style):
    # ================================================================== Ambrose and his molehill
    mound = Polygon(list(catmull(MOUND, n=10)) + [MOUND[-1], MOUND[0]]).buffer(0)
    P = Pose(MOLE["at"], angle=MOLE["angle"], s=MOLE["s"])

    def to_mole(w, ang):
        """A hand placed on the coin (wrist, claw direction) -> a HandPose in the mole's frame."""
        local = np.linalg.solve(P.M, np.asarray(w, float) - P.at)
        return HandPose(tuple(local), ang + MOLE["angle"], s=HAND_S)

    fit = allowed_region(style)
    M = Mole(P,
             hands=[(to_mole(w, a), near) for w, a, near in HANDS],
             clip=mound.union(box(-5, G_Y - 0.2, 40, 60)), eye_shut=True, smirk=True, head_tilt=HEAD_TILT)

    tumble = [block(c, a) for c, a in TUMBLE]
    horns = [shofar(*sh) for sh in SHOFARS]
    # the horns run on out of the picture: the subject part stops short of the ring (a ridge of the horn), and
    # the rest is painted as scenery behind, so it meets the ring whatever the placement
    inner = fit.buffer(-0.8)
    parts = [mound] + M.parts + tumble + [h[0].intersection(inner) for h in horns]
    leads = list(M.leads)
    leads.append(M.all.boundary.difference(mound.buffer(-0.01)))

    def role_of(pt, pane):
        if M.all.buffer(0.02).contains(pt):
            return M.role(pt)
        if mound.buffer(0.02).contains(pt):
            return "molehill"
        if any(h[0].buffer(0.02).contains(pt) for h in horns):
            return "horn"
        return "tumbling"

    # ================================================================== scenery (design mm -> coin mm)
    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))

        def T(g):
            return snap(ctx.T(g))
        hc = np.asarray(fr["hole_c"])
        regs = []
        edges = SKY_EDGES
        for i, a0 in enumerate(edges):
            a1 = edges[(i + 1) % len(edges)] + (360 if i + 1 == len(edges) else 0)
            a = np.radians(np.linspace(a0, a1, 12))
            regs.append({"poly": Polygon([tuple(hc)] + [tuple(hc + 40 * np.array([np.cos(t), np.sin(t)])) for t in a]),
                         "role": "sky_glow" if i % 2 else "sky_level"})
        # the walls: stone courses from the ground up
        y = G_Y
        k = 0
        while y > WALL_L_TOP + 0.01:
            y0 = y - BH
            off = (BL / 2) * (k % 2)
            # how far each course reaches: the wall is broken off ever shorter toward the top (a stepped breach)
            xl_end = 15.6 - 0.9 * k + (0.5 if k % 2 else 0.0)
            for x0 in np.arange(-3.0 - off, 40, BL):
                x1 = x0 + BL
                if (x0 + x1) / 2 < xl_end:
                    regs.append({"poly": T(box(x0, y0, x1, y)), "role": "ashlar_a" if (k + int(x0 // BL)) % 3 else
                                 "ashlar_b"})
            y = y0
            k += 1
        # merlons on the standing stretch
        for x0 in np.arange(1.0, 9.5, 2.6):
            regs.append({"poly": T(box(x0, WALL_L_TOP - 1.4, x0 + 1.5, WALL_L_TOP + 0.02)), "role": "ashlar_a"})
        regs.append({"poly": T(box(-5, G_Y, 40, 60)), "role": "sand"})
        for h in horns:
            regs.append({"poly": T(h[0]), "role": "horn"})
        return tidy(regs, fr["avail"], hard=("horn",))

    # ================================================================== textures (coin mm)
    def t_ashlar(pane, ctx, dense=False):
        """Dressed stone: a drafted margin round each block; every third block a darker stone (level lines)."""
        out = flat(pane.buffer(-0.32, join_style="mitre").boundary)
        if dense:
            out += hatch(pane.buffer(-0.5, join_style="mitre"), 0.4, 0)
        return [l for l in out if l.length > 0.2]

    def t_tumbling(pane, ctx):
        """A loose block: its drafted margin, and red-brown glass (vertical lines) so it stands out in the sky."""
        reg = pane.buffer(-0.32, join_style="mitre")
        return flat(reg.boundary) + hatch(pane.buffer(-0.5, join_style="mitre"), 0.42, 90)

    def t_molehill(pane, ctx):
        """Loose earth: clods and crumbs."""
        rng = np.random.default_rng(4)
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.3, y1, 0.5)):
            for xx in np.arange(x0 + (0.3 if j % 2 else 0), x1, 0.6):
                q = Point(xx + rng.uniform(-0.15, 0.15), yy + rng.uniform(-0.15, 0.15))
                r = rng.choice([0.06, 0.1, 0.14])
                if reg.contains(q.buffer(r)):
                    out.append(q.buffer(r, 6).exterior)
        return out

    def t_sand(pane, ctx):
        """The plain: broken level lines."""
        reg = pane.buffer(-0.15)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.3, y1, 0.45)):
            xx = x0 - (0.4 if j % 2 else 0.0)
            while xx < x1:
                out += flat(LineString([(xx, yy), (xx + 0.5, yy)]).intersection(reg))
                xx += 0.9
        return out

    def t_horn(pane, ctx):
        """Horn: ridged across (the growth rings of a ram's horn); the open bell painted dark."""
        out = []
        mouths = unary_union([ctx.T(h[1]) for h in horns])
        m = mouths.intersection(pane.buffer(-0.1))
        if not m.is_empty:
            out += solid(m, grow=0.0)
        reg = pane.buffer(-0.1).difference(mouths.buffer(0.25))
        for h in horns:
            cl = ctx.T(h[2])
            if cl.distance(pane.representative_point()) > 1.5:
                continue
            for t in np.arange(0.4, cl.length, 0.45):
                p = np.array(cl.interpolate(t).coords[0])
                q = np.array(cl.interpolate(min(t + 0.05, cl.length)).coords[0])
                d = (q - p) / max(np.linalg.norm(q - p), 1e-9)
                nv = np.array([-d[1], d[0]])
                out += flat(LineString([p - nv * 2, p + nv * 2]).intersection(reg))
        return out

    def sky_lines(pane, ctx, kind):
        """The style's sky (glow rings round the hole, or level lines), and the trumpets' blast: arcs of sound
        spreading from each bell."""
        hc = np.asarray(ctx.hole_c)
        reg = pane.buffer(-0.08)
        blast = []
        for h in horns:
            cl = ctx.T(h[2])
            end = np.array(cl.coords[-1]); prev = np.array(cl.interpolate(cl.length - 0.6).coords[0])
            d = (end - prev) / np.linalg.norm(end - prev)
            c = end - d * 0.4
            ang = np.degrees(np.arctan2(d[1], d[0]))
            for r, half in ((1.5, 30), (2.2, 26), (2.9, 22)):
                a = np.radians(np.linspace(ang - half, ang + half, 16))
                blast.append(LineString(np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]).buffer(0.12, 8))
        bl = unary_union(blast)
        specks = []
        for cls in M.claw_cl:
            for c in cls:
                tip = ctx.Tp([c[-1]])[0]
                d = ctx.Tp([c[-1]])[0] - ctx.Tp([c[-2]])[0]
                d = d / np.linalg.norm(d)
                nv = np.array([-d[1], d[0]])
                for a_, b_, r in SPECKS:
                    specks.append(Point(*(tip + d * a_ + nv * b_)).buffer(r, 10))
        inner = pane.buffer(-0.14)
        sp = unary_union([q for q in specks if inner.contains(q)] or [Polygon()])
        free = reg.difference(bl.buffer(0.22)).difference(sp.buffer(0.18))
        out = []
        if kind == "glow":
            for r in np.arange(5.6, 20, 0.45):
                out += flat(Point(*hc).buffer(r, 128).exterior.intersection(free))
        else:
            out += hatch(free, 0.45, 0)
        b = bl.intersection(pane.buffer(-0.12))
        if not b.is_empty:
            out += solid(b, grow=0.0)                                     # the blast, painted bold
        if not sp.is_empty:
            out += solid(sp, grow=0.0)                                    # the dust off his claws
        return [l for l in out if l.length > 0.1]

    tex = M.textures()
    tex.update({"ashlar_a": t_ashlar, "ashlar_b": lambda p, c: t_ashlar(p, c, True), "tumbling": t_tumbling,
                "molehill": t_molehill, "sand": t_sand, "horn": t_horn,
                "sky_glow": lambda p, c: sky_lines(p, c, "glow"), "sky_level": lambda p, c: sky_lines(p, c, "level")})
    return Subject(
        name="ambrose-mole-jericho",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=[M.mouth, M.nostril],
        eyes=[],
        halo=(M.halo_c, M.halo_r),
        sky_rays=0,
        scenery=scenery,
        textures=tex,
    )
