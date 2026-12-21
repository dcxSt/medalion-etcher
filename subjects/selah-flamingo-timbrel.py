"""Selah the Flamingo - the song of Miriam (reverse of selah-flamingo).

Exodus 15:20: on the far shore of the Red Sea, just after the crossing, a line of three flamingos
dances along the water's edge with timbrels, Selah leading (haloed, bigger, at the head of the line,
her near wing flung up in the flamingo's own "wing salute"). Each one holds her tambourine up by its
rim in her bent beak and kicks up a heel, all in step like a chorus line; the line recedes and rises
toward the far end (smaller, higher) and follows the round of the frame. Behind them the sea is
closing: two great breakers rear up in the shoulders of the window and curl in toward each other over
the place where the path was.

Design units are mm on the medallion (the builder lands at about 1:1). The breakers are drawn
straight in frame mm (they belong to the shoulders beside the collar, not to the dancers); the rest
of the scenery goes through ctx.T.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _selah_flamingo_common import (Pose, clean, flat, hatch, place, selah, selah_role,  # noqa: E402
                                    selah_textures)

from medallion_lib import Subject, catmull  # noqa: E402

Y_SEA_SURF = 14.6                   # the sea's surface (frame mm), out of which the breakers rear up (level)
Y_SHORE = 24.8                      # the waterline (level; design units, like Y_WET)
Y_WET = 27.7                        # the end of the wet sand along the waterline
# (Y_SHORE, Y_WET and the dancers' heights were searched together so no level line grazes the top or bottom
# of a bird's outline, which would leave a sliver of glass)

# the kick, all in step like a chorus line: the raised leg swung forward and up, its heel (the backward
# "knee") pointing down and back, the foot as high as the belly
KICK = [(0.3, -6.9), (2.3, -4.6), (4.6, -5.6)]

POSES = {
    # the leader: the same kick, and the near wing flung up in salute
    "lead": dict(body_tilt=-12, head_tilt=-38, raised=KICK,
                 stand=[(0.0, -7.0), (-0.15, -3.4), (0.0, 0.0)], wing="up", wing_angle=-120, wing_len=6.6),
    # a follower, kicking in step (wing folded, so the line stays clear between the dancers)
    "kick": dict(body_tilt=-12, head_tilt=-38, raised=KICK,
                 stand=[(0.0, -7.0), (-0.15, -3.4), (0.0, 0.0)]),
}
# (x of the standing foot, y of the feet, scale, pose, timbrel radius, its direction from the beak): leader first
DANCERS = [
    (23.2, 30.2, 0.66, "lead", 2.7, (0.95, 0.3)),
    (12.9, 29.2, 0.55, "kick", 2.9, (0.95, 0.3)),
    (6.5, 26.1, 0.46, "kick", 3.4, (0.95, 0.3)),
]


# a breaking wave in a unit box (y up): back slope, crest, lip curling forward over the hollow, face, trough
WAVE = [(0.0, 0.0), (0.04, 0.32), (0.13, 0.6), (0.28, 0.84), (0.48, 0.97), (0.68, 0.96), (0.84, 0.84),
        (0.93, 0.65), (0.92, 0.5), (0.85, 0.41), (0.79, 0.47), (0.8, 0.58), (0.74, 0.67), (0.63, 0.66),
        (0.56, 0.54), (0.57, 0.37), (0.66, 0.2), (0.8, 0.08), (1.0, 0.0)]
HOLLOW = [(0.85, 0.41), (0.79, 0.47), (0.8, 0.58), (0.74, 0.67), (0.63, 0.66), (0.56, 0.54), (0.57, 0.37),
          (0.7, 0.3)]
LIP = [(0.28, 0.84), (0.48, 0.97), (0.68, 0.96), (0.84, 0.84), (0.93, 0.65), (0.92, 0.5), (0.85, 0.41),
       (0.79, 0.47), (0.8, 0.58), (0.74, 0.67), (0.6, 0.78), (0.42, 0.8)]


def breaker(side, x0=3.0, x1=10.8, ytop=6.8, ybot=Y_SEA_SURF):
    """A great wave rearing up in a shoulder of the window and curling over toward the middle: the two walls
    of the sea falling back together. side = -1: the left shoulder, curling right; +1: mirrored.
    Returns its body (down into the sea), the dark hollow under the lip, and the foam of the lip."""
    def M(pts):
        out = []
        for x, y in pts:
            X = x0 + (x1 - x0) * x
            out.append((35.0 - X if side > 0 else X, ybot - (ybot - ytop) * y))
        return out

    # the face runs on down into the sea (the sea band, painted over it, gives the waterline)
    body = Polygon(catmull(M(WAVE + [(1.2, -0.25)]), n=8).tolist() + M([(1.25, -0.5), (-0.6, -0.5)])).buffer(0)
    hollow = Polygon(catmull(M(HOLLOW), closed=True, n=8)).buffer(0)
    lip = Polygon(catmull(M(LIP), closed=True, n=8)).buffer(0).intersection(body)
    return body, hollow, lip


def build(style):
    birds = []
    for x, y, s, pose, tr, tdir in DANCERS:
        P = Pose(timbrel=(tr, tdir), **POSES[pose])
        birds.append(place(selah(P), False, s, x, y))
    selah_b = birds[0]

    parts, leads, eyes = [], [], []
    for B in birds:
        parts += list(B["parts"].values())
        leads += list(B["leads"])
        eyes.append(B["marks"]["eye"])
    roles = [selah_role(B) for B in birds]

    def role_of(pt, pane):
        for B, r in zip(birds, roles):
            z = B["zones"]
            if z["skin"].buffer(0.02).contains(pt):
                return "drumskin"
            if z["timbrel"].buffer(0.02).contains(pt):
                return "jingles"
            rr = r(pt)
            if rr:
                return rr
        return "clear"

    waves = [breaker(-1), breaker(1)]

    def scenery(ctx, fr):
        T = ctx.T
        big = 60
        regs = [{"poly": T(box(-big, -big, big, Y_SHORE)), "role": "sky_a"}]
        for body, hollow, lip in waves:      # the breakers rear up out of the sea (frame mm: they fill the shoulders)
            regs.append({"poly": body, "role": "wave"})
            regs.append({"poly": hollow, "role": "dark"})
            regs.append({"poly": lip, "role": "foam"})
        sea = box(-big, Y_SEA_SURF, big, big).intersection(T(box(-big, -big, big, Y_SHORE)))
        regs.append({"poly": sea, "role": "sea"})                                     # ...which runs to the shore
        regs.append({"poly": T(box(-big, Y_SHORE, big, big)), "role": "wet_sand"})
        regs.append({"poly": T(box(-big, Y_WET, big, big)), "role": "sand"})
        return [dict(r, poly=clean(r["poly"])) for r in regs]

    tex = selah_textures(selah_b)

    def jingles(pane, ctx):
        """The timbrel's frame: pairs of little cymbals set in slots round it."""
        reg = pane.buffer(-0.06)
        hull = pane.convex_hull
        c = np.array(hull.centroid.coords[0])
        r_out = np.sqrt(hull.area / np.pi)
        r_in = max(Point(*c).distance(LineString(i.coords)) for i in pane.interiors) if pane.interiors else r_out * 0.6
        rr = (r_out + r_in) / 2
        out = []
        for a in np.radians(np.arange(0, 360, 60) + 30):
            d = np.array([np.cos(a), np.sin(a)])
            t = np.array([-d[1], d[0]])
            for k in (-1, 1):
                p = c + rr * d + t * k * 0.15
                if reg.contains(Point(*p).buffer(0.13)):
                    out += [Point(*p).buffer(r, 16).exterior for r in (0.13, 0.085, 0.04)]
        return out

    def drumskin(pane, ctx):
        return []

    def sea(pane, ctx):
        """The sea behind them: rows of little arched waves."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        th = np.linspace(np.pi, 2 * np.pi, 10)
        for j, y in enumerate(np.arange(y0 + 0.5, y1, 0.55)):
            for x in np.arange(x0 - 1 + (0.45 if j % 2 else 0.0), x1 + 1, 0.9):
                out += flat(LineString(np.c_[x + 0.45 * np.cos(th), y + 0.3 * np.sin(th)]).intersection(reg))
        return out

    def wave(pane, ctx):
        """The breaker's body: blue water, level lines."""
        return hatch(pane.buffer(-0.1), 0.45, 0)

    def foam(pane, ctx):
        return []

    def sand(pane, ctx):
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        r2 = np.random.default_rng(7)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.55)):
            for x in np.arange(x0 + (0.3 if j % 2 else 0.0), x1, 0.6):
                q = Point(x + r2.uniform(-0.15, 0.15), y + r2.uniform(-0.15, 0.15))
                if reg.contains(q):
                    out.append(q.buffer(0.07, 6).exterior)
        return out

    def wet_sand(pane, ctx):
        """Wet sand at the water's edge: long level glints."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.35, y1, 0.42)):
            x = x0 - (0.9 if j % 2 else 0.0)
            while x < x1:
                out += flat(LineString([(x, y), (x + 1.5, y)]).intersection(reg))
                x += 2.1
        return out

    tex.update({"jingles": jingles, "drumskin": drumskin, "sea": sea, "sand": sand, "wave": wave, "foam": foam,
                "wet_sand": wet_sand})

    return Subject(
        name="selah-flamingo-timbrel",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=eyes,
        halo=(tuple(np.array(selah_b["marks"]["head_c"]) + [-1.0, -0.35]), 2.1),
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
