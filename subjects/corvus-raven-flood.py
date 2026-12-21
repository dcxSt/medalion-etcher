"""Corvus the Raven - over the endless flood (reverse of corvus-raven).

"And he sent forth a raven, which went forth to and fro, until the waters were dried up from off
the earth" (Genesis 8:7). Corvus was the first bird Noah sent out of the Ark to look for dry land,
and he never came back; he spent the flood flying to and fro and perching on driftwood, and has been
defensive about it ever since.

A still, level evening over the flood. Corvus (the shared bird in _corvus_raven_common.py, pose
"perch") stands alone on a drifting log, haloed, wing folded, throat hackles fluffed, strong black
feet gripping the bark. He faces away from the Ark - small on the left horizon, its window open -
toward the one mountaintop just emerging on the right, with a sidelong glance back over his beak:
lonely, a little stubborn. The log is a real piece of driftwood: a splintered end, a sawn end showing
its rings, a broken branch stub. Everything around him is level and quiet (the opposite of the
front's diagonals and running water): a pale sky of level lines, a few low clouds of round puffs,
and the sea in bands of waves that grow toward us from a straight horizon.

Design units are ~mm on the medallion; the builder lands at ~1.014 mm/unit, pinned by his crown under
the collar, the beak at the right and the log and tail low. The bird and the log are subject parts (so
they are placed together); the sea, sky, clouds, Ark and peak are scenery drawn through ctx.T.
Notes: the halo is a full nimbus round his head (a small one peeking over the crown read as a crest),
its centre and radius searched so its rims leave no scraps by the beak and hackles; the Ark and the peak
are kept small and in rock textures (a white peak in the sea read as an iceberg); the clouds are
scalloped puffs (long flat clouds read as floating hills).
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _corvus_raven_common import blade, hatch, perch, raven_role, raven_textures, solid, tidy  # noqa: E402

from medallion_lib import Subject, catmull, flat  # noqa: E402

HORIZON = 21.4                 # level, behind his chest
LOG_TOP, LOG_BOT = 27.15, 29.0
SCALE = 1.0                    # the perched bird, scaled about his feet
HALO = ((22.2, 16.8), 5.0)     # round his head; its rim crosses the beak clear of the hackle tips (searched: no scraps)
BANDS = [HORIZON, 22.55, 24.1, 26.0, 29.6]   # the sea's bands, growing toward us


def log_shape():
    """The drifting log: a long trunk, its left end splintered, its right end sawn (end grain showing), a
    broken branch stub standing up from it."""
    top = catmull([(9.3, LOG_TOP + 0.15), (13.0, LOG_TOP), (18.0, LOG_TOP - 0.05), (23.0, LOG_TOP),
                   (25.6, LOG_TOP + 0.05)], n=8)
    bot = catmull([(25.8, LOG_BOT), (21.0, LOG_BOT + 0.05), (15.0, LOG_BOT), (9.6, LOG_BOT - 0.1)], n=8)
    splinters = [(9.6, LOG_BOT - 0.1), (8.7, 28.6), (9.3, 28.3), (8.4, 27.95), (9.1, 27.75), (8.6, 27.45),
                 (9.3, LOG_TOP + 0.15)]
    trunk = Polygon(list(map(tuple, top)) + list(map(tuple, bot)) + splinters).buffer(0)
    end = affinity.scale(Point(25.75, (LOG_TOP + LOG_BOT) / 2).buffer(1.0, 64), 0.62, (LOG_BOT - LOG_TOP) / 2.0)
    stub = unary_union([blade([(22.6, LOG_TOP + 0.2), (23.4, 26.1), (24.4, 25.2)], [1.05, 0.9, 0.75], n=6),
                        Point(24.4, 25.2).buffer(0.375, 24)])
    return unary_union([trunk, end, stub]).buffer(0.05).buffer(-0.05), end, stub


def ark_shape():
    """The Ark, small on the horizon: a long hull, the house on it and a pitched roof."""
    x0, x1 = 4.4, 9.4
    hull = Polygon(catmull([(x0, 20.25), (x0 + 0.8, 21.6), (x1 - 0.8, 21.6), (x1, 20.25)], n=8).tolist()
                   + [(x1, 20.25)]).buffer(0)
    house = box(x0 + 0.95, 19.2, x1 - 0.95, 20.3)
    roof = Polygon([(x0 + 0.55, 19.25), (x0 + 1.45, 18.3), (x1 - 1.45, 18.3), (x1 - 0.55, 19.25)])
    window = box(x1 - 1.85, 19.45, x1 - 1.3, 19.95)       # the window Noah opened to send him out
    return hull, house, roof, window


def puffs(x0, x1, y, r):
    """A low, still cloud: a row of round puffs on a level underside (scalloped top, flat bottom)."""
    n = max(3, int(round((x1 - x0) / (1.5 * r))))
    cs = np.linspace(x0 + r, x1 - r, n)
    rr = [r * (0.8 + 0.35 * np.sin(np.pi * (i + 0.5) / n)) for i in range(n)]
    g = unary_union([Point(cx, y - 0.25 * ri).buffer(ri, 48) for cx, ri in zip(cs, rr)])
    return g.intersection(box(x0 - 5, y - 10, x1 + 5, y + 0.25)).buffer(0.12).buffer(-0.12)


def build(style):
    G = perch(SCALE)
    P, M = G["parts"], G["marks"]
    rv = raven_role(G)
    log, log_end, log_stub = log_shape()
    parts = list(P.values()) + [log]
    bird = unary_union(list(P.values()))
    leads = G["leads"] + [log_end.exterior.difference(bird),
                          log_stub.exterior.intersection(log.buffer(-0.05)).difference(bird)]

    def role_of(pt, pane):
        if log.buffer(0.02).contains(pt) and not bird.buffer(-0.05).contains(pt):
            return "fl_endgrain" if log_end.buffer(0.02).contains(pt) else "fl_bark"
        return rv(pt) or "rv_body"

    # ---------------- scenery (design units ~ mm, drawn through ctx.T) ----------------
    hull, house, roof, window = ark_shape()
    # the one mountaintop just emerging: a lit face and a shadowed face, split by its ridge
    peak = Polygon([(26.2, HORIZON + 0.3), (27.4, 20.3), (28.0, 20.0), (29.3, 18.9), (30.4, 19.8), (31.0, 19.9),
                    (32.2, HORIZON + 0.3)]).buffer(0)
    peak_ridge = LineString([(29.3, 18.9), (29.6, 20.2), (29.2, HORIZON + 0.4)])
    peak_shade = Polygon([(29.3, 18.9), (30.4, 19.8), (31.0, 19.9), (32.2, HORIZON + 0.3), (29.2, HORIZON + 0.3),
                          (29.6, 20.2)]).buffer(0)
    clouds = [puffs(1.2, 10.4, 12.2, 0.95), puffs(3.0, 9.0, 15.8, 0.75),
              puffs(24.6, 33.8, 11.4, 0.95), puffs(26.0, 32.2, 15.4, 0.75)]

    def scenery(ctx, fr):
        T = ctx.T
        if os.environ.get("CR_DEBUG"):
            print(f"placement k={ctx.k:.4f} off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})")
        regs = [{"poly": Point(17.5, 17.5).buffer(20), "role": "fl_sky"}]
        regs += [{"poly": T(c), "role": "fl_cloud"} for c in clouds]
        # the sea: bands from the horizon toward us, each edge a gentle swell (flat at the horizon)
        xs = np.linspace(-5, 40, 300)
        for i, y0 in enumerate(BANDS):
            amp = 0.0 if i == 0 else 0.06 + 0.05 * i
            top = np.c_[xs, y0 + amp * np.sin(xs / (0.8 + 0.4 * i) + i)]
            regs.append({"poly": T(Polygon(list(map(tuple, top)) + [(40, 45), (-5, 45)]).buffer(0)),
                         "role": f"fl_sea{i}"})
        regs.append({"poly": T(peak), "role": "fl_peak_lit", "leads": [T(peak_ridge)]})
        regs.append({"poly": T(peak_shade), "role": "fl_peak_shade"})
        regs.append({"poly": T(hull), "role": "fl_hull"})
        regs.append({"poly": T(house), "role": "fl_house"})
        regs.append({"poly": T(roof), "role": "fl_roof"})
        return tidy(regs, fr["avail"], hard=("fl_hull", "fl_house", "fl_roof", "fl_peak_lit", "fl_peak_shade"))

    # ---------------- painted glass (mm) ----------------
    tex = raven_textures(G)

    def waves(pane, ctx, pitch_y, w, h):
        """Rows of small waves (whole waves only), bigger in the nearer bands."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + pitch_y * 0.7, y1, pitch_y)):
            xx = x0 - (w * 0.6 if j % 2 else 0.0)
            while xx < x1:
                wv = LineString(catmull([(xx, yy), (xx + w / 3, yy - h), (xx + 2 * w / 3, yy), (xx + w, yy)], n=6))
                if reg.contains(wv):
                    out.append(wv)
                xx += w * 1.35
        return out

    def sky(pane, ctx):
        """Still, pale sky: level lines, a little closer toward the horizon."""
        reg = pane.buffer(-0.08)
        x0, y0, x1, y1 = pane.bounds
        hy = ctx.T(Point(0, HORIZON)).y
        out = []
        y = y0 + 0.3
        while y < y1:
            out += flat(LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(reg))
            y += 0.42 + 0.35 * max(0.0, hy - y) / 14.0
        return [g for g in out if g.length > 0.15]

    def cloud(pane, ctx):
        """A still cloud: bright, a little level shading along its underside."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        return hatch(reg.intersection(box(x0 - 1, y1 - 0.55, x1 + 1, y1 + 1)), 0.3, 0)

    def peak_lit(pane, ctx):
        """The mountaintop's sunlit face: bare rock, a close grain of stipples."""
        reg = pane.buffer(-0.14)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(11)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.42)):
            for x in np.arange(x0 + 0.2 + (0.22 if j % 2 else 0), x1, 0.44):
                q = Point(*(np.array([x, y]) + rng.uniform(-0.08, 0.08, 2)))
                if reg.contains(q):
                    out.append(LineString(q.buffer(0.05, 6).exterior.coords))
        return out

    def house_tex(pane, ctx):
        """The Ark's house: upright planking, and the dark open window."""
        win = ctx.T(window)
        return hatch(pane.buffer(-0.07).difference(win.buffer(0.12)), 0.3, 90) + solid(win)

    def endgrain(pane, ctx):
        """The sawn end of the log: tree rings round the heart."""
        reg = pane.buffer(-0.1)
        c = pane.centroid
        out = []
        for f in (0.62, 0.32):
            out += flat(affinity.scale(pane, f, f, origin=c).exterior.intersection(reg))
        return out

    tex.update({
        "fl_sky": sky, "fl_cloud": cloud,
        "fl_sea0": lambda p, c: hatch(p.buffer(-0.08), 0.32, 0),               # the far sea, flat calm
        "fl_sea1": lambda p, c: waves(p, c, 0.42, 0.6, 0.08),
        "fl_sea2": lambda p, c: waves(p, c, 0.52, 0.8, 0.11),
        "fl_sea3": lambda p, c: waves(p, c, 0.62, 1.0, 0.14),
        "fl_sea4": lambda p, c: waves(p, c, 0.72, 1.2, 0.17),
        "fl_peak_lit": peak_lit,
        "fl_peak_shade": lambda p, c: hatch(p.buffer(-0.08), 0.3, -45) + hatch(p.buffer(-0.08), 0.42, 45),
        "fl_hull": lambda p, c: hatch(p.buffer(-0.07), 0.26, 0) + hatch(p.buffer(-0.07), 0.3, 90),
        "fl_house": house_tex,
        "fl_roof": lambda p, c: hatch(p.buffer(-0.07), 0.28, 45) + hatch(p.buffer(-0.07), 0.28, -45),
        "fl_bark": lambda p, c: hatch(p.buffer(-0.1), 0.3, 0),                # bark grain along the log
        "fl_endgrain": endgrain,
    })
    hd = M["head"]
    return Subject(
        name="corvus-raven-flood",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=M["eyes"],
        details=[hd["brow"], hd["gape"]],
        halo=HALO,
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
