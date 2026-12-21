"""Sergius the Dodo - missing the Ark (front).

"And the LORD shut him in" (Genesis 7:16). Sergius set out the moment he heard, but dodos
are not built for speed: he arrives at the gangplank just as the great door is being shut.

Close up at the door end of the Ark, in pouring rain. Sergius pelts in from the left along
the muddy path at full stride, leaning into it, beak wide open ("wait!"), his absurd stub of
a wing flapping and his curly tail plumes streaming. On the right the Ark's stern towers over
him: planked strakes sweeping up to the rail, the deck house and its roof in the shoulder by
the hole. Its door is halfway shut (the planked leaf swinging across the dark gap), and the
gangplank has already been drawn up: its foot hangs in the air in front of his beak, dripping.
A storm cloud fills the left shoulder; rain falls in sheets (short slanted strokes, split by
leads that run along the rain). In front of the path the flood is already rising.

The dodo's geometry lives in _sergius_dodo_common.py (the reverse uses the same bird).
Design units are mm on the medallion. The near strip of ground is a subject part cut just
inside the ring, which pins the builder's placement at ~1:1 (K0, OFF0); the scenery is drawn
through ctx.T, so it follows the bird wherever the builder puts him. Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _sergius_dodo_common import POSES, dodo, smooth  # noqa: E402

from medallion_lib import Subject, catmull, flat, tex_hatch, tex_scales  # noqa: E402

K0, OFF0 = 1.0048, (-0.030, -0.233)          # where the builder places this design (mm per unit, offset in mm)
FY = 28.0                                   # the ground (his feet)
BAND = 1.0                                  # the near strip of ground: a subject part cut at the ring (pins the placement)
RAIN = np.array([0.34, 0.94])               # rain falls down and a little to the right
P_WING = POSES["run"]["wing"]
# the hull's stern: down from the rail, then its round bottom sweeps back up off the ground to the keel
STERN = [(21.0, 13.6), (22.2, 15.3), (23.0, 17.0), (23.45, 19.0), (24.0, 21.0), (25.0, 23.0), (26.6, 24.9),
         (28.8, 26.4), (31.5, 27.4), (34.0, 27.8)]
RAIL = [(22.6, 12.5), (24.5, 13.3), (27.5, 13.85), (31.0, 14.1), (34.0, 14.2)]       # top of the gunwale
RAIL_W = 0.95
EAVE = [(22.0, 10.0), (26.0, 10.15), (30.0, 10.35), (34.0, 10.5)]                     # the deck house's roof
DOOR = dict(x0=27.5, x1=30.6, sill=22.9, top=17.2)
RAMP = ((27.75, 22.95), (22.4, 25.85), 1.15)        # from the door sill to its lifted foot, thickness


def build(style):
    G = dodo("run")
    P, Z, M = G["parts"], G["zones"], G["marks"]

    # ---------------- the gangplank, drawn up: its foot hangs in the air, dripping ----------------
    (ax, ay), (bx, by), th = RAMP
    d = np.array([bx - ax, by - ay]); L = np.linalg.norm(d); d /= L
    nv = np.array([-d[1], d[0]])
    a, b = np.array([ax, ay]), np.array([bx, by])
    ramp = Polygon([a + nv * th / 2, b + nv * th / 2, b - nv * th / 2, a - nv * th / 2])
    cleats = [LineString([a + d * s - nv * th, a + d * s + nv * th]) for s in np.arange(1.0, L - 0.3, 1.05)]

    ground = box(-5, FY, 40, FY + BAND).intersection(Point(17.5, 17.5).buffer(14.705, 256))
    parts = list(P.values()) + [ramp, ground]

    # water dripping off the lifted foot of the plank, and splashes kicked up by his front foot
    def drop(cx, cy, r):
        return LineString(catmull([(cx, cy - 2.0 * r), (cx + r, cy + 0.2 * r), (cx, cy + r), (cx - r, cy + 0.2 * r)],
                                  closed=True, n=8))
    drips = [drop(22.45, 26.95, 0.22), drop(20.75, 26.95, 0.19), drop(21.25, 26.1, 0.19), drop(20.3, 25.6, 0.17)]
    leads = G["leads"] + cleats

    def role_of(pt, pane):
        if pt.y > FY - 0.05 and ground.buffer(0.05).contains(pt):
            return "earth"
        if ramp.buffer(0.05).contains(pt):
            return "plank"
        if Z["mouth"].buffer(0.02).contains(pt):
            return "solid"
        if Z["hook"].buffer(0.02).contains(pt):
            return "dark"
        if Z["beak"].buffer(0.02).contains(pt):
            return "gold"
        if Z["legs"].buffer(0.02).contains(pt):
            return "shank"
        if Z["wing"].buffer(0.02).contains(pt):
            return "quill"
        if Z["tail"].buffer(0.02).contains(pt):
            return "clear"
        if Z["face"].buffer(0.02).contains(pt):
            return "clear"
        if Z["hood"].buffer(0.02).contains(pt):
            return "blue"                         # the feathered cap
        if Z["belly"].buffer(0.02).contains(pt):
            return "belly"
        return "plumage"

    # ---------------- scenery: designed in the same units as the bird, mapped with ctx.T ----------------
    stern = catmull(STERN, n=12)
    rail_top = catmull(RAIL, n=10)
    rail_bot = rail_top + [0, RAIL_W]
    right_of_stern = Polygon(list(map(tuple, stern)) + [(40, stern[-1][1]), (40, -5), (stern[0][0], -5)]).buffer(0)
    hull = right_of_stern.difference(Polygon(list(map(tuple, rail_bot)) + [(40, -5), (15, -5), (15, rail_bot[0][1])]))
    rail = Polygon(np.vstack([rail_top, rail_bot[::-1]])).buffer(0).intersection(
        right_of_stern.union(box(0, 0, stern[0][0] + 0.5, 20)))
    eave = catmull(EAVE, n=10)
    house = Polygon(list(map(tuple, eave)) + list(map(tuple, rail_top[::-1]))).buffer(0)
    roof = Polygon(list(map(tuple, eave)) + [(40, -5), (15, -5)]).buffer(0)
    door = smooth([(DOOR["x0"], DOOR["sill"]), (DOOR["x0"], DOOR["top"] + 2.3), (DOOR["x0"] + 0.6, DOOR["top"] + 0.7),
                   ((DOOR["x0"] + DOOR["x1"]) / 2, DOOR["top"]), (DOOR["x1"] - 0.6, DOOR["top"] + 0.7),
                   (DOOR["x1"], DOOR["top"] + 2.3), (DOOR["x1"], DOOR["sill"])], n=8)
    door = door.intersection(box(0, 0, 40, DOOR["sill"]))

    def strake(y0, rise):
        xs = np.linspace(20, 36, 80)
        return LineString(np.c_[xs, y0 - rise * np.exp(-(xs - 22.0) / 3.0)])

    strakes = [strake(y, r) for y, r in ((17.9, 2.2), (20.9, 2.5), (24.4, 2.7))]
    # the great door, swinging shut on its right-hand hinge: planked leaf, iron strap, and the dark gap left
    leaf = door.intersection(box(DOOR["x0"] + 1.5, 0, 40, 40))
    straps = [LineString([(DOOR["x0"] + 1.35, y), (DOOR["x1"] + 0.3, y)]) for y in (18.9, 21.3)]
    boards = [LineString([(x, 9.0), (x, 15.0)]) for x in (25.6, 28.2, 30.8)]

    blockers = unary_union(parts + [hull]).boundary
    SHEETS = (5.5, 11.0, 16.0)

    def scenery(ctx, fr):
        T = ctx.T
        if abs(ctx.k - K0) > 0.006 or np.hypot(*(np.asarray(ctx.off) - OFF0)) > 0.15:
            print(f"WARNING: placement moved (k={ctx.k:.4f}, off=({ctx.off[0]:.3f}, {ctx.off[1]:.3f})): the ground "
                  "strip is cut for K0, OFF0 - re-check its ends against the ring and update K0, OFF0")
        regs = []
        # the storm sky: sheets of rain, split by a few leads along the rain
        sky = Point(17.5, 17.5).buffer(30)
        sheets = []
        for x in SHEETS:                          # each sheet of rain runs down until it meets the bird or the Ark
            ln = LineString([(x - RAIN[0] * 30, -10), (x + RAIN[0] * 30, 50)])
            hit = ln.intersection(blockers)
            if not hit.is_empty:
                d = min(ln.project(Point(c)) for g in getattr(hit, "geoms", [hit]) for c in g.coords)
                ln = LineString([ln.coords[0], ln.interpolate(d).coords[0]])
            sheets.append(T(ln))
        regs.append({"poly": T(sky), "role": "rain", "leads": sheets})
        # the storm cloud in the left shoulder
        cloud = unary_union([Point(x, y).buffer(r, 48) for x, y, r in
                             ((3.5, 9.5, 2.6), (6.2, 8.1, 2.5), (8.8, 7.3, 2.2), (11.0, 6.0, 2.0), (2.0, 5.0, 3.5),
                              (6.0, 4.0, 3.5))] + [box(0, -5, 14.0, 5.0)])
        regs.append({"poly": T(cloud), "role": "cloud"})
        # the Ark: its stern towering on the right, planked in strakes that sweep up to the stern post
        regs.append({"poly": T(roof), "role": "roof"})
        regs.append({"poly": T(house), "role": "house", "leads": [T(b_) for b_ in boards]})
        regs.append({"poly": T(hull), "role": "hull", "leads": [T(s) for s in strakes]})
        regs.append({"poly": T(rail), "role": "rail"})
        regs.append({"poly": T(door), "role": "doorway"})
        regs.append({"poly": T(leaf), "role": "leaf", "leads": [T(l) for l in straps]})
        # in front of the path the flood is already rising: water, split by one long swell
        xs = np.linspace(-5, 40, 200)
        swell = LineString(np.c_[xs, FY + BAND + 1.55 + 0.18 * np.sin(xs / 1.9)])
        regs.append({"poly": T(box(-10, FY + BAND, 45, 45)), "role": "flood", "leads": [T(swell)]})
        return regs

    # ---------------- textures (mm) ----------------
    drip_clear = None

    def rain(pane, ctx):
        nonlocal drip_clear
        if drip_clear is None:
            drip_clear = unary_union([ctx.T(Polygon(d.coords)).buffer(0.3) for d in drips])
        reg = pane.buffer(-0.15).difference(drip_clear)
        x0, y0, x1, y1 = pane.bounds
        out = []
        h = np.random.default_rng(int(x0 * 7 + y0 * 13) % 1000)
        for j, yy in enumerate(np.arange(y0, y1 + 1, 1.0)):
            for xx in np.arange(x0 - 1 + (0.4 if j % 2 else 0.0), x1 + 1, 0.8):
                c = np.array([xx, yy]) + h.uniform(-0.12, 0.12, 2)
                seg = LineString([c - RAIN * 0.35, c + RAIN * 0.35])
                if reg.contains(seg):
                    out.append(seg)
        return out

    def cloud(pane, ctx):
        return tex_hatch(pane, 0.36, 0)

    def hull_tex(pane, ctx):
        """Wood grain along the strake it belongs to."""
        reg = pane.buffer(-0.1)
        c = pane.representative_point()
        src = ctx.Tinv(c)
        best = min(strakes, key=lambda s: s.distance(src))
        out = []
        for dy in np.arange(-3.0, 3.0, 0.42):
            out += flat(ctx.T(LineString(np.asarray(best.coords) + [0, dy])).intersection(reg))
        return out

    def roof_tex(pane, ctx):
        """The roof's planking, running down the slope."""
        return tex_hatch(pane, 0.42, 62)

    def house_tex(pane, ctx):
        return tex_hatch(pane, 0.42, 90)

    def rail_tex(pane, ctx):
        reg = pane.buffer(-0.1)
        return [ctx.T(LineString(rail_top + [0, RAIL_W / 2])).intersection(reg)]

    def leaf_tex(pane, ctx):
        return tex_hatch(pane, 0.4, 90)

    def plank(pane, ctx):
        reg = pane.buffer(-0.1)
        A, B = ctx.Tp([RAMP[0], RAMP[1]])
        dd = (B - A) / np.linalg.norm(B - A); nn = np.array([-dd[1], dd[0]])
        return [LineString([A + nn * o - dd * 2, B + nn * o + dd * 2]).intersection(reg) for o in (-0.25, 0.0, 0.25)]

    def solid(pane, ctx):
        """The open mouth: filled solid black, like a lead."""
        out, g = [], pane.buffer(-0.02)
        while not g.is_empty:
            out += flat(g.boundary)
            g = g.buffer(-0.045)
        return out

    def doorway(pane, ctx):
        out = tex_hatch(pane, 0.3, 45) + tex_hatch(pane, 0.3, -45)
        return out

    def earth(pane, ctx):
        """The path he runs on: trodden earth, a scatter of grit."""
        reg = pane.buffer(-0.16)
        x0, y0, x1, y1 = pane.bounds
        g = np.random.default_rng(5)
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.32, y1, 0.36)):
            for xx in np.arange(x0 + (0.3 if j % 2 else 0.0), x1, 0.6):
                q = Point(xx + g.uniform(-0.15, 0.15), yy + g.uniform(-0.06, 0.06))
                if reg.contains(q):
                    out.append(q.buffer(0.06, 6).exterior)
        return out

    def flood(pane, ctx):
        """The rising water: rows of small waves."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, yy in enumerate(np.arange(y0 + 0.35, y1, 0.48)):
            xx = x0 - (0.55 if j % 2 else 0.0)
            while xx < x1:
                w = LineString(catmull([(xx, yy), (xx + 0.3, yy - 0.14), (xx + 0.6, yy), (xx + 0.9, yy)], n=6))
                if reg.contains(w):                       # whole waves only: no crumbs at the edges
                    out.append(w)
                xx += 1.2
        return out

    def plumage(pane, ctx):
        return [l for l in tex_scales(pane, 0.62) if l.length > 0.45]

    def belly(pane, ctx):
        """Soft breast and belly: a few lines following the round underside, shading it from below."""
        reg = pane.buffer(-0.12)
        body = ctx.T(P["body"])
        out = []
        for d in (0.45, 0.9, 1.4):
            ring = body.buffer(-d).exterior
            out += flat(ring.intersection(reg))
        # keep only the underside (below the body's middle)
        cy = body.centroid.y
        return [l for l in out if l.centroid.y > cy + 0.6 and l.length > 0.6]

    def quill(pane, ctx):
        """Stub wing: a few quill lines running along it, root to tip (radial lines in a fan read as a shell)."""
        return tex_hatch(pane, 0.42, (P_WING["a0"] + P_WING["a1"]) / 2)

    def shank(pane, ctx):
        """Scaly shanks: short rings across the leg."""
        reg = pane.buffer(-0.06)
        x0, y0, x1, y1 = pane.bounds
        return [LineString([(x0 - 1, yy - 0.3), (x1 + 1, yy + 0.3)]).intersection(reg) for yy in np.arange(y0 + 0.3, y1, 0.38)]

    return Subject(
        name="sergius-dodo",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=[M["eye"]],
        details=drips,
        halo=None,
        scenery=scenery,
        sky_rays=0,
        textures={"rain": rain, "cloud": cloud, "roof": roof_tex, "house": house_tex, "hull": hull_tex, "rail": rail_tex,
                  "doorway": doorway, "leaf": leaf_tex, "plank": plank, "earth": earth, "flood": flood,
                  "plumage": plumage, "belly": belly, "quill": quill, "shank": shank, "solid": solid},
    )
