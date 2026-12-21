"""Nicodemus the Hermit Crab - on the Way of Saint James (reverse of nicodemus-crab).

In the twelfth century Nicodemus walked the Way of Saint James from the Pyrenees to Compostela
wearing a scallop shell for a house, which pilgrims have copied ever since.

Night on the camino. Nicodemus (the shared figure in _nicodemus_crab_common.py, mirrored to face
left: the same googly eyes on stalks, whip antennae, big dotted claw and small claw, banded legs)
walks the flagstoned road toward Compostela with his house on his back: a great pilgrim's scallop
standing on its hinge behind him, its nine ribs radiating like the lights of a fan window from an
inner ring of panes, its margin scalloped, the two square ears on a straight hinge line. His big claw
grips the pilgrim's staff, planted ahead of him, with the calabash gourd tied under its knob. Far
off on the left horizon stand the twin spired towers of the cathedral of Santiago, where the road
runs out. Over the whole sky arches the Milky Way, the Field of Stars that gave Compostela its name:
a band of pale glass thick with stars, leaded into panes like a rose window's; under it the sky is
blue, above it dark and starry. His nimbus is round his eyes.

Layout: drawn in mm; the builder places it at about k = 1.01. The ground, the road and Compostela
are drawn for that placement (PIN) and follow the figure through follower() if it ever drifts; the
crab is posed in coin mm (MM, for his waist at REF).
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(__file__))
from _nicodemus_crab_common import (Crab, Pose, StarField, blade, crosshatch, dots, extend_ends, follower,  # noqa: E402
                                    hatch, nimbus_regions, nimbus_textures, panes_of, plug_slivers, role_lookup,
                                    stack, star_shape, tidy, wedge)

from medallion_lib import Subject, catmull, flat, polys  # noqa: E402

WAIST, TILT = (19.4, 24.2), 4.0          # his waist; he faces left
HINGE = (22.0, 29.0)                      # the scallop's hinge: the shell stands on its ears, on his near side
FAN_AXIS, FAN_R, FAN_SPREAD = 6.0, 10.4, 56.0   # the scallop: axis (deg clockwise from straight up), radius, half-spread
Y_HOR = 20.2                             # the horizon (mm, for the placement PIN)
PIN = (1.0113, (-1.683, -1.579))         # the builder's placement (k, off) when the scene was laid out
VP = (5.0, Y_HOR)                        # where the road meets the horizon, at Compostela
MW_C, MW_R, MW_CUTS = (17.5, 28.2), (15.0, 18.2), (200, 240, 312, 334)   # the Milky Way's arch
STAFF = ((9.4, 29.4), (11.6, 13.3))      # foot (planted ahead of him), top (leaning back)
REF = (19.4, 24.2)                        # MM below is drawn for his waist at REF
# his limbs, in coin mm (he faces left: forward is -x)
MM = dict(
    big=((16.3, 24.6), (15.9, 25.6), (15.3, 24.7), 188.0, 8.0),
    small=((16.2, 23.7), (15.6, 23.1), (14.9, 22.9), 172.0, 10.0),
    antennae=([(15.0, 21.9), (14.0, 20.3), (13.3, 18.4), (13.0, 16.9), (13.1, 15.9)],
              [(17.4, 21.0), (18.9, 20.0), (20.4, 18.9), (22.2, 18.5), (23.8, 19.2)]),
    stalk_near=[(16.1, 21.4), (15.8, 20.0), (15.5, 18.75)],
    stalk_far=[(17.3, 21.3), (17.8, 19.9), (18.2, 18.45)],
    legs=[[(16.6, 24.9), (15.6, 26.4), (15.3, 28.0), (14.2, 29.6)],
          [(17.8, 25.0), (17.6, 26.9), (17.9, 28.6), (17.4, 30.2)]],
    halo=((16.9, 19.5), 3.1),        # his nimbus: centre (coin mm) and radius
    eye_r=(0.86, 0.8),
)


def scallop(R, spread, n=9, bump=0.055, ear_w=0.32, ear_h=0.17, ring=0.46):
    """The pilgrim's scallop (local: the umbo at the origin, the fan opening up, -y): a fan with straight
    sides from the umbo, nine ribs (a scalloped margin), and two square ears either side of the umbo on
    a straight hinge line. Returns its outline, the rib leads (from the inner ring out), the inner ring,
    the lead up its axis, and the leads between the ears and the fan."""
    th0, th1 = np.radians(-90 - spread), np.radians(-90 + spread)
    edges = np.linspace(th0, th1, n + 1)
    pts = []
    for i in range(n):
        a, b = edges[i], edges[i + 1]
        for t in np.linspace(0, 1, 16, endpoint=False):
            th = a + (b - a) * t
            r = R * (1 - bump * (1 - np.sin(np.pi * t)))
            pts.append((r * np.cos(th), r * np.sin(th)))
    pts.append((R * np.cos(th1), R * np.sin(th1)))
    fan = Polygon([(0, 0)] + pts).buffer(0)
    ew, eh = ear_w * R, ear_h * R
    ears = Polygon([(-ew, 0.0), (-ew * 0.96, -eh), (ew * 0.96, -eh), (ew, 0.0)]).buffer(0)
    sil = unary_union([fan, ears]).buffer(0.02 * R, join_style=1).buffer(-0.02 * R, join_style=1)
    rr = ring * R
    ribs = [LineString([(rr * np.cos(e), rr * np.sin(e)), (1.2 * R * np.cos(e), 1.2 * R * np.sin(e))])
            for e in edges[1:-1]]
    ringl = LineString([(rr * np.cos(t), rr * np.sin(t)) for t in np.linspace(th0 - 0.3, th1 + 0.3, 80)])
    axis = LineString([(0, 0.2), (0, -rr * 0.995)])           # ends on the ring
    sides = [LineString([(0, 0.05), (R * 0.5 * np.cos(e), R * 0.5 * np.sin(e))]) for e in (th0, th1)]
    return {"sil": sil, "fan": fan, "ears": ears, "ribs": ribs, "ring": ringl, "axis": axis, "sides": sides,
            "edges": edges, "rr": rr}


def gourd_shape():
    """A pilgrim's calabash (local: the stopper's top at the origin, hanging down): a small upper
    bulb, a pinched waist where the cord is tied, a big lower bulb."""
    stopper = box(-0.22, 0.0, 0.22, 0.45)
    top = Point(0, 1.05).buffer(0.62, 32)
    waist = box(-0.3, 1.3, 0.3, 1.9)
    body = Point(0, 2.65).buffer(1.02, 32)
    return unary_union([stopper, top, waist, body]).buffer(0.1).buffer(-0.1)


def build(style):
    P = Pose(WAIST, angle=TILT, s=1.0, mirror=True)
    dv = np.array(WAIST) - np.array(REF)
    loc = lambda pts: [P.inv(np.asarray(p) + dv) for p in pts]

    def claw_ang(wrist, deg):
        """A claw direction on the coin (deg, y down) -> his local frame."""
        w = np.asarray(wrist, float) + dv
        d = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        a, b = np.array(P.inv(w)), np.array(P.inv(w + d))
        return np.degrees(np.arctan2(*(b - a)[::-1]))

    cfg = {"big": tuple(loc(MM["big"][:3])) + (claw_ang(MM["big"][2], MM["big"][3]), MM["big"][4]),
           "small": tuple(loc(MM["small"][:3])) + (claw_ang(MM["small"][2], MM["small"][3]), MM["small"][4]),
           "antennae": tuple(loc(a) for a in MM["antennae"]),
           "stalk_near": loc(MM["stalk_near"]), "stalk_far": loc(MM["stalk_far"]),
           "legs": [loc(l) for l in MM["legs"]],
           "halo": (P.inv(np.asarray(MM["halo"][0]) + dv), MM["halo"][1]), "eye_r": MM["eye_r"],
           "look": (0.3, -0.12)}
    C = Crab(P, **cfg)

    # the scallop, standing on its hinge on his near side, the fan up and back behind him
    S = scallop(FAN_R, FAN_SPREAD)
    SP = lambda g: affinity.translate(affinity.rotate(g, FAN_AXIS, origin=(0, 0)), *HINGE)
    shell = SP(S["sil"])
    fan_leads = [SP(l) for l in S["ribs"] + [S["ring"], S["axis"]] + S["sides"]]
    hinge_pt = np.array(HINGE)

    def fan_key(pt):
        return np.arctan2(pt.y - hinge_pt[1], pt.x - hinge_pt[0])

    rr = S["rr"]
    ears = SP(S["ears"]).difference(SP(S["fan"]))
    zones = [Point(*HINGE).buffer(rr, 64), Point(*HINGE).buffer(FAN_R * 1.2, 64).difference(Point(*HINGE).buffer(rr, 64))]
    fan_roles = panes_of(shell.difference(ears), fan_leads, zones, ["rib_a", "rib_b"], key=fan_key)
    fan_roles += [(e.buffer(0.04), "ear") for e in polys(ears) if e.area > 0.2]
    fan_role = role_lookup(fan_roles, "rib_a")

    # the staff and the gourd
    (fx, fy), (tx, ty) = STAFF
    staff = blade([(fx, fy), (tx, ty)], [0.95, 0.85])
    knob = Point(tx, ty).buffer(0.5, 24)
    G = gourd_shape()
    gourd_at = (tx - 1.0, ty + 0.75)           # hanging against the staff from a short tie under the knob
    gourd = affinity.translate(affinity.scale(G, 0.9, 0.9, origin=(0, 0)), *gourd_at)
    cord = blade([(tx - 0.1, ty + 0.5), (gourd_at[0] + 0.1, gourd_at[1] + 0.1)], [0.3, 0.3])
    gourd_waist = LineString([(gourd_at[0] - 1.5, gourd_at[1] + 1.46), (gourd_at[0] + 1.5, gourd_at[1] + 1.46)])

    layers = []
    for k in ("dactyl", "pollex", "palm"):
        layers.append({"poly": C.big[k], "role": "claw"})
    for k in ("dactyl", "pollex"):
        layers.append({"poly": C.small[k], "role": "claw"})
    layers.append({"poly": cord, "role": "dark"})
    layers.append({"poly": staff, "role": "staff"})
    layers.append({"poly": knob, "role": "dark"})
    layers.append({"poly": gourd, "role": "gourd", "leads": [gourd_waist]})
    layers.append({"poly": C.big["carpus"], "role": "red"})
    layers.append({"poly": C.big["merus"], "role": "red"})
    for k in ("palm", "carpus", "merus"):
        layers.append({"poly": C.small[k], "role": "claw"})
    for lg in C.legs:
        layers.append({"poly": lg["poly"], "role": lg["role"], "leads": lg["joints"]})
    layers.append({"poly": C.bulb_near, "role": "clear"})
    layers.append({"poly": C.bulb_far, "role": "clear"})
    layers.append({"poly": C.stalk_near, "role": "stalk"})
    layers.append({"poly": C.stalk_far, "role": "stalk"})
    for a in C.antennae:
        layers.append({"poly": a, "role": "dark"})
    layers.append({"poly": shell, "role": fan_role, "leads": fan_leads})
    layers.append({"poly": C.carapace, "role": "shield"})
    parts, leads, role = stack(layers)
    # tidy the figure for etching: fill the pockets of sky shut in between its parts, run lead ends on to
    # the outline, then fill with lead any piece of glass too small to etch
    _, pockets = plug_slivers(parts, leads, k=1.01, style=style)
    parts += pockets
    leads = extend_ends(leads, parts)
    plugs, more = plug_slivers(parts, leads, k=1.01, style=style)
    parts += more
    leads += plugs

    def role_of(pt, pane):
        return role(pt) or "clear"

    # ---------------- the scene (mm) ----------------
    def scenery(ctx, fr):
        hc = np.asarray(fr["hole_c"])
        big = 60
        regs = [{"poly": Point(*hc).buffer(40), "role": "night"}]
        # the Milky Way: a band of stars arching over the whole sky, from behind Compostela on
        # the left horizon to the hills on the right; cut into a few panes like a rose window
        mw_c = np.array(MW_C)
        t = np.linspace(np.radians(180), np.radians(360), 160)
        wob = lambda tt, ph: 0.4 * np.sin(6 * tt + ph) + 0.22 * np.sin(13 * tt + 2 * ph)
        outer = [tuple(mw_c + (MW_R[1] + wob(a, 0.0)) * np.array([np.cos(a), np.sin(a)])) for a in t]
        inner = [tuple(mw_c + (MW_R[0] + wob(a, 1.7)) * np.array([np.cos(a), np.sin(a)])) for a in t[::-1]]
        band = Polygon(outer + inner).buffer(0)
        regs.append({"poly": Point(*mw_c).buffer(MW_R[0] + 0.3, 128), "role": "night_low"})
        # its panes: the band cut by rays from the arch's centre (separate regions, so tidy sees the cuts)
        edges = [170.0] + list(MW_CUTS) + [370.0]
        for a0, a1 in zip(edges[:-1], edges[1:]):
            regs.append({"poly": band.intersection(wedge(mw_c, a0, a1, R=30)), "role": "milky"})
        # far hills, then the fields, the road and the verge (they stay in register with him)
        F = follower(ctx, *PIN)
        hills = Polygon(catmull([(-2, Y_HOR - 0.6), (3, Y_HOR - 1.5), (9, Y_HOR - 0.8), (14, Y_HOR - 1.8),
                                     (20, Y_HOR - 1.0), (26, Y_HOR - 1.9), (31, Y_HOR - 1.1), (37, Y_HOR - 1.7)], n=10).tolist()
                        + [(37, Y_HOR + 0.1), (-2, Y_HOR + 0.1)]).buffer(0)
        regs.append({"poly": F(hills), "role": "hills"})
        regs.append({"poly": F(box(-big, Y_HOR, big, big)), "role": "field"})
        road = Polygon([VP, (VP[0] + 0.5, Y_HOR), (31.0, 34.0), (6.0, 34.0)]).buffer(0)
        regs.append({"poly": F(road), "role": "road"})
        # Compostela: the cathedral's two towers and the facade between them, on the horizon
        regs.append({"poly": F(cathedral()), "role": "towers"})
        # his nimbus, painted on top of the sky (the halo is ours, not the builder's: see nimbus_regions)
        regs += nimbus_regions(ctx.Tp(C.halo[0]), C.halo[1] * ctx.k)
        return tidy(regs, fr["avail"], keep=("towers", "nimbus", "nimbus_rim"))

    def cathedral():
        """The west front of Santiago, small on the horizon: two towers (a square shaft, a narrower
        belfry, a little dome and a spire) with the lower facade between them."""
        yb = Y_HOR + 0.2
        parts_ = []
        tw = 1.1
        for xl in (3.9, 5.9):
            parts_.append(box(xl, yb - 3.4, xl + tw, yb))
            parts_.append(box(xl + 0.15, yb - 4.3, xl + tw - 0.15, yb - 3.35))
            parts_.append(Point(xl + tw / 2, yb - 4.3).buffer(0.42, 24).intersection(box(0, 0, 40, yb - 4.25)))
            parts_.append(Polygon([(xl + tw / 2 - 0.18, yb - 4.6), (xl + tw / 2, yb - 5.6), (xl + tw / 2 + 0.18, yb - 4.6)]))
        parts_.append(box(3.9 + tw - 0.05, yb - 2.3, 5.95, yb))
        return unary_union(parts_).buffer(0.05).buffer(-0.05)

    stars = StarField(seed=5, gap=1.7, sizes=(0.0, 0.38), p=(0.6, 0.4))

    def growth_arcs(pane, ctx, pitch):
        """Concentric growth lines round the hinge, as on a real scallop."""
        reg = pane.buffer(-0.09)
        hc = Point(*ctx.Tp(HINGE))
        out = []
        for r in np.arange(1.0, FAN_R * ctx.k + 1, pitch):
            out += flat(hc.buffer(r, 128).exterior.intersection(reg))
        return [l for l in out if l.length > 0.15]

    mw_rng = np.random.default_rng(3)

    def milky(pane, ctx):
        """The Field of Stars: pale glass thick with tiny stars, and a few bright ones."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        out, holes = [], []
        for _ in range(int(pane.area * 0.25) + 2):
            q = np.array([mw_rng.uniform(x0, x1), mw_rng.uniform(y0, y1)])
            st = star_shape(q, 0.45)
            if pane.buffer(-0.3).contains(st) and all(np.hypot(*(q - o)) > 1.5 for o in big_stars):
                big_stars.append(q)
                out.append(LineString(st.exterior.coords))
                holes.append(st.buffer(0.25))
        cut = unary_union(holes) if holes else None
        for j, y in enumerate(np.arange(y0 + 0.12, y1, 0.27)):
            for x in np.arange(x0 + (0.15 if j % 2 else 0), x1, 0.3):
                q = Point(x + mw_rng.uniform(-0.1, 0.1), y + mw_rng.uniform(-0.1, 0.1))
                if reg.contains(q) and (cut is None or not cut.contains(q)) and mw_rng.uniform() < 0.55:
                    out.append(LineString(q.buffer(0.04, 6).exterior.coords))
        return out

    big_stars = []

    def road(pane, ctx):
        """The camino: worn flagstones in rows that grow toward us, their joints staggered."""
        reg = pane.buffer(-0.1)
        out = []
        y, step, j = Y_HOR + 0.35, 0.32, 0
        while y < 34:
            y1 = y + step
            out += flat(LineString([(-5, y), (40, y)]).intersection(reg))
            w = step * 2.2
            x = VP[0] - 10 + (w / 2 if j % 2 else 0)
            while x < 40:
                out += flat(LineString([(x, y + 0.08), (x, y1 - 0.08)]).intersection(reg))
                x += w
            y, step, j = y1, step * 1.2, j + 1
        return [l for l in out if l.length > 0.15]

    return Subject(
        name="nicodemus-crab-camino",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=C.eyes,
        halo=None,
        avoid=C.ant_lines + C.stalk_lines,
        scenery=scenery,
        sky_rays=0,
        textures={**nimbus_textures(lambda c: c.Tp(C.halo[0]), C.halo[1]),
                  "claw": lambda p, c: dots(p.buffer(-0.2), 0.7, 0.12),
                  "shield": lambda p, c: hatch(p.buffer(-0.08).difference(
                      p.difference(affinity.translate(p, -0.55, 0.7)).buffer(0.05)), 0.38, 90),
                  "leg": lambda p, c: hatch(p.buffer(-0.08), 0.42, 90),
                  "leg_band": lambda p, c: [], "stalk": lambda p, c: [],
                  "rib_a": lambda p, c: growth_arcs(p, c, 0.34),
                  "rib_b": lambda p, c: growth_arcs(p, c, 0.9) + dots(p.buffer(-0.15), 0.55, 0.08),
                  "ear": lambda p, c: hatch(p.buffer(-0.08), 0.36, -45 + FAN_AXIS),
                  "staff": lambda p, c: [], "gourd": lambda p, c: dots(p.buffer(-0.15), 0.5, 0.08),
                  "night": lambda p, c: stars.paint(p, lambda r: crosshatch(r, 0.34)),
                  "night_low": lambda p, c: stars.paint(p, lambda r: hatch(r, 0.42, 0)),
                  "milky": milky, "hills": lambda p, c: crosshatch(p.buffer(-0.08), 0.32),
                  "field": lambda p, c: hatch(p.buffer(-0.08), 0.42, 45),      # green fields
                  "road": road, "towers": lambda p, c: hatch(p.buffer(-0.08), 0.3, 90)},
    )

