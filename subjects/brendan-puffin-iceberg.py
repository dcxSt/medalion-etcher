"""Brendan the Puffin - the crystal pillar (reverse of brendan-puffin).

Later in the voyage the monks found a pillar of crystal standing in the open sea, so tall they could
hardly see its top, and sailed in through an opening in it. Brendan is said to have stood admiring
the light for three days.

Night on the North Atlantic. The curragh runs in from the left, its square sail with the cross
filled by the wind; Brendan stands haloed on the level foredeck at the bow, orange feet on the
gunwale, his great striped bill raised toward the crystal pillar that towers up behind him on the
right: a spire of faceted ice, its planes lit on the left and in shadow on the right, a sparkle on
its face and an arch worn through its foot at the waterline just ahead of him, with the night sky
showing through. Light streams out from its summit in alternate shafts across the starry sky; a
calm sea below.

The puffin comes from _brendan_puffin_common.py (the front uses the same bird). Design units are
millimetres on the medallion, pinned at ~1:1: the subject (Brendan, the hull, the mast, yard and
sail) touches the frame at three points only - the yard's top corner at the collar, the stern and
the stem at the ring - so the builder cannot scale it up, and Brendan's head stays clear of the
collar. The pillar, the sea and the sky are scenery drawn with ctx.T. Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _brendan_puffin_common import catmull, fan_angles, place, puffin, sea_dashes  # noqa: E402
from shapely.ops import polylabel  # noqa: E402

from medallion_lib import Subject, tex_dots, tex_hatch  # noqa: E402


def polylabel_pt(g):
    g = g if g.geom_type == "Polygon" else max(g.geoms, key=lambda p: p.area)
    return polylabel(g, 0.01).coords[0]


PUF = dict(mirror=False, s=0.80, dx=23.75, dy=27.54)    # Brendan standing on the bow, facing the pillar
TILT = 8.0
Y_H = 23.0                     # the horizon (level)
Y_P = 24.4                     # the pillar's waterline, a little nearer than the horizon
SUMMIT = (27.6, 5.6)           # the pillar's sharp top: its light fans out from here across the night sky
MX, Y_YARD, Y_FOOT, W = 9.4, 15.0, 24.6, 7.0            # mast x, yard, foot of the sail, sail width


def hull_shape():
    """The curragh's hull (mm): a long crescent, the stern rising to a point at the ring on the left, a short level
    foredeck where Brendan stands, the stem sweeping up to a point at the ring on the right, the rockered keel clear
    of the bottom."""
    sheer = catmull([(4.62, 24.5), (6.4, 26.2), (9.5, 27.3), (13.5, 27.85), (18.0, 28.0), (21.0, 27.75),
                     (25.4, 27.6), (27.6, 27.05), (28.9, 26.2), (29.82, 25.4)], n=12)
    keel = catmull([(29.82, 25.4), (28.95, 26.35), (27.6, 27.65), (25.8, 28.8), (23.3, 29.75), (19.6, 30.3), (14.6, 30.3),
                    (10.6, 29.55), (7.85, 28.1), (5.95, 26.3), (4.62, 24.5)], n=12)
    hull = Polygon(np.vstack([sheer, keel[1:]])).buffer(0)
    return hull.buffer(0.12, join_style="round").buffer(-0.12, join_style="round"), LineString(sheer)


def rig_shape():
    """The mast, the yard and the square sail with its cross (mm), in the left shoulder; the yard's top corner by the
    collar is one of the three points that pin the layout (with the stern and the bow at the ring)."""
    mast = Polygon([(MX - 0.2, 27.6), (MX + 0.2, 27.6), (MX + 0.2, Y_YARD - 1.1), (MX - 0.2, Y_YARD - 1.1)])   # masthead above
    yard = Polygon([(MX - W / 2 - 0.35, Y_YARD - 0.22), (MX + W / 2, Y_YARD - 0.22),
                    (MX + W / 2, Y_YARD + 0.22), (MX - W / 2 - 0.35, Y_YARD + 0.22)])
    # a square sail spread by the yard, its straight sides flaring a little toward a foot that bellies down in the wind
    sail = Polygon(np.vstack([[(MX - W / 2, Y_YARD), (MX + W / 2, Y_YARD), (MX + W / 2 + 0.35, Y_FOOT)],
                              catmull([(MX + W / 2 + 0.35, Y_FOOT), (MX, Y_FOOT + 0.9), (MX - W / 2 - 0.35, Y_FOOT)], n=10)[1:]])).buffer(0)
    cw, ch, arm = W * 0.62, (Y_FOOT - Y_YARD) * 0.74, 1.15
    cy0 = Y_YARD + (Y_FOOT - Y_YARD - ch) / 2 + 0.2
    cross = unary_union([Polygon([(MX - arm / 2, cy0), (MX + arm / 2, cy0), (MX + arm / 2, cy0 + ch), (MX - arm / 2, cy0 + ch)]),
                         Polygon([(MX - cw / 2, cy0 + ch * 0.27), (MX + cw / 2, cy0 + ch * 0.27),
                                  (MX + cw / 2, cy0 + ch * 0.27 + arm), (MX - cw / 2, cy0 + ch * 0.27 + arm)])])
    return dict(mast=mast, yard=yard, sail=sail, cross=cross)


def pillar():
    """The crystal pillar (mm): a tall spire of faceted ice rising from the sea behind the bow to a sharp summit under
    the ring, all straight edges; four planes split by ridges from the summit, and an arch worn through its foot at the
    waterline, just ahead of Brendan's chest (the night sky shows through it)."""
    sx, sy = SUMMIT
    out = Polygon([(23.8, Y_P), (24.3, 20.0), (24.7, 16.6), (25.1, 12.6), (26.1, 8.6), (sx, sy),
                   (28.7, 7.9), (29.7, 10.0), (30.6, 13.2), (32.2, 16.0), (34.0, Y_P)]).buffer(0)
    arch = Polygon([(27.75, Y_P + 0.6), (27.8, 22.0), (28.2, 20.6), (28.9, 19.7), (29.6, 19.6), (30.3, 20.4),
                    (30.8, 21.8), (30.9, Y_P + 0.6)]).buffer(0)
    # (each ridge runs on to the arch or behind Brendan, so it ends cleanly on another edge)
    ridges = [LineString([(sx, sy), (26.75, 10.6), (26.05, 15.0), (25.6, 19.0), (25.4, Y_P + 0.5)]),
              LineString([(sx, sy), (28.3, 11.0), (28.8, 15.0), (29.25, 20.2)]),
              LineString([(sx, sy), (29.2, 8.8), (30.2, 12.8), (30.75, 16.8), (30.6, 22.5)])]
    return out, arch, ridges


def star(c, r, r_in=0.3):
    """A four-pointed sparkle (mm)."""
    pts = []
    for i in range(8):
        a = np.radians(-90 + 45 * i)
        rr = r if i % 2 == 0 else r * r_in
        pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
    return Polygon(pts)


def build(style):
    P = puffin(TILT)
    P = {k: place(v, **PUF) for k, v in P.items()}
    Z, M = P["zones"], P["marks"]
    hull, sheer = hull_shape()
    RIG = rig_shape()
    pil, arch, ridges = pillar()

    parts = P["parts"] + [hull, RIG["mast"], RIG["yard"], RIG["sail"]]
    leads = P["leads"] + [hull.exterior.difference(P["sil"].buffer(-0.02)), RIG["sail"].exterior, RIG["cross"].exterior]

    def role_of(pt, pane):
        if Z["feet"].buffer(0.03).contains(pt):
            return "red"
        if Z["tail"].buffer(0.03).contains(pt):
            return "dark"
        if hull.buffer(0.03).contains(pt):
            return "hide"
        if RIG["cross"].buffer(0.03).contains(pt):
            return "red"
        if RIG["sail"].buffer(0.05).contains(pt):
            return "sail"
        if Z["gold"].buffer(0.03).contains(pt):
            return "clear"                   # the pale ridge across the beak: bright glass
        for k in ("blue", "red"):
            if Z[k].buffer(0.03).contains(pt):
                return "beak_" + k
        if Z["cap"].buffer(0.03).contains(pt) or Z["collar"].buffer(0.03).contains(pt):
            return "dark"
        if Z["face"].buffer(0.03).contains(pt):
            return "clear"
        if Z["back"].buffer(0.03).contains(pt):
            return "wing"
        return "breast"

    def scenery(ctx, fr):
        T = ctx.T
        big = 80
        ground = [{"poly": T(Polygon([(-big, Y_H), (big, Y_H), (big, big), (-big, big)])), "role": "sea"}]
        # the pillar: four planes split by ridges from the summit, lit on the left, in shadow on the right

        def side(r, d):
            return Polygon([(d * big, -big)] + [tuple(c) for c in r.coords] + [(r.coords[-1][0], big), (d * big, big)]).buffer(0)
        body = pil.difference(arch)
        p1 = body.intersection(side(ridges[0], -1))
        p4 = body.intersection(side(ridges[2], 1))
        rest = body.difference(p1).difference(p4)
        p2 = rest.intersection(side(ridges[1], -1))
        p3 = rest.difference(p2)
        ground.append({"poly": T(p1), "role": "ice_lit"})
        ground.append({"poly": T(p2), "role": "ice_glint"})
        ground.append({"poly": T(p3), "role": "ice_mid"})
        ground.append({"poly": T(p4), "role": "ice_shadow"})
        # the light: from the pillar's summit, rays fan out across the night sky
        sky = fr["avail"].difference(unary_union([g["poly"] for g in ground]))
        top = ctx.Tp([SUMMIT])[0]
        A = fan_angles(sky, top, 101.5, 215.0, w_min=8.0, w_max=14.0, step=0.5)
        regs = [{"poly": Point(*fr["c0"]).buffer(20), "role": "night"}]
        for i, (a0, a1) in enumerate(zip(A[:-1], A[1:])):
            pts = [tuple(top)] + [tuple(top + 60 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                  for a in np.linspace(a0, a1, 6)]
            regs.append({"poly": Polygon(pts), "role": "beam" if i % 2 == 0 else "night"})
        return regs + ground

    def sea(pane, ctx):
        return sea_dashes(pane)

    def beam(pane, ctx):
        """The pillar's light: fine streaks radiating from its summit."""
        reg = pane.buffer(-0.12)
        c = ctx.Tp([SUMMIT])[0]
        return [LineString([c, c + 50 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.radians(np.arange(0, 360, 1.3))]

    def ice_glint(pane, ctx):
        """A bright plane with a sparkle on it."""
        reg = pane.buffer(-0.2)
        c = np.array(polylabel_pt(reg))
        st = star(c, 0.75)
        return [st.exterior] if reg.contains(st) else []

    def night(pane, ctx):
        """Night sky: close blue hatching, with a star or two where there is room."""
        reg = pane.buffer(-0.25)
        out_star = []
        x0, y0, x1, y1 = reg.bounds if not reg.is_empty else (0, 0, 0, 0)
        rng = np.random.default_rng(int(abs(x0 * 13 + y0 * 7)))
        cut = Polygon()
        for _ in range(40):
            if len(out_star) >= max(1, int(pane.area / 9)):
                break
            c = (rng.uniform(x0, x1), rng.uniform(y0, y1))
            st = star(c, 0.55)
            if reg.contains(st.buffer(0.15)) and (cut.is_empty or st.distance(cut) > 1.6):
                out_star.append(st)
                cut = cut.union(st)
        hatch_reg = pane.difference(cut.buffer(0.22, join_style="mitre")) if out_star else pane
        return [s_.exterior for s_ in out_star] + tex_hatch(hatch_reg, 0.34, 0)

    def ice_mid(pane, ctx):
        return tex_hatch(pane, 0.6, -60)

    def ice_shadow(pane, ctx):
        return tex_hatch(pane, 0.36, -60)

    def hide(pane, ctx):
        reg = pane.buffer(-0.1)
        sh = np.asarray(ctx.T(sheer).coords)
        return [LineString(sh + [0, d]).intersection(reg) for d in np.arange(0.4, 5.0, 0.42)]

    def sail(pane, ctx):
        """Sailcloth filled by the wind: the seams between the cloths sag into shallow curves."""
        reg = pane.buffer(-0.12)
        x0, x1 = MX - W / 2 - 1, MX + W / 2 + 1
        xs = np.linspace(x0, x1, 30)
        out = []
        for y in np.arange(Y_YARD + 0.8, Y_FOOT + 1.2, 0.85):
            sag = 0.35 * (1 - ((xs - MX) / (W / 2 + 1)) ** 2)
            out.append(LineString(ctx.Tp(np.c_[xs, y + sag])).intersection(reg))
        return out

    def wing(pane, ctx):
        return tex_hatch(pane, 0.36, 45) + tex_hatch(pane, 0.36, -45)

    return Subject(
        name="brendan-puffin-iceberg",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=[M["eye"]],
        details=M["details"] + [LineString([(MX - W / 2 + 0.1, Y_FOOT - 0.05), (5.9, 26.15)]),          # the sheets,
                                LineString([(MX + W / 2 + 0.25, Y_FOOT), (15.2, 27.85)])],              # down to the hull
        halo=(M["halo_c"], 3.85),
        scenery=scenery,
        sky_rays=0,
        textures={"sea": sea, "night": night, "ice_lit": lambda p, c: [], "ice_mid": ice_mid, "ice_shadow": ice_shadow,
                  "hide": hide, "sail": sail, "wing": wing, "beam": beam, "ice_glint": ice_glint, "breast": lambda p, c: [],
                  "beak_blue": lambda p, c: tex_dots(p, 0.5, 0.09, inset=0.15),          # the plate: gold dots
                  "beak_red": lambda p, c: tex_hatch(p, 0.3, 90)},                        # the outer bill: red
    )
