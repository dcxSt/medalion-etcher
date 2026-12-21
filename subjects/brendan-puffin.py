"""Brendan the Puffin - Easter on the whale's back (Voyage of Saint Brendan).

On Easter morning the monks landed on a small bare island, drew their leather boat up on it and lit
a fire to cook. Brendan the puffin was the first to point out that the island was moving. It was
a whale.

The whale lies across the bottom of the window, its dark back the "island", the sea lapping at its
belly. Brendan stands haloed on its nose on the left, a big round-headed puffin with his great
striped bill, looking at what he has noticed: right below him a great white eye has just opened
above a long grin, and behind it the
blowhole is spouting, the jet arching over and dripping onto the monks' cooking fire on the whale's
back. On the right the curragh is drawn up on the whale, its square sail with the cross standing
in the right shoulder. Easter-morning light fans down from the hole.

The puffin and the curragh come from _brendan_puffin_common.py (the reverse uses the same ones).
Design units are millimetres on the medallion, pinned at ~1:1: the subject (Brendan, the fire,
the curragh) touches the frame at three points only - the top corner of the yard at the collar, the
curragh's stern at the ring, the tip of Brendan's tail at the ring - so the builder cannot scale it
up, and Brendan's head stays clear of the collar. The whale, the spout, the sea and the sky are
scenery drawn with ctx.T. Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _brendan_puffin_common import (blade, catmull, curragh, curve, fan_angles, place, puffin,  # noqa: E402
                                    sea_dashes, smooth)

from medallion_lib import Subject, tex_dots, tex_hatch  # noqa: E402

Y_S = 29.2                     # the sea's surface (level, in front of the whale's belly)
PUF = dict(mirror=False, s=0.76, dx=8.6, dy=26.4)       # Brendan: facing right, standing on the whale's nose
TILT = -6.0
BOAT = dict(mirror=True, s=1.0, dx=26.7, dy=25.75)      # the curragh, bow to the left, drawn up on the whale's back
BLOW = (16.25, 25.2)           # the blowhole
EYE = (14.65, 26.55)           # the whale's eye, just opened, right in front of Brendan's toes
# drops falling from the spout onto the fire, one from the lick of spray, one flung up over the top
DROPS = [((BLOW[0] + dx, BLOW[1] + dy), r) for dx, dy, r in
         ((3.95, -4.05, 0.24), (4.15, -3.2, 0.2), (3.35, -3.55, 0.18), (-1.95, -4.0, 0.2),
          (1.6, -6.95, 0.19))]
FX, FY = 20.4, 24.55           # the middle of the cooking fire, on the whale's back


MOUTH = [(7.7, 27.6), (9.2, 28.0), (11.0, 28.15), (12.8, 28.0), (14.6, 27.65), (16.0, 27.15), (17.2, 26.55)]   # the grin, snout -> head line


def whale_parts():
    """The whale (mm), facing left and filling the bottom of the window: the big blunt head on the left (Brendan
    stands on its nose), the back running right past the blowhole and the fire, down to the tail stock, which
    dives behind the curragh; its belly is under the water. Returns (whole whale, back curve)."""
    pts = catmull([(7.55, 27.5), (7.75, 26.95), (8.5, 26.45), (10.5, 26.35), (13.0, 26.0), (15.3, 25.45),
                   (17.3, 24.95), (19.5, 24.6), (21.6, 24.5), (23.8, 24.6), (25.8, 25.0), (27.6, 25.7),
                   (29.2, 26.7), (30.4, 28.2), (29.6, 29.4), (27.4, 29.9), (24.5, 30.55), (21.0, 30.95),
                   (17.0, 30.9), (13.4, 30.4), (10.4, 29.55), (8.6, 28.6)], closed=True, n=12)
    whale = Polygon(pts).buffer(0)
    back = catmull([(7.75, 26.95), (8.5, 26.45), (10.5, 26.35), (13.0, 26.0), (15.3, 25.45), (17.3, 24.95),
                    (19.5, 24.6), (21.6, 24.5), (23.8, 24.6), (25.8, 25.0), (27.6, 25.7), (29.2, 26.7)], n=12)
    return whale, back


SPOUT_MAIN = [(0.0, 0.3), (-0.05, -2.2), (0.15, -4.3), (0.9, -5.6), (2.0, -6.1), (3.05, -5.75), (3.65, -4.95)]
SPOUT_BACK = [(0.05, -4.1), (-0.55, -5.0), (-1.25, -5.2), (-1.7, -4.75)]


def fire():
    """The monks' cooking fire: a heap of logs, three flames (mm)."""
    logs = smooth([(FX - 1.45, FY - 0.3), (FX + 1.45, FY - 0.3), (FX + 1.6, FY + 0.15), (FX + 1.3, FY + 0.5),
                   (FX - 1.3, FY + 0.5), (FX - 1.6, FY + 0.15)], n=6)
    flames = unary_union([
        blade([(FX - 0.05, FY - 0.25), (FX + 0.25, FY - 1.5), (FX - 0.2, FY - 2.65), (FX + 0.2, FY - 3.7)], [1.45, 1.25, 0.8, 0.0]),
        blade([(FX - 0.8, FY - 0.2), (FX - 0.95, FY - 1.15), (FX - 1.35, FY - 2.0)], [0.95, 0.75, 0.0]),
        blade([(FX + 0.8, FY - 0.2), (FX + 0.95, FY - 1.15), (FX + 1.35, FY - 2.0)], [0.95, 0.75, 0.0])])
    return logs, flames


def build(style):
    P = puffin(TILT)
    P = {k: place(v, **PUF) for k, v in P.items()}
    Z, M = P["zones"], P["marks"]

    whale_poly, back_pts = whale_parts()
    B = curragh(length=7.0, depth=1.55, mast_h=10.8, sail_w=6.2, sail_h=9.0, bow_right=False, yard_over=0.0)
    B = {k: place(v, **BOAT) if k not in ("mast_x", "y_yard", "y_foot") else v for k, v in B.items()}
    hull = B["hull"]

    logs, flames = fire()
    fire_all = unary_union([logs, flames]).buffer(0.05).buffer(-0.05)

    parts = P["parts"] + [hull, B["rig"], B["sail"], fire_all]
    leads = P["leads"] + [B["sail"].exterior, B["cross"].exterior,
                          flames.boundary, logs.boundary]

    def role_of(pt, pane):
        if fire_all.buffer(0.05).contains(pt):
            return "flame" if flames.buffer(0.03).contains(pt) else "wood"
        if B["cross"].buffer(0.03).contains(pt):
            return "red"
        if B["sail"].buffer(0.05).contains(pt):
            return "sail"
        if hull.buffer(0.05).contains(pt):
            return "hide"
        if Z["feet"].buffer(0.03).contains(pt):
            return "red"
        if Z["tail"].buffer(0.03).contains(pt):
            return "dark"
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

    # ---------------- scenery (design mm -> medallion mm through ctx.T) ----------------
    def scenery(ctx, fr):
        T = ctx.T
        hc = np.array(fr["hole_c"])
        big = 80
        ground = []
        # the whale: its back is the island; a long grin from the snout back to the line behind its head, the
        # lighter grooved throat under it, and the eye just above the grin
        head_line = curve([(18.4, 24.62), (17.65, 25.6), (17.05, 26.75), (16.6, 28.0), (16.35, 29.6)], n=10)
        grin = curve(MOUTH, n=10)
        jaw = Polygon(list(grin.coords) + [(17.0, 26.8), (16.6, 31), (4, 31), (4, MOUTH[0][1])]).buffer(0)
        jaw = jaw.intersection(Polygon(list(head_line.coords) + [(16.35, 31), (0, 31), (0, 20), (18.4, 20)]).buffer(0))
        ground.append({"poly": T(whale_poly), "role": "whale", "leads": [T(head_line)]})
        ground.append({"poly": T(whale_poly.intersection(jaw)), "role": "jaw"})
        # the eye, just opened: a white almond in the dark hide, the pupil rolled up under the lid
        ex, ey = EYE
        eye_white = Polygon(np.vstack([catmull([(ex - 1.1, ey + 0.05), (ex, ey - 0.68), (ex + 1.1, ey + 0.05)], n=10),
                                       catmull([(ex + 1.1, ey + 0.05), (ex, ey + 0.6), (ex - 1.1, ey + 0.05)], n=10)[1:]])).buffer(0)
        ground.append({"poly": T(eye_white), "role": "clear"})
        # the sea in front of the whale's belly: a level waterline with a row of small crests
        xs = np.arange(-20, 60, 0.05)
        crest = Y_S - 0.38 * np.abs(np.sin(np.pi * (xs - 0.4) / 1.9)) ** 0.8
        ground.append({"poly": T(Polygon(list(zip(xs, crest)) + [(60, big), (-20, big)]).buffer(0)), "role": "sea"})
        # the spout: a jet from the blowhole that leans over and arches across toward the fire, thinning to a point
        # and breaking into drops over the flames; a short lick of spray curls back the other way
        bx, by = BLOW
        main = blade([(bx + x, by + y) for x, y in SPOUT_MAIN], [1.1, 1.0, 1.05, 1.05, 0.95, 0.65, 0.0], n=10)
        back = blade([(bx + x, by + y) for x, y in SPOUT_BACK], [0.95, 0.85, 0.55, 0.0], n=8)
        spout = unary_union([main, back]).buffer(0.06).buffer(-0.06)
        ground.append({"poly": T(spout), "role": "spray"})
        # Easter-morning light: wedges fanning down from the hole over the sky that is left, angles chosen so that
        # no wedge cuts a sliver
        sky = fr["avail"].difference(unary_union([g["poly"] for g in ground]))
        A = fan_angles(sky, hc, -5.0, 185.0, w_min=11.0, w_max=17.0, step=0.5)
        regs = []
        for i, (a0, a1) in enumerate(zip(A[:-1], A[1:])):
            pts = [tuple(hc)] + [tuple(hc + 60 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                                 for a in np.linspace(a0, a1, 6)]
            regs.append({"poly": Polygon(pts), "role": "glow" if i % 2 == 0 else "dawn"})
        return regs + ground

    # ---------------- textures (mm) ----------------
    def dawn(pane, ctx):
        return tex_hatch(pane, 0.45, 0)

    def glow(pane, ctx):
        """Light from the hole: fine streaks radiating from it."""
        hc = np.asarray(ctx.hole_c)
        reg = pane.buffer(-0.12)
        cx, cy = pane.centroid.coords[0]
        a0 = np.degrees(np.arctan2(cy - hc[1], cx - hc[0]))
        return [LineString([hc, hc + 40 * np.array([np.cos(a), np.sin(a)])]).intersection(reg)
                for a in np.radians(a0 + np.arange(-40, 40.1, 1.5))]

    def sea(pane, ctx):
        return sea_dashes(pane)

    def whale(pane, ctx):
        """Dark whale hide (the 'island'): close lines following its back."""
        reg = pane.buffer(-0.1)
        ref = ctx.Tp(back_pts)
        return [LineString(ref + [0, dy]).intersection(reg) for dy in np.arange(0.3, 6.0, 0.3)]

    def jaw(pane, ctx):
        """The throat under the grin: grooves following it."""
        reg = pane.buffer(-0.12)
        ref = ctx.Tp(catmull(MOUTH, n=10))
        return [LineString(ref + [0, dy]).intersection(reg) for dy in np.arange(0.55, 3.0, 0.62)]

    def spray(pane, ctx):
        """The spout: a flow line running up the jet and over the arch."""
        reg = pane.buffer(-0.2)
        line = LineString(ctx.Tp(catmull([(BLOW[0] + x, BLOW[1] + y) for x, y in SPOUT_MAIN], n=10)))
        return [line.intersection(reg)]

    def flame(pane, ctx):
        reg = pane.buffer(-0.16)
        x0, y0, x1, y1 = pane.bounds
        xm = (x0 + x1) / 2
        return [LineString(catmull([(xm, y1), (xm - 0.08, (y0 + 2 * y1) / 3), (xm + 0.08, (2 * y0 + y1) / 3), (xm, y0)],
                                   n=8)).intersection(reg)]

    def wood(pane, ctx):
        return tex_hatch(pane, 0.3, 0)

    def sail(pane, ctx):
        """Sailcloth: horizontal seams between the cloths (so the red cross, hatched upright, stands out)."""
        return tex_hatch(pane, 0.75, 0)

    def hide(pane, ctx):
        """The leather hull: lines following the sheer."""
        reg = pane.buffer(-0.1)
        sh = np.asarray(B["sheer"].coords)
        return [LineString(sh + [0, d]).intersection(reg) for d in np.arange(0.35, 3.0, 0.4)]

    def wing(pane, ctx):
        """Black back and wing: dark cross-hatching."""
        return tex_hatch(pane, 0.36, 45) + tex_hatch(pane, 0.36, -45)

    def breast(pane, ctx):
        return []

    def beak_blue(pane, ctx):
        """The plate at the base of the bill: gold dots."""
        return tex_dots(pane, 0.5, 0.09, inset=0.15)

    def beak_red(pane, ctx):
        """The red outer bill: close upright hatching, the darkest part of the bill."""
        return tex_hatch(pane, 0.3, 90)

    return Subject(
        name="brendan-puffin",
        parts=parts,
        leads=leads,
        role_of=role_of,
        eyes=[M["eye"], ((EYE[0] + 0.05, EYE[1] - 0.14), 0.4)] + DROPS,
        details=M["details"],
        halo=(M["halo_c"], 3.85),
        scenery=scenery,
        sky_rays=0,
        textures={"dawn": dawn, "glow": glow, "sea": sea, "whale": whale, "flame": flame, "wood": wood,
                  "sail": sail, "hide": hide, "wing": wing, "breast": breast,
                  "beak_blue": beak_blue, "beak_red": beak_red, "spray": spray, "jaw": jaw},
    )
