"""Hippolyta the Horse - the white horse of the Apocalypse (Revelation 19:11). Reverse of the pair (front:
hippolyta-horse).

"And I saw heaven opened, and behold a white horse; and he that sat upon him was called Faithful and True."

The same mare (the shared figure of _hippolyta_horse_common.py), grown white with age as grey horses do,
leaps through the opened heavens, her body tipped up in the leap: the near foreleg reaching out, the far one
tucked up, the hind legs trailing, the mane streaming off her crest in three flame-shaped locks and the tail
flying out behind. She is saddled, and the saddle is empty: her rider is not drawn, only implied by the crown
floating above the saddle and by his banner, a cross-topped staff held aloft above her croup (it does not
touch her: a pole through the saddle made her a carousel horse) with a white-and-red pennant streaming back.
Light pours out of the hole (heaven, opened) in clear rays between bands of starry night, and two clouds of
heaven float by: one beside the hole, one under her outstretched foreleg.

She faces left (the front's mare faces right): everything is drawn facing right and mirrored about the coin's
axis. Design units are mm on the medallion; the clouds are drawn through ctx.T so they follow the builder's
placement, the rays come from the hole itself. The rays' fan is chosen by fan_angles with erode=0.2, so no
ray edge grazes an ear tip or the cross and leaves a crumb. Y points down.
"""
import os
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hippolyta_horse_common import (catmull, clean, dots, fan_angles, flat, hatch, horse,  # noqa: E402
                                     horse_textures, place, tidy, wedge)

from medallion_lib import Subject  # noqa: E402

X0 = 17.5                                      # the coin's axis: everything is drawn facing right, then mirrored
ROT = -7.0                                     # she is leaping: her body tipped nose-up


def M(g):
    return affinity.scale(g, -1, 1, origin=(X0, 0))


def Mp(p):
    return (2 * X0 - p[0], p[1])


def crown(c, k=1.0):
    """A crown with three pearl-tipped points, the middle one tallest. c = middle of the band's foot.
    Returns dict(sil, band, points, pearls)."""
    cv = lambda pts: [(c[0] + x * k, c[1] + y * k) for x, y in pts]
    band = Polygon(catmull(cv([(-1.7, 0.0), (0.0, 0.18), (1.7, 0.0), (1.65, -1.0), (0.0, -1.18), (-1.65, -1.0)]),
                           closed=True, n=8)).buffer(0)
    points = Polygon(cv([(-1.7, -0.85), (-2.05, -2.55), (-0.9, -1.55), (0.0, -2.95), (0.9, -1.55), (2.05, -2.55),
                         (1.7, -0.85)])).buffer(0)
    pearls = [Point(*cv([q])[0]).buffer(0.36 * k, 24) for q in [(-2.05, -2.7), (0.0, -3.15), (2.05, -2.7)]]
    sil = unary_union([band, points] + pearls).buffer(0.08).buffer(-0.08)
    return dict(sil=sil, band=band, points=points, pearls=pearls)


def build(style):
    D = place(horse("gallop", eye="open"), rot=ROT)
    sc = np.array(D["saddle"].centroid.coords[0])

    # ---------------- the banner, held aloft by the rider who is not drawn ----------------
    # a cross-topped staff floating clear above her croup (no pole through the saddle: that is a carousel horse),
    # its pennant streaming back
    S0, S1 = sc + np.array([-3.4, -1.9]), np.array([9.9, 11.4])     # the staff, foot -> head
    sd = (S1 - S0) / np.linalg.norm(S1 - S0)
    sn = np.array([-sd[1], sd[0]])                                   # (points down-left of the staff)
    staff = LineString([tuple(S0), tuple(S1 + sd * 0.1)]).buffer(0.21, cap_style="flat")
    # the cross on top of the staff
    top = S1 + sd * 0.15
    cr_v = LineString([tuple(top), tuple(top + sd * 1.75)]).buffer(0.2, cap_style="flat")
    cr_h = LineString([tuple(top + sd * 1.15 - sn * 0.7), tuple(top + sd * 1.15 + sn * 0.7)]).buffer(0.2, cap_style="flat")
    cross = unary_union([cr_v, cr_h])
    # the pennant, rippling back from the staff to a point
    A = S1 - sd * 0.25                                               # top of the hoist
    B = S1 - sd * 2.3                                                # foot of the hoist
    L = 3.7
    back = np.array([-1.0, 0.25]) / np.linalg.norm([-1.0, 0.25])     # streaming back (left, a little down)
    up = np.array([back[1], -back[0]])
    wav = lambda t: 0.28 * np.sin(np.pi * 1.6 * t)
    t = np.linspace(0, 1, 16)
    top_edge = [tuple(A + back * L * tt + up * wav(tt)) for tt in t]
    bot_edge = [tuple(B + back * L * tt * 0.97 + up * (wav(tt) + 0.35 * tt)) for tt in t]
    tip = tuple((np.array(top_edge[-1]) + np.array(bot_edge[-1])) / 2 + back * 1.0)
    pennant = Polygon(top_edge + [tip] + bot_edge[::-1]).buffer(0.08).buffer(-0.08)
    pennant = pennant.difference(staff.buffer(0.01))
    # a red stripe along the pennant (the banner of the Lamb is white and red): its upper edge runs from the middle of
    # the hoist and curves down out through the pennant's lower edge before the point
    # (it starts inside the staff and runs out past the point, so the lead is cut by the pennant's own edges)
    stripe_line = LineString([tuple(A + (B - A) * 0.5 + back * L * tt + up * wav(min(tt, 1.0)))
                              for tt in np.linspace(-0.1, 1.4, 26)])

    # ---------------- the crown, floating above the empty saddle ----------------
    CR = crown(tuple(sc + np.array([-0.35, -1.75])), 0.9)

    parts_r = [D["sil"], staff, cross, pennant, CR["sil"]]

    # ---------------- leads (facing right) ----------------
    staff_all = unary_union([staff, cross])
    leads_r = [l.difference(staff.buffer(0.02)) for l in D["leads"]]
    leads_r += [staff.exterior]
    # the cross etched solid: leads down the middle of both its bars close the crumb where they meet
    leads_r += [LineString([tuple(S0), tuple(top + sd * 1.8)]),
                LineString([tuple(top + sd * 1.15 - sn * 0.75), tuple(top + sd * 1.15 + sn * 0.75)])]
    leads_r += [pennant.exterior, stripe_line.intersection(pennant.buffer(0.01))]
    for p in CR["pearls"]:           # solid pearls: a diameter closes the pinhole a closed outline leaves
        c_, r_ = np.array(p.centroid.coords[0]), 0.36 * 0.9
        leads_r += [LineString([tuple(c_ - [r_, 0]), tuple(c_ + [r_, 0])])]
    # (the staff passes in front of the saddle and the horse: it is drawn over them)

    stripe_zone = Polygon(list(stripe_line.coords) + [tuple(np.array(stripe_line.coords[-1]) - up * 3),
                                                       tuple(np.array(stripe_line.coords[0]) - up * 3)]).buffer(0)

    def role_r(pt):
        if staff_all.buffer(0.05).contains(pt):
            return "hr_staff"
        if pennant.buffer(0.03).contains(pt):
            return "hr_banner_red" if stripe_zone.contains(pt) else "hr_banner"
        if CR["sil"].buffer(0.05).contains(pt):
            if any(p.buffer(0.03).contains(pt) for p in CR["pearls"]):
                return "hr_pearl"
            return "hr_crown"
        return D["role"](pt)

    # ---------------- mirror: she faces left ----------------
    parts = [clean(M(g)) for g in parts_r]
    leads = [M(l) for l in leads_r if not l.is_empty]
    details = [M(d) for d in D["details"]]
    eyes = [(Mp(c), r) for c, r in D["eyes"]]
    Dm = place(horse("gallop", eye="open"), rot=ROT, mirror=True)        # (for the textures: hair directions)

    def role_of(pt, pane):
        return role_r(Point(*Mp((pt.x, pt.y))))

    # ---------------- the scene (mm): the opened heavens ----------------
    # clouds of heaven: billowy tops, flat bottoms (after gallus-rooster-steeple), in design units as seen on the
    # coin (she faces left): one beside the hole above her head, one under her outstretched foreleg
    def icon_cloud(cx, cy, w, bumps):
        body = Polygon([(cx - w / 2, cy), (cx + w / 2, cy), (cx + w / 2 - 0.4, cy - 0.7), (cx - w / 2 + 0.4, cy - 0.7)])
        g = unary_union([body] + [Point(cx + dx, cy + dy).buffer(r, 48) for dx, dy, r in bumps])
        g = g.intersection(box(cx - w, cy - 5, cx + w, cy))
        return g.buffer(0.15).buffer(-0.15)

    CLOUDS = [icon_cloud(7.6, 10.7, 5.0, [(-1.7, -0.5, 0.85), (-0.45, -1.15, 1.2), (1.05, -0.85, 1.0), (2.0, -0.3, 0.65)]),
              icon_cloud(8.0, 26.9, 5.3, [(-1.85, -0.5, 0.9), (-0.5, -1.2, 1.25), (1.05, -0.9, 1.05), (2.05, -0.3, 0.7)])]

    def scenery(ctx, fr):
        hc = np.asarray(fr["hole_c"])
        regs = []
        clouds = [ctx.T(c) for c in CLOUDS]
        sky = fr["avail"].difference(unary_union(clouds))
        ANG = fan_angles(sky, hc, -100.0, 280.0, w_min=8.0, w_max=13.0, erode=0.2)
        for i, (a0, a1) in enumerate(zip(ANG[:-1], ANG[1:])):
            regs.append({"poly": wedge(hc, a0, a1), "role": "ray" if i % 2 == 0 else "night"})
        for c in clouds:
            regs.append({"poly": c, "role": "cloud"})
        out = tidy(regs, fr["avail"], min_w=1.1, min_area=1.2, hard=("cloud",), pinch=0.75, pinch_near=fr["sil"].boundary)
        for r in out:
            # (GEOS "non-noded intersection" errors in the builder's sky overlay along the staff's long edge and the
            # mane: snap and drop the grid, then pull each piece in by 1 micron so no edge coincides exactly with
            # the silhouette; the panes are cut from the lead mask, which covers the hairline)
            r["poly"] = clean(r["poly"]).buffer(-0.001)
        return out

    # ---------------- painted glass (mm) ----------------
    tex = horse_textures(Dm, coat="white")

    def ray(pane, ctx):
        """A ray of the light of heaven: clear glass, fine streaks straight out of the hole."""
        reg = pane.buffer(-0.2)
        hc = np.asarray(ctx.hole_c)
        cen = np.array(pane.centroid.coords[0])
        a0 = np.degrees(np.arctan2(cen[1] - hc[1], cen[0] - hc[0]))
        out = []
        for a in np.arange(a0 - 4.0, a0 + 4.01, 2.0):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            out += flat(LineString([hc, hc + d * 40]).intersection(reg))
        return [g for g in out if g.length > 0.5]

    def star(c, r):
        """A small four-pointed star."""
        pts = []
        for i in range(8):
            a = np.pi / 4 * i - np.pi / 2
            rr = r if i % 2 == 0 else r * 0.32
            pts.append((c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)))
        return Polygon(pts)

    def night(pane, ctx):
        """Between the rays, the dark of the opened heaven (cross-hatched glass), set with small clear stars."""
        reg = pane.buffer(-0.08)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(abs(x0 * 131 + y0 * 17)) % 9973)
        stars = []
        for j, y in enumerate(np.arange(y0 + 0.9, y1, 2.3)):
            for x in np.arange(x0 + 0.9 + (1.15 if j % 2 else 0), x1, 2.3):
                c = np.array([x, y]) + rng.uniform(-0.45, 0.45, 2)
                st = star(c, rng.uniform(0.38, 0.5))
                if pane.buffer(-0.35).contains(st):
                    stars.append(st)
        clear = unary_union([st.buffer(0.18) for st in stars]) if stars else Polygon()
        bg = reg.difference(clear)
        return hatch(bg, 0.4, 45) + hatch(bg, 0.4, -45) + [LineString(st.exterior.coords) for st in stars]

    def cloud(pane, ctx):
        """Clear cloud with a couple of painted lines along its flat bottom (as on gallus-rooster-steeple)."""
        reg = pane.buffer(-0.2)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for k, yy in enumerate(np.arange(y1 - 0.45, y0, -0.55)[:2]):
            out += flat(LineString([(x0 + 0.6 + k * 0.7, yy), (x1 - 0.9 - k * 0.5, yy)]).intersection(reg))
        return out

    def crown_gold(pane, ctx):
        return dots(pane, 0.36, 0.06, 0.12)

    tex.update({
        "ray": ray, "night": night, "cloud": cloud,
        "hr_staff": lambda p, c: [], "hr_banner": lambda p, c: [],
        "hr_banner_red": lambda p, c: hatch(p.buffer(-0.08), 0.26, 90),
        "hr_crown": crown_gold, "hr_pearl": lambda p, c: [],
    })
    return Subject(
        name="hippolyta-horse-rider",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=eyes,
        halo=None,
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
