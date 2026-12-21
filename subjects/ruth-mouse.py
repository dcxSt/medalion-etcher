"""Ruth the Field Mouse - gleaning in the fields of Boaz (front; the reverse is ruth-mouse-threshing).

"Whither thou goest, I will go" (Ruth 1:16). Ruth followed her mother-in-law from Moab to Bethlehem and gleaned
the leftover barley in the fields of Boaz, who left extra ears behind on purpose (Ruth 2).

Harvest, in full sun (the hole, ringed with glow, one ray above the town). Ruth, a field mouse, sits up on her
haunches in the reaped field, haloed, and carries an armful of barley longer than she is tall: three heavy bearded
ears nod out in front of her nose, the straws run back under her arm. Across the field, at the foot of Bethlehem's
hill (the left shoulder, the town on top), the barley not yet cut stands in a row of tall stalks with nodding ears,
a vertical rhythm of panes like a wheat-field window; in front of it a sheaf the reapers bound and left standing.
A sickle lies on the stubble where a reaper put it down, and her long thin tail curls on the ground in front.

Ruth herself (head, ear, eye, whiskers; her textures; the barley Ear) is in _ruth_mouse_common.py.

Layout. Only Ruth and her armful are subject parts: her ear under the collar and her haunch on the ring set the fit,
and the builder lands at k ~ 1.075 mm/unit, offset ~ (0.15, -3.55) mm (K0, OFF0). The ground she stands on
(field, stubble line, tail) is drawn in design units and follows her through ctx.T; the window's shoulders and the
far field (sky, hill, town, standing barley, sheaf, sickle) are drawn in mm on the coin, tuned to that placement;
`scenery` warns if the placement drifts. Notes:
  * The sickle and the tail are scenery, not subject parts: as parts, they pinned the fit low and shrank her.
  * The tail is a scenery region thinner than 0.3 mm painted solid (an inner lead is only 0.3 mm, so a wider thin
    shape keeps a hairline of glass).
  * The sky has only one ray edge (above the town): any other edge on the left hits the town or the corner where
    the collar tucks behind the ring, leaving crumbs.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _ruth_mouse_common as rm  # noqa: E402
import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject, flat, polys  # noqa: E402

E = (22.55, 18.95)       # her eye
HS, TILT = 1.12, 3.0     # head scale, nose a little down
GY = 30.1                # the stubble under her feet
Y_H = 19.6               # the horizon at the foot of Bethlehem's hill (design units: it follows her)
FRIEZE_TOP, FRIEZE_FOOT = 16.2, 21.4     # the standing barley (mm on the coin): tops of the stalks, their feet
K0, OFF0 = 1.0749, (0.148, -3.548)      # the placement the mm-on-the-coin scenery is tuned to


def build(style):
    head = rm.Head(E, s=HS, tilt=TILT, mirror=True, eyes="open")

    # ---------------- Ruth sitting up on her haunches, facing left ----------------
    body = rm.smooth([(25.0, 19.3), (26.4, 20.5), (27.4, 22.3), (27.9, 24.5), (27.7, 26.7), (26.6, 28.3),
                      (24.8, 29.2), (22.7, 29.45), (21.0, 29.05), (20.1, 27.8), (19.75, 25.8), (19.95, 23.6),
                      (20.55, 22.0), (21.5, 21.0), (22.9, 20.6)], n=12)
    sil = unary_union([body, head.sil]).buffer(0.35).buffer(-0.35)
    # the head from the body (behind the ear, down to the throat), her big haunch, the pale belly down her front
    neck_line = rm.curve([(25.9, 17.3), (25.3, 19.0), (24.4, 20.3), (23.0, 21.0), (21.0, 21.1), (20.2, 21.1)], n=10)
    thigh_line = rm.curve([(28.4, 23.0), (26.4, 23.4), (24.7, 24.6), (23.8, 26.6), (24.0, 28.6), (24.5, 30.2)], n=12)
    belly_line = rm.curve([(21.3, 20.8), (21.6, 22.5), (21.85, 24.4), (22.0, 26.3), (22.6, 27.9), (23.7, 29.0),
                           (24.6, 29.9)], n=12)
    headp = Polygon(list(neck_line.coords) + [(14, 21.1), (14, 10), (30, 10)]).buffer(0).intersection(sil)
    belly = Polygon(list(belly_line.coords) + [(18, 31), (18, 20)]).buffer(0).intersection(sil).difference(headp)
    # her hind foot: long and flat on the stubble, toes forward
    foot = rm.smooth([(24.5, GY - 1.05), (23.0, GY - 0.95), (21.2, GY - 0.9), (20.25, GY - 0.95), (19.75, GY - 0.75),
                      (19.65, GY - 0.25), (19.9, GY - 0.02), (21.0, GY + 0.0), (23.0, GY - 0.02), (24.3, GY - 0.08),
                      (24.85, GY - 0.5)], n=8)
    # the near arm reaches across her chest; its paw holds the stalks where they come out in front of her
    arm = rm.blade([(24.4, 20.2), (24.1, 21.6), (23.75, 23.3), (22.6, 24.3), (21.3, 24.15)],
                   [2.0, 2.0, 1.55, 1.2, 1.0], n=10).difference(headp)
    paw = rm.smooth([(21.7, 23.6), (21.0, 23.15), (20.25, 23.25), (19.85, 23.75), (20.1, 24.35), (20.85, 24.6),
                     (21.6, 24.5)], n=8)
    # the long thin tail comes out from under her and lies along the stubble in front of her feet, its tip curled:
    # drawn with the ground (a thin solid region of scenery, so it etches as one dark line)
    TAIL = [(22.6, 29.6), (22.5, 30.75), (21.8, 31.5), (20.4, 31.8), (19.0, 31.65), (17.9, 31.25), (17.25, 30.6),
            (17.5, 29.95), (18.1, 29.85)]

    # ---------------- the barley she carries: the straws under her arm, the ears nodding in front ----------------
    # the straws: one bundle passing behind her (its cut ends hidden), showing between her paw and the ears
    straw_cl = [(18.35, 23.05), (20.5, 23.15), (25.0, 23.6)]
    straw = rm.blade(straw_cl, [1.6, 1.85, 2.0], n=10, cap=False)
    stalks = [straw]
    ears = [rm.Ear((18.5, 22.25), (-1.0, -0.36), 5.4, 2.0, 5, bend=12, awn=2.6),
            rm.Ear((18.4, 23.95), (-1.0, 0.55), 5.0, 1.9, 5, bend=-12, awn=2.4),
            rm.Ear((18.4, 23.05), (-1.0, 0.05), 5.6, 2.05, 5, bend=4, awn=2.7)]   # last = in front
    ear_vis = []
    for i, e in enumerate(ears):
        g = e.outline
        for f in ears[i + 1:]:
            g = g.difference(f.outline)
        ear_vis.append(g.buffer(0))
    bundle = unary_union(stalks + [e.outline for e in ears]).buffer(0)

    # ---------------- the sickle, lying in the stubble in front (mm on the coin, part of the ground) -----------
    # a steel crescent, widest at the heel and tapering to a sharp point turned back toward the handle; an iron
    # ferrule; a straight wooden handle with a knob at its end
    blade_cl = [(13.5, 28.55), (12.3, 28.6), (11.3, 28.2), (10.85, 27.45), (11.05, 26.7), (11.8, 26.25), (12.8, 26.2),
                (13.6, 26.5)]
    blade_ = rm.blade(blade_cl, [1.15, 1.1, 1.0, 0.86, 0.7, 0.53, 0.38, 0.24], n=8, cap=False)
    handle = unary_union([rm.blade([(13.5, 28.55), (15.4, 28.5), (16.6, 28.4)], [0.98, 0.9, 0.86], n=6),
                          Point(16.8, 28.38).buffer(0.52, 24)]).buffer(0)
    ferrule = [LineString([(13.65, 27.7), (13.65, 29.4)]), LineString([(13.88, 27.7), (13.88, 29.4)])]  # iron
    blade_mid = rm.curve(blade_cl, n=8)

    mouse = unary_union([sil, foot, arm, paw]).buffer(0.35).buffer(-0.35)    # no notch at the heel
    parts = [mouse, bundle]

    # ---------------- leads (who is in front: paw > arm > body > bundle; feet in front of the tail) -------------
    def vis(line, *front):
        f = unary_union(list(front))
        return line.difference(f.buffer(-0.04)) if not f.is_empty else line

    leads = [head.ear.exterior, vis(neck_line.intersection(sil), arm, head.ear)]
    leads += [vis(thigh_line.intersection(sil), arm, foot), vis(belly_line.intersection(sil), arm, headp, foot)]
    leads += [paw.exterior, vis(arm.exterior, paw), vis(foot.exterior)]
    body_front = unary_union([sil, arm, paw])
    for g in stalks:
        leads.append(vis(g.exterior, body_front, *[e.outline for e in ears]))
    for g in ear_vis:
        for q in polys(g):
            leads += flat(vis(q.exterior, body_front))

    def role_of(pt, pane):
        if paw.buffer(0.02).contains(pt):
            return "m_paw"
        if arm.buffer(0.02).contains(pt) and not headp.contains(pt):
            return "m_fur"
        if head.ear.buffer(0.02).contains(pt):
            return "m_ear"
        if headp.buffer(0.02).contains(pt):
            return "m_face"
        if foot.buffer(0.02).contains(pt):
            return "m_paw"
        if sil.buffer(0.02).contains(pt):
            return "m_belly" if belly.contains(pt) else "m_fur"
        if any(g.buffer(0.02).contains(pt) for g in ear_vis):
            return "b_ear"
        if bundle.buffer(0.02).contains(pt):
            return "b_stalk"
        return "b_stalk"

    # ---------------- the field ----------------
    # the barley not yet cut stands at the foot of Bethlehem's hill, a row of tall stalks nodding their heavy ears
    # toward the sun: drawn in mm on the coin (it belongs to the window, like the hill and the town)
    standing = []
    for i, x in enumerate(np.arange(3.7, 13.0, 1.95)):
        top = FRIEZE_TOP + 0.35 * np.sin(i * 1.7)
        neck = (x + 0.55, top + 0.05)
        cl = rm.curve([(x, FRIEZE_FOOT + 1.0), (x - 0.05, (FRIEZE_FOOT + top) / 2), (x + 0.05, top + 0.8),
                       (x + 0.25, top + 0.15), neck], n=10)
        stalk = cl.buffer(0.36, cap_style="flat")
        ear = rm.Ear(neck, (0.35, 1.0), 3.6, 1.3, 4, bend=-8, tilt=30, awn=1.5)
        standing.append((stalk, ear))
    SX, SB = 8.6, 27.6                # the sheaf (mm on the coin): its axis and its foot
    sheaf_ears = [rm.Ear((SX + dx * 0.35, SB - 3.25), (dx, -1.0), 2.6, 1.05, 3, bend=-dx * 25, tilt=26, awn=1.3)
                  for dx in (-0.9, -0.3, 0.3, 0.9)]

    def scenery(ctx, fr):
        """The window's shoulders and the far field (sky, hill, town, standing barley, sheaf, sickle) are drawn in mm
        on the coin; the ground she stands on (field, stubble line, tail) in design units, following her via ctx.T."""
        if abs(ctx.k - K0) > 0.01 or np.hypot(ctx.off[0] - OFF0[0], ctx.off[1] - OFF0[1]) > 0.3:
            print("WARNING: placement k=%.4f off=(%.3f, %.3f) drifted from K0/OFF0: re-check the layout"
                  % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.array(fr["hole_c"])
        big = 60
        regs = []                                    # (poly, role, leads, relative?)
        # the sky: sunlight in rings round the hole, and one ray above the town (any other edge on the left would
        # hit the town or the corner where the collar tucks behind the ring, leaving crumbs)
        regs.append((rm.wedge(hc, -100, 188), "sky_a", [], False))
        regs.append((rm.wedge(hc, 188, 262), "sky_b", [], False))
        # Bethlehem's hill (left shoulder) and the town on it
        hill = rm.smooth([(-2.0, 21.0), (1.4, 16.6), (4.2, 14.4), (7.4, 13.3), (10.6, 13.9), (13.0, 15.8),
                          (15.2, 18.2), (17.5, 21.5), (17.5, 26), (-2, 26)], n=10)
        regs.append((hill, "hill", [], False))
        # the field below the horizon, reaped stubble; standing barley behind her on the right
        regs.append((box(-big, Y_H, big, big), "stubble_far", [], True))
        # the barley not yet cut, at the foot of the hill: stalks and nodding ears (mm on the coin)
        for stalk, ear in standing:
            regs.append((stalk.difference(ear.outline), "stalk", [], False))
        for stalk, ear in standing:
            regs.append((ear.outline, "s_ear", [], False))
        # her tail lying on the stubble
        regs.append((ctx.Tinv(rm.blade([tuple(p) for p in ctx.Tp(TAIL)], [0.27, 0.27, 0.26, 0.25, 0.23, 0.21, 0.19, 0.17,
                                                                         0.15], n=10)), "tail", [], True))
        # a sheaf the reapers left standing in the stubble (mm on the coin): the cut ends, the band, the ears above
        butts = Polygon([(SX - 0.75, SB - 2.65), (SX + 0.75, SB - 2.65), (SX + 2.0, SB), (SX - 2.0, SB)])
        band_ = Polygon([(SX - 0.85, SB - 2.86), (SX + 0.85, SB - 2.86), (SX + 0.84, SB - 2.62),
                         (SX - 0.84, SB - 2.62)])                     # the tie: thin enough to etch as a dark cord
        # the crown of ears: one scalloped piece, parted into ears by leads fanning from the band
        top = unary_union([e.outline for e in sheaf_ears] +
                          [Polygon([(SX - 0.85, SB - 2.8), (SX - 1.5, SB - 4.6), (SX + 1.5, SB - 4.6),
                                    (SX + 0.85, SB - 2.8)])]).buffer(0.2).buffer(-0.2)
        tips = [np.array(e.cl.coords[-1]) for e in sheaf_ears]
        base = np.array([SX, SB - 2.85])
        parts_ = [LineString([tuple(base), tuple(base + (((a + b) / 2) - base) * 1.6)]) for a, b in zip(tips[:-1], tips[1:])]
        regs.append((top, "sh_ear", parts_, False))
        regs.append((butts, "sheaf", [LineString([(SX + dx * 0.4, SB - 2.7), (SX + dx, SB + 0.2)])
                                      for dx in (-0.9, 0.0, 0.9)], False))
        regs.append((band_, "sheaf_band", [], False))
        # the sickle (mm on the coin)
        regs.append((handle.difference(blade_), "s_handle", ferrule, False))
        regs.append((blade_, "s_blade", [], False))
        # the town: flat-roofed houses stepping up the hill, a domed house and a tower
        houses = [box(4.5, 11.7, 6.2, 14.6), box(6.2, 10.8, 7.85, 14.0), box(7.85, 11.4, 9.45, 13.6),
                  box(9.45, 12.1, 11.05, 14.3), box(6.55, 9.1, 7.4, 10.8)]
        for hs_ in houses:
            regs.append((hs_, "town", [], False))
        regs.append((Point(8.65, 11.4).buffer(0.72, 32).intersection(box(7, 10, 10, 11.4)), "dome", [], False))
        # the standing barley's awns are in mm on the coin, but the builder maps `details` through the placement:
        # hand them over in design units, kept off her and her armful
        clear = fr["sil"].buffer(0.15)
        clear = unary_union([clear] + [e.outline.buffer(0.1) for _, e in standing] +
                            [st.buffer(0.1) for st, _ in standing])
        for e in [e for _, e in standing]:
            for a in e.awn_lines(tip=2):
                details.extend(ctx.Tinv(g) for g in flat(a.difference(clear)) if g.length > 0.25)
        out = []
        for poly, role, lds, rel in regs:
            if rel:
                poly, lds = T(poly), [T(l) for l in lds]
            out.append({"poly": rm.snap(poly), "role": role, "leads": lds})
        return rm.tidy(out, fr["avail"], min_w=0.6, min_area=0.5, hard=("town", "dome", "sheaf_band", "s_blade", "s_handle", "tail"))

    # ---------------- painted glass (mm) ----------------
    def b_ear(pane, ctx):
        out = []
        for e in ears:
            out += [ctx.T(l) for l in e.paint(ctx.Tinv(pane), gap=0.1 / ctx.k)]
        return out

    def s_ear(pane, ctx):
        out = []
        for _, e in standing:
            if e.outline.buffer(0.05).contains(pane.representative_point()):
                out += e.paint(pane)
        return out

    def stubble_far(pane, ctx):
        """The reaped field: rows of short upright stubble, small and close toward the horizon, longer and wider
        spaced toward us."""
        reg = pane.buffer(-0.12)
        out = []
        x0, y0, x1, y1 = pane.bounds
        yh = ctx.Tp([(0, Y_H)])[0][1]
        yb = ctx.Tp([(0, GY)])[0][1] + 2.0
        rng = np.random.default_rng(int(x0 * 13 + y0 * 7) % 997)
        y = y0 + 0.3
        while y < y1:
            depth = min(max((y - yh) / (yb - yh), 0.0), 1.0)
            step = 0.42 + 0.3 * depth
            ln = 0.22 + 0.33 * depth
            off = rng.uniform(0, step)
            for x in np.arange(x0 + off, x1, step):
                a = np.radians(rng.uniform(-10, 10))
                out += flat(LineString([(x, y), (x + ln * np.sin(a), y - ln * np.cos(a))]).intersection(reg))
            y += 0.42 + 0.4 * depth
        return out

    def stubble(pane, ctx):
        reg = pane.buffer(-0.12)
        out = []
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(5)
        for j, y in enumerate(np.arange(y0 + 0.55, y1, 0.55)):
            for x in np.arange(x0 + (0.2 if j % 2 else 0), x1, 0.4):
                a = np.radians(rng.uniform(-12, 12))
                out += flat(LineString([(x, y), (x + 0.45 * np.sin(a), y - 0.45 * np.cos(a))]).intersection(reg))
        return out

    def town(pane, ctx):
        """White houses, each with a small dark door or window."""
        c = pane.representative_point()
        w = 0.16
        win = Polygon([(c.x - w, c.y + 0.3), (c.x - w, c.y - 0.05), (c.x, c.y - 0.2), (c.x + w, c.y - 0.05),
                       (c.x + w, c.y + 0.3)])
        if pane.buffer(-0.12).contains(win):
            return rm.solid(win, grow=0.0)
        return []

    def s_blade(pane, ctx):
        """Steel: close lines along the blade, a bright gleam left clear along its back."""
        mid = blade_mid
        reg = pane.buffer(-0.1)
        gleam = mid.offset_curve(-0.16).buffer(0.1)
        out = []
        for o in np.arange(-0.6, 0.61, 0.16):
            if abs(o) < 1e-6:
                ln = mid
            else:
                try:
                    ln = mid.offset_curve(o)
                except Exception:
                    continue
            out += flat(ln.intersection(reg.difference(gleam)))
        return [l for l in out if l.length > 0.15]

    def barley_tex(pane, ctx):
        """Standing barley: close upright straws."""
        reg = pane.buffer(-0.1)
        rng = np.random.default_rng(8)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for x in np.arange(x0 + 0.1, x1, 0.3):
            dx = rng.uniform(-0.08, 0.08)
            out += flat(LineString([(x, y1 + 1), (x + dx, y0 - 1)]).intersection(reg))
        return out

    def sheaf_tex(pane, ctx):
        """Gold straw: fine lines along the stalks."""
        return rm.hatch(pane.buffer(-0.1), 0.32, 85)

    tex = rm.mouse_textures([head], lambda p: (0.2, 1.0))
    tex.update({
        "b_ear": b_ear,
        "b_stalk": lambda p, c: rm.hatch(p.buffer(-0.12), 0.35, 15),
        "s_handle": lambda p, c: rm.hatch(p.buffer(-0.12), 0.3, -8),
        "s_blade": s_blade,
        "hill": lambda p, c: rm.hatch(p.buffer(-0.1), 0.42, 45),
        "town": town,
        "dome": lambda p, c: rm.hatch(p.buffer(-0.08), 0.3, 0),
        "stubble_far": stubble_far,
        "stubble": stubble,
        "s_ear": s_ear,
        "stalk": lambda p, c: [],
        "sh_ear": lambda p, c: ml.tex_dots(p, 0.5, 0.07),
        "sheaf": sheaf_tex,
        "barley": barley_tex,
        "sheaf_band": lambda p, c: rm.solid(p, grow=0.0),
        "tail": lambda p, c: rm.solid(p, grow=0.0),
    })

    mouse_front = unary_union([sil, arm, paw, foot]).buffer(0.15)
    details = [d.difference(bundle.buffer(0.12)) for d in head.details()]
    others = unary_union([e.outline for e in ears]).buffer(0.1)
    for e in ears:
        details += [a.difference(mouse_front).difference(others) for a in e.awn_lines(tip=3)]
    halo_c, halo_r = head.p(-1.7, -1.7), 4.3

    return Subject(name="ruth-mouse", parts=parts, leads=leads, role_of=role_of, details=details,
                   halo=(tuple(halo_c), halo_r), scenery=scenery, sky_rays=0, textures=tex)
