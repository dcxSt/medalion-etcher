"""Ruth the Field Mouse - the threshing floor at night (reverse of ruth-mouse).

"And at midnight the man was afraid, and turned himself: and, behold, a woman lay at his feet" (Ruth 3:8). On the
night of the threshing Ruth lay down at the feet of Boaz on the grain heap, and did not eat a single kernel, which
in a mouse is a miracle of the first order.

Night on the open threshing floor. The hole is the full moon in a wide ring of moonglow; beyond it the sky is dark
glass with a few small stars, and dark hills close the horizon. On the stone floor stands a broad heap of winnowed
barley, ring to ring, and on its shoulder Ruth lies curled up asleep, haloed: eyes shut, nose tucked down onto her
paws, folded politely under her chin with not a kernel in them, her long tail wrapped round in front of her. The
winnowing fork is stuck in the top of the heap where the winnower left it, its tines standing up in the moonlight.
From the right edge the end of the sleeper's cloak (he is beyond the window: she lies at his feet) is gathered to
a corner by her nose, a striped border along it, folds fanning back, the tassel hanging from the corner; his sandal
lies on the floor in front.

Same mouse as the front (_ruth_mouse_common.py), here curled up and asleep: her pose is drawn a size up and shrunk
about PIV (M), with a haunch lead curving round her back like the thigh on the front.

Layout. Design units are mm on the medallion: the heap's feet on the ring, her back and the fork's tines under the
collar set the fit, and the builder lands at k ~ 1.01 (K0, OFF0). The floor, hills and sandal are drawn in design
units and follow ctx.T; the sky and the cloak in mm on the coin (the cloak's corner is placed by her nose through
ctx.Tp). `scenery` warns if the placement drifts. Notes:
  * The fork's shaft, bar and tines and her tail are thinner than the 0.3 mm inner lead, so they etch solid; the
    fork is constant-width strokes (rounded joins of tapered blades left specks of glass in the corners).
  * The moonglow is wide (R_GLOW) so its edge does not cross the gaps between the tines.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _ruth_mouse_common as rm  # noqa: E402
import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject, flat  # noqa: E402

FY = 28.2                       # the threshing floor at the foot of the heap
Y_FAR = 25.6                    # the far edge of the floor (the dark hills beyond)
E = (22.4, 20.3)                # her (shut) eye
HS, TILT = 1.08, 38.0           # head scale; head tipped down, nose on her paws
R_GLOW = 12.0                   # moonglow round the hole (the whole fork stands in it)
PIV, MS, MSHIFT = np.array([17.0, 21.0]), 0.9, np.array([0.45, -0.15])  # her pose: pivot, scale, shift
HX0, HX1 = 7.35, 27.65          # the heap's foot, left and right (by the ring)
K0, OFF0 = 1.0107, (-0.114, -0.487)     # the placement the mm-on-the-coin scenery is tuned to


def build(style):
    def M(pts):
        """Her pose was drawn at a larger size: shrink it about PIV and move it onto the heap's right shoulder."""
        return [tuple((np.asarray(p, float) - PIV) * MS + PIV + MSHIFT) for p in pts]

    E2 = M([E])[0]
    head = rm.Head(E2, s=HS * MS, tilt=TILT, mirror=False, eyes="shut")

    # ---------------- Ruth, curled up asleep on the heap, facing right ----------------
    body = rm.smooth(M([(10.9, 23.4), (10.3, 21.6), (11.0, 19.4), (12.9, 17.6), (15.4, 16.75), (18.2, 16.75),
                        (20.6, 17.5), (22.2, 18.7), (23.2, 20.6), (23.6, 22.6), (22.6, 23.9), (19.5, 24.4),
                        (15.5, 24.3), (12.6, 24.0)]), n=12)
    sil = unary_union([body, head.sil]).buffer(0.3).buffer(-0.3)
    # her paws, folded under her chin; the hind foot tucked in at the back
    paws = [rm.ellipse(M([(24.35, 23.55)])[0], (0.72, 0.46), 10), rm.ellipse(M([(23.3, 23.95)])[0], (0.72, 0.46), -5)]
    hfoot = rm.smooth(M([(12.4, 23.2), (11.4, 23.9), (10.7, 24.6), (11.2, 24.95), (12.6, 24.6), (13.6, 24.1)]), n=8)
    # the long thin tail, wrapped round in front of her along the heap
    tail = rm.blade(M([(10.7, 22.4), (9.95, 23.3), (9.75, 24.6), (10.45, 25.85), (12.0, 26.5), (14.0, 26.35),
                       (16.6, 25.9), (19.6, 25.55), (21.8, 25.55), (22.9, 25.15)]),
                    [0.28, 0.28, 0.27, 0.27, 0.26, 0.25, 0.24, 0.23, 0.22, 0.2], n=10)   # it lies over the heap:
    # its edges are inner leads (0.3 mm), so it must be under 0.3 mm to etch solid
    # where her head meets her body (a lead from behind the ear down to her chin), and her pale belly
    cheek = rm.curve(M([(22.0, 17.2), (21.1, 18.6), (20.6, 20.4), (20.9, 22.2), (21.9, 24.2)]), n=10)
    headp = Polygon(list(cheek.coords) + [(32, 27), (32, 14)]).buffer(0).intersection(sil)
    belly_line = rm.curve(M([(11.6, 23.8), (14.0, 23.0), (17.0, 22.7), (19.6, 22.9), (21.4, 23.7), (22.2, 24.6)]), n=10)
    belly = Polygon(list(belly_line.coords) + M([(22, 26), (10, 26)])).buffer(0).intersection(sil).difference(headp)
    mouse = unary_union([sil, tail, hfoot] + paws).buffer(0)
    # her round haunch at the back, curled under her (the same curve as her thigh on the front), ending on the belly
    haunch = rm.curve(M([(13.6, 16.2), (15.5, 18.0), (16.4, 20.2), (16.1, 22.0), (15.2, 23.6)]), n=10)
    haunch = haunch.intersection(sil.difference(belly.buffer(0.01)).difference(headp))

    # ---------------- the heap of winnowed barley ----------------
    # a pile of grain, its edge rough with kernels: its rounded top shows behind her back, where the fork is stuck
    # in; she lies on its long right shoulder; the front of its foot bows toward us
    def heap_edge(pts, amp=0.16, pitch=0.62):
        ln = rm.curve(pts, n=12)
        out = []
        L = ln.length
        for s_ in np.arange(0, L, pitch / 4):
            p = np.array(ln.interpolate(s_).coords[0])
            q = np.array(ln.interpolate(min(s_ + 0.05, L)).coords[0])
            t = rm.unit(q - p)
            nrm = np.array([t[1], -t[0]])
            out.append(tuple(p + nrm * amp * abs(np.sin(np.pi * s_ / pitch))))
        return out
    top = heap_edge([(HX0, FY - 0.05), (8.1, 27.25), (8.9, 26.0), (9.55, 24.3), (10.0, 22.4), (10.4, 20.5),
                     (10.95, 18.85), (11.75, 17.75), (12.8, 17.35), (14.0, 17.4), (15.2, 17.9), (16.2, 18.7), (18.6, 19.9),
                     (21.3, 21.1),
                     (23.9, 22.2), (25.7, 23.5), (26.5, 25.2), (27.15, 26.8), (HX1, FY - 0.05)])
    foot_ = [(x, FY - 0.05 + 0.22 * np.sin(np.pi * (x - HX0) / (HX1 - HX0))) for x in np.linspace(HX1, HX0, 24)]
    heap = Polygon(top + foot_).buffer(0)

    # ---------------- the winnowing fork, stuck in the top of the heap, its tines up against the moonlight -------
    FK_FOOT, FK_HEAD = np.array([12.4, 19.0]), np.array([8.35, 12.3])
    ax = rm.unit(FK_HEAD - FK_FOOT)
    nx = np.array([-ax[1], ax[0]])
    shaft = LineString([tuple(FK_FOOT), tuple(FK_HEAD)]).buffer(0.18, cap_style="flat")
    bar = LineString([tuple(FK_HEAD - nx * 2.04), tuple(FK_HEAD + nx * 2.04)]).buffer(0.135, cap_style="flat")
    tines = []
    for u in (-1.5, -0.5, 0.5, 1.5):                 # straight tines, nearly parallel, wide enough apart for glass
        base = FK_HEAD + nx * u * 1.32
        tip = FK_HEAD + ax * 3.0 + nx * u * 1.45
        tines.append(LineString([tuple(base), tuple(tip)]).buffer(0.135, cap_style="round"))
    # all of it thin enough to etch solid, at the widths (0.27 / 0.36 mm) where the builder's nested lead fill lands
    # its innermost line on the centre (other widths leave a hairline of glass down the middle)
    fork = unary_union([shaft, bar] + tines).buffer(0)

    # the tassel at the corner of his cloak (the cloak itself is scenery, its corner placed by her nose): a cord, a
    # knot and a fringe of threads, hanging over the heap in front of it, so it is a subject part
    CC = np.array(head.p(4.65, 0.45)) + (1.25, -0.6)                   # the cloak's corner (design units)
    cord = LineString([tuple(CC + (0.05, -0.1)), tuple(CC + (0.15, 0.6))]).buffer(0.13)
    knot = Point(*(CC + (0.15, 0.62))).buffer(0.2, 16)
    fringe = Polygon([tuple(CC + (-0.3, 0.85)), tuple(CC + (0.6, 0.85)), tuple(CC + (0.95, 2.35)),
                      tuple(CC + (-0.65, 2.35))])
    tassel = unary_union([cord, knot, fringe.buffer(0.05)]).buffer(0)

    parts = [mouse, heap, fork, tassel]

    # ---------------- leads (who is in front: paws > head > body > tail > heap > fork) ----------------
    def vis(line, *front):
        f = unary_union(list(front))
        return line.difference(f.buffer(-0.04)) if not f.is_empty else line

    paws_u = unary_union(paws)
    leads = [vis(head.ear.exterior, paws_u)]
    leads += [vis(cheek.intersection(sil), head.ear, paws_u), vis(belly_line.intersection(sil), paws_u), haunch]
    leads += [p.exterior for p in paws]
    leads += [vis(hfoot.exterior, paws_u), vis(tail.exterior, hfoot)]
    leads += [vis(sil.exterior, tail, hfoot, paws_u)]
    leads += flat(vis(heap.exterior, mouse))
    leads += flat(vis(fork.exterior, mouse, heap))

    def role_of(pt, pane):
        if paws_u.buffer(0.02).contains(pt) or hfoot.buffer(0.02).contains(pt):
            return "m_paw"
        if head.ear.buffer(0.02).contains(pt):
            return "m_ear"
        if headp.buffer(0.02).contains(pt):
            return "m_face"
        if sil.buffer(0.02).contains(pt):
            return "m_belly" if belly.contains(pt) else "m_fur"
        if heap.buffer(0.02).contains(pt):
            return "grain"
        if fringe.buffer(0.02).contains(pt):
            return "fringe"
        return "fork_wood"

    # ---------------- Boaz's cloak (mm on the coin, its corner by her nose) and sandal (design units) -------------
    def cloak_mm(nose):
        """The sleeper lies beyond the right edge (Ruth lay "at his feet"); the end of his mantle comes into the
        window as drapery pulled to a point: its corner by her nose, the tassel hanging from it, the cloth fanning out
        behind it in folds that radiate from the corner to the window's edge; a border stripe runs along its upper
        edge. Drawn in mm on the coin (it fills the window's right edge), its corner placed by her nose. Returns the
        cloak, its stripe, the fold leads and the fold lines (for shading). Its tassel is a subject part."""
        C = np.asarray(nose, float) + (1.25, -0.6)
        P = lambda pts: [tuple(C + np.asarray(q)) for q in pts]
        upper = rm.curve(P([(0.0, 0.0), (1.4, -1.3), (3.2, -2.5), (5.4, -3.4), (9.0, -3.9)]), n=10)
        lower = rm.curve(P([(9.0, 8.0), (5.0, 6.2), (2.6, 4.2), (1.0, 2.2), (0.15, 0.8)]), n=10)
        cloak = Polygon(list(upper.coords) + list(lower.coords)).buffer(0)
        sa, sb = upper.offset_curve(0.95), upper.offset_curve(1.85)
        if sa.distance(Point(*(C + (3, 3)))) > upper.distance(Point(*(C + (3, 3)))):
            sa, sb = upper.offset_curve(-0.95), upper.offset_curve(-1.85)
        band = Polygon(list(sa.coords) + list(sb.coords)[::-1]).buffer(0).intersection(cloak.buffer(-0.1))
        # folds radiating from the corner: each a gentle S, starting just inside the corner
        folds = []
        Lw = lower.length
        for i, (ang, bow) in enumerate(((4.0, 0.25), (21.0, -0.2))):      # (a third, nearer the hem, crumbs)
            q = np.array(lower.interpolate(Lw - 0.5 - 0.8 * (i + 1)).coords[0])  # each starts on the hem
            a = np.radians(ang)
            d = np.array([np.cos(a), np.sin(a)])
            n = np.array([-d[1], d[0]])
            T = C + d * 12.0
            folds.append(rm.curve([tuple(q - (T - q) * 0.03), tuple(q + (T - q) * 0.3 + n * bow),
                                   tuple(q + (T - q) * 0.6 - n * bow), tuple(T)], n=8))
        return cloak, [band], folds, folds

    cl_paint = []                       # the cloak's fold lines, for its texture (mm), filled in by the scenery

    # the sandal, seen from above where it lies on the stones in front: a sole the shape of a foot (broad at the
    # toes, a waist, a round heel), a thong from between the toes to the sides, a strap behind the heel
    SD = np.array([17.5, 30.3])
    sole = rm.smooth([tuple(SD + p) for p in [(-3.15, 0.0), (-2.95, -0.52), (-1.6, -0.66), (0.2, -0.8), (1.9, -0.98),
                                                 (2.95, -0.82), (3.4, -0.25), (3.3, 0.45), (2.5, 0.95), (1.4, 0.82),
                                                 (0.2, 0.36), (-1.2, 0.38), (-2.5, 0.55), (-3.05, 0.35)]], n=6)
    # (a foot's outline, not a symmetric "bone": a straight outer edge, the arch on the inner edge, toes wider
    # than the heel)
    straps = unary_union([LineString([tuple(SD + (2.75, -0.05)), tuple(SD + (1.3, 0.0))]).buffer(0.14),
                          LineString([tuple(SD + (1.3, 0.0)), tuple(SD + (0.4, -0.75))]).buffer(0.14),
                          LineString([tuple(SD + (1.3, 0.0)), tuple(SD + (0.4, 0.68))]).buffer(0.14),
                          LineString([tuple(SD + (-2.0, -0.9)), tuple(SD + (-2.0, 0.9))]).buffer(0.14)]).buffer(0)
    straps = straps.intersection(sole.buffer(-0.02))

    # ---------------- the night (sky in mm round the moon; the floor and what lies on it follow ctx.T) ----------
    def scenery(ctx, fr):
        if abs(ctx.k - K0) > 0.01 or np.hypot(ctx.off[0] - OFF0[0], ctx.off[1] - OFF0[1]) > 0.3:
            print("WARNING: placement k=%.4f off=(%.3f, %.3f) drifted from K0/OFF0: re-check the layout"
                  % (ctx.k, ctx.off[0], ctx.off[1]))
        T = ctx.T
        hc = np.array(fr["hole_c"])
        big = 60
        regs = []                                    # (poly, role, leads, relative?)
        regs.append((box(-big, -big, big, big), "night", [], False))
        glow = Point(*hc).buffer(R_GLOW, 128)
        regs.append((glow, "moonglow", [], False))
        # the dark hills beyond the floor
        hills = Polygon([(-5, Y_FAR + 0.3)] + [(x, Y_FAR - 1.6 - 0.9 * np.sin(x / 4.2) - 0.5 * np.sin(x / 1.9 + 1))
                                              for x in np.linspace(-5, 40, 60)] + [(40, Y_FAR + 0.3)]).buffer(0)
        regs.append((hills.union(box(-5, Y_FAR - 0.5, 40, big)), "hills", [], True))
        # the stone threshing floor
        regs.append((box(-big, Y_FAR, big, big), "floor",
                     [LineString([(x, Y_FAR), (x + (x - 17.5) * 0.3, big)]) for x in (4.0, 30.5)] +
                     [LineString([(x, FY - 0.8), (x + (x - 17.5) * 0.35, big)]) for x in (11.5, 23.5)], True))
        # the end of the sleeper's cloak, its corner by her nose; his sandal on the stones in front
        cloak, bands, folds, shade = cloak_mm(ctx.Tp([head.p(4.65, 0.45)])[0])
        cl_paint[:] = shade
        regs.append((cloak, "cloak", folds, False))
        for b in bands:
            regs.append((b, "cloak_band", [], False))
        regs.append((sole, "sole", [], True))
        out = []
        for poly, role, lds, rel in regs:
            if rel:
                poly, lds = T(poly), [T(l) for l in lds]
            out.append({"poly": rm.snap(poly), "role": role, "leads": lds})
        return rm.tidy(out, fr["avail"], min_w=0.7, min_area=0.6,
                       hard=("cloak_band", "sole"))

    # ---------------- painted glass (mm) ----------------
    rng_st = np.random.default_rng(17)
    star_field = []
    for j, gy in enumerate(np.arange(0.3, 35, 0.6)):
        for gx in np.arange(0.3 + (0.3 if j % 2 else 0), 35, 0.6):
            p = np.array([gx, gy]) + rng_st.uniform(-0.18, 0.18, 2)
            star_field.append((p, rng_st.choice([0.0, 0.38, 0.5], p=[0.5, 0.32, 0.18])))
    star_field = [star_field[i] for i in rng_st.permutation(len(star_field))]
    placed = []

    def night(pane, ctx):
        """Dark glass (cross-hatch) with a few small clear stars (the moon is full: not many)."""
        reg = pane.buffer(-0.08)
        if pane.buffer(-0.45).is_empty:
            return rm.hatch(reg, 0.3, 45)
        inner = pane.buffer(-0.32)
        out, holes = [], []
        x0, y0, x1, y1 = pane.bounds
        for p, r in star_field:
            if not (x0 < p[0] < x1 and y0 < p[1] < y1):
                continue
            rr = r if r > 0 else 0.26
            if not inner.contains(Point(*p).buffer(rr)):
                continue
            if any(np.hypot(*(p - q)) < 2.3 for q in placed):
                continue
            placed.append(p)
            if r > 0:
                st = rm.star_shape(p, r)
                out.append(st.exterior)
                holes.append(st.buffer(0.15, join_style="mitre"))
            else:
                out.append(Point(*p).buffer(0.1, 10).exterior)
                holes.append(Point(*p).buffer(0.26, 12))
        if holes:
            reg = reg.difference(unary_union(holes))
        return out + rm.hatch(reg, 0.34, 45) + rm.hatch(reg, 0.34, -45)

    def moonglow(pane, ctx):
        """The full moon's glow: rings round the hole."""
        reg = pane.buffer(-0.1)
        c = Point(*ctx.hole_c)
        out = []
        for r in np.arange(6.6, 14, 0.42):
            out += flat(c.buffer(r, 200).exterior.intersection(reg))
        return out

    def grain(pane, ctx):
        """Winnowed barley: kernels lying every which way."""
        reg = pane.buffer(-0.14)
        x0, y0, x1, y1 = pane.bounds
        rng = np.random.default_rng(int(x0 * 11 + y0 * 3) % 991)
        out = []
        for j, y in enumerate(np.arange(y0 + 0.3, y1, 0.52)):
            for x in np.arange(x0 + (0.3 if j % 2 else 0), x1, 0.6):
                c = np.array([x, y]) + rng.uniform(-0.1, 0.1, 2)
                a = rng.uniform(0, 180)
                k = rm.kernel(c, (np.cos(np.radians(a)), np.sin(np.radians(a))), 0.46, 0.28)
                if reg.contains(k):
                    out.append(LineString(k.exterior.coords))
        return out

    def floor(pane, ctx):
        """Beaten floor and worn stones by moonlight: a sparse grain."""
        return ml.tex_dots(pane, 0.6, 0.06, inset=0.2)

    def hills_tex(pane, ctx):
        return rm.hatch(pane.buffer(-0.08), 0.3, 45) + rm.hatch(pane.buffer(-0.08), 0.3, -45) + \
            rm.hatch(pane.buffer(-0.08), 0.42, 0)

    def cloak_tex(pane, ctx):
        """Wool, pale in the moonlight; each fold shaded on its underside by a few short strokes along it."""
        reg = pane.buffer(-0.15)
        out = []
        for f in cl_paint:
            for o in (-0.3, -0.55):
                try:
                    ln = f.offset_curve(o)
                except Exception:
                    continue
                out += flat(ln.intersection(reg))
        return [l for l in out if l.length > 0.3]

    def sole_tex(pane, ctx):
        """Leather: the straps painted solid, a stitched line round the sole."""
        out = rm.solid(ctx.T(straps).intersection(pane.buffer(-0.05)), grow=0.0)
        inner = pane.buffer(-0.36)
        if not inner.is_empty:
            out += [l for l in flat(inner.boundary) if l.length > 0.3]
        return out

    tex = rm.mouse_textures([head], lambda p: (1.0, 0.25))
    tex.update({"night": night, "moonglow": moonglow, "grain": grain, "floor": floor, "hills": hills_tex,
                "fork_wood": lambda p, c: [], "cloak": cloak_tex,
                "cloak_band": lambda p, c: rm.hatch(p.buffer(-0.05), 0.2, 90),
                "fringe": lambda p, c: rm.hatch(p.buffer(-0.06), 0.2, 85),
                "tassel": lambda p, c: rm.solid(p, grow=0.0), "strap": lambda p, c: rm.solid(p, grow=0.0),
                "sole": sole_tex})

    details = head.details()

    return Subject(name="ruth-mouse-threshing", parts=parts, leads=leads, role_of=role_of, details=details,
                   halo=(tuple(head.p(-1.6, -1.6)), 4.5), scenery=scenery, sky_rays=0, textures=tex)
