"""Brother Cornelius the Capybara in the hot springs of Hierapolis (reverse of cornelius-capybara).

After Nineveh, Cornelius spent his old age in the hot springs of Hierapolis (the city of
Colossians 4:13), where birds, a tortoise and one very small monkey rested on him while he
contemplated. He died of contentment in the 141st year of our Lord, having refused for nine
years to leave the water.

The travertine terraces of Hierapolis fill the lower field. Cornelius soaks chest-deep in the
top pool, chin lifted, eyes closed, haloed, a small bird perched on the front of his head;
rings of ripples spread from him across the still water. A tortoise rests on the scalloped
white rim beside him. Below, rows of half-moon pools step down to the frame: white travertine
with a few drips under every lip. Steam rises from the pool toward the hole, and a broken
colonnade of Hierapolis stands on the far bank. Everyone faces left, toward the light.

It is the mirror of the front: the same capybara outline, ear, eye and fur, facing left.

Design units are mm on the medallion (the builder lands at a scale of about 1). y points down.
The terraces are scenery, so they fill exactly to the ring with no seams. The subject touches the
frame at only three points, which pins its scale and position: the lowest pool rests on the ring
at the bottom, the free-standing capital nearly touches the collar (a radial lead joins them), and
the lintel's end touches the ring on the right. The fit cannot land a long edge exactly on the ring
(its offsets step 0.15 mm), so nothing in the subject runs along the ring.
"""
import numpy as np
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, curve


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def clean(g):
    return set_precision(g.buffer(0), 0.002)


def hash01(x):
    """A fixed pseudo-random number in [0, 1) for a position (so textures never change between builds)."""
    return (np.sin(x * 12.9898 + 4.1) * 43758.5453) % 1.0


HOLE = np.array([17.5, 8.6])                  # hole centre (mm)
HALO_C, HALO_R = (10.5, 16.2), 4.1            # centred in his head: it tucks behind the collar, and below the
                                              # far bank it is hidden behind him

# ---- Brother Cornelius: the front's local coords (facing right, seat y = 0, rump x = 0), mirrored ----
S, OX = 1.25, 19.0
Y_WL, WL_LOCAL = 22.9, -3.4                   # his waterline (mm) and where it crosses his chest (local)
OY = Y_WL - S * WL_LOCAL
TILT, PIVOT = np.radians(10.0), (5.4, -5.8)   # his head is lifted a little: basking


def L(pts, w=1.0):
    """Local -> design: lift the head (weight w of the tilt) about the neck, then mirror and place."""
    out = []
    for p in pts:
        x, y = p[:2]
        a = TILT * (p[2] if len(p) > 2 else w)
        dx, dy = x - PIVOT[0], y - PIVOT[1]
        x, y = PIVOT[0] + dx * np.cos(a) + dy * np.sin(a), PIVOT[1] - dx * np.sin(a) + dy * np.cos(a)
        out.append((OX - S * x, OY + S * y))
    return out


def festoon(cusps, y_cusp, sags, p=0.7, n=24):
    """Lip line: a run of rounded scallops hanging between cusps (the cusps are sharp)."""
    pts = []
    for i in range(len(cusps) - 1):
        a, b = cusps[i], cusps[i + 1]
        A = sags[i] if np.ndim(sags) else sags
        for t in np.linspace(0, 1, n, endpoint=False):
            u = 2 * t - 1
            pts.append((a + (b - a) * t, y_cusp + A * (1 - u * u) ** p))
    pts.append((cusps[-1], y_cusp))
    return pts


def lunettes(cusps, y_top, depth, gap=0.8, p=0.62, n=28):
    """Separate half-moon pools in a row: flat water line on top, round lip below, white rims between."""
    out = []
    for i in range(len(cusps) - 1):
        a, b = cusps[i] + gap / 2, cusps[i + 1] - gap / 2
        D = depth[i] if np.ndim(depth) else depth
        pts = [(a + (b - a) * t, y_top + D * (1 - (2 * t - 1) ** 2) ** p) for t in np.linspace(0, 1, n)]
        out.append(Polygon(pts).buffer(0))
    return out


# ---- the terraces ----
YA_B = 18.2                                                     # far bank of his pool = the horizon
LIP_A = (24.0, [1.0, 1.0, 1.3, 1.1, 1.0, 1.0], [-4.0, 2.4, 6.6, 19.4, 28.6, 32.4, 40.0])   # his pool's lobed lip
YB_B, YC_B = 26.8, 30.6                                         # back edges of the lower rows
ROW_B = (1.7, [-4.0, 3.4, 9.4, 15.2, 21.0, 26.8, 32.4, 40.0])   # half-moon pools: depth, cusps
ROW_C = (1.59, [-4.0, 2.5, 8.5, 14.5, 20.5, 26.5, 32.5, 40.0])  # the middle one rests on the ring

# ---- the colonnade on the far bank, to the right ----
STYLO_TOP = 17.1
COLS = [25.25, 27.65, 30.15]                                    # shaft centres: one stands alone, two carry a lintel
CAP_TOP, CAP_H, SHAFT_W, CAP_W = 12.95, 1.05, 1.2, 1.75
LINTEL = (26.6, 31.06, 11.85, 12.95)                            # x0, x1 (its end touches the ring), top, bottom


def build(style):
    # ---------------- Brother Cornelius: the front's outline, mirrored, head lifted, cut at the waterline ----------------
    capy = smooth(L([
        (5.3, -8.1, 1), (6.6, -8.35, 1), (8.2, -8.3, 1), (9.6, -8.05, 1), (10.7, -7.7, 1),        # long flat head
        (11.2, -7.4, 1), (11.45, -6.9, 1), (11.5, -6.2, 1), (11.35, -5.6, 1), (11.0, -5.35, 1),   # square muzzle
        (10.3, -5.2, 1), (9.0, -5.1, 1), (7.8, -4.95, 1), (6.9, -4.75, 1), (6.4, -4.35, 0.85),   # jaw line, jowl
        (6.1, -3.9, 0.5), (6.2, -3.0, 0.15), (6.15, -1.8, 0), (5.9, -0.6, 0),                     # throat, chest
        (4.6, -0.05, 0), (2.0, -0.05, 0), (0.8, -0.3, 0),                                          # seat
        (0.15, -1.6, 0), (0.25, -3.2, 0), (0.95, -4.85, 0), (2.2, -6.2, 0.1), (3.5, -7.05, 0.3), (4.6, -7.45, 0.65),
    ]), n=12)
    ear = Point(*L([(5.6, -8.1)])[0]).buffer(0.46 * S, 24)
    wl = catmull([(-5, Y_WL - 0.1), (OX - S * 7, Y_WL - 0.1), (OX - S * 3.2, Y_WL + 0.12), (OX + 1, Y_WL - 0.1),
                  (40, Y_WL - 0.1)], n=10)
    above = Polygon(wl.tolist() + [(40, 0), (-5, 0)]).buffer(0)
    body = clean(unary_union([capy, ear]).intersection(above))

    # the little bird perched on his nose (facing left, like him): round head, short beak, cocked tail
    bx, by = L([(10.3, -7.92)])[0]
    BIRD = [(-1.22, -1.47), (-1.05, -1.74), (-0.72, -1.92), (-0.36, -1.84), (-0.16, -1.58), (0.35, -1.46),
            (0.85, -1.27), (1.72, -1.66), (1.86, -1.28), (1.02, -0.83), (0.55, -0.33), (0.0, -0.06),
            (-0.62, -0.26), (-0.98, -0.64), (-1.16, -1.06)]
    beak = [(-1.12, -1.52), (-1.7, -1.3), (-1.12, -1.08)]
    bird = clean(unary_union([smooth([(bx + x, by + y) for x, y in BIRD], n=10),
                              Polygon([(bx + x, by + y) for x, y in beak])]))
    bird_eye = (bx - 0.7, by - 1.42)

    # ---------------- the tortoise resting on the rim beside him (facing left too) ----------------
    lipA = festoon(LIP_A[2], LIP_A[0], LIP_A[1])
    TX, TY = 24.4, LIP_A[0] + 1.05
    def T(pts):
        return [(TX + x, TY + y) for x, y in pts]
    shell = smooth(T([(-2.35, 0.3), (-2.3, -0.9), (-1.6, -2.15), (-0.3, -2.75), (1.1, -2.6), (2.1, -1.8),
                      (2.6, -0.7), (2.6, 0.3)]), n=10)
    t_head = Polygon(catmull(T([(-2.0, 0.3), (-3.05, 0.3), (-3.1, -0.6), (-3.45, -1.15), (-4.05, -1.3),
                                (-4.4, -1.65), (-4.25, -2.1), (-3.75, -2.35), (-3.15, -2.25), (-2.6, -1.85),
                                (-2.1, -1.4), (-1.85, -0.8)]), closed=True, n=8)).buffer(0)    # level head, neck, front leg
    lip_cut = Polygon(lipA + [(40, 0), (-4, 0)]).buffer(0.04)                  # it sits on the lip, not below it
    shell = clean(shell.intersection(lip_cut))
    tortoise = clean(unary_union([shell, t_head]).intersection(lip_cut))
    scutes = [curve(T([(-0.75, 0.3), (-0.55, -1.2), (-0.85, -3.0)]), n=6),
              curve(T([(0.95, 0.3), (0.85, -1.2), (1.15, -3.0)]), n=6)]
    t_eye = (TX - 3.7, TY - 1.85)

    # ---------------- the colonnade: shafts, capitals, a lintel over the first two, the third broken ----------------
    shafts = [box(x - SHAFT_W / 2, CAP_TOP + CAP_H - 0.05, x + SHAFT_W / 2, STYLO_TOP + 0.05) for x in COLS]
    caps = [box(x - CAP_W / 2, CAP_TOP, x + CAP_W / 2, CAP_TOP + CAP_H) for x in COLS]
    lintel = Polygon([(LINTEL[0], LINTEL[3]), (LINTEL[0], LINTEL[2] + 0.3), (LINTEL[0] + 0.35, LINTEL[2]),   # broken end
                      (LINTEL[1], LINTEL[2]), (LINTEL[1], LINTEL[3])])
    lintel = lintel.union(box(COLS[1] + CAP_W / 2 - 0.05, LINTEL[3] - 0.05, COLS[2] - CAP_W / 2 + 0.05,
                              CAP_TOP + CAP_H))                       # stone between the two capitals (no slit)
    colonnade = clean(unary_union(shafts + caps + [lintel]))

    # ---------------- the lowest pool, resting on the ring at the bottom (it anchors the scale) ----------------
    anchor = clean(lunettes(ROW_C[1][3:5], YC_B, ROW_C[0], gap=1.4)[0])

    parts = [body, bird, tortoise, colonnade, anchor]

    # ---------------- leads ----------------
    neck = curve(L([(4.75, -8.6, 0.7), (5.05, -6.8, 0.8), (5.5, -5.2, 0.6), (6.3, -3.8, 0.4)]), n=10)   # head vs body
    leads = [body.exterior, bird.exterior, neck.intersection(body), tortoise.exterior,
             shell.exterior.intersection(tortoise.buffer(-0.01))]
    leads += [sc.intersection(shell) for sc in scutes]
    leads += [g.exterior for g in shafts + caps + [lintel]]

    head_c = Polygon(list(neck.coords) + [(-10, 30), (-10, 0)]).buffer(0)
    shafts_u = unary_union(shafts)

    def role_of(pt, pane):
        if bird.buffer(0.03).contains(pt):
            return "clear"
        if tortoise.buffer(0.03).contains(pt):
            return "scute" if shell.buffer(-0.05).contains(pt) else "clear"
        if body.buffer(0.03).contains(pt):
            return "fur_head" if head_c.contains(pt) else "fur"
        if anchor.buffer(0.03).contains(pt):
            return "pool"
        if shafts_u.buffer(-0.05).contains(pt):
            return "column"
        return "clear"                                        # capitals, lintel: bright stone

    # ---------------- textures (mm) ----------------
    def fur_lines(pane, ctx, ang_deg, pitch=0.42, dash=0.5, gap=0.38):
        """Short staggered strokes: fur."""
        reg = pane.buffer(-0.12)
        if reg.is_empty:
            return []
        a = np.radians(ang_deg)
        u = np.array([np.cos(a), np.sin(a)]); n = np.array([-u[1], u[0]])
        c = np.array(reg.centroid.coords[0]); R = 9.0
        out = []
        for j, o in enumerate(np.arange(-R, R, pitch)):
            s = -R + (j % 2) * (dash + gap) / 2
            while s < R:
                p0 = c + n * o + u * s
                out.append(LineString([p0, p0 + u * dash]).intersection(reg))
                s += dash + gap
        return out

    def pool(pane, ctx):
        """Still water: long level dashes."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        out = []
        for j, y in enumerate(np.arange(y0 + 0.28, y1, 0.42)):
            x = x0 - (0.9 if j % 2 else 0.0)
            while x < x1:
                out.append(LineString([(x, y), (x + 1.6, y)]).intersection(reg))
                x += 2.0
        return out

    RIP_C = (OX - S * 3.2, Y_WL + 0.1)                         # the ripples spread from his chest

    def ripples(pane, ctx):
        """His pool: rings of ripples spreading from where he sits, flattened by the view."""
        reg = pane.buffer(-0.1)
        c = ctx.Tp([RIP_C])[0]
        th = np.linspace(0, 2 * np.pi, 361)
        return [LineString(np.c_[c[0] + a * np.cos(th), c[1] + a / 4.2 * np.sin(th)]).intersection(reg)
                for a in np.arange(5.2, 30, 1.9)]

    def scute(pane, ctx):
        """Shell plates: a plain diagonal hatch (a darker shell than the head)."""
        reg = pane.buffer(-0.1)
        x0, y0, x1, y1 = pane.bounds
        h = (y1 - y0) + (x1 - x0)
        return [LineString([(x0 + t, y1), (x0 + t + h, y1 - h)]).intersection(reg) for t in np.arange(-h, h, 0.42)]

    def travertine(pane, ctx):
        """White travertine: a few icicle drips under each pool lip, longest under its deepest part."""
        reg = pane.buffer(-0.12)
        if reg.is_empty:
            return []
        x0, y0, x1, y1 = pane.bounds
        xs = np.arange(x0 + 0.3, x1, 0.62)
        spans = []
        for x in xs:
            v = LineString([(x, y0 - 1), (x, y1 + 1)]).intersection(reg)
            segs = [g for g in getattr(v, "geoms", [v]) if not g.is_empty]
            if not segs:
                spans.append(None)
                continue
            top = min(segs, key=lambda g: min(c[1] for c in g.coords))           # the stretch right under the lip
            ys = [c[1] for c in top.coords]
            spans.append((min(ys), max(ys)))
        known = [sp[0] for sp in spans if sp is not None]
        if not known:
            return []
        ref = min(known)
        out = []
        for x, sp in zip(xs, spans):
            h = hash01(round(x, 2))
            if sp is None or sp[0] - ref < 0.4 or h < 0.4 or sp[1] - sp[0] < 0.8:   # no drips in shallow corners
                continue
            ln = min((0.2 + 0.5 * (sp[0] - ref)) * (0.55 + h), 1.4, 0.75 * (sp[1] - sp[0]))
            out.append(LineString([(x, sp[0]), (x, sp[0] + ln)]))
        return out

    def column(pane, ctx):
        """Fluted shaft: two fine vertical flutes."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        cx = (x0 + x1) / 2
        return [LineString([(x, y0 - 1), (x, y1 + 1)]).intersection(reg) for x in (cx - 0.22, cx + 0.22)]

    STEAM = [[(17.9, 18.0), (17.6, 17.3), (18.05, 16.6), (17.85, 16.1)],
             [(19.8, 18.0), (19.45, 17.1), (19.95, 16.1), (19.6, 15.3), (19.85, 14.9)],
             [(21.8, 18.0), (21.45, 17.0), (21.95, 15.9), (21.6, 14.9), (21.9, 14.1)]]

    def steam(pane, ctx):
        """Warm air over the pool: three wisps of steam, painted (each a few tight strokes)."""
        reg = pane.buffer(-0.15)
        out = []
        for w in STEAM:
            c = ctx.Tp(catmull(w, n=10))
            d = np.gradient(c, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
            nrm = np.c_[-d[:, 1], d[:, 0]]
            for k in (-1.5, -0.5, 0.5, 1.5):
                out.append(LineString(c + nrm * 0.04 * k).intersection(reg))
        return out

    # ---------------- scenery (design units = mm, mapped with ctx.T) ----------------
    def scenery(ctx, fr):
        regs = []
        # his pool: still water with a lobed white lip, and the travertine face under it
        waterA = Polygon(lipA + [(40, YA_B), (-4, YA_B)]).buffer(0)
        regs.append({"poly": ctx.T(box(-5, YA_B, 40, YB_B)), "role": "travertine"})
        regs.append({"poly": ctx.T(clean(waterA)), "role": "ripples"})
        # the lower terraces: half-moon pools on white rock
        for yb, y_next, (D, cusps) in ((YB_B, YC_B, ROW_B), (YC_B, 40, ROW_C)):
            regs.append({"poly": ctx.T(box(-5, yb, 40, y_next)), "role": "travertine"})
            for pl in lunettes(cusps, yb, D, gap=0.8 if yb == YB_B else 1.4):
                regs.append({"poly": ctx.T(clean(pl)), "role": "pool"})

        # steam: a clear wedge of warm air between two rays, over the pool, from his halo to the colonnade;
        # its right edge runs from the collar to the lintel's corner
        hc = HOLE
        def ray_pt(p, far=30):
            v = np.array(p) - hc
            return tuple(hc + v / np.linalg.norm(v) * far)
        wedge = Polygon([tuple(hc), ray_pt(HALO_C), ray_pt((COLS[0] - CAP_W / 2, CAP_TOP))])     # the halo bounds it
        wedge = wedge.intersection(box(0, 0, COLS[0], YA_B))
        regs.append({"poly": ctx.T(wedge), "role": "steam"})
        # shade inside the colonnade, under the lintel
        regs.append({"poly": ctx.T(box(COLS[1], LINTEL[3] - 0.1, COLS[2], STYLO_TOP + 0.1)), "role": "dark"})
        # the step the colonnade stands on
        regs.append({"poly": ctx.T(box(COLS[0] - 1.3, STYLO_TOP, 40, YA_B + 0.2)), "role": "clear"})
        return regs

    textures = {
        "fur": lambda p, ctx: fur_lines(p, ctx, 155),
        "fur_head": lambda p, ctx: fur_lines(p, ctx, 185, pitch=0.5),
        "pool": pool,
        "ripples": ripples,
        "scute": scute,
        "travertine": travertine,
        "column": column,
        "steam": steam,
    }

    # closed, contented eye: a smooth lid (three tight strokes); a small smile
    lid = []
    for d in (0.0, 0.035, 0.07):
        t = np.linspace(-1, 1, 9)
        lid.append(LineString(L([(7.4 + 0.5 * tt, -7.5 + 0.17 * (1 - tt * tt) + d) for tt in t])))
    details = lid + [curve(L([(11.2, -5.9), (10.8, -5.66), (10.25, -5.7), (9.95, -5.88)]), n=6)]       # mouth

    return Subject(
        name="cornelius-capybara-hierapolis",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=details,
        eyes=[(bird_eye, 0.15), (t_eye, 0.15)],
        halo=(HALO_C, HALO_R),
        avoid=[LineString([(bx + 1.8, by - 1.4), (bx - 1.7, by - 1.3)])]                      # the bird
              + [LineString([(x, STYLO_TOP), (x, CAP_TOP)]) for x in COLS],                 # the columns
        scenery=scenery,
        textures=textures,
    )
