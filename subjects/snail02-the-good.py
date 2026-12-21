"""Snail 02, "the Good" - a righteous snail, seen by the Lord, filled with the Holy Spirit.

Built on the reference snail. The eye stalks lift toward heaven, and the Holy
Spirit comes down out of the sunburst as a white dove (profile, wings raised,
diving), its beak reaching for the snail's upturned eye.

The dove sits in the upper-right shoulder, the only free space beside the hole
collar. DOVE was picked by sweeping positions: it keeps the snail at ~0.335
mm/unit, resting on the bottom ring, with ~0.6 mm between dove and stalk.

Design units match subjects/snail.py. Side view, facing right, y points down.
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, tube

NOMINAL_K = 0.345          # expected mm per unit, only used to size leads and dots up front
DOVE = {"center": (74.0, 6.0), "scale": 1.1, "rot_deg": -35.0}


def build(style):
    U = lambda mm: mm / NOMINAL_K

    # ---- shell: logarithmic spiral ----
    C = np.array([36.0, 29.0]); R_end, g = 20.0, 1.75
    b = np.log(g) / (2 * np.pi); phi_end = np.radians(62)
    r = lambda ph: R_end * np.exp(b * (ph - phi_end))
    P = lambda ph, rr: np.c_[C[0] + rr * np.cos(ph), C[1] + rr * np.sin(ph)]
    ph_o = np.linspace(phi_end - 2 * np.pi, phi_end, 1500)
    shell = Polygon(P(ph_o, r(ph_o))).buffer(0)

    # ---- body, eye stalks, lower tentacles ----
    foot_pts = [
        (15.5, 49.6), (20, 52.8), (28, 55.0), (37, 56.0), (46, 55.8), (54, 54.6), (61, 52.4),
        (66.6, 49.4), (70.2, 45.8), (71.0, 41.8), (70.0, 38.0), (67.6, 35.4), (64.2, 34.2),
        (60.6, 34.8), (57.4, 36.8), (54.0, 39.6), (50, 40.0), (44, 37.5), (36, 37.5), (31, 38.0),
        (28.5, 39.4), (25.8, 42.4), (22.4, 45.4), (18.8, 47.6),
    ]
    body = Polygon(catmull(foot_pts, closed=True)).buffer(0)
    # stalks lifted toward the dove: gazing up to heaven
    tA_c = catmull([(60.2, 36.0), (60.6, 27.0), (61.4, 19.0), (62.4, 12.8)], n=30)   # far stalk
    tB_c = catmull([(64.0, 35.0), (67.4, 26.8), (70.8, 19.6), (73.6, 14.0)], n=30)   # near stalk
    wA, wB, kA, kB = (2.6, 1.4), (3.0, 1.6), 1.55, 1.75
    tA, tB = tube(tA_c, *wA), tube(tB_c, *wB)
    knobA, knobB = Point(*tA_c[-1]).buffer(kA, 48), Point(*tB_c[-1]).buffer(kB, 48)
    lA_c = catmull([(67.8, 46.4), (70.4, 47.6), (72.0, 47.9)], n=20)
    lB_c = catmull([(69.6, 42.4), (71.9, 41.8), (73.3, 41.0)], n=20)
    lA, lB = tube(lA_c, 2.0, 1.4), tube(lB_c, 2.1, 1.45)
    animal = unary_union([body, tA, tB, knobA, knobB, lA, lB]).buffer(0.15).buffer(-0.15)
    stalks = [tA, tB, lA, lB]
    stalk_only = unary_union(stalks + [knobA, knobB]).difference(body)

    leads = []
    # shell: suture spiral, aperture lip, cuts across each whorl
    theta_tot = -np.log(U(0.9) / R_end) / b
    ph = phi_end - np.linspace(theta_tot, 0, 3000)
    leads.append(LineString(P(ph, r(ph))))
    uu = np.linspace(0, 1, 30)
    ap_in = r(phi_end - 2 * np.pi)
    leads.append(LineString(P(np.full(30, phi_end), ap_in + uu * (R_end - ap_in))))

    def growth_curve(phi_, bow=0.09):
        u = np.linspace(0, 1, 40)
        ph_u = phi_ + bow * np.sin(np.pi * u) - 0.035 * u
        rin, rout = r(ph_u - 2 * np.pi), r(ph_u)
        return LineString(P(ph_u, rin + u * (rout - rin)))

    cuts_phi, phi = [], phi_end
    while True:
        band = r(phi) - r(phi - 2 * np.pi)
        phi -= np.radians(40 if band > U(3.0) else 58 if band > U(2.0) else 95)
        if r(phi) - r(phi - 2 * np.pi) < U(1.1):
            break
        cuts_phi.append(phi)
        leads.append(growth_curve(phi).intersection(shell))

    # body: foot strip + sweeping cuts that follow the form
    bottom = catmull(foot_pts[:10], n=30)
    leads.append(LineString(bottom + [0, -U(0.95)]).intersection(body.buffer(-0.15)).difference(shell))
    foot = Polygon(np.vstack([bottom + [0, 3], (bottom + [0, -U(0.95)])[::-1]])).buffer(0).intersection(body)
    sweeps = [
        [(22.5, 44.5), (25.6, 48.4), (27.0, 54.0)],
        [(32.0, 39.5), (35.8, 46.0), (37.6, 54.5)],
        [(43.5, 38.0), (47.0, 45.6), (48.6, 54.5)],
        [(56.6, 37.4), (58.2, 44.2), (59.4, 53.0)],     # neck / head
    ]
    for cp in sweeps:
        leads.append(LineString(catmull(cp, n=20)).intersection(body).difference(shell.buffer(0.06)))
    head_x = LineString(catmull(sweeps[-1], n=20)).centroid.x
    for st in stalks:
        leads.append(body.exterior.intersection(st.buffer(0.06)))

    # ---- the Holy Spirit: a dove in profile, wings raised, diving down toward the snail ----
    # drawn in its own local frame (facing -x, y down), then rotated, scaled and placed by DOVE
    DOVE_C, DOVE_S, DOVE_ROT = np.array(DOVE["center"]), DOVE["scale"], np.radians(DOVE["rot_deg"])
    cr, sr = np.cos(DOVE_ROT), np.sin(DOVE_ROT)
    dv = lambda pts: np.array([DOVE_C + DOVE_S * np.array([x * cr - y * sr, x * sr + y * cr]) for x, y in pts])
    dpoly = lambda pts: Polygon(catmull(dv(pts), closed=True)).buffer(0)
    d_body = dpoly([(-4.8, -1.4), (-2.5, -2.4), (0.5, -2.1), (3.5, -1.1), (6.0, 0.1), (3.5, 1.7),
                    (0.5, 2.4), (-2.6, 2.2), (-4.8, 1.0)])
    d_head = Point(*dv([(-5.5, -1.5)])[0]).buffer(2.0 * DOVE_S, 48)
    d_beak = Polygon(dv([(-7.0, -2.3), (-9.2, -1.3), (-7.0, -0.6)]))
    d_tail = dpoly([(3.6, -0.7), (9.4, -1.9), (10.6, 0.3), (9.8, 2.7), (3.6, 1.5)])
    d_wing = dpoly([(-2.2, -1.6), (-2.3, -4.0), (-1.4, -7.0), (0.6, -9.8), (3.4, -11.9), (6.6, -12.8),
                    (5.6, -10.6), (5.8, -8.2), (4.9, -5.4), (3.2, -2.4), (1.6, -1.2)])
    d_wing_far = dpoly([(-3.6, -2.0), (-4.4, -5.2), (-4.0, -8.4), (-2.6, -10.2), (-1.0, -6.0), (-0.6, -2.0)])
    dove = unary_union([d_body, d_head, d_beak, d_tail, d_wing, d_wing_far]).buffer(0.1).buffer(-0.1)
    d_cov_line = LineString(catmull(dv([(0.6, -1.0), (1.0, -4.0), (2.6, -7.8), (5.0, -11.2), (7.4, -14.0)]), n=24))
    d_coverts = Polygon(list(d_cov_line.coords) + [tuple(p) for p in dv([(-8, -16), (-8, 0)])]).buffer(0).intersection(d_wing)
    d_wing_root = dv([(1.0, -1.2)])[0]
    d_axis = LineString(dv([(-9.2, -1.3), (10.6, 0.3)]))
    leads += [d_wing.exterior, d_wing_far.exterior.difference(d_wing.buffer(0.05)), d_tail.exterior, d_cov_line,
              LineString(catmull(dv([(-3.6, 1.8), (-3.9, 0.0), (-3.6, -2.2)]), n=10))]     # neck: head | body

    # ---- which texture each glass piece gets ----
    def shell_seg(pt):
        q = np.array(pt.coords[0])
        rho = np.linalg.norm(q - C); th = np.arctan2(q[1] - C[1], q[0] - C[0])
        phi_ = th + 2 * np.pi * np.floor((phi_end - th) / (2 * np.pi))
        while phi_ > phi_end:
            phi_ -= 2 * np.pi
        for _ in range(12):
            if r(phi_ - 2 * np.pi) <= rho <= r(phi_) + 1e-6:
                break
            phi_ -= 2 * np.pi
        return sum(1 for c in cuts_phi if c > phi_)

    def role_of(pt, pane):
        if dove.buffer(0.2).contains(pt):
            if d_coverts.contains(pt):
                return "clear"
            if d_wing.contains(pt) or d_wing_far.contains(pt) or d_tail.contains(pt):
                return "dove_quills"
            return "clear"
        if shell.buffer(-0.03).contains(pt):
            if pane.area < (0.6 / NOMINAL_K ** 2):
                return "clear"
            return "shell_growth" if shell_seg(pt) % 2 == 0 else "gold"
        if stalk_only.contains(pt):
            return "stalk_wrinkles"
        if foot.contains(pt):
            return "foot_fringe"
        if pt.x > head_x:
            return "face"
        return "skin"

    # ---- custom painted textures (work in mm, use ctx to convert) ----
    def shell_growth(pane, ctx):
        reg = pane.buffer(-0.07)
        out, phi_ = [], phi_end
        while (r(phi_) - r(phi_ - 2 * np.pi)) * ctx.k >= 0.6:
            out.append(ctx.T(growth_curve(phi_, 0.07)).intersection(reg))
            phi_ -= 0.36 / (r(phi_) * ctx.k)
        return out

    def foot_fringe(pane, ctx):
        reg = pane.buffer(-0.1)
        bm = ctx.Tp(bottom)
        out, x = [], bm[0, 0] + 0.4
        while x < bm[-1, 0]:
            yb = np.interp(x, bm[:, 0], bm[:, 1])
            out.append(LineString([(x, yb), (x + 0.14, yb - 1.2)]).intersection(reg))
            x += 0.36
        return out

    def stalk_wrinkles(pane, ctx):
        reg = pane.buffer(-0.08)
        out = []
        for cp, (w0, w1), kn in ((tA_c, wA, kA), (tB_c, wB, kB)):
            c = LineString(ctx.Tp(cp)); s = 0.5
            while s < c.length - kn * ctx.k - 0.3:
                p = np.array(c.interpolate(s).coords[0]); q = np.array(c.interpolate(s + 0.02).coords[0])
                t = (q - p) / np.linalg.norm(q - p); nrm = np.array([-t[1], t[0]])
                w = (w0 + (w1 - w0) * s / c.length) * ctx.k / 2
                out.append(LineString([p + nrm * w * kk + t * 0.12 * (1 - kk * kk)
                                       for kk in np.linspace(-1, 1, 9)]).intersection(reg))
                s += 0.38
        return out

    def dove_quills(pane, ctx):
        """Flight feathers: fine quill lines fanning out from the shoulder (or tail root)."""
        reg = pane.buffer(-0.08)
        roots = [dv([(2.6, 0.4)])[0], d_wing_root, dv([(-2.0, -1.0)])[0]]
        src = np.array(ctx.Tp([min(roots, key=lambda q: Point(*q).distance(ctx.Tinv(pane)))])[0])
        far = max(np.hypot(*(np.array(c) - src)) for c in pane.exterior.coords)
        n = int(2 * np.pi * far / 0.38)
        out = []
        for i in range(n):
            a = 2 * np.pi * i / n
            out.append(LineString([src, src + far * 1.05 * np.array([np.cos(a), np.sin(a)])]).intersection(reg))
        return out

    return Subject(
        name="snail02-the-good",
        parts=[shell, animal, dove],
        leads=leads,
        role_of=role_of,
        details=[LineString(catmull([(68.4, 45.2), (69.5, 44.7), (70.1, 43.9)], n=10)),     # mouth
                 LineString(catmull([(64.0, 38.2), (66.2, 39.6), (67.4, 41.8)], n=10))],    # cheek
        eyes=[(dv([(-6.0, -2.0)])[0], U(0.17)), (tA_c[-1] + [0.2, -0.3], U(0.24)), (tB_c[-1] + [0.3, -0.25], U(0.27))],
        halo=((63.4, 36.6), U(3.9)),
        avoid=[LineString(tA_c), LineString(tB_c), d_axis],
        textures={"shell_growth": shell_growth, "foot_fringe": foot_fringe, "stalk_wrinkles": stalk_wrinkles,
                  "dove_quills": dove_quills},
    )
