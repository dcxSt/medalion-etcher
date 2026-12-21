"""Snail 03, "the Persecuted" - a martyr snail, shot through with arrows, unbowed.

St. Sebastian iconography: arrows from the upper left stand in the shell, and the
snail, haloed, still lifts its eyes toward heaven, where the martyr's crown ("be
faithful unto death, and I will give thee a crown of life") comes down from the
sunburst at the upper right.

Arrows fill the upper-left shoulder and the crown the upper-right one: the only
free space beside the hole collar, so the snail keeps close to full size.

Design units match subjects/snail.py. Side view, facing right, y points down.
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import Subject, catmull, tube

NOMINAL_K = 0.345          # expected mm per unit, only used to size leads and dots up front
# martyr's crown: centre of its band, size, tilt
CROWN = {"center": (76.0, 6.0), "scale": 1.0, "rot_deg": 0.0}
# arrows: (aim point inside the shell, direction of flight in degrees, length outside the shell)
ARROWS = [((30.0, 22.0), 50.0, 17.0), ((28.0, 25.0), 30.0, 17.0), ((28.0, 30.0), 10.0, 14.5)]


def flat_pts(g):
    """All vertices of a (multi)line geometry."""
    geoms = getattr(g, "geoms", [g])
    return [np.array(c) for gg in geoms for c in gg.coords]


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
    # stalks lifted toward heaven: unbowed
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

    # ---- arrows standing in the shell ----
    SHAFT_W, FLETCH_L, FLETCH_W = 2.7, 7.0, 4.8
    arrows, fletches, shafts_c = [], [], []
    for aim, ang, L in ARROWS:
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); nrm = np.array([-d[1], d[0]])
        aim = np.array(aim)
        hit = LineString([tuple(aim - d * 60), tuple(aim)]).intersection(shell)
        E = np.array(min(flat_pts(hit), key=lambda q: np.dot(q, d)))       # where the arrow meets the shell
        tail = E - d * L
        c = [tuple(E + d * 1.5), tuple(tail)]
        shaft = tube(c, SHAFT_W, SHAFT_W)
        f0 = tail + d * 0.4                                                  # back end of the feathers
        fl = Polygon([tuple(f0), tuple(f0 + d * 1.6 + nrm * FLETCH_W / 2), tuple(f0 + d * FLETCH_L + nrm * FLETCH_W / 2),
                      tuple(f0 + d * (FLETCH_L + 2.2)), tuple(f0 + d * FLETCH_L - nrm * FLETCH_W / 2),
                      tuple(f0 + d * 1.6 - nrm * FLETCH_W / 2)])
        arrows += [shaft, fl]; fletches.append((fl, d)); shafts_c.append(LineString(c))
        leads.append(fl.exterior)
    arrow_geom = unary_union(arrows)

    # ---- the martyr's crown, coming down from heaven ----
    CC, CS, CR = np.array(CROWN["center"]), CROWN["scale"], np.radians(CROWN["rot_deg"])
    cr_, sr_ = np.cos(CR), np.sin(CR)
    cv = lambda pts: [tuple(CC + CS * np.array([x * cr_ - y * sr_, x * sr_ + y * cr_])) for x, y in pts]
    c_band = Polygon(catmull(cv([(-6.2, 0.0), (0, 0.6), (6.2, 0.0), (6.0, 3.6), (0, 4.4), (-6.0, 3.6)]), closed=True)).buffer(0)
    c_points = Polygon(cv([(-6.2, 0.4), (-7.4, -6.2), (-3.4, -2.2), (0, -8.2), (3.4, -2.2), (7.4, -6.2), (6.2, 0.4), (0, 1.0)])).buffer(0)
    c_pearls = [Point(*cv([q])[0]).buffer(1.35 * CS, 32) for q in [(-7.4, -6.6), (0, -8.8), (7.4, -6.6)]]
    crown = unary_union([c_band, c_points] + c_pearls).buffer(0.15).buffer(-0.15)
    leads.append(c_band.exterior)                              # band | points
    leads += [pp.exterior for pp in c_pearls]
    crown_axis = LineString(cv([(0, 4.4), (0, -9.0)]))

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
        if crown.buffer(0.2).contains(pt):
            if any(pp.contains(pt) for pp in c_pearls):
                return "clear"
            return "red" if c_band.contains(pt) else "gold"
        if arrow_geom.buffer(0.05).contains(pt) and not shell.buffer(-0.5).contains(pt):
            return "fletching" if any(f.contains(pt) for f, _ in fletches) else "clear"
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

    def fletching(pane, ctx):
        """Feather barbs: short lines swept back from the shaft on both sides."""
        reg = pane.buffer(-0.07)
        f, d = min(fletches, key=lambda fd: fd[0].distance(ctx.Tinv(pane).representative_point()))
        n = np.array([-d[1], d[0]])
        F = ctx.T(f); c0_ = np.array(F.centroid.coords[0]); Lm = F.length
        out = []
        for s_ in np.arange(-Lm / 3, Lm / 3, 0.3):
            p = c0_ + d * s_
            for sg in (1, -1):
                out.append(LineString([p, p + (sg * n - d * 0.9) * 2.0]).intersection(reg))
        return out

    return Subject(
        name="snail03-the-persecuted",
        parts=[shell, animal, crown, arrow_geom],
        leads=leads,
        role_of=role_of,
        details=[LineString(catmull([(68.4, 45.2), (69.5, 44.7), (70.1, 43.9)], n=10)),     # mouth
                 LineString(catmull([(64.0, 38.2), (66.2, 39.6), (67.4, 41.8)], n=10))],    # cheek
        eyes=[(cv([(-3.4, 2.2)])[0], U(0.2)), (cv([(0, 2.6)])[0], U(0.2)), (cv([(3.4, 2.2)])[0], U(0.2)), (tA_c[-1] + [0.2, -0.3], U(0.24)), (tB_c[-1] + [0.3, -0.25], U(0.27))],
        halo=((63.4, 36.6), U(3.9)),
        avoid=[LineString(tA_c), LineString(tB_c), crown_axis] + shafts_c,
        textures={"shell_growth": shell_growth, "foot_fringe": foot_fringe, "stalk_wrinkles": stalk_wrinkles,
                  "fletching": fletching},
    )
