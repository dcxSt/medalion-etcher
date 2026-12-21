"""Phineas the Pufferfish - the character, shared by both sides of his medallion.

    subjects/phineas-pufferfish.py         front: the coin in the fish's mouth (Matthew 17:27)
    subjects/phineas-pufferfish-tobias.py  reverse: Tobias and the fish (Tobit 6:2)

One fish, drawn once, in two states:
  * "puffed"  - blown up with indignation: a near-perfect ball bristling with short black spines,
                the little fins and fan tail sticking out of it, the pursed lips at the front;
  * "sleek"   - the young fish, not yet blown up: a blunt-headed torpedo with the same face.
Both share his marks: one big round eye with a heavy lid that slants down toward the snout (he is
indignant), a round pupil glaring from under it, small pursed lips, a little fan-shaped pectoral fin
swept up and back behind the gill line, dorsal and anal fins far back, a rounded fan tail, a
spiny, spotted back over a pale belly (the belly line runs back from under the lips).

Also here: the shared textures (spines, fin rays, hatching) and `tidy`, which folds sliver pieces of
scenery into their neighbours (adapted from _lupo_wolf_common.py).

Local frame: facing RIGHT (+x), y down, origin at the middle of the body, mm at scale s = 1.
`Puffer(form, H, s, rot, mirror, bend)` places him: an optional arch along the body (`bend`,
radians per mm: + arches the back up), a mirror (to face left), a rotation (degrees, + turns the
nose down, as y points down), the scale and the position H.
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import transform, unary_union

from medallion_lib import catmull, flat, polys


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def hash01(x):
    return (np.sin(x * 12.9898 + 78.233) * 43758.5453) % 1.0


# ---------------------------------------------------------------------------
# the two forms, facing right (+x), y down, mm at s = 1
# ---------------------------------------------------------------------------
R_BALL = 7.0


def _puffed():
    R = R_BALL
    body = []
    for th in np.radians(np.arange(-162, 163, 12)):          # the ball, a little fuller in the belly
        r = R * (1 + 0.03 * np.sin(th))
        body.append((r * np.cos(th), r * np.sin(th)))
    body += [(-6.95, 1.35), (-7.95, 1.0), (-7.95, -1.0), (-6.95, -1.35)]   # the tail stalk, out of the back
    return dict(
        body=body, body_n=10,
        centre=(0.0, 0.0),
        eye=((3.55, -2.75), 1.95),
        lid=(-0.78, 0.08),             # the lid line's height at the back and front of the eye (fractions of r)
        pupil=((0.42, 0.22), 0.36),    # pupil centre (fractions of r from the eye centre) and radius (fraction)
        lips=[(6.6, -0.55), (7.35, -0.55), (7.95, -0.2), (8.15, 0.35), (7.95, 0.9), (7.35, 1.25), (6.6, 1.25)],
        lip_line=[(8.2, 0.35), (7.75, 0.38), (7.35, 0.33)],
        tail=[(-7.6, -1.1), (-9.3, -2.25), (-10.6, -2.6), (-11.3, -1.5), (-11.45, 0.0), (-11.3, 1.5),
              (-10.6, 2.6), (-9.3, 2.25), (-7.6, 1.1)],
        tail_root=-7.95,
        dorsal=[(-4.53, -4.38), (-5.88, -5.56), (-6.72, -5.91), (-7.38, -5.65), (-7.6, -4.9), (-7.2, -4.24), (-5.56, -2.96)],
        anal=[(-4.53, 4.38), (-5.88, 5.56), (-6.72, 5.91), (-7.38, 5.65), (-7.6, 4.9), (-7.2, 4.24), (-5.56, 2.96)],
        pectoral=[(1.05, -0.95), (0.25, -2.05), (-0.7, -2.85), (-1.5, -2.65), (-2.15, -2.05), (-2.5, -1.2),
                  (-2.25, -0.35), (-1.25, 0.3), (0.2, 0.65), (1.3, 0.5)],     # a little fan swept up and back
        pec_root=(1.2, -0.2),
        gill=[(1.9, -7.4), (1.55, -5.3), (1.1, -3.0), (1.0, -1.6), (1.1, -0.4)],
        gill_low=[(1.2, 0.0), (1.5, 1.6), (2.0, 3.6)],
        belly=[(7.4, 2.0), (5.5, 2.75), (3.0, 3.3), (0.0, 3.45), (-3.0, 3.2), (-4.7, 2.95), (-5.5, 3.3), (-5.95, 3.9)],
        parallels=[],
        belly_splits=[[(-1.0, 3.3), (-0.9, 5.2), (-0.6, 7.6)]],
        spines=dict(skip=[(-22, 26), (-167, -133), (133, 167), (166, 194)], step=11.0, base=0.3, length=0.8,
                    tilt=8.0),
    )


def _sleek():
    body = [(5.75, -0.6), (5.5, -1.55), (4.65, -2.45), (3.3, -2.95), (1.5, -3.05), (-0.7, -2.8), (-2.6, -2.25),
            (-3.9, -1.75), (-4.9, -1.3), (-5.9, -0.95), (-6.75, -0.85),
            (-6.75, 0.85), (-5.9, 0.95), (-4.9, 1.3), (-3.9, 1.75), (-2.4, 2.3), (-0.2, 2.6), (2.0, 2.55),
            (3.9, 2.25), (5.15, 1.6), (5.75, 0.8)]
    return dict(
        body=body, body_n=12,
        centre=(0.0, 0.0),
        eye=((3.45, -1.05), 1.32),
        lid=(-0.78, 0.08),
        pupil=((0.42, 0.22), 0.36),
        lips=[(5.25, -0.75), (5.95, -0.68), (6.45, -0.35), (6.6, 0.05), (6.45, 0.45), (5.95, 0.8), (5.25, 0.85)],
        lip_line=[(6.65, 0.05), (6.3, 0.07), (5.95, 0.03)],
        tail=[(-6.55, -0.75), (-7.9, -2.0), (-9.0, -2.35), (-9.65, -1.25), (-9.8, 0.0), (-9.65, 1.25),
              (-9.0, 2.35), (-7.9, 2.0), (-6.55, 0.75)],
        tail_root=-6.75,
        dorsal=[(-3.75, -1.65), (-4.35, -2.85), (-5.1, -3.75), (-5.95, -3.7), (-6.05, -2.85), (-5.35, -1.0)],
        anal=[(-3.75, 1.65), (-4.35, 2.85), (-5.1, 3.75), (-5.95, 3.7), (-6.05, 2.85), (-5.35, 1.0)],
        pectoral=[(1.75, -0.45), (1.05, -1.2), (0.35, -1.65), (-0.25, -1.5), (-0.7, -1.05), (-0.85, -0.45),
                  (-0.5, 0.1), (0.5, 0.45), (1.85, 0.45)],
        pec_root=(1.85, 0.0),
        gill=[(2.25, -3.3), (1.95, -2.0), (1.7, -0.9), (1.8, 0.0)],
        gill_low=[(1.9, 0.2), (2.1, 1.3), (2.3, 1.9)],
        belly=[(6.15, 0.85), (4.0, 1.35), (1.5, 1.6), (-1.0, 1.55), (-3.4, 1.25), (-5.4, 0.7), (-7.0, 0.4)],
        parallels=[[(-2.0, -3.0), (-2.45, -1.2), (-2.5, 0.4), (-2.3, 1.6)]],
        belly_splits=[],
        spines=None,
    )


FORMS = {"puffed": _puffed, "sleek": _sleek}


# ---------------------------------------------------------------------------
# the fish
# ---------------------------------------------------------------------------
class Puffer:
    """Phineas placed on the medallion (design units = mm at the subject's scale).

    form: "puffed" or "sleek". H: where the middle of his body goes. s: scale. rot: degrees (y down, so
    + turns his nose down when facing right). mirror: face left. bend: arch along the body (radians per
    local mm, + arches the back up, so nose and tail drop). gaze: pupil offset, as fractions of the eye's
    radius (from the default, under the lid at the front). lid: (back, front) heights of the lid line.
    """

    def __init__(self, form="puffed", H=(0, 0), s=1.0, rot=0.0, mirror=False, bend=0.0, gaze=None, lid=None):
        F = FORMS[form]()
        self.form, self.F = form, F
        self.H, self.s, self.rot, self.mirror, self.bend = np.asarray(H, float), s, rot, mirror, bend
        M = self.map_geom
        Pp = self.map_pt

        # --- outline parts (local -> placed) ---
        body_l = smooth(F["body"], n=F["body_n"])
        lips_l = smooth(F["lips"], n=10)
        tail_l = smooth(F["tail"], n=10)
        dors_l = smooth(F["dorsal"], n=10)
        anal_l = smooth(F["anal"], n=10)
        pec_l = smooth(F["pectoral"], n=10).intersection(body_l.buffer(-0.35))
        ec, er = F["eye"]
        eye_l = Point(*ec).buffer(er, 72)

        self.body = M(body_l)
        self.lips = M(lips_l)
        self.tail = M(tail_l)
        self.dorsal = M(dors_l)
        self.anal = M(anal_l)
        self.pectoral = M(pec_l)
        self.eye_c = np.array(Pp(ec))
        self.eye_r = er * s
        self.eye = Point(*self.eye_c).buffer(self.eye_r, 72)

        # spines: short black thorns standing out of the ball's outline (puffed only)
        self.spines = []
        if F["spines"]:
            sp = F["spines"]
            ring = body_l.exterior
            L = ring.length
            for d in np.arange(0, L, sp["step"] * np.pi / 180 * R_BALL):
                p = np.array(ring.interpolate(d).coords[0])
                th = np.degrees(np.arctan2(p[1], p[0]))
                if any(a <= th <= b or a <= th + 360 <= b for a, b in sp["skip"]):
                    continue
                q = np.array(ring.interpolate((d + 0.05) % L).coords[0]) - np.array(ring.interpolate((d - 0.05) % L).coords[0])
                t = q / np.linalg.norm(q)
                n = np.array([t[1], -t[0]])                       # outward (the ring runs clockwise on screen)
                if body_l.contains(Point(*(p + n * 0.2))):
                    n = -n
                a = np.radians(sp["tilt"]) * (1 if p[1] < 0 else -1) * (1 if p[0] < 0 else -1)
                ca, sa = np.cos(a), np.sin(a)
                nt = np.array([ca * n[0] - sa * n[1], sa * n[0] + ca * n[1]])
                b = sp["base"] / 2
                tri = Polygon([tuple(p - t * b - n * 0.25), tuple(p + nt * sp["length"]), tuple(p + t * b - n * 0.25)])
                self.spines.append(M(tri))

        # --- the lid and pupil ---
        lb, lf = lid if lid is not None else F["lid"]
        xs = np.linspace(-1.25, 1.25, 30)
        lid_pts = [(ec[0] + x * er, ec[1] + er * (lb + (lf - lb) * (x + 1) / 2)) for x in xs]
        self.lid_line = M(LineString(lid_pts)).intersection(self.eye)
        cap = Polygon(lid_pts + [(ec[0] + 1.3 * er, ec[1] - 2 * er), (ec[0] - 1.3 * er, ec[1] - 2 * er)]).buffer(0)
        self.lid = M(cap.intersection(eye_l))
        (gx, gy), pr = F["pupil"]
        if gaze is not None:
            gx, gy = gx + gaze[0], gy + gaze[1]
        self.pupil = (Pp((ec[0] + gx * er, ec[1] + gy * er)), pr * er * s)

        # --- leads inside the body ---
        def cl(pts, n=10):
            return M(LineString(catmull(pts, n=n)))
        self.gill = cl(F["gill"])
        self.gill_low = cl(F["gill_low"], n=6)
        self.belly_line = cl(F["belly"])
        self.parallels = [cl(p) for p in F["parallels"]]
        self.belly_splits = [cl(p) for p in F["belly_splits"]]
        self.lip_line = cl(F["lip_line"], n=6)
        self.belly = M(Polygon(list(catmull(F["belly"], n=10)) + [(-14, 14), (14, 14)]).buffer(0)
                       .union(Polygon([(F["belly"][0][0], F["belly"][0][1]), (14, F["belly"][0][1]), (14, 14)])))
        gl = list(map(tuple, catmull(F["gill"], n=10))) + list(map(tuple, catmull(F["gill_low"], n=6)))
        self.face = M(Polygon([(gl[0][0], -14)] + gl + [(gl[-1][0], 14), (14, 14), (14, -14)]).buffer(0))

        self.parts = [self.body, self.lips, self.tail, self.dorsal, self.anal] + self.spines
        self.sil = unary_union(self.parts).buffer(0)

    # ---------------- transforms ----------------
    def _warp(self, x, y):
        k = self.bend
        if abs(k) < 1e-9:
            return x, y
        Px, Py = np.sin(k * x) / k, (1 - np.cos(k * x)) / k
        Nx, Ny = np.sin(k * x), -np.cos(k * x)
        return Px - y * Nx, Py - y * Ny

    def map_xy(self, x, y):
        x, y = self._warp(np.asarray(x, float), np.asarray(y, float))
        if self.mirror:
            x = -x
        a = np.radians(self.rot)
        xr, yr = np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y
        return self.H[0] + self.s * xr, self.H[1] + self.s * yr

    def map_pt(self, p):
        x, y = self.map_xy(p[0], p[1])
        return (float(x), float(y))

    def map_geom(self, g):
        if abs(self.bend) > 1e-9:
            g = g.segmentize(0.15)
        return transform(lambda x, y: self.map_xy(x, y), g)

    def P(self, p):
        return self.map_pt(p)

    # ---------------- leads ----------------
    def leads(self, coin=None):
        """Every lead inside his silhouette (placed). `coin`: a shape in front of the lips is not his."""
        out = []
        body_in = self.body.buffer(-0.01)
        # where the fins, lips and tail join the body
        for fin in (self.dorsal, self.anal, self.lips, self.tail):
            out.append(self.body.exterior.intersection(fin.buffer(0.02)))
        if coin is not None:                            # his lips are in front of the coin
            out.append(self.lips.exterior.intersection(coin.buffer(0.02)).difference(self.body.buffer(-0.02)))
        out.append(self.eye.exterior)
        out.append(self.lid_line)
        out.append(self.pectoral.exterior)
        upper = body_in.difference(self.belly)          # above the belly line: leads there stop on it exactly
        lower = body_in.intersection(self.belly)
        cut = unary_union([self.eye, self.pectoral])
        out.append(self.belly_line.intersection(body_in).difference(cut))
        for ln in [self.gill, self.gill_low] + self.parallels:
            out.append(ln.intersection(upper).difference(cut))
        for ln in self.belly_splits:
            out.append(ln.intersection(lower).difference(cut))
        return [g for g in out if not g.is_empty]

    def details(self):
        """Painted lines: the crease of the pursed lips."""
        return [self.lip_line.intersection(self.lips.buffer(-0.12))]

    def eyes(self):
        return [self.pupil]

    # ---------------- roles ----------------
    def role(self, pt):
        """Role of a glass piece of the fish at pt (placed units), or None if it is not his."""
        b = 0.03
        if self.lid.buffer(b).contains(pt):
            return "pf_lid"
        if self.eye.buffer(b).contains(pt):
            return "pf_eye"
        if self.pectoral.buffer(b).contains(pt):
            return "pf_fin"
        if self.lips.buffer(b).contains(pt) and not self.body.buffer(-0.05).contains(pt):
            return "pf_lips"
        if self.body.buffer(b).contains(pt):
            if self.belly.contains(pt):
                return "pf_belly"
            if self.face.contains(pt):
                return "pf_face"
            return "pf_back"
        if self.tail.buffer(b).contains(pt):
            return "pf_tail"
        if self.dorsal.buffer(b).contains(pt) or self.anal.buffer(b).contains(pt):
            return "pf_fin"
        return None

    # ---------------- texture helpers ----------------
    def centre_mm(self, ctx):
        return np.asarray(ctx.Tp([self.map_pt(self.F["centre"])])[0])

    def fin_root_mm(self, ctx, pane):
        """The point his fin rays fan out from, for the fin this pane belongs to (mm)."""
        pt = ctx.Tinv(pane.representative_point())
        F = self.F
        if self.tail.buffer(0.03).contains(pt):
            root = (F["tail_root"] + 0.6, 0.0)
        elif self.dorsal.buffer(0.03).contains(pt):
            root = tuple(np.mean(np.array(F["dorsal"])[[0, -1]], axis=0))
        elif self.anal.buffer(0.03).contains(pt):
            root = tuple(np.mean(np.array(F["anal"])[[0, -1]], axis=0))
        else:
            root = F["pec_root"]
        return np.asarray(ctx.Tp([self.map_pt(root)])[0])


# ---------------------------------------------------------------------------
# textures (mm)
# ---------------------------------------------------------------------------
def hatch(reg, pitch, angle):
    """Straight hatching at an angle (degrees, y down) over a region."""
    if reg.is_empty:
        return []
    a = np.radians(angle)
    d = np.array([np.cos(a), np.sin(a)]); nv = np.array([-d[1], d[0]])
    c = np.array(reg.centroid.coords[0]); R = 40
    out = []
    for o in np.arange(-R, R, pitch):
        p = c + nv * o
        out += flat(LineString([p - d * R, p + d * R]).intersection(reg))
    return [l for l in out if l.length > 0.15]


def spines_tex(pane, ctx, centre, pitch=0.78, dash=0.42, spots=True, inset=0.2, seed=0.0, spot_every=5,
               direction=None):
    """His spiny skin: short dashes on a jittered grid, each pointing straight out from the middle of his
    body (or along `direction`, a function pt -> unit vector, for the flat spines of the sleek fish), and
    a few small clear spots (rings) among them."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    out, holes = [], []
    c = np.asarray(centre, float)
    for j, y in enumerate(np.arange(y0 + 0.1, y1, pitch * 0.87)):
        for i, x in enumerate(np.arange(x0 + 0.1 + (pitch / 2 if j % 2 else 0), x1, pitch)):
            h1, h2, h3 = hash01(x * 3.1 + y * 7.7 + seed), hash01(x * 5.3 - y * 2.9 + seed), hash01(x * 1.7 + y * 4.3 + seed)
            p = np.array([x + (h1 - 0.5) * pitch * 0.35, y + (h2 - 0.5) * pitch * 0.35])
            if spots and h3 < 1.0 / spot_every:
                r = 0.17 + 0.07 * h1
                if reg.buffer(-r).contains(Point(*p)):
                    out.append(LineString(Point(*p).buffer(r, 14).exterior.coords))
                continue
            if direction is None:
                v = p - c
                nv = np.linalg.norm(v)
                if nv < 0.5:
                    continue
                v /= nv
            else:
                v = direction(p)
            seg = LineString([tuple(p - v * dash / 2), tuple(p + v * dash / 2)])
            if reg.contains(seg):
                out.append(seg)
    return out


def fin_rays(pane, root, pitch_deg=11.0, inset=0.16):
    """Fin rays: fine lines fanning out from the fin's root."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    r = np.asarray(root, float)
    far = max(np.hypot(*(np.array(c) - r)) for g in polys(reg) for c in g.exterior.coords)
    near = Point(*r).distance(reg)
    out = []
    for a in np.arange(0, 360, pitch_deg / 2 if near > 2 else pitch_deg):
        d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        out += flat(LineString([tuple(r), tuple(r + d * (far + 1))]).intersection(reg))
    return [l for l in out if l.length > 0.3]


def tidy(regions, avail, min_w=1.1, min_area=0.9, hard=()):
    """Turn painted scenery regions (in paint order, later on top) into disjoint pieces of `avail`, and fold
    every piece thinner than min_w (or smaller than min_area, mm^2) into the neighbouring piece it shares
    the longest edge with (preferring one of the same role), so no sliver of glass is left. Pieces whose role
    is in `hard` keep their exact shape. (Same as the helper in _lupo_wolf_common.py.)"""
    import shapely
    items = []
    covered = None
    for r in reversed(regions):
        vis = r["poly"].intersection(avail)
        if covered is not None:
            vis = vis.difference(covered)
        vis = shapely.set_precision(vis.buffer(0), 0.002)
        covered = r["poly"] if covered is None else unary_union([covered, r["poly"]])
        for p in polys(vis):
            if p.area > 0.005:
                items.append([p, r["role"], r.get("leads", [])])

    def small(p):
        return p.area < min_area or p.buffer(-min_w / 2).is_empty

    changed = True
    while changed:
        changed = False
        for i, (p, role, _) in enumerate(items):
            if role in hard or not small(p):
                continue
            best, bj = 0.0, None
            for j, (q, r2, _) in enumerate(items):
                if j == i or r2 in hard:
                    continue
                shared = p.buffer(0.03).intersection(q.buffer(0.03)).area
                if r2 == role:
                    shared *= 3.0
                if shared > best:
                    best, bj = shared, j
            if bj is None or best < 1e-4:
                continue
            items[bj][0] = shapely.set_precision(unary_union([items[bj][0], p.buffer(0.02)]).buffer(0), 0.002)
            items[bj][2] = items[bj][2] + items[i][2]
            del items[i]
            changed = True
            break
    out = []
    for p, r, l in items:                               # snap away micro-features (GEOS buffers choke on them)
        p = shapely.set_precision(p.buffer(0.004, join_style=2).buffer(-0.004, join_style=2), 0.004)
        if not p.is_empty:
            out.append({"poly": p, "role": r, "leads": l})
    return out
