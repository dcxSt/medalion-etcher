"""Ignatius the Octopus - the character, shared by both sides of his medallion.

    subjects/ignatius-octopus.py              front: preaching to the fishes off Rimini
    subjects/ignatius-octopus-scriptorium.py  reverse: the scribe of four manuscripts at once

He is drawn face-on: a big bulbous mantle (it may lean a little), two big round
eyes that sit in its lower corners and bulge out of the outline (heavy curved
upper lids, round pupils that can each look their own way), a small face
between and below them, and eight tapered arms that come out from under the
head. Each arm is a blade along a smooth centre line: wide at the root, a soft
point at the tip, usually ending in a curl, with a row of sucker rings along
its inner (curling) side.

Local frame: origin at the centre of the head between the eyes, units are mm at
scale s = 1, y points down. `Octopus(H, s, ...)` places him at H with scale s.
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull, flat, polys

EYE_X, EYE_Y, EYE_R = 2.7, -0.75, 1.42
PIVOT = (0.0, -2.0)            # the mantle leans about this point (between the eyes)

# one continuous outline, clockwise from the crown: (x, y, lean weight). The eyes are added as discs.
OUTLINE = [
    (0.0, -10.6, 1), (2.3, -10.3, 1), (3.95, -9.0, 1), (4.7, -7.0, 1), (4.6, -5.0, 0.9),
    (3.95, -3.3, 0.6), (3.2, -2.2, 0.25),                                      # mantle -> eye socket
    (3.5, -0.1, 0), (3.2, 0.9, 0), (2.6, 1.75, 0), (1.4, 2.35, 0), (0.0, 2.5, 0),   # cheek -> under the head
    (-1.4, 2.35, 0), (-2.6, 1.75, 0), (-3.2, 0.9, 0), (-3.5, -0.1, 0),
    (-3.2, -2.2, 0.25), (-3.95, -3.3, 0.6), (-4.6, -5.0, 0.9), (-4.7, -7.0, 1), (-3.95, -9.0, 1),
    (-2.3, -10.3, 1),
]
# the foot of the mantle between the eyes (it starts and ends on the eye rims)
BROW = [(-1.36, -1.25), (-0.7, -1.62), (0.0, -1.75), (0.7, -1.62), (1.36, -1.25)]


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def lean_pt(x, y, w, lean_deg):
    a = np.radians(lean_deg * w)
    dx, dy = x - PIVOT[0], y - PIVOT[1]
    return (PIVOT[0] + dx * np.cos(a) - dy * np.sin(a), PIVOT[1] + dx * np.sin(a) + dy * np.cos(a))


def arm_blade(pts, w0, w1, power=1.2, n=14, step=0.045):
    """A tapered arm: a chain of discs along a smooth centre line, w0 wide at the root, w1 at the tip.

    Returns (polygon, centre line, width as a function of arc length)."""
    c = LineString(catmull(pts, n=n))
    L = c.length

    def width(sd):
        t = min(max(sd / L, 0.0), 1.0)
        return w1 + (w0 - w1) * (1 - t) ** power

    discs = [c.interpolate(sd).buffer(width(sd) / 2, 24) for sd in np.arange(0, L + 1e-9, step)]
    discs.append(Point(c.coords[-1]).buffer(w1 / 2, 24))
    return unary_union(discs).simplify(0.006).buffer(0), c, width


def curl_arm(root, heading, length, bend=0.0, curl_r=1.0, turn=200.0, ds=0.04):
    """Centre line of a curling arm (design units). It leaves `root` at `heading` (degrees, y down, so
    90 = straight down), runs `length` while turning `bend` degrees in all (+ = clockwise on screen),
    then rolls up into a curl that turns `turn` degrees (+ = clockwise) on a radius tightening from
    1.5 * curl_r to 0.85 * curl_r."""
    pts = [np.asarray(root, float)]
    th = np.radians(heading)
    for _ in range(max(int(length / ds), 1)):
        th += np.radians(bend) / max(int(length / ds), 1)
        pts.append(pts[-1] + ds * np.array([np.cos(th), np.sin(th)]))
    done, total = 0.0, np.radians(abs(turn))
    while done < total:
        u = done / total
        r = curl_r * (1.5 - 0.65 * u)
        dth = ds / r
        th += np.sign(turn) * dth
        done += dth
        pts.append(pts[-1] + ds * np.array([np.cos(th), np.sin(th)]))
    return [tuple(p) for p in pts]


def grip_arm(root, grip, r=0.62, turn=300.0, bend=0.0, ds=0.04):
    """Centre line of an arm that reaches from `root` and curls round `grip` (holding a quill there).

    The stem is aimed so that the curl (radius tightening from 1.5 r) is centred on the grip point;
    turn > 0 curls clockwise on screen. bend: total turn of the stem in degrees."""
    root, grip = np.asarray(root, float), np.asarray(grip, float)
    side = 1.0 if turn > 0 else -1.0
    E = grip.copy()
    for _ in range(30):
        h = np.degrees(np.arctan2(*(E - root)[::-1])) - bend / 2
        th_end = np.radians(h + bend)
        t = np.array([np.cos(th_end), np.sin(th_end)])
        nrm = np.array([-t[1], t[0]]) * side            # toward the centre of the curl
        E = grip - nrm * 1.5 * r
    L = np.linalg.norm(E - root) * (1 + (np.radians(abs(bend)) ** 2) / 24)
    return curl_arm(root, h, L, bend, r, turn, ds)


class Octopus:
    """Ignatius placed at H (design units) with scale s.

    arms: list of dicts, each with "w0", "w1" (width at root and tip, local units) and one of
            "curl": (root, heading, stem length, bend, curl radius, curl turn) in design units (curl_arm),
            "grip": (root, grip point, curl radius, curl turn, bend) in design units (grip_arm),
            "pts":  local centre-line points, root first;
          optional "z" (paint order among the arms, default its index), "side" (+1/-1: which side of the
          centre line carries the suckers, +1 = left of travel with y down; default the inside of the
          curl) and "start" (where the suckers start, as a fraction of the length).
    front_arms: indices of arms that lie in front of the head (default none: the head is on top).
    gaze: direction of both pupils, or a pair of directions (his right eye = viewer's left, then the other).
    lid: how far the upper lids come down (fraction of the eye's height).
    """

    def __init__(self, H, s=1.0, lean=0.0, arms=(), front_arms=(), gaze=(0, 0), lid=0.3, lid_sag=0.18,
                 lid_tilt=0.0):
        self.H, self.s, self.lean = np.asarray(H, float), s, lean
        P = self.P
        head = smooth([P(lean_pt(x, y, w, lean)) for x, y, w in OUTLINE], n=18)
        self.eye_c = [np.array(P((-EYE_X, EYE_Y))), np.array(P((EYE_X, EYE_Y)))]
        self.eye_r = EYE_R * s
        self.eyes_poly = [Point(*c).buffer(self.eye_r, 72) for c in self.eye_c]
        self.body = unary_union([head] + self.eyes_poly).buffer(0)
        self.brow = LineString([P(p) for p in catmull(BROW, n=8)])
        below = Polygon([P((-8, EYE_Y)), P((-EYE_X, EYE_Y))] + list(self.brow.coords) +
                        [P((EYE_X, EYE_Y)), P((8, EYE_Y)), P((8, 6)), P((-8, 6))]).buffer(0)
        eyes_u = unary_union(self.eyes_poly)
        self.mantle = self.body.difference(below).difference(eyes_u)
        # the mantle's shadow side (light comes from the upper left): a lead running parallel to the right
        # flank of the (leaned) outline, 1.45 in from it, from the right eye's rim up to the top of the flank
        flank = [(3.2, -2.2, 0.25), (3.95, -3.3, 0.6), (4.6, -5.0, 0.9), (4.7, -7.0, 1), (3.95, -9.0, 1)]
        ctr = np.array(lean_pt(0.0, -6.0, 1, lean))
        pts = []
        for x, y, w in flank:
            q = np.array(lean_pt(x, y, w, lean))
            v = ctr - q
            pts.append(q + v / np.linalg.norm(v) * 1.45)
        pts[0] = np.array(lean_pt(2.15, -1.2, 0.0, lean))               # starts inside the right eye (clipped there)
        tip = np.array(lean_pt(1.2, -11.6, 1, lean))                      # leaves through the top of the flank
        sh = catmull([tuple(p) for p in pts] + [tuple(tip)], n=12)
        self.shade_line = LineString([P(p) for p in sh])
        far = [P(lean_pt(9, -13, 1, lean)), P(lean_pt(9, 0, 0.2, lean))]
        self.mantle_shade = Polygon(list(self.shade_line.coords) + far).buffer(0).intersection(self.mantle)
        # heavy upper lids: an arc across the top of each eye, sagging a little in the middle
        self.lids, self.lid_lines = [], []
        for side, c in zip((-1, 1), self.eye_c if lid is not None else []):
            r = self.eye_r
            yl = -r + 2 * r * lid
            xh = np.sqrt(max(r * r - yl * yl, 1e-6))
            t = np.radians(lid_tilt) * side
            pts = []
            for u in np.linspace(-1.15, 1.15, 25):
                x = u * xh
                y = yl + lid_sag * r * (1 - min(u * u, 1.0)) + np.tan(t) * x
                pts.append((c[0] + x, c[1] + y))
            ln = LineString(pts).intersection(Point(*c).buffer(r, 72))
            self.lid_lines.append(ln)
            above = Polygon(pts + [(pts[-1][0], c[1] - 3 * r), (pts[0][0], c[1] - 3 * r)]).buffer(0)
            self.lids.append(above.intersection(Point(*c).buffer(r, 72)))
        # pupils: round, low in the eye (under the lid), each looking its own way
        g = gaze if np.ndim(gaze) == 2 else (gaze, gaze)
        self.pupils = []
        for c, gz in zip(self.eye_c, g):
            gz = np.asarray(gz, float)
            p = c + np.array([gz[0] * 0.42, (0.18 if lid is not None else 0.0) + gz[1] * 0.36]) * self.eye_r
            self.pupils.append((tuple(p), 0.56 * s))

        self.arms = []
        for i, a in enumerate(arms):
            if "grip" in a:                           # (root, grip point, curl_r, turn, bend) in design units
                g = a["grip"]
                pts = grip_arm(*g)[::3]
                side = a.get("side", -1 if g[3] > 0 else 1)
                poly, cl, wfn = arm_blade(pts, a["w0"] * s, a["w1"] * s, a.get("power", 1.2), n=4)
            elif "curl" in a:                         # (root, heading, length, bend, curl_r, turn) in design units
                cu = a["curl"]
                pts = curl_arm(*cu)[::3]
                side = a.get("side", -1 if cu[5] > 0 else 1)      # suckers on the inside of the curl
                poly, cl, wfn = arm_blade(pts, a["w0"] * s, a["w1"] * s, a.get("power", 1.2), n=4)
            else:
                side = a.get("side", 1)
                poly, cl, wfn = arm_blade([P(p) for p in a["pts"]], a["w0"] * s, a["w1"] * s, a.get("power", 1.2))
            self.arms.append(dict(poly=poly, line=cl, width=wfn, side=side, start=a.get("start", 0.28), idx=i,
                                  z=a.get("z", i)))
        self.front_arms = set(front_arms)
        self._vis = None

    def P(self, p):
        return tuple(self.H + np.asarray(p, float) * self.s)

    def mouth(self, kind="o", at=(0.0, 1.05)):
        """Painted mouth lines (design units): 'o' = a small open mouth (a bold ring), 'smile' = a calm curve."""
        cx, cy = self.P(at)
        s = self.s
        if kind == "o":
            th = np.linspace(0, 2 * np.pi, 40)
            return [LineString(np.c_[cx + (0.34 - d) * s * np.cos(th), cy + (0.27 - d) * s * np.sin(th)])
                    for d in (0.0, 0.05, 0.1)]
        u = np.linspace(-1, 1, 15)
        return [LineString(np.c_[cx + 0.55 * s * u, cy + (0.16 * s) * (1 - u * u) + d]) for d in (0.0, 0.04, 0.08)]

    # ---- layering: back arms, the head, front arms ----
    def stack(self):
        order = sorted(self.arms, key=lambda a: a["z"])
        out = [("arm%d" % a["idx"], a["poly"]) for a in order if a["idx"] not in self.front_arms]
        out.append(("body", self.body))
        out += [("arm%d" % a["idx"], a["poly"]) for a in order if a["idx"] in self.front_arms]
        return out

    def silhouette(self):
        return unary_union([p for _, p in self.stack()]).buffer(0)

    def visible(self):
        if self._vis is None:
            st = self.stack()
            self._vis = {}
            for i, (nm, p) in enumerate(st):
                front = unary_union([q for _, q in st[i + 1:]]) if i + 1 < len(st) else None
                self._vis[nm] = p if front is None or front.is_empty else p.difference(front)
        return self._vis

    def leads(self):
        st = self.stack()
        out = []
        for i, (nm, p) in enumerate(st):
            front = unary_union([q for _, q in st[i + 1:]]) if i + 1 < len(st) else None
            ring = unary_union([g.exterior for g in polys(p)])
            out.append(ring if front is None or front.is_empty else ring.difference(front))
        over = unary_union([a["poly"] for a in self.arms if a["idx"] in self.front_arms]) if self.front_arms else None
        inner = [self.brow, self.shade_line] + [e.exterior for e in self.eyes_poly] + self.lid_lines
        eyes_u = unary_union(self.eyes_poly)
        for ln in inner:
            g = ln.intersection(self.body.buffer(-0.01))
            if ln is self.shade_line:
                g = g.difference(eyes_u)
            if over is not None:
                g = g.difference(over)
            out.append(g)
        return out

    def role(self, pt):
        """Role of a glass piece of the octopus at pt (design units), or None if it is not his."""
        vis = self.visible()
        for nm, _ in reversed(self.stack()):
            if vis[nm].buffer(0.03).contains(pt):
                if nm == "body":
                    if any(l.buffer(0.02).contains(pt) for l in self.lids):
                        return "octo_lid"
                    if any(e.contains(pt) for e in self.eyes_poly):
                        return "octo_eye"
                    if self.mantle_shade.buffer(0.02).contains(pt):
                        return "octo_shade"
                    if self.mantle.buffer(0.02).contains(pt):
                        return "octo_mantle"
                    return "octo_face"
                return "octo_arm"
        return None

    def arm_at(self, pt):
        for a in self.arms:                         # visible pieces are disjoint
            nm = "arm%d" % a["idx"]
            if self.visible()[nm].buffer(0.05).contains(pt):
                return a
        return None


# ---------------------------------------------------------------------------
# textures (mm)
# ---------------------------------------------------------------------------
def hash01(x):
    return (np.sin(x * 12.9898 + 78.233) * 43758.5453) % 1.0


def skin_spots(pane, ctx, pitch=0.95, rmin=0.1, rmax=0.19, inset=0.16, seed=0.0):
    """Octopus skin: sparse little rings (papillae) on a jittered grid, a few sizes."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    x0, y0, x1, y1 = reg.bounds
    out = []
    for j, y in enumerate(np.arange(y0 + 0.2, y1, pitch * 0.87)):
        for x in np.arange(x0 + 0.2 + (pitch / 2 if j % 2 else 0), x1, pitch):
            h1, h2, h3 = hash01(x * 3.1 + y * 7.7 + seed), hash01(x * 5.3 - y * 2.9 + seed), hash01(x + y * 11.0 + seed)
            p = Point(x + (h1 - 0.5) * pitch * 0.45, y + (h2 - 0.5) * pitch * 0.45)
            r = rmin + (rmax - rmin) * h3
            if reg.buffer(-r).contains(p):
                out.append(LineString(p.buffer(r, 12).exterior.coords))
    return out


def hatch(pane, angle=-50, pitch=0.36, inset=0.08):
    """Fine straight hatching at an angle (degrees, y down)."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    a = np.radians(angle)
    d = np.array([np.cos(a), np.sin(a)]); nv = np.array([-d[1], d[0]])
    c = np.array(reg.centroid.coords[0]); R = 16
    out = []
    for o in np.arange(-R, R, pitch):
        p = c + nv * o
        out += flat(LineString([p - d * R, p + d * R]).intersection(reg))
    return [l for l in out if l.length > 0.15]


def suckers(pane, ctx, octo, rmax=0.27, gap=0.2):
    """Sucker rings along the inner side of the arm this pane belongs to, smaller toward the tip."""
    reg = pane.buffer(-0.06)
    if reg.is_empty:
        return []
    arm = octo.arm_at(ctx.Tinv(pane.representative_point()))
    if arm is None:
        return []
    k = ctx.k
    cl = ctx.T(arm["line"])
    L = cl.length
    out = []
    sd = arm["start"] * L
    while sd < L - 0.3:
        w = arm["width"](sd / k) * k
        gh = w / 2 - 0.225                               # half the glass width inside the outline lead
        r = float(np.clip(0.42 * gh, 0.13, rmax))
        p = np.array(cl.interpolate(sd).coords[0])
        q = np.array(cl.interpolate(min(L, sd + 0.05)).coords[0]) - np.array(cl.interpolate(max(0, sd - 0.05)).coords[0])
        t = q / (np.linalg.norm(q) + 1e-12)
        nrm = np.array([t[1], -t[0]]) * arm["side"]
        off = max(0.0, gh - 0.12 - r)
        cpt = Point(*(p + nrm * off))
        ring = cpt.buffer(r, 14)
        if reg.contains(ring):
            out.append(LineString(ring.exterior.coords))
        sd += 2 * r + gap
    return out


def solid(pane, ctx, step=0.06):
    """Solid dark glass: tight nested outlines (it etches black, like a lead)."""
    out = []
    g = pane.buffer(-0.02)
    while not g.is_empty:
        out += [l for l in flat(g.boundary) if l.length > 0.05]
        g = g.buffer(-step)
    return out
