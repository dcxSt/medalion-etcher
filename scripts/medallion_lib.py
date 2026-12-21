"""
medallion_lib - build one-colour, lines-only galvo SVGs for one specific medallion.

The physical medallion (size, hole, clearances, laser line spacing) comes from
config/medallion.json and is treated as fixed.  The look (frame, leads, textures,
art direction) comes from a style file such as config/style-default.json.

A *subject* (snail, penguin, ...) is a small Python file whose build(style)
function returns a Subject: polygons in its own design units plus leads,
pane roles and painted details.  This module scales and places the subject,
draws the rose-window frame around it, fills every pane with line textures,
turns the leads into tightly nested lines (so they mark solid in line mode),
checks the result against the medallion limits and writes the SVG.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon
from shapely.ops import polylabel, unary_union, voronoi_diagram
from shapely.prepared import prep

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MEDALLION = os.path.join(ROOT, "config", "medallion.json")
DEFAULT_STYLE = os.path.join(ROOT, "config", "style-default.json")


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# geometry helpers for subject authors (all work in any units)
# ---------------------------------------------------------------------------
def catmull(pts, closed=False, n=20):
    """Smooth Catmull-Rom curve through points. Returns an (N, 2) array."""
    pts = np.array(pts, float)
    P = np.vstack([pts[-1], pts, pts[0], pts[1]]) if closed else np.vstack([pts[0], pts, pts[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    if not closed:
        out.append(P[-2])
    return np.array(out)


def blob(pts, n=20):
    """Closed smooth polygon through points."""
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def curve(pts, n=20):
    """Smooth open LineString through points."""
    return LineString(catmull(pts, n=n))


def tube(centerline_pts, w0, w1, n_per_unit=12):
    """Tapered tube polygon along a centreline, width w0 at start -> w1 at end."""
    c = LineString(centerline_pts)
    n = max(int(c.length * n_per_unit), 20)
    return unary_union([c.interpolate(s, normalized=True).buffer((w0 + (w1 - w0) * s) / 2, 24)
                        for s in np.linspace(0, 1, n)]).simplify(0.01)


def flat(g):
    """Flatten any geometry into a list of LineStrings (polygons -> their rings)."""
    if g is None or g.is_empty:
        return []
    t = g.geom_type
    if t == "LineString":
        return [g]
    if t == "LinearRing":
        return [LineString(g.coords)]
    if t == "Polygon":
        return [LineString(g.exterior.coords)] + [LineString(i.coords) for i in g.interiors]
    if hasattr(g, "geoms"):
        return [x for p in g.geoms for x in flat(p)]
    return []


def polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def spiral_dot(center, radius, pitch=0.07):
    """A solid-looking dot made of one tight spiral line (mm)."""
    th = np.linspace(0, radius / pitch * 2 * np.pi, int(radius / pitch * 50) + 10)
    rr = pitch * th / (2 * np.pi)
    return LineString(np.c_[center[0] + rr * np.cos(th), center[1] + rr * np.sin(th)])


# ---------------------------------------------------------------------------
# the subject a subject file returns
# ---------------------------------------------------------------------------
@dataclass
class Subject:
    """Everything is in the subject's own design units (any scale, y down).

    parts     : polygons whose union is the silhouette.
    leads     : interior lead lines (LineStrings); clipped to the silhouette.
    role_of   : fn(point, pane) -> role name for a glass piece inside the subject
                (point and pane are in design units). Default: "clear".
    details   : thin painted lines (eyes, mouth, small marks).
    eyes      : list of (center_xy, radius) solid dots.
    halo      : (center_xy, radius) nimbus behind the head, or None.
    avoid     : thin features (LineStrings) the rays must not run alongside.
    textures  : custom textures: name -> fn(pane_mm, ctx) -> list of LineStrings (mm).
    scenery   : optional backdrop around the subject (landscape, light beams...):
                fn(ctx, frame) -> list of {"poly": Polygon_mm, "role": str, "leads": [lines_mm]}.
                Works in mm on the medallion, after the subject is placed (ctx.Tp maps design
                units -> mm). frame has "field", "avail", "sil", "halo", "c0", "hole_c", "ring_r".
                Regions are painted in order (later ones on top), clipped to the free field,
                outlined with leads, and their panes get "role". The sunburst rays from the
                hole only fill the sky that no region covers.
    sky_rays  : number of sunburst rays from the hole (None = the style's frame.rays).
    """
    parts: list
    leads: list = field(default_factory=list)
    role_of: Optional[Callable] = None
    details: list = field(default_factory=list)
    eyes: list = field(default_factory=list)
    halo: Optional[tuple] = None
    avoid: list = field(default_factory=list)
    textures: dict = field(default_factory=dict)
    scenery: Optional[Callable] = None
    sky_rays: Optional[int] = None
    name: str = "subject"


class Ctx:
    """Handed to custom textures: transforms and settings."""

    def __init__(self, k, off, med, style, c0, hole_c, light, rng):
        self.k, self.off, self.med, self.style = k, np.asarray(off), med, style
        self.c0, self.hole_c, self.light, self.rng = c0, hole_c, light, rng

    def T(self, g):                    # design units -> mm
        return affinity.affine_transform(g, [self.k, 0, 0, self.k, self.off[0], self.off[1]])

    def Tinv(self, g):                 # mm -> design units
        return affinity.affine_transform(g, [1 / self.k, 0, 0, 1 / self.k,
                                             -self.off[0] / self.k, -self.off[1] / self.k])

    def Tp(self, pts):
        return np.asarray(pts, float) * self.k + self.off

    def U(self, mm):                   # mm -> design units
        return mm / self.k


# ---------------------------------------------------------------------------
# textures (all in mm)
# ---------------------------------------------------------------------------
def _keep(lines, minlen):
    return [l for g in lines for l in flat(g) if l.length > minlen]


def tex_hatch(pane, pitch, angle, inset=0.07):
    a = math.radians(angle)
    dv = np.array([math.cos(a), math.sin(a)]); nv = np.array([-dv[1], dv[0]])
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    c = np.array(reg.centroid.coords[0]); R = math.hypot(*(np.array(reg.bounds[2:]) - reg.bounds[:2]))
    out = []
    for kk in np.arange(-R, R, pitch):
        p0 = c + nv * kk - dv * R
        out.append(LineString([p0, p0 + dv * 2 * R]).intersection(reg))
    return _keep(out, 0.15)


def tex_dots(pane, pitch, radius, inset=0.18):
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    preg = prep(reg)
    mnx, mny, mxx, mxy = pane.bounds
    out = []
    for row, y in enumerate(np.arange(mny, mxy, pitch * 0.866)):
        for x in np.arange(mnx + (pitch / 2 if row % 2 else 0), mxx, pitch):
            if preg.contains(Point(x, y)):
                out.append(LineString(Point(x, y).buffer(radius, 10).exterior.coords))
    return out


def tex_rings(pane, center, pitch, inset=0.07):
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    cp = Point(*center)
    dmin = cp.distance(reg)
    dmax = max(math.dist(c, center) for g in polys(reg) for c in g.exterior.coords)
    out = [cp.buffer(rr, 256).exterior.intersection(reg)
           for rr in np.arange(math.ceil(dmin / pitch) * pitch, dmax, pitch)]
    return _keep(out, 0.15)


def tex_radial(pane, center, count, inset=0.07):
    reg = pane.buffer(-inset)
    out = []
    for a in np.linspace(0, 2 * np.pi, count, endpoint=False):
        d = np.array([math.cos(a), math.sin(a)])
        out.append(LineString([center, np.asarray(center) + d * 60]).intersection(reg))
    return _keep(out, 0.15)


def tex_jewel(pane, max_radius):
    reg = pane.buffer(-0.04)
    if reg.is_empty:
        return []
    big = max(polys(reg), key=lambda g: g.area)
    pole = polylabel(big, 0.01)
    r = min(pole.distance(big.exterior) - 0.04, max_radius)
    if r < 0.14:
        return []
    c = np.array(pole.coords[0])
    return [LineString(Point(*c).buffer(r, 48).exterior.coords),
            LineString(Point(*(c - r * 0.2)).buffer(r * 0.35, 24).exterior.coords)]


def tex_cross(pane, max_size):
    big = max(polys(pane), key=lambda g: g.area)
    pole = polylabel(big.buffer(-0.02), 0.01)
    size = min(2 * pole.distance(big.exterior) - 0.06, max_size)
    if size < 0.25:
        return []
    c = np.array(pole.coords[0])
    a, w, f = size / 2, size * 0.13, size * 0.27     # cross pattee
    pts = []
    for rot in range(4):
        th = rot * np.pi / 2
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        for p in [(w, w), (a, f), (a, -f), (w, -w)]:
            pts.append(R @ np.array(p))
    return flat(Polygon(np.array(pts) + c).buffer(0).exterior)


def tex_mosaic(pane, pitch, angle, stretch, gap, rng):
    reg = pane.buffer(-0.12)
    if reg.is_empty or reg.area < 0.3:
        return []
    ang = math.radians(angle)
    R1 = np.array([[math.cos(-ang), -math.sin(-ang)], [math.sin(-ang), math.cos(-ang)]])
    R2 = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    mnx, mny, mxx, mxy = reg.bounds
    gx, gy = np.meshgrid(np.arange(mnx - 4, mxx + 4, pitch), np.arange(mny - 4, mxy + 4, pitch))
    pts = np.c_[gx.ravel(), gy.ravel()] + rng.uniform(-0.38, 0.38, (gx.size, 2)) * pitch
    pts = [p for p in pts if Point(*p).distance(reg) < 2 * pitch]
    if len(pts) < 3:
        return []
    q = (np.array(pts) @ R1.T) * [stretch, 1]
    out = []
    for cell in voronoi_diagram(MultiPoint([tuple(x) for x in q])).geoms:
        cc = (np.array(cell.exterior.coords) / [stretch, 1]) @ R2.T
        piece = Polygon(cc).intersection(reg).buffer(-gap, join_style="round")
        for pp in polys(piece):
            if pp.area > 0.07:
                out.append(LineString(pp.exterior.coords))
    return out


def tex_scales(pane, pitch, inset=0.1):
    """Rows of overlapping arcs: feathers / fish scales."""
    reg = pane.buffer(-inset)
    if reg.is_empty:
        return []
    mnx, mny, mxx, mxy = reg.bounds
    out = []
    th = np.linspace(0, np.pi, 16)
    for row, y in enumerate(np.arange(mny - pitch, mxy + pitch, pitch * 0.7)):
        for x in np.arange(mnx - pitch + (pitch / 2 if row % 2 else 0), mxx + pitch, pitch):
            arc = LineString(np.c_[x + pitch / 2 * np.cos(th), y + pitch / 2 * np.sin(th)])
            out.append(arc.intersection(reg))
    return _keep(out, 0.15)


def tex_contour(pane, pitch, count):
    out = []
    for i in range(1, count + 1):
        out += flat(pane.buffer(-pitch * i, join_style="round"))
    return _keep(out, 0.2)


def tex_shade(pane, light, depth, angle, pitch):
    away = pane.difference(affinity.translate(pane, light[0] * depth, light[1] * depth))
    return tex_hatch(away, pitch, angle) if not away.is_empty else []


def tex_pearls(pane, halo_c, halo_r, rim_w, step_deg, radius):
    reg = prep(pane.buffer(-0.12))
    out = []
    for a in np.arange(0, 360, step_deg):
        p = halo_c + np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) * (halo_r - rim_w / 2)
        if reg.contains(Point(*p)):
            out.append(LineString(Point(*p).buffer(radius, 10).exterior.coords))
    return out


def tex_glory(pane, halo_c, step_deg):
    reg = pane.buffer(-0.08)
    out = []
    for a in np.arange(0, 360, step_deg):
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        out.append(LineString([halo_c, halo_c + d * 12]).intersection(reg))
    return _keep(out, 0.15)


# ---------------------------------------------------------------------------
# main build
# ---------------------------------------------------------------------------
def build_medallion(subject: Subject, med: dict, style: dict, out_svg: str,
                    preview_png: Optional[str] = None, seed: int = 3, verbose: bool = True):
    rng = np.random.default_rng(seed)
    D = med["diameter_mm"]
    c0 = np.array([D / 2, D / 2])
    hole_c = np.array([med["hole"].get("center_from_left_mm", D / 2), med["hole"]["center_from_top_mm"]])
    hole_r = med["hole"]["diameter_mm"] / 2
    gap_hole = med["clearance"]["min_gap_hole_edge_mm"]
    gap_rim = med["clearance"]["min_gap_rim_mm"]
    F, W = style["frame"], style["leads_mm"]
    light = np.array(style.get("light_from", [-0.6, -0.8]), float)
    light /= np.linalg.norm(light)

    # ---- frame geometry ----
    COL_IN = hole_r + gap_hole + W["border"] / 2 + 0.02
    COL_OUT = COL_IN + F["collar_band_mm"]
    R_OUT = D / 2 - gap_rim - W["border"] / 2 - 0.02
    R_RING = R_OUT - F["ring_band_mm"]
    # the collar may tuck behind the ring, but the hole itself (plus its gap) must clear the ring's lead
    if np.linalg.norm(hole_c - c0) + hole_r + gap_hole > R_RING - W["ring"] / 2 + 1e-6:
        raise ValueError("The hole is too close to the rim for this frame: the outer ring's lead "
                         "would come within the minimum gap of the hole. Use a thinner ring_band_mm "
                         "in the style, or check the hole position in medallion.json.")
    disc = lambda c, r: Point(*c).buffer(r, 256)
    RING_DISC = disc(c0, R_RING)
    OUTER = disc(c0, R_OUT).difference(disc(hole_c, COL_IN))
    RING_BAND = disc(c0, R_OUT).difference(RING_DISC)
    COLLAR = disc(hole_c, COL_OUT)
    COLLAR_BAND = COLLAR.difference(disc(hole_c, COL_IN)).intersection(RING_DISC)
    FIELD = RING_DISC.difference(COLLAR)

    leads = []

    def lead(g, w):
        for l in flat(g):
            if l.length > 0.05:
                leads.append((l, w))

    lead(disc(c0, R_OUT).exterior, W["border"])
    lead(disc(hole_c, COL_IN).exterior, W["border"])
    lead(RING_DISC.exterior, W["ring"])
    lead(COLLAR.exterior.intersection(RING_DISC), W["ring"])
    N_RING, N_COL = F["ring_pieces"], F["collar_pieces"]
    RING_PH = math.pi / N_RING                      # pieces centred on 0/90/180/270 deg
    COL_PH = math.pi / 2 - math.pi / N_COL          # a piece centred straight below the hole
    for i in range(N_RING):
        a = 2 * math.pi * i / N_RING + RING_PH
        d = np.array([math.cos(a), math.sin(a)])
        lead(LineString([c0 + d * (R_RING - 1), c0 + d * (R_OUT + 1)]).intersection(RING_BAND), W["lead"])
    for i in range(N_COL):
        a = 2 * math.pi * i / N_COL + COL_PH
        d = np.array([math.cos(a), math.sin(a)])
        lead(LineString([hole_c + d * (COL_IN - 1), hole_c + d * (COL_OUT + 1)]).intersection(COLLAR_BAND), W["lead"])

    # ---- place the subject: biggest scale that fits, centred, resting low ----
    sil_u = unary_union(subject.parts).buffer(0)
    sil_s = sil_u.simplify(sil_u.length / 4000)
    allowed = RING_DISC.buffer(-(W["ring"] / 2 + F["subject_gap_to_ring_mm"])).difference(
        COLLAR.buffer(W["ring"] / 2 + F["subject_gap_to_collar_mm"]))
    pallowed = prep(allowed)
    ax0, ay0, ax1, ay1 = allowed.bounds
    bx0, by0, bx1, by1 = sil_s.bounds

    def best_at(k):
        best = None
        for oy in np.arange(ay0 - by0 * k, ay1 - by1 * k + 1e-9, 0.15):
            for ox in np.arange(ax0 - bx0 * k, ax1 - bx1 * k + 1e-9, 0.15):
                g = affinity.affine_transform(sil_s, [k, 0, 0, k, ox, oy])
                if pallowed.contains(g):
                    score = -abs(ox + (bx0 + bx1) / 2 * k - c0[0]) + 0.02 * oy
                    if best is None or score > best[0]:
                        best = (score, ox, oy)
        return best

    k_hi = min((ax1 - ax0) / (bx1 - bx0), (ay1 - ay0) / (by1 - by0))
    k, found = k_hi, None
    while k > k_hi * 0.15:
        found = best_at(k)
        if found:
            break
        k *= 0.97
    if not found:
        raise RuntimeError("Could not fit the subject inside the frame.")
    k_ok, k_bad = k, k / 0.97                       # refine between last fail and first fit
    for _ in range(6):
        km = (k_ok + k_bad) / 2
        f2 = best_at(km)
        if f2:
            k_ok, found = km, f2
        else:
            k_bad = km
    k = k_ok
    off = np.array([found[1], found[2]])
    ctx = Ctx(k, off, med, style, c0, hole_c, light, rng)
    T, Tinv = ctx.T, ctx.Tinv

    SIL = T(sil_u)

    # ---- halo ----
    HALO = None
    if subject.halo:
        hc_u, hr_u = subject.halo
        halo_c = ctx.Tp(hc_u); halo_r = hr_u * k
        HALO = disc(halo_c, halo_r).intersection(FIELD)
        lead(HALO.exterior.difference(SIL.buffer(0.02)), W["lead"])
        lead(disc(halo_c, halo_r - style["halo"]["rim_width_mm"]).exterior.intersection(FIELD).difference(SIL.buffer(0.02)),
             W["lead"] * 0.8)

    # ---- scenery: backdrop regions painted by the subject (mm) ----
    AVAIL = FIELD.difference(SIL)
    if HALO is not None:
        AVAIL = AVAIL.difference(HALO)
    SCENE = []
    if subject.scenery:
        regs = subject.scenery(ctx, {"field": FIELD, "avail": AVAIL, "sil": SIL, "halo": HALO,
                                     "c0": c0, "hole_c": hole_c, "ring_r": R_RING})
        for i, r in enumerate(regs):
            vis = r["poly"].intersection(AVAIL)
            for r2 in regs[i + 1:]:
                vis = vis.difference(r2["poly"])
            vis = vis.buffer(0)
            if vis.is_empty or vis.area < 0.04:
                continue
            SCENE.append((vis, r["role"]))
            lead(vis.boundary, r.get("lead_mm", W["lead"]))
            for l in r.get("leads", []):
                lead(l.intersection(vis), r.get("lead_mm", W["lead"]))

    # ---- rays from the hole ----
    SKY = AVAIL
    for vis, _ in SCENE:
        SKY = SKY.difference(vis)
    N_RAY = F["rays"] if subject.sky_rays is None else subject.sky_rays
    avoid = [T(a) for a in subject.avoid]
    tips = [Point(a.coords[-1]) for a in avoid]

    def ray_score(ph0):
        worst = 99.0
        for i in range(N_RAY):
            a = 2 * math.pi * i / N_RAY + ph0
            d = np.array([math.cos(a), math.sin(a)])
            ray = LineString([hole_c, hole_c + d * 2 * R_RING]).intersection(SKY)
            if ray.is_empty:
                continue
            for tp in tips:
                worst = min(worst, ray.distance(tp))
            for al in avoid:
                if ray.distance(al) < 1.6:
                    v = np.array(al.coords[-1]) - np.array(al.coords[0]); v /= np.linalg.norm(v)
                    worst = min(worst, math.degrees(math.acos(min(1, abs(v @ d)))) / 25.0)
        return worst

    ray_phase = max(np.linspace(0, 2 * math.pi / N_RAY, 90), key=ray_score) if (avoid and N_RAY) else 0.0
    for i in range(N_RAY):
        a = 2 * math.pi * i / N_RAY + ray_phase
        d = np.array([math.cos(a), math.sin(a)])
        for seg in flat(LineString([hole_c, hole_c + d * 2 * R_RING]).intersection(SKY.buffer(0.01))):
            if seg.length > F["min_ray_length_mm"]:
                lead(seg, W["lead"])

    # ---- subject leads ----
    lead(SIL.boundary, W["outline"])
    for l in subject.leads:
        lead(T(l).intersection(SIL), W["lead"])

    LEAD = unary_union([l.buffer(w / 2, 16) for l, w in leads])
    LEAD = LEAD.intersection(OUTER.buffer(W["border"] / 2 + 0.01))

    # ---- panes + textures ----
    panes = [p for p in polys(OUTER.difference(LEAD)) if p.area > 0.04]
    roles_map, tex_specs = style["roles"], style["textures"]
    crosses = style.get("crosses", {})
    cross_ring = {int(round(a / (360 / N_RING))) % N_RING for a in crosses.get("ring_angles_deg", [])}

    def sector(pt, center, n, phase):
        a = (math.atan2(pt.y - center[1], pt.x - center[0]) - phase) % (2 * math.pi)
        return int(a / (2 * math.pi / n))

    LINES = []
    role_count = {}
    for p in panes:
        pt = p.representative_point()
        if COLLAR_BAND.buffer(0.01).contains(pt):
            sc = sector(pt, hole_c, N_COL, COL_PH)
            role = "cross" if (sc == 0 and crosses.get("collar_above_subject")) else ("collar_a" if sc % 2 == 0 else "collar_b")
        elif RING_BAND.contains(pt):
            sc = sector(pt, c0, N_RING, -RING_PH)
            role = "cross" if sc in cross_ring else ("ring_a" if sc % 2 == 0 else "ring_b")
        elif HALO is not None and HALO.buffer(0.01).contains(pt) and not SIL.contains(pt):
            role = "halo_rim" if pt.distance(Point(*halo_c)) > halo_r - style["halo"]["rim_width_mm"] else "halo_inner"
        elif SIL.contains(pt):
            role = subject.role_of(Tinv(pt), Tinv(p)) if subject.role_of else "clear"
        elif any(vis.buffer(0.01).contains(pt) for vis, _ in SCENE):
            role = next(r for vis, r in SCENE if vis.buffer(0.01).contains(pt))
        else:
            role = "sky_a" if sector(pt, hole_c, max(N_RAY, 1), ray_phase) % 2 else "sky_b"
        role_count[role] = role_count.get(role, 0) + 1
        name = roles_map.get(role, role)
        if name in subject.textures:
            LINES += _keep(subject.textures[name](p, ctx), med["laser"]["detail_min_length_mm"])
            continue
        spec = tex_specs.get(name, {"type": "blank"})
        t = spec["type"]
        center_of = {"hole": hole_c, "center": c0}
        if t == "hatch":
            LINES += tex_hatch(p, spec["pitch"], spec["angle"])
        elif t == "crosshatch":
            for ang in spec["angles"]:
                LINES += tex_hatch(p, spec["pitch"], ang)
        elif t == "dots":
            LINES += tex_dots(p, spec["pitch"], spec["radius"])
        elif t == "rings":
            LINES += tex_rings(p, center_of.get(spec["center"], hole_c), spec["pitch"])
        elif t == "radial":
            LINES += tex_radial(p, center_of.get(spec["center"], hole_c), spec["count"])
        elif t == "jewel":
            LINES += tex_jewel(p, spec["max_radius"])
        elif t == "cross":
            LINES += tex_cross(p, crosses.get("max_size_mm", 0.75))
        elif t == "mosaic":
            LINES += tex_mosaic(p, spec["pitch"], spec["angle"], spec["stretch"], spec["gap"], rng)
        elif t == "scales":
            LINES += tex_scales(p, spec["pitch"])
        elif t == "contour":
            LINES += tex_contour(p, spec["pitch"], spec["count"])
        elif t == "shade":
            LINES += tex_shade(p, light, spec["depth"], spec["angle"], spec["pitch"])
        elif t == "pearls" and HALO is not None:
            H = style["halo"]
            LINES += tex_pearls(p, halo_c, halo_r, H["rim_width_mm"], H["pearl_step_deg"], H["pearl_radius_mm"])
        elif t == "glory" and HALO is not None:
            LINES += tex_glory(p, halo_c, style["halo"]["glory_step_deg"])

    # ---- painted details and eyes ----
    for dline in subject.details:
        LINES += _keep([T(dline).intersection(OUTER)], 0.1)
    for (ec, er) in subject.eyes:
        LINES.append(spiral_dot(ctx.Tp(ec), max(er * k, 0.15)))

    # ---- leads -> nested lines (solid in line mode) ----
    step = med["laser"]["lead_fill_step_mm"]
    LEAD_LINES = []
    g = LEAD.buffer(-0.03)
    while not g.is_empty:
        LEAD_LINES += [l for l in flat(g.boundary) if l.length > 0.05]
        g = g.buffer(-step)

    all_lines = LEAD_LINES + LINES
    report = check_lines(all_lines, med)
    report.update({"scale_mm_per_unit": round(k, 4), "panes": len(panes),
                   "lead_lines": len(LEAD_LINES), "detail_lines": len(LINES), "roles": role_count})
    write_svg(out_svg, all_lines, D, med["output"]["stroke_color"], med["output"]["stroke_width_mm"], med=med)
    if preview_png:
        mock = os.path.splitext(preview_png)[0] + "-mock.svg"
        write_svg(mock, all_lines, D, "#1a1a1a", 0.07, mock=(c0, hole_c, hole_r))
        report["preview"] = render_png(mock, preview_png)
        try:
            os.remove(mock)
        except OSError:
            pass
    if verbose:
        print(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# checks, writing, preview
# ---------------------------------------------------------------------------
def check_lines(lines, med):
    D = med["diameter_mm"]
    c0 = np.array([D / 2, D / 2])
    hole_c = np.array([med["hole"].get("center_from_left_mm", D / 2), med["hole"]["center_from_top_mm"]])
    hole_r = med["hole"]["diameter_mm"] / 2
    pts = np.vstack([np.asarray(l.coords) for l in lines])
    rim_gap = D / 2 - np.linalg.norm(pts - c0, axis=1).max()
    hole_gap = np.linalg.norm(pts - hole_c, axis=1).min() - hole_r
    ok_rim = rim_gap >= med["clearance"]["min_gap_rim_mm"] - 1e-6
    ok_hole = hole_gap >= med["clearance"]["min_gap_hole_edge_mm"] - 1e-6
    return {"ok": bool(ok_rim and ok_hole),
            "gap_to_rim_mm": round(float(rim_gap), 3),
            "gap_to_hole_edge_mm": round(float(hole_gap), 3),
            "paths": len(lines)}


def blank_spec(med):
    """The physical facts an etching depends on (blank, hole, clearances), canonical, plus a short hash.

    Every built SVG is stamped with this; validate.py refuses an SVG whose stamp does not match the
    current config/medallion.json, so a file built for an old blank or hole can never be etched by mistake.
    """
    import hashlib
    spec = {"diameter_mm": med["diameter_mm"], "hole": med["hole"], "clearance": med["clearance"]}
    text = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return text, hashlib.sha256(text.encode()).hexdigest()[:12]


def _fmt(v):
    return f"{v:.3f}".rstrip("0").rstrip(".")


def write_svg(path, lines, D, color, width, mock=None, med=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{_fmt(D)}mm" height="{_fmt(D)}mm" '
                f'viewBox="0 0 {_fmt(D)} {_fmt(D)}">\n')
        if med is not None:
            spec, h = blank_spec(med)
            f.write(f'<metadata id="medallion-blank" data-hash="{h}">{spec}</metadata>\n')
        if mock:
            c0, hc, hr = mock
            f.write(f'<circle cx="{c0[0]}" cy="{c0[1]}" r="{D / 2}" fill="#e9e6df"/>\n'
                    f'<circle cx="{hc[0]}" cy="{hc[1]}" r="{hr}" fill="#ffffff"/>\n')
        f.write(f'<g fill="none" stroke="{color}" stroke-width="{_fmt(width)}" '
                f'stroke-linecap="round" stroke-linejoin="round">\n')
        for l in lines:
            c = np.array(l.simplify(0.003).coords)
            closed = len(c) > 2 and np.allclose(c[0], c[-1])
            if closed:
                c = c[:-1]
            f.write('<path d="M' + " L".join(f"{_fmt(x)} {_fmt(y)}" for x, y in c) + (" Z" if closed else "") + '"/>\n')
        f.write("</g>\n</svg>\n")


def render_png(svg_path, png_path, width_px=1600):
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-w", str(width_px), "-b", "white", svg_path, "-o", png_path], check=True)
        return png_path
    try:
        import cairosvg  # type: ignore
        cairosvg.svg2png(url=svg_path, write_to=png_path, output_width=width_px, background_color="white")
        return png_path
    except Exception:
        return "no renderer found (install rsvg-convert or `pip install cairosvg`)"
