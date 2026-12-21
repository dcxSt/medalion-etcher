"""Brendan the Puffin - the shared bird (and boat) for both sides of the coin.

Both coins draw the same Atlantic puffin from here, so he is the same character on each side,
drawn so he reads as a PUFFIN even at thumbnail size (not a penguin or a parrot): a big round head
on a short chunky body; the great bill, as deep at the base as the face and about as long, a level
triangle (not hooked) in bands that are separate panes - the base plate (gold dots), the pale ridge
(clear) and the red outer bill (red hatch) crossed by a groove; the big white face (clear) set in
a thin black cap and a black collar; the small dark eye with the triangular horny mark over it and
the line running back from it; the black back and folded wing, the white chest, the short tail
and the orange (red-hatch) webbed feet.

puffin() returns him in LOCAL coordinates: millimetres at scale 1, facing right, y down, the
soles of his feet on y = 0 and his body axis on x = 0. place() moves, mirrors and scales every
piece of him together (and anything else built in the same local frame).

curragh() is the monks' leather boat with its square sail and cross, in its own local frame (midships
on the waterline at the origin, bow to the right); the front draws it drawn up on the whale. The
reverse, under sail, draws a longer hull of its own but the same square sail and Latin cross.
"""
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from medallion_lib import catmull


def smooth(pts, n=16):
    return Polygon(catmull(pts, closed=True, n=n)).buffer(0)


def curve(pts, n=16):
    return LineString(catmull(pts, n=n))


def blade(cl, widths, n=14):
    """Tapered blade along a smooth centreline; widths interpolated along it (0 = a point)."""
    c = catmull(cl, n=n)
    seg = np.diff(c, axis=0)
    t = np.vstack([seg, seg[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    s /= s[-1]
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths) / 2
    return Polygon(np.vstack([c + nrm * w[:, None], (c - nrm * w[:, None])[::-1]])).buffer(0)


def rot(pts, c, deg):
    """Rotate points about c by deg (positive = counter-clockwise on screen, i.e. tilting up when facing right)."""
    a = np.radians(-deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(c, float)
    return [tuple(c + R @ (np.asarray(p, float) - c)) for p in pts]


def longest(g):
    """The longest line in a (multi)line geometry."""
    parts = [x for x in getattr(g, "geoms", [g]) if x.geom_type == "LineString" and not x.is_empty]
    if not parts:
        return g
    from shapely.ops import linemerge
    m = linemerge(parts)
    return max(getattr(m, "geoms", [m]), key=lambda x: x.length)


def left_of(line, far=40):
    """Everything left of a roughly vertical line running top -> bottom (ends carried on straight up and down)."""
    cs = list(line.coords)
    if cs[0][1] > cs[-1][1]:
        cs = cs[::-1]
    cs = [(cs[0][0], cs[0][1] - far)] + cs + [(cs[-1][0], cs[-1][1] + far)]
    return Polygon(cs + [(-far, cs[-1][1]), (-far, cs[0][1])]).buffer(0)


def above(line, far=40):
    """Everything above a roughly horizontal line running left -> right (ends carried on sideways)."""
    cs = list(line.coords)
    if cs[0][0] > cs[-1][0]:
        cs = cs[::-1]
    cs = [(cs[0][0] - far, cs[0][1])] + cs + [(cs[-1][0] + far, cs[-1][1])]
    return Polygon(cs + [(cs[-1][0], cs[-1][1] - far), (cs[0][0], cs[0][1] - far)]).buffer(0)


# ------------------------------------------------------------------------------------------------ the puffin
HEAD_PIVOT = (0.0, -10.6)      # the head (and bill) turn about the middle of the neck
HEAD_S = 1.15                  # puffin proportions: a big round head and bill ...
BODY_SY = 0.88                 # ... on a short, chunky body


def puffin(tilt=0.0):
    """Brendan, standing, wings folded, facing right, local mm (feet on y = 0). tilt: degrees the head is turned
    about the neck (positive lifts the beak, negative bends it down)."""
    neck = np.array([HEAD_PIVOT[0], HEAD_PIVOT[1] * BODY_SY])

    def H(pts):          # head coordinates: turned by tilt about the neck, scaled up, set on the shortened body
        return [tuple(neck + HEAD_S * (np.array(q) - np.array(HEAD_PIVOT))) for q in rot(pts, HEAD_PIVOT, tilt)]

    def B(pts):          # body coordinates: the drawn body squeezed to a chunkier height
        return [(x, y * BODY_SY) for x, y in pts]


    # ---- the head: big and round, one outline with the body (back of the head, crown, forehead) ----
    head_pts = H([(-3.05, -11.3), (-3.25, -12.6), (-2.95, -14.0), (-2.1, -15.2), (-0.8, -15.95), (0.7, -16.05),
                  (1.95, -15.6), (2.6, -15.0)])
    # under the bill: the chin and the throat
    chin_pts = H([(2.7, -10.2), (2.5, -9.85)])
    # ---- the body: plump and upright, chest pushed out, back gently round, rump over the short tail ----
    body_pts = B([(2.75, -9.35), (3.45, -8.05), (4.05, -6.45), (4.3, -4.7), (4.1, -3.1), (3.4, -2.0),
                  (2.3, -1.45), (0.6, -1.25), (-1.1, -1.35), (-2.3, -1.65), (-3.2, -2.3),
                  (-3.75, -3.5), (-4.0, -5.1), (-3.95, -6.9), (-3.65, -8.6), (-3.3, -9.9)])
    body = smooth(head_pts + H([(2.85, -14.3), (2.85, -10.9)]) + chin_pts + body_pts, n=14)

    # ---- the bill: the puffin's sign. A tall triangle as deep at the base as the face (crown to chin) and about as
    # long, the apex at mid-height (not hooked like a parrot's), the culmen gently arched, the lower edge running
    # straight down and back to a deep chin ----
    up = H([(2.2, -15.6), (3.6, -15.8), (5.1, -15.2), (6.55, -13.95), (7.45, -12.95), (7.7, -12.5)])
    lo = H([(7.7, -12.5), (7.3, -11.85), (5.95, -10.9), (4.35, -10.15), (2.9, -9.85), (2.2, -9.85)])
    beak = Polygon(np.vstack([catmull(up, n=10), catmull(lo, n=10)[1:],
                              [H([(1.6, -10.6)])[0], H([(1.6, -15.0)])[0]]])).buffer(0)
    beak = beak.buffer(0.3, join_style="round").buffer(-0.3, join_style="round")      # a blunt, rounded tip
    # the bands, bowed toward the tip like the ridges of a real puffin's bill: the blue-grey plate at the base, a
    # pale ridge, and the red outer half, crossed by one groove
    face_edge = curve(H([(2.75, -15.9), (2.85, -12.7), (2.7, -9.6)]), n=10)       # the bill's base on the face
    stripe1 = curve(H([(3.85, -16.3), (4.1, -12.8), (3.85, -9.3)]), n=10)         # plate | ridge
    stripe2 = curve(H([(4.75, -16.2), (5.05, -12.7), (4.75, -9.4)]), n=10)        # ridge | red
    groove = curve(H([(6.05, -15.8), (6.3, -12.6), (6.05, -10.0)]), n=10)         # the groove across the red
    beak_zone = beak.difference(left_of(face_edge))
    blue = beak_zone.intersection(left_of(stripe1))
    gold = beak_zone.intersection(left_of(stripe2)).difference(left_of(stripe1))
    red = beak_zone.difference(left_of(stripe2))
    mouth = curve(H([(3.0, -12.7), (4.6, -12.65), (6.1, -12.6), (7.25, -12.55)]), n=8)

    # ---- the tail: short, pointed, angled down behind the rump ----
    tail = blade(B([(-2.9, -2.6), (-3.6, -1.75), (-4.25, -1.05)]), [1.5, 1.0, 0.3], n=8)

    # ---- legs and orange webbed feet, flat on the ground ----
    legs = [blade([(-1.3, -1.9), (-1.35, -1.0)], [1.05, 1.0], n=4), blade([(0.65, -1.9), (0.7, -1.0)], [1.1, 1.05], n=4)]
    # webbed feet, flat on the ground, toes forward: thick at the heel (so orange glass shows), spreading to the toes
    foot_far = smooth([(-2.35, -1.0), (-1.4, -1.65), (-0.4, -1.3), (0.55, -0.6), (1.15, -0.05), (-2.3, 0.0),
                       (-2.6, -0.45)], n=8)
    foot_near = smooth([(-0.4, -1.05), (0.65, -1.7), (1.75, -1.25), (3.0, -0.6), (3.95, -0.02), (-0.35, 0.0),
                        (-0.65, -0.45)], n=8)
    feet = unary_union(legs + [foot_far, foot_near]).buffer(0.04).buffer(-0.04)
    # fillet the little notches where the feet meet the belly, so the outline runs smoothly round them
    both = unary_union([feet, body])
    fillet = both.buffer(0.2).buffer(-0.2).difference(both).intersection(feet.buffer(0.4))
    feet = unary_union([feet, fillet]).buffer(0)

    # ---- markings ----
    # the black cap: a band over the crown, from the top of the bill back and down to the nape
    cap_line = curve(H([(3.3, -15.1), (1.5, -14.95), (0.0, -14.75), (-1.35, -14.35), (-2.3, -13.55), (-2.75, -12.45),
                        (-3.0, -11.75), (-3.6, -11.4)]), n=12)
    # the big white face: its lower edge (the top of the black collar) from the chin back to the nape
    face_line = curve(H([(3.3, -10.1), (1.3, -10.4), (0.0, -10.7), (-1.3, -11.05), (-2.4, -11.45), (-3.0, -11.75),
                         (-3.6, -11.9)]), n=12)
    # the narrow black collar's lower edge across the throat, running back into the black of the back
    collar_line = curve(B([(4.6, -8.3), (2.6, -8.8), (0.6, -9.3), (-1.4, -9.65), (-3.0, -9.9), (-4.4, -10.0)]), n=12)

    cap = body.intersection(above(cap_line)).difference(beak_zone)
    face = body.difference(above(cap_line)).intersection(above(face_line)).difference(beak_zone)
    collar = body.difference(above(face_line)).intersection(above(collar_line))

    # the folded wing over the side, black like the back, its tip reaching back over the tail; the white flank
    # shows in front of it
    back_line = curve(B([(-1.3, -10.6), (-0.1, -9.3), (0.75, -7.6), (0.95, -5.6), (0.45, -3.8), (-0.8, -2.45),
                         (-2.6, -1.55), (-4.2, -1.1)]), n=12)
    back_line = back_line.difference(above(collar_line))
    if back_line.geom_type != "LineString":
        back_line = max(back_line.geoms, key=lambda g: g.length)
    back = body.difference(above(collar_line)).intersection(left_of(back_line))
    belly = body.difference(above(collar_line)).difference(left_of(back_line))
    # a soft lead across the white belly, round with the body (two large panes, not one huge one)
    belly_line = curve(B([(-2.3, -6.6), (-0.4, -5.6), (1.8, -5.0), (3.6, -4.95), (4.8, -5.2)]), n=12)

    parts = [body, beak, tail, feet]
    sil = unary_union(parts)

    face_side = left_of(face_edge)
    leads = [stripe1, stripe2, groove.intersection(red), beak_zone.exterior,     # the bill's outline is also its base
             cap_line.intersection(face_side),
             face_line.intersection(face_side),
             collar_line.difference(beak_zone), back_line, belly_line.difference(left_of(back_line)),
             tail.exterior.difference(body.buffer(-0.02)),
             feet.exterior.difference(body.buffer(-0.02)),
             body.exterior.intersection(feet.buffer(0.3)).difference(tail.buffer(0.02)),       # where the legs meet the belly
             longest(foot_near.exterior.intersection(foot_far).difference(body))]               # the near foot over the far one

    zones = {"beak": beak_zone, "blue": blue, "gold": gold, "red": red,
             "cap": cap, "face": face, "collar": collar, "back": back, "belly": belly,
             "tail": tail, "feet": feet, "body": body}
    # the small dark eye high in the face, the little triangular mark over it and the dark line running back from it
    eye = H([(1.15, -13.55)])[0]
    tri = H([(0.85, -13.95), (1.5, -13.95), (1.18, -14.45)])
    eye_mark = []
    for f in np.arange(1.0, 0.05, -0.12):                     # nested outlines: a solid little triangle
        c = np.mean(tri, axis=0)
        eye_mark.append(LineString([tuple(c + f * (np.array(q) - c)) for q in tri + [tri[0]]]))
    marks = {
        "eye": (eye, 0.32),
        "details": [curve(H([(0.8, -13.45), (0.0, -13.2), (-0.9, -12.85)]), n=6), mouth] + eye_mark,
        "halo_c": H([(-1.05, -13.15)])[0],          # behind the head, so the beak stands clear of the halo
    }
    return {"parts": parts, "sil": sil, "leads": leads, "zones": zones, "marks": marks}


def place(g, mirror=False, s=1.0, dx=0.0, dy=0.0):
    """Mirror about x = 0 (to face left), scale by s about the origin, then translate (local -> medallion mm).
    Works on shapely geometry and on lists / dicts / (centre, radius) pairs / points of it."""
    sx = -s if mirror else s

    def tp(p):
        return (p[0] * sx + dx, p[1] * s + dy)

    if g is None:
        return None
    if isinstance(g, dict):
        return {k: place(v, mirror, s, dx, dy) for k, v in g.items()}
    if isinstance(g, list):
        return [place(v, mirror, s, dx, dy) for v in g]
    if hasattr(g, "geom_type"):
        return affinity.affine_transform(g, [sx, 0, 0, s, dx, dy])
    if isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], tuple):
        return (tp(g[0]), g[1] * s)                       # (centre, radius)
    if isinstance(g, (tuple, np.ndarray)) and len(g) == 2:
        return tp(g)
    return g


# ------------------------------------------------------------------------------------------------ the curragh
def curragh(length=8.0, depth=2.0, mast_h=10.0, sail_w=5.0, sail_h=6.0, sail_belly=0.0, bow_right=True, yard_over=0.3):
    """The monks' leather boat, local mm: midships on the waterline at the origin, bow to the right (mirror it with
    place() for a boat heading left). A long, low hull of hides on a wicker frame: a gentle sheer, a rockered bottom,
    the bow stem rising forward in a soft point, a lower, fuller stern. A single mast amidships carries a square sail
    on a yard, its sides bowing out a little, a Latin cross on it. Returns parts and zones (local mm)."""
    L, D = length / 2, depth
    # gunwale from stern to bow: dips amidships, rises gently aft and sweeps up at the bow
    sheer = catmull([(-L, -D - 0.45), (-L * 0.55, -D + 0.05), (0.0, -D + 0.2), (L * 0.5, -D + 0.05),
                     (L * 0.85, -D - 0.35), (L + 0.25, -D - 1.0)], n=10)
    # bottom from bow to stern: the stem curving down and back to the waterline, a flat run, the stern rounding up
    bottom = catmull([(L + 0.25, -D - 1.0), (L - 0.05, -D * 0.45), (L - 0.9, -0.05), (L - 1.6, 0.0), (-L + 1.2, 0.0),
                      (-L + 0.45, -0.25), (-L + 0.02, -D * 0.6), (-L, -D - 0.45)], n=10)
    hull = Polygon(np.vstack([sheer, bottom[1:]])).buffer(0)
    hull = hull.buffer(0.12, join_style="round").buffer(-0.12, join_style="round")
    # the mast (thin: its outline lead makes it solid) up to the yard; the yard a straight bar
    mx = -0.1
    y_yard = -D - mast_h
    mast = Polygon([(mx - 0.22, -D + 0.3), (mx + 0.22, -D + 0.3), (mx + 0.2, y_yard), (mx - 0.2, y_yard)])
    yard = blade([(mx - sail_w / 2 - yard_over, y_yard), (mx + sail_w / 2 + yard_over, y_yard)], [0.5, 0.5], n=4)
    y_top = y_yard                       # the sail hangs from the yard's centre line (no lens of glass between them)
    y_foot = y_top + sail_h
    w = sail_w / 2
    sail = Polygon(np.vstack([
        [(mx - w, y_top), (mx + w, y_top)],
        catmull([(mx + w, y_top), (mx + w + sail_belly, y_top + sail_h * 0.5), (mx + w, y_foot)], n=8)[1:],
        catmull([(mx + w, y_foot), (mx, y_foot + 0.4), (mx - w, y_foot)], n=8)[1:],
        catmull([(mx - w, y_foot), (mx - w - sail_belly, y_top + sail_h * 0.5), (mx - w, y_top)], n=8)[1:]])).buffer(0)
    # the cross on the sail: a Latin cross, arms ~1.05 mm wide (glass shows inside its lead)
    cw, ch = sail_w * 0.66, sail_h * 0.74
    cy0 = y_top + (sail_h - ch) / 2 + 0.15
    arm = 1.05
    cross = unary_union([Polygon([(mx - arm / 2, cy0), (mx + arm / 2, cy0), (mx + arm / 2, cy0 + ch), (mx - arm / 2, cy0 + ch)]),
                         Polygon([(mx - cw / 2, cy0 + ch * 0.27), (mx + cw / 2, cy0 + ch * 0.27),
                                  (mx + cw / 2, cy0 + ch * 0.27 + arm), (mx - cw / 2, cy0 + ch * 0.27 + arm)])])
    rig = unary_union([mast, yard])
    parts = [hull, rig, sail]
    return {"parts": parts, "hull": hull, "sail": sail, "cross": cross, "rig": rig, "sheer": LineString(sheer),
            "mast_x": mx, "y_yard": y_yard, "y_foot": y_foot}


# ------------------------------------------------------------------------------------------------ helpers
def fan_angles(region, apex, a_start, a_end, w_min=9.0, w_max=16.0, step=1.0):
    """Angles (deg) of the edges of a fan of wedges from `apex` covering `region` from a_start to a_end, chosen to keep
    every piece the wedges cut out of the region fat (no slivers): each piece thinner than GOOD costs
    (GOOD - thinness)^2, and the path with the least total cost wins. Thinness = 2 * area / perimeter (~ width).
    (The same search as the rooster's sky; copied here so the two coins don't depend on another subject's file.)"""
    GOOD = 0.9
    from shapely.prepared import prep
    region = region.buffer(0).simplify(0.01)
    pr = prep(region)
    grid = list(np.arange(a_start, a_end + 1e-6, step))
    if grid[-1] < a_end - 1e-6:
        grid.append(a_end)

    def wedge(a0, a1):
        pts = [tuple(apex)] + [tuple(apex + 60 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
                               for a in np.linspace(a0, a1, 6)]
        return Polygon(pts)

    cache = {}

    def score(i, j):
        if (i, j) not in cache:
            w = wedge(grid[i], grid[j])
            cost = 0.0
            if pr.intersects(w):
                g = region.intersection(w)
                for p in getattr(g, "geoms", [g]):
                    if p.geom_type == "Polygon" and not p.is_empty:
                        cost += max(0.0, GOOD - 2 * p.area / max(p.length, 1e-9)) ** 2
            cache[(i, j)] = cost
        return cache[(i, j)]

    best = {0: (0.0, None)}
    for j in range(1, len(grid)):
        cands = []
        for i in list(best):
            w = grid[j] - grid[i]
            if w_min - 1e-6 <= w <= w_max + 1e-6 or (j == len(grid) - 1 and w <= w_max + 1e-6):
                cands.append((best[i][0] + score(i, j) + 1e-4 * abs(w - (w_min + w_max) / 2), i))
        if cands:
            b_ = min(cands)
            best[j] = (b_[0], b_[1])
    j, path = len(grid) - 1, []
    while j is not None:
        path.append(grid[j])
        j = best[j][1]
    return path[::-1]


def sea_dashes(pane, pitch=0.42, dash=1.1, gap=0.4, inset=0.1):
    """Water: staggered horizontal dashes."""
    reg = pane.buffer(-inset)
    x0, y0, x1, y1 = pane.bounds
    out = []
    for j, y in enumerate(np.arange(y0 + 0.25, y1, pitch)):
        x = x0 - ((dash + gap) / 2 if j % 2 else 0.0)
        while x < x1:
            out.append(LineString([(x, y), (x + dash, y)]).intersection(reg))
            x += dash + gap
    return out
