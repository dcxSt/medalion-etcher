"""Thomas the Platypus - the doubter's finger (John 20:27). Reverse of thomas-platypus.

"When naturalists in London were first presented with his skin in 1799 they assumed it was a hoax and searched
it for stitches; one of them poked him, which he remembers. He took the name of the apostle who also needed to
touch before he would believe."

The upper room, the doors being shut (John 20:26). Thomas has drawn himself up to his full height, sitting up on his
haunches, haloed, leaning back a little from the finger, bill held out level: patiently affronted. His broad,
cross-hatched beaver's tail stands out stiffly behind him, one webbed hand is pressed to his chest ("well, I
never"), his webbed foot is planted on the floorboards, and his eye is heavy-lidded under a flat brow. Out of the
upper left, from a dark sleeve with a turned-back cuff, a doubtful human hand reaches down and pokes the end of his
bill with one finger, to see whether he is real.

The room: a wall of coursed stone; a two-light round-arched window in the right shoulder, leaded in diamonds; the
shut door, barred, low on the left; a floor of boards running back to the wall.

Thomas is the shared figure of _thomas_platypus_common.py (head, bill, eye, tail, feet and textures), here in an
upright pose, mirrored to face left. His halo is painted here as part of the subject (a pearled rim round a
glory): the frame's own halo would be squeezed against the collar, because the builder grows the group until his
head nearly touches it. Design units are mm on the medallion; the builder lands at about 1.1 mm per unit and the
scenery is drawn in design units through ctx.T, so it follows the placement. The fit is set by the poking hand
against the collar and ring at the upper left, his halo under the collar, and his foot and tail on the ring.
Y points down.
"""
import os
import sys

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _thomas_platypus_common as tp  # noqa: E402
import medallion_lib as ml  # noqa: E402
from medallion_lib import Subject  # noqa: E402

# ---------------- Thomas, drawn up to his full height (built facing right, then mirrored) ----------------
SQUAT = 0.86          # the sitting-up body's height (the head comes down with it, clear of the collar)
LEAN = 11.0           # he leans back from the finger (deg)
TILT = 3.0            # and holds his bill up a little more than level (deg, before the lean)


def lean(pts, piv=(1.0, 0.0)):
    """Squash a sitting-up outline to SQUAT of its height, then lean it back (top toward -x) by LEAN deg."""
    a = np.radians(LEAN)
    out = []
    for x, y in pts:
        y = y * SQUAT
        dx, dy = x - piv[0], y - piv[1]
        out.append((piv[0] + dx * np.cos(a) + dy * np.sin(a), piv[1] - dx * np.sin(a) + dy * np.cos(a)))
    return out


POSE = dict(
    head=(lean([(0.45, -9.3)])[0], TILT + LEAN, 1.15),
    under_n=2,                                   # from the chin straight down the chest
    torso=lean([(3.0, -7.3), (3.75, -5.95), (4.15, -4.35), (4.1, -2.85), (3.6, -1.6), (2.5, -0.85), (0.9, -0.75),
                (-0.5, -1.15), (-1.35, -2.3), (-1.65, -4.0), (-1.45, -5.8), (-1.05, -7.4), (-0.6, -8.9)]),
    legs={
        # sitting up, his hind leg is hidden in his body: the webbed foot comes straight out under it
        "hind_near": {"joints": [(1.8, -2.1), (1.85, -2.0)], "widths": [0.5, 0.5], "foot": (2.0, 0.0)},
        # his near forelimb is drawn up, the webbed hand pressed to his chest ("well, I never")
        "fore_near": {"joints": lean([(2.2, -4.5), (3.4, -4.5), (4.15, -4.9)]), "widths": [1.6, 1.35, 1.15],
                      "foot": tuple(lean([(3.65, -4.65)])[0]) + (2.4, -28 - LEAN, 1.6)},
    },
    tail_lift=58.0, tail_pivot=(1.0, -3.4), tail_shift=(-2.2, 1.6),
    belly_line=tp.curve(lean([(1.2, -10.2), (2.0, -7.7), (2.45, -5.8), (2.55, -3.9), (2.2, -2.2), (1.3, -0.2)]), n=12),
    belly_side=(1, 0),
    belly_stops_at_face=True,
    face_line=tp.curve(lean([(-1.5, -9.4), (0.0, -9.15), (1.4, -8.85), (2.8, -8.1), (3.9, -7.5)]), n=8),
    head_side=(0, -1),
    look=(0.7, -0.75),
    lid=0.5,
)
PLACE = dict(k=1.18, off=(0.0, 30.6), mirror_x=9.25)       # mirrored to face left; his feet on y = 30.6 mm

# ---------------- the doubter's hand (mm) ----------------
POKE_AT = (6.4, 0.62)      # where the fingertip lands on the bill, near its tip (Thomas's head frame: s along, h up)
HAND_DIR = 66.0            # the way the finger points (deg, 0 = right, + = down): steeply down onto the bill
HAND_K = 1.0
TIP = np.array([6.85, -0.55])   # the fingertip in the hand's own units
HALO_AT, HALO_R = (1.1, 0.9), 3.4      # his halo: centre in his head frame, radius (design units)


def poking_hand(tip, ang, k=1.0):
    """A right hand seen from the back, reaching in from the upper left: the index finger straight out (it pokes),
    the other three fingers curled under it (painted creases between them, the knuckles across the back of the
    hand). A cuff at the wrist and a wide sleeve behind it running back off the rim. Local units: x along the finger,
    y across (+ = the palm side); placed by its fingertip. Returns (sleeve, cuff, hand, painted lines) in mm."""
    a = np.radians(ang)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    at = np.asarray(tip, float) - k * (R @ TIP)          # placed by its fingertip
    T = lambda pts: [tuple(at + k * (R @ np.array(p))) for p in pts]
    back = tp.smooth(T([(-0.1, -1.25), (1.2, -1.4), (2.5, -1.35), (3.3, -1.1), (3.55, -0.3), (3.35, 0.75),
                        (2.4, 1.25), (1.0, 1.3), (-0.1, 1.2)]), n=8)
    index = tp.smooth(T([(2.8, -1.25), (4.5, -1.3), (6.1, -1.15), (6.85, -0.8), (6.8, -0.3), (6.1, -0.12),
                         (4.5, -0.15), (2.8, -0.2)]), n=8)
    curled = tp.smooth(T([(2.9, -0.2), (4.0, -0.15), (4.5, 0.25), (4.55, 0.95), (4.1, 1.4), (3.1, 1.5),
                          (2.5, 1.2)]), n=8)
    hand = unary_union([back, index, curled]).buffer(0.06).buffer(-0.06)
    cuff = Polygon(T([(-1.5, -1.75), (0.15, -1.6), (0.15, 1.65), (-1.5, 1.85)]))
    sleeve = Polygon(T([(-1.4, -1.85), (-14.0, -3.6), (-14.0, 4.4), (-1.4, 1.95)]))
    lines = [LineString(T([(3.2, -0.18), (4.4, -0.14), (5.2, -0.13)])),        # the finger over the curled ones
             LineString(T([(3.45, 0.35), (4.15, 0.38), (4.5, 0.42)])),          # between the curled fingers
             LineString(T([(3.35, 0.9), (4.05, 0.95), (4.45, 0.98)])),
             LineString(T([(2.45, -0.65), (2.9, -0.2), (2.95, 0.45), (2.7, 1.0)]))]   # the knuckles
    # (no nail: inside its lead the finger's glass is too narrow for one)
    return sleeve, cuff, hand, lines


# ---------------- the room (design units) ----------------
FLOOR_Y = 25.2                         # where the wall meets the floor
WIN_X, WIN_W, WIN_SPRING, WIN_SILL = 25.6, 1.15, 11.0, 15.8    # the window: centre x, each light's half-width,
                                                                # where the round heads spring, the sill
WIN_GAP = 0.5                          # the mullion between the two lights
DOOR_X, DOOR_W, DOOR_SPRING = 6.2, 2.6, 21.0      # the shut door: centre x, half-width, where its arch springs


def build(style):
    P0 = tp.platypus(POSE)
    P = tp.place(P0, **PLACE)
    sleeve, cuff, hand, finger_lines = poking_hand(P["Hp"](*POKE_AT), HAND_DIR, HAND_K)
    # his own halo, painted as part of the subject (the frame's halo would be squeezed out against the collar,
    # because the builder grows the group until his head nearly touches it): a pearled rim round a glory
    halo_c, halo_r = np.array(P["Hp"](*HALO_AT)), HALO_R
    rim_w = 0.9                                         # wide enough for glass inside its 0.45 mm outline
    halo = Point(*halo_c).buffer(halo_r, 96).difference(P["sil"].buffer(0.01))
    halo_inner = Point(*halo_c).buffer(halo_r - rim_w, 96)
    parts = [P["sil"], hand, halo]
    leads = list(P["leads"]) + [hand.exterior.intersection(P["sil"].buffer(0.05)),   # the finger against the bill
                                halo_inner.exterior.difference(P["sil"].buffer(0.02)),
                                P["sil"].exterior.intersection(Point(*halo_c).buffer(halo_r + 0.05, 96))]

    def role_of(pt, pane):
        if P["sil"].buffer(0.02).contains(pt):
            return P["role"](pt)
        if hand.buffer(0.05).contains(pt):
            return "hand"
        return "my_halo_inner" if halo_inner.contains(pt) else "my_halo_rim"

    # ---------------- the upper room (design units, mapped through ctx.T) ----------------
    def scenery(ctx, fr):
        print("placement k=%.4f off=(%.3f, %.3f)" % (ctx.k, ctx.off[0], ctx.off[1]))
        big = 60
        regs = [{"poly": box(-big, -big, big, FLOOR_Y), "role": "wall"}]
        # the two-light window: two round-headed lights side by side, a mullion of wall between them
        th = np.linspace(np.pi, 0, 30)
        for cx in (WIN_X - WIN_W - WIN_GAP / 2, WIN_X + WIN_W + WIN_GAP / 2):
            head = [(cx + WIN_W * np.cos(t), WIN_SPRING - WIN_W * np.sin(t)) for t in th]
            light = Polygon([(cx - WIN_W, WIN_SILL)] + head + [(cx + WIN_W, WIN_SILL)])
            regs.append({"poly": light, "role": "window"})
        # the shut door: a round-headed door of planks, a wooden bar across it
        door = Polygon([(DOOR_X - DOOR_W, FLOOR_Y)] + [(DOOR_X + DOOR_W * np.cos(t), DOOR_SPRING - DOOR_W * np.sin(t))
                                                       for t in th] + [(DOOR_X + DOOR_W, FLOOR_Y)])
        regs.append({"poly": door, "role": "door",
                     "leads": [LineString([(x, DOOR_SPRING - DOOR_W - 1), (x, FLOOR_Y + 1)])
                               for x in np.arange(DOOR_X - DOOR_W + 1.3, DOOR_X + DOOR_W - 0.6, 1.3)]})
        regs.append({"poly": box(DOOR_X - DOOR_W - 1, 22.3, DOOR_X + DOOR_W + 1, 23.0), "role": "bar"})
        # the floor: boards running back to the wall, gently converging (their vanishing point is high above)
        vp = np.array([17.5, -40.0])
        boards = []
        lowest = P["sil"].bounds[3]
        sole = P["sil"].intersection(box(-big, lowest - 0.8, big, big)).buffer(1.6)
        for x in np.arange(-30, 70, 2.6):
            far = vp + (np.array([x, 40.0]) - vp) * (FLOOR_Y - 1 - vp[1]) / (40.0 - vp[1])
            board = LineString([tuple(far), (x, 40.0)])
            if not board.intersects(sole):                  # no joint right under his feet (no sliver there)
                boards.append(board)
        regs.append({"poly": box(-big, FLOOR_Y, big, big), "role": "floor", "leads": boards})
        # the doubter's sleeve and cuff
        regs.append({"poly": sleeve, "role": "sleeve", "lead_mm": 0.45})
        regs.append({"poly": cuff, "role": "cuff", "lead_mm": 0.45})
        regs = [dict(r, poly=tp.snap(ctx.T(r["poly"])), leads=[ctx.T(ln) for ln in r.get("leads", [])]) for r in regs]
        return tp.tidy(regs, fr["avail"], min_w=1.0, hard=("window", "door", "sleeve", "cuff", "bar"))

    # ---------------- painted glass (mm) ----------------
    def wall(pane, ctx):
        """Coursed stone: small ashlar blocks in stretcher bond, on a fixed grid so the courses run on
        across every pane of the wall."""
        reg = pane.buffer(-0.12)
        x0, y0, x1, y1 = pane.bounds
        h, w = 1.15, 2.8
        out = []
        for j in range(int(np.floor(y0 / h)), int(np.ceil(y1 / h)) + 1):
            yy = j * h
            out.append(LineString([(x0 - 1, yy), (x1 + 1, yy)]).intersection(reg))
            for xx in np.arange(np.floor(x0 / w) * w - w + (w / 2 if j % 2 else 0), x1 + w, w):
                out.append(LineString([(xx, yy), (xx, yy + h)]).intersection(reg))
        return [g for l in out for g in ml.flat(l) if g.length > 0.5]     # no lone scraps in narrow strips

    def window(pane, ctx):
        """Leaded lights: diamond quarries."""
        reg = pane.buffer(-0.1)
        return tp.hatch(reg, 0.6, 60) + tp.hatch(reg, 0.6, -60)

    def door(pane, ctx):
        """Dark oak planks: close vertical grain."""
        return tp.hatch(pane.buffer(-0.08), 0.3, 90)

    def bar(pane, ctx):
        """The oak bar across the door: dark, its grain running along it."""
        reg = pane.buffer(-0.06)
        return tp.hatch(reg, 0.26, 0) + tp.hatch(reg, 0.5, 90)

    def floor(pane, ctx):
        """Floorboards: a little grain running along each board, toward the wall."""
        reg = pane.buffer(-0.16)
        c = pane.representative_point()
        vp = ctx.Tp([(17.5, -40.0)])[0]
        d = np.array([c.x, c.y]) - vp
        ang = np.degrees(np.arctan2(d[1], d[0]))
        rng = np.random.default_rng(int(c.x * 10) % 997)
        out = []
        for ln in tp.hatch(reg, 0.55, ang):
            for g in ml.flat(ln):
                L = g.length
                s0 = rng.uniform(0, 0.8)
                while s0 < L:
                    s1 = min(s0 + rng.uniform(0.7, 1.6), L)
                    out.append(LineString([g.interpolate(s0).coords[0], g.interpolate(s1).coords[0]]))
                    s0 = s1 + rng.uniform(0.6, 1.4)
        return out

    def sleeve_tex(pane, ctx):
        """The doubter's sleeve: dark glass."""
        reg = pane.buffer(-0.08)
        return tp.hatch(reg, 0.34, 30) + tp.hatch(reg, 0.34, -60)

    def cuff_tex(pane, ctx):
        """The turned-back cuff: lines across it."""
        return tp.hatch(pane.buffer(-0.08), 0.3, 90 + HAND_DIR)

    def hand_tex(pane, ctx):
        return [l.intersection(pane.buffer(-0.1)) for l in finger_lines]

    tex = tp.platypus_textures(P, -1)
    H = style["halo"]

    def my_halo_rim(pane, ctx):
        return ml.tex_pearls(pane, ctx.Tp(halo_c), halo_r * ctx.k, rim_w, H["pearl_step_deg"], H["pearl_radius_mm"])

    def my_halo_inner(pane, ctx):
        return ml.tex_glory(pane, ctx.Tp(halo_c), H["glory_step_deg"])

    tex.update({"wall": wall, "window": window, "door": door, "bar": bar, "floor": floor, "sleeve": sleeve_tex,
                "cuff": cuff_tex, "hand": hand_tex, "my_halo_rim": my_halo_rim, "my_halo_inner": my_halo_inner})

    eye = [P["f"](e) for e in tp.eye_lines(P0["eye_c"], P0["eye_r"], P0["look"], P0["lid"], 1, tilt=TILT + LEAN,
                                            brow=True)]
    return Subject(
        name="thomas-platypus-doubt",
        parts=parts,
        leads=leads,
        role_of=role_of,
        details=P["details"] + eye,
        eyes=P["nostrils"],
        scenery=scenery,
        sky_rays=0,
        textures=tex,
    )
