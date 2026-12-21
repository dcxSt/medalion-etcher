#!/usr/bin/env python3
"""Quality audit for a subject: the checks the build can't do. Run it on every design before delivery.

    python3 scripts/audit.py subjects/<subject>.py                 # report
    python3 scripts/audit.py subjects/<subject>.py --zoom DIR      # also write a 4000 px render + crops to DIR

It builds the subject (to a temp file, not out/) and reports:
  * scale, gaps, pane count;
  * SLIVERS: glass panes in the picture that are too thin or too small to etch well
    (inscribed radius < 0.2 mm or area < 0.25 mm^2). The frame's own ring, collar and halo-rim
    pieces are skipped;
  * DANGLING leads: subject leads and scenery leads whose ends stop in the middle of a pane
    (more than 0.08 mm from any other lead or outline);
  * FLOODED panes: glass panes that the builder's nested lead fill swamped with lead lines, so
    they etch solid black. This happens where leads meet at shallow angles or curves are very
    dense; it passes the build and validate, and is easy to miss in the preview;
  * LEAD BLOBS: solid black lead areas more than 2 mm across (inscribed radius > 1 mm), e.g. a
    whole region filled solid because its geometry kept a fixed precision grid (see SKILL.md).
Exit code 1 if anything is flagged, so it can gate delivery. --zoom crops are for your eyes:
look at every one (SKILL.md zoom checklist).
"""
import argparse
import importlib.util
import os
import sys
import tempfile

import numpy as np
from shapely.geometry import Point
from shapely.ops import polylabel, unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import medallion_lib as ml  # noqa: E402

MIN_INRADIUS_MM = 0.2
MIN_AREA_MM2 = 0.25
DANGLE_MM = 0.08


def load(path, style):
    spec = importlib.util.spec_from_file_location("audit_subject", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build(style)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject")
    ap.add_argument("--style", default=ml.DEFAULT_STYLE)
    ap.add_argument("--zoom", help="directory for a 4000 px render and crops of the picture")
    a = ap.parse_args()
    med, style = ml.load_json(ml.DEFAULT_MEDALLION), ml.load_json(a.style)
    subj = load(a.subject, style)

    # --- spy on the builder: panes, placement, scenery ---
    cap = {"polys": [], "scene": []}
    orig_polys, orig_ctx, orig_check = ml.polys, ml.Ctx.__init__, ml.check_lines

    orig_union = ml.unary_union

    def spy_union(g, *args, **kw):
        r = orig_union(g, *args, **kw)
        try:
            cap.setdefault("unions", []).append((len(g), r))
        except TypeError:
            pass
        return r

    def spy_check(lines, med_):
        cap["lines"] = lines
        return orig_check(lines, med_)

    def spy_polys(g):
        r = orig_polys(g)
        cap["polys"].append(r)
        return r

    def spy_ctx(self, k, off, *rest, **kw):
        cap["k"], cap["off"] = k, np.asarray(off)
        orig_ctx(self, k, off, *rest, **kw)
        cap["ctx"] = self

    ml.polys, ml.Ctx.__init__, ml.check_lines, ml.unary_union = spy_polys, spy_ctx, spy_check, spy_union
    if subj.scenery:
        user_scenery = subj.scenery

        def spy_scenery(ctx, fr):
            regs = user_scenery(ctx, fr)
            cap["scene"] = regs
            cap["frame"] = fr
            return regs
        subj.scenery = spy_scenery
    tmp = os.path.join(tempfile.mkdtemp(), "audit.svg")
    try:
        rep = ml.build_medallion(subj, med, style, tmp, None, verbose=False)
    finally:
        ml.polys, ml.Ctx.__init__, ml.check_lines, ml.unary_union = orig_polys, orig_ctx, orig_check, orig_union

    ctx, k = cap["ctx"], cap["k"]
    D = med["diameter_mm"]
    c0 = np.array([D / 2, D / 2])
    hole_c = np.array([med["hole"].get("center_from_left_mm", D / 2), med["hole"]["center_from_top_mm"]])
    hole_r = med["hole"]["diameter_mm"] / 2
    F, W = style["frame"], style["leads_mm"]
    col_out = hole_r + med["clearance"]["min_gap_hole_edge_mm"] + W["border"] / 2 + 0.02 + F["collar_band_mm"]
    r_ring = D / 2 - med["clearance"]["min_gap_rim_mm"] - W["border"] / 2 - 0.02 - F["ring_band_mm"]
    halo = None
    if subj.halo:
        hc, hr = subj.halo
        halo = (ctx.Tp(hc), hr * k, style["halo"]["rim_width_mm"])

    panes = max(cap["polys"], key=len) if cap["polys"] else []
    slivers = []
    for p in panes:
        if p.area < 0.003:
            continue
        pt = np.array(p.representative_point().coords[0])
        if np.linalg.norm(pt - c0) > r_ring - 0.05 or np.linalg.norm(pt - hole_c) < col_out + 0.05:
            continue                                   # frame ring / collar pieces
        if halo is not None:
            d = np.linalg.norm(pt - halo[0])
            if halo[1] - halo[2] - 0.1 < d < halo[1] + 0.05:
                continue                               # the halo's pearl rim band
        inr = polylabel(p, 0.005).distance(p.exterior)
        if inr < MIN_INRADIUS_MM or p.area < MIN_AREA_MM2:
            slivers.append((p.area, inr, pt))

    # --- dangling leads (subject + scenery) ---
    SIL = ctx.T(unary_union(subj.parts).buffer(0))
    sub_leads = [g for l in subj.leads for g in ml.flat(ctx.T(l).intersection(SIL)) if g.length > 0.1]
    scene_bounds, scene_leads = [], []
    for r in cap["scene"]:
        scene_bounds.append(r["poly"].boundary)
        vis = r["poly"]
        for l in r.get("leads", []):
            scene_leads += [g for g in ml.flat(l.intersection(vis)) if g.length > 0.1]
    field_edge = Point(*c0).buffer(r_ring, 256).boundary
    collar_edge = Point(*hole_c).buffer(col_out, 256).boundary
    dangles = []
    all_lines = sub_leads + scene_leads
    base = unary_union([SIL.boundary, field_edge, collar_edge] + scene_bounds)
    for i, g in enumerate(all_lines):
        if g.is_closed:
            continue                                   # a closed ring (an eye, a cross outline) has no loose ends
        others = unary_union([base] + [h for j, h in enumerate(all_lines) if j != i])
        for end in (g.coords[0], g.coords[-1]):
            if np.linalg.norm(np.array(end) - c0) > r_ring + 0.2:
                continue
            d = Point(end).distance(others)
            if d > DANGLE_MM:
                dangles.append((end, d, "scenery" if i >= len(sub_leads) else "subject"))

    # --- flooded panes: the nested lead fill covering a pane's interior ---
    lead_lines = unary_union(cap.get("lines", [])[:rep["lead_lines"]])
    flooded = []
    for p in panes:
        if p.area < 0.3:
            continue
        core = p.buffer(-0.12)
        if core.is_empty:
            continue
        hit = lead_lines.intersection(core)
        if not hit.is_empty and hit.length > 3 * core.length + 1:
            flooded.append((p.area, np.array(p.representative_point().coords[0])))

    # --- lead blobs: the merged lead mask (the builder's largest union) with a fat solid region ---
    blobs = []
    if cap.get("unions"):
        lead_mask = max(cap["unions"], key=lambda t: t[0])[1]
        for p in ml.polys(lead_mask):
            pole = polylabel(p, 0.005)
            r = pole.distance(p.boundary)
            if r > 1.0:
                blobs.append((r, np.array(pole.coords[0])))

    print(f"{os.path.basename(a.subject)}: ok={rep['ok']} scale={rep['scale_mm_per_unit']} "
          f"gap_rim={rep['gap_to_rim_mm']} gap_hole={rep['gap_to_hole_edge_mm']} panes={rep['panes']}")
    for ar, inr, pt in sorted(slivers, key=lambda s: s[1]):
        print(f"  SLIVER  at ({pt[0]:.2f}, {pt[1]:.2f}) mm: area {ar:.2f} mm^2, inscribed radius {inr:.2f} mm")
    for end, d, kind in dangles:
        print(f"  DANGLING {kind} lead end at ({end[0]:.2f}, {end[1]:.2f}) mm, {d:.2f} mm from any lead")
    for ar, pt in flooded:
        print(f"  FLOODED pane at ({pt[0]:.2f}, {pt[1]:.2f}) mm: area {ar:.2f} mm^2 filled with lead (etches solid black)")
    for r, pt in blobs:
        print(f"  LEAD BLOB at ({pt[0]:.2f}, {pt[1]:.2f}) mm: solid black {2 * r:.1f} mm across")
    print(f"  {len(slivers)} slivers, {len(dangles)} dangling lead ends, {len(flooded)} flooded panes, {len(blobs)} lead blobs")

    if a.zoom:
        os.makedirs(a.zoom, exist_ok=True)
        big = os.path.join(a.zoom, "big.png")
        print("  zoom:", ml.render_png(tmp, big, 4000))
        try:
            from PIL import Image
            im = Image.open(big)
            s = im.size[0] / D
            x0, y0, x1, y1 = SIL.bounds
            x0, y0 = max(x0 - 1, 0), max(y0 - 1, 0)
            x1, y1 = min(x1 + 1, D), min(y1 + 1, D)
            xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
            tiles = {"tl": (x0, y0, xm, ym), "tr": (xm, y0, x1, ym), "bl": (x0, ym, xm, y1), "br": (xm, ym, x1, y1)}
            for name, (u0, v0, u1, v1) in tiles.items():
                im.crop((int(u0 * s), int(v0 * s), int(u1 * s), int(v1 * s))).save(os.path.join(a.zoom, f"crop-{name}.png"))
            print(f"  crops: {a.zoom}/crop-{{tl,tr,bl,br}}.png (subject bounding box in quarters)")
        except ImportError:
            print("  (install Pillow for crops)")
    sys.exit(1 if (slivers or dangles or flooded or blobs or not rep["ok"]) else 0)


if __name__ == "__main__":
    main()
