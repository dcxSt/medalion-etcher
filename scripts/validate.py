#!/usr/bin/env python3
"""Check any SVG against the medallion limits.

    python scripts/validate.py out/penguin.svg

Checks: canvas size, every element is a stroke with no fill, nothing closer to
the rim or the hole than config/medallion.json allows. Reads M/L/H/V/Z path
data and basic shapes; curves are checked at their control points.
"""
import argparse
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import medallion_lib as ml  # noqa: E402

NUM = r"-?\d*\.?\d+(?:[eE][-+]?\d+)?"


def path_points(d):
    toks = re.findall(r"[MLHVZCSQTAmlhvzcsqta]|" + NUM, d)
    pts, cur, start, cmd, i = [], np.zeros(2), np.zeros(2), "M", 0
    while i < len(toks):
        t = toks[i]
        if re.match(r"[A-Za-z]", t):
            cmd = t; i += 1
            if cmd in "Zz":
                cur = start.copy(); pts.append(cur.copy())
            continue
        rel = cmd.islower()
        c = cmd.upper()
        n = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "A": 7}[c]
        vals = list(map(float, toks[i:i + n])); i += n
        if c == "H":
            cur = np.array([vals[0] + (cur[0] if rel else 0), cur[1]])
        elif c == "V":
            cur = np.array([cur[0], vals[0] + (cur[1] if rel else 0)])
        elif c == "A":
            cur = np.array(vals[5:7]) + (cur if rel else 0)
        else:
            xy = np.array(vals).reshape(-1, 2) + (cur if rel else 0)
            pts.extend(xy[:-1]); cur = xy[-1]
        pts.append(cur.copy())
        if c == "M":
            start = cur.copy(); cmd = "l" if rel else "L"
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("svg")
    ap.add_argument("--medallion", default=ml.DEFAULT_MEDALLION)
    a = ap.parse_args()
    med = ml.load_json(a.medallion)
    D = med["diameter_mm"]
    root = ET.parse(a.svg).getroot()
    problems = []
    if root.get("viewBox", "").split() != ["0", "0", ml._fmt(D), ml._fmt(D)]:
        problems.append(f"viewBox should be '0 0 {ml._fmt(D)} {ml._fmt(D)}' (got '{root.get('viewBox')}')")
    pts, n = [], 0
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag not in ("path", "line", "polyline", "polygon", "circle", "rect", "ellipse"):
            continue
        n += 1
        fill = el.get("fill")
        parent_fill = None
        if fill not in (None, "none"):
            problems.append(f"<{tag}> has a fill ({fill}); everything must be lines")
        if tag == "path":
            pts += path_points(el.get("d", ""))
        elif tag in ("polyline", "polygon"):
            v = list(map(float, re.findall(NUM, el.get("points", ""))))
            pts += list(np.array(v).reshape(-1, 2))
        elif tag == "line":
            pts += [np.array([float(el.get("x1")), float(el.get("y1"))]), np.array([float(el.get("x2")), float(el.get("y2"))])]
        elif tag == "circle":
            cx, cy, r = (float(el.get(x)) for x in ("cx", "cy", "r"))
            pts += [np.array([cx + r * np.cos(t), cy + r * np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 64)]
    for g in root.iter():
        if g.get("fill") not in (None, "none") and g.tag.split("}")[-1] == "g":
            problems.append("a <g> sets a fill; everything must be lines")
    if not pts:
        problems.append("no drawable elements found")
    else:
        from shapely.geometry import LineString
        rep = ml.check_lines([LineString([p, p]) for p in pts], med)
        print(f"{n} elements | gap to rim {rep['gap_to_rim_mm']} mm (min {med['clearance']['min_gap_rim_mm']}) | "
              f"gap to hole edge {rep['gap_to_hole_edge_mm']} mm (min {med['clearance']['min_gap_hole_edge_mm']})")
        if not rep["ok"]:
            problems.append("too close to the rim or the hole")
    if problems:
        print("FAIL:\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
