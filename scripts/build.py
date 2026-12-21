#!/usr/bin/env python3
"""Build a medallion SVG from a subject file.

    python scripts/build.py subjects/snail.py
    python scripts/build.py subjects/penguin.py --style config/style-default.json --out out/penguin.svg

Writes the laser SVG (lines only, one colour) and a PNG preview on a mock-up of
the blank medallion. Exits with code 1 if the result breaks the medallion limits.
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import medallion_lib as ml  # noqa: E402


def load_subject(path, style):
    spec = importlib.util.spec_from_file_location("subject_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    subj = mod.build(style)
    if not subj.name or subj.name == "subject":
        subj.name = os.path.splitext(os.path.basename(path))[0]
    return subj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject", help="path to a subject .py file with a build(style) function")
    ap.add_argument("--style", default=ml.DEFAULT_STYLE)
    ap.add_argument("--medallion", default=ml.DEFAULT_MEDALLION)
    ap.add_argument("--out", help="output SVG (default: out/<subject>.svg)")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()

    med, style = ml.load_json(a.medallion), ml.load_json(a.style)
    subj = load_subject(a.subject, style)
    out = a.out or os.path.join(ml.ROOT, "out", f"{subj.name}.svg")
    png = None if a.no_preview else os.path.splitext(out)[0] + "-preview.png"
    rep = ml.build_medallion(subj, med, style, out, png, seed=a.seed)
    print(f"wrote {out}" + (f" and {png}" if png else ""))
    if not rep["ok"]:
        print("FAILED medallion limits - see gap values above", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
