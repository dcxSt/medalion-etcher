# medalion-galvo-svg-generator

A Claude skill plus a small Python generator. It makes laser-ready SVGs of any
subject for one specific medallion: 35 mm across, with a 10 mm hole near the
top. It's built for a 50 W galvo laser running in line mode.

![snail example](examples/snail-preview.png)

Browse every finished design in the [examples gallery](examples/README.md).

The default style is a one-colour Catholic stained-glass rose window:
- bold leads
- heraldic hatching standing in for glass colours
- a jewelled border and a collar around the hole
- rays fanning out from the hole
- a halo behind the subject's head
- four small crosses

## Use it with Claude

Add the repo as a skill (it has `SKILL.md` at the top level). Then ask for
things like:

> make me a penguin medallion in the default art style

Claude writes `subjects/penguin.py`, builds it, checks the preview, iterates,
and hands back `out/penguin.svg` with a preview PNG.

## Use it by hand

```bash
pip install -r requirements.txt           # shapely, numpy (+ rsvg-convert or cairosvg for previews)
python scripts/build.py subjects/snail.py # -> out/snail.svg, out/snail-preview.png
python scripts/validate.py out/snail.svg  # checks blank-spec stamp, lines-only, clearances
```

## Layout

```
SKILL.md                    instructions Claude follows
config/medallion.json       FIXED physical facts: size, hole, clearances, laser line step
config/style-default.json   art direction + frame/texture settings (change freely)
scripts/medallion_lib.py    frame, placement, rays, textures, lines-only leads, checks, SVG writer
scripts/build.py            build one subject -> SVG + preview
scripts/validate.py         check SVGs against the current blank spec and the medallion limits
subjects/snail.py           the reference design
subjects/_template.py       minimal example to copy for a new subject
examples/                   finished designs (SVG + preview), gallery in examples/README.md
```

## Medallion facts (from `config/medallion.json`)

- 35 mm diameter, 10 mm hole, hole centre 8.6 mm from the top edge (measured from an etched blank)
- nothing within 0.6 mm of the hole edge or 0.95 mm of the rim
- every SVG is stamped with the blank spec it was built for; `validate.py` rejects stale files
- lines only; leads drawn as nested lines 0.045 mm apart so they mark solid
