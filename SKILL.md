---
name: medalion-galvo-svg-generator
description: Make a laser-ready, lines-only SVG of any subject (animal, object, figure) for the owner's 35 mm medallion with the 10 mm hole, in a named art style (default is the stained-glass rose window). Use for requests like "make me a penguin medallion".
---

# Medallion galvo SVG generator

Turns "make me a <subject> medallion" into an SVG that a 50 W galvo laser can
etch onto one specific medallion blank, and a preview of how it will look.

Everything is drawn with lines only (one colour, no fills). Leads are drawn as
tightly nested lines, so they still mark solid in line mode.

## Two kinds of settings - treat them differently

| File | What it holds | May you change it? |
|---|---|---|
| `config/medallion.json` | The physical blank: diameter, hole size and position, clearances to the rim and hole, the laser line step. | **No**, unless the owner says the medallion or laser changed. Then repeat the new numbers back before using them. |
| `config/style-*.json` | The art direction: notes in `direction`, frame look, lead widths, which texture each kind of piece gets. | Yes. "Default art style" means `config/style-default.json`. If asked for a new look, copy it to a new style file. Only edit the default when the owner asks to change the default. |

Always read the chosen style file's `direction` notes before designing, and follow them.
Don't copy them into this skill: the style file is the source of truth, and it changes.

## Setup (once per environment)

```bash
pip install -r requirements.txt        # shapely, numpy
# preview PNGs need rsvg-convert (librsvg) or: pip install cairosvg
```

## Workflow

1. **Read the configs.** Read `config/medallion.json` and the style file (default: `config/style-default.json`). Note the roles in `roles` and the textures in `textures`.
2. **Read the examples.** Read `subjects/snail.py` (the finished reference design; its preview is `examples/snail-preview.png`) and `subjects/_template.py` (a small, plain example of the whole API).
3. **Write the subject.** Create `subjects/<subject>.py` with a `build(style)` function that returns a `Subject` (see `scripts/medallion_lib.py`):
   - `parts`: polygons whose union is the silhouette. Any units, y points down, usually a side view. Helpers: `blob`, `curve`, `tube`, `catmull`.
   - `leads`: interior lead lines that split the subject into glass pieces. They are clipped to the silhouette, so let them run a little past the outline. A lead that stops short leaves pieces unsplit.
   - `role_of(point, pane)`: names each piece. The name maps to a texture through the style's `roles`, or to one of your own textures.
   - `textures`: optional custom painted detail, `name -> fn(pane_mm, ctx)` returning lines in mm. Use `ctx.T`, `ctx.Tp`, `ctx.k` to convert from design units. Examples: shell growth lines, feather rows that follow a wing.
   - `eyes`: solid dots. `details`: thin painted lines, such as a mouth.
   - `halo`: `(center, radius)` in design units, if the style calls for one.
   - `avoid`: centre lines of thin features (legs, antennae, stalks). Rays are turned so they don't run alongside these.
   - Size check: the build prints `scale_mm_per_unit` (usually 0.3-0.4). Thin parts must be at least ~0.9 mm wide at that scale.
4. **Build.**
   ```bash
   python scripts/build.py subjects/<subject>.py [--style config/style-<name>.json]
   ```
   This writes `out/<subject>.svg` and `out/<subject>-preview.png`. It prints a report: `ok`, gaps to the rim and hole, scale, and pane counts per role. It places and scales the subject itself and draws the whole frame (border, hole collar, rays, crosses).
5. **Look and iterate.** Open the preview PNG and judge it against the style's `direction` and against `examples/snail-preview.png`:
   - Does the silhouette read instantly?
   - Are the pieces large, with no slivers?
   - Do the leads follow the form?
   - Is the halo visible behind the head?
   - Do any rays run along a thin part?
   - Is any detail too dense to etch?
   
   Change the subject file and rebuild. Expect 2-4 rounds. Fix the art in the subject file. Only touch the library for real generator bugs, and if you do, rebuild `subjects/snail.py` to check nothing regressed.
6. **Validate.** The build already checks the limits and exits non-zero if they fail. For any SVG edited by hand, run:
   ```bash
   python scripts/validate.py out/<subject>.svg
   ```
   It must print `OK`.
7. **Deliver.** Hand over `out/<subject>.svg` and the preview. Tell the owner:
   - The canvas is the medallion size; centre it on the blank.
   - Run everything in line mode.
   - Report the gaps to the rim and hole from the build report.

## Rules for the output (the build enforces these)

- Strokes only, one colour, no fills, no text.
- Never draw the medallion's own edge or the hole outline in the laser file. The preview mock-up shows them only for reference.
- Nothing closer to the rim or the hole than `config/medallion.json` allows.

## Common requests

- **"Move the hole" or "the blank is different":** update `config/medallion.json`, but only with the owner's numbers. Rebuild and report the new gaps. If the frame no longer fits, the build says so. Then offer a thinner `ring_band_mm` in a style file.
- **"More/less holy", "thicker border", "fewer rays":** these are style settings (`frame`, `crosses`, `halo`, `leads_mm`). Change them in the style file, not in code.
- **"Different texture for X":** change `roles` (or add a texture) in the style file, or return a different role from the subject.
