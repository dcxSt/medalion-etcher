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
   - `scenery`: optional backdrop, such as a landscape or light coming in from the side. It is `fn(ctx, frame)` returning a list of `{"poly", "role", "leads"}` regions in **mm on the medallion**, worked out after the subject is placed (use `ctx.Tp` to find the subject's head and so on).
     - Regions paint in order, later ones on top. They are clipped to the free field and outlined with leads, and their panes take `role`.
     - The sunburst rays only fill sky that no region covers.
     - See `subjects/penguin-holy.py`: light shafts, sea, iceberg, ice floe.
   - `sky_rays`: how many sunburst rays come from the hole (`None` = the style's value, `0` = none, for when `scenery` brings its own light).
   - Size check: the build prints `scale_mm_per_unit` (usually 0.3-0.4). Thin parts must be at least ~0.9 mm wide at that scale.
4. **Build.**
   ```bash
   python scripts/build.py subjects/<subject>.py [--style config/style-<name>.json]
   ```
   This writes `out/<subject>.svg` and `out/<subject>-preview.png`. It prints a report: `ok`, gaps to the rim and hole, scale, and pane counts per role. It places and scales the subject itself and draws the whole frame (border, hole collar, rays, crosses).
5. **Look and iterate.** Open the preview PNG and judge it against the style's `direction`, the **Aesthetic standards** below, and the finished designs in `examples/` (see `examples/README.md`):
   - Does the silhouette read instantly?
   - Are the pieces large, with no slivers?
   - Do the leads follow the form?
   - Is the halo visible behind the head?
   - Do any rays run along a thin part?
   - Is any detail too dense to etch?

   Then **audit and zoom in**:
   ```bash
   python3 scripts/audit.py subjects/<subject>.py --zoom <scratch dir>
   ```
   - It lists **slivers** (glass panes too thin or small to etch well, frame pieces excluded) and **dangling leads** (lead ends that stop in mid-pane), with their positions in mm. It also writes a 4000 px render and four crops of the picture.
   - Fix every flag, or justify it in your report. A spiral that ends in its own centre is a legitimate dangling end; a stub poking past a boundary is not.
   - Look at every crop and go through the zoom checklist below. The full preview hides most jank.

   Change the subject file and rebuild. Expect 5-15 rounds for a scene. Fix the art in the subject file. Only touch the library for real generator bugs, and if you do, rebuild `subjects/snail.py` to check nothing regressed.
6. **Validate. Every etching file, every time.** The build checks the limits and exits non-zero if they fail. Then run:
   ```bash
   python scripts/validate.py out/<subject>.svg
   ```
   It must print `OK`. Never hand over or commit an SVG that fails.
   - Each SVG built by `build.py` is **stamped with the blank spec** it was built for (hole position and size, diameter, clearances). `validate.py` rejects any SVG whose stamp is missing or doesn't match the current `config/medallion.json`. A file made before the hole or blank config changed can't slip through. Rebuild it.
7. **Add it to the gallery.** Copy `out/<subject>.svg` and `out/<subject>-preview.png` into `examples/`. Add the coin (and its legend, if it has one) to `examples/gallery.json`, then run `python3 scripts/gallery.py`, which regenerates `examples/README.md`. Don't edit that README by hand.
8. **Deliver.** Hand over `out/<subject>.svg` and the preview. Tell the owner:
   - The canvas is the medallion size; centre it on the blank.
   - Run everything in line mode.
   - Report the gaps to the rim and hole from the build report.

## Aesthetic standards (no jank)

Passing the build only means it is safe to etch. It does not mean it looks good. Do not deliver until every point here holds. These come from real mistakes made in this repo.

**Silhouette**
- Draw the main body as **one continuous outline**, a `catmull` blob through 15-25 points running crown → face → chest → belly → back. Never build an animal from primitives glued together, like a circle head on a tube body: that looks like a toy.
- Give the animal its real proportions and its characteristic shape: pear-shaped penguin, spiral snail shell, and so on. A straight-sided body looks stiff.
- Limbs, flippers, wings and fins are **tapered blades** (wide at the root, soft point at the tip). Constant-width `tube`s with round caps read as human arms or sausages. Use `tube` only for things that really are uniform, like eye stalks or antennae.
- Beaks, snouts and horns attach along a **wide base** and taper. A cone stuck on top of a round head reads as a party hat. Keep them at least ~1 mm wide over most of their length so glass shows inside the lead.
- Pose tells the story. Choose a gesture (head lifted, flippers raised in prayer, stalks lifted to heaven) and make the whole outline commit to it.

**Leads**
- Every lead must **end on another lead or on the outline**. A lead that stops in the middle of a pane is a dangling end, and it looks broken.
- A lead that splits a marking (belly vs back) must not poke past the boundary into the next region. Start and end it exactly on the boundary lead.
- Interior leads are **curves that follow the form**, like arcs around a round belly or lines along a back. Never use straight parallel stripes.
- Markings sit where the real animal has them, as one clean shape each (for example the emperor penguin's gold band from behind the eye down to the chest). Check that a marking can't be misread as a mouth, an eye or a hole.

**Secondary symbols (dove, crown, arrows, palm...)**
- The subject is the hero. Extra symbols go in the **two shoulders beside the hole collar**, the only free space. Anything under the collar steals height and shrinks the subject a lot.
- A symbol needs ~6 mm to read. Pick the version of it that **reads at tiny size**:
  - A dove in profile with its wings raised reads. A front-on dove with spread wings looks like a moth.
  - A crown with three pearl points reads. A martyr's palm frond looks like a leaf.
- Keep symbols ~0.5 mm or more clear of the subject's outline so the two silhouettes don't merge.
- Check placement numerically. The builder centres the bounding box of everything, so a symbol sticking out on one side shoves the subject sideways and off the bottom ring. Aim for a scale at least ~95% of the subject alone, with the subject still resting on the ring. Sweep a few positions if needed.

**Scenery and light (when the owner wants a scene)**
- Fill the field. A big plain sky around a small subject looks empty. Landscape below a level horizon, plus light in the sky, gives the medallion body.
- Keep the horizon and ground **level**: a straight horizon, a floe or shore with a gently uneven top edge. A mound or curved ground under the subject reads as a bowl or a boat.
- Light from the side is a **fan of long shafts** from a source well outside the rim (they look nearly parallel), alternating streaked light panes with hatched sky panes. Put the subject's face in the middle shaft. Don't use a few narrow beams that converge on a point: they read as sticks poking the subject.
- Hard materials get hard edges. Ice, rock and crystal are **faceted** (straight segments), lit on one side and hatched on the shadow side, split by ridge leads that run to the base. Smooth curves make ice look like cloth or a slab.
- Whimsy belongs in the shape (twin peaks, an arch worn through at the waterline), not in extra bits. A round hole floating in a shape reads as a porthole or a moon. Open it onto an edge instead.

**Groups and crowds**
- Draw the saint bigger than the crowd (hierarchical scale, as in medieval windows). It reads as intended and keeps the hero big.
- Overlap figures so that the one in front hides only a **plain** part of the one behind. If onlookers face inward, their bright fronts are on the inner side, so the **outer** ones stand nearest (lower, a bit bigger). The other way round, the bright fronts get hidden and the crowd turns into dark lumps with slivers.
- Small figures need simple markings. Start each marking lead on the outline (for example right under the beak) and use plain bright glass for the light areas: fine textures turn to mush at 4-5 mm.
- Repeated small things (fish, birds, stars) need clear gaps between them, or they read as a chain or garland.
- Let the group follow the round frame: figures further out stand higher, so the group doesn't hit the ring's sides and float.

**Zoom checklist (at ~4000 px)**
- Head: eye placed on the head (not floating), beak/snout joined cleanly, no odd lens-shaped pieces.
- Ends: limb tips, feet and tails are smooth with no wobbly outlines or spikes.
- Leads: no dangling ends, no stubs, no slivers thinner than about two lead widths.
- Textures: no texture crammed into a tiny pane, and no lone texture fragment in an otherwise empty pane.
- Misreadings: name anything the design could be mistaken for (hat, moth, tulip, leaf, mouth). If something comes to mind, fix it.

## Generator gotchas (learned the hard way)

- **Placement:** the builder scales the subject's union as large as it fits, searching offsets on a 0.15 mm grid, and centres its bounding box horizontally. Anything sticking out on one side shoves the hero sideways. A thin ground band whose ends are cut by the ring does not pin the scale on its own.
- **Ground that meets the ring:** to make ground or water meet the ring exactly, draw it as `scenery` (it fills to the ring) and let the subject touch the frame at only a few points. A subject part laid along the ring leaves a hairline gap or a heavy black crescent.
- **Pinned layouts:** several designs draw everything in mm and pin the placement at about 1:1, so a recorded placement (`K0`, `OFF0`) or the sky wedges can be tuned to it. If you change the outline, re-check the build's printed placement and the audit.
- **Outlines:** every subject part gets the 0.45 mm outline lead. Parts thinner than about 0.9 mm fill solid; that's fine for claws, ossicones and tails, but it means tiny glass pieces can't be subject parts. Paint very small light things (manna, stars) as texture instead.
- **Collar clearance:** subject parts must stay 0.625 mm from the collar. Anything that "touches" the collar (a keystone, a needle) leaves a strip of glass; bridging it with an all-lead scenery strip gives a heavy bar, so prefer designs that don't need to touch it.
- **Halo:** the frame's halo shows only where nothing of the subject is in front of it, and it paints over scenery. For a halo in front of a dark mouth or behind a crowded head, paint your own halo inside the subject.
- **Sky rays:** the built-in sunburst alternates two textures in equal wedges, and its `avoid` optimiser can't always keep rays off small features. For control, set `sky_rays=0` and draw the sky as scenery wedges from `frame["hole_c"]` at chosen angles; drop wedge edges that would leave slivers.
- **GEOS errors:** "non-noded intersection", "side location conflict" or "Ring edge missing" come from curved scenery or touching shapes. Snap to a grid **and then drop the grid again**: `shapely.set_precision(shapely.set_precision(g.buffer(0), 0.002), 0)`. A geometry that keeps the fixed 0.002 grid passes it on to the builder's lead buffering, and a long outline can then come out as a solid black blob (the audit's LEAD BLOB check catches it). Also avoid exact tangencies (nudge a halo off a nose).
- **Role names collide with the style:** a role your `role_of` returns is looked up in the style's `roles` map *before* your own textures. So naming a role `face`, `skin`, `gold`, `dark` etc. silently gives it the style's texture and your custom texture never runs. Give custom roles unique names (`sloth_face`, `st_coat`, `bareskin`).
- **What fills solid:** the outline lead covers only ~0.225 mm inward from each edge, so a subject part fills solid only if it is **at most ~0.45 mm** wide. A part between ~0.45 and ~0.9 mm keeps a hairline channel of glass inside its outline, which can also silently join neighbouring panes. Make deliberate solid strokes (claws, legs, antlers, stems) ≤ 0.45 mm, or fill them with nested closed leads.
- **Lead widths:** subject leads all have one width. For a thicker solid stroke (a strap, a thread), draw two leads side by side about 0.25 mm apart so they merge.

## Rules for the output (the build enforces these)

- Strokes only, one colour, no fills, no text.
- Never draw the medallion's own edge or the hole outline in the laser file. The preview mock-up shows them only for reference.
- Nothing closer to the rim or the hole than `config/medallion.json` allows.

## Common requests

- **"Move the hole" or "the blank is different":** update `config/medallion.json`, but only with the owner's numbers. Repeat them back first. If they come from a photo, measure against the etched rings, whose true radii are known (not the blurry coin edge), and say how sure you are.
  - Then **rebuild every subject**, copy each into `examples/`, and run `python scripts/validate.py examples/*.svg`. Every file must pass, since old ones are now stale.
  - Report the new gaps. If the frame no longer fits, the build says so. Then offer a thinner `ring_band_mm` in a style file.
- **"More/less holy", "thicker border", "fewer rays":** these are style settings (`frame`, `crosses`, `halo`, `leads_mm`). Change them in the style file, not in code.
- **"Different texture for X":** change `roles` (or add a texture) in the style file, or return a different role from the subject.
