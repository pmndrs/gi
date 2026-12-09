# References and compare (T0.7)

Ground truth on demand, and one way to compare images.

```
node tools/reference/cycles/run.ts       --scene cornell-box --camera 1 --samples 4096 [--denoise]     # 1920 x 1080, OptiX
node tools/reference/pathtracer/run.ts   --scene cornell-box --camera 1 --samples 8192 --width 512 --height 512
node tools/compare/index.ts bench/references/cornell-box/front/cycles-full.exr bench/references/cornell-box/front/pathtracer-full.exr
node tools/reference/cycles/run.ts --calibrate      # known-answer checks of the unit conversions
```

Output goes to `bench/references/<scene>/<camera name>/` (gitignored):

| file | what |
| --- | --- |
| `cycles-full.exr`, `cycles-indirect.exr` | Blender Cycles, 32-bit linear float, no denoising |
| `cycles-direct.exr`, `cycles-lights-direct.exr`, `cycles-gi.exr` | the GI composite and its parts: what DDGI is compared with (see "The GI composite") |
| `cycles-albedo.exr` | Cycles' Diffuse Colour pass, the albedo the diffuse passes were multiplied by (renders since 2026-12-02; see "Split RC accuracy against Cycles") |
| `cycles-untextured-*` | the same from an untextured render (see "Untextured references") |
| `cycles-textured-*` | the same with the glTF's own materials as M4's GI sees them (see "Textured references") |
| `pathtracer-full.exr`, `pathtracer-indirect.exr` | three-gpu-pathtracer (WebGPU), same |
| `cycles-full-denoised.exr` | with `--denoise`: a denoised copy of the full image, for viewing only (see "HD references") |
| `*.json` | every setting, sample count, adapter and time, and the stored shot (see "Stored camera") |
| `compare-*.png` | heatmaps from `tools/compare` |

`bench/references/render-log.csv` gets one row per render (sample count, size, seconds).

Cameras are the manifest bookmarks: `--camera 1` is the first, or give the name. Both renderers build the camera from the manifest position, target and vertical fov, with the same aspect and size. `--from-shot <cycles.json>` renders an earlier reference's stored camera and size instead.

## HD references (T1.13, 2026-11-05)

Dennis: "640 x 360 is an insane size to judge ANYTHING against." Since T1.13 every reference is:

- **1920 × 1080** by default. 16:9 was chosen over the viewer's window shape because the window changes; the viewer instead letterboxes to the reference's stored aspect. It is also two-room's and Sponza's earlier 640 × 360 shape, so their means stay comparable (the `ddgi-leak` page's constants, for one). Cornell's earlier references were 512 × 512; at 16:9 the frame shows more of the black surroundings, which changes the image mean but not the bias (sum against sum on the same view).
- **Anti-aliased:** Cycles' Blackman-Harris pixel filter, 1.5 px wide (its default). It was a 1 px box before. Cycles importance-samples the filter, so an image's mean doesn't change; edges are softer by about half a pixel. What it means for comparisons: DDGI's test view shoots one ray through each pixel centre (no anti-aliasing), so per-pixel numbers and per-pixel FLIP now include an edge-softness difference along every silhouette. The 8 × 8 block numbers, which the tolerances use, barely move (an edge's light stays in its block), and the bias doesn't move at all. `--pixel-filter box --filter-width 1` renders the old way.
- **On the GPU:** `--device gpu` (OptiX on the RTX 3060 Laptop) is now the default; `--device cpu` still works. OptiX and CPU references agree to about 0.1% (DECISIONS, the sky-aware composite review). The json records the device by name.
- **Clean:** the sample counts in "Sizes, samples and times" below, with the 8 × 8-block noise measured from two seeds.
- **`--denoise`** (Dennis is fine with denoising tools) also writes `cycles-full-denoised.exr`: the full image through OpenImageDenoise (Blender's compositor Denoise node, HDR, with albedo and normal guides). It is for the viewer's wipe only. The raw EXRs are written unchanged and are what every accuracy number is measured on. `run.ts` measures the denoised copy against the raw image and stores the result (`denoiseCheck`: bias and 8 × 8 block error) in the json and in `shot.render.denoised.check`. The viewer shows the denoised copy when there is one, and says so. The GI-only view (`cycles-gi.exr`) is never denoised: it is the raw composite, and the viewer states its sample count and measured noise next to it ("Noise of each reference").

**Long renders in parts.** One bench-lock hold should be one short shot (under about 15 minutes), so other lanes can time between renders. A longer reference is rendered as parts with different seeds (`--seed k --name-suffix=-partk`, same samples each) and averaged with `node tools/reference/cycles/combine.ts --dir <folder> --prefix cycles-untextured --parts=-part0,-part1,...`. The mean of independent renders is the same estimator as one render with all their samples; `combine.ts` refuses parts whose shot, samples, filter or device differ, or that share a seed. The combined json lists the parts (`combinedFrom`) and the seeds. A denoised viewing copy isn't combined; render that whole.

## Stored camera (`shot`)

Every render writes, in its json (`cycles.json`, `cycles-untextured.json`, ...), a `shot` with everything needed to see exactly that view again (format `ddgi-reference-shot/1`):

| field | what |
| --- | --- |
| `camera` | `bookmark` name and number; `position`, `target`, `up` (+Y) in manifest space (three.js axes, metres); `fovYDeg` (vertical); `aspect`, `width`, `height`; `near` 0.01 and `far` 2000 (m) |
| `display` | `exposureEv` (default the manifest's `exposureEv`) and `toneMapping` (default `aces`): what the viewer shows it with. The EXRs are linear and never tone-mapped |
| `scene` | the manifest id, path and sha256 of its file; the sky file's sha256; the GI material table's sha256 (untextured renders) |
| `render` | `git` (commit; `uncommittedChanges` is true only when files that affect a render had uncommitted edits: `uncommittedScope` = tools/reference, scenes, tools/sky, listed in `uncommittedFiles`; the GI material table is gitignored and hashed instead), Blender version, `device` (e.g. `OPTIX: NVIDIA GeForce RTX 3060 Laptop GPU`), samples, seed, pixel filter, render seconds, `denoised` (null, or the viewing copy's file, denoiser and its check), and `noise` (see "Noise of each reference") |

Beside the shot, every render's json has `sources` (each loaded part's file with its path, size and sha256, and for a `.gltf` the sha256 of every buffer and image it points at; a procedural scene's part is its exported GLB) and `outputSha256` (the sha256 of every EXR the render wrote, added by `run.ts`), and `mode`: `textured`, `untextured` or `diffuse-textured`.

Who reads it:

- **The viewer's Compare** (`apps/viewer/src/scene/reference-files.ts`, `viewer-app.ts`): moves the camera to the stored position, target and field of view, letterboxes the picture to the stored aspect, and (on pressing Compare) sets the stored exposure and tone mapping, so the wipe lines up pixel for pixel. The panel says when the scene's manifest has changed since the render (a warning: re-render), and when the render is from another commit than the viewer runs. The viewer keeps its own near and far planes: they only clip, and 0.01 to 2000 m would cost depth precision.
- **The DDGI test images:** `tools/gpu/pages/ddgi-test-view/render.ts` and `ddgi-sponza-accuracy/run.ts` render DDGI from the stored camera at the stored size (`tools/reference/shot.ts`), and warn if the manifest has changed since.
- **Blender:** `run.ts --scene <id> --from-shot <json> --samples N` renders the same view again.

## What "full" and "indirect-only" mean

- **full**: everything the camera sees: emission, direct light, all bounces.
- **indirect-only**: light that reached the visible surface after at least one earlier bounce. Emission seen directly, and light that gets to the visible surface straight from a source, are "direct".
  - Cycles: the Diffuse Indirect pass times Diffuse Colour. Materials are purely diffuse, so full = emission + environment + direct + indirect.
  - Path tracer: full minus a direct image. The library counts the camera hit as bounce 1 and samples point, directional and spot lights explicitly at every hit, but finds emissive surfaces only by following a scattered ray. So a single bounce limit means different things for the two kinds of source. The direct image is therefore two runs added together (light is additive): lights only (emission switched off, `maxBounces` 1) and emission only (lights switched off, `maxBounces` 2). The same random numbers are used in every run, which keeps the difference quiet.
  - Checked against known answers and against each other: furnace room (albedo 0.5, emission 0.25) gives full 0.5, indirect 0.125 in both renderers; two-room (a point light) agrees on indirect to 0.1 percent; Cornell (emissive quad) agrees to 0.3 percent. Using the emission setting (2 bounces) on a point-light scene drops the indirect by 36 percent, which is how the split was found.

## The GI composite: what DDGI is compared with

`cycles-gi.exr` = `cycles-indirect.exr` + `cycles-direct.exr` − `cycles-lights-direct.exr`. Every Cycles render writes it (`render.py` renders the parts, `run.ts` adds them up), and every DDGI accuracy number is taken against it, for Cornell, two-room and Sponza alike (`node tools/gpu/pages/ddgi-sponza-accuracy/run.ts --table`).

**Why.** DDGI's field holds every light a probe ray brings back: bounces, and also the sky and emitters seen straight. Only the manifest's analytic lights (sun, point, spot) are drawn by the renderer, outside the field. Cycles' indirect pass leaves out the sky and emitters seen straight from the surface (it counts them as direct), so on Sponza's open courtyard it holds about half of what DDGI's field holds. So the reference is everything diffuse except the analytic lights' direct light. The decision and its history are in DECISIONS ("What 'indirect light' means against Cycles in a scene with a sky", set 2026-11-05 at T1.9).

**The parts** (both × Diffuse Colour, so they are radiance like the indirect pass):

| file | what |
| --- | --- |
| `cycles-direct.exr` | Diffuse Direct from the normal render: the lights, the sky and emitters, reaching the visible surface without a bounce |
| `cycles-lights-direct.exr` | Diffuse Direct from a second render with only the manifest lights on and no bounces, same seed and samples (so pixel jitter matches and edges cancel) |

**The lights-only render really is lights-only.** `switch_off_emitters` (render.py) replaces the world with a black one (no nodes, colour 0), whatever it held. In every material and shader node group it unlinks and zeroes every emitting input: Principled surface emission, the Emission shader (on a surface or in a volume), a Background shader used in a material, and Principled Volume emission and blackbody. Then `find_emitters` must find nothing left, or the run stops with the list. A shader node of a kind it doesn't know that has an emission input also stops it. Light objects in the glTF files are deleted on import, so the only light objects are the manifest's.

**Checks, on every render.** Before the normal render, `render.py` records what else emits (`otherEmitters` in `cycles.json`) and what the lights-only image must therefore be (`giComposite.lightsOnlyExpected`). `run.ts` checks it (`gi-composite.ts`). If the check fails, it stops with exit code 1 and writes no `cycles-gi.exr`.

- `equals-direct`: the manifest lights are the only source (no sky, no emitter: point-light Cornell, two-room). The lights-only direct image must equal the normal direct image: bias within ±0.5% and 8 × 8 block error at most 2%. This catches a lights-only render that lost or changed the lights' own light. In these scenes the composite equals the indirect pass.
- `black`: the scene has no manifest lights (emissive Cornell). The lights-only image must be 0 (at most 0.01% of the direct light). This catches an emitter the switch-off missed.
- not checked: both kinds of source (Sponza). There is no known image to compare with; the calibration case below covers the switch-off.

`node tools/reference/cycles/run.ts --calibrate` has a known-answer case, "lights only": a white floor under a point light, with a coloured world and four emitting quads around it (an Emission shader, one inside a node group, a Background shader as a material, Principled emission). `find_emitters` must list 5 sources, and the lights-only image must show the point light's E / π alone: 3.97888 against 3.97887. With everything on, the floor reads 5.895, so a missed source would show. (The switch-off before 2026-11-05 zeroed only Principled emission and the world's Background node; it would have left three of the four quads on.)

Cheap end-to-end runs of the check (seconds each; they take the bench lock and add rows to `render-log.csv`):

```
node tools/reference/cycles/run.ts --scene cornell-box-point --samples 64 --width 128 --height 128 --out-dir <scratch folder>   # equals-direct
node tools/reference/cycles/run.ts --scene cornell-box --samples 64 --width 128 --height 128 --out-dir <scratch folder>         # black
node tools/reference/cycles/run.ts --calibrate                                                                                  # the switch-off, known answers
npx vitest run tools/reference/cycles                                                                                           # the image check itself
```

Measured 2026-11-05 (CPU, 2048 samples, seed 0, the references' sizes): on point-light Cornell (512 × 512) and two-room `lit-room` (640 × 360) the lights-only direct image equals the normal direct image exactly (bias 0.000%, block error 0.000%: same seed, same first-hit samples), so `cycles-gi.exr` equals `cycles-indirect.exr` there, and the re-rendered `cycles-full`/`cycles-indirect` are pixel-identical to the earlier ones. The lights-only render costs 116 s (Cornell) and 110 s (two-room) on top of 211 s and 340 s.

## Untextured references (`--materials-json`)

```
node tools/reference/cycles/run.ts --scene sponza --camera 1 --width 640 --height 360 --samples 8192 --device gpu \
     --materials-json bench/references/sponza/colonnade-from-the-floor/gi-materials.json
```

renders the scene with the materials DDGI actually sees, and names the files `cycles-untextured-*` (`full`, `indirect`, `direct`, `lights-direct`, `gi`, and `cycles-untextured.json`).

**What it replaces.** In M1 the platform's GI sees one constant colour per material: the three adapter folds each texture's average into the colour, and the core samples no textures until M4 (DECISIONS 2026-11-05, T1.7). A textured Cycles render would judge that simplification together with DDGI. The GI material table (`gi-materials.json`, written by `tools/gpu/pages/ddgi-sponza-accuracy/run.ts` from `SceneSync.sentMaterial`) lists, per model part and glTF material name, the albedo and emission the adapter sent to the platform. `apply_gi_material_table` puts them on every Principled BSDF, replacing the textured inputs:

| input | set to | why |
| --- | --- | --- |
| Base Color | the table's albedo; texture, vertex colour and factor nodes cut off | the GI albedo is one constant per material |
| Emission Color, Strength | emission / its peak, strength = the peak | strength is radiance (units.py) |
| Alpha | 1 | the M1 tracer treats every surface as opaque (alpha cutouts and see-through materials arrive with M4). So `glass` is an opaque surface on both sides, as in DDGI: consistent, not physical |
| Normal | cut off (normal maps removed) | the platform shades with interpolated vertex normals |

Metallic, Roughness, Transmission, Specular and the other lobes are forced to the diffuse values as for every reference (`make_materials_diffuse_only`; "Diffuse only, checked" below). `require_untextured` then refuses to render if any input in the table above is still linked.

**Matching.** Materials are matched by model part and glTF name (Blender's `.001` suffixes for repeated names are stripped). A material used in the scene with no row, or a row with no material, stops the run. Only the model parts the table lists (`parts`) are imported, so a table made from the base package renders the base package.

**Left-out faces.** The three adapter leaves a mesh out of GI when all its materials let light through (alpha-blended glTF materials such as Sponza's `dirt_decal`, `blocksLight: false`), because the M1 tracer can't honour that per triangle. The table counts those meshes per material (`leftOutMeshes`), and `remove_left_out_faces` deletes the faces of every such material (Sponza: `dirt_decal`, 8,140 faces; recorded as `leftOutOfGiFaces` in the json). three makes one mesh per glTF primitive, with one material each, so a material's faces are exactly those meshes; a material with only some of its meshes left out stops the run.

**The table hash.** `cycles-untextured.json` records the table's path and sha256 (`giMaterials`). `ddgi-sponza-accuracy/run.ts` hashes the table it has just written and says whether the reference was rendered from it, or warns that the reference must be rendered again (a changed adapter can send different colours).

## Textured references (`--textured`, M4)

```
node tools/reference/cycles/run.ts --scene uv-board --camera 1 --samples 1024 --textured --denoise
node tools/reference/cycles/run.ts --scene sponza --from-shot bench/references/sponza/upper-gallery/cycles.json --samples 1024 --textured
```

renders the glTF's own materials the way M4's GI reads them (docs/internal/design/m4-materials.md), and names the files `cycles-textured-*` (`full`, `indirect`, `direct`, `lights-direct`, `gi`, and `cycles-textured.json`). The log's tool column says `cycles-textured`. `blender_scene.apply_textured_material_model` runs on every Principled BSDF before the diffuse-only reset:

| glTF | in the render | why |
| --- | --- | --- |
| base colour texture and factor | kept, as the importer wires them | GI samples the albedo texture at each hit |
| `alphaMode` MASK | kept: the importer's `1 - (alpha < cutoff)` nodes, a hard cutout | cutouts are holes for rays |
| `alphaMode` BLEND | kept: Cycles lets a ray through with chance 1 - alpha | stochastic transparency (DECISIONS 2026-11-09, M4 answers) |
| emission (factor, texture, `KHR_materials_emissive_strength`) | kept | emission at hits |
| metallic (factor and texture) | folded into the base colour as base × (1 − metallic), then Metallic 0 | three's and glTF's diffuse colour of a metal; the platform's hits read the same |
| `KHR_materials_transmission` > 0 | Alpha 0: rays pass straight through | GI takes glass as `blocksLight: false` (no shadow, no bounce, no tint) |
| normal map | kept | as in the other textured references |

**Known differences from GI:** the references keep normal maps and vertex colours, which the platform's GI doesn't read (its hits shade with interpolated vertex normals, and vertex colours are later; DECISIONS 2026-11-09, M4 answers), so surfaces that rely on either differ a little at hits.

The json's `texturedMaterials` counts and names the materials each rule touched. Without `--textured` or `--materials-json` a render keeps the textures but takes metals at their full base colour and glass as an opaque surface: the references made before M4 (`cycles-*`), kept for regression.

Procedural scenes are read from `assets/generated/<scene>.glb` (`pnpm scenes:export`); a scene with both procedural and model parts (`courtyard-tree`) gets a file of its procedural parts, loaded beside the models.

## Settings, and why

Both sides, matched on purpose:

| | Cycles | Path tracer |
| --- | --- | --- |
| Materials | diffuse only (Principled: metallic 0, specular 0, roughness 1; texture links into those inputs removed, then checked) | `MeshPhysicalMaterial`, roughness 1, metalness 0, `specularIntensity` 0 |
| Kept from the source material | base colour and its texture, alpha, emission, normal map | the same (`map`, `alphaMap`, `alphaTest`, `transparent`, `opacity`, `emissive*`, `normalMap`, vertex colours, `side`) |
| Bounces | 32 | 33 (the library counts the camera hit as the first) |
| Clamping | off (Blender's default indirect clamp of 10 is a bias) | off (the library's default indirect clamp is 10) |
| Denoising | off | off (see "Denoiser") |
| Pixel filter | Blackman-Harris, 1.5 px (box, 1 px before T1.13; see "HD references") | jitter inside the pixel |
| Environment | none = black; procedural = the shared sky file `scenes/sky/<scene>.exr` | none = black; other types unsupported |
| Direct light range | not applied | three's range window is applied (see below) |

**Diffuse only, checked.** Blender's glTF importer links Metallic and Roughness to the metallicRoughness texture (24 of the 28 New Sponza materials), and a linked input ignores the value set on it. So `make_materials_diffuse_only` unlinks every input in `NEUTRAL_PRINCIPLED_INPUTS` (Metallic, Roughness, Diffuse Roughness, Subsurface, Specular IOR Level and Tint, Anisotropic, Transmission, Coat, Sheen, Thin Film) and then sets it. `render.py` then refuses to render, listing each culprit, if any Principled BSDF still has one of those inputs linked or not neutral, or if a glossy-type shader node is present. On Sponza it removes 76 texture links. Sponza references rendered before 2026-11-04 16:00 had metal texels with no diffuse and a glossy sun highlight; the re-render is 2.3 percent brighter overall and 17.9 percent brighter in indirect light (mean 0.0341 to 0.0349, indirect 0.00420 to 0.00495), because glossy bounces are switched off, so those metal texels absorbed bounce light instead of passing it on. Cornell and two-room have no texture links and are unaffected.

Cycles also: adaptive sampling off; light sampling threshold 0 (the default 1 percent threshold drops dim lights); Standard view transform, exposure 0, gamma 1; glossy, transmission and volume bounces 0; Blender 4.5 pinned; runs with `--factory-startup` so no user add-on can change a render (and Blender exits quickly: a user add-on made it hang for minutes at exit).

## Unit conversions (manifest, three.js physical units, to Cycles)

All in `tools/reference/cycles/units.py`, each with its reason. Pinned by measurement in Blender 4.5.0 and checked by `--calibrate` (point, sun, spot, furnace; all within 0.05 percent; it also checks the shared sky's orientation and its light on a floor):

| manifest | Cycles | note |
| --- | --- | --- |
| directional lux E | sun strength = E | strength is irradiance in W/m2 at normal incidence |
| point/spot candela I | light power P = 4 pi I watts | Blender's point light has I = P / (4 pi); a spot has the same I on its axis (the cone cuts, it does not focus) |
| spot cones | `spot_size` = 2 x outer; `spot_blend` = (cos inner - cos outer) / (1 - cos outer) | makes Cycles' spot falloff the same smoothstep as three's |
| emissive radiance L | emission strength = L (colour L/peak) | no pi: an emission shader's strength is radiance. The glTF importer already does this |
| environment colour x intensity | Background colour x strength | radiance |
| positions, directions | (x, y, z) to (x, -z, y) | a proper rotation, the same one the glTF importer applies to the meshes |
| model transform Euler XYZ | R = Rx Ry Rz | three's XYZ order is the reverse of Blender's |

**Range window.** three.js and the path tracer fade a point light to zero at `range` (`(1 - (d/range)^4)^2`). Cycles has no such window and the reference is the plain inverse-square answer. On two-room (range 14) that makes three about 12 percent dimmer than Cycles at 7 m from the lamp and 3 percent at 5 m. This is a difference to remember when comparing DDGI with a Cycles reference; Cornell and Sponza are unaffected (emissive geometry, directional light).

**Procedural sky:** the shared sky file `scenes/sky/<scene>.exr` (T1.1, `tools/sky/README.md`) as an Environment Texture, the same file the viewer and the platform read: no sun disc (the directional light is the sun), black below the horizon, brightness calibrated. Until 2026-11-04 it was Cycles' Nishita sky, which was brighter: references with a procedural sky rendered before then (Sponza) must be rendered again. The before and after means are in PROGRESS (T1.1).

## Compare

`node tools/compare/index.ts reference.exr test.exr` (first image is the reference). `--help` has the definitions. It prints:

- **FLIP**, HDR mode, mean (0 identical). Tone mapper ACES, exposure range chosen by FLIP from the reference and printed, 67 pixels per degree. FLIP comes from the `flip-evaluator` Python package: there is no JavaScript port, and re-implementing a published metric is the bigger risk. The rest of the tool is Node (EXR reading and writing, PNG, metrics), so it also runs without Python with `--no-flip`. It runs `python -E`, from a temporary folder holding only the images, rather than `python -I`: `-I` hides the per-user site-packages where `flip-evaluator` lives here.
- **mean relative error** = sum |test - ref| / sum ref. 10 percent too bright everywhere gives 0.100. **bias** = sum (test - ref) / sum ref (signed). **RMS** and relative RMS.
- three PNGs: `-heatmap.png` (per-pixel relative luminance error, magma, saturating at 50 percent), `-flip.png` (FLIP's own map) and `-side-by-side.png` (reference, test, FLIP).
- **NaN and infinite pixels**: a pixel that is NaN or infinite in either image is left out of both images, before block averaging, and the true count is printed (reference, test, either). A block averages its finite pixels only, and a block with none is left out. FLIP cannot skip a pixel, so it gets those pixels as 0 in both images, and the output says how many. `--clamp` leaves infinities alone (it does not turn +Inf into the limit).
- **p95 error**: the 95th percentile of the per-pixel relative luminance error, `|T - R| / (R + 5% of the mean R)`. With `--downsample 8` each pixel is an 8 x 8 block, so it is the 95th-percentile block error: the worst few percent of the picture, which the averages hide.
- A second line with every value limited to 1 first (`--also-clamp x` changes it), so a bright lamp (17 in Cornell) does not dominate the sums. `--clamp x` applies a limit to the main numbers instead. Clamping happens before block averaging.
- `--downsample 8` averages 8 x 8 blocks of both images first. A path-traced image is noisy; this takes most of the noise out so lighting differences show. FLIP gets the block-averaged images with its pixels per degree divided by 8 (67 becomes 8.4): each pixel now spans 8 times the viewing angle, so FLIP judges the same view. `--ppd` always describes the full-size image, so a value you give is divided too (`--ppd 40 --downsample 8` gives FLIP 5). A FLIP number is only comparable with another taken at the same downsample.

## Radiance cache accuracy (RC4.4)

```
node tools/reference/bench-lock.ts run --no-cool-wait --what "rc accuracy" -- pnpm test:gpu --filter radiance-cache-accuracy --gpu nvidia --out <dir> --json <file>
```

The `radiance-cache-accuracy` GPU page (`tools/gpu/pages/radiance-cache-accuracy/`) renders the radiance cache through the three adapter at every Cycles reference's stored camera and size, and compares it with the references in the page itself (no Node side, no files written; the numbers are in the report's data and log, the screenshot is a contact sheet per view). It is the radiance-cache counterpart of `m4-textured-accuracy`, built to be reused (phase 5 and later techniques): `references.ts` finds and reads the references in the browser, `accuracy.ts` holds the numbers (unit-tested), `gpu.ts` the frame accumulator and the world-cache lookup.

- **Views:** every bookmark of a scene whose folder holds a GI composite with a stored shot; the textured render (`cycles-textured-*`) where there is one, else the plain one (the viewer's `findReference`). Scenes: `cornell-box-point`, `cornell-box`, `two-room`, `sponza`, `bistro-interior`, `bistro-exterior`; a scene without references is listed as skipped.
- **Images compared**, all with the numbers of "Compare" above (bias over every pixel, then 8 x 8 blocks: mean relative error and p95 block error):
  - the **GI term** (`giAlbedo x E / pi`, what the composite adds) against `<prefix>-gi.exr`, with E averaged over 60 frames after 90 (the bias, the per-frame noise mostly averaged out) and from the last frame alone (what one frame shows);
  - the **composite** (three's picture without GI plus the GI term) against `<prefix>-full.exr`, as information: it also carries three's shadow maps and sky dome;
  - the **world cache alone**: the cache looked up at each pixel's visible surface (with the view ray as the arriving direction) against what the cache holds in Cycles' terms, `<prefix>-lights-direct.exr` (its hits get no sky and no emitter light, registers D33 and D21) plus `<prefix>-indirect.exr` when multibounce is on, over the pixels where it has a cell (the coverage is reported).
- **Settings:** `default`, `history off` (screen-probe history dropped before every frame), `multibounce off`, `cells 16 px` (world-cache cells half as wide). Each starts from an emptied cache. Their differences say what each part contributes; the reference decides which is right.
- **Subsets:** `VITE_RC_ACCURACY_SCENES=two-room,sponza`, `VITE_RC_ACCURACY_WORLD_CACHE=sharc` (P6.1: the SHaRC world cache for the whole run; the world-cache lookup now gets a normal from the depth's neighbours, which the hash grid ignores), `VITE_RC_ACCURACY_CONFIGS=default,history off`, `VITE_RC_ACCURACY_WARM_FRAMES`, `VITE_RC_ACCURACY_MEASURE_FRAMES`.
- **Fails only** on a device error, a NaN or infinite value, a reference that agrees better upside down (a row-order mistake), or no view at all.
- **References** come from `bench/references/<scene>/<bookmark>/` (gitignored). In a worktree, a junction to the checkout that holds them works (`mklink /J bench\references <that checkout>\bench\references`).

## Split RC accuracy against Cycles (#139)

```
node tools/reference/bench-lock.ts run --no-cool-wait --what "split rc accuracy" -- node tools/gpu/run.ts --filter viewer-split-rc-accuracy --json <file>
```

The `viewer-split-rc-accuracy` page (in the viewer's own code, 1280 × 720) compares Split RC, DDGI and the radiance cache (the viewer's `rc`, with its stacked DDGI) with two answers at the same sample points: its own path tracer on the platform, on every view, and the Cycles reference where the view has one. The page's comment and `cycles.ts` say how; in short:

- **Which reference:** `bench/references/<scene>/<bookmark>/`, found with the radiance-cache page's `references.ts` (textured render first). Its stored camera must be the bookmark's and its picture the page's shape (16:9); any size works, since the page reads the reference pixel under each sample's centre.
- **Quantity:** Cycles' GI composite (`<prefix>-gi.exr`, radiance) against each technique's E times Cycles' albedo (`<prefix>-albedo.exr`) over π, so both sides carry the same albedo and only E differs. A reference without an albedo file falls back to GI's albedo, which also counts the albedo difference (`albedoFrom: 'gi'` in the data).
- **Lights:** in a scene with a Cycles reference among the picked views the page unranges point and spot lights before any technique starts, as Cycles lights them (the radiance-cache and M4 pages do the same). The page's path tracer then sees the same lights, so its difference from Cycles is the platform's own view of the scene.
- **Noise:** where the reference was combined from seed parts, the first two parts at the samples give its block noise (`cycles.parts`, about half of that block error).

**The Mac's references** (2026-12-02): there were none on the Mac. They were rendered here at the page's size with the commands below, on the CPU (Blender 4.5.0 at `~/Applications/Blender-4.5.0.app`; `render.py` has no Metal device, and the GPU path is OptiX or CUDA only), each part one CPU-lock hold, then combined:

```
node tools/reference/bench-lock.ts run --lock cpu --what "cycles <scene>/<bookmark> part<k>" -- node tools/reference/cycles/run.ts \
     --scene <scene> --camera <bookmark> --width 1280 --height 720 --samples <n> --seed <k> --name-suffix=-part<k> --device cpu --threads 14 --textured
node tools/reference/cycles/combine.ts --dir bench/references/<scene>/<bookmark> --prefix cycles-textured --parts=-part0,-part1
node tools/reference/cycles/noise.ts --dir bench/references/<scene>/<bookmark> --prefix cycles-textured
```

The sample counts and times per view are in PROGRESS (2026-12-02, #139) and `bench/references/render-log.csv`. The page reads one pixel a sample and judges blocks of 8 × 8 samples, so a few hundred samples a pixel give well under the page's own path tracer's block noise.

## Agreement tolerance: Cycles vs path tracer

Proposed tolerance for "the two references agree" (both near converged: Cycles at least 2048 samples, path tracer at least 8192):

| image | bias (signed, overall) | mean relative error after 8 x 8 block averaging |
| --- | --- | --- |
| full | within 0.5 percent | at most 1 percent |
| indirect-only | within 1 percent | at most 3 percent |

Measured (`node tools/compare/index.ts cycles-X.exr pathtracer-X.exr [--downsample 8]`; the path tracer's light range ignored on two-room with `--ignore-light-range`, because Cycles has no range window). Mean relative error is sum|T-R| / sum R; "clamped" limits values to 1 first; p95 is the 95th-percentile relative error per pixel or block.

Per pixel (noise dominated):

| scene (bookmark 1) | image | bias | mean rel. error | clamped | p95 | FLIP (HDR, 67 ppd) |
| --- | --- | --- | --- | --- | --- | --- |
| Cornell "front" | full | -0.002% | 2.93% | 5.67% | 18.2% | 0.074 |
| Cornell | indirect | -0.014% | 11.3% | 11.3% | 29.8% | 0.101 |
| two-room "lit-room" | full | +0.11% | 1.94% | | | |
| two-room | indirect | +0.12% | 2.72% | | | |

After 8 x 8 block averaging (what the tolerance is on):

| scene | image | bias | mean rel. error | clamped | p95 block error | FLIP (HDR, 8.4 ppd) |
| --- | --- | --- | --- | --- | --- | --- |
| Cornell "front" | full | -0.002% | 0.37% | 0.71% | 2.30% (clamped 2.63%) | 0.041 |
| Cornell | indirect | -0.014% | 1.43% | 1.43% | 3.79% | 0.056 |
| two-room "lit-room" | full | +0.11% | 0.30% | | | |
| two-room | indirect | +0.12% | 0.39% | | | |

Clamping raises the Cornell full error from 0.37% to 0.71% because the lamp (about 17 against a mean of 0.12) adds a large, well matched amount to the sum that the ratio is divided by. It still meets the tolerance. Indirect has no values above 1, so clamping changes nothing.

The per-pixel numbers are Monte Carlo noise, not disagreement: Cycles against another Cycles seed (2048 samples each) already differs by 0.81% per pixel on Cornell and 2.4% on two-room, and the path tracer, which has no light sampling for emissive meshes, is noisier still. That is why the tolerance is on the bias and on block-averaged error, which noise barely touches. A per-pixel number is only meaningful against a reference that is much less noisy than the image under test.

Noise of one image, as relative RMS (half the difference between two seeds, over the mean, divided by the square root of 2): Cornell 2048 samples 1.1%; two-room 2048 samples 2.3%; Sponza 1024 samples 12.7% full and 38% indirect, so the 4096-sample reference has about 6.3% and 19%.

## Sizes, samples and times (this laptop, Blender on the CPU, path tracer on the RTX 3060 Laptop)

| reference | size | samples | seconds |
| --- | --- | --- | --- |
| Cycles Cornell "front" | 512 x 512 | 2048 | 336 (second seed 328) |
| Cycles two-room "lit-room" | 640 x 360 | 2048 | 442 (second seed 807, other renders running) |
| Cycles Sponza "colonnade-from-the-floor" | 640 x 360 | 4096 | 997 (diffuse-only fix, raised sun; the first render took 1658 with other renders running) |
| path tracer Cornell | 512 x 512 | 8192 | 139 full + 86 direct |
| path tracer two-room | 640 x 360 | 8192 | 236 full + 52 direct |

All in `bench/references/render-log.csv`.

The rows above are the pre-T1.13 references (now `cycles*-lowres.*`). The HD set (T1.13, 1920 × 1080, Blackman-Harris 1.5 px):

| reference | samples | device | seconds |
| --- | --- | --- | --- |
| point-light Cornell `front` | 8192 (+ a second seed) | OptiX | 983 |
| two-room `lit-room` | 4096 | OptiX | 1351 |
| untextured Sponza `colonnade-from-the-floor` | 4 × 2048, combined | OptiX | 445 + 470 + 379 + 381 |
| emissive Cornell `front` | 2 × 1024, combined | CPU, 12 threads | 1319 + 1303 |
| point-light Cornell `inside-from-red-wall` (T2.16) | 3 × 4096, combined | OptiX | 27.1 minutes in all |
| point-light Cornell `diagonal-to-the-red-wall` (T2.16) | 3 × 3584, combined | OptiX | 23.7 minutes |
| two-room `dark-room-leak-view` (T2.16) | 8 × 2048, combined | OptiX | 47.7 minutes |
| two-room `through-the-doorway` (T2.16) | 2 × 1024, combined | OptiX | 7.3 minutes |
| textured Sponza `colonnade-from-the-floor` (T2.16) | 9 × 1024, combined | OptiX | 41.3 minutes |
| textured Sponza `upper-gallery` (T2.16) | 9 × 1024, combined | OptiX | 48.4 minutes |
| the other bookmarks (emissive Cornell 2 and 3, open ground) | 1024, denoised copies | CPU, 12 threads | 756 to 2831 |

## Noise of each reference

`node tools/reference/cycles/noise.ts --dir <folder> [--other-dir <second render> | --other-suffix=-seed1]` measures a reference's own noise and stores it in its json (`noise`, and `shot.render.noise`, which the viewer shows next to the picture). The number is the mean relative error the raw image would show against the converged one, per pixel and over 8 × 8 blocks, derived from the difference to an independent render (another seed; for references combined from parts, two of the parts). The formula is in `noise.ts`. Single renders were measured against a short second seed (seed 7, 128 samples on the CPU; Sponza 64), kept in a scratch folder.

The GI-only view (`cycles-gi.exr`) is the raw composite, never denoised; the full view shows the denoised copy where there is one, so its on-screen noise is lower than the raw number below.

| reference (HD, T1.13) | samples | GI per pixel | GI 8 × 8 | full per pixel | full 8 × 8 |
| --- | --- | --- | --- | --- | --- |
| point-light Cornell `front` | 8192 | 3.00% | 0.37% | 1.35% | 0.17% |
| point-light Cornell `inside-from-red-wall` | 12288 | 2.46% | 0.30% | 1.63% | 0.20% |
| point-light Cornell `diagonal-to-the-red-wall` | 10752 | 2.24% | 0.27% | 1.34% | 0.16% |
| emissive Cornell `front` | 2048 | 1.21% | 0.16% | 0.57% | 0.07% |
| emissive Cornell `inside-from-red-wall` | 1024 | 1.54% | 0.20% | 1.54% | 0.20% |
| emissive Cornell `diagonal-to-the-red-wall` | 1024 | 1.27% | 0.17% | 1.27% | 0.17% |
| two-room `lit-room` | 4096 | 1.83% | 0.22% | 1.29% | 0.16% |
| two-room `dark-room-leak-view` | 16384 | 3.10% | 0.39% | 2.77% | 0.35% |
| two-room `through-the-doorway` | 2048 | 2.34% | 0.29% | 1.68% | 0.21% |
| untextured Sponza `colonnade-from-the-floor` (accuracy) | 8192 | 1.72% | 0.21% | 0.17% | 0.02% |
| textured Sponza `colonnade-from-the-floor` | 9216 | 3.05% | 0.40% | 0.31% | 0.04% |
| textured Sponza `upper-gallery` | 9216 | 3.22% | 0.42% | 0.51% | 0.07% |
| open ground `ground-from-above` | 1024 | 0.07% | 0.00% | 0.07% | 0.00% |
| open ground `towards-the-sun-glow` | 1024 | 0.13% | 0.01% | 0.04% | 0.00% |

T2.16 (2026-11-08) re-rendered the six noisiest viewing references in parts on the RTX (OptiX), so every reference's GI is now at most 3.2% per pixel; the dark room and both textured Sponza views stopped near 45 GPU minutes each, just above 3%. Their old renders and the old denoised copies are kept in an `old-t2.16/` folder beside each, so the viewer now shows the raw image for these six. Over 8 × 8 blocks, which the accuracy tolerances use, every reference is under 0.5%.

**Sponza's sun.** At the manifest's first sun angle (53 degrees) a ray test from 187 floor points found only 3 unshadowed, so the reference was lit mostly by the sky (mean pixel 0.018). The sun was raised in the manifest; the floor band is now lit and the mean is 0.0349.

## Denoiser

`@pmndrs/denoiser` is not on npm (the npm name `denoiser` is a different, old package). It is built from source in a gitignored folder, once (about 5 minutes, needs network for the clone and the yarn install):

```
git clone --depth 1 https://github.com/pmndrs/denoiser.git node_modules/.cache/pmndrs-denoiser
cd node_modules/.cache/pmndrs-denoiser
corepack yarn workspaces focus denoiser
corepack yarn build:lib
```

(Tested at commit 4a5a7bf, 2026-10-28.) Then `node tools/reference/pathtracer/run.ts ... --denoise` also writes `pathtracer-full-denoised.exr`. It runs the library's WGSL runtime with the OIDN `rt_hdr_small` network (colour only, no albedo or normal guides) on the page's own GPU device, and loads the weights from the clone, not a CDN. Nothing is vendored into this repo.

The raw `pathtracer-full.exr` stays undenoised, so it can still be used as ground truth. The denoised file is for looking at, and for cheap low-sample references. It does bias: on Cornell at 256 samples the denoised image sits 0.5 percent bright.

Only a single pass at the end is wired up, not the progressive (every N samples) mode.

## Sample counts, GPU and CPU

- GPU renders (Cycles on OptiX, the path tracer) hold the shared GPU bench lock (`$TEMP/ddgi-gpu-bench.lock`, see "Bench lock" below) for the whole render, one shot per hold. A tool waits while someone else holds the lock and releases it when it finishes, fails, or is stopped with Ctrl-C or SIGTERM (the release is on the tools/gpu cleanup list, which also kills Blender). Chrome is closed after the lock is released, since closing can take minutes on a busy machine.
- Cycles uses the GPU (OptiX) by default since T1.13. Since the same day (lead, after GPU renders kept the card at 88 C and blocked the timing lanes, which must start below 70 C) the long references render on the CPU instead: `--device cpu --threads 12`. A CPU render takes only the CPU-heavy lock (`ddgi-cpu-heavy.lock`, see "Bench lock"), not the GPU lock, and leaves 4 of the 16 threads free so GPU benchmarks can still submit; a benchmark that times CPU-side work takes both locks, so it never overlaps a CPU render. The json records the device and threads.
- Noise: render a second seed (`--seed 1 --name-suffix=-seed1`, note the `=`) and compare the two; half the relative RMS is the noise of one image.

## Bench lock

Two locks, both folders in `$TEMP`, with the same protocol and code (`tools/reference/bench-lock.ts`, for Node code as `withBenchLock` and as a command line for everyone else):

- **GPU lock** `ddgi-gpu-bench.lock` (the default): GPU timing, native harness runs, GPU renders (Cycles on OptiX, the path tracer). One at a time.
- **CPU lock** `ddgi-cpu-heavy.lock` (`--lock cpu`, or `withBenchLock(work, { lock: 'cpu' })`): CPU renders (Cycles on the CPU, long CPU path tracers). They take only this one, not the GPU lock.
- **Benchmarks that time CPU-side work take both** with `run --cpu-timed` (GPU lock first, then CPU): the three adapter's CPU cost pages, B0's worker build times, scene-copy timings.

So a GPU-timed run may overlap a CPU render; a CPU-timed one may not.

**GPU timing waits for the GPU to cool.** After taking its lock and before starting the command, `run` waits until nvidia-smi reads the GPU below 70 C (pass/fail timing starts there, DECISIONS 2026-11-05), checking every 5 s. It prints the temperature at the start and when it is cool. `--cool-below <C>` changes the limit. After 15 minutes (`--cool-wait-max-minutes`) it runs anyway with a warning. Without nvidia-smi there is no wait. `--no-cool-wait` skips it for jobs that time nothing on the GPU (correctness checks, renders), and `--lock cpu` never waits. The clock summary records the start temperature (`start`).

**The timing verdict** (the clock rule, DECISIONS 2026-11-05). While the command runs, `run` samples nvidia-smi every 200 ms. At the end it prints one line:
- **VALID:** the run started below 70 C and fewer than 5% of its loaded samples (70% GPU use or more) show thermal throttling.
- **INVALID:** a hot start, or 5% or more thermal samples; the line says which.
- **NO VERDICT:** fewer than 5 loaded samples.

There is no MHz bar; the clock median is printed for information. The to-csv scripts write the same verdict as `note/timing_valid,1|0` (and `note/timing_no_verdict,1`), with `note/thermal_share` and `note/start_temp_c`.

```
node tools/reference/bench-lock.ts status                               # who holds each lock; exit 0 free, 3 held, 4 held but stale (GPU lock, or --lock cpu)
node tools/reference/bench-lock.ts run --what "trace bench" -- pnpm test:gpu --filter trace-bench
node tools/reference/bench-lock.ts run --no-cool-wait --what "ddgi checks" -- pnpm test:gpu --filter ddgi-
node tools/reference/bench-lock.ts run --lock cpu --what "cpu render" -- <command>
node tools/reference/bench-lock.ts run --cpu-timed --what "adapter cpu cost" -- <command>
node tools/reference/bench-lock.ts acquire --pid $PID --what "native cache build"   # PowerShell: $PID is the script itself
node tools/reference/bench-lock.ts release --pid $PID
```

`run` is the easy one for agents: it holds the lock exactly as long as the command runs, and releases it on failure and Ctrl-C too. `acquire` needs `--pid`, the long-lived process that holds the lock (the command itself exits at once, so its own pid would look dead straight away). `--timeout-minutes n` gives up after n minutes (exit code 5).

**Commands that take the lock themselves can run under `run`.** `run` starts its command with the environment variable `DDGI_BENCH_LOCK_HELD=<pid of the lock owner>`. `withBenchLock` (Cycles, path tracer) and the `tools/native` scripts check it: if that pid owns the lock right now (owner file, this host, process running), they work under the parent's hold and neither take nor release the lock. Without this they would wait forever for a lock their own parent holds. A variable that does not match the current owner is ignored and the lock is taken normally, so a leftover value never skips the lock. `status --json` reports the match as `heldByParent` (the pid, or `null`) for the chosen lock, and for both under `locks`. With `--cpu-timed` under a parent that already held the GPU lock, the variable lists two pids (`1234,5678`).

The protocol, for anything that cannot call the tool (the same for either lock; to hold both, take the GPU lock first):

1. **Take:** `mkdir` the folder. It fails if the folder exists; that is the atomic step.
2. **Claim:** straight away write `owner.json` inside it (to a temporary name, then rename): `pid`, `processStart` (the OS start time of that pid, so a reused pid is recognised; on Windows `(Get-Process -Id <pid>).StartTime.ToUniversalTime().ToString('o')`), `host`, `startedAt` (ISO), `what` (a short label) and `command`.
3. **Wait:** while it exists, poll (every second: some holders release and re-take it between runs) and say once a minute who holds it.
4. **Stale:** take it over only if the owner is provably gone: its pid is not running, or the pid now has a different start time. Never remove a lock whose owner is alive, however long it has been held. A folder with no `owner.json` counts as abandoned only after 3 hours. Every current user writes an owner file (`tools/native` goes through this CLI too), so an ownerless folder only comes from an old bare `mkdir`; the limit can come down to a few minutes (`--ownerless-stale-minutes`) once nobody uses that. A takeover renames the stale folder aside first and checks it is the one judged stale, so two waiters cannot both take it.
5. **Release:** remove the folder, but only if `owner.json` is yours. `release` refuses (exit code 2) otherwise.
