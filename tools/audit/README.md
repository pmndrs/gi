# GI lab

[Open the rendering lab](http://127.0.0.1:5196/audit/lab.html) · [Sponza investigation and recording guide](CURTAINS.md) · [Directional motion](RECEIVERS.md) · [Phases and parallel tasks](PHASES.md)

The [launch flash study](LAUNCH.md) compares shadow transmission, the first shadow from a newly added sphere and moving sun shadows against CPU references.

The [independent lifetimes experiment](LIFETIMES.md) measures seven explicit emitters, probe sampling, and shadow flashes. Its [CPU control](DARK-CONTROL.md) checks the brightness that should survive a throw.

The [matched light study](RESPONSE.md) separates emitter decay from background drift. The [cooled runner](COOLED.md) checks early and late camera motion on the RTX.

The [probe transport study](TRANSPORT.md) follows indirect light from SHaRC through interpolation, corrects the decal reference and checks moving-light flashes.

The [same-frame resolve study](RESOLVE.md) compares two shaders on identical inputs and checks the remaining column flash and reflected light before denoising.

The [Sponza flicker and pacing study](FLICKER.md) traces a curtain flash to a nearby shadow sample, tests a sun shadow filter and compares indirect light by material.

The [stability study](STABILITY.md) traces a curtain flash through the raster and GI passes, measures selective updates, and checks long-term convergence.

The [secondary response study](DECAY.md) measures where light lingers and tests travel-limited updates on Sponza.

The [persistent world-cache study](BOUNCE.md) measures reflected light on Sponza’s curtains after a ball stops or leaves, including controls for reach, duration, update share and flicker.

The [visibility stability study](VISIBILITY.md) tests the curtain fixes against a forced retrace, a moving camera and a reduced indirect budget. The report includes full-resolution frame pacing and paired three-frame samples.

The [selective visibility benchmark](SELECTIVE.md) compares full and selective tracing, attributes brightness spikes to geometry and tests 8, 16 and 32 moving lights.

The [moving emitter experiment](MULTI.md) runs six continuously moving balls, a rotating torus and an icosahedron under one shadow budget. It includes a three-source direct lighting reference and a lit versus dark curtain replay.

The [sphere lighting experiment](SPHERES.md) measures a direct visibility ray toward the seventh ball, checks individual curtain folds and times the throw itself.

The [adaptive history experiment](ADAPTIVE.md) includes ray allocation, retained sample heatmaps and a two-bounce light response viewer. The adaptive options require the local Denoiser revision. Follow the linked startup instructions to run that configuration.

The inspector launches a fresh fixed-step run on load. Use the setup below first. Close other GPU-heavy tabs before timed tests. To record the seventh-ball controls with the benchmark lock, run `node tools/audit/curtains.mjs` from the GI root. The runner prints a new directory containing raw JSON, images, the window summary and two standalone comparisons. The audit pages are local development tools.

The [audit](../../GI-AUDIT.md) covers the results and the next experiments. The lab runs from source in a development checkout. It is outside the published example gallery. Use Node 22.22 or newer, pnpm and Chrome with WebGPU.

Use **Cache history → Directional + compact 1 m** and run the same event again. Compare original pixels, change maps and reversal maps in the side panel. Heatmaps show absolute changes in displayed luma levels on a shared scale. The plots normalize by local brightness. The stage selector changes the plots. Only the displayed crops have pixel recordings.

- [Classroom lamp](CLASSROOM.md) uses the same inspector with desk and wall patches. [Launch Classroom](http://127.0.0.1:5196/audit/lab.html?scene=classroom).
- [CPU lighting references](REFERENCES.md) check how much light should reach the receiver. [Native calibration](NATIVE.md) lists the missing controls for hardware comparisons.

## Start the scenes

From the GI root, install dependencies and prepare the local assets. The optional argument points at the folder produced by the [pathtracer Classroom export](https://github.com/pmndrs/pathtracer/tree/main/bench/hero). Without that argument the other scenes work. Asset copies stay ignored.

```sh
pnpm install --frozen-lockfile
node tools/audit/setup.mjs ../pathtracer/bench/assets/generated/hero-source
pnpm examples --host 127.0.0.1 --port 5196 --strictPort
```

- [Sponza with six balls](http://127.0.0.1:5196/audit/?method=motion&merged&map&film&h=1080) uses Intel New Sponza, Ultra-light with curtains from [@pmndrs/sponza 0.2.0](https://github.com/pmndrs/rendering/tree/main/sponza). See the [asset license](../../node_modules/@pmndrs/sponza/LICENSE.txt). Drag to orbit, right-click the floor to throw, or use the button. Reload to replay. This reuses X3's collider boxes, physics and manifest. Colors and initial velocities are fixed. The balls emit without point-light proxies or intentional pulsing.
- [Blender Classroom](http://127.0.0.1:5196/audit/?scene=classroom&method=motion&map&merged&h=1080) uses Christophe Seux's CC0 scene and the pathtracer camera. The white-hot amber sphere moves sideways. Toggle it to inspect trails. The GLB keeps its own lamps. The lab removes the Cycles daylight portal and adds a shadowed directional sun and uniform sky. This is a separate treatment of the same room as TypeGPU Kit.
- [Step response](http://127.0.0.1:5196/audit/?scene=room&method=motion) holds an emitter still and toggles only its emission. The center patch sees wall, never the source.

The panel loads a fresh rig. Switch methods, output height or static merging and press Load. `film` selects AgX at exposure 10 on Sponza for viewing dark arcades. Omit it for X3's ACES and exposure. `map` permits reuse of the sun shadow map. The result records whether ThreeGI actually accepted it. `rail` moves the camera on Sponza. `static` removes the dynamic objects there and in Classroom. No temporal upscaling is used on these three pages.

## Measure

Keep the server running. Close other GPU-heavy tabs, including interactive lab previews, and run from the GI root in another shell. The runner takes the repository GPU lock, launches fresh headless Chrome profiles serially and saves JSON and a preview (PNG or JPEG) for each query under `bench/results/incoming/audit`. Use a new `AUDIT_OUTPUT` folder for repetitions. Reusing the same folder and query replaces that result. Set `CHROME_PATH` to select another Chrome binary.

```sh
node tools/audit/run.mjs 'profile&method=cache' 'profile&method=cache&merged' 'method=split' 'method=stride' 'method=ddgi'
node tools/audit/run.mjs 'quality&settle&film&method=motion&map&merged&rail&frames=300' 'quality&settle&film&method=motion&map&merged&h=1080' 'quality&settle&film&method=motion&map&merged&scene=classroom&h=1080'
node tools/audit/run.mjs 'scene=room&method=cache&frames=15' 'scene=room&method=responsive&frames=15' 'scene=room&method=motion&frames=15'
node tools/audit/room-reference.mjs
node tools/audit/summary.mjs
```

`summary.mjs` takes an optional input directory. Methods are `direct`, `ddgi`, `cache` (standalone SHaRC), `responsive`, `grid` (GI-1.2 over DDGI), `budgeted`, `split`, `stride`, `low` and `motion`. For single-factor trials use `stride`, `keep`, `decay` on Split RC and `history`, `cap`, `clip`, `noJitter`, `fraction` and `bounce` on the standalone cache. Supply `fraction` when changing `bounce`. These experimental overrides are URL-only and clear on a panel reload.

- By default there are 60 warm frames and 120 measured intervals. Physics advances 1/60 s per measured frame so slow techniques see the same inputs. The interactive page follows wall time. The time series uses frame callbacks and includes presentation pacing. CPU time measures encoding and submission. GPU pass queries arrive late and can skip frames, so sample counts are reported. Summed GI passes exclude three.js and copies. Only the lab's `profile` switch adds the GI-1 denoiser. The hook targets denoiser 2.1.0 pass labels and checks that reprojection was timed.
- `quality` freezes motion after timing and reads linear irradiance every eighth pixel in both axes for 60 frames. Add `settle` to wait 120 fixed frames first. Without it, motion history contributes to the result. Relative delta is mean absolute per-pixel frame difference divided by mean light. Relative RMS uses each pixel's own temporal mean. Both can miss small moving defects. The final Split RC capacity sample is taken after the run.
- Room runs always measure 120 frames on, then 120 off after timing. Thresholds use 90% and 10% of the final 30 on-frames' mean, sustained for five frames. Missing crossings are null. The CPU check integrates an ideal sphere against a diffuse room. It includes the exact visible disk term at each wall and samples the remaining bounces. It approximates the triangulated emitter, shading model and discrete sampled patch.
- The summary skips the original 50-frame smoke runs and Shadow Tree dev trials without a `prod` or `bay` tag. Blank CSV fields mean unmeasured or inapplicable. Previews are browser captures, so a 1080p internal render can have a 720p preview. The JSON has the render size.

## Shadow Tree reproduction

The [patch](shadow-tree.patch) is for a disposable clone of [Shadow Tree at c46e1fd](https://github.com/DennisSmolek/shadow-tree/tree/c46e1fd11508ce9103dfc0166d54448bbde0c04b). It replaces normal interaction with a benchmark. Keep it out of the game release. Build from this GI checkout to give all arms the same revision.

```sh
pnpm build
gi_root="$PWD"
game="$(mktemp -d)"
git clone https://github.com/DennisSmolek/shadow-tree.git "$game"
cd "$game"
git checkout c46e1fd11508ce9103dfc0166d54448bbde0c04b
git apply "$gi_root/tools/audit/shadow-tree.patch"
mkdir -p .local
ln -s "$gi_root" .local/gi
pnpm install --frozen-lockfile --ignore-scripts
pnpm build
pnpm exec vite preview --host 127.0.0.1 --port 5199 --strictPort
```

From the GI root in another shell run the cases below. Without `bay` the scene stays at the entrance. The production build includes BVH workers. A development server can refuse worker files from a linked checkout.

```sh
node tools/audit/run.mjs 'shadow&method=ddgi&bay' 'shadow&method=cache&bay' 'shadow&method=cache&merged&bay' 'shadow&method=motion&merged&bay' 'shadow&gi=0&bay' 'shadow&method=cache&merged&performance&bay'
node tools/audit/run.mjs 'shadow&method=ddgi&display=1440&prod' 'shadow&method=cache&merged&display=1440&prod' 'shadow&method=motion&merged&display=1440&prod'
node tools/audit/run.mjs 'shadow&method=ddgi&display=1440&bay' 'shadow&method=cache&display=1440&bay' 'shadow&method=cache&merged&display=1440&bay' 'shadow&method=motion&merged&display=1440&bay'
node tools/audit/run.mjs 'shadow&method=cache&merged&display=1440&performance&bay' 'shadow&method=motion&merged&display=1440&performance&bay'
```

The game runs 100 warm frames and 180 measured intervals with a fixed 1/60 s step. The harness omits the UI and audio interaction, retains GTAO, upscaling and bloom, uses the existing DDGI path, and gives the two screen methods the extra MRT inputs they need. The screen methods use the game's velocity and upscaler. No separate jitter correction was validated. `performance` selects a lower internal resolution. `prod` is a run label. Inspect the saved mode, dimensions and image before comparing. The timing is for this integration, without claiming pixel parity or the same outcome as an earlier unpublished build.

## Experimental live presets

Use [the 1080p cache in Sponza](http://127.0.0.1:5196/audit/?method=realtime&h=1080&merged&map&film), [Classroom](http://127.0.0.1:5196/audit/?method=realtime&scene=classroom&h=1080&merged&map) or [the moving emitter](http://127.0.0.1:5196/audit/?scene=room&method=realtime&h=1080&swing). Select **Split RC · real time** and load to compare. The original modes remain available. Both new modes render full-size irradiance with no fallback volume, lightmaps or temporal upscaler.

```ts
import { RADIANCE_CACHE_REALTIME, RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';
import { SPLIT_RC_REALTIME, SplitRcTechnique } from '@pmndrs/gi/radiance-cascades';

const technique = useCache
    ? new RadianceCacheTechnique(RADIANCE_CACHE_REALTIME)
    : new SplitRcTechnique(SPLIT_RC_REALTIME);
gi.addTechnique(technique);
gi.setOutput(technique);
```

Keep the usual ThreeGI screen inputs. Use the [cache settings guide](../../docs/api/radiance-cache.md) for static geometry and material changes. Both methods rely on correct change reports. The flags `merged` and `map` enable host optimizations independently of the solver settings.

Split RC uses `maxRayLanes` to choose the smallest stride that fits the lane limit. Explicit `rayStride` sets the finest permitted spacing. When resizing back down, the next finer stride needs 5% spare capacity. The 140,000 lane preset selects stride 3 at 720p and 4 at 1080p. Its second bounce can double the ray count. The 16,384-probe base pool uses adaptive levels as it fills. Pass representative `await technique.readStats()` results to `splitRcProbeBudget(samples, ceiling)` to plan the next allocation. Set `maxProbes` before preparation. Avoid a readback every frame. The helper leaves 25% headroom and rounds up to a power of two subject to the ceiling. The preset keeps up to four rays for continuously moving emitters and blends projected irradiance in surviving slots. New probes and abrupt light switches skip the blend.

### Reproduce the checks

```sh
node tools/audit/replay.mjs --baseline
```

This starts fresh Chrome profiles using the running Vite server, prints the result directory, saves a CSV and exits unsuccessfully on a missing case or a missed target. Omit `--baseline` for just the candidate runs. To check a folder again use `node tools/audit/regression.mjs <folder>`. Run on a quiet 60 Hz machine. The thresholds in [regression.mjs](regression.mjs) are initial targets for the M5 Pro. The timing checks apply to the 300-frame scenes. Short room runs measure lighting response separately.

- `quality&settle&moving` adds a second 60-frame readback sequence after the hold. Physics and the scripted lamp resume at the next simulation step. Balls that have settled may stay still. The instrument compares linear irradiance, so tone mapping has no effect on the scores.
- A reversal is the smaller of two opposite consecutive luminance changes at one sampled pixel. Average within 8 × 8 sample blocks and report the 99th percentile across blocks and frames, divided by overall mean light. This detects short flashes. Motion can also produce reversals and long trails can escape this measurement.
- `scene=room&swing` drives an 80-frame horizontal cosine sweep. The emitter remains outside the center receiver patch. After one cycle, measure phase and amplitude of the first harmonic across two cycles. A positive delay in frames means the receiver lags the emitter. This is one speed and distance, with fixed simulation steps independent of GPU readback time.
- For ablations use `rays`, `radius`, `retain`, `share`, `cells`, `samples`, `unfiltered` and `cosine` for the cache, or `lanes` and `motionKeep` for Split RC. `radius` defaults the retained weight to zero. `profile` includes GI-1 denoising in cache timestamps. The controls are described by [main.ts](../../examples/audit/main.ts).
