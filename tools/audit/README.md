# GI lab

The [audit](../../GI-AUDIT.md) covers the results and the next experiments. The lab runs from source in a development checkout. It is outside the published example gallery. Use Node 22.22 or newer, pnpm and Chrome with WebGPU.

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
