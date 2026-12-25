# Experimental two-lamp response for GI-1

This opt-in path addresses indirect light that lingers when one of two lamps dims. It preserves a full RGB reference field in one GI-1 hash grid. A filtered screen-space estimate of each source's share lets the opaque composite apply new power ratios immediately. At reference powers, the two channel weights sum to one. The attribution is approximate, especially across edges, on colored reflectors and during disocclusion.

## Host contract

Use two stationary shadow-casting point lights in an opaque diffuse scene with no other emitters, environment lighting or emission. Keep positions, geometry, materials and spectra fixed. Each RGB component and both initial intensities must be positive. Assign the groups before synchronizing the scene. The host is responsible for these scene constraints. Only vary intensity after setup. The experiment exercised 0, 0.25 and 1 times reference strength.

Use the existing ThreeGI opaque composite and screen inputs, including velocity. The pair belongs to a single technique on a single device with a fixed drawing buffer whose dimensions are divisible by 16. Recreate the pair, technique and composite together on resize or device change. The technique frees the pair's GPU resources on disposal. Dispose the composite as usual.

```ts
import { createLightPair, RadianceCacheTechnique } from '@pmndrs/gi/radiance-cache';
import { ddgi } from '@pmndrs/gi/three';

// During setup, before platform.prepare()
lampA.userData.giLightGroup = 0;
lampB.userData.giLightGroup = 1;
const pair = createLightPair(device, width, height, lampA, lampB);
const technique = platform.addTechnique(new RadianceCacheTechnique({
    worldCache: 'gi1-hash-grid',
    useMultibounce: true,
    secondBounce: 'gi1-rays',
    cellShading: 'per-hit',
    ssgi: false,
    hashGridCacheNumBuckets: 12,
    hashGridCacheNumTilesPerBucket: 6,
}, pair));
platform.setOutput(technique);

// After the usual platform, ThreeGI and scene pass setup
const lit = ddgi(scenePass, threeGI, { occlusion: false, lightPair: pair });

// Each draw, after assigning authored intensities, before rendering lit
pair.sync(() => threeGI.update(camera, dt));
```

The callback must be synchronous. It temporarily presents the two positive reference powers to GI. Direct lighting sees the restored authored intensities. Avoid a second scene update before rendering. Do not enable feedback, a neural tail or alternative bounce or grid modes.

## Sampling and review limits

For a lamp at exactly zero intensity, each bounce retains half the selected shadow candidates in expectation with twice the weight. This controls visibility work while preserving an estimate for reactivation. It increases variance. A 16 × 16 pixel bin collects weighted flux by source. A narrower spatial filter uses longer motion-reprojected history when motion is below half a pixel. The filter operates on reference shares. The composite applies current lamp powers immediately. The composite uses the estimated share and each lamp's normalized spectrum to separate RGB channels. Sharp source boundaries, saturated colors, abrupt camera changes and newly revealed surfaces need further evaluation.

The measured 720p configuration adds 115,208 bytes of technique allocations, including the per-probe sums, bins and textures. The underlying technique uses roughly 1.28 GB in this configuration. The sampling strategy and host API are experimental. General scenes should keep the ordinary technique.

## Review protocol

The qualification used a private measurement harness on top of the package changes. The ordinary route is this build with the pair absent. The technique selects the ordinary or paired WGSL at setup. Separate tests compared the ordinary route to unchanged base packages at 1f05d5dc. The receiver classifier in the private fixture uses a pipeline override for the number of resolved entries, keeping the diagnostic source stable as work varies.

- Use explicit GI-1 per-hit, two-bounce rays at 1280 × 720, 262,144 grid tiles, no SSGI or feedback. Use the same scene, camera, light properties and motion in each route. Turn off sky and material emission. Use shadow-casting point lamps with unwindowed inverse-square attenuation, linear colors (1, 0.96, 0.88) and (0.74, 0.88, 1), and strengths 12 and 11.
- Warm for 132 draws. Measure 36 stationary draws and 272 changing draws without readbacks, from the start of the host update to queue completion. Translate by 0.6 m twice in 12 draws per step, then reverse. Hold lamp changes for 32 draws, covering either light alone, recovery, quarter strength and crossfades. Repeat the scene in the opposite page order in a new browser. Compare within each order.
- Score linear RGB means in 8 × 8 pixel blocks after subtracting the same draw's direct pass. On Two-room compare with independent diffuse two-bounce targets per source at all three positions. Use two seeds, 256 samples per block per seed. On Intel Sponza with curtains, use two additional full-color ordinary runs, each with a single lamp active throughout. Compare each source with its isolated control and the combined result with the sum at three positions after 96 stationary draws. Report immediate switch behavior and draw 32 separately. The Sponza controls share the renderer's biases.
- Require both orders to pass separately. Limit median regression to the larger of 5% and 0.30 ms, and changing p95 to the larger of 10% and 0.50 ms. Keep primary ray counts equal and both bounces active. Require no missing non-bypass support or bucket overflow. Cap decoded-source error at 20% normalized RMS. On Two-room require combined error within 18%, mean within 10% and switch improvement at draws 1 and 6. On Sponza require settled source means within 10% and combined error at most 3 percentage points above ordinary.

Run the host tests from the workspace root with `pnpm exec vitest run packages/cache/src packages/three/src` and check types with `pnpm exec tsc --noEmit`. The browser harness, raw maps and local assets are separate from this package change.

## Qualification results

Both orders passed the local image, timing and work checks on Apple M5 Pro at 720p. Arrows compare ordinary GI and the enabled pair. Timing is in milliseconds from host update through GPU completion. The error metric is normalized linear indirect RGB RMS over 8 × 8 pixel means.

| Scene and order | Stationary median | Changing median | Changing p95 | Motion median |
|---|---:|---:|---:|---:|
| Two-room, ordinary first | 5.00 → 5.10 | 5.30 → 5.10 | 5.80 → 5.30 | 5.30 → 5.10 |
| Two-room, ordinary last | 5.05 → 5.20 | 5.30 → 5.20 | 5.80 → 5.60 | 5.60 → 5.20 |
| Sponza, ordinary first | 17.20 → 17.30 | 17.00 → 17.00 | 17.60 → 17.50 | 17.50 → 17.35 |
| Sponza, ordinary last | 17.40 → 17.40 | 17.20 → 17.10 | 17.80 → 17.70 | 17.60 → 17.50 |

Two-room improved at 52 of 52 matched path-traced checkpoints. After switching off either lamp, first-draw error was 92.69–94.04% → 8.94–9.53%.

In Sponza, first-draw error was 65.82–67.35% → 3.47–4.06%. At draw 32 it was 3.37–3.76% → 3.44–4.04%. The original draft measured 5.20–6.57% at draw 32. Across four matched switch-offs the revised filter reduced this error by 36.2% on average. Each build used its own isolated single-lamp references. The original draft comparison uses earlier measurements on this Mac.

The two timed passes for scattering and filtering shares averaged 0.014–0.015 ms together during the changing sequence. This excludes deposits, history copy and compositing. The pair added 115,208 logical bytes at 720p.

Ordinary GI remained slightly more accurate in Sponza at draw 32. The advantage of the pair is its response immediately after a change. Other adapters, source leakage at material boundaries and disocclusions still need review.

### Disabled operation against the base

In the absence of the pair, all 26 generated sources and fragments matched the pinned base. The full browser inventories matched in both orders across 123 Sponza and 104 Two-room shader modules. Logical allocations and primary ray counts matched. The largest median increase was 0.10 ms. Peak indirect image difference was 2.047% of initial RMS.

Arrows here compare the pinned base to this build with the pair absent. Motion medians use only the 48 draws with camera movement.

| Scene and order | Stationary median | Changing median | Changing p95 | Motion median |
|---|---:|---:|---:|---:|
| Two-room, base first | 5.10 → 5.20 | 5.40 → 5.20 | 5.80 → 5.70 | 5.40 → 5.50 |
| Two-room, base last | 5.30 → 5.10 | 5.30 → 5.30 | 5.70 → 5.70 | 5.50 → 5.30 |
| Sponza, base first | 17.80 → 17.30 | 17.00 → 17.00 | 17.50 → 17.50 | 17.35 → 17.40 |
| Sponza, base last | 17.75 → 17.70 | 17.00 → 17.00 | 17.60 → 17.60 | 17.50 → 17.50 |
