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

For a lamp at exactly zero intensity, each bounce retains half the selected shadow candidates in expectation with twice the weight. This controls visibility work while preserving an estimate for reactivation. It increases variance. A 16 × 16 pixel bin collects weighted flux by source. The filter uses a spatial neighborhood and motion-reprojected history. The composite uses the estimated share and each lamp's normalized spectrum to separate RGB channels. Sharp source boundaries, saturated colors, abrupt camera changes and newly revealed surfaces need further evaluation.

The measured 720p configuration adds 115,208 bytes of technique allocations, including the per-probe sums, bins and textures. The underlying technique uses roughly 1.28 GB in this configuration. The sampling strategy and host API are experimental. General scenes should keep the ordinary technique.

## Review protocol

The qualification used a private measurement harness on top of the package changes. The ordinary route is this build with the pair absent. Its shaders include the new conditional code. A direct regression test against untouched main remains open.

- Use explicit GI-1 per-hit, two-bounce rays at 1280 × 720, 262,144 grid tiles, no SSGI or feedback. Use the same scene, camera, light properties and motion in each route. Turn off sky and material emission. Use shadow-casting point lamps with unwindowed inverse-square attenuation, linear colors (1, 0.96, 0.88) and (0.74, 0.88, 1), and strengths 12 and 11.
- Warm for 132 draws. Measure 36 stationary draws and 272 changing draws without readbacks, from the start of the host update to queue completion. Translate by 0.6 m twice in 12 draws per step, then reverse. Hold lamp changes for 32 draws, covering either light alone, recovery, quarter strength and crossfades. Repeat the scene in the opposite page order in a new browser. Compare within each order.
- Score linear RGB means in 8 × 8 pixel blocks after subtracting the same draw's direct pass. On Two-room compare with independent diffuse two-bounce targets per source at all three positions. Use two seeds, 256 samples per block per seed. On Intel Sponza with curtains, use two additional full-color ordinary runs, each with a single lamp active throughout. Compare each source with its isolated control and the combined result with the sum at three positions after 96 stationary draws. Report immediate switch behavior and draw 32 separately. The Sponza controls share the renderer's biases.
- Require both orders to pass separately. Limit median regression to the larger of 5% and 0.30 ms, and changing p95 to the larger of 10% and 0.50 ms. Keep primary ray counts equal and both bounces active. Require no missing non-bypass support or bucket overflow. Cap decoded-source error at 20% normalized RMS. On Two-room require combined error within 18%, mean within 10% and switch improvement at draws 1 and 6. On Sponza require settled source means within 10% and combined error at most 3 percentage points above ordinary.

Run the host tests from the workspace root with `pnpm exec vitest run packages/cache/src packages/three/src` and check types with `pnpm exec tsc --noEmit`. The browser harness, raw maps and local assets are separate from this package change.

## Qualification results

On Apple Metal 3, both page orders met the image, speed and work limits. Values in milliseconds compare ordinary GI with the opt-in pair. Motion includes only the 48 draws where the camera moved.

| Scene and order | Stationary median | Changing median | Changing p95 | Motion median |
|---|---:|---:|---:|---:|
| Two-room, ordinary first | 5.35 → 5.20 | 5.40 → 5.30 | 6.00 → 5.70 | 5.50 → 5.40 |
| Two-room, shared first | 5.20 → 5.50 | 5.40 → 5.30 | 5.80 → 5.80 | 5.50 → 5.30 |
| Sponza, ordinary first | 17.70 → 17.35 | 17.80 → 17.20 | 20.10 → 17.90 | 18.40 → 17.70 |
| Sponza, ordinary last | 17.40 → 17.40 | 17.20 → 17.10 | 17.80 → 17.70 | 17.50 → 17.50 |

Two-room improved at all 52 checkpoints. The first draw after either switch-off went from 92.7–93.9% normalized indirect RGB RMS error to 9.7–10.0%. The stationary reverse result reached the allowed 0.30 ms increase.

Sponza first-draw error went from 65.7–67.4% to 5.3–6.3%. At draw 32 with only one lamp on, ordinary GI had lower error in both orders, 3.3–3.7% versus 5.2–6.6%. At the settled two-lamp checkpoints each decoded source stayed within 11.75% RMS of its isolated control. Across six single-lamp checkpoints per order, the shared route used about 4.3% fewer shadow queries. Both routes retained the same probe counts. No missing non-bypass support or bucket overflow was observed.

The strongest result is the response to a change. A general frame-time gain is uncertain. Review steady single-lamp accuracy, behavior on other GPU architectures and cost on the ordinary path before broadening the scope.
