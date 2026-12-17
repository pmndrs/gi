# Direct lighting from one moving sphere

December 17, 2026 · Apple M5 Pro · Chrome WebGPU on Metal · 1920 × 1080

[Measured scores](sphere-score-m5.json) · [GPU timing](sphere-timing-m5.csv) · [Reference and material limits](THROW-BOUNCES.md) · [Earlier guided cache](ADAPTIVE.md)

The first segment from a receiver to a small light matters. On the guided cache, the right curtain received about 27% of the estimated light during frames 5–10. Giving that sphere a separate visibility sample and adding its light after GI-1 raised this to 81% in the same replay. The left curtain reached 96%. Keep this **opt-in** while testing shadow edges, camera motion and multiple lights.

## Reproduce

Use the [asset setup](README.md) and a sibling Denoiser checkout with commit `060c19b`. Launch the server from the GI root.

```sh
GI_DENOISER_SOURCE=../Denoiser pnpm examples --host 127.0.0.1 --port 5197 --strictPort
```

- [Sponza](http://127.0.0.1:5197/audit/?method=realtime&h=1080&merged&map&local=1&directional&adaptive&guide&rays=110000&sphere=6) starts with six ordinary balls. Throw one to test the new path. Only the seventh uses it. Reload to repeat.
- [Replay the event](http://127.0.0.1:5197/audit/lab.html?directional&adaptive&guide&diagnostics&rays=110000&sphere=6) and select **Sphere direct** for the isolated light. Clear **Trace the event sphere directly** and repeat to compare. A dark throw keeps geometry and visibility changes in the test.
- [Classroom](http://127.0.0.1:5197/audit/?scene=classroom&method=realtime&h=1080&merged&map&local=1&directional&adaptive&guide&rays=110000&sphere=6) selects the moving lamp.

Close the previews before timing. Use a second terminal in the GI root.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
node tools/audit/check-direct-score.mjs
node tools/audit/spheres.mjs
```

The batch produces paired captures, a portable `sphere.html` comparison, `light-response.html`, `summary.csv` and `sphere-score.json`. Recompute with `AUDIT_OUTPUT=path/to/batch node tools/audit/spheres.mjs --score`. The archived scores use the 192-point replay, with timings from a separate run. Baseline and candidate both use the 110k cap, local 1 m geometry margin, directional motion and adaptive GI-1.

## What changed

[Design decision D21](../../docs/internal/design/radiance-cache.md) records the lack of emissive geometry in the platform light table. A chance hit can contribute emission. A miss says little about visibility. Adding light sampling only at the next world-cache bounce would still leave the curtain-to-ball path unresolved.

The [sphere pass](../../packages/cache/src/sphere-light.ts) takes a dedicated, uniformly emitting opaque sphere. Provide its world center, radius, linear radiance and zero-based GPU instance slot in `sphereLighting.source()`. Track a single dedicated source throughout its lifetime. Reprepare when changing configuration. Return null while the mesh is absent. A dark mesh keeps its identity with zero radiance. The lab resolves the slot after scene sync and refreshes the mapping on instance changes.

1. Mark matching primary hits. SHaRC skips only the emitter's own first-hit emission. Its reflected radiance and later emissive bounces still flow through the existing path. Other emitters are unchanged.
2. At most one shadow ray per 6 × 6 screen tile samples the sphere's solid angle uniformly. The only light has selection probability one. Stop just before the analytic intersection. Skip sky, inside, dark and back-facing samples. The rotating triangle silhouette otherwise introduces misses. That change alone did little for flicker.
3. Two short averages retain 0.68 of each visibility stage. Only reuse a matching ID with less than half a radius of source travel and less than 0.1% of eye distance in receiver displacement. Drop invalid samples. Source color, falloff and the full-resolution normal respond this frame. Use `visibility=0` to disable reuse. This still tests the whole screen and can delay a moving shadow.
4. Combine four depth-weighted taps. For a sphere above the horizon the unoccluded integral is π times radiance times (radius / distance)² times the axis cosine. Multiplying that by reconstructed visibility is approximate for partial shadows. At the horizon use the positive sampled cosine times cone solid angle. Add the term once after denoising. Diagnostic raw and filtered totals each include it once. Diagnostic alpha still measures only the base cache history.

## Measurements

The [two-bounce CPU estimate](THROW-BOUNCES.md) uses geometric normals and approximated materials. The GPU uses the host's shading normals. Subtracting the dark throw isolates most of the added lighting, with some noise from different cache histories. Small negative differences are possible. Each entry below is the ratio of the patch mean difference to the CPU estimate, raw / filtered. The first five frames include the launch frame.

| Variant | Left 0–4 | Right 0–4 | Left 5–10 | Right 5–10 |
| --- | ---: | ---: | ---: | ---: |
| Hit only | 43% / 7% | 12% / −1% | 86% / 48% | 48% / 16% |
| Guided | 46% / 5% | 27% / 3% | 90% / 49% | 61% / 27% |
| Guided + explicit | 99% / 96% | 79% / 82% | 93% / 96% | 79% / 81% |

A second explicit replay reached 96% / 87% filtered on the left / right over frames 0–4. The raw guided signal was already weak at launch. The filter delayed the remaining response. Separating the direct term addresses both, without forcing early release of accumulated indirect light.

### A control for changes in the cache itself

In frames 95–119 the left curtain averaged **65%** of the CPU total in the explicit lit-minus-dark pair. The other replay gave 64%. Guided alone measured 93% and 91%. The isolated explicit direct term still reached 97% of the direct reference. This difference warrants investigation even though launch response improved.

The ordinary dark ball produces geometry updates. The glowing ball also produces emitter bounds, guiding and local history changes. With `matchMotion`, the lab marks the dark throw's geometry events as emissive for the cache only, while keeping its radiance zero. This is specific to the fixed replay with all six other objects at rest. The scorer checks matching regions, resets and frame alignment. In this control the left curtain reached **94%** over the same late window. The direct term stayed at 97%. That implicates different cache updates in the discrepancy. It does not identify which history stage changed the background or establish that either background was correct. Keep the ordinary pair as the end-to-end test. The chart uses that pair. The JSON includes the additional `matched` control.

### Shadow edges

Across all 192 stationary CPU points in the two curtain patches, mean **direct** luminance over frames 0–4 was as follows. The last column is the average absolute error at individual points, which reveals errors hidden in the mean.

| CPU class | Points | CPU | Explicit | Mean absolute error |
| --- | ---: | ---: | ---: | ---: |
| Exposed | 147 | .024186 | .024003 | .005574 |
| Blocked | 10 | 0 | 0 | 0 |
| Partial | 12 | .005674 | .003342 | .004975 |
| Back-facing | 23 | 0 | .003756 | .003756 |

At (422, 269) on cloth 381 the direct term reached 97.7% of expected. At (441, 269) it was zero, as expected. The full filtered signal can still change behind the fold. Among blocked receivers the mean absolute error of the total went from .001746 guided to .001853 explicit. The average exposed result also hides substantial local errors. Switching the grid pitch to eight pixels changed the exposed point to 55% and leaked about .002 at the blocked point. Treat the pair as a debugging aid. Grid alignment matters.

### Stability and timing

| Displayed reversal | Guided | Explicit | Quiet before explicit |
| --- | ---: | ---: | ---: |
| Left curtain | 0.153% | 0.139% | 0.110% |
| Right curtain | 0.108% | 0.112% | 0.095% |
| Floor | 0.197% | 0.147% | 0.116% |

These are brightness-normalized one-frame direction reversals averaged over 120 frames and the preceding 50 quiet frames. They include genuine lighting changes. The quiet +10% goal remains open. With eight-pixel spacing, unfiltered shadow visibility raised left/right reversals to 1.204% / 1.332%. Tracing to the analytic surface instead of the spinning polygons barely affected this. A 2 mm normal offset also failed. One 0.86 average gave 0.185% / 0.167%, two 0.68 averages gave 0.141% / 0.112%. The six-pixel result above is the final setting.

| Profiled 1080p run | Mean fps | Frame p95 | Mean GI | GI p95 |
| --- | ---: | ---: | ---: | ---: |
| Throw, guided first | 60.0 | 17.6 ms | 7.72 ms | 8.20 ms |
| Throw, explicit second | 60.0 | 17.2 ms | 8.62 ms | 9.54 ms |
| Throw, explicit first | 60.0 | 17.6 ms | 8.06 ms | 8.74 ms |
| Throw, guided second | 60.0 | 17.6 ms | 7.90 ms | 8.37 ms |
| Moving camera, explicit | 60.0 | 16.8 ms | 8.47 ms | 9.41 ms |
| Moving camera, guided | 60.0 | 16.9 ms | 7.90 ms | 8.93 ms |

The new `profileThrow` runs step the six starter balls to rest before the renderer warmup. The seventh ball launches on timed frame zero. Each run covers 120 frames including launch and 118 GPU timestamp samples including GI-1. The 300-frame camera path tracks the first ball. No measured frame exceeded 20 ms. Only the profiled rows include GI-1 timing. Fixed capture rows in the CSV time pre-roll only.

The direct path adds up to **57,600 shadow rays** to at most 103,680 primary probe rays, plus existing world-cache work. Trace and resolve together took 0.58–0.68 ms in the throw. Tracked memory went from 349 to 367 MiB, or 398 MiB with both extra diagnostic images. The new path falls outside the 8 ms GI budget in these trials. All rates are specific to this machine.

The closed room's swing had a fitted phase of −0.03 frames, effectively zero. Gain was 94.4%, mean bias −0.2% and relative RMSE 2.23%. The on/off test took 2 / 2 frames to cross and sustain the thresholds. The [earlier guided method](ADAPTIVE.md) measured 2.82 frames of lag, 9.79% relative RMSE and 7 / 4 frames on the step test.

## Next decision

Test geometric receiver normals and selective additional shadow rays near discontinuities. Require better partial and back-facing results without regressing blocked points. Add a moving blocker to measure shadow delay and a camera-motion stability test before generalizing. Preserve the same total visibility budget when selecting among multiple sources. General mesh emitters, secondary next-event estimation, a compact list of affected receivers and Split RC integration remain separate work.
