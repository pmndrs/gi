# An emissive surface can still reflect light

## Radiance cache (measured lessons)

- **Separate emitted radiance from reflected energy on the same hit.** Every wall in the [furnace](../../scenes/src/procedural/furnace-room.ts) emits 0.25 and reflects half the incident diffuse light. Its exact incoming irradiance is π × 0.25 / (1 − 0.5) = π/2. Stopping on the first emissive face predicts half the answer. In the GI-1 hash-grid run we measured almost exactly that, with and without the built-in denoiser. The [population shader](../../packages/cache/src/world-cache/hash-grid-population-wgsl.ts#L666-L671) gives the screen probe the emission directly and returns. That shortcut protects against smearing bright sources into nearby grid cells. This fixture exposes the reflection it can also discard. Relevant to [#295](https://github.com/pmndrs/gi/issues/295).
- **A change of world backend changes the result.** The same screen setup with SHaRC ended within 2% of the furnace target. The difference is a useful diagnostic for the backend path. It does not establish accuracy on a general mixed-material scene. A follow-up should compare a black emitter with a reflective emitter, keep emission outside the grid and vary only the continuation of reflected light.
- **Measure forgetting separately.** In a two-room point-light shutoff, both cache backends retained substantial light across the last six of 13 dark frames. The continuing dark signal and the lost reflected energy in the furnace have opposite signs. A correction to one needs a regression test for the other.

### Matched measurements

[Per-run metrics](../../bench/results/gi-qual-controls.csv) from isolated GI-QUAL-100 on Apple Metal 3, Chrome 159.0.8154.113 at 1920 × 1080. These are single-seed fixture checks. Each column uses the same camera and reference across methods. The percentages use different denominators by column.

| Configuration | Furnace signed bias | Light off, first dark frame | Light off, final six |
| --- | ---: | ---: | ---: |
| GI-1 hash grid | −49.95% | 51.88% | 21.63% |
| GI-1 hash grid, denoiser disabled | −50.00% | — | — |
| GI-1 SHaRC | −1.88% | 77.03% | 47.20% |
| Split RC | −3.10% | 59.15% | 29.17% |
| Split RC V2, CMP.62 | −3.32% | 60.98% | 30.14% |
| Historical two-segment Sweep | −25.12% | 0% | 0% |
| Hybrid with swept hits and fallback | −1.48% | 0% | 0% |
| Traced Receivers, TR-200 | −0.05% | 0% | 0% |
| Independent 7 px paths, two segments | −25.02% | 0% | 0% |
| Independent 7 px paths, 18 segments | −0.03% | — | — |

The furnace used seed 4, 24 warm frames, 32 fixed frames and a further 32 with history intact. Bias uses the last six frames of that sequence (`cal/postBias`). Independent two-segment paths should miss 25% of energy. A separate 128-path, 24-segment surface reference agreed with π/2 within 0.003. In `off`, 12 warm and six lit frames precede shutoff. Residual is mean irradiance divided by the **lit reference**, so an underlit solver can start low. Zero is the measured energy on matched samples. `recovery` checks for three consecutive frames within one point of the late error during the first seven frames. −1 means the window expired.

The `seal` control uses seed 9. After eight lit frames we cut to the other side of a fully blocking thin wall and measure the next five frames relative to the method's own last lit frame. At nominal and 4× extent with a one-eighth-cell offset, TR recorded zero on both. Hybrid peaked at 0% and 0.217%. The hash grid peaked at 8.49% and 5.20%. Five frames measure carryover and leakage together. They cannot prove a steady leak. The geometry stays fixed.

### Scope of the adapter

An isolated viewer replay used the platform ray scene, common screen surfaces and linear irradiance before albedo, direct lighting and tone mapping. Only one solver updated each frame. A 128 × 72 grid sampled 1080p outputs. For GI-1, the standalone cache from `3b7398f1` used `gi1-rays`, depth motion, SSGI off, no stacked fallback and the built-in denoiser unless marked raw. Split used a second cascade bounce. V2 used the WaveSpan60 snapshot at `e010e42a`. TR used the 20 px Latch policy with early roulette at `477e3449`. The CSV commit identifies the isolated harness revision. Solver experiments and captures remain local.

Metrics are fractions except for bytes, counts, frame indices, irradiance and times. GPU intervals are microseconds. `badClock=1` suppresses suspect GPU intervals, including sub-250 µs samples after the first frame. No speed ranking is inferred from these controls.
