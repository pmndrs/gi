# Receiver response and guided sampling

December 17, 2026 · 1920 × 1080 · Apple M5 Pro · Chrome WebGPU on Metal

[Measured response](receiver-response-m5.json) · [First timing sweep](receiver-timing-m5.csv) · [Reverse order](receiver-repeat-m5.csv) · [Two-bounce reference](THROW-BOUNCES.md) · [Previous study](RECEIVERS.md)

**Try a 110,000 primary ray cap for the next playtest.** It averaged 60 fps in both moving-camera runs, the fixed Sponza view and Classroom. The close moving lamp responded in under three frames. A newly launched light still takes too long to reach the curtains. The floor became less stable. Keep these experiments opt-in.

## Start the lab

Follow the [asset setup](README.md). Use a sibling Denoiser checkout containing commit `060c19b` on `codex/gi-receiver-response`. From the GI root run the examples server in one terminal.

```sh
GI_DENOISER_SOURCE=../Denoiser pnpm examples --host 127.0.0.1 --port 5197 --strictPort
```

- [Throw balls interactively](http://127.0.0.1:5197/audit/?method=realtime&h=1080&merged&map&local=1&directional&adaptive&guide&rays=110000)
- [Capture history and receiver masks](http://127.0.0.1:5197/audit/lab.html?directional&adaptive&guide&diagnostics&rays=110000). Choose **Ball path → Receiver mask** to see current and recent sphere projections. Choose **Floor → GI-1 history** to inspect retained samples. Use **Receivers only** on the brightness and reversal charts.
- [Inspect the Classroom lamp](http://127.0.0.1:5197/audit/lab.html?scene=classroom&directional&adaptive&guide&diagnostics&rays=110000)

For timed tests, close interactive previews first. In a second terminal run one batch at a time.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
node tools/audit/check-throw-bounces.mjs
node tools/audit/receivers.mjs --budget
node tools/audit/receivers.mjs
```

The runner saves each batch separately and prints the folder. Open `receivers.html` for synchronized recordings and `light-response.html` for measured lit-minus-dark curves against the CPU reference. The latter includes surface IDs and visibility over the first five frames. Set `AUDIT_OUTPUT` to a previous batch and pass `--score` with the same budget flag to recompute reports from the JSON. An existing standalone inspector is preserved. The archived measurements combine both orders, with the smaller-cap lighting captures recorded in the second batch.

The examples alias is explicit. Normal builds still use the pinned denoiser 2.1.0. The new GI-1 options require a denoiser build that includes the new properties. Missing support produces an error if requested. The lab disables the corresponding controls without a source checkout. The default real-time preset is unchanged.

## Implementation

```ts
const candidate = new RadianceCacheTechnique({
    ...RADIANCE_CACHE_REALTIME,
    geometryReceiverRadius: 1,
    compactDenoiserResets: true,
    directionalMotion: true,
    motionGuiding: true,
    adaptiveHistory: 1,
    maxProbeRays: 110000,
});
```

**Adaptive GI-1.** Within a local change region, compare the incoming luminance residual to the previous smoothed residual. When both point in the same direction and exceed the pixel's recent noise, reduce the retained weight before adding the new sample. At maximum confidence the new sample contributes about 71%. An isolated spike has no supporting prior change. A global reset retains its original behavior. No extra full-screen pass or history texture is needed. The analytic `receiver-response` test in Denoiser checks the first observation, the sustained response, an unrelated box and diagnostic alpha.

**Guided rays.** At a fixed primary budget, mix the regular radiance distribution with an importance distribution over directions toward the old and new emitter bounds. Near cells score four and farther cells one. A broad overflow box receives no directional preference. Both distributions share the existing parallel scan barriers. Up to 37.5% of guided draws follow the motion distribution, leaving the uniform component unchanged. The sampler and expected-ray correction use the same mixed probabilities. The result is still a stochastic, filtered approximation. Directional response requires a positive SHaRC receiver radius. Guiding also requires the expected-ray correction and a uniform share strictly between zero and one.

**Diagnostics.** `historyInAlpha` exposes the effective count after accumulation. A low count can indicate disocclusion, clipping or a reset. The lab stores a diagnostic PNG on a three-pixel grid. Its red channel represents count in quarter-sample increments up to 63.75. Statistics use the unquantized half-float samples. The mask excludes the current and previous eight sphere projections, covering the complete four-frame reversal window. It conservatively excludes projections behind blockers. In Ball path, spheres covered up to 44% of the patch and at least 43% remained usable throughout. The four original patches had no sphere intersections. Their lighting changes include shadows and reflected light. The CPU surface IDs are separate from these masks.

## What closed the gap

All first four room runs used the same directional settings and primary ray budget. The final row changes probe spacing to fit a smaller cap. Lag is the phase of the first harmonic, measured after warmup over two 80-frame cycles. Error uses the complete aligned CPU waveform.

| Room variant | Lag, frames | Gain | Mean bias | Relative RMSE |
| --- | ---: | ---: | ---: | ---: |
| Earlier directional cache | 5.48 | 84.1% | −3.6% | 17.85% |
| Guided rays alone | 5.35 | 83.8% | −3.1% | 17.40% |
| Adaptive GI-1 alone | 3.03 | 89.1% | −3.3% | 10.93% |
| Both | 2.87 | 88.9% | −2.6% | 10.28% |
| Both at 110k | 2.82 | 90.2% | −2.2% | 9.79% |

The on/off step went from 10/9 frames to 4/4 at the original budget and 7/4 at 110k. The small differences between the two combined variants need replication. The dominant improvement came from GI-1. A version that shortened history wherever residuals agreed reached 2.49 frames but pushed left/right curtain reversals to 0.743% / 0.584%. We rejected it. Removing interpolation jitter helped the curtains but raised moving-room p99 reversals to roughly 2.7%. Jitter stayed on.

## Performance and stability

| 300-frame run | Earlier directional | Both at original cap | Both at 110k |
| --- | ---: | ---: | ---: |
| Camera path, first order | 55.8 fps / 11.71 ms | 50.0 fps / 12.71 ms | 60.0 fps / 7.73 ms |
| Camera path, reverse order | 60.0 fps / 11.38 ms | 58.7 fps / 10.91 ms | 60.0 fps / 7.83 ms |
| Fixed Sponza | — | 51.8 fps / 11.78 ms | 60.0 fps / 7.88 ms |
| Classroom | — | 59.8 fps / 7.50 ms | 60.0 fps / 6.61 ms |

Times are mean profiled GI including the denoiser. Frame p95 at 110k ranged from 16.8 to 17.6 ms with no intervals over 20 ms. GPU p95 can exceed 8 ms. Sponza used 349 MiB of tracked GI resources at 110k. Whole probes give at most 103,680 primary rays at this resolution, down from 130,560. Fixed-view results at different budgets came from separate batches. Timing varies under sustained load. The 360-frame pre-roll timings in the lab exclude the diagnostic readback and do not directly time the seventh throw.

| Mean displayed reversal over 120 frames | Directional | Both | Both at 110k | Quiet at 110k |
| --- | ---: | ---: | ---: | ---: |
| Left curtain | 0.156% | 0.143% | 0.158% | 0.114% |
| Right curtain | 0.105% | 0.105% | 0.111% | 0.099% |
| Floor | 0.168% | 0.183% | 0.199% | 0.118% |

The left curtain and floor still miss the goal of staying within 10% of quiet. Some reversals may come from actual motion. Paired throws show why simply extending the history would be costly. At 110k, frames 5–10 on the left reached about 92% of the CPU estimate before GI-1 and 53% after it. On the right those values were 64% and 28%. The CPU model approximates materials, indirect bounces and visibility. Do not interpret these percentages as exact energy conservation.

**Next experiment** — Carry evidence of a fresh emissive hit, its age and source identity from probes into GI-1. Test the exposed and blocked samples on the same piece of cloth. Require a faster response on exposed cloth, stable occluded pixels and no added floor noise. The spatially local response used here primarily helps receivers close to a moving source.
