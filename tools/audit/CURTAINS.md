# Sponza curtain investigation

December 17, 2026 · Apple M5 Pro · Chrome WebGPU on Metal · 1920 × 1080 · [Inspector](http://127.0.0.1:5196/audit/lab.html) · [Measurements](curtains-m5.csv) · [Lab tasks](PHASES.md)

See the [directional motion follow-up](RECEIVERS.md) for the matched lamp comparison and remaining response delay.

## Finding

A new emitter makes both curtains flash, then the left curtain keeps fluctuating. The scene's direct-only pass was stable. The problem already appears in raw probe irradiance, and shortening the GI-1 denoiser's history lets more of that noise through. The original benchmark missed the interaction because it never inserted a new emitter into settled lighting.

1. **Spawn.** The seventh ball arrives as a geometry edit without a movement distance. The real-time preset expands the changed bounds by five world units. This discards nearby probe history and shortens denoiser history over a large area. The left curtain's raw GI reversal score rose from 4.25% to 11.00% in the first five frames. The display rose from 0.096% to 1.684%. Suppressing motion notifications alone left a spike of 1.665% in a separate run.
2. **Flight.** The old and new bounds of a moving emitter are both reported. The original motion margin reaches three times the largest extent of its world-space box, up to five units. A rotating mesh can change the box even for a visually round sphere. Within that region, the screen probe sample count is capped at two and the world cache and denoiser give greater weight to new estimates. The left curtain stays exposed to these noisy updates after the spawn flash.
3. **Collision.** At frame 26 another ball moves. GI-1 in denoiser 2.1.0 retains eight frames of changed boxes. One moving emitter fills all 16 slots. When the count reached 18, the soft reset became global and stayed global through frame 54. That is 29 frames of reduced history everywhere. Compaction alone eliminates the global reset but leaves the left curtain's local instability largely intact.

These effects overlap. In the dark-throw control the first spike largely disappeared, but the collision still disturbed the curtains when a resting emissive ball moved. The dark ball also follows different invalidation rules. Disabling GI-1 change resets reduced the left display spike to 0.376%, while raw GI still spiked. Disabling interpolation jitter reduced the quiet noise and left the spike. Split RC used a different history path and had much lower sustained fluctuations in this replay.

## Experiment

The [cache settings](../../packages/cache/src/settings.ts) allow a separate geometry margin. The [GI-1 adapter](../../packages/cache/src/gi-denoiser.ts) now manages the same eight-frame history explicitly, sends a single resolved list each frame and exposes the recent count and global flag. The [optional compaction](../../packages/cache/src/reset-window.ts) covers excess boxes by expanding the box that grows least. Actual global events retain their global response. The new settings remain opt-in.

```ts
const candidate = new RadianceCacheTechnique({
    ...RADIANCE_CACHE_REALTIME,
    geometryReceiverRadius: 1,
    compactDenoiserResets: true,
});
```

The one-unit margin applies to emissive geometry. The five-unit material switch margin is preserved. Here one world unit is one meter. A fixed margin can miss real lighting changes beyond it. Merged boxes can also cover intervening space. Treat this as a diagnostic candidate pending reference comparisons.

### Measured display reversals

The table shows the left / right curtain patches. Lower values mean fewer or smaller short reversals. These are ratios to local brightness. The earlier audit normalized against global mean irradiance, so its percentages cannot be directly compared.

| Capture | Frames 0–4 | Frames 26–54 | All 120 after launch | Global GI-1 resets |
| --- | ---: | ---: | ---: | ---: |
| Real-time preset | 1.684% / 1.318% | 0.426% / 0.416% | 0.490% / 0.312% | 29 |
| Compaction alone | 1.740% / 1.217% | 0.413% / 0.343% | 0.493% / 0.278% | 0 |
| Compaction + 1 m | 0.210% / 0.152% | 0.097% / 0.093% | 0.124% / 0.100% | 0 |
| Repeat, 1 m first | 0.222% / 0.158% | 0.100% / 0.088% | 0.123% / 0.096% | 0 |
| Repeat, preset second | 1.624% / 1.714% | 0.421% / 0.407% | 0.490% / 0.331% | 29 |
| Lossless recording, preset | 1.706% / 1.281% | 0.426% / 0.422% | 0.499% / 0.314% | 29 |
| Lossless recording, 1 m | 0.201% / 0.156% | 0.098% / 0.091% | 0.123% / 0.098% | 0 |

The original quiet control measured 0.102% / 0.098% over the equivalent 120 frames. Both orders gave roughly 75% lower left curtain reversals. Results vary slightly with GPU scheduling.

**Tradeoff.** On the separate room replay both settings reached 90% on and 10% off in 10 and 9 frames. Mean plateau was 1.511 versus 1.510. With the swinging lamp the candidate increased lag from 9.65 to 10.58 frames and reduced the wall response amplitude from 0.745 to 0.652. A 1.5 m cap tracked the swing better at 9.68 frames and 0.736 amplitude, but retained the left curtain's spawn flash. Both rail runs in this round reached 60 fps with zero intervals over 20 ms. One pair cannot establish a speed gain or supersede the [earlier pacing misses](../../REALTIME.md).

**Next test.** Compare receivers at similar distances with different visibility to the emitter against a matched path-traced sequence. Test how much of each probe's directional history actually needs refreshing. Require a reduction in flicker without losing the moving light's amplitude. Repeat on the classroom lamp and a camera path before recommending a new preset.

## How to reproduce

Follow the [lab setup](README.md#start-the-scenes). The interactive [original](http://127.0.0.1:5196/audit/?method=realtime&merged&map&h=1080) and [candidate](http://127.0.0.1:5196/audit/?method=realtime&merged&map&h=1080&local=1) use the ordinary Sponza exposure. Use **Throw ball** once after the six starters settle. A right-click aims a different trajectory.

In the inspector, run the original and then select **Compact + 1 m geometry margin**. The current curve is green, the previous one dashed purple. Amber shading marks global resets on the current recording. Select a patch and stage, scrub with the pointer or arrow keys, and press **Swap** to inspect the other run. The curtain crops use lossless display pixels from each frame. Gain affects only the insets. The wide view uses compressed thumbnails about every three frames. Readbacks run separately from the timed pre-roll. Save JSON to keep a recording or import one to compare.

From the repository root, run a serialized suite or combine two existing captures.

```sh
node tools/audit/curtains.mjs
node tools/audit/curtain-summary.mjs path/to/results
node tools/audit/offline.mjs original.json candidate.json comparison.html
```

The final command checks matching camera, projection, event, dimensions, sample regions and ball transforms before embedding the pair into a standalone HTML file. It accepts inspector exports and complete runner JSON. Use a new destination. The local readings are organized as throw1 for controls before reset telemetry, throw2 for the instrumented comparison, throw3 for reversed order and room and rail verification, and throw4 for the lossless crops. Blank reset counts indicate missing telemetry. Large source recordings stay local and the window summaries are tracked.

The benchmark warms for 60 frames, simulates 360 frames at fixed 1/60 s steps, checks that all six starters sleep and records 60 quiet plus 120 event frames. The capture measures linear irradiance before and after GI-1 for the cache, the Split RC output where available, and the displayed sRGB image for every method. It samples every third pixel on both axes. The first 10 quiet frames are omitted from the CSV windows to allow for the longest lag. For each pixel the reversal score uses the smaller of two consecutive opposite luminance changes, zero otherwise. Divide the patch sum by its current luminance sum. The four-frame version spans eight frames. A real lighting change can also produce a reversal, and a dark patch magnifies small changes. These rectangles include parts of neighboring surfaces. There is no object mask, chroma metric, motion compensation or converged reference in this first capture.
