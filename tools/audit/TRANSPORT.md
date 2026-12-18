# Sponza indirect light and visibility

Chrome 159, Apple M5 Pro, Metal. GI base 6d4e0610, Denoiser d47cc9e. All captures use 1920 × 1080 and a 52k probe ray cap. All switches below are opt-in. Keep the current defaults.

## What reaches the right curtain?

In the parked seventh-ball fixture, light reaches the world cache promptly. Most of the early attenuation in this diagnostic occurs between the incoming probe rays and the blended probe atlas. The spatial filter and final spherical harmonic (SH) evaluation contribute much smaller changes. A one-frame history cap closes most of that gap but sacrifices temporal averaging. Do not use that control for moving lights.

| Right fabric, % CPU indirect | Fresh at receiver | Cache output | Rounded once | Bin centers | Blended | Spatial filter | Updated SH | All SH | Raw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control, early | 107 | 95 | 95 | 96 | 54 | 53 | 52 | 50 | 50 |
| Control, late | 108 | 100 | 99 | 100 | 83 | 83 | 81 | 81 | 81 |
| Bypass first-hit reads, early | 105 | 105 | 105 | 106 | 45 | 44 | 43 | 41 | 41 |
| One-frame cap, early | 105 | 94 | 94 | 95 | 95 | 94 | 92 | 90 | 90 |
| Fine sums, late | 110 | 99 | 99 | 99 | 91 | 91 | 89 | 89 | 89 |

Each row subtracts a 20-frame dark mean. Early averages frames 0–119, late averages 120–715 every fifth frame. The lab samples 48 × 32 centers on each of four patches and scores only matched CPU receivers, including 1,013 on the right fabric. One hold per diagnostic. Neighboring pixels share probes. These are estimates, not independent samples or strict energy bounds.

The read-only GPU replay shares production probe selection, including jitter, weights and the SH evaluation. It uses uniform directions, full first-hit updates, two bounces and no cached tail reads so every updated probe has a fresh estimate. It gathers 64 directions for each updated neighbor. Fresh at the seed and receiver use the same paths with different cosines. Cache output uses the actual radiance returned to the probe. Bin centers approximate angular binning and omit collisions from packed directions near cell boundaries. Blended and filtered values come from the actual atlases. Only about one quarter of the interpolation weight comes from newly spawned probes. Through updated SH, each stage divides by the sum of CPU reference light times that pixel's updated weight. All SH and raw include reprojected neighbors and use the full reference. Differences across that boundary compare populations. The replay checks raw readback independently and bounds the reconstruction error against the half-float output. The largest control discrepancy between SH and raw window means was 0.0000011 in linear luma.

## Correct the reference first

The old CPU estimate ignored Sponza's translucent dirt decals. The GPU traces them as stochastic absorbers. The optional CPU model integrates the expected transmission at every crossing on both reflected segments and emitter connections, retaining the underlying opaque material as the camera label. It assumes independent events and a bilinear 128² alpha texture. Mips, correlations and ray offsets can still differ.

On an unchanged [earlier hold](RESOLVE.md), the right column heads move from 60.1% to 83.0% of expected raw light. Right fabric moves from 83.3% to 87.5%. A separate GPU control excludes three decal meshes from tracing while retaining raster coverage. Against the old reference the right column heads increase from 61.9% to 77.6%. Different materials respond differently. A global light multiplier would overcorrect the left curtain.

## Increase fixed-point precision without changing update rates

`fineProbeSums` changes the fixed-point scale from 10,000 to 65,536 during reprojection, history gathering and probe blending. The largest finite half times the new scale fits in a single unsigned word. The existing carry word handles multiple rays. A dim 0.0003 sample with weight 1/8 can round back to zero every visit under the original scale. The finer step preserves it. Single-pass rounding of incoming rays is small in the diagnostic. Repeated rounding of history has a larger measured effect. Reuse, rebinning and history length also matter.

Guided 1/16 SHaRC updates, usual cached tails, final 20 captures ending at frame 715. These are raw fractions of the matched CPU reference. A ran fine first, B ran standard first.

| Material | Standard A | Fine A | Standard B | Fine B |
| --- | ---: | ---: | ---: | ---: |
| Left fabric | 104.4% | 101.7% | 104.1% | 104.9% |
| Right fabric | 85.1% | 98.0% | 91.9% | 95.8% |
| Right column heads | 84.9% | 89.0% | 85.1% | 88.1% |
| Floor | 92.7% | 97.3% | 92.5% | 96.6% |

Daylight throw display reversal averaged 0.0892% / 0.0957% on left / right fabric patches in the first standard run and 0.0960% / 0.0983% with fine sums. Reversed order gave 0.0894% / 0.0964% standard and 0.0853% / 0.1005% fine. The slight right-side increase repeated. Isolated filtered half-decay held at 13–14 frames with either setting. Right half-rise increased from 27 to 29 frames and from 24 to 30 frames. This compares each run against its own late light level. The right side also retains a little more light after removal.

## Separate moving visibility from raster shadows

A single nearer neighbor can disqualify a valid visibility sample. At (1144,408) in frame 328 the receiving stone stays visible and the tap at (1135,405) stays on cloth. Its lower neighbor alone sees dodecahedron 23. Octahedron 13's contribution falls from 0.0459 to 0.0013 then returns to 0.0445. At (800,640), two newly revealed samples next to sphere 8 arrive late under the same rule.

`emitterLighting.edgeWeights = 'grazing'` keeps the two-axis corner test. It fades single-axis suppression on front-facing surfaces or when reconstructed and shading normals agree. The thresholds are empirical. This can add a normal fetch but no shadow rays. Standalone quality runs, one 60-frame window per setting, using the 4096 map.

| Lights and frames | Broad events >5 / peak | Grazing events >5 / peak | Broad / grazing peak display tile |
| --- | ---: | ---: | ---: |
| 32 · 120–179 | 24 / 12.86 | 28 / 12.86 | 0.369% / 0.377% |
| 32 · 300–359 | 12 / 15.67 | 10 / 9.01 | 0.334% / 0.376% |
| 16 · 300–359 | 4 / 7.63 | 4 / 5.83 | 0.375% / 0.385% |

At floor pixel (1096,776) the GI luma decreases smoothly from 0.582 to 0.573 to 0.563. The rotating octahedron changes its projected shadow silhouette. The sun filter amplifies a real change in coverage. At radius 3 with fine sums, grazing weights and depth tiles, moving from 4096 and 4 × 4 hardware PCF taps to 6144 and 6 × 6 reduces this reversal from 12.86 to 4.79 display levels. But at (1032,656) in frame 315 the late peak rises to 20.79 with GI steady near 0.09345. At 8192 and 8 × 8 the late peak reaches 27.79. The 4096 late peak is 9.08. Keep the smaller shadow map. Investigate the separate light change at (1136,440) over frames 147–150 using per-emitter visibility.

## Pacing

Six 900-frame runs with 32 moving lights, 4096 sun map and depth tiles. Control uses broad edge weights. Candidate combines grazing weights and fine sums. All times are ms. The last column counts missing timestamp samples.

| Run | FPS | Frame p95 | Over 20 ms | Worst 60-frame mean | GI mean | Missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 · Control | 58.69 | 20.6 | 52 | 20.12 | 10.97 | 13 |
| 2 · Candidate | 58.70 | 20.7 | 57 | 20.29 | 10.30 | 38 |
| 3 · Candidate | 57.63 | 22.1 | 98 | 23.08 | 10.60 | 20 |
| 4 · Control | 60.00 | 18.6 | 0 | 16.70 | 7.94 | 2 |
| 5 · Candidate | 60.00 | 17.3 | 0 | 16.69 | 7.99 | 2 |
| 6 · Control | 60.01 | 17.3 | 0 | 16.69 | 7.98 | 2 |

In the first four runs all 27 measured passes were slower in run 3 than in run 4. ResolveEmitters accounted for 0.90 ms of the difference, GI-1 reprojection for 0.36 ms and BlendScreenProbes for 0.014 ms. The final pair both reached 60 fps with no intervals above 20 ms. Other work was running on this machine. Pacing remains inconsistent and a speedup is unproven.

## Bound GI-1 resets during small movements

A separate same-input experiment isolated floor noise after collisions. Small residual displacements kept broad GI-1 reset regions active for eight frames. `denoiserMotionScale: 32` limits the extra reset margin to 32 times displacement within the original bound. The emitter endpoints and SHaRC and screen probe updates stay intact. This option came from GI commit 5c2a243a in the parallel history study. Its contact test showed slightly slower darkening.

These independent Sponza runs use fine sums, one throw per arm with the same motion, and compare 120 active frames to 50 quiet frames. Absolute reversal is the mean magnitude of one-frame reversals. We multiply each frame's normalized reversal by its own mean before averaging. Active percentages below are relative to each run's quiet level.

| Floor | Raw indirect above quiet | Filtered indirect above quiet | Absolute filtered reversal | Mean display reversal |
| --- | ---: | ---: | ---: | ---: |
| Dark, full margin | +0.7% | +31.1% | 0.000341 | 0.1991% |
| Dark, limited | −1.7% | +3.2% | 0.000274 | 0.1630% |
| Lit, full margin | −1.5% | +29.4% | 0.000343 | 0.1332% |
| Lit, limited | −0.8% | +3.9% | 0.000273 | 0.1084% |

The reduction in absolute filtered reversal during motion is about 20% in both cases. On the lit right curtain the display reversal increased from 0.0973% to 0.0999%. The left changed from 0.0902% to 0.0897%. The floor result does not establish a general cure for boiling.

A separate 900-frame rail with 32 moving lights, depth tiles, fine sums, grazing weights and the 32× limit reached 60.00 fps. Frame p95 was 17.1 ms with zero intervals above 20 ms, mean GI 7.95 ms and two missing timestamps. In fixed view the early / late flash counts were 26 / 10 versus 24 / 8 for fine sums and grazing weights without the limit. Peaks were 12.86 / 9.30 versus 12.86 / 9.08. These are single runs.

## Floor decay with six dim background lights

The [Windows results](WINDOWS-DECAY.md) on the earlier branch showed a gap between 19 raw and 34 filtered frames on the floor. On the Mac, a separate screen of the lower gate produced the following results. Each run parks the ball for 120 frames and then moves it below the floor. The move is large enough to saturate the reset margin either way. All four runs reached 17 raw frames on the floor. The filtered floor took 30–32 frames. The displacement limit helps with small movements and leaves this delay unresolved.

| Probe sums | GI-1 margin | Filtered half-decay L / R / floor | Filtered floor half-rise | Late floor residual |
| --- | --- | ---: | ---: | ---: |
| Standard | Full | 15 / 17 / 31 | 37 | 13.3% |
| Fine | Full | 15 / 17 / 30 | 35 | 10.0% |
| Fine | 32× travel | 16 / 17 / 32 | 37 | 10.3% |
| Standard | 32× travel | 14 / 18 / 32 | 38 | 13.5% |

Half crossings require three consecutive frames across half the corresponding stage's own late level, after background subtraction. Residual is relative to the historical CPU reference. The next test should measure how GI-1's short and long histories differ on the floor at removal, using the dark throw as a noise control.

## Reproduce

Follow the [asset and server setup](FLICKER.md#reproduce). Run from the GI root with FFmpeg available for AVIF decoding. The runner takes the shared GPU lock. Use a fresh output directory for each run.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
out=bench/results/incoming/transport-$(date +%s)
mkdir -p "$out"
node tools/audit/throw-bounces.mjs tools/audit/throw-fixture.json 64 --park --decals > "$out/cpu.json"
node tools/audit/throw-bounces.mjs tools/audit/throw-fixture.json 64 --park > "$out/opaque.json"
AUDIT_OUTPUT="$out/trace" AUDIT_GATE=transport node tools/audit/decay.mjs
for id in 001 002 003 004; do
    node tools/audit/material-score.mjs "$out/cpu.json" "$out/trace/raw/$id.json" > "$out/$id.json"
done
node tools/audit/material-score.mjs "$out/opaque.json" "$out/trace/raw/005.json" > "$out/005.json"
AUDIT_OUTPUT="$out/motion" AUDIT_GATE=motion node tools/audit/decay.mjs
AUDIT_OUTPUT="$out/contact" AUDIT_GATE=contact node tools/audit/decay.mjs
AUDIT_OUTPUT="$out/energy" AUDIT_GATE=precision AUDIT_REPEATS=2 node tools/audit/decay.mjs soak park throw
AUDIT_OUTPUT="$out/flashes" AUDIT_GATE=grazing node tools/audit/decay.mjs early spikes
AUDIT_OUTPUT="$out/time" AUDIT_GATE=grazing node tools/audit/decay.mjs rail
node tools/audit/rail-pacing.mjs "$out/time/raw"
```

The transport suite runs control, fine sums, fresh first hits, one-frame cap and no decals in order. The precision suite reverses order on the second pass. Score its soak captures with `material-score.mjs` and the decal-aware reference. The general bounce scorer still uses the historical sparse reference. The motion suite compares dark and lit throws. The contact suite runs the four mixed-light controls. Add `&motionScale=32` to the fine grazing query for the combined test. The grazing suite uses depth tiles throughout. Remove `depthTiles` for the isolated edge comparison. Change `denseSun=6` to `denseSun=8` for the largest shadow map. Profiling data attached to diagnostic readbacks is unsuitable for release timing.
