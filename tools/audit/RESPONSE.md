# Sponza emission, dark controls and frame pacing

December 17, 2026 · M5 Pro · Chrome 159 · 1920 × 1080. GI renderer 8031c24c and Denoiser 45f9893 with the lab in this branch. Some early captures used the same settings on d0659409 with the diagnostics under development. Keep all new options experimental. The [previous Windows results](WINDOWS-DECAY.md) use earlier code.

## What the seventh light contributes

The fastest gate causes a repeatable loss of steady light on the floor. Keep the 3× whole-probe test as the comparison point. Do not promote 1.5× on the strength of its apparent decay alone.

The six background balls are stationary. Ball seven enters at frame 0 and leaves at 120. Each paired trial repeats the geometry with zero emission on ball seven, preserving the motion notifications. The scorer checks the camera, transforms, geometry bounds, frame IDs, receiver region counts and history reset state. It verifies the direct witness and subtracts the dark replay's patch mean at each frame before finding three consecutive samples across the midpoint. These independent runs estimate an incremental response. The subtraction includes nonlinear changes in cache decisions. A dark ball still occludes light.

Filtered indirect. L/R/F are the left curtain, right curtain and floor. Times are frames. Dark drift is the change on the **floor** in the zero-emission replay between the 40-frame pre-event mean and the final 20 frames after removal. Remaining is the paired floor residual over those last 20 frames relative to the paired light change. One pair per condition.

| Background intensity | Probe ratio | Half-decay L/R/F | Floor half-rise | Dark drift | Remaining |
|---:|---:|---:|---:|---:|---:|
| 0.02 | 3× | 16 / 19 / 32 | 35 | −0.1% | 14.7% |
| 0.02 | 2× | 14 / 16 / 22 | 35 | −2.2% | 12.5% |
| 0.02 | 1.5× | 13 / 15 / 16 | 34 | −5.6% | 10.2% |
| 0.05 | 3× | 18 / 22 / 43 | 43 | −0.3% | 17.7% |
| 0.05 | 1.5× | 14 / 15 / 17 | 31 | −5.7% | 10.2% |
| 0.10 | 3× | 20 / 21 / 53 | 47 | +0.1% | 18.2% |
| 0.10 | 2× | 17 / 17 / 40 | 45 | −2.9% | 20.0% |
| 0.10 | 1.5× | 16 / 16 / 25 | 30 | −5.6% | 14.3% |

With 0.10 background and 1.5× the lit-only test reported 16 frames on the floor. Attributing all that darkening to the departing light would overstate responsiveness. Both ratios also show substantial dark-control drift on the curtains, about −10% to −18%. Separate physical occlusion, ongoing convergence and history bias before interpreting that as a rendering error.

A 12-frame window instead of 32 at 1.5× reduced floor drift to −2.3% / −2.6% on the dim and bright fixtures. Floor decay stayed at 16 / 23. Bright curtain decay worsened to 26 / 33. This test shortens both SHaRC and probe eligibility. A useful next control would keep the world window long while limiting how long a probe can repeatedly act on the same evidence.

## Where to intervene

- The original 0.02 mixed-light replay crossed a shared raw midpoint on the floor at 17 frames raw, 20 in GI-1 short history and 27 after filtering. A stronger local history correction reached 22 but increased absolute filtered reversal by about 6% on both lit and dark moving floors. We kept the short-history diagnostic and set aside the filter change.
- Holding the per-direction threshold at 3× and requiring six votes, changing the whole-probe ratio from 3× to 1.5× took the lit-only floor half-decay from 30 to 15. Lowering only the per-direction threshold left it at 30. A longer 360-frame hold gave 34 to 15. The long-hold floor plateau differed by less than 1%, while right curtain half-rise went from 46 to 56. These are single-arm plateau crossings before dark subtraction.
- The occluded room retained zero direct light at the receiver. Filtered rise/decay went from 41/25 to 41/24. Adding `shortLevels=3&lookupGuard=expiry&priority=4` to 1.5× produced 32/20. This changes cell occupancy and can launch extra paths. The small room cannot establish a speedup in Sponza.
- The optional SHaRC guards preserve the first hit's original dominant normal bin across packing and check for imminent expiry before skipping a path. Short segments can use up to three finer levels without relaxing the segment-length test. These controls are independent of the normal comparison runs.

## Flicker

At (1136, 440) and (1216, 424), a neighboring silhouette reduced a valid sphere visibility weight from near one to 1/64. The second sphere stayed 99.9% visible. In experimental grazing mode, keep at least 3/8 weight for an analytic sphere tap that passes the existing reuse checks. Mesh weights and ray count stay unchanged. The two reversals fell from 12.20 to 1.49 and 9.30 to 2.36 display levels. Across the two 32-light windows, the isolated comparison counted 26 to 21 and 10 to 4 clear-pixel events above five levels. Some new events appeared elsewhere. The sun shadow at (1096, 776) on frame 174 still reaches 12.86.

With this fix enabled in both arms, 3× versus 1.5× produced 20 versus 23 early events and four each late. Late peak tile reversal was 0.330% versus 0.347%. The 16-light 1.5× late guard had four events and peak 6.33. These windows sample every eighth pixel outside projected light footprints. They cannot certify an absence of visible boiling.

On the daylight throw, absolute filtered floor reversal in millionths of linear luminance was 274.3 / 273.3 for the dark / lit pair at 3× and 273.2 / 272.7 at 1.5×. Lit display reversal on the two curtains was 0.090% / 0.100% and 0.087% / 0.098% respectively.

## Pacing

32 moving spheres and meshes, 49,728 probe ray ceiling, 115,200 shadow ray ceiling, guided 1/16 base updates. Both arms use depth tiles, late emitter drawing, 4096 sun map, grazing weights, fine sums and displacement-limited GI-1 resets. Each run measures 900 callbacks, with two missing GI timestamps. No interval exceeded 20 ms. Times in milliseconds.

| Gate | FPS | Callback p95 | Animation timestamp p95 | Mean profiled GI |
|---:|---:|---:|---:|---:|
| 3× | 60.00 | 18.5 | — | 8.07 |
| 1.5× | 60.01 | 18.6 | — | 7.95 |
| 1.5× | 60.00 | 18.5 | — | 8.05 |
| 3× | 60.00 | 17.1 | — | 8.14 |
| 3× | 60.00 | 17.3 | 16.7 | 8.21 |
| 1.5× | 60.00 | 17.4 | 16.7 | 8.25 |

Browser animation timestamp gaps peaked at 16.8 ms on both instrumented passes. Callback intervals differed from the timeline by up to 0.9 ms at p95. Neither clock measures actual presentation. Other work on the machine and [earlier slow runs](TRANSPORT.md) limit generalization. There is no convincing gate speed advantage. The Windows runner now compares separately cooled early and late sections and rejects missing telemetry, hidden tabs, unmatched workloads and invalid clock windows.

## Reproduce

Use the [matching checkouts and setup](COOLED.md). From GI with the local examples server running, use a fresh directory for each run.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
out=bench/results/incoming/response-$(date +%s)
AUDIT_GATE=paired AUDIT_OUTPUT="$out/pairs" node tools/audit/decay.mjs mixed medium bright
AUDIT_GATE=response AUDIT_OUTPUT="$out/steps" node tools/audit/decay.mjs mixed long park room dark throw
AUDIT_GATE=response AUDIT_OUTPUT="$out/flashes" node tools/audit/decay.mjs early spikes
AUDIT_GATE=response AUDIT_REPEATS=2 AUDIT_OUTPUT="$out/timing" node tools/audit/decay.mjs rail
node tools/audit/rail-pacing.mjs "$out/timing/raw"
node tools/audit/response-score.mjs "$out/steps/raw/001.json"
node tools/audit/paired-response.mjs "$out/pairs/raw/001.json" "$out/pairs/raw/002.json"
```

The paired suite runs three ratios including 2× at all background powers. The response suite uses 3× and 1.5×. Use `AUDIT_GATE=lookup` to isolate the expiry check and finer cells at 3×. For the room combination append `&shortLevels=3&lookupGuard=expiry&priority=4` to the 1.5× room query using `run.mjs`. Profile only the dedicated timing runs. Keep the instrumented step and flash runs for quality.
