# Sponza shadow samples and frame pacing

[Try the candidate](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&period=1&stable&sunFilter=3&reach=5&fast=3&votes=6&drawLast&denseSun&corners) · [Previous controls](STABILITY.md) · [Windows baseline](WINDOWS.md)

Chrome 159 on M5 Pro, Apple Metal, 1920 × 1080. GI base 67f86871 and Denoiser d47cc9e. No change to defaults. The fixed-view scene has 32 moving sources, a 52k probe budget, a 1/16 world update share and up to 115,200 shadow rays. Both arms render opaque emitters last. The tests exclude projected emitter silhouettes across each three-frame comparison. Scores count local luminance reversals above five display levels on an eight-pixel grid. A reversal can also be real motion.

## A stationary curtain pixel can depend on a moving shadow sample

At (1184, 408), the center ray stays on curtain face 5291. With the same geometry and only the torus in lane 9 emitting explicitly, the direct output reproduces two flashes. In the spheres-only control the first spike vanishes. The light grid has 24-pixel spacing. One of the four torus samples for that pixel is at (1183, 399). The CPU sees moving icosahedron 19 at this sample on frame 139 and cloth on 140. On 148 it still sees cloth and on 149 the icosahedron. On both boundary frames the pixels immediately above and to the right see the closer object. The trace reconstructs a normal using those neighbors.

| Isolated torus, linear red | 139 | 140 | 141 | 147 | 148 | 149 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | .127 | .027 | .025 | .112 | 0 |
| Three-sample reveal ramp | 0 | .008 | .003 | .025 | .112 | 0 |
| Corner weights | 0 | .008 | .027 | .025 | .007 | 0 |

A temporary reveal ramp suppressed the first spike and delayed the useful signal. It missed the second spike. The retained experiment, `emitterLighting.cornerWeights` with `surfaceWeights`, uses only current-frame depth. When both axes have a much closer neighbor, reduce the sample’s interpolation weight smoothly between 2% and 10% relative separation. At full separation it has 1/64 weight. The existing minimum denominator limits amplification. This costs four depth reads per active sample before compiler optimization, with no new history or traced rays. It can darken genuine light at thin edges. The experiment localizes the problem to a sample footprint but does not identify the exact erroneous normal or establish the physically correct intensity.

## The floor has a different cause

At (1224, 792) the floor stays on face 174. A geometric ray to the sun crosses the same icosahedron throughout frames 152–154. The stock radius-three shadow filter gives 101.85 → 63.49 → 112.77 displayed luma. Removing only moving raster shadow casters gives 186.13 on all three frames. A 4 × 4 grid of hardware PCF comparisons at the original radius gives 131.63 → 124.70 → 138.63. These are separate sun-only controls, with GI still enabled. The CPU check omits shadow bias, transparency and the filter footprint.

The lab option `denseSun` with `sunFilter=3` preserves moving shadows and softens them. In the first independent early capture the largest floor reversal fell from 38.35 to 12.86 levels and the count over five went from seven to six. In the late window the count went from five to zero. The brightest early curtain flash persisted in that control.

## Combined comparison

| Window | Setting | Events above 5 | Peak levels | Peak display tile | p99 display tile | Peak irradiance tile |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 120–179 | Control | 28 | 38.35 | .343% | .108% | 1.063% |
| 120–179 | Both | 25 | 12.86 | .336% | .111% | 1.207% |
| 300–359 | Control | 17 | 17.76 | .374% | .106% | .995% |
| 300–359 | Both | 13 | 16.54 | .357% | .113% | .970% |

With all lights active, the curtain’s displayed luma at frames 139–141 changed from 18.0 → 48.3 → 25.5 to 18.3 → 20.3 → 26.2. At frames 147–149 it changed from 27.3 → 46.5 → 20.4 to 27.3 → 22.3 → 20.4. Both isolated reversals disappeared. This is a local improvement. The display tile p99 got slightly worse in both windows, and early peak irradiance reversal increased. The late peak on the column at (784, 488), frame 328, remains. Mean displayed luma increased by about 0.3%. Check other camera paths and actual brightness at thin edges before adopting either change.

### 900-frame camera path in both orders

| Order | fps | GI mean ms | Interval p95 ms | Over 20 ms | Worst 60-frame mean ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 59.27 | 9.29 | 18.8 | 21 | 18.86 |
| Both | 52.77 | 12.24 | 22.1 | 252 | 20.86 |
| Both | 57.45 | 10.61 | 20.4 | 63 | 20.26 |
| Control | 45.55 | 14.35 | 30.5 | 581 | 29.42 |

The first pair favored control, the second favored the candidate. No hidden ticks. All four missed sustained 60 fps. Compared with an earlier 60 fps control, 26–27 of the 28 passes took longer across these four runs, using equal-weight 60-frame blocks. The extra work in TraceEmitters cannot explain the comparable slowdown in the unmodified control.

A follow-up in a slower period recorded 37.22 fps with both options, 41.69 with corner weights alone, 55.90 with the denser sun alone and 43.25 with both off. Each setting ran once. This cannot establish the incremental cost of either option. Include an interleaved comparison with fixed camera segments and a stable reference pass in the next run. The [Windows baseline](WINDOWS.md) predates these changes.

## Frame pacing

Older captures compacted delayed timestamp records, so a GPU array index was not necessarily the camera tick. The new `pacing` switch saves source frame IDs, receipt ticks and page visibility. It samples queue completion every 15 ticks, waiting for those promises only after measurement. The analyzer joins timestamps to the frame that submitted them and leaves missing frames out of GPU means. Intervals cover the whole application loop. GPU time covers profiled GI passes and excludes raster sun costs. Neither measures display scanout.

Across four earlier 900-frame replays with identical settings, 30-frame mean interval variance split into 69.7% between runs, 7.6% shared camera position and 22.7% remainder. This is a descriptive decomposition from a small sample. Mean fps ranged from 35.84 to 60.01. Every one of 28 passes cost more on the slowest run. The largest increases were ResolveEmitters (+2.14 ms), GI-1 reprojection (+0.86), TraceEmitters (+0.56) and probe interpolation (+0.55). This makes emitter resolve a useful optimization target, but it doesn't explain the global swings.

A new visible-tab run at 54.91 fps captured a transition within one replay.

| Ticks | Mean interval | CPU | GI GPU | Submission to callback | Timestamp arrival |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–59 | 20.90 ms | 4.75 ms | 13.85 ms | 80.05 ms | 4.97 frames |
| 480–539 | 16.67 ms | 3.67 ms | 8.41 ms | 13.33 ms | 2.00 frames |

The completion delay includes earlier queued work and JavaScript scheduling. The concurrent GPU timestamp increase supports GPU pressure during slow periods. We lack synchronized clock and competing workload data to distinguish power management, contention and other causes. Compare worst rolling 60-frame intervals alongside individual p95. A few long callbacks can be followed by short ones.

## Reflected light

A separate parked-ball test measures only filtered indirect light against a 64-path CPU estimate. The GPU uses the same 48 × 32 pixel centers per patch, with a dark baseline subtracted. The CPU assigns the material at each center. The last 20 observations through frame 119 are consecutive. Later observations are five frames apart. Surface labels and a finite two-bounce reference are approximations.

| Receiver | Share of patch reference | At frame 119 | At frame 715 | Repeat at 715 | Probe filter off at 715 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left fabric | 88.6% | 77.1% | 101.8% | 100.5% | 102.8% |
| Right fabric | 55.7% | 62.0% | 85.8% | 86.3% | 87.2% |
| Right column heads | 27.5% | 49.1% | 60.3% | 60.9% | 60.4% |
| Floor | 100% | 71.7% | 84.5% | 84.7% | 86.1% |

The right rectangle is a poor proxy for fabric. The column heads alone account for about 11 percentage points of missing patch energy at frame 715. Disabling spatial probe filtering left that deficit nearly unchanged. Inspect fresh estimates, world lookup and probe interpolation at those same points before increasing gain or reducing history.

Separate single-run controls at equal ray budget compared whole-patch means with the dense CPU estimate. On the right, uniform guiding improved final energy from 75.7% to 78.8%, dropping the level threshold to four gave 79.4%, and eight history visits gave 78.2%. All three increased filtered one-frame reversal over frames 60–119 from 0.104% to 0.120%, 0.130% and 0.112%, respectively. These are linear indirect measurements. Keep the existing guiding, level threshold and history defaults.

## Reproduce

Use the local assets and the Denoiser source setup from [the Windows runbook](WINDOWS.md) with this GI checkout. Start the examples server on 5197. From the GI root, with a fresh output directory per command, run the following in a POSIX shell.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
out=bench/results/incoming/recheck-$(date +%s)
AUDIT_OUTPUT=$out/time AUDIT_GATE=stability AUDIT_REPEATS=2 node tools/audit/decay.mjs rail
node tools/audit/rail-pacing.mjs "$out/time/raw" > "$out/pacing.json"
AUDIT_OUTPUT=$out/quality AUDIT_GATE=stability node tools/audit/decay.mjs early spikes
node tools/audit/check-silhouette.mjs --static --tap=9,1184,408,140 "$out/quality/raw/001.json" > "$out/enter.json"
node tools/audit/check-silhouette.mjs --static --tap=9,1184,408,148 "$out/quality/raw/001.json" > "$out/leave.json"
AUDIT_OUTPUT=$out/hold AUDIT_GATE=convergence node tools/audit/decay.mjs soak
node tools/audit/throw-bounces.mjs tools/audit/throw-fixture.json 64 --park > "$out/reference.json"
node tools/audit/material-score.mjs "$out/reference.json" "$out/hold/raw/001.json"
```

For the direct-only control, copy the early control query from the capture, drop `batch`, append `&denseSun&component=9&directSeries` and run it through `node tools/audit/run.mjs` alongside a copy with `&corners`. Do not interpret readback runs as timing tests. Recheck the separate changes and the 32-light rail on other devices before considering defaults.
