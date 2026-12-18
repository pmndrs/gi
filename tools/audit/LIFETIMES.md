# Independent updates for SHaRC and screen probes

December 18, 2026. GI based on 135f28a6 with Denoiser 45f9893. Chrome 159 headless on an Apple M5 Pro, 1920 × 1080. These are experiments. Existing presets, shadow filters and the Windows comparison branches are unchanged.

## What to try

[Open the seven-light candidate in Sponza](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&adaptive&rays=52000&fraction=0.0625&guide&multi&capacity=7&shadows=57600&indirectMotion&surface&lists&period=1&stable&reach=5&fine=wide&motionScale=32&uniformWeight=.5&probeFrames=18) on the local audit server at port 5197. Throw another sphere and watch the sampled and hit-only counts. Right-click the floor to aim a throw. The first seven sources fit the direct-light table. Later sources can overflow to ray hits.

Use the SHaRC path with all seven emitters registered for direct lighting. In the lab that means a table with seven slots, 57,600 shadow rays, a 52,000 probe-ray request (49,728 actual maximum), guided sampling and a 1/16 refresh fraction. Configure before prepare, with probe change resets enabled, a positive receiver radius and running-mean probe blending.

```ts
settings.separateEmitterMotion = true;
settings.denoiserMotionScale = 32;
settings.fineProbeSums = 'wide';
settings.emitterMotionWindow = { reach: 5, frames: 32 };
settings.emitterDirectionGate = { frames: 18, uniformWeight: 0.5 };
```

SHaRC keeps both endpoints eligible for 32 frames including each move. Screen probes use a separate window expanded by up to six times the displacement and bounded by the same reach. Inside it, a refreshed probe takes one jittered draw per angular cell using the existing ray allocation. Each reached cell gets at least 50% fresh RGB. Its hit distance and history count follow the existing rules. Unreached bins keep their normal history handling. Outside the window guiding continues as before. This does not force extra probe visits or guarantee a visit in either window. Overlapping footprints and finite box capacity still matter.

Omit `frames` on the gate for the shared lifetime. Omit `uniformWeight` for directional votes. The uniform mode replaces the votes and needs the running-mean blend for its RGB weight. `fineProbeSums: true` keeps 16 fractional bits. The optional wide accumulation uses 24, splitting a single large contribution into low and high words before conversion to integers. This preserves the smallest representable half input in the fixed-point sum without saturating bright samples or hit distances. Final rounding to float and subsequent storage still apply.

## Measured response

The seventh sphere arrives at frame 0 and leaves at 120. Six background sources stay on. Subtract a dark replay with matching geometry, light registration, motion boxes and resets. The scorer verifies both window expirations, the explicit source count, overflow and the arrival and disappearance of the direct signal. The table reports filtered indirect half-rise / half-decay in rendered frames. Each crossing requires three consecutive frames beyond the midpoint between the pre-event mean and the final 20 lit frames. Separate captures can follow different sampling histories. The subtraction estimates the effect of the light and includes changes in the estimators.

| Background | Explicit lights | Probe policy | Left | Right | Floor |
| --- | ---: | --- | ---: | ---: | ---: |
| 0.10 | 1 | 3×, 6 votes, 32 frames | 36/20 | 26/21 | 47/53 |
| 0.10 | 1 | 50%, 18 frames | 13/17 | 17/18 | 21/18 |
| 0.10 | 7 | 3×, 6 votes, 32 frames | 40/16 | 29/19 | 28/16 |
| 0.10 | 7 | 50%, 18 frames | 11/15 | 15/19 | 13/15 |
| 0.10 | 7 | Same, repeat | 11/15 | 14/18 | 13/15 |
| 0.05 | 7 | 50%, 18 frames | 12/15 | 13/19 | 14/15 |
| 0.02 | 7 | 50%, 18 frames | 12/15 | 13/17 | 13/15 |
| 0.10 | 7 | 65%, 16 frames, 50% world weight | 10/11 | 11/13 | 11/13 |
| 0.10 | 7 | 50%, 18 frames, wide | 11/15 | 14/18 | 13/15 |
| 0.05 | 7 | 50%, 18 frames, wide | 11/15 | 13/19 | 13/16 |
| 0.02 | 7 | 50%, 18 frames, wide | 11/15 | 13/18 | 13/15 |
| 0.10 | 7 | 50%, 24 frames, wide | 12/14 | 14/19 | 14/15 |
| 0.02 | 7 | 50%, 24 frames, wide | 12/15 | 13/18 | 14/15 |

The large floor improvement comes partly from separating direct light. With only ball seven handled explicitly, the other six lights reach the indirect buffer through ray hits. With all seven explicit, their direct samples share the same shadow budget at a coarser pitch. The floor before arrival went from about 0.00505 to 0.00272 against a [CPU estimate of 0.002677](DARK-CONTROL.md). The curtains still started about 12–13% below the reference at 0.10. Temporal stability alone cannot establish brightness accuracy.

### Brightness and persistence

To check for accidental darkening, compare the last 20 frames of each dark control to the 40 frames before arrival. Include the explicit direct contribution on both sides. During the parked interval the dark sphere physically shadows the left curtain by about 17%. The hidden and removed geometries have the same physical target.

- At 0.10 and 0.05 the 18-frame policy with 16 fractional bits ended within 0.5% of the initial total on all patches. At 0.02 the left curtain lost 6.4% of total light and 30.8% of indirect light. The raw indirect loss was already 30.4%. Extending the probe lifetime to 32 or the world lifetime to 48 did not recover that energy.
- With 24 fractional bits at 0.02 the left curtain ended +0.5%, the right +3.4% and the floor +0.4%. On the left the raw indirect change was +1.5% and filtered +2.8%. In the same batch the 16-bit control lost 7.2% total and 34.4% filtered indirect on the left. Precision is implicated, though the right curtain now shows +19.8% filtered indirect. At 0.05 and 0.10 total changes stayed within 0.6%. Extending the wide probe window to 24 frames increased the dim right drift to +4.6% without reducing its 18-frame half-decay.
- Half-decay is an early milestone. In the 0.10 run with 16 fractional bits, the right curtain retained 26.3% of the paired change over the last 20 frames after removal, versus 17.5% with votes. Extending the 50% policy to 32 probe frames cut that to 20.8%. The 65% variant was fast but cost both dim curtains over 6% of their starting brightness.
- Merely shortening voted updates was unreliable. With one explicit light at 0.10 and 1.5×, shortening the window from 32 to 12 to 6 frames changed right-curtain decay from 16 to 48 to 70 frames. An experimental vote excluding the cell being judged still lost 6.6% of floor brightness with uniform sampling. It was discarded.

## Motion, flashes and performance

With the 18-frame policy and 16 fractional bits, explicitly sampling all seven lights reduced average absolute floor reversal on the daylight throw from 107 to 9 millionths in display units. The filtered indirect value fell from 278 to 10 millionths, partly because direct light left that buffer. The peak left-curtain display reversal increased from 0.422% to 0.998%. It happened at frame 1, where direct light rose from 0.02080 to 0.04694 and fell to 0.04644. Filtered indirect reversal was only 0.042%. Raising the shadow budget to 96,000, 115,200 and 160,000 gave peaks of 0.801%, 0.852% and 0.817%. The larger budgets did not remove this early flash.

The wide 18-frame throw measured 0.984% peak left reversal. The corresponding 32-light replay had 24 early and 4 late clear-pixel events above five display levels, with peaks of 12.86 and 7.86 levels. At pixel (1096, 776), frames 173–175, the central sun ray stays blocked by octahedron 21. Incoming GI declines smoothly from 0.582 to 0.573 to 0.563 while display levels jump 161 → 178 → 165. Modeling the sun filter gives 10.50 → 25.00 → 13.57% visibility against 13.94 → 20.04 → 16.24% for a 64 × 64 geometric footprint. That is a real change amplified by shadow sampling. The model omits raster edge rules and secondary static blockers. Alternative filter weights made the peak worse and rotating the shadow camera moved flashes elsewhere. Neither change shipped.

Four 900-frame moving-camera runs with 32 emitters and a 115,200 shadow-ray budget used vote / uniform / uniform / vote order. GI means were 8.13 / 8.17 / 8.15 / 8.26 ms. All averaged 60 fps, with callback p95 of 17.5 / 17.0 / 16.8 / 17.1 ms and no intervals over 20 ms. The two 120-frame throws measured 5.36 and 5.47 ms GI. Other GPU work was possible. These are callback intervals on this Mac, using a 1080p render target in a 720p headless viewport. There are no presentation timestamps or Windows results for these changes. Every rail p95 exceeded a strict 16.67 ms deadline.

A second set of 900-frame rails held the 18-frame policy fixed and reversed precision order. With 16 / 24 / 24 / 16 fractional bits the GI means were 8.15 / 8.08 / 8.05 / 8.15 ms, callback p95 was 17.8 / 17.6 / 18.5 / 18.5 ms, and all averaged 60 fps with zero intervals over 20 ms. The wide 120-frame throw measured 5.42 ms GI and 16.8 ms p95. This is evidence of similar cost, too few runs for a speedup claim. In the bright wide replay the right curtain still retained 24.9% of its paired change in the final 20 frames.

The blocked room remains a separate stress case. The 18-frame candidate at 16 fractional bits measured 33/29. Adding `shortLevels=3`, `lookupGuard=expiry` and `priority=4` gave 22/19 and about 85% of the CPU brightness. Raising world weight to 0.5 gave 24/17. Prioritizing stale cells can add rays. Those combinations are excluded from the camera results.

## Reproduce

Use this GI revision with Denoiser 45f9893. Follow the [asset and server setup](COOLED.md) using this GI checkout. The older Windows branch lacks the new gates. From the GI root, each command creates a separate results directory.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
AUDIT_GATE=lifetimes node tools/audit/decay.mjs bright
AUDIT_GATE=seven node tools/audit/decay.mjs mixed medium bright
AUDIT_GATE=persistence node tools/audit/decay.mjs mixed bright
AUDIT_GATE=wide node tools/audit/decay.mjs mixed medium bright
AUDIT_GATE=motion7 node tools/audit/decay.mjs throw dark timed early spikes room
AUDIT_GATE=motion7 AUDIT_THROW_SHADOWS=96000 node tools/audit/decay.mjs throw timed
AUDIT_GATE=wideMotion node tools/audit/decay.mjs throw dark timed early spikes
AUDIT_GATE=wideMotion AUDIT_REPEATS=2 node tools/audit/decay.mjs rail
node tools/audit/check-silhouette.mjs --static --sun=1096,776,174 path/to/spikes.json
node --test tools/audit/response-check.mjs tools/audit/sun-probe-check.mjs
```

Use the dedicated timed and rail cases for performance. The capture runs read back diagnostic layers. The 32-light rails stress multiple moving spheres and meshes. Their timings do not establish the seven-light response on every shape or guarantee flicker-free presentation. Before changing defaults, repeat with presentation capture on both platforms, compare the long residual against the CPU reference and inspect the direct-light transition separately from probe history.

### Replay the daylight comparison

Both recordings have 60 quiet frames and 120 throw frames, with lossless crops of both curtains. These are normalized display reversals in the recorded pair. Both curtain peaks occur on frame 1 and the floor peaks on frame 96. The worst curtain reversals roughly doubled even though the average fell. This remains a blocker for enabling the candidate by default.

| Receiver | Earlier mean | Candidate mean | Earlier peak | Candidate peak |
| --- | ---: | ---: | ---: | ---: |
| Left curtain | 0.086% | 0.060% | 0.479% | 0.999% |
| Right curtain | 0.094% | 0.079% | 0.159% | 0.313% |
| Floor | 0.110% | 0.013% | 0.282% | 0.307% |

This pair compares the complete policies including the change in direct sampling. Use the paired controls above to isolate individual effects. The inspector starts on the candidate. Select Display for reversal maps and use Swap to switch recordings.

```sh
out="bench/results/incoming/curtain-pair-$(date +%s)"
AUDIT_SHORT_NAMES=1 AUDIT_OUTPUT="$out" node tools/audit/run.mjs \
  'method=realtime&merged&map&h=1080&local=1&directional&adaptive&rays=52000&fraction=0.0625&lab=lit&guide&multi&seventh&capacity=1&shadows=57600&indirectMotion&surface&lists&period=1&matchMotion&stable&reach=5&fast=3&votes=6&secondary&fine&motionScale=32&crops' \
  'method=realtime&merged&map&h=1080&local=1&directional&adaptive&rays=52000&fraction=0.0625&lab=lit&guide&multi&capacity=7&shadows=57600&indirectMotion&surface&lists&period=1&matchMotion&stable&reach=5&fast=3&votes=6&secondary&fine=wide&motionScale=32&uniformWeight=.5&probeFrames=18&crops'
node tools/audit/offline.mjs "$out/001.json" "$out/002.json" "$out/comparison.html"
```
