# Light and shadow at launch in Sponza

GI based on e35d6e26 with Denoiser 45f9893. Apple M5 Pro, Chrome 159, 1920 × 1080 render targets in a 720p headless viewport. All runs used the GPU lock. Other work on the machine made some timing blocks much slower than others. The Windows results on the earlier decay branch are independent evidence of the symptom. They predate this experiment.

[Try the corrected throw on the local lab server](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&adaptive&rays=52000&fraction=0.0625&guide&multi&capacity=7&shadows=57600&indirectMotion&surface&lists&period=1&stable&reach=5&fine=wide&motionScale=32&uniformWeight=.5&probeFrames=18&transmission&arrivalShadows). The sun filter is a separate option. Right-click the floor to aim a ball.

## What the throw measures

The earlier [lifetime study](LIFETIMES.md) explicitly samples seven spheres with a 57,600 shadow-ray ceiling and 49,728 probe rays. Keep its 32-frame world window, 18-frame probe window, wide sums and GI-1 motion limit. The seventh sphere appears on frame 0. It adds light while blocking some of the original six sources. On frame 1 it is already moving away from the left curtain.

The CPU comparison samples 4,158 camera-visible points per curtain using the same three-pixel stride and projection as the lab. Each point gets 64 solid-angle samples per source with expected alpha transmission. Test each stationary connection against the thrown sphere as its position changes. The reference measures direct incident irradiance. It omits display mapping, later bounces and the sun. Analytic spheres, finite sampling, texture filtering, bias and geometric normals can differ from the GPU. Reversal is the smaller of two opposite consecutive changes, summed over receivers and divided by their current total brightness.

## Blended surfaces

Previously an explicit shadow sample passing through blended material used a frame-dependent random decision. That decision can change even while the light and receiver stay still. Temporally averaging binary results during a warm start leaves a new source exposed to the first draw.

The opt-in `emitterLighting.shadowTransmission` uses `giTraceTransmission` on supported ray backends. It multiplies one minus alpha over the same shadow segment. Opaque blockers still terminate traversal. This costs no extra shadow rays. It can visit more layers along one ray. It retains cutouts and backface rules, applies to sphere and triangle emitters and leaves the stochastic rule in ordinary hit and shadow queries intact. This models alpha coverage only. It does not model colored glass, refraction or correlated coverage between layers.

Removing the dirt decals from the ray scene reduced the right direct reversal dramatically, to 0.024%. Deterministic transmission reached 0.026% with the decals in place. Setting visibility history to zero instead caused 12.53% and 3.37% direct reversals on the two curtains. Resetting an entire touched region also failed to correct the left launch spike.

## A new ball also blocks light

With the seventh ball dark, the left curtain's measured background from the other six lights was 0.020796 before launch and 0.020801 on arrival. The shadow appeared on later frames. With no visibility history, direct light still dropped abruptly on the second frame. This implicates visibility at registration as well as history. It does not isolate a specific BVH build step.

For opaque sphere sources, `emitterLighting.arrivalShadows` uses a spare 32-bit mask in the reuse uniform to flag registered spheres with geometry changes lacking a movement distance. On that frame it intersects each existing shadow segment with those spheres. It skips the sampled source, clamps intersection to the segment and discards stale visibility only where the new sphere blocks that segment. This requires `visibilityPeriod: 1`, an accurate radius and a receiver outside the sphere. A mesh light can receive a corrected visibility result, but arbitrary meshes do not act as analytic blockers. No extra BVH rays or history allocation. Sphere geometry is an approximation to the tessellated ball.

With both options, dark-control background fell from 0.020707 to 0.016700 at arrival, a 19.35% decrease. CPU predicts 0.023788 to 0.019370, or 18.57%. This changes real energy on the first frame. Avoid interpreting a reduced reversal by itself as a win.

## Results

All reversal columns below are percentages. The CPU row compares only direct light. Display includes materials, sunlight, GI and tone mapping. The later window starts on frame 2. The impact window includes frames 53–62.

| Receiver and policy | Direct frame 1 | Display frame 1 | Later mean | Worst later 10 | Impact mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left CPU | 0.724 | — | — | — | — |
| Left control | 1.109 | 0.999 | 0.052 | 0.072 | 0.053 |
| Left transmission | 0.982 | 0.781 | 0.025 | 0.046 | 0.017 |
| Left transmission + arrival | 0.601 | 0.307 | 0.026 | 0.047 | 0.019 |
| Right CPU | 0.040 | — | — | — | — |
| Right control | 0.311 | 0.313 | 0.076 | 0.087 | 0.076 |
| Right transmission | 0.026 | 0.037 | 0.024 | 0.035 | 0.024 |
| Right transmission + arrival | 0.026 | 0.019 | 0.025 | 0.035 | 0.025 |

Transmission alone changed average display brightness over the throw by less than 0.2% on both curtains. The pre-arrival irradiance on the GPU was already about 13–15% below CPU. With both options the left direct arrival was 0.042305 against 0.046692 CPU. Right was 0.024982 against 0.028758. The corrected left launch is darker than the control. The control had compensated for its dark starting point by missing the new shadow. Across 120 frames, mean display brightness with both options changed −0.82% left and −0.11% right. The maximum display reversal on the right moved to frame 96 at 0.068%. The dark throw's frame-1 display reversal rose from 0.091% to 0.220% left. This is a remaining tradeoff.

Switching to the existing shading-normal option in a separate trial brought the direct arrival up to 0.045545 and 0.027347, with frame-1 display reversals of 0.337% and 0.034%. This is promising for brightness, but normals can introduce horizon leaks. Keep the geometric option for the main comparison pending occlusion tests.

The parked, matched dark-control test measures the filtered indirect change with explicit light removed. With both options on, the dim case gave half-rise / half-decay of 11/15, 14/18 and 14/15 frames on left, right and floor. The bright case gave 12/15, 14/18 and 14/15. Ending total brightness drift ranged from −0.8% to +1.94%. The right curtain still retained about 25% of the bright paired change in the last 20 frames of the 120-frame removal period. Half-decay captures the initial response only. The light is already registered in this test, so the arrival check only matters during setup.

## Moving sunlight

At (1096,776), frame 174, moving geometry covers a different portion of the shadow footprint even though the center stays blocked. At (1032,656), frame 315, a small real coverage dip near black becomes a large display change. Doubling resolution with an exact constant-area box improved the first point but produced 24–33 display-level reversals at the second. We rejected that approach.

The optional lab `softSun` uses a spatial Gaussian. The default standard deviation matches the nominal box spread before truncation. The original 4096² map uses 64 bilinear comparisons per pixel instead of 16. There is no extra temporal history. This changes the penumbra, adds raster work and is separate from the cache implementation.

| Capture | Control peak / events | Soft sun only | Soft sun + transmission |
| --- | ---: | ---: | ---: |
| 32 lights, 120–179 | 12.86 / 21 | 9.93 / 19 | 9.93 / 20 |
| 32 lights, 300–359 | 7.86 / 4 | 7.86 / 2 | 7.50 / 3 |
| 16 lights, 300–359 | 5.83 / 3 | 6.00 / 3 | 5.83 / 2 |

These are clear-pixel peak reversals in display levels and sample events above five levels. The wider `softSun=.75` reduced the early peak to 7.41 but increased late 16-light events to five. With both fixes the 16-light tile peak rose to 0.443% from 0.423%. Keep these settings experimental.

## Frame pacing

A 900-frame moving-camera block with 32 lights measured 60 fps on each run and zero intervals above 20 ms. In control / transmission / transmission plus soft sun / control order, callback p95 was 17.4 / 16.9 / 17.3 / 16.8 ms. GI means were 8.28 / 8.23 / 8.25 / 8.08 ms. The sun filter runs outside those GI timestamps. In an earlier loaded block both control and soft sun were near 51 fps. The shared GPU lock coordinates these scripts, but other workloads can still interfere. These measurements do not establish a speedup, sustained 60 fps or strict 16.67 ms delivery.

The separate 120-frame throw ran at 60 fps with 17.3 / 17.1 ms p95 for control / both fixes and 5.98 / 5.17 ms mean GI. A final 900-frame rail with transmission, arrival shadows and soft sun together ran at 60.0 fps with 17.5 ms p95 and 8.02 ms mean GI. No interval above 20 ms or hidden frame in that group. These are short individual runs, with headless callback timing rather than presentation timestamps.

## Reproduction

Use this checkout with the [asset and server instructions](COOLED.md), keeping Denoiser at 45f9893. The comparison branch `codex/gi-windows-lifetimes` contains the pre-fix measurements and tools. To run the new gates use the revision containing this file. From the GI directory run the following, with a fresh output directory per command.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
AUDIT_GATE=launch node tools/audit/decay.mjs throw dark timed
AUDIT_GATE=launch node tools/audit/decay.mjs early spikes rail
AUDIT_GATE=launchResponse node tools/audit/decay.mjs mixed bright
node tools/audit/launch-score.mjs path/to/raw/{001,002,003}.json
node tools/audit/throw-bounces.mjs path/to/raw/003.json 64 --flash --decals
node --test tools/audit/launch-check.mjs tools/audit/sun-probe-check.mjs
```

The first three throw files are the control, transmission and both options. Use the lit recording for the CPU reference. The rail and fixed-view stress arms replace the arrival check with the optional sun filter. These scenes already have all lights present. The matched response gate uses the control and both options. Set `AUDIT_REPEATS=2` to reverse order on a second pass. No production defaults changed.
