# Selective shadow updates and brightness spikes

Sponza, Apple M5 Pro, Chrome 159 on Metal, 1920 × 1080. December 17, 2026.

[Throw a ball](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=80000&multi&indirectMotion&shapes&capacity=12&orbitLights&shadows=115200&fraction=0.125&surface&lists&period=1&stable) · [32 moving lights](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&period=1&stable) · [Only two moving](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=80000&multi&indirectMotion&lights=32&movers=2&shadows=115200&fraction=0.125&surface&lists&period=1&stable)

## Start here

Use `surfaceWeights: true`, `tileLists: true`, `visibilityPeriod: 1` and `stableVisibility: true` with separate emitter motion and a positive receiver radius. The new switch defaults off. In the lab choose **Sample emitters**, **Reuse unchanged paths** and **Stabilize visibility**. The links supply all the other settings. Turn off stabilization to compare.

The first direct-light segment is independent of the SHaRC history. These changes preserve that separation. They do not increase the 115,200 shadow-ray ceiling, change the two-bounce estimator or apply a brightness clamp.

## What changes on a frame

- Strict reuse stores the actual shadow endpoint in the existing per-sample history. The previous light center moves to a per-lane uniform, adding 512 bytes total. Test padded changed blocker boxes against the sampled segment. The previous test expanded the whole segment by the source bounds. Keep the exact source, receiver, normal, frame continuity and stochastic-alpha guards. Periods 2–4 retain their wider test and approximate moving-sphere policy.
- A mesh entirely behind the receiver plane skips face integration. The bound encloses candidate vertices around the packed centroid, so a long narrow lamp is covered even if its equal-area radius is small.
- Mesh taps with negligible projected area now enter the interpolation denominator gradually. A matching pair of binary samples is averaged before the existing two-stage filter. This adds half a frame of nominal delay to changing visibility on a stable path. The current radiance and distance still apply immediately.
- At a steep fold where opposite depth slopes disagree, the resolve can use the pixel’s own shading normal. A geometric horizon check limits the sphere contribution. Tracing still uses the geometric normal. Using the shading normal throughout resolve increased the mean direct error at 147 visible throw samples from 0.00214 to 0.00491 and introduced light on back-facing cloth. The chosen fallback measured 0.00237, with zero direct on the 10 blocked and 23 back-facing samples. The 12 partial samples still have 0.00168 mean absolute error.

## Selective work

With 32 sources, two moving and a fixed camera, the last frame of the 300-frame run had 39,606 inactive pairs. Of 75,594 active pairs, 52,671 reused visibility and 22,923 required fresh evaluation. That is **69.7% reuse**, up from [67.2%](SELECTIVE.md) at the same pose. This count describes one dispatch. Trace time averaged 0.82 ms versus 1.36 ms for forced retracing. Full GI averaged 12.76 versus 12.84 ms in this pair. The full-screen resolve alone cost 3.54 ms. When every source moves, strict mode reuses zero paths.

All 60 SHA-256 comparisons of 1920 × 1080 RGBA16F direct textures matched forced retracing in the separate sparse replay. An attempted optimization that also reused the sampled mesh point on stochastic retraces matched only 59 frames. It was discarded.

## Where the flashes went

After 300 fixed-camera frames, read linear irradiance and canvas luma on an eight-pixel grid for 60 frames. For two successive changes of opposite sign, score the smaller magnitude. Average in 64 × 64 tiles and divide by the signal mean. Exclude tiles that overlap any projected emitter in the window. Compare identical scenes and budgets with the new stabilization off and on.

| Receiver tile metric | 8 off | 8 on | 32 off | 32 on |
| --- | ---: | ---: | ---: | ---: |
| Irradiance maximum | 2.829% | 1.712% | 2.592% | 0.988% |
| Irradiance p99 | 0.333% | 0.149% | 0.467% | 0.220% |
| Display maximum | 0.863% | 0.432% | 1.027% | 0.347% |
| Display p99 | 0.180% | 0.097% | 0.203% | 0.109% |
| Whole-image mean irradiance | 0.10631 | 0.10633 | 0.14007 | 0.13999 |

The new per-pixel check excludes only the pixels inside a projected emitter bound on one of the three frames being compared. This catches faults that a whole-tile mask misses. In 1.83 million eight-light samples, reversals over 0.05 linear units fell from 23 to 3. In 1.80 million 32-light samples they fell from 3 to 1. The maximum eight-light reversal still reached 0.152 on the floor. These scores include genuine changes of lighting.

- **Curtain at (424, 464)** on frames 349–351 stayed on triangle 3146. The original direct term alone dipped from 0.148 to 0.130 and returned to 0.144 in the diagnostic replay. A nearly edge-on mesh tap entered the denominator for one frame. The paired total changed from 0.1670 → 0.1498 → 0.1635 to 0.1674 → 0.1660 → 0.1642.
- **Curtain at (1048, 560)** stayed on triangle 8568. Only the pixel below it saw light 15 on frame 346. Its depth enters the reconstructed normal. Adding five more visibility taps failed to fix the flash and increased resolve time. With the normal fallback the paired total changed from 0.208 → 0.088 → 0.209 to 0.293 → 0.255 → 0.295. The local level also changed substantially. There is no absolute reference for this fold.
- **Floor at (1072, 688)** stayed on triangle 267. With 32 lights, the displayed luma went 132 → 51 → 103 while linear irradiance went 0.368 → 0.367 → 0.366. A diagnostic replay kept the emitters in GI but removed them as raster shadow casters. The display then read 164 → 164 → 164. This points to sun shadows. Disabling shadows is only a control.
- At the 52k budget, increasing the existing five-sample sun PCF radius from one to three texels kept all shadows and changed the same display triplet from 132 → 51 → 103 to 137 → 125 → 119. It softens the sun shadow across the scene. Radius two gave 137 → 102 → 112. The maximum display reversal among eligible pixels still reached about 28 levels elsewhere.

## Timing and response

Each rail has a moving camera, all sources moving and 60 warmup frames. GI timestamps exclude scene rendering, presentation and readback. Pacing uses browser frame intervals. Probe caps of 80k and 52k allocate 76,544 and 49,728 rays respectively. The smaller configuration also reduces the nominal indirect update share from 1/8 to 1/16. This changes two variables together. All tests keep the same output resolution, shadow cap and two SHaRC bounces.

| Lights | Probe cap | Stabilization | Frames | FPS | Frame p95 ms | Over 20 ms | Mean GI ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 80k | on | 900 | 60.00 | 17.4 | 0 | 10.07 |
| 16 | 80k | on | 900 | 55.04 | 21.8 | 137 | 11.72 |
| 32 | 80k | on | 900 | 51.45 | 27.4 | 207 | 13.55 |
| 32 | 80k | repeat | 900 | 48.22 | 23.7 | 668 | 14.72 |
| 32 | 80k | off | 900 | 55.16 | 24.2 | 126 | 11.28 |
| 16 | 52k | on | 900 | 60.00 | 17.2 | 0 | 7.04 |
| 32 | 52k | on | 900 | 60.00 | 17.7 | 0 | 9.15 |
| 32 | 52k | repeat | 900 | 60.00 | 17.2 | 1 | 8.64 |
| 32 | 52k | on, sun radius 3 | 1,800 | 60.00 | 17.9 | 0 | 8.07 |

All results are local to this machine. The earlier 80k rail held 60 in [the previous study](SELECTIVE.md). This time even the control missed it. Load and clock variation are uncontrolled, so the difference between runs cannot be assigned entirely to the shader. Frame p95 still exceeds 16.67 ms. Verify other GPUs before choosing defaults.

The reduced budget changed 32-light mean irradiance from 0.13999 to 0.13944 and the receiver peak from 0.988% to 1.003% in the fixed replay. Eight lights changed from 0.10633 to 0.10609 and 1.712% to 1.685%. The fixed view leaves moving-camera lighting quality untested.

In a separate isolated seventh-ball throw at 52k, subtracting a dark replay with matched motion gave 93.7% and 86.2% of the CPU direct reference on the left and right curtain patches in frames 0–4. The filtered totals reached 89.8% and 74.4% of the two-bounce estimate. At 110k they reached 87.7% and 76.8%. The right patch is still too dark. These are single paired replays with a dedicated six-pixel shadow grid. They do not establish secondary response or absolute accuracy with 32 lights. The three-source unoccluded wall check at 110k had 0.064% relative RMSE of the direct patch mean over two cycles.

A second window, frames 120–179 at 52k with 32 lights, gave 2.42% → 1.06% peak receiver irradiance reversal and 0.72% → 0.33% display reversal with stabilization alone. The count of individual display reversals over five levels rose from 28 to 31, and to 32 with the wider sun filter. The maximum fell from 42.2 to 38.1 levels with both changes. Keep the sun filter optional. These results support a reduction in visible patches of flicker but leave isolated spikes unresolved.

## Reproduction

Use the [local assets](README.md) and sibling Denoiser revision `d47cc9e`. Start the lab from the GI root.

```sh
GI_DENOISER_SOURCE=../Denoiser pnpm examples --host 127.0.0.1 --port 5197 --strictPort
```

In a second terminal, use fresh output directories and close competing GPU previews. All runs use the shared benchmark lock. Add `--score` to reuse completed captures.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
root=bench/results/incoming/visibility-$(date +%s)
AUDIT_OUTPUT="$root/base" node tools/audit/visibility.mjs
AUDIT_OUTPUT="$root/lean" node tools/audit/visibility.mjs --headroom
AUDIT_OUTPUT="$root/sun" node tools/audit/visibility.mjs --sun
node tools/audit/visibility-report.mjs "$root/review.html" "$root/base" "$root/lean" "$root/sun"
```

The base run checks matched hashes, GPU budgets, receiver improvement, mean brightness, direct reference error and blocked light. Timing rows include the pre-roll of diagnostic runs. Only the rail rows measure the moving camera. The HTML report embeds the screenshots and measured samples for offline inspection. The screenshots show the last frame and mark the sampled location.

[All timing rows](visibility-timing-m5.csv) · [Matched quality and response](visibility-score-m5.json) · [Reduced budget and sun controls](visibility-controls-m5.json)
