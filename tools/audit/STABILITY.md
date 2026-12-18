# Stability before response speed

Sponza on Apple Metal, Chrome 159 at 1920 × 1080. Based on GI 3a109759 and Denoiser d47cc9e. The cache and scene are still opt-in experiments. The [Windows benchmark branch](WINDOWS.md) is frozen at the earlier comparison.

[Try emitters last](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&period=1&stable&sunFilter=3&reach=5&fast=3&votes=6&drawLast) · [Throw a ball](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&shapes&capacity=12&orbitLights&shadows=115200&fraction=0.0625&surface&lists&period=1&stable&reach=5&fast=3&votes=6&drawLast)

## Isolate the displayed flash

The 32-light replay repeatedly flashed at (1128, 400). CPU center rays hit face 2071 of curtain_hanging_06 on all three frames. No projected emitter covered the pixel. The capture now records RGB at four fixed points, plus the first 128 eligible display reversals over five code levels alongside their same-pixel GI samples. The count still includes every qualifying event.

| Frame | Linear irradiance RGB | Display RGB | Emitters last in first trial |
| ---: | --- | --- | --- |
| 313 | .242, .164, .093 | 73, 94, 46 | 73, 94, 46 |
| 314 | .241, .164, .094 | 106, 122, 76 | 73, 94, 46 |
| 315 | .242, .184, .104 | 73, 97, 46 | 73, 97, 46 |

With `noComposite&noCaster`, the display still flipped from (52, 69, 38) to (92, 109, 69) and back. The test sets the GI composite intensity to zero and removes the moving geometry from raster sun shadow casting while retaining the geometry and GI calculations. Removing just the moving casters, replacing the sun kernel with a nine-tap grid, and changing the emitter resolve normals all left the peak near 27 levels. A separate diagnostic disabling cloth mip filtering also suppressed it. Keep mipmaps enabled for moving views.

In this scene, `drawLast` sets the moving opaque meshes' renderOrder to 10. Materials, shadows, depth writes and testing are unchanged. This isolates a raster order sensitivity. We haven't established the GPU mechanism or that this explains other flashes. A universal sort change could increase overdraw.

| 32 moving lights | Spikes over 5 | Maximum levels | Peak receiver tile | Mean irradiance |
| --- | ---: | ---: | ---: | ---: |
| 120–179 control | 32 | 38.35 | 0.355% | 0.14111 |
| Emitters last | 30 | 38.14 | 0.333% | 0.14114 |
| 300–359 control | 22 | 27.06 | 0.370% | 0.13987 |
| Emitters last | 16 | 17.54 | 0.344% | 0.13991 |

Fixed-camera statistics use an eight-pixel stride and exclude emitter silhouettes. The worst early event at (1224, 792) on frame 153 persisted. The worst late event moved to (784, 488) on frame 328. These samples include real light changes. They do not measure moving-camera flicker.

## Selective changes to probe history

The control throughout is the [lower threshold](DECAY.md) with threefold change, six votes, 52k probe cap, 1/16 SHaRC update share, stable visibility, and a 5 m window for 32 frames. Set `emitterDirectionGate = { ratio: 3, minVotes: 6, selective: true }` before prepare to try the additional rule. The lab query is `&reach=5&fast=3&votes=6&selective`. This option and `drawLast` were tested independently.

When comparing angular bins, discount 80% of the smaller of previous and new luminance. Half the lit directions must agree and at least four times as many must agree as oppose. Once accepted, only directions with at least 50% contrast start moving faster, reaching full refresh at 90%. A stable contribution is inferred from matched bins. This cannot identify which emitter produced a given photon. The heuristic adds no rays or textures.

With six stationary lamps at 1% power, filtered half-decay on left, right and floor was 15 / 18 / 34 frames in the control. Three selective runs gave 14 / 17 / 19, 14 / 17 / 21 and 14 / 16 / 19. Floor residual fell from 13.7% to 8.3–8.8% of the original CPU estimate. Floor half-rise slowed from 35 to 38–40 frames.

Across three paired daylight throws, mean display reversal changed from 0.089% / 0.097% to 0.090% / 0.098%. One run had a right curtain spike of 0.435% on frame 65. The other two selective runs peaked at 0.175% and 0.155%. A separate 32-light replay went from 22 to 23 individual reversals over five levels. Leave this experimental.

## Rise and energy

A sparse vote on dim probes gave almost no benefit. A second variant refreshed sampled directions by at least 33% when matched previous luminance summed to less than 0.015. The isolated half-rise improved from 38 / 25 to 27 / 17. Daylight peaks increased from 0.370% / 0.189% to 0.410% / 0.221%. The threshold depends on scene brightness and interferes with guiding weights. Both overrides were left out.

Increasing the CPU receiver grid from 96 to 1,536 points per patch changed the expected curtain bounce by only −4% / −2.5%. A stationary hold gave these fractions of the denser two-bounce reference. Each window averages 20 observations. After frame 119 the capture groups five renders per observation. The table uses the actual encoded offsets reported by the probe cache.

| Filtered indirect | 119 | 315 | 515 | 715 |
| --- | ---: | ---: | ---: | ---: |
| Left curtain | 76% | 88% | 96% | 100% |
| Right curtain | 59% | 67% | 75% | 78% |
| Floor | 73% | 77% | 80% | 84% |

Explicit sphere sampling at secondary vertices with matching hit emission excluded reached 98% / 79% / 82% at the end. It costs extra shadow rays and was left out. The left side recovers over time, so global gain would overcorrect. The right and floor may still be converging. The next test should isolate the effect of per-direction sampling frequency on these surfaces.

## Pacing and release decision

The 900-frame moving-camera tests used 32 moving lights without diagnostic readback. P95 is the browser frame interval. GPU timestamps cover GI only.

| Test in measurement order | FPS | P95 ms | Over 20 ms | GI ms |
| --- | ---: | ---: | ---: | ---: |
| Selective | 60.00 | 17.2 | 0 | 8.54 |
| Control | 60.00 | 17.5 | 0 | 9.26 |
| Control | 60.00 | 17.7 | 0 | 8.75 |
| Emitters last | 53.58 | 25.5 | 201 | 10.95 |
| Emitters last repeat | 41.79 | 31.5 | 758 | 14.76 |
| Control repeat | 35.84 | 42.1 | 752 | 14.95 |

The first emitters-last run slowed after about 300 frames. The repeat was slow in both arms. The Mac was on AC and reported no thermal warning. Other processes were active. These runs do not establish the cost of ordering or a reliable 60 fps floor. The daylight throw also had slightly higher individual peaks with emitters last, 0.422% / 0.210% vs 0.390% / 0.177%. Keep both experiments off by default. Require repeated tests under controlled load before enabling either.

## Repeat locally

Follow [the lab setup](DECAY.md#reproduce) and use fresh output paths. These tests extend the local lab after the Windows snapshot.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
AUDIT_GATE=order AUDIT_REPEATS=2 node tools/audit/decay.mjs early spikes rail throw
AUDIT_GATE=selective AUDIT_REPEATS=2 node tools/audit/decay.mjs mixed throw spikes rail
AUDIT_GATE=lower node tools/audit/decay.mjs soak
node tools/audit/throw-bounces.mjs tools/audit/throw-fixture.json 64 --park > dense-park.json
```

The standard scorer retains its original CPU denominator. For the dense comparison multiply each soak fraction by the original patch CPU indirect value and divide by dense total minus direct. For pixel traces inspect `moving.traces` in the raw captures. The frame offset is `moving.spikes.firstFrame`. Generator variants use the same code shown in [the decay study](DECAY.md) except for the switches above.
