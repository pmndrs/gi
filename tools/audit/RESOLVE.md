# Same-frame emitter resolve and the column flash

[Try 32 moving emitters](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&period=1&stable&sunFilter=3&reach=5&fast=3&votes=6&drawLast&denseSun&corners&depthTiles) · [Previous investigation](FLICKER.md)

Chrome 159 on Apple M5 Pro, Metal. GI base 6f1f5d5a and Denoiser d47cc9e. The Mac had concurrent workloads. Use these findings to select experiments, not as release timings.

## Reduce full-resolution work

The stock interleaved light list includes neighboring visibility samples without checking whether any receiver can use them. The new opt-in `emitterLighting.depthTiles` replaces that list. An 8 × 8 workgroup finds the range of distances to its visible receivers. One thread per light tests the rectangle of taps that any pixel in the workgroup could read. A light remains if at least one positive tap can overlap the range. All pixels share the resulting 32-bit mask and visit lights in the original order.

The support test includes the full bilinear footprint, clamps edge tiles and pads the 3.5% depth falloff. It also covers the minimum distance tolerance. All invocations reach the barriers, even on partial tiles. This adds no rays or persistent history. On small light sets, coordination costs can exceed the savings. The existing list remains the default when requested.

## Compare on identical inputs

The paired benchmark resolves the same shadow samples, depths, normals and base irradiance twice in one command stream. It alternates the dispatch order and keeps the baseline output for display. One additional RGBA16F texture costs about 15.8 MiB at 1080p during comparison. After timing, a separate 60-frame sequence reads both outputs from the same render and compares the bits in all four channels, excluding row padding. Quality readbacks never run in the timed segment.

A/A means the same kernel ran twice with a shared light list. A/B includes the old list build in baseline cost because depth tiles remove that pass. Ratios are medians of candidate time divided by baseline time per source frame. Lower is better. Time columns are means across valid pairs, so the ratios need not equal ratios of those means.

| Test | Valid pairs | Missing | First ratio | Last ratio | Median | Baseline ms | Candidate ms | Candidate wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 lights A/A | 167 | 13 | .953 | 1.074 | 1.024 | 5.317 | 5.243 | 83 |
| 32 lights | 320 | 40 | .826 | .949 | .895 | 5.095 | 4.648 | 198 |
| 16 lights | 168 | 12 | .930 | .925 | .925 | 2.245 | 2.100 | 125 |
| 8 mixed lights | 166 | 14 | 1.085 | .995 | 1.004 | 1.708 | 1.708 | 80 |
| 32 lights at 540p, centered taps without lists | 58 | 2 | .837 | .809 | .825 | .414 | .379 | 52 |

The 32-light test saved 0.447 ms on average under this load. The two orders agree on direction. The A/A spread is substantial. Its per-frame 10th–90th percentile ratios ran from .633 to 1.431. Treat small differences cautiously. The four A/B cases had **zero differing pixels out of 404,352,000**. The additional A/A control also matched. These are filtered totals on the tested views.
Separate 900-frame standalone replays of the 32-light scene both averaged 60 fps with zero intervals above 20 ms. Depth tiles ran first. Their p95 interval was 17.3 ms versus 17.6 ms for the original. The resolve including any list cost was 2.300 versus 2.377 ms, but mean profiled GI was **8.460 versus 8.229 ms**. The whole pipeline did not demonstrate a speedup. These are animation callback intervals, not scanout measurements.

Earlier trials also tried unrolling the four interpolation taps, halving the workgroup height and using a wrapped depth occupancy mask. None produced a clear improvement over the simpler 8 × 8 range check under load. Keep depth tiles optional pending quieter runs on multiple adapters.

## Isolate the column

The column at (784, 488) remains on the same geometry in frames 327–329. The direct output of green octahedron 28 alone goes from .125 to 0 to .012 in green. Orange torus 24 goes from 0 to 0 to .080 in red. The sphere-only control does not show that green spike. On frame 327 the left neighbor of the octahedron's sample at (783, 490) sees moving sphere 20. On frame 328 it sees the background. The torus sample at (782, 484) remains covered until frame 329.

Changing only the resolve normal left the isolated green signal unchanged. Using shading normals only during tracing gave .128, .128, .128. This localizes sensitivity to the normal at the shadow sample, including its effect on the ray origin, projected area and interpolation support. A prior direct-light comparison found leakage with broad shading normal substitution. The correct instantaneous intensity at this column is unknown.

The lab switch `edges` enables `emitterLighting.edgeWeights` with surface weights. It extends the existing corner test to samples with a closer neighbor on either axis. At the column the displayed luma changed from 99.16 → 72.13 → 88.67 to 72.63 → 72.34 → 75.48. The isolated green peak fell from .125 to .013. The orange contribution also appears later in the combined signal. Across the full late window the peak shifted to (1144, 408), falling from 16.54 to 15.89 levels, with 13 sampled events over five in both runs. Early counts went from 25 to 24 with no change in the 12.86 peak. On a separate 16-light late window both had four events and the peak rose from 5.83 to 7.63. This is a local improvement that can suppress useful light. The live link keeps the earlier corner setting.

## Check the reflected light separately

The held seventh ball uses a different view and test from the 32 moving lights. The CPU label “column heads” describes a material group in the right patch. It does not identify the exact column flash above. Captures now compare the same 48 × 32 grid before and after denoising. Values are dark-subtracted fractions of the two-bounce CPU estimate, averaged over 20 observations ending at frame 715.

| Receiver | Raw indirect | Filtered indirect |
| --- | ---: | ---: |
| Left fabric | 101.2% | 101.1% |
| Right fabric | 83.3% | 83.5% |
| Right column heads | 60.1% | 58.8% |
| Floor | 85.1% | 84.4% |

Most of the stone deficit is present before denoising. The next useful comparison is fresh world-cache estimates, delivered values and probe interpolation on these material groups. This single hold cannot distinguish transport loss from interpolation or CPU reference differences.

## Run the checks

Use the asset and local Denoiser setup in [the lab instructions](FLICKER.md#reproduce) from this checkout. With the examples server on port 5197, run from the GI root.

```sh
AUDIT_ORIGIN=http://127.0.0.1:5197 node tools/audit/resolve-bench.mjs
```

The runner saves raw captures and a validated summary. In PowerShell set `$env:AUDIT_ORIGIN = 'http://127.0.0.1:5197'` before the Node command. Run `node tools/audit/resolve-score.mjs <raw-directory>` to rescore. The scorer rejects missing passes, differing outputs and hidden pages. A missing complete frame is counted separately. The paired mode intentionally executes extra work. Do not report its fps as shipping performance.

- Use `&depthTiles` on its own for the optimized path, or remove it to use the previous list.
- For the same-input comparison add `&pacing&moving&depthTiles=compare` to a profiled multi-emitter batch. Use `depthTiles=control` to issue the reference twice. Paired mode returns the reference to the display.
- For the column, use the late query in [the previous study](FLICKER.md), with `&denseSun&corners` or `&denseSun&edges`. To isolate the octahedron add `&component=28&directSeries`. Run `node tools/audit/check-silhouette.mjs --static --tap=28,784,488,328 <capture.json>` to inspect the four sample locations.
- Rerun the parked test and `material-score.mjs` from the same study to get both raw and filtered material scores.
