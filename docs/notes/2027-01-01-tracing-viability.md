# Traced Receivers · What would make dense updates viable?

[Per-run data](../../bench/results/gi-qual-viability.csv) · [Update and sample ablations](https://github.com/pmndrs/gi/pull/318) · [Dense controls](https://github.com/pmndrs/gi/pull/314)

## GI-QUAL-3800 · Cost by path length

Keep both receiver records at 14 px, eight primary samples per live tile, and measure GPU passes separately. The first five columns below are cumulative receiver pass times at different maximum segment counts. Setup substitutes the absolute normal for integration and retains placement, history, reduction and writeback. Filter and gather are the full-depth reconstruction passes. Span includes gaps between passes. All times are milliseconds.

| Scene | Setup | One | Two | Four | Up to 18 | Filter | Gather | Span | Segments per primary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sponza | 0.199 | 3.379 | 5.286 | 6.125 | 6.039 | 0.071 | 0.755 | 6.855 | 1.24 |
| Breakfast Room | 0.289 | 1.531 | 2.935 | 4.969 | 10.521 | 0.060 | 0.509 | 11.097 | 4.90 |
| Bistro Interior | 0.316 | 8.855 | 13.660 | 15.139 | 14.995 | 0.070 | 0.626 | 15.811 | 1.20 |

The receiver pass consumed 88–95% of the measured interval. The first segment added about 3.18 ms in Sponza and 8.54 ms in Bistro. That increment includes shading, lighting and traversal. In Breakfast Room even the paths beyond four segments added about 5.55 ms. Eliminating reconstruction by itself would still miss the cost target in all three scenes.

These are diagnostics with separate compute passes, seed 4, 16 warm frames and GPU medians over moving frames 2–32. Shader specialization, pass boundaries and run variation limit attribution by subtraction. The small inversions between four and 18 in Sponza and Bistro do not establish a speedup from tracing deeper. A second run with atomic work counters averaged the first four moving frames after 12 warm frames. It counts primary and continuation closest-hit queries including misses, excluding light visibility rays. At full depth the three scenes averaged 20,566, 334,234 and 16,992 continuation queries per frame respectively.

## GI-QUAL-3900 · Full updates

Retain all live tiles, eight primary samples per tile and an 18-segment limit. Compare two ways to reduce tracing cost.

- `linearWide` processes 16 adjacent tiles with 128 lanes. `octant` uses the same width, predicts the sign of each primary direction, groups lanes into eight bins in workgroup memory and scatters results back before the original reduction. Sorting cost is included. Its prediction affects scheduling only. The 64-lane dense baseline controls for the cost of widening the group.
- `sparseTail` keeps the dense 64-lane layout. Scale throughput-based Russian roulette survival by 0.25 and clamp to 0.025–0.95. Divide surviving throughput by the actual probability before tracing the next segment. This keeps the compensation for each survival decision but can increase noise. The modified weight also participates in subsequent decisions.

| Original route | Dense 64 | Linear 128 | Octants 128 | Reduced continuation 64 | Ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sponza | 6.81 | 7.48 | 7.36 | 5.50 | 4.94 |
| Breakfast Room | 11.34 | 12.71 | 12.65 | 6.44 | 7.62 |
| Bistro Interior | 15.62 | 18.70 | 16.45 | 11.93 | 10.43 |

Times are median GPU milliseconds for the entire solver. The ceiling is 1.25 × the preserved 20 px time. New trials and historical controls have identical audited primary sample counts per scene across the four poses. The two wide variants agree exactly on motion, reveal, endpoint variation and endpoint error. Their differences from dense are below 0.000001 in fractional error. This checks aggregate measurements only.

Bistro gained the most from sorting at equal width, yet even there the original dense layout was faster. The two wide Bistro measurements were separate GPU reservations. Small timing differences in the other scenes are inconclusive. Only reduced continuation improved on dense time in all three, so we took it to the second route and stress tests despite the early quality failures.

The independent work counters confirmed that primary counts and first hits stayed fixed. Continuation queries fell by about 75% in each scene, bringing mean segments per primary to 1.06 in Sponza, 1.98 in Breakfast Room and 1.05 in Bistro. Counting primary and continuation queries together, this removed only 14.5% of segments in Sponza and 12.4% in Bistro, versus 59.7% in Breakfast Room. Query counts alone cannot predict elapsed GPU time.

## GI-QUAL-4000 · Requalify reduced continuation

Use the preserved 20 px `joint` and 14 px `fineJoint` runs from [#314](https://github.com/pmndrs/gi/pull/314) for original routes and [#311](https://github.com/pmndrs/gi/pull/311) and [#313](https://github.com/pmndrs/gi/pull/313) for alternate routes. Recovery equals (20 px error − candidate error) / (20 px error − dense error), separately for motion and reveal. Higher recovery is better. Negative recovery means the candidate lost to the 20 px baseline. The two baselines differ by less than 0.3 percentage points of motion error in Breakfast Room, so even a modest absolute regression produces a large negative ratio.

| Camera | Motion error | Reveal error | Motion recovery | Reveal recovery | GPU ms | Over 20 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sponza | 12.62% | 64.01% | 67.78% | 81.55% | 5.50 | +39.15% |
| Breakfast Room | 3.95% | 16.64% | −308.60% | −57.05% | 6.44 | +5.65% |
| Bistro Interior | 13.40% | 31.57% | 88.98% | 38.94% | 11.93 | +42.99% |
| Sponza alternate | 11.52% | 52.97% | 51.40% | 54.92% | 5.27 | +32.66% |
| Breakfast Room alternate | 4.08% | 16.24% | −462.65% | −68.09% | 6.33 | +0.58% |
| Bistro Interior alternate | 13.51% | 29.34% | 20.45% | 75.37% | 11.72 | +37.97% |

Median recovery reached **35.93% for motion** and **46.93% for reveals**. One route cleared 70% motion recovery and two cleared 70% reveal recovery. None cleared both. Median GPU overhead was **35.32%**. Only the two Breakfast Room routes stayed below +25%, and both regressed on both errors. The 4,133,744-byte solver allocation (3.94 MiB) stayed under 4 MiB. The mesh-light case adds 2,112 bytes. No persistent direction or path queue was allocated.

For context, the historical [CMP.62 V2](https://github.com/pmndrs/gi/pull/305) alternate Sponza result was 7.56% motion and 38.53% reveal at 13.82 ms. That capture has materially lower errors at higher cost. This study did not rerun CMP or compare against its current implementation.

### Stability, visibility and light edits

| Test | 20 px | Reduced continuation | Dense 14 px |
| --- | ---: | ---: | ---: |
| Sponza reversal motion / reveal | 12.44% / 54.57% | 10.73% / 55.96% | 9.90% / 51.59% |
| Sponza early / late variation | 4.00% / 0.29% | 3.92% / 0.32% | 3.57% / 0.28% |
| Breakfast Room crop motion | 17.75% | 13.54% | 9.57% |
| Crop early / late variation | 1.67% / 0.20% | 2.70% / 0.34% | 1.41% / 0.19% |
| Door closure, first frame | 4.89% | 7.58% | 4.25% |
| Sliding lamp, moving | 7.09% | 11.54% | 5.73% |
| Sliding lamp, first six after stop | 7.64% | 11.02% | 6.33% |
| Slatted emitter, moving | 36.37% | 36.53% | 31.92% |
| Slatted emitter, first six after stop | 31.21% | 32.56% | 29.73% |
| Slatted emitter, last six | 30.39% | 30.78% | 27.39% |

A second random stream (`sparseTailAlt`) on the same reversal gave 10.90% motion, 55.80% reveal and 3.87% / 0.31% variation. Both runs beat the 20 px baseline on early variation and lost on late variation. The crop regressed on both variation windows. A single crop cannot establish performance across a room.

The sliding lamp cost 4.87 ms at the first edit and 3.01 ms on subsequent steps. The 4 cm × 2 m slatted strip used the specialized `sparseTailMesh` path with a complete list of 32 uniformly emitting triangles, preserving short history on all 12 moves. First and sustained costs were 6.27 and 3.05 ms. The final mean was 4.01% high even though the last six frames still averaged 30.78% spatial error. Mean brightness alone obscures the error.

The lights-off reference began at 3.314 and all 13 measured images from the switch onward were black. The sealed wall at 1× and 4× extent measured zero leakage with a lit-side mean of 3.830 in both. Those controls do not rule out stale history during camera movement.

### Decision

**Shelve the current optimization line and keep both baselines as research controls.** Neither the cheaper temporal scheduler in [#317](https://github.com/pmndrs/gi/pull/317) nor the full-update experiments here justify integration. The first met the time budget but lost motion accuracy and converged slowly after a stop. Reducing continuation kept dense primary coverage yet failed to keep enough indirect-light accuracy in the one scene where it consistently met the time target. Direction grouping protected quality but did not pay for the wider dispatch.

Reopen only with evidence of a cheaper way to evaluate the same paths. At unchanged sample quality, the dense solver needs roughly 27–33% less total GPU time across the six routes to reach the ceiling. A useful first test would replay identical first-hit and continuation work through a faster traversal or shading implementation with the original 64-lane control. Check complete solver time including any queue storage or compaction, at least on Bistro and Breakfast Room, before spending another six-route campaign. Keep the 4 MiB limit and both recovery criteria.

### Measurement scope

Native 1920 × 1080 on Apple Metal 3 with Chrome 159.0.8154.113. No world grid, external denoiser or upscaler. Solver storage counts requested GPU buffer bytes, excluding shared scene resources, acceleration structures, diagnostic readback, shader workgroup memory and driver overhead. The octant test uses 544 additional bytes of local scratch for indices and histogram relative to the wide control. Camera timings cover the solver including preparation, tracing, filtering and gather, excluding compilation and diagnostic readback. Each timing comes from a single run. Preserved controls were recorded in earlier sessions on the same device and browser.

Warm for 64 frames, measure GPU time over frames 2–32 and score poses 8, 16, 24 and 32 against 128 reference paths to depth 24 on a distributed 128 × 72 lattice. Original, alternate and reversal seeds are 4, 10 and 7. Bistro uses retained references with visibility masks checked. Motion averages normalized block errors. Reveal pools absolute linear RGB error divided by reference energy on previously occluded in-frustum samples. The contiguous room crop uses seed 19. Variation measures relative changes between consecutive stationary images in the first eight and last six of the 32 stopped frames.

Door and lamp tests use 512 paths to depth 12, seed 7. The strip travels 80 cm in 12 steps with 2,048 reference paths, seed 14. Moving-light error averages steps 1, 3, 6, 9 and 12. Wall and lights-off seeds are 12 and 4. CSV errors are fractions and times are GPU microseconds. Camera ray counts sum the four scored poses. The separate counter runs report average queries per frame. Only the report and measurements are proposed for main.
