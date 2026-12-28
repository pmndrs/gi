# Traced Receivers · Bounded scheduling and alternate cameras

[Per-run measurements](../../bench/results/gi-qual-scheduling.csv) · [Uniform controls and boundary placement](https://github.com/pmndrs/gi/pull/314) · [GI-QUAL-2000](https://github.com/pmndrs/gi/pull/311) · [GI-QUAL-2500](https://github.com/pmndrs/gi/pull/313)

## GI-QUAL-2800 · Allocate the extra rays locally

A uniform eight-ray layout at 14 px improved all six motion and reveal comparisons in GI-QUAL-2500. Its alternate routes cost 75–87% more than the 20 px baseline. We tested two ways to spend less.

- `mid` uses uniform 18 px tiles, eight rays per tile and 2,465,648 bytes. It was the control for the selective boundary experiment in #314.
- `young` uses 16 px tiles and 3,133,808 bytes. Each group of ten tiles gets 64 GPU lanes. Every tile gets four lanes. The six highest-ranked tiles get another four. Rank by 1 / (1 + smaller accepted history weight) plus 0.25 when the two receiver positions differ. Invalid tiles rank last. Earlier tiles win ties. Placement uses the same geometry test as the baseline.
- `flat` upgrades the first six in each group at the same cost in lanes. `lean` ranks twelve tiles and upgrades four. These are controls for ranking and total work, respectively.

Coincident records share one estimate. Distinct sites each sample the full hemisphere with half the tile budget. History increments by the fraction of the budget assigned to a site. Two rays on a four-ray tile carry the same initial history weight as four on an eight-ray tile. This preserves eligibility thresholds and leaves reliability differences unresolved.

At native 1080p the 16 px grid has 120 × 68 tiles. The ten-tile schedule dispatches 52,224 primary lanes, 25.9% above the 20 px baseline's 41,472. The twelve-tile schedule dispatches 43,520, up 4.9%. These limits cover ordinary camera frames. Invalid tiles skip tracing. The inherited edit path can double the initial batch. Secondary work varies with the scene. Ranks, indices and partial sums are local to the workgroup. There is no global queue or additional persistent allocation.

### Original camera routes

Each cell gives motion error / reveal error / median GPU ms. The uniform columns use the matching measurements in #314.

| Scene | 20 px | 18 px | Ranked 16 px | Lean 16 px | 14 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sponza | 14.29% / 71.17% / 3.96 | 13.38% / 64.20% / 4.77 | 13.60% / 66.00% / 4.62 | 14.41% / 69.06% / 4.84 | 11.82% / 62.39% / 6.81 |
| Breakfast Room | 3.05% / 15.69% / 6.09 | 3.03% / 15.54% / 7.27 | 2.97% / 15.10% / 8.90 | 3.10% / 15.07% / 7.47 | 2.76% / 14.03% / 11.34 |
| Bistro Interior | 14.24% / 32.31% / 8.34 | 13.72% / 31.43% / 13.08 | 13.61% / 32.04% / 10.19 | 14.09% / 32.66% / 8.88 | 13.30% / 30.41% / 15.62 |

Sponza's fixed assignment scored 13.92% motion and 71.46% reveal at 4.61 ms. Ranking lowered reveal by 5.46 points at the same 208,896 audited primary rays across four frames. Both runs saw 27,391 split tiles. The lean schedule lost motion accuracy in Sponza and Breakfast Room and reveal accuracy in Bistro versus the 20 px baseline. Carry the ranked ten-tile schedule and the simpler 18 px control through the remaining tests.

## GI-QUAL-2900 · Camera reversal and cut

| Sponza, seed 7 | Motion | Reveal | First-eight variation | Post-stop error | Median GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| GI-QUAL-2000 | 12.44% | 54.57% | 4.00% | 8.90% | 4.12 |
| 18 px | 11.54% | 57.07% | 3.93% | 8.14% | 4.87 |
| 18 px, second stream | 11.50% | 56.88% | 3.94% | 8.17% | 5.32 |
| Ranked 16 px | 12.00% | 55.88% | 4.32% | 8.23% | 6.47 |
| Ranked 16 px, second stream | 11.77% | 56.03% | 4.31% | 8.53% | 4.92 |
| GI-QUAL-2500 | 9.90% | 51.59% | 3.57% | 7.50% | 7.21 |
| Historical Split RC V2 | 9.05% | 47.71% | 3.57% | 6.71% | 14.11 |

Both candidates lowered motion error versus 20 px but raised reveal error. Ranked scheduling also increased variation during the first eight stopped frames. Changing only the receiver random stream (`midAlt`, `youngAlt`) reproduced both patterns. The two ranked timings vary substantially. Use the GPU costs as descriptive measurements.

The camera reverses over the first 16 frames, advances again and cuts on frame 32. First-eight variation averages relative changes between consecutive images after the camera stops. Post-stop error compares the average of the last six of 32 stationary frames to the endpoint reference. V2 is the preserved [CMP.62 WaveSpan60 snapshot](https://github.com/pmndrs/gi/pull/305). All three controls are prior captures using the same device and route. The 20 px stress row was recorded with #313.

### Local crop, thin wall and lighting changes

| Error or count | 20 px | 18 px | Ranked 16 px | 14 px |
| --- | ---: | ---: | ---: | ---: |
| Breakfast Room endpoint crop | 17.75% | 6.15% | 7.32% | 9.57% |
| Exact black samples out of 982 | 65 | 0 | 0 | 41 |
| Crop first-eight variation | 1.67% | 1.38% | 2.21% | 1.41% |
| Door closes, first frame | 4.89% | 4.58% | 5.21% | 4.25% |
| Moving lamp | 7.09% | 6.56% | 7.31% | 5.73% |
| Slatted emitter in motion | 36.37% | 33.40% | 36.09% | 31.92% |
| Slatted emitter, first six after stop | 31.21% | 32.63% | 31.80% | 29.73% |
| Slatted emitter, last six | 30.39% | 30.03% | 29.71% | 27.39% |

Both candidates outperformed the dense control in the contiguous room crop. That result is specific to the surface and its screen location. The 18 px candidate also improved motion on all three lighting tests versus 20 px. Both candidates had worse immediate recovery on the slatted emitter. The new 18 px and ranked variants took 4.80 and 3.98 ms respectively during sustained emitter edits. The inherited 20 and 14 px captures took 4.87 and 4.12 ms. These single-run timings do not establish a speedup.

Both candidates had zero far-side leakage at 1× and 4× wall extent. Lit-side means were 3.843 at 18 px and 3.823 with ranking. The door and lamp triggered hard resets on edits. The slatted variants (`midMesh` and `youngMesh`) retained short history for each of the 12 motion steps. All subsequent holds cleared their edit tags. This fixture adds the 2,112-byte triangle list and bounds from #311 and assumes a complete list of uniformly emitting triangles.

## GI-QUAL-3000 · Alternate routes and decision

Seed 10 reverses the original route with nonlinear speed. Each cell gives motion error / reveal error / median GPU ms. The outer columns use preserved GI-QUAL-2000 and GI-QUAL-2500 captures.

| Scene | 20 px | 18 px | Ranked 16 px | 14 px |
| --- | ---: | ---: | ---: | ---: |
| Sponza | 12.60% / 56.73% / 3.97 | 12.28% / 53.52% / 4.72 | 12.29% / 56.27% / 4.66 | 10.49% / 49.88% / 7.18 |
| Breakfast Room | 2.98% / 15.21% / 6.29 | 2.97% / 14.06% / 7.24 | 2.98% / 14.34% / 7.37 | 2.75% / 13.69% / 11.02 |
| Bistro Interior | 13.69% / 31.28% / 8.49 | 14.39% / 30.38% / 10.48 | 14.14% / 30.05% / 10.25 | 12.78% / 28.70% / 15.88 |

The V2 snapshot scored 7.56% motion and 38.53% reveal in alternate Sponza at 13.82 ms. It also led the original Sponza seed 4 with 8.27% motion and 49.60% reveal at 14.37 ms. These are historical measurements of the pinned method. No inference is made about current CMP work.

We tested for at least 70% recovery of each dense accuracy gain, less than 25% extra GPU time over 20 px, less than 4 MiB and no early stability regression. For each of six routes and each error metric, recovery is (20 px error − candidate error) / (20 px error − 14 px error). Negative values indicate a regression. Fractions use unrounded values. Small baseline differences, especially in Breakfast Room, make the ratios sensitive to noise.

| Candidate | Median motion recovery | Median reveal recovery | Median time overhead | Routes below +25% | Routes meeting both accuracy targets |
| --- | ---: | ---: | ---: | ---: | ---: |
| 18 px | 11.2% | 46.7% | 20.0% | 5/6 | 0/6 |
| Ranked 16 px | 21.2% | 41.5% | 19.0% | 5/6 | 0/6 |

The 18 px layout recovered 79% of the reveal improvement on original Sponza and 76% on alternate Breakfast Room. Alternate Bistro motion regressed by 0.70 percentage points. Time overhead exceeded the target on the original Bistro run at 18 px and on the original Breakfast Room run with ranking. The alternate Breakfast Room ranked motion result is slightly worse than 20 px before rounding.

**Decision.** Preserve GI-QUAL-2000 as the cost control and GI-QUAL-2500 as the quality option. Neither candidate qualifies. The 18 px configuration is useful for investigating local coverage. The ranked schedule beats fixed assignment on Sponza but adds early instability and fails to protect Bistro motion. The next controlled test should freeze the 14 px positions and vary only which sites refresh, counting stale history, newly exposed surfaces and all scheduling costs. That separates repeated tracing cost from the placement changes in these trials.

### Protocol and limits

All new captures used Apple Metal 3, Chrome 159.0.8154.113 and native 1920 × 1080. Requested solver bytes exclude common inputs, scene storage, acceleration structures and driver overhead. No external denoiser, upscaler or world field ran on these candidates. The comparison includes scheduling, tracing, filtering and final gather. It excludes compilation, reference tracing and diagnostic readbacks. Median camera time uses moving frames 2–32.

For camera motion we warm for 64 frames and score frames 8, 16, 24 and 32 on a distributed 128 × 72 grid with 128 reference paths at depth 24. Original, cut and alternate routes use seeds 4, 7 and 10. Bistro uses cached reference data with visibility masks checked against the replay. Motion is the mean of normalized block errors. Reveal pools absolute linear RGB error over reference energy on previously occluded in-frustum samples. The room crop measures consecutive pixels at the endpoint, seed 19.

The door and sliding lamp use seed 7 with 512 reference paths to depth 12. The slatted test moves a 4 cm × 2 m strip 80 cm in 12 steps, seed 14 with 2,048 paths. Moving-light error averages steps 1, 3, 6, 9 and 12. Sustained cost is the median across steps 2–12. Seed 12 tests a thin wall. CSV errors are fractions and GPU intervals are microseconds. Camera ray and tile counts cover scored frames only. `boosted` indicates a live eight-ray tile on the ranked and fixed schedules.

These are single-device experiments with limited sampling and substantial run-to-run timing variation. The experimental implementations and raw outputs remain isolated. This PR contains measurements and notes only.
