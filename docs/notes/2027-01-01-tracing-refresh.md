# Traced Receivers · Bounded temporal refresh

[Data](../../bench/results/gi-qual-refresh.csv) · [Lifetime and continuous reuse](https://github.com/pmndrs/gi/pull/316) · [Uniform controls](https://github.com/pmndrs/gi/pull/314) · [Previous scheduling](https://github.com/pmndrs/gi/pull/315)

## GI-QUAL-3300 · Limit the amount of tracing per workgroup

Keep both receiver positions on the 14 px layout, including the geometry search, and reuse accepted history for a bounded number of frames. Like #316, the stamp follows the best geometric match and uses existing storage. A minimum confidence of 0.5 on each site, a recent measurement and a match to the previous frame are required for a skip. Frozen anchor matches and missing history require a trace.

- `rank` processes 14 tiles with 64 lanes. Both sites can wait up to two frames. `tight` reduces that maximum to one frame.
- `quick` processes 16 tiles with 64 lanes and a two-frame limit.
- Reset frames return to eight tiles per workgroup and refresh every live tile. The inherited edit path can trace a second batch. Thus the ordinary frame budget excludes reset spikes.

Each workgroup gives mandatory tiles priority. Within each class the score is 1 / (1 + minimum site weight) plus 0.18 times the older site's elapsed frames, capped at four frames. Earlier tiles break ties. Refresh at least eight tiles if available. When more than eight are mandatory, each gets four lanes and the highest ranks take the remaining four-lane groups. Paired sites split a tile's rays evenly. Four rays on a split tile means only two paths per site. History weights count the fraction of a tile budget per site. A fresh split record receives 0.5 even at the smaller ray count.

At 1920 × 1080, ordinary frames dispatch up to 49,920 primary lanes for `rank` or `tight`, and 44,928 for `quick`. The 20 px and 14 px controls have 41,472 and 86,112 live tile lanes respectively in original Sponza. Invalid positions and row padding can leave lanes idle. The distributor uses workgroup storage and no persistent queue. All new camera variants request 4,133,744 bytes (3.94 MiB).

### Original routes

A retained tile receives no rays. The four-ray column is a fraction of all live tiles. The balance receives eight rays. These shares use the four observed poses.

| Scene | Method | Retained | Four rays | Motion | Reveal | Median GPU ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sponza | rank | 32.53% | 19.00% | 13.45% | 67.39% | 4.58 |
| Sponza | tight | 27.15% | 29.75% | 13.72% | 68.49% | 4.57 |
| Sponza | quick | 34.90% | 25.85% | 13.75% | 71.29% | 4.22 |
| Breakfast Room | rank | 40.14% | 2.20% | 2.95% | 14.10% | 7.24 |
| Breakfast Room | quick | 45.62% | 2.80% | 3.05% | 14.56% | 6.65 |
| Bistro Interior | rank | 40.24% | 3.22% | 14.23% | 33.27% | 9.95 |
| Bistro Interior | quick | 44.70% | 5.90% | 14.51% | 34.31% | 8.99 |

Shortening the limit in Sponza increased the fraction of **refreshed** tiles at four rays from 28.16% to 40.84%. Both errors rose. Sponza still had 1.36% variation in the last six stopped frames with `rank`, versus 0.40% at full density. In Bistro only 5.38% of refreshed tiles used four rays with `rank`, but reveal error exceeded the 20 px control by 0.96 points. This trial changes both sample identities and history. It cannot isolate the cause of that regression.

Select `rank` for the remaining tests. It lowered both errors versus `quick` in all three scenes while keeping original-route GPU overhead below 25%.

## GI-QUAL-3400 · Stability and edits

### Sponza reversal and cut

| Method | Motion | Reveal | First eight variation | Last six variation | Post-stop error | GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 px | 12.44% | 54.57% | 4.00% | 0.29% | 8.90% | 4.12 |
| rank | 11.77% | 55.70% | 3.51% | 0.70% | 7.76% | 4.92 |
| rankAlt | 12.13% | 56.39% | 3.52% | 0.70% | 7.65% | 4.83 |
| 14 px full | 9.90% | 51.59% | 3.57% | 0.28% | 7.50% | 7.21 |
| Split RC V2 | 9.05% | 47.71% | 3.57% | 0.43% | 6.71% | 14.11 |

The camera reverses and cuts on frame 32. The early variation score looks favorable. By the end of 32 stopped frames, variation is more than twice that of either Traced Receivers control. Changing the receiver random stream alone (`rankAlt`) reproduced the late variation and the regression in reveal error versus 20 px. Post-stop error compares the mean of the last six frames to the endpoint reference. Each variation column summarizes relative changes between consecutive frames in its own window.

In the contiguous Breakfast Room crop, `rank` scored 9.25% motion error versus 17.75% at 20 px and 9.57% at full density. The same number of samples were exactly black as at full density (41 of 982). Early variation was 1.62% versus 1.67% and 1.41%, respectively. Late variation was 0.36% versus 0.20% and 0.19%. The crop result concerns one small region.

### Edits and visibility controls

| Test | 20 px | rank | 14 px full |
| --- | ---: | ---: | ---: |
| Door closure, first frame | 4.89% | 4.25% | 4.25% |
| Sliding lamp, moving | 7.09% | 5.73% | 5.73% |
| Sliding lamp, first six after stop | 7.64% | 7.35% | 6.33% |
| Slatted emitter, moving | 36.37% | 32.97% | 31.92% |
| Slatted emitter, first six after stop | 31.21% | 31.25% | 29.73% |
| Slatted emitter, last six | 30.39% | 28.31% | 27.39% |

The door and lamp hard-reset on each edit, so the active results reflect the full trace path. The lamp cost 6.16 ms on the first edit and 3.65 ms median on steps 2–12. The specialized `rankMesh` path retained short history on all 12 source moves while tracing every live tile. First and sustained costs were 7.54 and 4.14 ms. Its complete list of 32 uniformly emitting triangles and bounds adds 2,112 bytes. No general textured-emitter claim follows from this fixture.

In the two-room lights-off test the source started lit (reference mean 3.314) and all 13 measured images from the edit onward were black. The sealed wall at 1× and 4× extent had no measurable leakage on the dark side and a lit mean of 3.830 in both runs. These checks cover hard invalidation. An accepted history match during camera motion can still carry stale light.

## GI-QUAL-3500 · Qualification

We carried `rank` forward on the same alternate routes used for GI-QUAL-2000 and GI-QUAL-2500. These reverse the original camera path with nonlinear speed. Each cell gives motion error / reveal error / median GPU ms.

| Route | GI-QUAL-2000 | Bounded refresh | GI-QUAL-2500 |
| --- | ---: | ---: | ---: |
| Sponza | 14.29% / 71.17% / 3.96 | 13.45% / 67.39% / 4.58 | 11.82% / 62.39% / 6.81 |
| Breakfast Room | 3.05% / 15.69% / 6.09 | 2.95% / 14.10% / 7.24 | 2.76% / 14.03% / 11.34 |
| Bistro Interior | 14.24% / 32.31% / 8.34 | 14.23% / 33.27% / 9.95 | 13.30% / 30.41% / 15.62 |
| Sponza alternate | 12.60% / 56.73% / 3.97 | 12.84% / 59.15% / 4.58 | 10.49% / 49.88% / 7.18 |
| Breakfast Room alternate | 2.98% / 15.21% / 6.29 | 2.94% / 13.87% / 7.20 | 2.75% / 13.69% / 11.02 |
| Bistro Interior alternate | 13.69% / 31.28% / 8.49 | 14.13% / 30.24% / 9.93 | 12.78% / 28.70% / 15.88 |

The 20 px and 14 px control rows use #314 for the original routes and [#311](https://github.com/pmndrs/gi/pull/311) and [#313](https://github.com/pmndrs/gi/pull/313) for alternate routes. The historical V2 result on alternate Sponza was 7.56% motion and 38.53% reveal at 13.82 ms.

For each route, recovery is (20 px error − bounded error) / (20 px error − full dense error). Use unrounded values and take the median of six route ratios for each metric. A negative ratio indicates a regression. Small differences in the denominator make ratios sensitive to sampling noise.

| Criterion | Observed | Result |
| --- | ---: | --- |
| Requested solver storage below 4 MiB | 3.94 MiB | Pass |
| Under 25% GPU overhead | 14.36–19.30%, median 16.34% | 6/6 |
| ≥70% motion recovery | 9.74% median | 0/6 |
| ≥70% reveal recovery | 41.78% median | 2/6 |
| No early variation regression | 3.51% vs 4.00% on reversal, 1.62% vs 1.67% in crop | Pass on both |
| No late variation regression | 0.70% vs 0.29% on reversal, 0.36% vs 0.20% in crop | Fail on both |

**Decision.** Preserve the 20 px cost baseline and 14 px quality baseline. Neither continuous alternation nor bounded refresh qualifies. The timing target was achievable, but matching dense placement alone did not recover the motion gain. Alternate Sponza regressed on both errors. Only Breakfast Room recovered 70% of the reveal gain on both routes.

Before testing another scheduler, isolate the loss. Compare the same tile selections with full eight-ray updates against the four-ray fallback. Include a fully refreshed stationary tail on the same camera path to separate errors inherited from motion from ongoing instability after stopping. Measure the extra work explicitly. The current tests change both allocation and temporal behavior.

### Protocol

Apple Metal 3, Chrome 159.0.8154.113, native 1920 × 1080. Solver allocations exclude shared textures, scene storage, acceleration structures and driver overhead. No external denoiser, upscaler or world grid. Timings include scheduling, path integration, prefilter and full-resolution gather. Camera times are GPU medians of frames 2–32 with compilation and diagnostic readback outside the intervals. Single-device, single-run timings vary. All baselines come from preserved captures, including [CMP.62 V2](https://github.com/pmndrs/gi/pull/305). No current CMP build was tested.

Warm for 64 frames and evaluate frames 8, 16, 24 and 32 on a distributed 128 × 72 lattice with 128 reference paths to depth 24. Original, reversal and alternate seeds are 4, 7 and 10. Bistro uses cached references with visibility masks rechecked. Motion averages normalized block errors. Reveal pools absolute linear RGB error over reference energy on in-frustum samples previously hidden by a closer surface. The room crop measures contiguous samples at the endpoint with seed 19. Wall, lights-off, lamp and door seeds are 12, 4, 7 and 7. Lamp and door use 512 paths to depth 12. The 4 cm × 2 m strip travels 80 cm in 12 steps with 2,048 reference paths, seed 14. Moving-light error averages steps 1, 3, 6, 9 and 12.

CSV errors are fractions and times are microseconds. Counts cover scored camera frames only. `reduced` counts four-ray tiles and `heldTiles` counts untraced live tiles. `oldest` is the largest observed best-match age. Age follows the last trace of the best reprojected history sample. A mixture can contain older energy. The scheduler and experimental code remain in the isolated checkout. This PR publishes results only.

16 pages, 19 solver rows and 530 traced frames for this series. All accepted measurements passed the existing reference checks.
