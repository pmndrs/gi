# Traced Receivers · Where extra sites help

[Per-run measurements](../../bench/results/gi-qual-refinement.csv) · [Disocclusion diagnostic](https://github.com/pmndrs/gi/pull/312) · [Dense layout](https://github.com/pmndrs/gi/pull/313)

## GI-QUAL-2600 · Keep the same pixels in each group

We replayed GI-QUAL-2000 (`joint`, 20 px) and GI-QUAL-2500 (`fineJoint`, 14 px) at the same four poses per scene. Each scored pixel kept its classification from the 20 px run. Replaying the paired gather on the CPU gives the total geometric weight and weighted history. Weak support means a weight below 0.12. Among the remaining samples, young receivers have at most two equivalent batches of history. Only the evaluation sees the reference and the visibility mask.

Each contribution is the reduction in absolute RGB error in that group divided by reference energy across **all** newly visible samples. Contributions sum to the reveal improvement before rounding, in percentage points. A negative value means more error.

| Scene | Reveal, 20 → 14 px | Weak | Young | Older |
| --- | ---: | ---: | ---: | ---: |
| Sponza | 71.17% → 62.39% | 2.290 | 4.529 | 1.968 |
| Breakfast Room | 15.69% → 14.03% | −0.033 | 0.758 | 0.939 |
| Bistro Interior | 32.31% → 30.41% | 1.163 | 0.710 | 0.029 |

About 52% of the Sponza improvement came from young receivers. Weak support accounted for 61% in Bistro. In Breakfast Room the group with more history contributed 56%. This breakdown localizes the difference. The density change also affects sample identities, footprint, history matching and the amount of tracing.

## GI-QUAL-2700 · Place a second site near a boundary

Start from `mid`, the GI-QUAL-2000 solver at 18 px. A tile already spanning different surfaces keeps both sites. When both sites would coincide at a valid center, `edge` checks four neighboring centers in a deterministic order. At the first incompatible neighbor with a compatible near-side sample it places the second site eight pixels toward that neighbor. It splits the eight rays into two independent groups of four. All placement decisions use current positions and normals.

| Scene | Split tiles, mid → edge | Motion, mid → edge | Reveal, mid → edge | GPU ms, mid → edge |
| --- | ---: | ---: | ---: | ---: |
| Sponza | 22,179 → 23,576 | 13.38% → 13.40% | 64.20% → 64.35% | 4.77 → 4.74 |
| Breakfast Room | 5,392 → 6,871 | 3.03% → 3.01% | 15.54% → 15.60% | 7.27 → 7.30 |
| Bistro Interior | 17,359 → 20,303 | 13.72% → 13.47% | 31.43% → 31.25% | 13.08 → 12.55 |

The extra splits yielded small mixed changes. The simpler 18 px control already recovered much of the Sponza reveal improvement. Keep it as a control for scheduling. The paired Bistro page took 21.11 seconds, with elevated times for both variants. Timing comparisons across pages are provisional.

### Measurement details

Six pages, 12 rows, 384 traced frames on Apple Metal 3 and Chrome 159.0.8154.113. Native 1920 × 1080, no external filtering or scaling. Requested solver storage was 1,991,024 bytes at 20 px, 2,465,648 at 18 px and 4,133,744 at 14 px. Shared scene data, textures and acceleration structures are outside this count.

Original routes used seed 4, 64 warm frames and a 128 × 72 distributed lattice. Reference paths used 128 samples to depth 24. Frames 8, 16, 24 and 32 supply the pooled reveal scores and summed split counts. Reveal requires a previous in-frustum occluder. Motion averages normalized block error. GPU times are medians over moving frames 2–32. CSV errors and contributions are fractions and times are microseconds. The new Gain fields appear on the dense row. Single device and one stream per scene. Only research is proposed for main.
