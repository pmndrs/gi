# What makes a receiver go dark?

## Tracing (measured)

- **Test eligibility before using brightness to choose a fallback.** The 715 black TR-200 samples in the small Breakfast Room crop had no compatible receiver in the local fill search. In Sponza 83 of 129 black samples did have an eligible candidate. A black sample alone cannot distinguish missing geometry from an unlit surface or a noisy path.
- **An empty site nearby is informative, but insufficient as a general rule.** Asking for at least one empty site and no matching surface recovered the difficult room crop and kept Sponza's hits-only reveal result. It also missed surfaces elsewhere in the room and retained the large-extent wall artifact. Keep it as an experiment.
- **Emitter discovery and light transport are separate costs.** The source trials below require the ability to enumerate a complete, small set of emissive triangles. Report those restrictions with any thin-light number.

[Per-run measurements](../../bench/results/gi-qual-support.csv) · [Original controls and method definitions](https://github.com/pmndrs/gi/pull/305)

### GI-QUAL-600 · Reconstruct the rejection decisions

I read the actual filtered receiver records at the last moving frame and replayed the 5 × 5 local fill predicates for matched pixels whose output RGB was zero. The diagnostic uses the rasterized position and normalized screen normal. A live record has weight at least 0.5. Its normal must have dot product at least 0.45 with the receiver. The displacement along the receiver normal must be below 0.45 times the larger of 0.012 m or the probe distance times pitch divided by image height. All remaining candidates passed the distance cost cutoff. The four rejection and support columns partition the zero count.

| Native center crop | Matched | Zero | No live site | No aligned normal | Plane gap | Eligible | Lit candidate in 13 × 13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Room · TR-200 | 982 | 715 | 19 | 338 | 358 | 0 | 277 |
| Room · TR 14 px | 982 | 746 | 322 | 198 | 226 | 0 | 182 |
| Room · TR 12 px quarter | 982 | 982 | 982 | 0 | 0 | 0 | 34 |
| Room · Hybrid hits only | 982 | 973 | 779 | 126 | 68 | 0 | 75 |
| Sponza · TR-200 | 9,044 | 129 | 0 | 0 | 46 | 83 | 123 |
| Sponza · Hybrid hits only | 9,044 | 43 | 0 | 0 | 43 | 0 | 27 |
| Bistro Interior · TR-200 | 9,214 | 608 | 0 | 9 | 599 | 0 | 458 |

In the room, all black TR samples came from material slot 2. They contained 72.15% of the matched reference energy. A wider search was evaluated on the CPU for diagnosis only. A lit candidate can still lie across a visibility boundary. Relaxing the plane test could create leaks. The center crop contains 9,216 consecutive pixels starting at (896, 504), only 982 of which matched in the room. All percentages describing this failure apply to that subset.

### GI-QUAL-700 · When to use a swept fallback

Hold the Hybrid front end and field fixed. For weak support (interpolation mass below 0.12) search local records first. Use the swept fallback in place of the failed local fill according to these three gates. They never read the reference. All retain the 23.25 MiB Hybrid allocation, including the field.

| Gate | Room crop dark | Room motion / reveals | Sponza motion / reveals | Bistro motion / reveals |
| --- | ---: | ---: | ---: | ---: |
| No eligible local record (`bridge`) | 0% | 3.91% / 11.82% | 10.75% / 61.99% | 11.15% / 27.68% |
| No live local record (`void`) | 19.76% | 4.52% / 14.20% | 10.63% / 53.81% | 11.81% / 29.37% |

The crop uses seed 4. Motion and reveals are medians of seeds 4–6. A separate TR control (`rescue`) spent otherwise idle lanes at the first valid axial or diagonal neighbor within the tile. It reduced the room crop's dark fraction to 43.79%, still losing 51.37% on block error. It can execute more rays than the baseline.

The third gate (`sparse`) requires no eligible match and at least one empty site. It cut the crop to zero dark pixels and 15.04% block error. On fresh seed 13 it matched hits only at 54.08% Sponza reveal error but took 6.23 versus 5.55 ms. Room reveals were 13.97% versus 11.65% with full Hybrid. On the reused reverse route (seed 10), Sponza reveals stayed at 41.99%. Room reveals reached 12.44% compared with 11.57% for full Hybrid. This route had already been examined in GI-QUAL-500. Bistro seed 4 still took 14.11 ms, above the 12 ms budget. On the thin wall the five-frame peak after a camera cut was 0% at nominal extent and 0.217% at 4× extent. A transient peak cannot establish steady leakage.

### GI-QUAL-800 · Separate source sampling from screen coverage

Use TR-200 at 20 px with up to 18 segments and early roulette. The ordinary estimator finds emissive surfaces by chance. The new estimators discover geometry from the scene, rebuild a 128-byte two-triangle table and sample the light explicitly. At each sampled segment remove the corresponding cosine-hit emission to avoid double counting. Preserve sky and other direct-light terms.

- `primary` samples one point on the emitter at the first receiver, leaving later segments unchanged. `area` repeats this at every bounce using power-weighted triangle selection and uniform area inside the selected triangle.
- `projected` integrates each triangle's projected solid angle with one visibility query to its centroid. This approximation can misrepresent partial occlusion. `once` moves the identical primary term outside the per-ray loop. It retains per-hit evaluations at later bounces.
- The tests used two-sided constant emission. The source enumerator supports at most 12 triangles and rejects unsupported materials such as textured emitters. We only ran explicit sampling where the full list was available. CPU enumeration, uniforms and per-hit visibility all have costs. The GPU time excludes CPU enumeration. TR with this table used 995,824 bytes. A general renderer would need a sampling and update policy for larger or incomplete lists.

Moving block error at five source poses, normalized by the reference at each pose. The 4 cm strip moves 0.5 mm per frame in the first test. The last two tests instead translate the source 0.8 m over 12 frames. The grille uses nine slats. Half-reference disagreement at the endpoint was 9.6–18.6%, so small differences are inconclusive.

| Test | Ordinary TR | Area at each bounce | Projected at each bounce | Split RC V2 |
| --- | ---: | ---: | ---: | ---: |
| 4 cm, seeds 7 and 8 | 65.7–66.0% | 56.3–56.4% | 34.4% | 20.7–22.3% |
| 1 cm, seed 7 | 105.49% | 62.75% | 36.43% | — |
| 4 cm with grille, seed 7 | 65.12% | 53.68% | 35.35% | — |
| Long move, seed 14 | 66.73% | 52.42% | 32.43% | 31.51% |
| Long move with grille, seed 14 | 67.98% | 51.62% | 32.43% | 37.05% |

The original 4 cm TR and V2 rows come from [GI-QUAL-500](https://github.com/pmndrs/gi/pull/305) with matching reference energies. The first-segment-only estimator stayed at 64.4–64.6%. The optimized projection preserved the moving percentage to two decimals in both 4 cm seeds and the long grille test. Sustained GPU time in those three trials went from 4.12, 2.71 and 4.30 ms to 3.87, 2.14 and 2.38 ms. These short traces do not establish a general speedup. There was no sampled leakage on a separate sealed-source cut. Neither projected variant recovered within the 13-sample window. V2 recovered by sample 11 on the two long moves.

**Decision.** Preserve TR-200 and both original Hybrid controls. Keep per-receiver projected sampling for small enumerable sources. Validate true partial visibility and investigate recovery before a preset change. Reject unconditional use of either extreme fallback gate.

### Measurement contract

One Apple Metal 3 adapter, Chrome 159.0.8154.113, native 1920 × 1080, no jitter, no external denoiser or upscaling. The versions, masks and error formulas follow [#305](https://github.com/pmndrs/gi/pull/305). The CSV records the local research commit per run. `support` and `crop` sample the last pose. `curve` and `alt` measure frames 8, 16, 24 and 32 after 64 warm frames. `reveal` and `stable` are pooled absolute RGB errors in separate populations. `moving` pools signed channel errors within 4 × 4 blocks before taking absolute values. Include every matched unsupported pixel. No camera exposure or tone mapping participates.

Dynamic references use 2,048 paths per matched pixel, up to 12 segments. `moving` averages steps 1, 3, 6, 9 and 12. `late` averages errors on the final six stationary samples. `recovery` counts from the last edit through the first three consecutive samples within one point of that late mean. −1 means the window expired. Use `tailBias` to check late energy. `sustained` excludes the first edit and `activeTotal` sums all edit frames. Error values in the CSV are fractions. GPU intervals are µs and `frameMs` is drained host time per frame.
