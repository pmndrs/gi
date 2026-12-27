# What the swept field buys at a diffuse receiver

## Tracing (measured)

- **Keep two questions separate.** A swept field can supply indirect lighting at a ray hit. It can also fill unsupported screen pixels. The first use delivered most of Hybrid's room energy. The second rescued a crop that looked acceptable in the route average. In Sponza the same fallback hurt reveal accuracy on every paired seed. A method with a low global error can still lose nearly all the light on one surface.
- **Retain Traced Receivers (TR) as the small-state, deep-transport control.** TR traces from visible surfaces, follows paths with roulette, accumulates receiver histories and reconstructs screen irradiance. There is no radiance cascade or world-space lighting field in this path. It spends 0.95 MiB on solver buffers. In Sponza and Bistro it lost to the simpler quarter-depth control on motion and reveals across all three seeds.
- **Keep the full Hybrid as a bounded-room reference and the hits-only mode as a Sponza experiment.** Archive the historical two-segment Sweep preset as a standalone candidate. Its limited transport depth leaves the case for deeper sweeping open. Keep the existing renderers unchanged. The next test with a concrete payoff is estimating when a screen pixel lacks geometric support, then checking the cost and false positives of a selective fallback against both always-on and never-on controls.

[Per-run metrics](../../bench/results/gi-qual-scorecard.csv) · [Analytic and light retirement controls](https://github.com/pmndrs/gi/pull/304) · [TR-200](https://github.com/pmndrs/gi/pull/303)

### Paired native results

Each entry uses the median of three runs, seeds 4–6. Time covers the solver including its own filtering. The separate frame measurement includes the host. Motion uses normalized RGB block error. Reveals and stable surfaces use absolute per-sample RGB error, so those percentages are not directly comparable to motion.

| Scene and method | Median / p95 ms | MiB | Moving | Reveals | Stable | Endpoint bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Breakfast Room · TR | 5.88 / 6.27 | 0.95 | 3.79% | 15.88% | 8.49% | −2.18% |
| Room · Hybrid | 5.41 / 5.82 | 23.25 | 3.91% | 11.79% | 8.22% | −0.40% |
| Room · Hits only | 4.64 / 5.20 | 23.25 | 4.59% | 14.20% | 8.95% | −1.69% |
| Room · Quarter | 5.32 / 6.16 | 2.64 | 58.56% | 59.88% | 58.27% | −60.15% |
| Sponza · TR | 4.19 / 5.44 | 0.95 | 14.49% | 69.70% | 37.20% | +0.58% |
| Sponza · Hybrid | 5.94 / 6.27 | 23.25 | 10.96% | 65.35% | 31.72% | −1.43% |
| Sponza · Hits only | 5.70 / 6.24 | 23.25 | 10.62% | 53.81% | 31.70% | −2.86% |
| Sponza · Quarter | 7.66 / 8.57 | 2.64 | 11.07% | 59.06% | 32.86% | −0.90% |
| Bistro Interior · TR | 8.01 / 8.41 | 0.95 | 15.52% | 33.46% | 33.70% | +0.42% |
| Bistro · Hybrid | 14.24 / 14.59 | 23.25 | 11.09% | 27.76% | 28.19% | −1.32% |
| Bistro · Hits only | 14.02 / 14.45 | 23.25 | 11.81% | 29.44% | 29.37% | −3.90% |
| Bistro · Quarter | 18.88 / 20.12 | 2.64 | 12.59% | 31.18% | 30.38% | −3.29% |

Room TR saved 96% of the reported Hybrid state but lost 4.09–4.35 percentage points on reveals. In Sponza enabling fallback cost 9.92–12.38 points on reveals relative to hits only. In Bistro the same choice improved reveals by 1.52–2.00 points. Both Hybrid configurations exceeded the 12 ms Bistro limit. Sponza V2 took 14.02 ms with 8.20% moving error over the three seeds. There is no measured equal-time comparison to V2 at 8 ms there.

### Other controls

Seed 4 only. Cells show moving error and median solver ms. A dash marks an excluded timestamp. Memory is the reported solver allocation. Ranges cover different scene configurations.

| Control | Breakfast Room | Sponza | Bistro Interior | MiB |
| --- | ---: | ---: | ---: | ---: |
| Historical Sweep | 53.61% / 4.13 | 27.49% / 3.55 | 24.75% / 4.45 | 51.02 |
| Split RC | 24.28% / 5.82 | 9.66% / 12.76 | 12.53% / 27.06 | 233–457 |
| Split RC V2 | 24.61% / 6.74 | 8.27% / 14.37 | 10.61% / 28.80 | 268–524 |
| GI-1 hash grid | 59.16% / — | 10.73% / 31.98 | 12.33% / 49.70 | 1,431 |
| GI-1 SHaRC | 18.62% / — | 10.24% / 29.47 | 11.65% / 44.91 | 427 |
| TR 14 px early roulette | 3.48% / 10.74 | 11.77% / 6.75 | 13.90% / 15.36 | 1.97 |
| TR 20 px late roulette | 3.98% / 6.12 | 14.04% / 4.86 | 14.96% / 11.39 | 0.95 |
| Two-segment 7 px paths | 58.87% / 4.80 | 56.93% / 3.93 | 60.83% / 9.44 | 16 B uniform |

For the seed-4 screen of the original presets, the points unbeaten on both time and motion were fallback-only, Sweep, hits, Hybrid, TR and 14 px TR in the room. Sponza retained Sweep, TR, late TR, grid-disabled, hits, Split and V2. Bistro retained Sweep, TR, late TR, hits, Hybrid and V2. These sets include visibly poor low-cost options. They exclude suspect timings and unfiltered paths. Nearest-block path controls have no history, update one jittered surface per 5 × 5 or 7 × 7 block and show severe temporal noise. A full-pixel path smoke test and GI-1 raw diagnostic did not qualify either as a cost-matched entrant.

### Attribution and failure cases

**Deep transport.** Compared with 24 segments, two segments missed 58.3% of the room energy versus 1.3% in Sponza and 1.6% in Bistro on seed 4. With the Hybrid receiver settings, moving error in the room was 76.32% with neither grid use, 75.03% with fallback only, 4.51% with hits only and 3.84% with both. The hits and grid-disabled modes use local fill at unsupported pixels. In a separate static test, doubling and quadrupling the field extent without changing geometry raised Hybrid error from 3.29% to 7.04% and 14.24%. TR stayed at 3.47%.

**Coverage.** At the endpoint, the central 128 × 72 native crop in the room had 982 matched samples and zero classified reveals. The fraction with zero RGB was 72.81% for TR, 75.97% at 14 px, 100% at 12 px quarter and 99.08% for hits only. Full Hybrid and fallback only both filled every matched sample and recorded 14.95% block error. A shifted whole-frame sample grid still gave 3.81% TR and 3.90% Hybrid moving error. This is a localized support failure. The small crop and large rejected fraction preclude treating its percentage as scene-wide coverage. An initial crop page failed because the ratio against an all-black self-hold was undefined. The rerun omits that ratio and keeps the full reference penalty.

**Temporal behavior.** A seed-7 forward move, reversal, fast turn and cut ended with a 32-frame stop. During the first eight stopped frames TR varied 1.34%, 3.99% and 5.35% in room, Sponza and Bistro. Full Hybrid varied 0.46% in the room. Hits only varied 3.06% and 4.34% in Sponza and Bistro. In Bistro, first stopped TR error was 18.88%, falling to 15.65% by frame eight and 14.29% after averaging the last six. Previously visible surfaces were also worse than hits only. Denoising the reveal mask alone cannot address the measured deficit.

**Edits.** With a two-room point light switching on, first-frame error was 5.3% for TR, 3.5% for Hybrid, 85.1% for V2 and 99.3% for SHaRC. TR and Hybrid reached three consecutive frames within one point of their late error by frame seven. During a 12-frame lamp translation TR averaged 6.9% at sampled poses with 1.67 ms sustained median versus 3.5% at 3.45 ms for Hybrid. V2 and SHaRC retained substantial old light as the reference dimmed. On a door step, late errors were 3.5%, 1.9%, 19.7% and 22.9% respectively in the switch-on order. The alpha checker is a separate static cutout control. Moving foliage remains untested.

**Thin mesh source.** The unregistered 4 cm wide, 2 m long emitter moved 0.5 mm per step over 12 frames. Over seeds 7 and 8, sampled moving error was 65.7–66.0% for TR, about 63% for Hybrid and 20.7–22.3% for V2. Half-reference disagreement was about 10% at the endpoint despite 2,048 paths. The large ordering repeated. Fine differences remain unresolved. TR excludes the registered-panel shortcut.

**Ray counts.** In separately instrumented replays after 12 warm frames, TR averaged approximately 41k first rays per frame in all scenes. It traced about 159k additional segments in the room, 9.9k in Sponza and 8.0k in Bistro. The Hybrid receiver pass traced 137–139k first rays and used field lookups. That count excludes grid construction. Quarter traced 113–115k first rays and continued about a quarter of hits. Counts average the first four moving frames. Hit counts identify direct-light evaluations. Shadow queries inside the shared light module were not instrumented.

### GI-QUAL-400 experiments

**Two receivers per 20 px tile.** A workgroup still uses 64 initial lanes per eight tiles. One site keeps the center, the second searches four axial offsets eight pixels away for a different surface with little neighbor support. The two histories get four alternating angular strata each. With no candidate they coincide. The paired design retains TR's original invalid-center rule. The coincident `trTwin` control separates the second history and fixed allocation from relocation. All comparisons use measured valid rays. On the room route the paired estimator executed 154,200 first rays across scored poses versus 155,388 for Latch, a difference under 1%.

On seeds 4, 8 and 9 the room's zero-RGB fraction fell from 0.93% to 0.58% and reveal error fell by 0.68–1.07 points. But the original crop still had 72.81% zero RGB. Memory doubled to 1.90 MiB. In Sponza on seed 4, pairing improved over coincident histories (15.07% versus 15.72% motion), yet lost to Latch (14.49%). Bistro motion improved from 15.75% to 15.27%, still behind Quarter. Early variation after a Sponza cut rose from 3.99% to 4.16%. The seed-8 thin emitter still had 66.6% moving error. Keep TR-200 unchanged.

**Transfer to Hybrid.** With Latch on the same Hybrid front end, the room's seed-4 motion errors were 76.24% for neither grid use, 75.24% for fallback alone, 4.31% for hits alone and 3.84% for both. Each executed 519,656 first rays across the four poses. Extending the field 4× still produced 14.21% error with both enabled and 0.21% peak carryover on the wall cut. Sponza hits-only reveal error went from 53.81% to 54.29%. This transfer does not earn a default.

### Decision on a held-out camera path

Seed 10 used the reverse direction with nonlinear speed. No tuning used this route. The room's moving / reveal errors were 3.78% / 15.10% for TR, 3.68% / 14.19% for the paired sites and 3.65% / 11.57% for Hybrid. In Sponza, hits only reached 9.90% motion at 5.59 ms. V2 reached 7.56% at 13.82 ms. In Bistro, TR took 7.91 ms with 15.85% error and Hybrid took 14.04 ms with 11.57% error.

**No preset earned general integration.** Preserve TR-200. The priority is understanding the lost surface support and the source-sampling failure. A new solver should have to beat the room's hits-only and full-field controls on both the narrow crop and the general view. In Sponza it must preserve the reveal advantage of disabling fallback. In Bistro it needs to pass 12 ms without reverting to quarter-depth quality. Until then a denoiser or upscaler would confound the source of the missing signal.

### How to read the measurements

The dataset uses Apple Metal 3 and Chrome 159.0.8154.113, native 1920 × 1080, no jitter or upscaler. Each candidate ran alone with its own history on a common viewer camera, positions and normals. The comparison uses diffuse irradiance before albedo, scene direct light and tone mapping. The sample grid selects the middle pixel of each 15 × 15 cell. The reference traces 128 paths to 24 segments on matched surfaces. It shares scene infrastructure with the estimators. The fixture controls provide a separate analytic check. The CSV keys have the form `qual/protocol/method/seedN/metric`, with an additional extent component where applicable. Ratios are fractions. A missing or −1 population score means no usable denominator.

- **Motion and holds.** `curve` warms for 64 frames, moves for 32 and scores frames 8, 16, 24 and 32. Endpoint bias uses a fresh 32-frame hold averaged over its final six frames. `match` repeats independent holds at all four poses on selected methods. `post` metrics continue the original history for 32 stationary frames. `stress` changes camera direction and cuts. `alt` follows a held-out reverse path with nonlinear speed. `crop` evaluates the final pose at consecutive pixels starting at (896, 504). `shift` moves the sample offset from (7, 7) to (2, 12).
- **Errors.** For each 4 × 4 block, accumulate signed RGB differences per channel, take absolute values and sum over the image. Divide by summed reference energy. The reveal partition uses previous-camera visibility of today's surfaces. Stable and ambiguous samples are kept distinct. Unsupported pixels within the shared mask count in full. `dark` counts exact zero RGB, which can also be physically correct. `noise` compares the two reference halves. Use this only to diagnose reference noise. In seed-4 room, Sponza and Bistro motion the half differences were 3.35%, 9.95% and 14.55%. Small method differences are inconclusive.
- **Edits.** Dynamic references use 512 paths to 12 segments except for the 2,048-path strip. The emitter has no registered analytic lights. For translation the moving metric averages steps 1, 3, 6, 9 and 12. `gain` and `loss` are absolute mean-channel errors on common pixels changing by at least 25% of the larger local or scene mean, normalized to the brighter side. These are image-space populations and can include surface changes. `recovery` counts from the final edit until three consecutive samples lie within one point of the final six-frame mean error. −1 means no recovery during 13 samples. `activeTotal` sums all edit frames in µs and `sustained` omits the first translation frame.
- **Timing.** `us`, `p95`, `peak` and `departure` are GPU µs. The distribution excludes departure. `frameMs` measures host time per frame over four drained eight-frame windows excluding capture reads. It includes browser pacing. Display latency remains unmeasured. Seed-4 TR took 16.47, 16.55 and 45.42 ms per host frame. In small scenes some cache timestamps dropped to about 44 µs. A sub-250 µs sample after departure excludes that run's GPU times. Both room cache configurations measured about 17.16 ms per host frame. Separate `rays` runs carry instrumentation and are excluded from timing.
- **Storage.** `bytes` reports solver buffers and textures with built-in history, filtering and solver scratch where exposed. Do not add `scratch` again. The common RGBA16F irradiance output alone costs 15.82 MiB. Host position, normal, depth, presentation textures and shared geometry also sit outside the solver figures. GI-1 includes its own output and exports it to the common destination. These figures do not establish whole-renderer peak residency.
- **Revisions.** The CSV commit identifies the isolated harness snapshot. The measured TR-200 baseline is `477e3449`, fixed 20 px pitch, early roulette up to 18 segments and one movable site with static history retention (`tr20xrrLatch`). Quarter uses 12 px pitch with one in four paths eligible for another segment. Hybrid uses swept hit lighting and fallback. `pure` is the historical 32³ two-segment Sweep at q96. The cache snapshot at `3b7398f1` uses separate GI-1 hash and SHaRC backends with GI-1 second rays, native denoising, depth motion, no SSGI or stacked fallback. Object velocity is unavailable. `stock` and `wave` use a second cascade bounce with 65,536 probes and fixed levels in Sponza and 32,768 with adaptive levels elsewhere. WaveSpan60 comes from CMP.62 snapshot `e010e42a`. No claim covers later CMP revisions.
- **Decision thresholds.** Median GPU budgets are 8 / 8 / 12 ms. TR must stay under 4 MiB and meet 5% motion and 3% absolute held bias in the room, then beat Quarter on motion and stay within one point on reveals elsewhere. A general recommendation requires a material gain of 20% time, 75% peak bytes or 15% motion at comparable other costs. Regressions may not exceed one point on motion, holds or reveals, 0.5 on stable pixels, 0.1 on stationary variation, one recovery frame or 10% p95. Any new steady leak disqualifies the candidate. None cleared the initial gates. We did not pursue five fresh confirmation seeds, a second GPU, external denoising or upscaling. There is no production recommendation.

Seven overlapping TR-200 runs reproduced motion, reveal, stable, matched count, bytes, first rays, zero fraction and post-stop error exactly. The research PR contains the results and interpretation. Solver branches, reference captures and the contact sheet stay in the isolated worktree.
