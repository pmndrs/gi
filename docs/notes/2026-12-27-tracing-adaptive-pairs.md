# Traced Receivers · Adaptive sites and local history

[Per-run metrics](../../bench/results/gi-qual-pairing.csv) · [Coverage controls](https://github.com/pmndrs/gi/pull/308) · [Fixed pairs and emitter controls](https://github.com/pmndrs/gi/pull/309)

## GI-QUAL-1600 · Where should the second site get rays?

The fixed balanced pair from #309 issues four primary rays per site, including when both sites coincide. The new `flex` rule reads the selected pixel offsets after the existing workgroup barrier. If they coincide it evaluates one eight-ray hemisphere and mirrors the same estimate into both columns to preserve gather weight. Otherwise it gives each site four independent strata. The 9 × 9 search looks for a second surface on normal or plane disagreement. The narrower `vacant` rule searches for two surfaces only when the center was invalid. All three rules retain the same two record columns, the same 18-segment path limit and the same hard surface tests.

| Breakfast Room crop | MiB | Split / live tiles | Black of 982 | Block error | First eight variation | GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TR-200 | 0.95 | — | 715 | 77.00% | 4.46% | 7.32 |
| Fixed balanced, 20 px | 1.90 | — | 65 | 16.26% | 1.88% | 6.04 |
| vacant, 20 px | 1.90 | 213 / 5,154 | 65 | 16.44% | 1.57% | 5.96 |
| flex, 20 px | 1.90 | 1,152 / 5,154 | 65 | 17.30% | 1.67% | 5.97 |
| Fixed interleaved, 14 px | 3.94 | — | 41 | 7.15% | 1.20% | 11.11 |
| flex14, 14 px | 3.94 | 1,907 / 10,611 | 41 | 9.45% | 1.41% | 11.02 |

The crop is 128 × 72 consecutive native pixels starting at (896, 504). Only the 982 matching surfaces contribute. The audit checked mirrored RGB, both addresses and eight lanes per live tile. The 20 px adaptive versions issued 41,232 primary rays at the endpoint. The 14 px version issued 84,888. The 14 px control also differs in angular assignment. These timings do not establish a speedup. The adaptive rule changes the sequence, history weight and allocation of the eight rays within a tile. It saves no storage here.

| Original route | TR-200 motion | flex motion | TR-200 reveal | flex reveal | Split / live across observations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Breakfast Room | 3.79% | 3.05% | 16.92% | 15.68% | 4,688 / 20,514 |
| Sponza | 14.49% | 14.30% | 69.28% | 71.19% | 18,234 / 20,736 |
| Bistro Interior | 15.75% | 14.28% | 33.44% | 32.21% | 14,499 / 20,682 |

Sponza had no split tiles with vacant. Motion and reveal errors were 14.92% and 69.51%. Its zero fraction was 2.99% versus 1.24% with flex. Center validity alone missed conflicts. The broad rule improved all three motion scores against TR-200 but worsened Sponza reveal. Both flex pitches measured zero leakage over five frames at 1× and 4× wall extent, with lit controls above 3.83.

## GI-QUAL-1700 · What should survive an edit?

Hard reset is the default for scene edits. For geometry-only changes, short reprojects the last surface match and keeps at most three times the current measurement weight. Local uses the same cap and reduces it toward zero with a smoothstep between 0.25 and 0.65 on RGB difference magnitude divided by the sum of magnitudes. It never uses a frozen pre-edit anchor on that frame. A listed light edit, light overflow, global change or qualifying camera cut still invalidates history across the image. The local test uses relative change after tracing, so it can mistake noise for an edit. The mesh variants include the earlier four secondary emitter samples per vertex. No external filter runs here.

| Edited scene | Hard reset | Short | Local |
| --- | ---: | ---: | ---: |
| Thin strip motion, 32 triangles | 47.01% | 34.66% | 39.76% |
| Through slats, 80 cm | 47.07% | 36.77% | 36.84% |
| Door closes, first frame | 4.89% | 7.11% | 6.69% |

The first held frame after either mesh move returned identical scores across the three policies. The final six-frame errors were also identical at 39.84% and 29.01%. The inherited grid schedule is a suspected confounder even with zero world-grid dispatches. Qualify it separately before attributing those tails to convergence. The local variant cleared the single lamp on the first dark frame and measured 7.09% moving error on the sliding lamp.

The steady variant combines earlier slow-history blending (age above 5.5 instead of 11.5) and softer confidence decay on moving matches. On the room crop, error went from 17.30% to 16.86% and first-eight variation from 1.67% to 1.04%. On the Sponza reversal and cut at seed 7, variation went from 4.00% to 3.82% while motion went from 12.45% to 12.55% and reveal from 54.62% to 55.21%. Keep this as an option for testing.

## Measurement scope

13 pages, 25 rows and 638 timed frames at 1920 × 1080 on Apple Metal 3, Chrome 159.0.8154.113. Longest measured page was 17.20 s. Reference settings follow [the earlier studies](https://github.com/pmndrs/gi/pull/309). Original routes use seed 4 at frames 8, 16, 24 and 32 on the distributed 128 × 72 lattice with 128 paths, 24 bounces and 64 warm frames. The crop uses the endpoint only. The light controls use 512 paths and the moving meshes 2,048 paths with 12 bounces. Motion scores on moving lights average steps 1, 3, 6, 9 and 12. GPU times in the CSV are microseconds and errors are fractions. The listed revisions are isolated experimental commits. The PR publishes only measurements and notes.
