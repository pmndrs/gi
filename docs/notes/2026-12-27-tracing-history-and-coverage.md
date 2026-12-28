# Traced Receivers · Editing light and recovering missed surfaces

[Per-run metrics](../../bench/results/gi-qual-history.csv) · [Earlier surface analysis](https://github.com/pmndrs/gi/pull/306) · [Filter controls](https://github.com/pmndrs/gi/pull/307)

## GI-QUAL-1100 · Choose when to reset the external denoiser

The TR-200 receiver solver still sees the full scene edit. Only the optional GI-1 image filter changes its response. `selective` resets the whole filter on a listed light edit, overflow or global change and gives geometry-only edits the usual short history. `selectSource` applies this rule with the small-list projected emitter estimator. `largeSource` also resets for emitting regions that moved over 1 cm or have no displacement bound. No branch inspects the scene name or reference. These are frame-wide decisions. A spatially localized reset remains open.

| Edit | Soft history | Always reset | Light edits only | Hard resets in selective run |
| --- | ---: | ---: | ---: | ---: |
| Lamp off, first residual | 75.57% | 0% | 0% | 1 |
| Sliding lamp | 97.83% | 6.85% | 6.85% | 12 |
| Thin emitter, 6 mm | 26.38% | 34.46% | 26.38% | 0 |
| Through slats, 80 cm | 29.68% | 32.45% | 29.68% | 0 |
| Door close, first frame | 7.12% | 4.58% | 7.12% | 0 |
| One of two lights off, first frame | 299.17% | — | 5.30% | 1 |
| Lamp on, first frame | 74.80% | — | 5.23% | 1 |

Shutoff residual divides energy by the original reference. Other rows use normalized block error against the new reference, so a bright ghost can exceed 100%. Dropping one of two lamps changed mean reference energy from 4.149 to 0.839. Error over the final six frames fell from 20.99% to 3.24%. The large-move rule reset all 12 grille frames and reproduced the worse always-reset result. For the door, light-only recovered to 2.99% late error versus 3.04% for always reset. Investigate blockers separately.

The moving rows average observations at steps 1, 3, 6, 9 and 12. The reference uses 512 paths for lamp and door cases, 2,048 for thin meshes, with depth 12. Original soft and hard controls use the same reference seeds from #307. The last two soft controls were rerun alongside the candidate. All filtered configurations here take about 167.06 MiB with the external reconstruction stage included.

## GI-QUAL-1200 · Recover a different surface in the same tile

Keep the 18-segment limit, early roulette, surface acceptance tests and 64 primary lanes per group of eight tiles. `scan` keeps valid centers and searches a fixed 9 × 9 lattice in empty tiles, taking the first valid surface. `duo` uses the same first site, then looks for a surface failing the first site's tighter normal or plane compatibility test. It splits eight lanes into four per site even when both sites coincide. The two records have separate histories. This removes the TR-200 latch selection and its adaptive lane split in the paired case. `fine` and `denseDuo` increase tile density. All four run without a world field or external filter.

| Breakfast Room crop | Pitch | MiB | Zero of 982 | Block error | First eight variation | Primary rays at endpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TR-200 | 20 | 0.95 | 715 | 77.00% | 4.46% | — |
| Eight-neighbor rescue | 20 | 0.95 | 430 | 51.37% | 3.20% | — |
| scan | 20 | 0.95 | 188 | 26.90% | 2.42% | 41,276 |
| duo | 20 | 1.90 | 65 | 16.46% | 1.87% | 41,232 |
| fine | 10 | 3.80 | 201 | 27.20% | 2.13% | 161,168 |
| denseDuo | 14 | 3.94 | 41 | 7.15% | 1.20% | 84,888 |

Only 982 pixels in the 128 × 72 consecutive crop starting at (896, 504) matched the reference surface. Counts and errors refer to those pixels, while the GPU handles the full 1920 × 1080 image. At the endpoint the denser pair had about half the primary work of fine and lower error. Recorded motion medians on these crop runs were 5.89, 6.13, 19.89 and 11.11 ms for scan, duo, fine and denseDuo respectively. Single-run timings are descriptive. Memory counts solver allocations only.

| Moving route, seed 4 | TR-200 | scan | duo | TR-200 reveal | scan reveal | duo reveal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Breakfast Room | 3.79% | 3.44% | 3.18% | 16.92% | 17.40% | 15.44% |
| Sponza | 14.49% | 14.56% | 15.63% | 69.28% | 69.65% | 73.75% |
| Bistro Interior | 15.75% | 15.47% | — | 33.44% | 33.57% | — |

These are 128 × 72 distributed samples of a native image at frames 8, 16, 24 and 32 after a 64-frame warm-up. Reference paths use depth 24 and 128 samples, including the saved seed-4 Bistro reference. The paired search reduced the Sponza zero fraction from 2.72% to 1.12%, yet worsened motion and reveal error there. Carry the pair as a coverage experiment and keep TR-200 as the control. Both scan and duo measured zero far-side energy across five frames after the sealed-wall cut at 1× and 4× extent. Lit-side means were 3.85 and 3.92.

## Scope

13 GPU pages, 24 rows and 584 timed frames on Apple Metal 3, Chrome 159.0.8154.113, each under 14 seconds. The CSV identifies local research commits, method, seed and protocol. GPU times are microseconds. Errors and zero rates are fractions. Site counts sum the scored observations. Seeds vary the material and reference draws. The receiver sequence follows the solver frame counter. The runtime and raw captures remain in the isolated research checkout. These measurements support further qualification only.
