# Traced Receivers · What goes wrong on newly visible surfaces?

[Per-run measurements](../../bench/results/gi-qual-disocclusion.csv) · [GI-QUAL-2000 control](https://github.com/pmndrs/gi/pull/311)

## GI-QUAL-2100 · Separate geometric support from history

The control is the 20 px adaptive pair from GI-QUAL-2000, labeled `inspect` for this additional readback. The reference classifies a current surface as newly visible if it lies in the previous field of view and an old-camera ray hits something closer. Ambiguous cases are excluded from this population. The solver never sees that label. Reveal error sums absolute RGB error over those samples and divides by their summed reference RGB. This differs from the block score used for overall motion.

| Original route | Reveal samples | Moving reveal | Stationary reveal | Moving against stationary |
| --- | ---: | ---: | ---: | ---: |
| Sponza | 807 | 71.17% | 48.97% | 53.28% |
| Breakfast Room | 346 | 15.69% | 12.68% | 10.41% |
| Bistro Interior | 2,423 | 32.31% | 29.70% | 22.70% |

At each of the four poses a separate cold-start hold runs 32 frames and averages the last six. Both scores use the original moving-frame mask. The last column uses the same reference energy denominator. These magnitudes do not add. Reference noise, spatial error and residual sampling variance remain in the stationary score.

The diagnostic reads both filtered records per tile and reconstructs the 3 × 3 gather weights using recorded offsets, positions and normals. Weak means total weight below the existing fill threshold of 0.12. Among the rest, young means weighted history of at most two equivalent eight-ray samples. The third group has more history. This is a CPU classification using the native 20 px lattice. It describes support at the pixel and does not identify the age of a particular world surface.

| Share of total reveal error | Weak | Young | More history |
| --- | ---: | ---: | ---: |
| Sponza | 21.59% | 54.11% | 24.30% |
| Breakfast Room | 15.20% | 10.22% | 74.58% |
| Bistro Interior | 10.42% | 18.48% | 71.10% |

In Sponza 456 of 807 samples were young and 100 were weak. The young group had 80.45% normalized error and excess brightness contributed 72.81% of that absolute RGB error. A pure coverage fix would leave most of this error in place. The age distribution in Bistro and Breakfast Room makes them important controls.

## GI-QUAL-2200 · Two allocation tests

- `neighbors` keeps both sites if the tile center is invalid. Otherwise it checks the first conflicting candidate against four neighboring centers. With at least two compatible neighbors, the original site receives all eight primary rays.
- `priority` assigns six rays to the site with at most one unit of history if its partner has at least three. The partner receives two. Both sites retain independent full hemispheres. Other pairs stay at four each. Coincident sites keep one eight-ray estimate.
- `combine` applies both rules. The readback checks eight rays per live tile and counts six-plus-two transfers across the four observations.

| Sponza | Motion | Reveal | Split tiles | Transfers |
| --- | ---: | ---: | ---: | ---: |
| GI-QUAL-2000 | 14.29% | 71.17% | 18,234 | 0 |
| Neighbor test | 14.31% | 71.24% | 16,435 | 0 |
| History priority | 14.28% | 70.24% | 18,234 | 1,854 |
| Combined | 14.24% | 70.49% | 16,435 | 1,803 |

Priority reduced Breakfast Room reveal from 15.69% to 15.51% but raised Bistro reveal from 32.31% to 33.78% and motion from 14.24% to 14.75%. Both individual rules left 65 zero samples among 982 matched pixels in the separate room crop. Keep the GI-QUAL-2000 split as the comparison default. The transfer changed sample identities as well as counts. Small single-stream gains need replication.

## Scope

Eight pages, ten solver rows, 320 timed frames. All ran at 1920 × 1080 on Apple Metal 3 with Chrome 159.0.8154.113. Seed 4, 64 warm frames, 128 reference paths to depth 24. Routes score frames 8, 16, 24 and 32 on the distributed 128 × 72 lattice. The contiguous crop starts at (896, 504) and scores only the endpoint. The solver uses 1,991,024 bytes with no world field, external denoiser or upscaler. CSV timing is GPU microseconds. Errors and shares are fractions. The group Error, Ref and Excess fields are sums in linear RGB. The experimental commits and raw captures remain local. No production changes are proposed.
