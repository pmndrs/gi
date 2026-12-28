# Traced Receivers · Compact history and receiver density

[Per-run data](../../bench/results/gi-qual-temporal.csv) · [Reveal diagnostic](https://github.com/pmndrs/gi/pull/312) · [GI-QUAL-2000](https://github.com/pmndrs/gi/pull/311)

## GI-QUAL-2300 · Filter behavior

The original Sponza trial in #312 found that adequately supported pixels with little history accounted for 54% of reveal error. Overestimates contributed 73% of that group's absolute RGB error. Start with the GI-QUAL-2000 allocation, without the ray transfers tested in #312.

- `focus` triples the spatial cost exponent when blending previously matched records. It keeps the hard history rejection thresholds.
- `narrow` reduces the footprint of the display prefilter by increasing the distance and plane penalties.
- `root` averages square roots per channel and squares the result in the display prefilter. This favors lower values whenever the contributing samples disagree. It does not write compressed values back into ray history.
- `adaptive` mixes that estimate with the arithmetic mean for young sites, increasing the correction as the two estimates diverge. It fades from full eligibility at age 1 to none at 5.
- `fresh` uses only history weight to blend the two estimates, fading out between 0.5 and 1.75 units. One unit is one full tile batch. A split site gets half a unit per ordinary frame.

| Sponza, 20 px | Motion | Reveal | Stable | Signed bias |
| --- | ---: | ---: | ---: | ---: |
| GI-QUAL-2000 replay | 14.29% | 71.17% | 35.85% | +2.74% |
| focus | 14.60% | 71.18% | 36.06% | +2.72% |
| narrow | 14.91% | 72.71% | 37.02% | +2.50% |
| root | 15.09% | 66.49% | 35.87% | −3.93% |
| adaptive | 14.96% | 67.58% | 36.03% | −1.98% |
| fresh | 14.52% | 66.74% | 35.75% | −1.64% |

Compression made the image darker. Its better Sponza reveal result came with worse overall motion. On the original Breakfast Room and Bistro routes, adaptive scored 3.05% and 14.17% motion versus 3.05% and 14.24% for the control. Reveal scores changed from 15.69% to 15.76% and from 32.31% to 32.19%. There is no compelling cross-scene case for a universal nonlinear filter.

## GI-QUAL-2400 · Separate density from the ray budget

The 14 px pair uses 4,133,744 bytes (3.94 MiB) versus 1,991,024 bytes (1.90 MiB) for 20 px. Both retain current, previous and anchor receiver records without an external filter or upscaler. `fineJoint` uses the existing eight primary rays per tile. `halfFine` packs sixteen four-ray tiles into one workgroup. A split tile gets two independent hemisphere strata per site. History weight uses the tile budget as its denominator to keep a new site eligible at 0.5. Equal history weights therefore represent fewer rays in the half-budget run.

| Original route | 20 px × 8 motion / reveal | 14 px × 8 | 14 px × 4 |
| --- | ---: | ---: | ---: |
| Breakfast Room | 3.05% / 15.69% | 2.76% / 14.03% | 3.09% / 15.97% |
| Sponza | 14.29% / 71.17% | 11.82% / 62.39% | 14.94% / 74.08% |
| Bistro Interior | 14.24% / 32.31% | 13.30% / 30.41% | 13.76% / 33.72% |

Sponza used 165,888 primary rays at 20 px, 344,448 at 14 px with eight rays and 172,224 at 14 px with four, summed over four scored frames. Halving the tile budget produced 3.82% more primary rays than the original control. The receiver count, secondary work, random sequence, history normalization and filter footprint still differ. Motion and reveal did not consistently improve at this approximate work match.

At 14 px, fresh compression (`fineFresh`) improved Sponza reveal to 60.84% with motion error of 12.22% and signed bias of −1.30%. The four-ray equivalent (`halfFresh`) reached 69.38% reveal, 15.67% motion and −4.03% bias. Both uncompressed dense variants left 41 zero pixels among the 982 matched room crop samples at seed 19, down from 65 for GI-QUAL-2000. Crop error was 9.57% with eight rays and 10.25% with four versus 17.75% for the 20 px pair. The respective first-eight stopped variations were 1.41%, 1.81% and 1.67%.

### Sponza reversal and cut, seed 7

| Configuration | Motion | Reveal | First eight variation | Post-stop error | Median GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| GI-QUAL-2000 joint | 12.44% | 54.57% | 4.00% | 8.90% | 4.12 |
| halfFine | 13.00% | 58.91% | 5.42% | 8.29% | 4.40 |
| halfSlow | 13.02% | 59.78% | 5.13% | 8.30% | 4.46 |
| fineJoint | 9.90% | 51.59% | 3.57% | 7.50% | 7.21 |
| fineAlt | 9.89% | 52.75% | 3.54% | 7.44% | 7.46 |
| denseSlow | 9.98% | 51.98% | 3.39% | 7.53% | 7.27 |
| Preserved CMP.62 V2 | 9.05% | 47.71% | 3.57% | 6.71% | 14.11 |

The V2 row uses the historical WaveSpan60 snapshot and device, from [the earlier qualification](https://github.com/pmndrs/gi/pull/305). These are separate runs. `fineAlt` changes only the receiver random draws using the previous stream XOR. `halfSlow` and `denseSlow` introduce the earlier slow-history blend and softer moving confidence decay from [#310](https://github.com/pmndrs/gi/pull/310). The extra stability comes with a small motion and reveal regression. The unmodified eight-ray dense result reproduced across the two receiver streams. Matching one V2 variation score at displayed precision does not establish equivalent image quality.

### Edit and wall controls

| Test | GI-QUAL-2000 | Dense, eight rays | Dense, four rays |
| --- | ---: | ---: | ---: |
| Door close, first frame | 4.89% | 4.25% | 5.76% |
| Sliding lamp, moving | 7.09% | 5.73% | 7.93% |
| Slatted emitter, moving | 36.37% | 31.92% | 35.68% |
| Slatted emitter, last six | 30.39% | 27.39% | 32.30% |

The dense lamp and door trials hard-reset on edits. Both mesh variants (`fineMesh` and `halfMesh`) retain short history on all 12 source moves and add the 32-triangle list and bounds from #311. No inherited grid resets appeared during holds. The complete uniform list is a requirement for the specialized mesh test. It does not support arbitrary textured emitters. The two dense tile budgets measured zero far-side leakage for five frames at both wall extents. Both lit controls were 3.823. Memory remains below 4 MiB including the extra 2,112-byte light table.

## GI-QUAL-2500 · Alternate routes, seed 10

The camera reversed direction and varied speed. Each cell gives motion error / reveal error / median GPU milliseconds. The 20 px rows come from the preserved GI-QUAL-2000 runs.

| Scene | 20 px × 8 | 14 px × 8 | 14 px × 4 |
| --- | ---: | ---: | ---: |
| Breakfast Room | 2.98% / 15.21% / 6.29 | 2.75% / 13.69% / 11.02 | 3.08% / 14.57% / 6.24 |
| Sponza | 12.60% / 56.73% / 3.97 | 10.49% / 49.88% / 7.18 | 13.65% / 62.72% / 4.23 |
| Bistro Interior | 13.69% / 31.28% / 8.49 | 12.78% / 28.70% / 15.88 | 14.18% / 31.94% / 8.82 |

The eight-ray dense layout reduced both errors on all six original and alternate scene routes. On the alternate routes the cost rose 75–87%. The historical CMP.62 V2 result still leads alternate Sponza at 7.56% motion and 38.53% reveal. The four-ray dense version lost motion accuracy in all three alternate scenes. Keeping a comparable primary ray count by spreading it across more sites is a poor trade here.

On alternate Sponza, `fineFresh` reached 48.72% reveal but motion worsened to 11.46% and signed bias changed from +1.11% to −3.58%. The first capture had 496 reveal samples but pooled reference energy of 29.7331 versus 29.8094 for the control. That 0.26% difference exceeded the 0.1% tolerance. We excluded that capture and replayed the same configuration once. The replay matched the control. The cause of the discrepancy remains unknown.

**Decision.** Keep GI-QUAL-2000 as the default comparison and retain `fineJoint` as an optional quality experiment. The next test should add eight-ray sites selectively near visibility boundaries using signals available to the solver. Cap total work, include scheduling and storage overhead, and compare against both uniform layouts. Check Bistro time and Sponza reveal and post-stop stability before expanding scope.

### Measurement scope

All new trials used Apple Metal 3 and Chrome 159.0.8154.113 at native 1920 × 1080. Method allocations count solver buffers and exclude the shared scene, acceleration structures and input textures. These are requested bytes. The figures do not measure driver residency. No external denoiser, upscaler or world grid ran in the new variants.

The camera trials use a distributed 128 × 72 lattice and 128 reference paths to depth 24. Original, reversal and alternate runs use seeds 4, 7 and 10 respectively. They warm for 64 frames and evaluate frames 8, 16, 24 and 32. The alternate Bistro references are cached and rechecked against the raster match and visibility masks. Motion error averages normalized block error. Reveal and stable errors pool per-channel absolute differences over their own reference energy. Newly visible samples must be inside the previous camera frustum and hidden behind a closer hit. First-eight variation measures change between successive images after stopping. Post-stop error scores the average of the last six of 32 stopped frames. The room crop uses consecutive pixels at the endpoint. All scores use linear irradiance before display processing.

The mesh test moves an 80 cm distance in 12 steps behind slats with 2,048 reference paths. Door and lamp tests use 512 paths to depth 12. The moving scores average steps 1, 3, 6, 9 and 12. GPU motion times exclude the first moving frame. CSV times are microseconds, errors are fractions and `rays` counts primary samples only on audited frames. Reference noise remains in the comparisons. Single-device, single-run timing differences are descriptive. The measured commits are in the isolated checkout. The PR includes research only.


This reconstruction series includes 31 accepted pages, 41 solver rows and 1,182 traced frames. The rejected capture is excluded from the CSV.
