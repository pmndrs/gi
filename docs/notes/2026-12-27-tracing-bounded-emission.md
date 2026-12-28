# Traced Receivers · Bounded mesh emission and motion qualification

[Per-run metrics](../../bench/results/gi-qual-transport.csv) · [Edit and coverage controls](https://github.com/pmndrs/gi/pull/308) · [Small-list estimator](https://github.com/pmndrs/gi/pull/306) · [Original scene routes](https://github.com/pmndrs/gi/pull/305)

## GI-QUAL-1300 · Sample a complete mesh list

The original projected estimator sums all triangles with a visibility ray to each centroid. Its experimental host caps the list at 12 triangles. The new branch uses a cumulative distribution weighted by world area times the sum of RGB radiance, with 64 bytes per triangle and a 512-triangle cap. The CPU discovers and packs the full list, including updates during motion. At each sampled vertex a binary search selects one triangle and remaps the selection variate to sample its area. Reweight by area over discrete probability and the two cosines over squared distance. Test visibility to the sampled point. This replaces the corresponding hit-emission contribution. Sky and ordinary lamp terms remain.

`binary` uses independent draws. `strata` stratifies the first emitter choice across the site's lanes. Both use an independent draw at each secondary vertex. A larger triangle count changes the order and location of the samples even at fixed seed. Table cost grows from 128 bytes for two triangles to 32 KiB for 512. Each lookup takes at most nine binary decisions. Discovery, uploads and CPU setup remain outside GPU timestamps. The 512 count was tested in this environment. No portability claim is made for smaller uniform binding limits.

| Motion error | TR-200 | binary | strata | Reference split error at endpoint |
| --- | ---: | ---: | ---: | ---: |
| Thin strip, 2 triangles | 65.97% | 56.32% | 56.52% | 9.93% |
| Same strip, 32 | 65.97% | 51.58% | 51.97% | 9.93% |
| Same strip, 512 | — | 58.03% | 57.31% | 9.93% |
| 32 through slats | — | 56.35% | 57.15% | 12.55% |
| Moving strip plus fixed blue, 34 | 55.09% | 53.08% | 52.31% | 8.56% |

The two-triangle binary result reproduced the earlier linear area sampler to displayed precision. The original projected estimator reached 34.41% on that case. Keep it for small complete lists. Subdivision kept the same 4 cm × 2 m emitting rectangle. In the 34-triangle case the last-six-frame error increased from 34.14% for TR-200 to 40.52% and 40.14%. The slatted case retained 13.33% and 12.57% excess energy in its final six-frame average. Both estimators measured zero far-side energy at both sealed-wall extents with lit controls above 1.63.

These are constant-radiance, two-sided fixtures with ordinary opaque geometry. The specialized mode requires a complete table of fixed length. It rejects missing or unsupported lists, including emissive maps, multi-material emitters, alpha tests and counts above the cap. It also rejects collapsed probability intervals. Real-scene tests below keep ordinary hit emission. They cannot establish source sampling performance on textured assets.

## GI-QUAL-1400 · Separate secondary sampling, filtering and geometry

`multi` keeps the stratified primary draw and takes four stratified samples per secondary vertex before roulette. This can add three visibility rays per evaluated vertex. `meshPost` adds the GI-1 image filter and the edit rule from [#308](https://github.com/pmndrs/gi/pull/308). For an emitter transform the filter keeps its history short. The solver still reacts to the geometry edit.

The earlier `duo` splits even and odd cosine strata between the two sites. When the sites land on different surfaces each sees only part of the hemisphere sampling pattern. `balanced` gives each site its own four strata spanning the whole hemisphere and separate random identity. `pairPost` adds the same filter to balanced. `bothRaw` combines balanced with multi, and `bothPost` adds the filter. These use the same 20 px pitch. The coverage searches keep the original geometric fill predicates.

| Moving test | strata | multi | meshPost | bothRaw | bothPost |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 triangles, seed 7 | 51.97% | 47.04% | 32.46% | — | — |
| Through slats, seed 14 | 57.15% | 45.74% | 36.52% | — | — |
| Two colors, seed 14 | 52.31% | — | — | 40.50% | 29.43% |

The slatted case also improved in the last six frames, from 48.56% to 30.03% for multi and 27.46% for meshPost. On that one run, median GPU time for edits 2–12 went from 4.60 to 5.10 and 5.32 ms. At native resolution, the single-site mesh solver used 0.95 MiB and the pair 1.90 MiB for these cases. The optional image filter and adapter add 166.11 MiB. Only the standalone solvers fit the 4 MiB target.

The combined unfiltered mesh pair measured zero leakage in the five-frame wall cut. With the external filter, peak leakage reached 4.03 parts per million of the lit control and fell to 0.65 ppm on frame five. Both extents agreed. Lit-side means were 1.458 raw and 1.438 filtered.

### Geometry without a registered emitter table

At the matched seed-4 Breakfast Room crop, the original paired split measured 16.46% block error. Balanced measured 16.26% with the same 65 zero samples out of 982. Filtering the pair reduced error to 15.47%, zero samples to 23 and variation over the first eight stopped frames from 1.88% to 0.63%. Filtering the original TR-200 alone still left 75.39% block error in [#307](https://github.com/pmndrs/gi/pull/307). The largest gain here came from finding surfaces before reconstruction.

| Cut and reversal, seed 7 | Motion error | Reveal error | First eight variation | Median GPU ms |
| --- | ---: | ---: | ---: | ---: |
| Room TR-200 | 3.69% | 14.73% | 1.34% | 5.60 |
| Room balanced | 3.32% | 13.34% | 1.38% | 6.20 |
| Room pairPost | 3.06% | 12.32% | 0.33% | 8.47 |
| Sponza TR-200 | 13.09% | 60.03% | 3.99% | 5.68 |
| Sponza duo | 13.15% | 59.01% | 4.02% | 5.07 |
| Sponza balanced | 12.55% | 54.38% | 4.09% | 5.73 |
| Sponza pairPost | 11.55% | 50.17% | 1.91% | 6.82 |
| Sponza CMP.62 V2 | 9.05% | 47.71% | 3.57% | 14.11 |

The balanced pair helped reveal accuracy over TR-200 on both cuts. Early stability still benefits from the expensive filter. V2 is the pinned WaveSpan60 comparison. The timing rows are separate runs on the same device and seed. They indicate scale only.

## GI-QUAL-1500 · Repeat and decide

| Two colors, seed 19 | Moving | Last six | Median sustained GPU ms |
| --- | ---: | ---: | ---: |
| TR-200 | 55.18% | 34.36% | 1.91 |
| multi | 43.40% | 29.37% | 4.54 |
| bothRaw | 40.62% | 37.03% | 5.03 |
| meshPost | 29.91% | 26.25% | 4.84 |
| bothPost | 29.53% | 31.41% | 5.33 |

Pairing improved moving error by only 0.38 percentage points with the filter, while worsening late error by 5.16 points. Both unfiltered and filtered pairs gave up late accuracy to the corresponding single-site variant. With a sliding point light on seed 19, selective and pairPost reset 12 times each and measured 6.82% and 6.70% moving error. Pairing retained prompt lamp response.

| Route | TR-200 motion | Balanced motion | TR-200 reveal | Balanced reveal | Balanced GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sponza, original | 14.49% | 14.46% | 69.28% | 71.52% | 4.11 |
| Sponza, alternate | 13.55% | 12.60% | 60.95% | 56.82% | 4.06 |
| Bistro Interior, original | 15.75% | 14.48% | 33.44% | 32.41% | 8.29 |
| Bistro Interior, alternate | 15.85% | 13.93% | 31.86% | 31.09% | 8.23 |

Both Bistro routes improved, though the original route is still behind the 12 px partial-second-segment control at 12.85% and the CMP.62 V2 snapshot at 10.61% motion error. Sponza reveal error on the original route worsened even after improving on the earlier interleaved split. Treat pairing as a coverage tool. Test gating it on missing or conflicting surfaces before adding it to a preset.

### Which randomness changed?

The run number seeds the reference and platform material walk. TR's own directions, emitter draws and roulette depend on an internal frame counter. The seed-19 repeat alone therefore leaves those receiver draws unchanged. To isolate this, the `salt` controls XOR the random frame argument with `0x91c37b25` while keeping the reference, temporal clock, controls and allocation fixed.

On the 982 matched pixels at the room endpoint, TR-200 and balanced measured 77.06% and 16.67% with the standard sequence. With the alternate sequence (`saltBase`, `saltPair`) they measured 73.86% and 19.03%. Both kept exactly 715 and 65 zero samples respectively. The geometry effect reproduced across these two sequences.

For the two-color move the alternate sequence produced the following moving and late errors. TR-200 measured 54.42% and 34.70%. Single-site multi (`saltMulti`) measured 42.77% and 35.06%, while the raw pair (`saltRaw`) measured 40.97% and 34.08%. The filtered single (`saltMesh`) measured 29.97% and 30.27%, and the filtered pair (`saltBoth`) measured 29.78% and 28.42%. The late ranking reversed for both comparisons. Two sequences support a small motion gain here and leave the steady ranking unresolved.

## Measurement limits and decision

Preserve TR-200. Keep the balanced pair as a small-memory candidate for geometric misses. The next comparison should assign a second site only to tiles with conflicting surface support, and return all eight lanes to one site otherwise. Check against the room crop, both Sponza reveal routes, both Bistro routes, the mixed-light hold and the sealed-wall cut. Keep secondary multi-sampling opt-in while its sustained cost and late error depend on the scene. Keep the external filter as a separate quality tier.

The CSV stores fractions and GPU microseconds for the new local revisions. Prior values come from the linked controls. The original route uses seed 4 and the alternate seed 10. The camera tests use 128 paths to depth 24, including saved Bistro references, at frames 8, 16, 24 and 32 after 64 warm frames. Crops use the endpoint only. Light motion uses reference steps 1, 3, 6, 9 and 12 with depth 12 and 2,048 paths for meshes or 512 for lamps. The thin strip travels 6 mm and the large move travels 80 cm. The split error compares reference halves and indicates noise, with no correction subtracted. All trials use native 1920 × 1080 on Apple Metal 3 with Chrome 159.0.8154.113. Image scores use matched linear irradiance samples. They do not measure upscaled display quality or GPU residency. This PR carries research only.

This part covers 25 pages, 53 rows and 1,444 timed frames. The longest page took 17.08 s. The runner released the shared lock after each page and waited at least 12 s between launches.
