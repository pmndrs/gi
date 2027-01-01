# Traced Receivers · How long can a dense site wait?

[Measurements](../../bench/results/gi-qual-lifetime.csv) · [Spacing controls](https://github.com/pmndrs/gi/pull/314) · [Previous scheduling study](https://github.com/pmndrs/gi/pull/315)

## GI-QUAL-3100 · Short gaps in an otherwise fully refreshed sequence

The 14 px layout improves motion and reveal scores across six routes, but tracing every tile is costly. Keep its spatial placement, 18-segment path limit, two-site geometry test, reconstruction and unfiltered history. On ordinary updates a tile receives eight primary rays. Distinct sites split the budget evenly.

After 64 fully traced warm frames, attempt to defer updates in the last one, two or four frames of each eight-frame motion interval. Score at the end of each interval. Both sites must have a current reprojection with at least 0.5 units of history weight. Any reset, missing match, frozen anchor match or age above the limit forces a trace. Reuse carries forward reprojected irradiance, confidence and slow history without crediting any new samples. One retained tile can have two sites of different ages.

Each record packs the original 10-bit position offset, a 5-bit ray count and a 9-bit measurement tick into the existing float. The tick follows the best geometric match. It measures time since the leading site's last trace, with a 512-frame wrap. A blend can still contain older energy. Frozen anchors cannot authorize a skip. The visibility mask and reference are used only in scoring.

| Original route | Maximum gap | Tiles reused | Motion | Reveal |
| --- | ---: | ---: | ---: | ---: |
| Sponza | 0 | 0% | 11.82% | 62.39% |
| Sponza | 1 | 56.64% | 12.05% | 64.06% |
| Sponza | 2 | 55.25% | 12.21% | 64.45% |
| Sponza | 4 | 53.71% | 12.42% | 65.38% |
| Breakfast Room | 0 | 0% | 2.76% | 14.03% |
| Breakfast Room | 1 | 89.94% | 2.85% | 14.00% |
| Breakfast Room | 4 | 89.60% | 2.97% | 14.25% |
| Bistro Interior | 0 | 0% | 13.30% | 30.41% |
| Bistro Interior | 1 | 79.91% | 13.57% | 31.15% |
| Bistro Interior | 4 | 78.70% | 14.25% | 31.54% |

The zero-gap rows are the 14 px controls from #314. The one-, two- and four-frame variants use `lifeOne`, `lifeTwo` and `lifeFour`. Tile reuse is the share of live tiles skipped on the four scored poses. For example, only 31,150 of Sponza's 86,112 audited records were three or four frames old in the four-frame test. Some sites had to refresh inside the gap. The median GPU times for these mixed schedules do not describe the cost of the skipped frames alone.

Sponza retained about 84% of the dense motion gain and 76% of the reveal gain at two frames. At four frames the reveal gain fell below 70%. Bistro motion error at four frames reached the 20 px control's 14.24% within 0.01 percentage points. High geometric reuse in Breakfast Room also failed to protect the full motion gain.

## GI-QUAL-3200 · Continuous staggered updates

The `even` variant lets alternate checkerboard tiles defer for at most one frame. `trust` additionally requires two units of history weight at each site. Both run during warm-up, motion and the stationary hold. They omit path integration on retained tiles while leaving the original workgroup layout intact. The solver still reconstructs every pixel.

| Scene | Method | Tiles reused | Motion | Reveal | Median GPU ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Sponza | even | 19.04% | 12.19% | 63.36% | 6.33 |
| Sponza | trust | 11.81% | 11.99% | 62.64% | 6.52 |
| Breakfast Room | even | 31.48% | 2.92% | 14.01% | 9.26 |
| Breakfast Room | trust | 29.45% | 2.90% | 14.13% | 9.41 |
| Bistro Interior | even | 27.95% | 13.73% | 32.27% | 13.84 |
| Bistro Interior | trust | 25.44% | 13.67% | 31.71% | 14.39 |

The stricter test improved motion error in all three scenes relative to alternating updates alone. Sponza post-stop variation rose from 0.40% for the full dense layout to 1.42% with alternating updates and 1.31% with the stricter test. Even the cheaper variant took over 50% more GPU time in every scene relative to the 20 px measurements from #314 (3.96, 6.09 and 8.34 ms in table order). These comparisons use separate runs on one device.

The staggered layout does not meet the 25% cost target. Test a fixed number of lanes per group next, with a one- or two-frame maximum deferral and explicit coverage for newly visible sites.

### Scope and replay notes

The original routes use seed 4 at native 1920 × 1080 on Apple Metal 3 with Chrome 159.0.8154.113. After 64 warm frames, poses 8, 16, 24 and 32 use a 128 × 72 grid with 128 reference paths to depth 24. Bistro uses the cached reference with mask verification. Motion is average normalized block error. Reveal sums absolute linear RGB error on in-frustum samples occluded in the previous frame and divides by their reference energy. GPU time is the median over moving frames 2–32. Post-stop variation is the mean relative change between consecutive images over the final six of 32 stopped frames.

Each solver requests 4,133,744 bytes (3.94 MiB) excluding shared inputs, scene data, acceleration structures and driver overhead. No world grid, external denoiser or upscaler ran. In the CSV, errors and reuse are fractions and times are microseconds. `heldTiles` counts skipped live tiles, `lagOne`, `lagTwo` and `lagMore` count retained records with ages 1, 2 and 3–4 respectively, including coincident records. Counts cover the four observations only. `oldest` is the largest measured age. Ten successful pages, thirteen solver rows and 416 traced frames. A setup failure before the first measurement was corrected and rerun. Only research and measurements are proposed for main.
