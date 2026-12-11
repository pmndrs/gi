## 2026-12-12 · #10 (PRs #233, #237, #248) · tile pool against the default packing, VALID RTX pairs · gpu-tester

Did: `ddgi-atlas-cost` (60 frames a batch, 64 shading passes of 2560 x 1440) on main, the default (`atlasPacking` unset, a layer per row) against `VITE_DDGI_ATLAS_PACKING=tile-pool`. RTX 3060 Laptop (nvidia, ampere), headless Chrome 158.0.8127.108. The page's two setups were split into separate runs (`VITE_DDGI_ATLAS_SETUPS=curtains` or `sponza`), one arm a run, arms alternated with the order turned round each pair (default-first, pool-first, ...), 4 pairs a setup, each run through `bench-lock run --cool-below 60 --cool-wait-max-minutes 6`: 15-25 s of load, 5-23 loaded samples. No change to what the page measures.

Verdicts: **16 of 16 runs VALID** (0% throttled, starts 58-59 C), except `sponza-pool-r4`: NO VERDICT (only 4 loaded samples), so it is left out (its pair too). So curtains 4 pairs, Sponza 3 pairs.

Pool minus default, per pair in ms (median over pairs; pairs in run order r1..r4, r1 is the first run after a cool-down and had one spike per setup):

| Measure | Default median | Pool median | Pool - default per pair | Median |
|---|---|---|---|---|
| Curtains, lookup, colonnade | 2.384 | 2.768 | +1.33, +0.39, +0.44, +0.27 | **+0.41** (+17%) |
| Curtains, lookup, gallery | 2.528 | 2.919 | +1.19, +0.38, +0.41, +0.32 | **+0.40** (+16%) |
| Curtains, update 512 probes a frame (ms/frame) | 1.207 | 1.207 | -0.05, +0.03, +0.07, -0.04 | -0.01 |
| Curtains, update 2048 | 2.971 | 2.956 | +0.01, +0.03, +0.05, -0.13 | +0.02 |
| Sponza, lookup, colonnade | 2.541 | 2.768 | -0.89, +0.36, +0.58, +0.24 (pair 4 left out) | +0.36 over 3 valid pairs |
| Sponza, lookup, gallery | 2.668 | 2.651 | -1.03, +0.35, +0.53 | +0.35 |
| Sponza, update 512 | 2.069 | 2.231 | +0.22, +0.01, +0.20 | +0.20 |
| Sponza, update 2048 | 4.574 | 4.826 | -0.23, +0.14, +0.35 | +0.14 |

Note on the Sponza rows: the per-pair column lists r1..r3 (the three valid pairs); r1's default run had a spike (lookup 3.6 ms against 2.2-2.5 in its other runs), which made r1's difference negative. The default and pool columns for Sponza are medians over all runs of the arm (4 and 3); the column "Median" are over the three valid pairs. Sponza-only has one volume, so the pool's slots equal the default's and only the lookup arithmetic differs; the update pass numbers for Sponza move by 0.1-0.25 ms between runs of the same arm, so they do not separate the arms.

Verified: with the curtains (X3's setup, 54,705 probes in 2 volumes) the pool costs +0.40 ms on the per-pixel lookup at 1440p (+16-17%) in 3 of 4 pairs tightly (+0.27..+0.44) and in the first pair at +1.2-1.3 (a throttle-free spike on the pool run, lookup max 3.71). Update passes are unchanged (-0.01 / +0.02 ms). This agrees with the earlier PR's +0.29..+0.38 and its 10-17% estimate. Memory 195.7 MB (default) against 145.1 MB (pool, per the earlier PR; not re-read here).

Not verified: Sponza-alone is not settled (about +0.3 ms in 2 of 3 pairs, noise of up to 1 ms in single runs); the pre-#233 comparison (not asked); a second, independent hold.

Rows: `bench/results/timing.csv`, `atlaspool/<setup>-<arm>/r<n>/...` (15 runs, 45 rows each, with the clock notes). Raw files: git-ignored `bench/results/incoming/atlas-pool/`.
