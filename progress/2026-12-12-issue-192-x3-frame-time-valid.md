## 2026-12-12 · #192 (PR #250) · X3 frame time on main, one VALID run · gpu-tester

Did: `x3-frame-time` on main's Sponza copy (examples/public/assets/sponza, 60.42 MB, the code of #250) on the RTX 3060 Laptop (nvidia, ampere), headless Chrome 158.0.8127.108. 7 runs, each one `bench-lock run --cool-below 60 --cool-wait-max-minutes 6`, about 21 s of page time and 6-17 loaded clock samples. The #188 copy was not re-run: its before/after needs the old folder as `VITE_X3_SPONZA_COPY`, and the earlier PR's numbers (main = this PR's copy, #188 about 1.4 ms cheaper in the gallery) already stand for information.

| Run | Verdict | Throttled | Gallery frame ms (p95) | Gallery three ms | Floor frame ms (p95) | Floor three ms | CPU ms (gallery / floor) |
|---|---|---|---|---|---|---|---|
| r1 | **VALID** (59 C start, 11 loaded samples) | 0% | 8.9 (10.6) | 6.28 | 9.55 (11.3) | 6.54 | 2.5 / 2.35 |
| r2 | INVALID | 27% of 11 | 9.1 | 6.20 | 9.7 | 6.62 | 2.5 / 2.4 |
| r3 | INVALID | 37.5% of 8 | 8.6 | 6.22 | 9.75 | 6.61 | 2.7 / 2.1 |
| r4 | INVALID | 41.7% of 12 | - | - | - | - | - |
| r5 | INVALID | 26.7% of 15 | - | - | - | - | - |
| r6 | INVALID | 50% of 6 | - | - | - | - | - |
| r7 | INVALID | 47.1% of 17 | - | - | - | - | - |

Draw calls 150 (gallery) and 143 (floor), 11.41 M triangles in both views. Only r1's 28 rows are in `bench/results/timing.csv` (`x3frame/main-2026-12-12/r1/...`, scene `sponza`). Raw files of all runs: git-ignored `bench/results/incoming/x3-frame/`.

Verified: one VALID X3 frame on main: 8.9 ms gallery, 9.55 ms floor at 1280 x 720, 150 timed frames each, power-limited (73% of loaded samples) but not thermally throttled. The INVALID runs read 8.6-9.1 ms and 9.7 ms, so they agree with it within 0.5 ms.

Not verified: a second VALID run (1 of 7: the card throttled in most of them even from 57-59 C starts); the #188 copy on this clock state; any spread over VALID runs.

Next: if a spread is wanted, run `x3-frame-time` again in a cooler room or with `--cool-below 55`; each run is only 21 s.
