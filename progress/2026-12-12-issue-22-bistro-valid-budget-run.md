## 2026-12-12 · #22 (T3.14) · Bistro budget check, VALID RTX run · gpu-tester

Did: `ddgi-batch-cost` on Bistro exterior only (`VITE_DDGI_SCENES=bistro-exterior VITE_DDGI_SECTIONS=startup,budget VITE_DDGI_MAX_TEXTURE_SIZE=1024`), RTX 3060 Laptop (nvidia, ampere), Chrome 158 headless, code of main at b8c395f9 (includes the #249 ramp and 5% confirmation). One scene per run, about 20 s of load each, through `bench-lock run --cool-below 55-60 --cool-wait-max-minutes 6`. Not interleaved with main: #249 is already merged, so main is the code under test.

| Run | Start | Loaded samples | Throttled | Verdict | Batch | ddgi/ ms median (p05..p95) | vs 2 ms | vs curve |
|---|---|---|---|---|---|---|---|---|
| r1 | 58 C | 38 | 34% | INVALID | 270 | 2.012 (1.81..2.47) | +0.6% | 1.006 |
| r2 | 59 C | 45 | 62% | INVALID | 234 | 1.955 (1.71..2.41) | -2.3% | 0.978 |
| r3 | 59 C | 38 | 61% | INVALID | 223 | 1.920 (1.69..2.35) | -4.0% | 0.962 |
| r4 | 57 C (waited 6 min, gave up) | 38 | 26% | INVALID | 273 | 1.967 (1.78..2.52) | -1.7% | 0.985 |
| r5 | 56 C (waited 6 min) | 38 | 39% | INVALID | 276 | 1.996 (1.79..2.53) | -0.2% | 0.999 |
| r7 | 56 C (waited 6 min) | 36 | **0%** | **VALID** | 269 | 1.917 (1.73..2.42) | -4.2% | 0.960 |

r6 was cut off while cooling (not run). Only r7's rows are in `bench/results/timing.csv` (127 rows, `--clock-file`). Raw files of all runs are in the git-ignored `bench/results/incoming/issue-22-valid/`.

Verified: in the one VALID run, Bistro's budget check passes the ±10% bar (and the ±5% confirmation tolerance): 1.917 ms against 2 ms, 600 judged frames at one batch (269), no recalibration during the check. Power limit was hit in 92% of loaded samples (not thermal; the rule counts thermal only). All six runs passed the page's own ±10% check; the INVALID ones were also all within ±5% of 2 ms, apart from none.

Not verified: Sponza and the other scenes on the RTX (not run); the sun turn (T3.15) and view frame count; a second VALID Bistro run (1 of 6 started valid, so the run-to-run spread of the batch, 223-276 probes, is wide: throttled runs vary).

Flags: the calibrated batch moves 223-276 between runs (24%); the cost still lands within 4% each time, so the calibration follows the clock as intended. 55 C was not reachable inside 6 min after a run.
