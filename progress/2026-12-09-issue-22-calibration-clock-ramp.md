## 2026-12-09 · #22 (T3.14, T3.15) · calibration clock ramp, 5% confirmation, lit-hit finding · implementer (opus)

Did:
- **The cause (T3.14):** Bistro's calibration runs in the RTX's lower clock state after DDGI's warm-up. The SM clock sits at 1,282-1,342 MHz for the first 0.45-0.6 s, and the burst fits inside that window. The confirmation's 10% tolerance then kept misses of up to 10%.
- **Fix:** `packages/core/src/platform/work-budget.ts`. A clock ramp before the burst: at most 1 s or 500 frames, back-to-back hosts only, timings ignored, reported as `rampFrames` and the counter "calibration ramp frames". `confirmTolerance` goes from 0.1 to 0.05. `gi-platform.ts` passes `timeMs`.
- **Host caps:** raised from 1,000/600 to 1,500 in `ddgi-three/src/volume-start.ts`, `ddgi-batch-cost` and `ddgi-settle`.
- **`ddgi-batch-cost`:** now judges `technique_ms_median` (every `ddgi/` pass, as the budget counts it). It also reports clock epochs, the confirmation's measured ratio, per-pass medians and list counters.
- **`ddgi-key-probes-sponza`:** reports `batchByFrame` and `priorityByFrame` for the turn.
- **Tests:** new tests for the ramp and the 5% confirmation (`unit-budget.test.ts`).
- **Docs:** ddgi.md updated; decision file `docs/decisions/2026-12-09-issue-22-calibration-clock-ramp.md`; note `docs/notes/2026-12-09-issue-22-calibration-clock-and-gi-direct-cost.md`.
- **T3.15:** no cost-model change. On the RTX, `gi/direct` costs per ray (6.6 ns), not per lit hit, so counting lit hits would cut the batch more.

Verified:
- `pnpm typecheck` and `pnpm test` pass (4,922 tests). `pnpm lint` is clean on tracked files; the only errors are in my untracked local scripts.
- RTX 3060 Laptop, Chrome 158 headless: two holds, interleaved main/branch/branch/main through the denoiser FIFO and the bench lock. **Both INVALID:** thermal throttling in 84% and 81% of loaded samples, loaded SM median 900 and 1,387 MHz, 87 C median, starts at 57-62 C.
- Intel UHD (gen-12lp): `ddgi-batch-cost` PASS on the branch, all four scenes calibrated and confirmed (Intel numbers are reported, not judged).

Not verified:
- Any VALID budget hold, so the ±10% check on Bistro is unproven. This laptop throttles at 87 C under load today.
- The Intel sun turn on the branch. Its code path is unchanged from main; main reads 25/26 against a bar of 15.

Numbers (all INVALID, every `ddgi/` pass, share of the curve):

| Hold | Scene | main | branch |
|---|---|---|---|
| b1 | Bistro | 1.778 ms (0.906) | 2.074 (1.038) |
| b1 | Sponza | 1.418 (0.713) | 2.494 (1.249) |
| b2 | Bistro | 1.956 (0.979) | 1.951 (0.978) |
| b2 | Sponza | 1.973 (0.987) | 2.169 (1.086) |

- The Cornell and two-room confirmations on main re-solved by 1.47-2.55×, with negative fitted fixed costs: the burst read them slow. On the branch, Cornell was at 1.0/1.25 and two-room at 1.0.
- RTX turn at 316 (branch; its code path is the same as main's): view settles at frame 17 with the layer off and 19 with it on, against a bar of 15.
- Batch per frame: 177 for 2 frames before the census, then about 200 (63% of the hand-out). The turn's frames still cost 0.92-0.95× still frames (diag3).
- No CSV rows: none of the holds was VALID.

Next:
- A VALID ABBA hold of `ddgi-batch-cost` on a cool machine (gpu-tester).
- T3.15 needs a new plan from the lead. The rays-only model is about 7% cautious after the census, and 2.5 rays-equivalent per propagated probe looks high (measured about 1.2). Neither is a lit-hit fix.
