# RESUME: issue #22 (Budget v2 on Bistro, change cost model), paused 2026-12-09 ~22:00

Paused on the coordinator's instruction (Dennis travelling). WIP, not reviewed, no PR. Delete this file before the PR.

## Where it stopped
The T3.14 cause is found, and a fix is written but not yet verified on the GPU. T3.15 has measurements and no code yet.

## Found (RTX 3060 Laptop, diagnostic holds, all timing INVALID: power/thermal capped, idle at 65 C)
- **The cause on Bistro: the GPU clock.** DDGI's warm-up waits for the GPU every 4 steps, which leaves the SM clock at about 1,280-1,340 MHz. GPU-bound frames raise it to 1,780-1,980 MHz, but only 0.45-0.6 s (Sponza: about 1 s) into the calibration (nvidia-smi log against the page's epoch stamps, `.q22/results/diag3.smi.csv`). The burst takes 80-110 frames, a few tenths of a second, so it measures in the low state. Its timings agree with each other, so the settle test passes them, and the curve reads 12-25% slow. The confirmation saw 0.88 (Bistro) and 0.77 (Sponza) of the curve and scaled it. When it reads 0.9-1.0, the 10% tolerance keeps the curve, and the ±10% check has no margin left (the quiet runs: confirm factor 1, budget 0.82).
- Not the cause: priority, owed or feedback probes. The confirmation and budget frames both list 0 of each. Rays per probe are the same in both.
- The page judges trace + gi-direct + blend + write, but the budget counts every `ddgi/` pass. The difference is schedule 0.04, propagate 0.011 and census 0.004 ms, about 0.055 ms (2.7%) on Bistro. It is small but real; `ddgi-key-probes-cost` already counts every pass.
- **T3.15 (the change cost model):** at today's high clock, `ddgi-key-probes-cost` (main) shows the 60 frames after the sun turn at 0.92× still (sun layer off) and 0.95× still (layer on), with p95 at 1.05× and 0.96×. The rays-only model already cuts too much at this clock. The first frames light 1.2-1.5× still's hits, so counting lit hits would cut the batch further and push the view later. Intel UHD, main, `ddgi-key-probes-sponza` turn: the view settles at frame **25** (layer off) and **26** (layer on) against the bar of 15 (November: 16 and 18). The RTX turn is not measured yet: hold `turn1` was aborted at the pause.

## Code in this commit
- `packages/core/src/platform/work-budget.ts`: `CALIBRATION.rampSeconds = 1`. The burst hands out its first size for 1 s of back-to-back frames, timed by the host's clock (`BudgetFrameInput.timeMs`, from `performance.now()` in `gi-platform.ts`), and those timings don't count. A frame with `deltaTime > 0` ends the ramp. `Calibration.rampFrames` is reported, with a counter 'calibration ramp frames'. `confirmTolerance` goes from 0.1 to 0.05. This is a threshold change: it needs a file in `docs/decisions/`.
- `tools/gpu/pages/ddgi-batch-cost/main.ts`: the budget section now reports `technique_ms_*` (every `ddgi/` pass), `pass_ms_median/*`, `technique_over_curve`, its halves, the frames before the rate was known, `list/*` census medians and epoch stamps. The start-up reports `calibration_confirm_measured` and `confirmation_list/*`. The check itself still judges `update_ms_median`: switching it to `technique_ms_median` is planned, and needs a decision file.
- `tools/gpu/pages/ddgi-key-probes-sponza/main.ts`: `turn.batchByFrame` and `turn.priorityByFrame` for the first 30 frames.
- Unit tests: `unit-budget.test.ts` passes (106), but there is no test of the ramp yet.

## Next
1. Unit tests for the ramp: it ignores the ramp's timings, ends on `deltaTime > 0`, and does nothing without `timeMs`. Test the 5% confirmation too.
2. Raise the hosts' calibration frame caps for the ramp: `packages/ddgi-three/src/volume-start.ts` `CALIBRATION_MAX_STEPS` (1000) and the page's `CALIBRATION_MAX_STEPS` (600). The ramp adds about 300-500 back-to-back frames.
3. Switch the page's check to every `ddgi/` pass, and add the decision files: the ramp, the 5% tolerance, and the judged quantity.
4. GPU: interleaved main and branch holds of `ddgi-batch-cost` on Bistro, Sponza, Cornell and two-room (`VITE_DDGI_SECTIONS=startup,budget VITE_DDGI_MAX_TEXTURE_SIZE=1024`), only VALID holds, about 30 min. Then the Intel run. Today no hold could be VALID: the laptop idles at 65 C with power/thermal capping.
5. T3.15: run the RTX turn, sun layer on and off, with the new `batchByFrame`. Decide with the lead whether to count lit hits, given that the evidence says it cuts more. To win back frame 15, the cut should probably bite less (for example, protect the priority share, or a less pessimistic guess before the census arrives). Report Intel's 25/26.
6. Lint, typecheck, all unit tests. Write the progress entry, a note (the clock ramp facts), CSV rows (VALID only), TASKS #22 row, and the PR "Part of #22" or "Fixes #22".

## Local tools (untracked, still in this worktree)
- `.q22/`: hold scripts copied from the quiet-runs agent, with the flag handling removed: `do-hold3.sh <hold> [--no-cool-wait]`, plans, results, `show.cjs`, `step.cjs`, `clock.cjs`.
- `.bench-wt/main`: a detached worktree at origin/main 1dbbe407, with the two page files copied in.
- `.junction-22.cjs make|remove`: the assets junctions, currently removed.
