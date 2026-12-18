## 2026-12-17 · #270 (#16) · resting probes on by default: the RTX timing and the owed RTX and Intel pages · main session (Opus 5.5)

Did: no code. Ran #280's item 1 on main `1f05d5dc`, worktree `docker-disk-file-8017d9` (the Intel pages from a second checkout of the same commit). Appended the RTX rows to `bench/results/timing.csv` (`note/issue270_rtx_run,1` and the `resting_cost/units512/...` rows after it, with the run's clock notes).
Verified (RTX 3060 Laptop `nvidia/ampere`, driver 592.00; Intel UHD `intel/gen-12lp`; headless Chrome 158.0.8127.109, D3D12; mains power, Turbo scheme):
- `ddgi-resting-cost`, `VITE_DDGI_SCENES=sponza,two-room VITE_DDGI_RESTING_ORDER=off,on,on,off`, bench lock with its cool wait: PASS, **VALID** (started at 66 C, 0% of 207 loaded samples throttled). The SM clock never went over 780 MHz in this run or any other today (its maximum is 2,100), so these are low-clock milliseconds: compare them within the run, not with #228's.
- RTX pages, bench lock without the cool wait: `ddgi-resting`, `ddgi-resting-picture`, `ddgi-schedule-reduction`, `ddgi-saved-bake`, `ddgi-wgsl-units`, `platform-recompiles`: all PASS.
- Intel pages, no lock (the RTX was on correctness pages): `ddgi-feedback` (105 s, no time-out this time), `ddgi-flicker`, `ddgi-change-step`, `ddgi-saved-bake`: all PASS.
- `ddgi-moving-objects-cost` (the 04 comparison): **FAIL, twice**. In the RTX batch (Intel busy beside it), update median 2.474 ms; then alone under the lock with its cool wait, VALID (0% throttled, 780 MHz): update median 2.451 ms, p95 2.861, worst 6.82, against Budget v2's 2.2 ms. Passes: blend 0.75, trace 0.92, gi-direct 0.33 ms. The page runs one frame in flight, so the card idles between frames and stayed at 780 MHz; the 12-12 tries (INVALID, clock unknown) read 1.83-1.88. (Corrected 2026-12-18: the page left resting at its default, on, while reporting it off; it rested no probes, so the result stands. See progress/2026-12-18-issue-270-second-run-and-moving-objects.md.)
Not verified: a second VALID `ddgi-resting-cost` run (#280 asked for two; this run's off,on,on,off order already gives two of each, and they agree within 4%). The Mac half is in #276.
Numbers (GI GPU ms, median of the timed still frames; listed probes a frame, of a batch of 512):

| Scene | Resting off | Resting on | Saved | Listed (on) | Resting (on) |
|---|---|---|---|---|---|
| Sponza (19,425 probes) | 3.40 / 3.46 | 2.89 / 2.78 | 17% (0.6 ms) | 181 | 13,049 |
| two-room (1,071) | 1.70 / 1.70 | 0.72 / 0.71 | 58% | 137-138 | 788 |

Same listed and resting counts as the Mac (Sponza 181 listed, 13,059 resting; the Mac saved 25% there). The listed share falls to 35% on Sponza but the time only 17%: the passes that don't scale with the list (census, schedule, gi-direct, the top-level work) are a larger share at this clock.
Next: **the default stays on** on the RTX's numbers too (Sponza 17%, two-room 58%), so #270 and #16 can close once Dennis agrees. `ddgi-moving-objects-cost` over its 2.2 ms bar at 780 MHz belongs to #15: re-time it when the card clocks up again (find what holds it at 780 MHz today), or decide whether the bar is meant for a capped clock.
