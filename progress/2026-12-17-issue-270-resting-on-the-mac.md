## 2026-12-17 · #270, #16 · resting probes on by default: the Mac's timing row and the owed pages on the Mac · main session (Claude Opus 5.5)

Did: no code. On main `f0191d50` (resting on by default since #269): `ddgi-resting-cost` twice (`VITE_DDGI_SCENES=sponza,two-room VITE_DDGI_RESTING_ORDER=off,on,on,off`, 512 probes a frame, 60 s still, then 600 GPU-bound still frames), under the bench lock. Then the pages #269 left owed, on the Mac: `ddgi-resting` (with `ddgi-resting-picture`), `ddgi-schedule-reduction`, `ddgi-saved-bake`, `ddgi-wgsl-units`, `platform-recompiles`, `ddgi-feedback`, `ddgi-flicker`, `ddgi-change-step`. Rows in `bench/results/timing.csv` (`resting_cost/units512/...`, device `Apple M5 Pro`, `note/issue270_mac_run`).
Verified: Apple M5 Pro (metal-3), headless Chrome 159.0.8154.107. Both timing runs and all ten pages PASS. The two timing runs agree within 0.01 ms on Sponza.
Not verified: the RTX and Intel rows #270 asks for (Windows); the viewer by eye.

GI GPU ms, median of 600 still frames (run 1 / run 2; each variant twice a run, the two agree within 0.01 ms except two-room's first "on" in run 2):

| Scene | Resting off | Resting on | Saved | Probes listed a frame (on) | Resting (on) |
| --- | --- | --- | --- | --- | --- |
| Sponza (19,425 probes) | 1.29 / 1.29 | 0.97 / 0.97 | 25% | 181 of 512 | 13,059 |
| two-room (1,071) | 0.61 / 0.61 | 0.26 / 0.26-0.30 | 51-58% | 133 of 512 | 799 |

Against #228's RTX numbers from before the settle test (Sponza 1.894 off, 0.685 on, a 64% saving), the saving on Sponza is smaller now, as #270 expected: 181 probes stay listed because their own light has not settled. It is still a quarter of the GI time on a still Sponza on the Mac, so on the Mac's numbers the default should stay on.
Next: the RTX timing and the RTX/Intel pages (#270's Windows rows), then #270 and #16 can close.
