## 2026-12-12 · #15 · M1/M2 time targets on the RTX after the tuning pass; spike and saved bake need pages · gpu-tester

Did: ran `ddgi-batch-cost` (`VITE_DDGI_SCENES=<scene> VITE_DDGI_SECTIONS=startup,budget`, one scene per run) and `three-adapter-timing` (Sponza with curtains) on the RTX 3060 Laptop (`vendor=nvidia architecture=ampere`, headless Chrome 158.0.8127.108), main at 6dc247dd. Each run was its own `bench-lock run --cpu-timed --cool-below 60 --cool-wait-max-minutes 6`, 12-16 s of page time. VALID runs only are in `bench/results/timing.csv` (scene column `cornell-box`, `two-room`, `sponza`; adapter rows under `issue15/adapter/...`, scene `sponza+curtains`; `note/issue15_run` is the run's number). The bench lock's clock summary file was overwritten by the next run, so the CSV rows carry only `timing_valid`, `start_temp_c` and `thermal_share` (typed by hand from the lock's verdict line), not the clock-speed notes. No library code changed.

| Target (M1 / M2) | Result (VALID runs) | VALID / tries | Verdict |
| --- | --- | --- | --- |
| GI update <= 2.0 ms (+-10%) at the default budget | Cornell 1.504 / 1.525 ms, all 1,728 probes fit (M1: 1,574 probes); two-room 1.572 / 1.573 ms, all 1,071 fit (M1: 707); Sponza 1.852 ms (p95 2.017) at 506 probes (M1 268, M2 154); budget -7.4% | Cornell 2/2, two-room 2/4 (r1, r2 INVALID, thermal 18% / 29%), Sponza 1/5 | met; on Cornell and two-room the scene fits under the budget, so the calibrated batch is the whole field and the cost is under 2 ms, not at it |
| Start-up <= 2 s from hand-off (M1: Cornell 1.54, two-room 1.16, Sponza 4.50) | first GI shown from creation: Cornell 2.40 / 2.39 s, two-room 2.40 / 2.13 s, Sponza 3.07 s. From load: 2.61 / 2.58, 2.55 / 2.27, 5.30 s. Shader compile wait is 1.56-1.66 s of Cornell's and two-room's `prepare` | same runs | **over 2 s on Cornell and two-room by 0.1-0.4 s** (Dec 7 read 1.90-1.95 s on the same page, so this is within the spread of whether the driver's shader cache is warm: not checked). Sponza under its M1 4.50 s from creation, over 2 s (known miss) |
| Adapter CPU cost <= 0.2 ms still, <= 0.5 ms with one moving thing (Sponza + curtains) | sync mean 0.052 ms still, 0.058 ms moving (p95 0.2 both; timer steps are 0.1 ms) | 1/3 (r2, r3 thermal 12.5% / 20.7%) | met (M2: 0.052 / 0.059) |

Not done:
- **`04-moving-objects` spike (34.6 ms of GI once):** no page runs that example's scene, so nothing was timed. Needs a page that runs the example's moving-object loop and records GI GPU ms per frame (p50, max, and the frame number of any spike).
- **Saved-bake start-up on a big scene:** `ddgi-saved-bake` is a correctness page on Cornell and two-room only (it logs `loadMs`, no warm-up comparison, no big scene), so no big-scene timing exists. Needs a page (or a scene option) that times load-from-file against the technique's warm-up on Sponza.
- GI sampling <= 1.0 ms and the whole-frame rows were not re-run here (Dec 7 / Dec 12 entries cover the upscaler and X3 frame time).
- Apple half is skipped as asked.

Flags: Sponza's page failed (exit 1, its own +-10% check) on the three throttled runs; those are INVALID anyway and left out. Power limit was hit in 60-100% of loaded samples in every run (not counted by the rule).

Next: pages for the spike and the big-scene bake, then one VALID run each.
