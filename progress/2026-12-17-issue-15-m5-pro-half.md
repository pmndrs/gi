## 2026-12-17 · #15 · the M5 Pro half: M1/M2 time targets, the 04 spike and the saved bake on the Mac · main session (Claude Opus 5.5)

Did: no code. Ran the pages the Windows half used, on main `f0191d50`, each in its own bench-lock hold (`--cpu-timed` for the start-up and adapter pages), twice: `ddgi-batch-cost` one scene a run (`VITE_DDGI_SCENES=<scene> VITE_DDGI_SECTIONS=startup,budget`; cornell-box, two-room, sponza), `three-adapter-timing` (Sponza with curtains), `ddgi-moving-objects-cost`, `ddgi-saved-bake-startup` (Sponza). Rows in `bench/results/timing.csv` (`issue15/...`, device `Apple M5 Pro`, `note/issue15_mac_run` 1 and 2).
Verified: Apple M5 Pro (metal-3), headless Chrome 159.0.8154.107, on mains power, nothing else on the GPU (a stray viewer from another project was stopped first). All 12 runs PASS. The Mac has no nvidia-smi, so the bench lock gives no VALID verdict; the two runs of each page agree (start-up aside, below).
Not verified: Safari (the SPEC names Safari and Chrome on the Mac); a run with a kept browser profile.

| Target (M1 / M2) | M5 Pro, run 1 / run 2 | Verdict |
| --- | --- | --- |
| GI update ≤ 2.0 ms (±10%) at the default budget | Cornell 1.29 / 1.30 ms, all 1,728 probes fit; two-room 1.16 / 1.15 ms, all 1,071 fit; Sponza 2.02 / 1.98 ms (p95 2.14 / 2.09) at 993 / 968 probes a frame | met (Cornell and two-room fit under the budget whole) |
| Start-up ≤ 2 s from hand-off (first GI shown, from creation) | Cornell 0.90 / 0.43 s; two-room 0.49 / 0.32 s; Sponza 1.05 / 0.65 s. From load: 1.19 / 0.62, 0.71 / 0.50, 2.06 / 1.13 s | met on every scene, Sponza included. Run 2 is faster everywhere: compile wait 544 → 158 ms on Cornell, 235 → 6 ms on Sponza. The runner starts a fresh Chrome profile each time, so this is the OS's Metal shader cache, which outlives the profile (on Windows only the profile caches, note 2026-12-12) |
| Adapter CPU ≤ 0.2 ms still, ≤ 0.5 ms one object moving (Sponza + curtains) | mean 0.015 / 0.020 ms still, 0.020 / 0.017 ms moving (p95 0.1; the timer steps are 0.1 ms) | met |

- **04-moving-objects spike:** not reproduced. 600 timed frames a run: all GI passes median 1.33 / 1.33 ms, p95 1.78 / 1.69, worst 2.19 / 1.88 (the door opening), no frame over the spike line, 0 recompiles.
- **Saved bake, Sponza** (19,425 probes, 29.8 MiB, saved in 16 ms): first GI shown from `start`, warm-up with a cold compile 1.47 / 1.57 s, from the bake 0.33 / 0.37 s, warm-up with a warm compile 1.09 / 1.13 s. GI ready: 1.07 / 1.12, 0.27 / 0.30, 1.03 / 1.06 s. The bake saves about 0.75 s against a warm warm-up (RTX: 1.5 s) and needs 26-28% of its time to GI ready (RTX 29%).

Next: #15's list is done on both machines; the one miss left is the RTX's Cornell and two-room start-up with a fresh profile (2.4 s), which is Chrome's compile, a decision for Dennis (progress/2026-12-12-issue-15-spike-and-saved-bake-pages.md).
