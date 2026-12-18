## 2026-12-18 · #270 (#16, #15) · resting-cost's second RTX run, the 780 MHz clock, and moving-objects with resting set both ways · main session (Opus 5.5)

Did: what the Mac session asked for on #270 after the 2026-12-17 pass.
- **`ddgi-moving-objects-cost` now sets `probeResting` both ways** (commit 660f2d40). Before, it set it only for `VITE_MOVING_RESTING=1` and otherwise left the library default, which has been on since 2026-12-15. So yesterday's runs reported `resting.on: false` while resting was on, and the 2026-12-17 entry's "resting is off on this page" was wrong. Now `VITE_MOVING_RESTING=0` runs with it off, and `=1` or unset with it on. The page reads the setting back (`data.resting.on`, `data.resting.asked`) and records and logs the probes resting at the end of the moving and still sections.
- Appended the second `ddgi-resting-cost` run to `bench/results/timing.csv`: the `note/issue270_rtx_run,2` rows and their clock notes.
- New note: `docs/notes/2026-12-18-tooling-rtx-780-mhz-was-chrome-158.md`.

Verified: RTX 3060 Laptop `nvidia/ampere`, driver 592.00, headless Chrome **159.0.8154.107** (it updated itself overnight; yesterday's runs were 158.0.8127.109), D3D12, mains power.
- **The 780 MHz.** It was not a cap. Yesterday every run's loaded clock sat at 780-825 MHz with no reason in nvidia-smi's `clocks_event_reasons`. That's the light-load clock docs/NOTES.md recorded for Chrome 157 (T2.10). Today, on Chrome 159 with the same driver, the same pages ran at 1,400-1,780 MHz. So the clock follows the Chrome version. A pathtracer Capsaicin timing was also on the RTX this morning without taking our lock. That session finished before anything here ran and now uses `bench-lock.ts`.
- **`ddgi-resting-cost` run 2**: `sponza,two-room`, `off,on,on,off`, bench lock with its cool wait. PASS, **VALID** (started at 61 C; 0% of 122 loaded samples throttled; power limit in 29.5%; SM median under load 1,425 MHz).
- **`ddgi-moving-objects-cost`, resting off against on**: six runs under the bench lock, all **INVALID**. At Chrome 159's clocks the card reaches its 87 C target within seconds of this page's load. That happened from a 70 C start (runs 1-4) and from a 54-55 C start plus 60 s idle (runs 5-6). With throttling in 37-86% of loaded samples, the runs can't pass or fail the 2.2 ms bar. Runs 7-8 were stopped to keep the pass inside its time box.

Not verified:
- A VALID moving-objects number on Chrome 159. The page's 14 s of load is longer than this card stays below its thermal target at these clocks.
- `ddgi-resting-cost` on Chrome 158 a second time (run 1 was 158, run 2 is 159).

Numbers. `ddgi-resting-cost`, GI GPU ms, median of 600 timed still frames:

| Scene | Run | Clock | Off | On | On ÷ off | Listed (on) | Resting (on) |
|---|---|---|---|---|---|---|---|
| Sponza | 1 (17 Dec, Chrome 158) | 780 MHz | 3.40 / 3.46 | 2.89 / 2.78 | 0.83 | 181 | 13,049 |
| Sponza | 2 (18 Dec, Chrome 159) | 1,425 MHz | 1.76 / 1.80 | 1.32 / 1.29 | 0.73 | 180-181 | 13,048-13,049 |
| two-room | 1 | 780 MHz | 1.70 / 1.70 | 0.72 / 0.71 | 0.42 | 137-138 | 788 |
| two-room | 2 | 1,425 MHz | 0.74 / 0.73 | 0.34 / 0.37 | 0.48 | 137-140 | 788 |

Both runs save time with resting on: Sponza 17% and 27%, two-room 58% and 52%. The Mac saved 25% on Sponza.

`ddgi-moving-objects-cost`, all INVALID. Update ms is the median of the 600 moving frames; probes resting are counted at the end of the moving section and at the end of the still section:

| Run | Resting | Start | SM under load | Throttled | Update median / p95 | Still median | Probes resting | Page |
|---|---|---|---|---|---|---|---|---|
| 1 | off | 60 C | 1,695 MHz | 37% | 1.87 / 2.28 | 1.98 | 0 / 0 | PASS |
| 2 | on | 67 C | 1,447 MHz | 86% | 2.15 / 2.91 | 2.26 | 0 / 0 | PASS |
| 3 | on | 69 C | 1,192 MHz | 80% | 2.28 / 3.42 | 3.43 | 0 / 0 | FAIL |
| 4 | off | 67 C | 1,402 MHz | 76% | 2.22 / 3.10 | 3.09 | 0 / 0 | FAIL |
| 5 | off | 54 C | 1,781 MHz | 50% | 1.76 / 2.01 | 1.87 | 0 / 0 | PASS |
| 6 | on | 54 C | 1,702 MHz | 67% | 1.64 / 1.89 | 1.76 | 0 / 0 | PASS |

**The moving-objects failure doesn't depend on resting.**
- No probe rests at any point on this page, with resting on or off. Resting waits for 20 s of stillness, and the page has a 10 s door cycle and 4 s of still frames.
- The milliseconds follow the clock and the heat. Pass medians move together too: blend 0.53-0.77 ms, trace 0.69-1.06 ms.
- With resting explicitly off it fails when hot (run 4, 2.22 ms) and passes when cool (runs 1 and 5).
- Yesterday's VALID failure (2.45 ms) was at Chrome 158's 780 MHz, with resting on by default but resting nothing.

So the 2.2 ms bar on this page is a #15 question (which clock the bar is meant for, and how to get a VALID number on a card that throttles within seconds). It's not part of #270's or #16's acceptance.

Next:
- **#270 and #16:** the resting-cost timing is done twice and VALID on the RTX, and the default stays on. Per the Mac session, both stay open until Dennis closes them.
- **#15** (closed 2026-12-17, M5 Pro half done): the RTX moving-objects bar, recorded there as a comment.
  - A VALID RTX number on Chrome 159 needs a shorter timed section, or a locked clock (`nvidia-smi -lgc`, an admin system setting: Dennis's call).
  - Otherwise, a decision that this page's bar is checked on the Mac only.
- **Clock checks:** compare RTX milliseconds only within one Chrome version. Every page's `browserVersion` says which.
