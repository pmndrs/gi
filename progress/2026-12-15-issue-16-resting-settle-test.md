## 2026-12-15 · #16 (DV-02) · resting probes wait until their own light has settled; woken probes fade as with resting off · implementer (Opus 5.5)

Did (Dennis's "Yes, both", 2026-12-12; `probeResting` stays **off by default**):
- **Settle test** (`RESTING_SETTLED_SHARE` 0.5%, settings.ts; `ddgiNextQuietRun`, wgsl/blend.ts): a quiet run keeps the stored light it began with (history word 14 is now `quietRun`: count low, start light high, layout.ts). Once the run spans 5 s, light that moved by more than 0.5% starts the run again. The run counts as full only at the update that passed, because the scheduler decides before the blend. Without that, probes rested untested for 4 s, and the dark room was 5.5% short at 33 s. The GPU decides, with no readback.
- **Fade on waking** (`ddgiPassOverRestingProbe`, wgsl/schedule.ts): a resting probe that the round robin passes over counts as updated for the fade, so a woken probe takes a change in at resting-off pace (before: +7% at 7.7 s).
- A reported change still wakes every probe in its own frame (`restartQuietRuns`, unchanged).
- **Pages:** new `ddgi-resting-picture` (resting on against off, plus a noise run; test view images at 0/7.7/33/60 s; trace mode `VITE_RESTING_PICTURE_TRACE=1`). `ddgi-resting`: still judged at 60 s, bars 35%/70%, rest-again within half the batch. `ddgi-schedule-reduction`: checks the clocks of passed-over probes. `ddgi-moving-objects-cost`: `VITE_MOVING_RESTING`/`_STILL_SECONDS`/`_SHIFT_FRAMES`, field light recorded. `ddgi-resting-cost`: 60 s still, interleaved orders (not run).
- **Docs:** decision 2026-12-15-ddgi-resting-settle-test (plus a pointer from 2026-12-06), a note, platform.md, the design doc, divergence row, viewer help.

Verified:
- **Intel UHD (gen-12lp), headless Chrome, no lock needed:** `ddgi-resting-picture` PASS twice, `ddgi-resting` PASS, `ddgi-schedule-reduction` PASS. A mutation that drops the pass-over write fails the schedule page: 172 clocks wrong. The 04 page (off/noise/on) agrees within noise: total field light at 33 s still, on −0.02% against noise +0.02%. Its timing bar failed on all three runs (2.6-3.3 ms against 2.2, Intel; not a timing run).
- **RTX 3060 Laptop, headless Chrome:** `ddgi-change-step`, `ddgi-change-still`, `ddgi-feedback`, `ddgi-flicker` PASS (Cornell). These ran under the bench lock with `--no-cool-wait` at 99 C, so they are correctness only. The rest of that batch was stopped on Dennis's word.
- **Intel, no lock:** `ddgi-wgsl-units`, `ddgi-change-still`, `platform-recompiles` PASS. `ddgi-feedback` timed out at 600 s (`ERR_NETWORK_CHANGED`, a dropped page load, not a check).
- Lint and typecheck pass. `pnpm test`: 2 timeouts under load in cache/radiance-cascades tests; both pass alone. The viewer/ddgi/tools tests pass (635) after the last edits.

Owed (not run): on RTX, `ddgi-resting`, `ddgi-resting-picture`, `ddgi-schedule-reduction`, `ddgi-saved-bake`, `ddgi-wgsl-units`, `platform-recompiles`, and the 04 page off/noise/on. On Intel, `ddgi-feedback` (rerun), `ddgi-flicker`, `ddgi-change-step`, `ddgi-saved-bake`.
Not verified: the GI time (dropped by Dennis; owed; #228's VALID still Sponza at 512: off 1.894 ms, on 0.685 ms, before the settle test, so on will be slower now); the viewer by eye; Sponza's image with resting.

Numbers (Intel, two-room at 64 a frame, test view mean resting on against off; dark room / lit room):
- Crate glow, reported, before the fix: +6.8% / n.a. at 7.7 s; −7.8% / −0.3% at 33 s. After: −0.0% / −0.2% at 7.7 s; −0.1% / −0.4% at 33 s; −0.5% / −0.6% at 60 s.
- Lamp halved: −0.1% / −0.1% at 7.7 s; +0.5-0.8% / +0.4-0.6% at 33 s; +1.2% / +1.1% at 60 s.
- Crate moved: within the noise at 7.7 s and 33 s.
- Hidden glow (report only): −3.0% / −0.8% at 7.7 s, −0.6% / −1.5% at 33 s.
- Still scene: −0.5% / −0.3% at 30 s after the warm-up, −0.9% / −0.5% at 90 s. Probes listed: 17 of 64 a frame (main: about 11), 840 of 1,071 resting.
- Share sweep (1% / 0.5% / 0.25%): the decision file.

Next: (Dennis) judge the default in the viewer. Wanted: the owed timing (`ddgi-resting-cost`, `VITE_DDGI_SCENES=sponza,two-room VITE_DDGI_RESTING_ORDER=off,on,on,off`). Teaching `ddgi/mark` material changes would let reported glows settle sooner. Fix the noise word seeded near zero (note). Hidden changes are slower now, because woken probes no longer fade.
