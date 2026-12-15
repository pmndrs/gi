## 2026-12-12 · #169 follow-up · quick default forms for the slowest GPU pages · implementer (Opus 5.5)

Did: the pages that took 5-17 minutes on the RTX now run a quick form by default and keep the old one behind `VITE_<PAGE>_FULL=1` (or `VITE_GPU_FULL=1` for all), through `pageForm()` in the new `tools/gpu/page-form.ts`. Every gate and threshold is unchanged; each page header says what its quick form leaves out and why the gates keep their teeth, and each page's data records `form`. `test.json` descriptions say so; the timeouts of change-noise, stability(-sharc), overflow, switch-off and rc-split-technique now fit the quick form (full forms need `--timeout`). `tools/gpu/README.md` has a section on it; note `docs/notes/2026-12-12-tooling-quick-page-forms.md`.
- `radiance-cache-change-noise`: two-room only (lamp doubled, with multibounce on and off, and the box run twice), without `E9 on, 3 kept` (no gate reads it), at 640 x 360. The 400/300/400-frame windows stay.
- `radiance-cache-stability` (and `-sharc`, same code): 640 x 360, 10 measured frames (40), a 16-frame reference (64), jitter on only, no sky-off Sponza run. A measurement; its gates (NaN, negative, no pixels, camera at a wall) see every scene and configuration.
- `radiance-cache-ddgi-bounce`: sections 1-7 unchanged (600 frames each: at 400 the strips read 1.0069 and 1.0138 of their answer instead of 0.9949 and 0.9994, so 400 was not enough); section 8 on one case (furnace, fallback cap 4); no Sponza section 9. 8 and 9 are measurements.
- `radiance-cache-cell-shading`: every section, gate and frame count kept; the probe rays are read on every frame up to 60 and every 5th frame after (the counters still every frame); the lags no gate reads (5k, and the budgets after the point light) are left out. Per-section seconds in its data.
- `radiance-cache-overflow`: 60 still frames, a 60-frame turn, 60-frame flights (300/180/120); counts are not RC3.2's.
- `radiance-cache-switch-off`: only the two runs the gates read (both toggles on, both off).
- `rc-split-technique`: every check, no timings (they never fail).
- `rc-port-kernels` (manual timing page): one round instead of three.

Verified (RTX 3060 Laptop, nvidia/ampere, Chrome 158 headless, D3D12, through `bench-lock run --no-cool-wait`): every changed page PASSES in its quick form. The card was hot the whole time (another agent's runs in between; 78-97 C, clock 210-1900 MHz, mostly 300-900): durations below are from that state.

| Page | Before (s, 2026-12-12 log) | Quick (s) |
|---|---|---|
| radiance-cache-change-noise | 1039 | 81 |
| radiance-cache-stability | 867 | 102 |
| radiance-cache-stability-sharc | 820 | 125 |
| radiance-cache-ddgi-bounce | 493 | 376 |
| radiance-cache-cell-shading | 354 | 339 |
| radiance-cache-overflow | 291 | 115 |
| radiance-cache-switch-off | 174 | 78 |
| rc-split-technique | not run on the RTX (520 on the Intel, timeout) | 38 |

Teeth (one deliberate break per page, run in the quick form on the RTX, reverted; every one FAILED):
- `change-noise` and `cell-shading`: E9's reset branch writes black cells with a full history (`hash-grid-population-wgsl.ts`). change-noise: "with E9 on the lag is 133 frames and frame 16 at 0.3438 of settled, with E9 off 103", and the multibounce-off noise gate (added 0.031, allowed 0.016). cell-shading: "per hit with E9 follows the sun in 52 frames, more than 3", the point light (49 vs 37) and the furnace's second bounce (200 frames).
- `stability-sharc` (and change-noise, same break): `rcStoreResult` writes a negative E on one row (`screen-irradiance.ts`): "3620 pixels' E is NaN, infinite or negative" on every configuration. `stability` runs the same code with the other world cache and was not run broken.
- `rc-split-technique`: the shading module's result x 1.01 (`radiance-cascades/src/wgsl/shading.ts`): "a glowing box 0.05 m high: pixel 0 has no known irradiance".
- `overflow` (fails only on device errors): a misaligned `copyBufferToBuffer` offset in `hash-grid-cache.ts`: "destination offset (34) is not a multiple of 4 bytes".
- `switch-off`: `probeChangeResetAll` forced to 0 (`radiance-cache-technique.ts`): "both toggles: the denoised irradiance took 74 frames to come within 5% of the step after the switch-off, gate 40".

GPU time for all of this: about 47 minutes on the RTX.

Not verified: the Intel UHD (no time left in the hour); `rc-port-kernels` was not run (manual, a timing page); the full forms were not rerun (their code paths are the old ones behind the variable); `ddgi-bounce` and `stability` got no break run in their quick form (ddgi-bounce's gated sections 1-7 are the full form's, unchanged; stability shares stability-sharc's code and gate).
Next: (1) `cell-shading` (339 s) and `ddgi-bounce` (376 s) are still minutes: both are bound by 1280 x 720 radiance-cache frames (40-55 ms each on this card, more hot), 35 and 12 analytic scenarios of 150-600 frames, every one a gate. Shortening them needs a design call for Dennis: fewer scenarios, scenarios that share a warm cache, or a smaller screen (for cell-shading the budgets would have to scale with it, and the queue's rank statistic then has a quarter of the cells). (2) Other pages over 2 minutes on the RTX not touched: `examples-site` 191 s, `radiance-cache-cell-cost` 183 s (timing), `radiance-cache-temporal` 134 s (its D41 check is every frame for 320 frames). (3) Run the quick forms on the Intel UHD, by filter.
