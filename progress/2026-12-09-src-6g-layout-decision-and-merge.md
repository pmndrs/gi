## 2026-12-09 · SRC.6g (#158) · main merged in (16-bit light storage), the layout decision written down · implementer (Opus 5.5)

Did, on branch `split-rc-bounce-resolution` (not pushed):
- **Merged main at `3eda77c3` (#239, `lightStorage`) in merge commit `896b9548`.** Both features are kept whole: light storage, direction frame and bounce level are each in the viewer settings, links, equality, panel, describe output and the pages' env.
  - `irradianceMap()` now takes `(merged, theta, frame, lightStorage)`. The shade page's 16-bit twin uses the solver's frame.
  - `light-storage.test.ts` checks 16-bit maps in both frames.
  - The accuracy page keeps `LIGHT_SCALE` (before `WITH_CYCLES`) and `scaleSceneLight()` alongside the gap exclusion.
- **Recorded Dennis's 2026-12-09 call, as relayed by the coordinator:** `'world'` stays the default and `'diagonal'` stays opt-in.
  - The decision is `docs/decisions/2026-12-09-split-rc-direction-layout-stays-world.md`, and a pointer was added to the 2026-12-08 decision.
  - The write-up for reading later is `docs/notes/2026-12-09-split-rc-turned-layout-for-and-against.md`. It quotes only existing `bounce-res/` rows and the 2026-12-08 entry's CPU numbers.
  - A line was added to PLAN's phase 3 list.

Verified (Apple M5 Pro, metal-3, headless Chrome, bench lock):
- Lint, typecheck and `pnpm test` pass (173 files, 2,471 tests).
- Default shaders match main's. With the branch's one WGSL comment (c37c07e6) put back, main's fingerprints pass.
- `--filter rc-split`: 13 of 13 pages pass with defaults, and 13 of 13 with `VITE_SPLIT_RC_DIRECTION_FRAME=diagonal`.
- `viewer-split-rc-accuracy` on cornell-box `front` passes.

Numbers, from the `viewer-split-rc-accuracy` run on cornell-box `front` (DDGI and the radiance cache included):
- Split RC: -11.09% against the path tracer and -8.27% against Cycles.
- Path tracer against Cycles: -0.06%.
- Samples left out as in a gap: 0.1%.

Not verified:
- Diagonal frame together with float16 on the GPU (CPU test only).
- Windows, NVIDIA, Intel.

Second merge of main, after #241 (the hit grid's change response, on by default):
- Both sides are kept: `hitGridChangeKeptSamples` / `splitgridkept` sit beside the frame, bounce level and light storage.
- The CSV and README additions from both sides are kept.
- `HIT_GRID_WITHOUT_RESPONSE_FINGERPRINT` moved for the branch's one WGSL comment alone. With that line put back, every fingerprint, main's included, passes.
- The `bounce-res/` hit-grid arms (`AB-hitgrid`) were measured before #241, with the grid not reacting to changes. Their rows stay as history.
- Verified after this merge (Apple M5 Pro, metal-3, headless Chrome, bench lock):
  - Lint, typecheck and `pnpm test` pass (173 files, 2,478 tests).
  - `--filter rc-split` with defaults: the first run had 12 of 13 pass. `rc-split-technique`'s half-covered sky after a resize failed at 8.4% against its 8% limit, the known intermittent of the archive (PROGRESS, 8.5% once in four runs). A rerun passed 13 of 13.
  - With the diagonal frame: 12 of 13 passed. `rc-split-bounce-energy` failed only because the browser stopped answering (DevTools timeout), and it passed when run again alone.

Next: none of mine. The decision's *Revisit when* names #149.
