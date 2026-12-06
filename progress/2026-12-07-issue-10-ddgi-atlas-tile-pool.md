## 2026-12-07 · #10 (builds #219's proposal) · DDGI's shared atlas as a tile pool, an opt-in experiment · agent (Opus 5.5)

Did:
- **The setting.** Added `DDGISettings.atlasPacking: 'layer-per-row' | 'tile-pool'`, default `'layer-per-row'`, which leaves today's packing as it was. This is the proposal's option 2 (design doc on PR #219): probe `i = probeBase + x + nx (z + nz y)` takes tile slot `i`, so there is no padding except in the last layer.
- **The planner.** `planVolumes` takes the packing, and the CPU's `probeTile` and `probeDataTexelIndex` give a probe's tile. With the pool, the planner throws above 2^20 probes, because the float division is exact only below that.
- **One lookup for every pass.** All of them find a tile through one WGSL function, `ddgiAtlasTile` (`packages/ddgi/src/wgsl/sample.ts`), reached through `ddgiProbeTile`, `ddgiSlotTile`, scroll's `ddgiScrollTile` and the reset kernel: sample, trace, blend, the write with its borders, compose, propagate, mark, irradiance-SH, scroll, reset-probes, the shading module and the points read.
- **The packing is data.** It reaches the GPU as a new volume-table texel (`atlas`: pool flag and `probeBase`; table rows go from 9 texels to 10) and the uniform `atlasTilePool`, so the shading module stays one string. Shading module version 3: `ddgiAtlasLayer` is gone, and `ddgiTileUv` now takes a `DdgiTile`.
- **Saved fields.** A saved field records `atlasPacking: 'tile-pool'` only when the pool moves tiles, and a load with the other packing is refused, with a reason.
- **New GPU page** `tools/gpu/pages/ddgi-atlas-pool`.
- **Running existing pages with the pool.** `VITE_DDGI_ATLAS_PACKING=tile-pool` runs any page built through `createDdgiScene`, and `ddgi-saved-bake`, with the pool.
- **X3 toggle.** "pack the probe atlas tighter (experiment)", shown with the curtains' volume (`?atlas=pool`), plus an explainer paragraph.
- **Docs.** `docs/api/platform.md` rows added, and the snippets regenerated.

Verified:
- **Lint, typecheck, unit tests.** `pnpm lint`, `pnpm typecheck` and `pnpm test` all pass: 2,382 passed, 14 skipped. The tile-pool unit tests are in `volumes.test.ts`: padding against the proposal's table on 12 setups, the single-volume identity, a brute-force numbering check, and an exhaustive check of the float division.
- **The new page, `ddgi-atlas-pool`, passes on the RTX 3060 and on Intel UHD (gen-12lp)** (headless Chrome via `pnpm test:gpu`).
  - **Lookup.** The pool's own texels read through the GPU lookup, against the same texels copied tile by tile (with the CPU's `probeTile`) to layer-per-row places. States are equal on both GPUs. On the RTX, probe reads are equal and the shaded view is within 2e-7. On Intel, filtered reads differ by 1e-4 or less of the sum; the bound is 5e-4.
  - **Update.** A pool run against a layer-per-row run, beside two layer-per-row runs, for the fixed volumes and for a camera window dragged 2 m. They differ by 1.3e-4 or less of the probe irradiance, against a bound of twice the two layer-per-row runs' gap plus 0.5%. States right after the move are equal.
  - **Deliberate break.** I dropped `probeBase +` from the WGSL pool lookup; the page failed on Intel (image irradiance off by 113% on average, states wrong). Then I reverted it.
- **Existing pages, default packing, all PASS.**
  - RTX: `ddgi-volumes`, `ddgi-saved-bake`, `ddgi-wake-air-probes`, `ddgi-shading-consistency`, `ddgi-rotated-volume`.
  - Intel: `ddgi-volumes`, `ddgi-saved-bake`, and `ddgi-rotated-volume`. `ddgi-rotated-volume` was run alone, because the device was lost after another page in the same command (#7).
- **Existing pages with `VITE_DDGI_ATLAS_PACKING=tile-pool`, all PASS on both GPUs:** `ddgi-volumes`, `ddgi-saved-bake`, `ddgi-wake-air-probes`, `ddgi-shading-consistency`.
- **RTX hold.** All RTX pages ran in one lock hold, untimed.

Not verified:
- `ddgi-camera-volume` (manual, needs the Bistro download, about 25 minutes). I measured its memory only.
- `m4-textured-accuracy --curtain-volume` with the pool. Not run.
- The X3 toggle in a browser. Typecheck only.
- The per-lookup cost of the pool (about 10 integer and float operations a tile lookup), and of the one uniform branch the default path gains. Neither was timed; both are owed.

Numbers (`memoryBytes` after `prepare`, from DDGI's own buffers; the same on both GPUs):

| Setup | Probes | Layer per row | Tile pool | Saved | Layers | Pool padding |
| --- | --- | --- | --- | --- | --- | --- |
| X3 Sponza alone | 19,425 | 46.98 MB | 46.98 MB | 0 | 21 → 21 | 0 tiles |
| X3 + curtains (shipped) | 54,705 | 179.09 MB | 128.51 MB | 50.58 MB | 35 → 22 | 735 |
| X3 + curtains at 0.25 m | 87,465 | 249.22 MB | 198.64 MB | 50.58 MB | 48 → 35 | 735 |
| X2 default | 11,317 | 44.96 MB | 43.38 MB | 1.58 MB | 13 → 12 | 971 |
| ddgi-camera-volume (Bistro) | 41,240 | 121.72 MB | 102.56 MB | 19.16 MB | 26 → 20 | 120 |
| ddgi-volumes, walls | 3,771 | 23.77 MB | 22.20 MB | 1.57 MB | 19 → 15 | 54 |
| ddgi-volumes, band | 2,691 | 21.66 MB | 18.51 MB | 3.15 MB | 19 → 11 | 114 |

- **Savings match the proposal.** The saving equals the drop in `fieldBytes` exactly on every row, and matches the proposal's (50.6, 1.6, 19.2, 1.6, 3.1 MB).
- **The totals don't, by design.** The proposal's totals (54.9 MB alone, 191.7 MB with the curtains) were measured on the live X3 page after frames. This page measures after `prepare`, on two-room's scene. The 8 to 13 MB gap is in buffers that don't depend on the packing. I didn't check which ones. Likely: the probe-reset buffer, which only exists after a reset, and buffers that grow with frames or the scene.

Next:
- Time the lookup: the pool on X3 with the curtains, and the default path's added branch. A quiet RTX run.
- `ddgi-camera-volume`'s `readSlots` assumes layer per row. It runs only with the default today, so it would need `probeDataTexelIndex` before running it with the pool.
- **Viewer toggle.** Not done.
- **Dangling doc link.** The docs and comments point at `docs/internal/design/ddgi-atlas-packing.md`, which arrives with PR #219.
- **If the pool should become the default,** that needs a decision, plus an "as built" note in m3-moving.md §4.1.
