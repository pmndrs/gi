# 2026-12-11 · SRC.5 · Adaptive level of detail (GOALS step 2)

**Did.** The rebuilt solver gains `adaptiveLevels` (default off): while a cascade's pool of probes is nearly full, every level of detail coarsens, so a view that needs more probes than `maxProbes` gets larger probes everywhere and not surfaces with none. It is the Three.js port's `adaptiveLOD` with the port's numbers (rise above 85% full, aim for 75%, ease back below 70%), so the two can be compared like for like. Unlike the port nothing is read back: the bias is one word of the probe storage, and the first thread of the rebuild's first pass (`clearTables`) moves it from last frame's counters. No buffer, binding or pass added. The rule's CPU twin is `nextLevelBias()` in `cells.ts`, unit-tested.

- Solver: `settings.ts`, `cells.ts`, `wgsl/probes.ts` (storage word, `splitRcLevelBias()`, `adaptLevelBias()`), and the four passes that pick a probe's level (rebuild, rays, deposits, shading) plus the bounce probes' level. The hit grid's cell size and the ray lifts keep the unbiased level: they size things by distance and pick no probe.
- `readStats()` reports `levelBias`.
- Viewer: link switch `splitadaptive=1` (no control yet). Example 11 on Sponza: on for our arm wherever the port's is (`adaptiveLOD=off` turns both off); the panel says how much larger the probes are.
- The shader fingerprints in `bounce-source.test.ts` moved on purpose: the shared head has the new word, constant and function.

**Measured.** Apple M5 Pro, metal-3, headless Chrome through the bench lock, `viewer-split-rc-budget`, Sponza first bookmark, 1280 × 720, stride 4, after 576 frames of a still view:

| arm | first-cascade probes | cells left without a probe | probes larger by | lit pixels | flicker (detrended) | solver GPU ms |
|---|---|---|---|---|---|---|
| pool 8,192, off | 8,192 of 8,192 | 31,753 / 1,077 / 289 / 71 | 1 × | 91.1% | 0.0185 | 5.27 |
| pool 8,192, on | 5,909 of 8,192 | 0 | 2.57 × (1.36 octaves) | 99.99% | 0.0058 | 7.74 |
| pool 32,768 (default), on | 25,394 of 32,768 | 0 | 1.16 × (0.21 octaves) | 99.99% | 0.0098 | 8.26 |

The default pool with it off, from yesterday's run of the same page: 31,589 of 32,768, none left out, flicker 0.0104, 8.78 ms. The extra time with the small pool is the light now computed for the 9% of pixels that had none.

**Verified.** Unit tests (323 pass), typecheck, lint. The GPU run above. Example 11's Sponza on our arm loads and plays in the app's pane with no console errors and reports "probes 1.07 × larger".

**Not verified.** Anything in motion, by eye or by number: the run is a still view. How the picture looks while the bias moves (levels shift, so probes are remade, as when the camera moves). The fused-trace path against separate passes specifically. Windows. Whether it should be the default: that needs Dennis's eye on example 11 and is a decision.

**Next.** Dennis compares the two arms in motion on example 11 (both now adapt). Then the other thing the port has and we lack: probes split by surface direction (`orientations`).
