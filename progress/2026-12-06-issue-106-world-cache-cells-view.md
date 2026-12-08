## 2026-12-06 · EX.1 (#106) · world-space view of the world caches' cells · implementer (Opus 5.5)

Did (one session wrote it and crashed before verifying; a second reviewed, fixed and verified it): a debug view, `World-cache cells` (`RADIANCE_CACHE_DEBUG_VIEW.worldCacheCells`), that draws the running world cache's cells (hash grid or SHaRC) on the surfaces, coloured by their samples (blue few, red full, grey none), with their edges. Read only. The cells are in storage buffers the shading module can't bind, so `DebugView` gains `kind: 'image'` (`packages/core/src/platform/contract/stats.ts`; docs/decisions/2026-12-06-debug-view-image-kind.md, for the lead to confirm). Kernel: `packages/cache/src/world-cache-cells-view.ts`, compiled in `prepare`'s `Promise.all` (the first session left its rejection unhandled); each cache's side: `world-cache/debug-cells-wgsl.ts` via an optional `WorldCache.debugCells`. Hosts: the viewer (`rcdebug=world-cache-cells`, `rc-debug-image.ts`), C6 (overlay moved to `examples/shared/cache-debug-overlay.ts`), X2 (`show cells`). Tests: GPU page `radiance-cache-cells`, unit test `world-cache/debug-cells.test.ts`. The first session's removal of Sponza from three GPU pages (no assets) is reverted.

Verified on the RTX 3060 (`nvidia/ampere`), headless Chrome, without the bench lock:
- `radiance-cache-cells` passes; with the kernel ignoring the fill it fails (mean fill 1 one frame after emptying, both caches).
- `radiance-cache-probes`, `radiance-cache-three`, `radiance-cache-world-cache-sharc` pass, Sponza included.
- `radiance-cache-viewer` (it cycles `world-cache-cells` with the other views) passes on cornell-box, two-room and sponza with `VITE_RC_VIEWER_COMPARE=0`, 0 GPU errors. The full run (compare toggles on) timed out at 900 s in Sponza's compare section while Cycles and other agents' GPU pages ran; not re-run on a quiet machine.
- The viewer app in headless Chrome (vite dev, `?technique=rc&rcdebug=world-cache-cells`, cornell-box and sponza): the cells draw with their edges; the Cornell box all red after ~25 s, Sponza's floor mostly blue. No new console errors.
- `pnpm lint`, `pnpm typecheck`, `pnpm test` pass (2,295 tests, 2 skipped).

Not verified: C6 and X2 in a browser; Intel, the Mac; the view's cost under the lock.

Numbers (`radiance-cache-cells`, cornell-box 1280 × 720, one run): hash grid edges 0.998 recall / 0.999 precision, coverage 0.9996, mean fill 0.014 → 0.79 over 60 frames, view about 10 ms wall time; SHaRC 0.997 / 0.998, 0.90, 0.008 → 0.074, 4 to 10 ms.

Next: the hash grid's view does ~100 lookups a pixel (a stricter facing rule halves it); every `prepare` compiles the cells kernel even if no host shows it; #107 (EX.2) touches the same technique file.
