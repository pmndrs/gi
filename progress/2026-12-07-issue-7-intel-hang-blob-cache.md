## 2026-12-07 · #7 · the Intel batch hang: Dawn's blob cache, turned off for Intel runs · fix agent (Opus 5.5)

Did: found what makes the Intel UHD hang in multi-page batches. Each hang is a Windows TDR, bucket `GEN12LP_DX12COMPUTE_BBHANG`: one submission runs past `TdrDelay` (8 s here). A DDGI page hangs on its first DDGI frame when an earlier page in the same browser compiled DDGI's kernels in both reductions. Dawn's blob cache, which carries compiled shaders and D3D12 pipeline blobs between pages, is what makes the earlier page matter. Turning the cache off removes the hang. `--gpu intel` now starts Chrome with `--enable-dawn-features=disable_blob_cache` (`tools/gpu/chrome.ts` `withoutBlobCache`, set in `session.ts`; a test in `chrome.test.ts`). The NVIDIA runs keep the cache. Also: README paragraph, note `docs/notes/2026-12-07-webgpu-intel-hang-blob-cache.md`, decision `docs/decisions/2026-12-07-intel-runs-without-blob-cache.md`, the two archive bullets in docs/NOTES.md point at the note, TASKS #7 line.
Verified (Intel UHD gen-12lp, driver 31.0.101.5333, headless Chrome 158.0.8127.108, `--gpu intel` only; the RTX was not used):
- Reproduced with the cache on. The issue's 12-page batch (ddgi-change-still, -classification, -distance-format, -leak, the three reduction pages, -warm-two-updates, tlas-oracle, trace-bench-hploc-quick, trace-inline, trace-materials) had 3 hangs: classification 2nd in its browser, warm-two-updates 6th, trace-inline 3rd. #184's fresh browser took over after each, and the next page passed.
- `ddgi-schedule-reduction` (or `ddgi-propagate-reduction`, or the three reduction pages) then `ddgi-warm-two-updates` hung 18 of 18 times. The hung submission took under 0.2 s alone, and 9.4 s until device loss in the batch.
- Ruled out: the GPU tree build (`gpuFirst: false` still hung 2 of 2), and an earlier page with only a device, `smoke` or `platform-compute` (0 hangs). Two devices in one page with full cache hits ran fine.
- With the change: the four-page batch passed 3 of 3 (and 4 of 4 with the flag by hand). The 12-page batch: all 12 PASS in one browser, 715 s, no hang and no browser replaced (with the cache on: 3 hangs, 1,275 s).
- T1.5b's old `ddgi-distance-format` order after `ddgi-classification`: hung with the cache, passed without.
- `pnpm vitest run tools/gpu` 193 passed. `pnpm typecheck` clean. `pnpm lint` clean. `pnpm test`: 167 files, 2,351 passed, 14 skipped.
Not verified: where the fault is (Intel driver or Dawn); a newer Intel driver; whether a user's Chrome on this Intel hits it (Chrome keeps the WebGPU cache in the profile); the RTX (not touched, the cache stays on there).
Numbers: in the note.
Next:
- Report upstream (Dawn/Chromium, Intel) with the two-page repro.
- Check whether a page load after a page load in a normal Chrome profile hangs this Intel, which would matter to users.
- `scenes/check/contact-sheet.ts` and `tools/examples/screenshots.ts` also start Chrome (contact-sheet can pin the Intel) and keep the cache. Not changed here.
- `ddgi-distance-format`'s device-order workaround is no longer needed on Intel runs; it can stay.
