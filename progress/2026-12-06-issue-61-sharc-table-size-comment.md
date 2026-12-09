## 2026-12-06 · #61 · SHaRC table size comment said 40 MiB, it is 56 MiB · agent (Sonnet 5.5)

Did: fixed the doc comment on `SharcSettings.log2Entries` in `packages/cache/src/world-cache/sharc/sharc-settings.ts`. Rechecked the figure from the code: `prepare` sizes the accumulator buffer at (32 counter words + 9 words x slots + 1 key word x slots) x 4 bytes = 41,943,168 bytes (40 MiB) and the resolved buffer at slots x 16 bytes = 16 MiB, so 56 MiB at 2^20 slots (14 words, 56 bytes a slot). The old 40 counted only the accumulator buffer. `docs/api/radiance-cache.md` and `docs/internal/design/radiance-cache.md` already say 56 MiB; the 83 MiB and 415 MiB figures elsewhere are measured totals (they add the per-ray buffers, arguments and, at 1080p, the screen probes), so they were left alone. No unit test or report states the table size.
Verified: `pnpm lint` and `pnpm typecheck` clean; `npx vitest run packages/cache`: 22 files, 221 pass, 1 skipped. Comment-only change, no GPU work.
Not verified: nothing on a GPU (none needed).
Next: none.
