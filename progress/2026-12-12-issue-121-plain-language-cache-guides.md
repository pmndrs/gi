## 2026-12-12 · #121 · plain-language pass on docs/api/radiance-cache.md and the two guides · implementer (Sonnet 5.5)

Did: rewrote `docs/api/radiance-cache.md` for a reader arriving from npm, the same treatment #245 gave platform.md and three.md. Removed task IDs (RC3.6, P6.5, E10 and the like), register rows, DECISIONS pointers and the links into `docs/internal/`. Shorter sentences, and each setting says what it does and when to use it. Same frontmatter, page shape and headings, so no anchor broke. Lightly edited `docs/guides/adapter.md` (dropped the "Until M5" aside, named the repository's test pages as such) and `docs/guides/ddgi-or-radiance-cache.md` (dropped the two design-doc links, kept the numbers). Regenerated `tools/docs/snippets/` (examples unchanged; only the line numbers in their headers moved). TASKS.md's #121 row is updated.

Doc against code, fixed:
- `useMultibounce` said the 535 MB second-bounce buffers "stay allocated either way". The code does not make them when it is off at `prepare`; it is read at `prepare`.
- Settings missing from the tables: `cellChangeResetIndirect` (`'replace'` | `'one-sample'`, default `'replace'`) and `probeChangeResetAll` (default true). `secondBounce: 'shared-cell'` was also missing.
- The "read at `prepare`" list missed `cutDetection`, `motionFromDepth`, `motionFromDepthAlways` and `useTemporalFeedback` (all in `PREPARE_SETTINGS`). It also said only `ssgi` is fixed at construction. `useTemporalFeedback` and the two motion settings change which screen channels the technique asks for, so they are fixed then too.
- `cutDetection` reads a few words back from the GPU each frame. The doc did not say so.
- `RADIANCE_CACHE_DEBUG_VIEW` ids stopped at 2. `worldCacheCells` is 3. The cells view colours are blue, green, red, grey (green was missing).
- `cache.waitingForTrees` was undocumented. Added to the members table.
- The compare-toggle row listed "register row" as a field. The toggle has `help`, `defaultValue`, `resetsHistory` and `restartsTechnique` instead (plus an internal `register` link).
- adapter.md: the `requiredLimits` description missed `maxComputeWorkgroupStorageSize` and `maxColorAttachmentBytesPerSample`. The `optionalFeatures` list missed `shader-f16`. `alphaCutoff` defaults to 0.5 in `'cutout'` mode.
Defaults and types of every other setting, the SHaRC and neural-tail defaults, the SSGI defaults, the compact grid size and the 32 MiB reset buffer were checked against `settings.ts`, `capacity.ts`, `sharc-settings.ts`, `neural-tail-settings.ts` and `radiance-cache-technique.ts`, and match.

Verified: `node tools/docs/docs-pages.ts` (shape, frontmatter, every link and anchor, README and examples), `node tools/docs/docs-cover-exports.ts` (38 of 38 radiance-cache exports named), `pnpm exec vitest run tools/docs`, `pnpm typecheck` (doc examples are type-checked), `pnpm lint`. No GPU work.
Not verified: the measured numbers (memory, ms, percentages, bias figures) are carried over from earlier runs, not re-run. `pnpm verify:packed` and `pnpm examples:build` not run (README and examples untouched).
Next: #121 can close after this merges (all four parts are then done: README, shape, plain-language pass on every page, internal docs apart). Still open elsewhere: `docs/api/platform.md`'s `optionalFeatures` row lists only compression and `shader-f16`, while the code also asks for `subgroups`, `timestamp-query`, `float32-filterable` and `texture-formats-tier1`. Publishing to docs.pmnd.rs needs Dennis's go-ahead.
