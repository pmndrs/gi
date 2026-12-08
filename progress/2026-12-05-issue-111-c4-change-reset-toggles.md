## 2026-12-05 · #111: C4's toggles for the change resets · implementer (issue sweep, Opus 5.5)

Did (branch `fix/issue-111`): C4 (`examples/cache/c4-fast-changes`) has a `Change resets` folder with three toggles, all starting from the cache's defaults (all on): `world cache cells` (`cellChangeReset`), `second bounce` (`cellChangeResetIndirect`, `'replace'` or `'one-sample'`; greyed out while the cells' reset is off, since it is part of it) and `all screen probes` (`probeChangeResetAll`). The stats line names the resets that are off. `about.ts`: a line for each reset, the settle numbers below in "Try this" in place of the old 85-89 / 126-134 (one reset, before PR #113's defaults), and P6.5b's numbers in Trade-offs. `examples/README.md` row. **Bug fixed:** after a switch-off the page's own reading never settled. Its chart read back through 6 buffers, in the dark about one frame in eight found none free and left a gap, and the settle rule counts from the last gap. Now 16 (`MAX_READBACKS`, [the note](../docs/notes/2026-12-05-tooling-readback-pool-drops-frames.md)). No default or threshold changed, so no DECISIONS entry.
Verified (RTX 3060 Laptop, nvidia/ampere, Chrome headless, bench lock `--no-cool-wait`, GPU at 86-91 C, frame counts only, no timing): `examples-site` PASS (C4: 73 frames, mean irradiance 1.38). Settle numbers from a scratch page (dropped before the PR) that clicked the built page's panel like a visitor: room light off, 450 frames, on, 450 frames, three runs per setting. `pnpm lint`, `pnpm typecheck` clean; `pnpm test` 2,280 pass, 2 skipped.
Numbers (C4's own reading, within 5% of the final value for 10 frames; off / on):
- All three on: 144-166 / 41-44.
- Cells' reset alone (probes and second bounce off): 248-256 / 91-93.
- Cells off (the other two on): 334-348 / 142-143.
- All off: 333-342 / 144-146.

The switch-off reads long because the flashlight leaves about 7% of the light, so the band is about 0.3% of the step. Within 5% of the step, the same runs gave 31-41, 74-91, 131-135 and 132-137, in line with P6.5b's 35 / 87 (`radiance-cache-switch-off`, a different page and size). With the cells' reset off, the other two make no visible difference.
Not verified: the Intel UHD; a visible browser at the display's rate (headless ran about 20-46 GI frames a second); probes-only and second-bounce-only on this page (P6.5b has them for the switch-off page).
Next: `docs/api/radiance-cache.md` doesn't mention `probeChangeResetAll` or `cellChangeResetIndirect` in its settings sections (only DECISIONS and the design docs do).
