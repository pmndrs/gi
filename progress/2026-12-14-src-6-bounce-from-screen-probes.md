## 2026-12-14 · SRC.6 (pmndrs/gi#157) · bounce light at hits with no second-bounce probe · main session (Claude Fable 5.2)

Did, on branch `claude/split-rc-157-bounce-from-screen-probes` (from `claude/radiance-cascades-quality-b2a253`, pull request 266): a solver setting, `bounceFromScreenProbes`, off by default. A ray's hit that has no second-bounce probe reads the probes the screen has there. GPU in `wgsl/bounce.ts` (`litProbeSlot`, `probeLobeLight`, `screenProbeLight`), CPU twin `hitLight()` and `screenProbesAt()` in `bounce-rule.ts`. No probe, ray, binding or buffer added. Viewer link `splitscreenbounce=1`; example 11 panel control "Bounce where no bounce probe"; timing arm `rebuilt, bounce from screen probes` in `rc-split-sponza-timing`. The shader fingerprints in `bounce-source.test.ts` moved (one constant in the shared head, the hit's read split into functions).

Verified: `pnpm typecheck`, `pnpm lint`, `pnpm vitest run packages/radiance-cascades apps/viewer` (32 files, 328 tests, 5 new in `bounce-rule.test.ts`). On the GPU, Apple M5 Pro (metal-3), headless Chrome through the bench lock: `rc-split-technique` with four new box checks (from above as the paper has it, with the setting on both trace paths, and the corner view with the setting), `rc-split-bounce` and its four sibling pages, `viewer-split-rc-accuracy` on all 15 views with the setting off and on, `rc-split-sponza-timing` (two arms), `viewer-split-rc-budget` on two-room, Sponza and Cornell.

Not verified: anything in motion or by eye; the new control in a browser; Windows; against Cycles (no references on this branch).

Numbers: test box seen straight down 1.85 to 2.0003 times the glow (2.002 exact). The 15 real views move by 0.0 to 0.7 points, inside the 0.9 points two runs differ by. Solver time on Sponza 4.85 against 4.87 ms. Flicker unchanged (four runs each; runs of one setting differ by 2 to 13%). All in `docs/notes/2026-12-14-split-rc-bounce-from-screen-probes.md`.

Next: Dennis's call whether it becomes the default; it wants an eye test in motion first. It does not help two-room's dark room, and it cannot reach surfaces that are off screen: that is the hit grid's job (#151).
