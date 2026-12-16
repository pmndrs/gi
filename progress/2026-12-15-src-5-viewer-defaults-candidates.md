## 2026-12-15 · SRC.5, GOALS step 3 · candidates for the viewer's Split RC defaults · main session (Claude Fable 5.2)

Did: no default changed. The viewer gains a link setting, `splitblend` (the solver's `blendingRadius`; `apps/viewer/src/techniques/split-rc-settings.ts`), and Sponza's scene file a camera motion, `courtyard-walk` (`scenes/manifests/sponza.json`). Measured three sets of settings still, moving, under the upscaler and against the path tracer.
Verified: Apple M5 Pro, metal-3, headless Chrome, through the bench lock: `viewer-split-rc-budget` (two scenes), `viewer-split-rc-motion` (eight runs), `viewer-split-rc-accuracy` (three runs) all PASS. `pnpm lint`, `pnpm typecheck` and `pnpm test` pass.
Not verified: anything by eye, which is what decides this; Windows; the new link setting and the walk in a browser by hand; each motion figure is one run.
Numbers: [the note](../docs/notes/2026-12-15-split-rc-viewer-defaults-candidates.md).
Next: Dennis compares today's settings with `splitblend=2&splitadaptive=1` in motion (links in the note). If he prefers it, the change of defaults is a decision file. One odd figure to re-run: Sponza's solver time under the upscaler with the wide blend (4.7 ms against 3.4).
