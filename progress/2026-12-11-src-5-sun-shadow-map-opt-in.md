## 2026-12-11 · SRC.5 · the sun at a ray's hit from the renderer's shadow map, as an opt-in · main session (Claude Fable 5.2)

Did: Dennis asked for the port's way of lighting a hit by the sun as an opt-in, with the speed and picture trade written down so people can A/B it. Off by default; tracing stays the reference.
- Platform (`packages/core`): `createGI(device, { sunShadowMap: true })` compiles a lookup into hit shading (`shade/wgsl.ts`, before the shadow ray in `giShadeVisibility`), and `gi.setSunShadowMap(map | null)` hands the host's map over (`contract/shade.ts` `SunShadowMap`, `shade/hit-shading.ts`). One more texture binding, no buffer. With the option off the module's text and bindings are unchanged (a unit test compares them).
- three (`packages/three`): `sun-shadow-map.ts` describes three's map for the platform; `ThreeGI`'s `sunShadowMap` option hands it over each frame, live (`threeGI.sunShadowMap`, `sunShadowMapInUse`).
- Example 11: "Sun at a ray's hit" on Sponza (`sunAtHits=traced|shadowMap`), which sets both solvers. It replaces the measuring-only `shadowMap=off`.
- GPU pages: `rc-split-sponza-timing` gets the arm `rebuilt, sun by shadow map`; new `rc-split-sponza-sun` compares the pictures.
- Docs: `docs/notes/2026-12-11-tracing-sun-shadow-map.md` (the trade and how to compare), `docs/api/platform.md`, `docs/api/three.md`.

Verified: `pnpm typecheck`, `pnpm lint`, `pnpm vitest run packages examples` (107 files pass). On the GPU, Apple M5 Pro (metal-3), headless Chrome through the bench lock, built examples site: `rc-split-sponza-sun` passes (the map was in use on the map arm and not on the traced arm); `rc-split-sponza-timing` with four arms, back-to-back numbers agree between rounds within 0.1 ms and match the earlier clean runs for the unchanged arms.

Not verified: a pathtracer job was running on the GPU during the timing run, so the display-rate columns are spoiled (5 to 11 ms) and are not reported; the back-to-back ones are clean. Not checked: a point outside the map's reach on a real scene (Sponza's map covers all of it, so the trace fallback only ran before three's first render), reversed depth, a soft sun, a cascaded map, thin walls or a small map, Windows, Cycles. Not judged by eye in motion. The control in example 11's panel was not looked at in a browser.

Numbers (960 × 540 rendered, whole frame, back to back): ours traced 6.17 to 6.21 ms still, 5.48 to 5.57 walking; ours with the map 5.10 to 5.11 and 4.46 to 4.49; port (map) 5.07 to 5.13 and 4.65 to 4.74; port traced 6.77 to 6.96 and 6.25 to 6.35. Picture, traced to map, levels of 255: mean shift +0.3 to +1.1 (whole picture), +0.2 to +0.6 (bounce alone), worst 32 px patch 3.7, against a floor of two traced runs at up to 0.6 and 2.0.

Next: Dennis's eye on the switch in motion before it is anyone's default; a thin-walled or small-map scene, where the map should do worst. Seen in passing, not this task: on the walk's views the rebuilt solver's bounce light and the port's differ by far more than either setting moves them (mean 8 to 11 levels at walk frames 90 and 450, one patch by 188), the same traced or mapped. Worth a look before the next eye test.
