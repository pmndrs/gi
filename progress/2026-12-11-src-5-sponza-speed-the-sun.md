# 2026-12-11 · SRC.5 · Sponza speed: the whole gap to the port is the sun at a ray's hit

Follows `2026-12-11-src-5-sponza-speed-clean-run.md`, which found the gap in the ray tracing.

**Did.** Measuring switches in example 11, read only with a verification request: `sun=off` (no directional light), `textures=off` (materials lose their textures and cut-outs), `shadowMap=off` (the port's `useShadowMap: false`), `nodes=quantized` (the platform's quantized-nodes lever, rebuilt solver only). Arms for each in `rc-split-sponza-timing`. No library change.

**Found.** The Three.js port does not trace a shadow ray to the sun from a ray's hit. It reads the sun's visibility from three's shadow map of the sun (`_sunVisibility`, `useShadowMap`, on by default and in the demo), and traces only where the map does not cover the hit. The rebuilt solver traces a shadow ray from every hit (`giDirectIrradiance` on the platform). That is the whole difference in speed on this scene.

**Measured.** Apple M5 Pro, metal-3, headless Chrome through the bench lock, quiet GPU, two runs (163.5 s and 58.2 s), two rounds each that agree within 0.1 ms. Example 11's Sponza, the demo's settings, 960 × 540 rendered, whole frame in GPU ms, frames drawn back to back:

| | Rebuilt, still | Port, still | Rebuilt, walk | Port, walk |
|---|---|---|---|---|
| As the demo runs (port reads the shadow map) | 6.19 | 5.03 to 5.12 | 5.48 to 5.57 | 4.63 to 4.75 |
| Both trace a shadow ray to the sun | 6.19 | 6.81 to 6.91 | 5.48 to 5.57 | 6.23 to 6.24 |
| No sun at all | 4.99 to 5.04 | 4.96 to 5.12 | 4.42 to 4.49 | 4.64 |
| No textures or cut-outs | 6.17 to 6.27 | 5.09 to 5.19 | 5.52 to 5.56 | 4.65 to 4.74 |
| No sun, no textures | 4.97 to 5.01 | 4.98 to 5.00 | 4.43 to 4.50 | 4.62 to 4.64 |

- Doing the same work, the rebuilt solver is faster: by 10% still and 11% on the walk when both trace the sun, and level (still) to 4% faster (walk) with no sun.
- The sun's shadow rays cost the rebuilt solver 1.1 to 1.2 ms a frame (two bounces' hits), and the port 1.8 ms when it traces them. The shadow map costs the port nothing measurable.
- Textures and cut-outs cost neither arm anything measurable here.
- Quantized nodes are slower on this scene: 6.38 to 6.40 still, 5.69 to 5.78 on the walk, against 6.19 and 5.5.

**Verified.** Typecheck. The GPU runs passed.

**Not verified.**

- How the two ways of lighting a hit by the sun differ in the picture. A shadow map has a fixed reach and texel size and a bias; a shadow ray has neither. Dennis's eye test found ours better "in the bounced area", which may or may not be this.
- Windows. Other scenes, and scenes with several shadow-casting lights.
- The changed panel in a browser.

**Next (a design decision, not taken here).** To be clearly faster than the port on a scene lit by a sun, the platform would need a way to take the sun's visibility at a hit from the host's shadow map, as the port does: the host hands over the map's depth texture and matrix, the hit shading reads it where it covers the hit and traces elsewhere. That is one more texture binding in the hit shading module, no buffer. It touches `packages/core` (the hit shading) and `packages/three` (handing the map over), so it is a platform change with its own design, checks and a decision on the default. Worth about 1.1 ms of 6.2 on this scene, which would put the rebuilt solver near 5.0 ms against the port's 5.05 still, and near 4.4 against 4.65 on the walk.
