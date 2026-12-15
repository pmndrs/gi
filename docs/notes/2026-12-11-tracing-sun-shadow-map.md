## Tracing (measured)

- **Reading the sun from the renderer's shadow map at a ray's hit saves about 1.1 ms a frame on Sponza and moves the picture by about half a brightness level in 255.** It is an opt-in, off by default (`sunShadowMap`). Source: `rc-split-sponza-timing` and `rc-split-sponza-sun`, 2026-12-11, M5 Pro (metal-3), headless Chrome, example 11's Sponza at 960 × 540 rendered.

  **What it does.** When a GI ray hits a surface, the platform needs to know whether the sun reaches that point. By default it traces a shadow ray, which is exact. With the opt-in it looks the point up in the shadow map the renderer already drew for its own shadows, and traces only where the map does not cover the point. This is what the Three.js port of Split RC does by default.

  **How to turn it on.**
  - Platform: `createGI(device, { sunShadowMap: true })`, then `gi.setSunShadowMap(map)` whenever the map changes (`null` takes it away). Without a map handed over, every hit traces as before.
  - three.js: `new ThreeGI(gi, scene, { renderer, sunShadowMap: true })` on that platform. It hands three's map over each frame. `threeGI.sunShadowMap = false` switches back to tracing at once, with no reload, and `threeGI.sunShadowMapInUse` says whether a map is being read.
  - Example 11: the "Sun at a ray's hit" control on Sponza, or `sunAtHits=shadowMap` / `sunAtHits=traced` in the address. It sets both solvers (the port's own `useShadowMap`).

  **Speed** (whole frame on the GPU, frames back to back, two rounds):

  | | Still view | Walking |
  | --- | --- | --- |
  | Ours, traced (the default) | 6.17 to 6.21 ms | 5.48 to 5.57 ms |
  | Ours, shadow map | 5.10 to 5.11 ms | 4.46 to 4.49 ms |
  | Port, shadow map (its default) | 5.07 to 5.13 ms | 4.65 to 4.74 ms |
  | Port, traced | 6.77 to 6.96 ms | 6.25 to 6.35 ms |

  The solver alone: ours 4.85 to 3.77 ms still and 4.27 to 3.25 ms walking, against the port's 3.72 to 3.77 and 3.42 to 3.46. So with the map ours is level with the port standing still and about 5% faster walking; tracing, ours is about 10% faster than the port tracing.

  **Picture** (as displayed, 1920 × 1080, each view held still for 300 frames; levels of 0 to 255; "floor" is two runs of the traced setting, which differ because the solver is stochastic):

  | Ours, traced to shadow map | Whole picture | Bounce light alone | Floor |
  | --- | --- | --- | --- |
  | Mean brightness shift | +0.3 to +1.1 | +0.2 to +0.6 | −0.0 to +0.6 |
  | Mean difference a pixel | 0.3 to 1.1 | 0.2 to 0.6 | 0.1 to 0.7 |
  | Worst 32 × 32 pixel patch | up to 3.2 | up to 3.7 | up to 2.0 |
  | Pixels more than 8 levels apart | under 0.01% | under 0.01% | under 0.01% |

  The shadow map lets a little more sun in: every view came out slightly brighter, by less than one level on average. The port shifts the same way by the same amount (+0.5 to +0.9 on the whole picture). Nothing in the four views would be seen side by side.

  **What the map cannot do, by design.**
  - Its shadows are as coarse as its texels. Example 11's map is 4096 texels across the whole of Sponza, which is fine there. A small map over a large scene puts sun on the wrong side of every shadow edge, however thick the wall ([measured 2026-12-15](2026-12-15-tracing-sun-shadow-map-edges.md), with a setting that removes it).
  - It reaches only as far as its camera. Outside it the platform traces, so nothing goes dark, but the saving goes too.
  - A sun with a size (`radius`) gets the map's hard edge in the bounce light, not a soft one.
  - The map is the last frame's. A moving sun's bounce shadows follow one frame late.
  - Only one 2D map with an orthographic camera is read. A cascaded shadow map is not, and everything traces.
  - Only hits shaded through `giDirectIrradiance` and its split forms read it (Split RC's rays do). `giDirectLightRay`, where the caller traces the shadow ray itself, does not.

  **How to compare the two yourself.** On example 11's Sponza switch "Sun at a ray's hit" and watch "Whole frame on the GPU"; for numbers that can tell 1 ms apart run `pnpm test:gpu --filter rc-split-sponza-timing` (arms `rebuilt` and `rebuilt, sun by shadow map`), and for the pictures `pnpm test:gpu --filter rc-split-sponza-sun`, whose screenshot shows traced, shadow map and their difference times 8. Both need `PAGES_BASE=/gi/ pnpm examples:build` first.

  **Measured since** ([2026-12-15](2026-12-15-tracing-sun-shadow-map-edges.md)): thin walls, a coarse map, a scene larger than the map, a moving and a soft sun, reversed depth.

  **Not measured.** Windows. Against Cycles. The two were not judged by eye in motion.
