## Tracing (measured)

- **The sun from the shadow map is wrong by a texel or so along every shadow edge, not at thin walls, and tracing only there removes it.** Source: issue #264, `three-sun-shadow-map` (new page), `rc-split-sponza-timing`, `rc-split-sponza-sun`, 2026-12-15, M5 Pro (metal-3), headless Chrome.

  **How it was measured.** A 6 x 3 x 6 m room with one window, or none. The same 262,144 rays, from random points in the room in random directions, read the sun at their hits by a traced ray and from three's map. 100% is the sunlight the rays meet in the open room, traced. Mean of four sun angles; walls of 30, 10 and 2 cm came out alike, so the table is the 30 cm ones.

  | One texel of the map | Closed room, edges blended | Open room, edges blended: wrongly lit, wrongly dark | Either room, edges traced: wrong |
  | --- | --- | --- | --- |
  | 1 cm | 0.9% | 1.9%, 1.1% | 0 |
  | 2 cm | 1.9% | 4.1%, 2.3% | 0 |
  | 5 cm | 4.4% | 9.7%, 5.4% | 0.01% |
  | 10 cm | 7.9% | 18%, 11% | 0.02% (2 cm walls: 0.4%) |
  | 20 cm | 17% | 36%, 22% | 0.02% (2 cm walls: 1.4%) |
  | 50 cm | 45% | 83%, 58% | 1.6% (2 cm walls: 4%) |

  **Why wall thickness does not matter.** three draws the back faces of one-sided materials into its shadow map, so the map holds a wall's inner face, not its outer one. At the foot of a wall the lookup (moved off the floor by a texel, then blended over four texels) reaches past that face, whatever is behind it. That this is the cause was reasoned from three's code; the independence itself is measured.

  **The setting.** `sunShadowMapEdges: 'trace'` on `ThreeGI`, `edges: 'trace'` in the platform's `SunShadowMap`. Where eight texels around the point do not all agree, a shadow ray decides. Off by default (`'blend'`, as before). All sixteen texels of the 4 x 4 block were no better up to 5 cm; the middle four alone left 2.7% wrong at 5 cm.

  **What it costs** (example 11's Sponza, 960 x 540 rendered, back to back, two runs of two rounds):

  | | Whole frame, still | Solver, still | Whole frame, walking | Solver, walking |
  | --- | --- | --- | --- | --- |
  | Ours, traced (default) | 6.10 to 6.17 ms | 4.83 to 4.85 | 5.42 to 5.46 ms | 4.26 to 4.32 |
  | Ours, map, edges traced | 5.55 to 5.60 | 4.29 to 4.30 | 4.64 to 4.80 | 3.50 to 3.57 |
  | Ours, map, edges blended | 4.99 to 5.05 | 3.76 to 3.78 | 4.39 to 4.44 | 3.24 to 3.29 |
  | Port, its map | 5.01 to 5.05 | 3.70 to 3.76 | 4.53 to 4.69 | 3.40 to 3.45 |

  **What it does to Sponza's picture** (four held views, bounce light alone, levels of 0 to 255): the blended map is 0.2 to 0.5 brighter than tracing on average; with traced edges 0.0 to 0.1, the same as two traced runs differ by (0.0 to 0.1).

  **The other cases.**
  - *A scene larger than the map.* Past the map's sides the platform traces, and nothing is wrong. Past its near side it is badly wrong: a slab that should shade the whole room, but stood nearer the sun than the map's camera starts, was not in the map, and the room got 90 to 101% of the sun in place of none. Neither kind of edge helps. Move the camera's near side back.
  - *A moving sun.* No worse than a still one. Found and fixed: `sunShadowMapOf` took the map's direction from the light, not from the map. A sun that had moved since the map was drawn (a map drawn once with `shadow.autoUpdate = false`, or a host that updates its matrices before GI) was then shaded by the old map: 10 degrees on, 20% wrongly lit and 25% wrongly dark. The direction now comes from the map's own matrix, and the platform traces until the two agree.
  - *A sun with a size.* The total stays within 1% of tracing. At the real sun's 0.27 degrees the hard edge does not show (0.03% with traced edges); at 2 degrees 2 to 3% of the light is in the wrong place, at 5 degrees 10%. three.js has no such setting, so only hosts that call the platform themselves can meet this.
  - *Reversed depth.* The same numbers as normal depth.
  - *DDGI and the radiance cache, from the code, not run.* DDGI's hits are shaded by `giDirectSplitIrradiance`, which reads the map. The radiance cache traces `giDirectLightRay` itself and never does.

  **three redraws a shadow map once per animation frame,** however often `render` is called, and counts animation frames only while `setAnimationLoop` has a callback. A test page that renders in a plain loop measures a stale map (this page's first run did). Source: three r187 `ShadowNode.updateBefore`.
