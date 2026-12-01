# Split RC: audit of our solver against the paper and its source

**The solver audited in sections 1 to 6 no longer exists.** It was removed on 2026-11-27 (SRC.4 step 1.9), once the rebuild in `packages/radiance-cascades/src/` was complete; those sections describe it as it was at commit `c1ce9b7` and are kept as the record of why it was rebuilt. Section 7 is about the rebuilt solver.

Rewritten 2026-11-27 by the lead (Mac, Fable 5.2) after Dennis asked for a full audit. The earlier version of this file compared us with Chandra only and did not re-read the paper. This one starts from the paper.

**References, in order of authority**

1. The paper: Freeman and Sannikov, *Split Radiance Cascades: Real-Time Global Illumination via Sparse Radiance Probes*, read from the PDF Dennis supplied (our notes link [arXiv rev. 2](https://arxiv.org/abs/2607.20384v2)). Section and equation numbers below are the paper's.
2. Chandra, the authors' implementation, at [`9af00e8`](https://github.com/entropylost/chandra/tree/9af00e8de135a4126cb137d1ec62b451bd6b8e37). `CH/` = its `src/`.
3. The Three.js port the gallery ships as `?backend=three` (`GAL/RealtimeRadianceCascades.js`, from zalo's three.js PR at `5425061`). It follows Chandra function by function and names the Chandra function each pass comes from.

`RC/` = `packages/radiance-cascades/src/`, `GAL/` = `examples/cascades/11-radiance-cascades/`.

**The rule from here on** (DECISIONS 2026-11-27): build the paper's structure first, with no shortcuts for memory or effort. Only after that baseline matches the Three.js port do we change things, and every change gets a recorded reason and a measurement.

## 1. Verdict

Our native solver is not Split RC. It keeps two ideas from the paper (a ray is split into intervals by its hit distance, and far intervals are merged into near ones through transmittance). It drops the rest: sparse probes on visible surfaces, probe size that follows distance, four cascades whose ray length follows probe size, the paper's direction layout, its ray distribution, its merge and its final shading. Twelve of the sixteen parts in the table below differ, and none of the twelve is forced by WebGPU.

The reasons the earlier file guessed at do not hold up:

- *"A fixed grid is the simplest layout in raw WGSL, no hash table."* This repo already had two GPU hash grids with compare-and-swap inserts when the solver was written (`techniques/radiance-cache/world-cache/hash-grid-wgsl.ts`, `sharc/sharc-wgsl.ts`).
- *"Cube-face directions are a fair engineering choice."* The paper gives its direction layout in eight lines (Algorithm 2), our DDGI and radiance cache both use octahedral maps, and the cube layout needed extra solid-angle weights the paper's layout never needs.
- *"Three levels: memory isn't the reason."* Correct, and no other reason exists. The level count is hard-coded in the shader loops.

## 2. What the paper specifies

The checklist the rebuild works from. Defaults are the paper's section 7.

| Part | The paper |
| --- | --- |
| Cascades | N = 4. Cascade n has probe spacing Δ₀·2ⁿ, 4ⁿ times the directions and a ray length of t₀·4ⁿ (Eq. 4, K = 4, l = 4). |
| Ray length | t₀ ≈ 1.6·Δ₀ for 32 directions, so the gap between ray ends equals the gap between probes at every cascade (Eq. 5, section 7). The last cascade also takes every hit beyond its start, and sky misses. |
| Directions | 32 at the first cascade (8 around × 4 up). Equal-area mapping of the sphere to a rectangle (Algorithm 2). Four directions of cascade n+1 map to one of cascade n by halving both indices. Footnote 2: octahedral and Clarberg layouts gave *worse* results here. |
| Probe placement | Sparse. Every visible pixel inserts the nearest first-cascade probe into a hash table. Every probe inserts the nearest probe of the next cascade (Algorithm 1). |
| Probe size by distance | Levels of detail. Spacing and ray length double with each doubling of the Chebyshev distance to the camera. Levels overlap by 10% and blend (section 4.1). |
| Rays | One per pixel, started on the visible surface, not at the probe (section 5). |
| Ray directions | An R2 sequence, with each probe's rays taking a contiguous run of the sequence, arranged so the parent probe's rays are contiguous too (Algorithm 3). Plain random directions leave the higher cascades unfilled (Fig. 9). |
| Deposit | The cascade holding the hit gets the radiance and zero transmittance. Every nearer cascade gets zero radiance and full transmittance. Farther cascades get nothing (section 5). Sums and counts are stored, and divided at merge time. |
| History | Blend last frame's sums with this frame's (section 5.2). Chandra: sums and counts decay by 0.97 a frame, but only once a direction holds more than 2 rays. |
| Merge | Eq. 7: a direction's radiance, plus its transmittance times the average of the four matching directions of the next cascade, interpolated between the 8 surrounding probes that exist ("sparse trilinear"). |
| Shading | A 6×6 octahedral irradiance map per first-cascade probe. A pixel reads the 8 surrounding probes' maps along its normal and blends those that exist (section 6). |
| More bounces | Optional. A second set of probes, two levels of detail coarser, placed at last frame's ray hits (section 6). The Three.js port has it on. |
| Storage | One hash table per cascade holding an index into a pool of probes. Tables are rebuilt every frame; the pool keeps a probe's history (section 6). |

## 3. Part by part

**Verdict** says what the rebuild does: *align* (build the paper's way in phase 1), *keep* (ours is equivalent or forced), or *setting* (a budget knob, not a design difference).

| Part | Paper and Chandra | Ours today | Verdict |
| --- | --- | --- | --- |
| Probe placement | Sparse hash table, visible surfaces only | Dense grid over a box the host sets. Surfaces outside the box get no light (`RC/shaders.ts:87`, `:229`) | **Align** |
| Probe size | 6 units at the base in Chandra, 0.10 m in the gallery's Three.js arm, doubling by distance | 0.5 m everywhere. Chosen to fit the dense grid in memory | **Align** |
| Levels of detail | Yes, blended | None | **Align** |
| Cascades | 4 | 3, hard-coded in the deposit loop, the merge passes and the uniform block (`RC/shaders.ts:112`, `RC/native.ts:56`) | **Align**, and make the count a setting |
| Ray lengths | Follow probe spacing: 1.6·Δ₀, ×4 a cascade | Fixed metres: 0.6, 2.4, then to the far limit. The last step jumps from 2.4 m to 28 m with only 4× the directions, so ray ends there are 5 m apart over 2 m probes | **Align** |
| Directions | Equal-area rectangle: 32, 128, 512, 2,048 | Cube faces: 24, 96, 384 (`RC/shaders.ts:49`). Bins differ in solid angle, so the merge and the projection carry correction weights | **Align** |
| Ray directions | R2 run per probe, shared with the parent, jittered each frame | Each screen tile draws from its own hash and steps along R2 over *time* (`RC/shaders.ts:91`). Within a frame a probe's rays are unrelated random directions: the case the paper's Fig. 9 shows failing | **Align** |
| Ray start | A fraction of the probe spacing off the surface (0.05·Δ in the port) | 4 mm, whatever the scene's scale (`RC/native.ts:105`) | **Align** |
| Deposit | Sums and ray counts per direction | Same idea (`RC/shaders.ts:103`). Probe is the cell holding the ray's start | **Keep**, on the new storage |
| History | Count-weighted sums with decay, held below 2 rays | A running average that moves 6% toward any frame's rays, whether one ray arrived or fifty (`RC/shaders.ts:139`) | **Align** |
| Merge | 8 surrounding parents that exist, weighted by distance and by rays seen | The one parent cell that contains the child (`RC/shaders.ts:176`) | **Align** |
| Shading | 6×6 octahedral irradiance map, 8 probes blended, weighted by rays seen | Six numbers per cell (one per axis), blended by the squared normal. Every cell with any data counts fully (`RC/shaders.ts:201`, `:222`) | **Align** |
| Second bounce | Optional in Chandra, on in the Three.js arm | None | **Align** (last step of phase 1, so the two gallery arms show the same light). Built in step 1.8 |
| Rays per pixel | 1 | 1 per 2×2 block in the gallery, 1 per pixel available | **Setting** |
| Tracer | OptiX | Compute-shader BVH with moving instances | **Keep** (forced) |
| Float atomics | Yes | Fixed-point sums in the dense solver; compare-and-swap on float bits in the rebuild | **Keep** (forced), see section 6 |

## 4. What the earlier version of this file got wrong or missed

- **It said our ray directions were "already the same"** as Chandra's. They are not (row "Ray directions" above). This is one of the paper's two named contributions to ray splitting.
- **It said our last interval "breaks RC's rule" by running to the far limit.** The paper's last cascade also takes everything beyond its start. The real difference is that we have one cascade fewer and that our lengths don't follow probe size.
- **It listed three choices as measured and kept** (rays per block, the running average, forgetting after 120 frames). All three were measured on the dense 0.5 m grid. They say nothing about the paper's structure and get measured again after phase 1. Rays per block is a setting either way.
- **It missed the precision of world positions.** The gallery hands the solver positions in 16-bit floats (`GAL/native-adapter.ts:126`). Between 8 and 16 m from the origin a 16-bit float moves in 7.8 mm steps, larger than the 4 mm ray offset. Rays can start behind the surface they left. This is a candidate cause of the native image reading 21% under its own one-bounce answer (not measured). Fixed in step 1.7: the new solver's gallery adapter writes positions as 32-bit floats.
- **It missed that a surface on a cell face picks cells on both sides from pixel to pixel.** The port keys its cells from a point a quarter-cell in front of the surface for this reason. Our gallery avoids the problem only because the box happens to start at y = −0.4.

## 5. Other audit findings

Not differences from the paper. Things a rebuild should fix on the way.

- **Split RC does not use the GI platform.** DDGI and the radiance cache are `GITechnique`s: they share the platform's scene, tracer, sky, lights, textured hit shading, screen inputs, timing and the viewer. Split RC is a stand-alone class with its own scene format (`RC/transport.ts`): one flat colour per material, point lights only, a constant sky colour, no sun and no textures. It can't run in the viewer or on the test scenes the other two use. This is phase 2. *Since pmndrs/gi#129 it runs only as a technique on the platform; the stand-alone transport is gone.*
- **The code breaks the repo's own rules for readable code.** Byte sizes and uniform offsets are bare numbers (`20 * layout.bins`, `96 * cells`, `u.set(…, 16 + 4 * i)` in `RC/native.ts`), shader loops hard-code 3 levels and 24 bins, and several functions are packed onto single lines.
- **Dim light is rounded away.** A ray's radiance is stored in steps of 1/2048 (`RC/shaders.ts:34`), so anything under 0.00024 becomes zero, and light over 64 is clipped. The port uses 1/16384 and a cap of 500. Random rounding would keep the average exact at any brightness (phase 3).
- **The unit tests cover only the storage layout** (`RC/native.test.ts`, two cases). The GPU page `rc-native-core` checks four analytic cases. Nothing checks the direction mapping, the merge weights or the irradiance projection on their own.
- **The reflection query** (`RC/specular.ts`) reads the cube-face bins directly and has to be rewritten for the new layout. It moves to phase 3, where the paper's own cone method (section 7.1) is the starting point.

## 6. Forced by WebGPU

| The paper's way | Ours | Cost |
| --- | --- | --- |
| Hardware ray tracing | Compute-shader BVH walk: the GI platform's (`giTraceClosest`), and until pmndrs/gi#129 `@pmndrs/raytracer`'s in the stand-alone transport | Trace speed |
| 64-bit hash keys (18 bits an axis, 10 for the level) | 32-bit keys: 9 bits an axis within a level, 5 for the level, as the port does. Raw WGSL has compare-and-swap, so our insert can be the paper's, where the port (TSL) had to use `atomicMin` | The first level of detail can span at most 510 probes across. A key repeats every 512 cells, so the new solver also compares the cell before it lets a probe keep its slot or its lifetime (the port doesn't, and can hand a cell another cell's light after a camera jump) |
| Float atomic adds | Each sum is a float kept as its bits in a 32-bit integer, and a ray adds to it by compare-and-swap: read, add, write back if unchanged, else retry. No second buffer, no cap and no rounding (DECISIONS 2026-11-27) | Speed only: a retry when two rays add to one sum at the same moment, which is cheap because a probe's rays spread over its many sums (timed 2026-11-28: 0.01 ms of the deposit). A probe's one count of rays seen is not kept this way: every ray of the probe adds to it, the retries took over half of the solver's frame, and it is now a whole-number count of the frame's rays, added to with one atomic add and folded into the float once a frame. The values are the same, up to rounding in the last bit |
| Warp shuffles in the merge | Plain per-thread code | Speed only |

## 7. Where the rebuild departs from the paper's text

The new solver (`packages/radiance-cascades/src/`, SRC.4) follows the paper and Chandra. These are the places it doesn't, each with its reason. The list grows as steps are built. "Chandra" here means its source as read at commit `9af00e8` (the files are named in section 8), not what the Three.js port says about it: the port was converted by an agent and is not a source for what is right (Dennis, 2026-11-27). Section 7.1 says where each choice the paper leaves open comes from.

| Part | The paper | The rebuild | Why |
| --- | --- | --- | --- |
| A ray's direction (step 1.3) | A point of R2 mapped to the whole sphere, then flipped to the surface's side (Algorithm 3, lines 26-27) | The point mapped to a line, then flipped (Chandra's `project_line`, `trace.rs:178`) | Two points on opposite sides of the sphere flip to the same ray. Measured: one frame fills 76.9% of a last-cascade probe's directions with lines and 72.8% with the paper's mapping (random: 61%) |
| A surface's cell (step 1.2) | The cell that holds the surface point | The cell that holds a point a quarter of a cell in front of the surface. Only the port does this; Chandra uses the surface point, like the paper | A surface lying on a cell face picks the cell on either side from pixel to pixel, and makes probes in both. Measured on `rc-split-solver` with the second bounce on, whose hits land on walls that lie on cell faces: 313 and 621 first-cascade probes with the offset against 505 and 1,024 without, 169 of them the screen's either way (the test's pixels are exact, so only the hits show the effect). The light is as close to the exact answer either way: the largest error ran from 3.8 to 5.6% over three runs each |
| A pixel's ray on a level edge (step 1.3) | Not covered; Chandra uses the finer level | The finer level that has a probe | Exactly on an edge the finer level has no weight and no probe; a wall at such a distance traced no rays |
| A probe whose surrounding probe is missing (step 1.3) | Not covered; pools are assumed large enough | It takes a run of the sequence of its own | Its rays stay evenly spread. The port leaves it last frame's run |
| Rays a frame (step 1.3) | One a pixel | One per block of `rayStride` × `rayStride` pixels, 1 by default (the port's option) | A budget for slower devices. At 1 it is the paper's |
| Which cascade a hit lands in (step 1.4) | The cascade with tₙ₋₁ < t ≤ tₙ. Chandra and the port find it from a logarithm of the distance | The distance is compared with the interval ends themselves | The same rule. A logarithm of an exact power can be a rounding step off on a GPU, which would move a hit exactly at an end to the wrong cascade |
| A ray on a surface that blends two levels of detail (step 1.4) | Not covered. Section 4.1 blends the levels when shading | The ray is deposited into the probes of both levels (Chandra's, `trace.rs:205`) | Both levels' probes are read when the surface is shaded, so both need its rays |
| How long a first-cascade probe lives after a deposit (step 1.4) | Not covered. The port has an option (`maxLifetime`) that does nothing at its default of 1 | Not carried over | A probe a pixel asks for lives that frame anyway. The second bounce's probes, which no pixel asks for, get their lifetime in step 1.8 (`splitRcKeepProbe`) |
| How the surrounding probes are weighed in the merge and the shading (steps 1.5 and 1.6) | By distance (trilinear), over the probes that exist | By distance times the rays each probe has seen, and only probes with light in that direction count (Chandra's, `rc.rs:263-290` and `splat.rs:221`) | A probe that has seen few rays is noisy, and one without light in a direction has nothing to give |
| History (step 1.4) | "Blend the previous frame's cascades with the new intervals" (section 5.2), with no rule given | Sums shrink by 0.97 a frame, are held while a direction has 2 rays or fewer, and a probe new in its slot starts empty (Chandra's rule, `rc.rs:179` and `rc.rs:297-306`; it empties a slot when its probe goes, we when the next one comes) | The paper leaves the rule open and calls its own method "very naive" |
| A ray's radiance (step 1.4) | Not bounded | Bounded at 1e30 per channel when added | A float sum that reaches infinity never shrinks again. No real radiance comes near the bound |
| The total weight the merge divides by (step 1.5) | The total weight of the surrounding probes | No less than 1e-5 (Chandra's floor, `rc.rs:290`) | Kept from Chandra for now. Where probes' rays seen have faded below it, the light from beyond fades too. Listed for phase 3 |
| A probe's irradiance (step 1.6) | Eq. 2: the cosine-weighted sum over the directions on the normal's side, times 2π over their number | The cosine-weighted sum over the directions that have light, over the sum of those cosines (Chandra's, `splat.rs:86-89` and `splat.rs:348`) | With 32 directions Eq. 2 turns a uniform sky into 0.97 to 1.06 times itself, depending on the normal. Dividing by the cosines gives it back exactly, and stays an average where directions lack light |
| What the shading writes (step 1.6) | Not covered | Irradiance in rgb, and 1 or 0 in alpha for known or not. The port returns the average light and, as alpha, the summed weights of the levels that had probes | Irradiance is what the dense solver wrote, so the gallery's material is unchanged. Nothing reads a fractional alpha yet |
| Blending two levels of detail when shading (step 1.6) | A linear blend across the overlap (section 4.1) | The same: each level's average first, then the blend. Chandra adds both levels' probes into one sum weighed by distance, level weight and rays seen, and divides once (`splat.rs:197-221`), so the level with more rays counts for more | The paper's wording ("linearly blend between them across the overlap"). The port does the same, and gives this reason: the finer level's probes have a quarter of the rays, so weighing by rays would hand most of the blend to the coarser level |
| The edges of a probe's irradiance map (step 1.6) | A border of texels around each map, for a texture sampler to filter across | No border. The maps are in a buffer and read by index, and an index beyond an edge is folded back (as the port does; Chandra stores the border, `splat.rs:110-164`) | The same four texels and weights, without storing 28 more texels a probe |
| The brightest shaded pixel (step 1.6) | Not covered | 65,504, the most the output's 16-bit floats hold | A guard: on a backend that stores a brighter value as infinity, an upscaler or a blur would spread it. Apple Metal clamps by itself, so the guard is unproven on the Mac |
| A ray whose result is not a finite number (step 1.4) | Not covered | The ray deposits nothing | One such ray from a transport bug would sit in a direction's sums for about 33 frames |
| Where a ray starts (step 1.3) | At the surface point (Algorithm 3, line 28). Chandra moves each coordinate by 65,536 steps of its own float (`offset_ray`), which is 0.4 to 0.8% of the coordinate's size: it grows with the distance from the world's origin | 5% of the level's first-cascade spacing in front of the surface (only the port has this number) | A start exactly on the surface can land behind it by rounding. Ours depends on the distance to the camera, not to the origin; 3 mm near the camera at the default spacing. Not measured against Chandra's |
| The second bounce's rays (step 1.8) | "We can reuse our ... ray generation" (section 6), which reads as Algorithm 3's runs | A random direction on the hit's side for each hit (Chandra's, `trace.rs:238`) | The runs need each probe's ray count before the rays are drawn, and hits are not counted per probe. Chandra, the authors' code, draws them at random |
| Where the second bounce's rays and results are kept (step 1.8) | Not covered. Chandra keeps last frame's hits in a buffer of their own (`traced_hits`, `trace.rs:39`) | In the frame's ray buffers: last frame's rays are replaced in place by the rays from their hits, traced and deposited, and then the frame's own rays are generated over them | No new buffer (DECISIONS 2026-11-27). The cost is order: the bounce's trace has to run before the frame's rays are generated |
| A second-bounce probe in its first frame (step 1.8) | Not covered | A hit there gets no bounce light that frame | Our merge leaves a slot's stored light alone once its probe is gone, so a new probe's slot still holds the last one's. Chandra has no such test: its merged light is also written only by the merge (`rc.rs:325`) and read before it (`rc.rs:666`), so there a new probe reflects its slot's old light for one frame. Ours is stricter |
| A hit in the last two levels of detail (step 1.8) | Not covered. Chandra's levels have no end, so every hit has a level two coarser | Its probe is in the last level | Our keys hold 16 levels at most, and a scene may ask for fewer. Giving such hits no probe would cut the bounced light off at a distance |
| Which probes get slots when the pool runs short (step 1.8) | Not covered. Chandra gives slots as keys are inserted, the screen's first (`table.rs:137`, `main.rs:410`) | The screen's probes get their slots, then the probes at hits | A pixel without a probe shows as unlit; a hit without one only loses its bounce |
| Whether the second bounce is on (step 1.8) | An extension (section 6), shown apart from the base result (Fig. 1) | Off unless asked for, as in Chandra (`main.rs:320`). The gallery asks for it, as the port's gallery does | It doubles the rays traced a frame. Which default the library ships with is a phase 2 question |

### 7.1 Where each choice the paper leaves open comes from

Read from Chandra's source at `9af00e8` by two readers on 2026-11-27 (the lead, and a scout agent with line numbers). "Port only" means neither the paper nor Chandra has it.

| Choice | Source | Checked how |
| --- | --- | --- |
| 4 cascades, 32 directions, ×4 directions and ray length, first ray 1.596 spacings, blend radius 1.1 | Paper (section 7) and Chandra (`rc.rs:40-59`, `main.rs:373-378`) | Read |
| Sums shrink by 0.97 a frame, held at 2 rays or fewer; a probe's rays seen shrink every frame | Chandra (`rc.rs:49-50`, `rc.rs:179`, `rc.rs:297-306`) | Read; our order (shrink before the frame's rays, not after the merge) gives the same sums. Chandra adds 1.0 to the probe's float for every ray (`rc.rs:442`); ours counts the frame's rays as a whole number and adds the count to the float once, which gives the same number up to rounding in the last bit |
| Merge: 8 probes, weights 0.75 and 0.25 an axis, times rays seen, over at least 1e-5; a direction counts from 1e-4 rays; four directions averaged over those with light | Chandra (`cache.rs:145-163`, `rc.rs:268-321`) | Read |
| A hit's cascade from its distance; a miss goes to the last; nearer cascades get "passed" | Paper (section 5) and Chandra (`trace.rs:276-287`, `rc.rs:419-441`) | Read |
| Shading: cosine-weighted sum over the cosines, 6 × 6 maps, 8 probes weighed by distance and rays seen | Paper (section 6) and Chandra (`splat.rs:29`, `splat.rs:86-89`, `splat.rs:197-221`, `splat.rs:348`) | Read |
| Second bounce: probes two levels coarser, kept 10 frames, random rays, one nearest probe's cosine-weighted average times the albedo | Paper (section 6) and Chandra (`cache.rs:304`, `rc.rs:52`, `trace.rs:225-250`, `rc.rs:651-675`) | Read |
| A surface's cell picked a quarter-cell in front of it | Port only | Measured: the same accuracy, and about half as many probes at hits on surfaces at cell faces. Kept |
| A ray starts 5% of the spacing in front of its surface | Port only | Not measured. Chandra's own offset depends on the world's origin, which is no better a rule. Kept for now |
| One ray per block of pixels (`rayStride`) | Port only | 1 by default, which is the paper's |
| 32-bit keys with 9 bits a coordinate, and the bucket hash | Port only | A storage matter, not the algorithm's: WGSL's atomics are 32-bit. Chandra's keys are 64-bit |
| Pool sizes: each cascade holds 1.25 / 3 of the one before, where Chandra holds a quarter (`cache.rs:256-258`) | Port only | Not measured. The port's reason: at edges and on thin geometry a coarser cell holds fewer than four finer probes, so a quarter runs out first there. Kept: it only costs memory |
| A pixel on a level's edge takes the finer level that has a probe; a probe without its surrounding probe draws a run of its own; a ray's radiance is bounded; results that are not finite are dropped; the output is clamped | Ours | Each has a check in its step's page |

## 8. Sources

- Paper: sections 3.2 (Eq. 4–7), 4 (Algorithms 1 and 2), 4.1, 5 (Algorithm 3), 5.2, 6, 7 and appendix A
- Chandra: `CH/algorithm/rc.rs` (settings, merge, decay), `CH/cache.rs` (directions, levels of detail, grid), `CH/algorithm/trace.rs` (rays, deposit), `CH/algorithm/splat.rs` (shading), `CH/main.rs` (ray length, bounces)
- Port: `GAL/RealtimeRadianceCascades.js` `_createLayout`, `_levelsOf`, `_createOffsets`, `_createAccumulate`, `_createMerge`, `_gather`, `_depositRay`
- Ours: `RC/native.ts`, `RC/shaders.ts`, `RC/transport.ts`, `GAL/native-adapter.ts`
- Records: PROGRESS 2026-11-19, 2026-11-26, 2026-11-27; DECISIONS 2026-11-19, 2026-11-27; the [refactor plan](PLAN.md)
