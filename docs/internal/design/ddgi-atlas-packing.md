# Packing DDGI's shared probe atlas tighter

Written 2026-12-06 (implementer, Opus 5.5). **This is a proposal. Nothing here is built.** It follows up item 3 of PR #208's "Next" (issue #10): "an atlas layout that doesn't widen every layer to the widest volume would make nested volumes much cheaper". The recommendation is at the end.

## In one paragraph

All of a DDGI technique's volumes share one set of three probe textures (irradiance, distance, probe data), so a renderer can read every volume through 6 bindings. Today each volume's horizontal row of probes is one array layer, and every layer is as large as the largest volume's row. A volume with a smaller footprint leaves the rest of each of its layers empty. In X3 with the curtains' volume on, that empty space is **51.7 MB (49.3 MiB), 38% of the atlas**. The best option, **a pool of tiles in probe order**, would leave at most one partly filled layer: 1.1 MB in X3, so DDGI would drop from 191.7 MB to about 141 MB. With one volume, its layout is exactly today's. The cost is about 10 extra arithmetic operations each time a shader looks up a probe's tile, with no extra texture read. **Recommendation: build it after #18 (PR #216) merges.**

## How the atlas is laid out today

`planVolumes` (packages/ddgi/src/volumes.ts, design in [m3-moving.md](m3-moving.md) §4.1):

- Volume `v` has `nx × ny × nz` probes. It owns the array layers `[layerBase_v, layerBase_v + ny_v)`: one layer per probe row `y`. Probe `(x, y, z)` owns tile `(x, z)` in layer `layerBase_v + y`.
- Every layer is `W × H` tiles, where `W` is the largest `nx` and `H` the largest `nz` over all volumes. A 2D array texture can't have layers of different sizes.
- So volume `v` wastes `ny_v × (W × H − nx_v × nz_v)` tile slots. A volume whose footprint is the largest wastes nothing. Every other volume wastes part of every one of its layers.

Each tile slot costs the same in every texture. At the default settings (6 × 6 irradiance texels and 14 × 14 distance texels, each with a 1-texel border), one slot is:

| Texture | Texels a slot | Bytes a texel | Bytes a slot |
| --- | --- | --- | --- |
| Irradiance (`rgba16float`) | 8 × 8 | 8 | 512 |
| Distance (`rg16float`; `rgba16float` without `texture-formats-tier1`) | 16 × 16 | 4 (8) | 1,024 (2,048) |
| Probe data (`rgba16float`) | 1 | 8 | 8 |
| **Total** | | | **1,544 (2,568)** |

With light groups, each extra irradiance layer adds another 512 B a slot, and so does the composed atlas: 3,080 B a slot with three irradiance layers (two light groups and the environment's). Padding grows with it.

## Measured padding

### How it was measured

These numbers come from the library's own CPU plan. A scratch script called `planVolumes`, `fieldLayout` and `fieldBytes` (the functions `prepare` uses to size the textures and that `stats.memory` reports) for each configuration below, and checked that slots × 1,544 B equals `fieldBytes` for the real atlas. The script isn't committed; the formula above is enough to recompute any row by hand.

The `ddgi-memory` GPU page was **not** run. It starts each scene with its manifest's single volume, and a single volume has no padding by construction, so it can't show this. The byte counts it reports come from the same `fieldBytes`. As a cross-check, the plan is consistent with #208's measured totals. Turning the curtains' volume on grew DDGI from 54.9 to 191.7 MB, which is +136.8 MB. Of that, the atlas accounts for +106.2 MB (19,425 to 88,200 slots). The remaining 30.6 MB fits the curtains' volume's own buffers (history, scratch, update lists) and the larger points texture. That part wasn't computed here.

### Results

Default tile sizes and `rg16float` distances. "Share" is padding as a share of the atlas's slots.

| Configuration | Volumes (nx × ny × nz) | Probes | Atlas today (W × layers × H) | Padding slots | Share | Padding |
| --- | --- | --- | --- | --- | --- | --- |
| **X3 Sponza, 1 m volume alone** | 37×21×25 | 19,425 | 37×21×25 | 0 | 0% | 0 |
| **X3 Sponza + curtains (shipped: 0.25, 0.5, 0.25 m)** | 72×14×35 + 37×21×25 | 54,705 | 72×35×35 | 33,495 | **38.0%** | **51.7 MB (49.3 MiB)** |
| X3 Sponza + curtains at 0.25 m on every axis (not shipped) | 72×27×35 + 37×21×25 | 87,465 | 72×48×35 | 33,495 | 27.7% | 51.7 MB |
| X2, town at 8 m + near window at 1.5 m (default) | 32×8×32 + 25×5×25 | 11,317 | 32×13×32 | 1,995 | 15.0% | 3.1 MB |
| X2, town at 8 m + 3.5 m and 1.5 m windows | 32×8×32 ×2 + 25×5×25 | 19,509 | 32×21×32 | 1,995 | 9.3% | 3.1 MB |
| X2, town at 4 m + near window at 1.5 m | 32×8×32 + 49×9×49 | 29,801 | 49×17×49 | 11,016 | 27.0% | 17.0 MB |
| X2, town at 12 m + near window at 1 m | 32×8×32 + 17×3×17 | 9,059 | 32×11×32 | 2,205 | 19.6% | 3.4 MB |
| `ddgi-camera-volume`: Bistro exterior 4 m + 1.5 m window | 32×12×32 + 44×14×47 | 41,240 | 44×26×47 | 12,528 | 23.3% | 19.3 MB |
| `ddgi-volumes`: two-room + dense, walls in the band | 15×12×15 + 17×7×9 | 3,771 | 17×19×15 | 1,074 | 22.2% | 1.7 MB |
| `ddgi-volumes`: two-room + dense, band across the room | 9×12×15 + 17×7×9 | 2,691 | 17×19×15 | 2,154 | 44.5% | 3.3 MB |
| `ddgi-saved-bake`: two-room + camera window | 7×5×7 + 17×7×9 | 1,316 | 17×12×9 | 520 | 28.3% | 0.8 MB |
| `ddgi-wake-air-probes`: Cornell in two halves | 8×12×12 ×2 | 2,304 | 8×24×12 | 0 | 0% | 0 |

What the table shows:

- **Only volumes of different footprints pay.** One volume, or volumes of equal footprint (Cornell's halves), waste nothing.
- **X3's padding is the same 33,495 slots whether the curtains are 0.5 m or 0.25 m up the cloth.** All of it is in Sponza's 21 layers, each widened from 37 × 25 to 72 × 35 tiles. The curtains' volume itself fills its layers exactly. #208 chose 0.5 m on y partly to save layers, but the padding comes from the coarse volume's layers, not the curtains' layers.
- On a device without `texture-formats-tier1` (distances in `rgba16float`), X3's padding is **86.0 MB**. With three irradiance layers (two light groups), it would be **103.2 MB**.
- Saved bakes store the atlases as they are, so an X3 curtains bake carries the same 51.7 MB of empty tiles (uncompressed).

## Two packings

Both keep the shared atlas: one set of three 2D-array textures, so the shading module still binds 6 textures. Both keep each probe's tile whole, borders included, so filtering inside a tile is unchanged. Probe numbering, histories, update lists, the points texture and the scheduler are untouched, because they already work by probe index. Only **where a probe's tile is** changes.

### Option 1: rows side by side

Keep "a probe row is a rectangle in a layer", but let a volume put several of its rows in one layer. The planner chooses a layer size `W × H` (at least the largest footprint). Volume `v` fits `kx_v = floor(W / nx_v)` rows across and `kz_v = floor(H / nz_v)` down, so `k_v = kx_v × kz_v` rows per layer. Row `y` goes to:

```
layer     = layerBase_v + y / k_v
r         = y % k_v
tile (x, z) = (x + (r % kx_v) × nx_v,  z + (r / kx_v) × nz_v)
```

The planner searches `W` and `H` for the fewest slots.

**Memory saved** (best `W × H` found by searching up to 4× the largest footprint on each axis):

| Configuration | Layer (tiles) | Layers | Padding left | Saved |
| --- | --- | --- | --- | --- |
| X3 + curtains (shipped) | 74 × 75 | 11 | 6,345 slots | **41.9 MB** |
| X3 + curtains, folding across only (`kz = 1`, one division) | 74 × 35 | 25 | 10,045 slots | 36.2 MB |
| X2 default | 32 × 128 | 3 | 971 slots | 1.6 MB |
| X2, town at 4 m | 49 × 147 | 5 | 6,214 slots | 7.4 MB |
| Bistro + camera window | 44 × 96 | 11 | 5,224 slots | 11.3 MB |
| two-room + dense (band across) | 18 × 18 | 10 | 549 slots | 2.5 MB |

Rows only pack whole. Sponza's 37 × 25 rows fit only twice across a 74-tile layer, which is why padding is left over.

### Option 2: one pool of tiles, in probe order

Forget rows. Number every probe across all volumes, as the technique already does (`probeBase_v + x + nx_v × (z + nz_v × y)`), and give probe `i` the `i`-th tile slot, filling each `W × H` layer row by row:

```
i         = probeBase_v + x + nx_v × (z + nz_v × y)
layer     = i / (W × H)
inLayer   = i − layer × (W × H)
tile (x, z) = (inLayer − (inLayer / W) × W,  inLayer / W)
```

`W × H` stays today's (the largest `nx` and `nz`). Only the last layer can be partly empty, and layers = `ceil(probes / (W × H))`.

- **With one volume, this is today's layout exactly:** `i = x + nx × (z + nz × y)` with `W = nx`, `H = nz` gives layer `y` and tile `(x, z)`. The same holds for any set of volumes of equal footprint. So single-volume atlases, saved bakes, the viewer's atlas overlay and every GPU page that reads a single volume's texels stay byte for byte as they are.
- The probe-data texture becomes a plain array in probe-index order: probe `i`'s texel is texel `i` of the texture, row by row. The CPU readback in `ddgi-technique.ts` (today `((layerBase + y) × H + z) × W + x`) becomes `probeBase + probe`.
- Layers never exceed today's (`ceil(N / (W × H)) ≤ Σ ny`), so a nested volume hits the 256-layer limit later than today.

**Memory saved:**

| Configuration | Layers (today) | Padding left | Saved | DDGI after |
| --- | --- | --- | --- | --- |
| **X3 + curtains (shipped)** | 22 (35) | 735 slots, 1.1 MB | **50.6 MB** | **≈ 141 MB** (from 191.7) |
| X3 + curtains at 0.25 m everywhere | 35 (48) | 735 slots | 50.6 MB | ≈ 208 MB (from 258.7) |
| X2 default | 12 (13) | 971 slots | 1.6 MB | |
| X2, town at 4 m | 13 (17) | 1,412 slots | 14.8 MB | |
| X2, town at 12 m + 1 m window | 9 (11) | 157 slots | 3.2 MB | |
| Bistro + camera window | 20 (26) | 120 slots | 19.2 MB | |
| two-room + dense (walls in band / across) | 15, 11 (19) | 54 / 114 slots | 1.6 / 3.1 MB | |
| Any single volume | same | 0 | 0 | unchanged |

"DDGI after" is #208's measured total minus the computed saving. It isn't a new measurement.

**A variant, 2b: a power-of-two layer** (for example 64 × 32 tiles). The divisions become shifts and masks, and it saves the same (50.8 MB in X3). But a single volume's layout changes too: its rows stop being rectangles, saved bakes need a new format version, and a single volume gains up to 0.4 MB of last-layer padding (Bistro). It is listed for the cost comparison below. The single-volume identity of option 2 is worth more than the 4 operations it saves.

## What changes in the shaders

Today every reader and writer finds a probe's tile from its slot `(x, y, z)` in two pieces: `slot.xz` for the tile, and `ddgiAtlasLayer(volume, slot) = layerBase + slot.y` for the layer. Both options replace those two pieces with one function that returns both, used everywhere a tile is found:

```wgsl
// Where a probe's tiles are in the shared atlases: tile (x, z) of one array layer.
struct DdgiTile {
    xz: vec2i,
    layer: i32,
}

fn ddgiProbeTile(volume: DdgiVolume, slot: vec3i) -> DdgiTile
```

For option 2, the volume table's `counts.w` (today the layer base) becomes the volume's `probeBase`. `atlasTiles` (`texels.zw`) already holds `W` and `H`. No table texel is added, and #18's new rotation texel is unaffected. Option 1 needs two more numbers per volume (`kx`, `kz`). The table has room (`validMin.w`, `validMax.w`), but the update kernels' four sampling `vec4f`s are full, so it also needs two more uniform words.

How each kind of pass finds a probe's texel:

- **Sample** (`wgsl/sample.ts`: `ddgiCornerWeight`, `ddgiAccumulateVolume`; the host's module in `wgsl/shading.ts`). Each of the 8 corners computes its slot as now, then calls `ddgiProbeTile` once. Its probe-data `textureLoad`, its distance UV and its irradiance UV (`ddgiTileUv`) take `tile.xz` and `tile.layer` instead of `slot.xz` and `layerBase + slot.y`. `DdgiCornerWeight` carries the tile instead of, or beside, the slot. `ddgiAtlasLayer` goes away. The UV maths inside a tile doesn't change.
- **Trace** (`wgsl/trace.ts`, `ddgiLayeredVolume`, the bounce light). It uses the same corner function, so the same change applies. Light groups' layer `L` still sits `L × W` tiles to the right: `tile.x + L × W`, as today with `slot.x`.
- **Blend** (`wgsl/blend.ts`). It reads each probe's old texels with `ddgiAtlasTexel(probe, texel, …)` in layer `ddgiProbeLayer(probe)`. Both take the tile, computed once per workgroup, since a workgroup is one probe. The kernel already has the probe index, so the tile comes straight from `probeBase + index` with no slot in between.
- **Border and write** (`wgsl/write.ts`, `ddgiStoreIrradianceTile` and the distance loop; `wgsl/compose.ts`). The border is inside the tile: `ddgiBorderSource` maps each border texel to the interior texel it copies, relative to the tile's corner. Only the tile's corner moves (`tile.xz × tileSize`, `tile.layer`), and nothing about the border changes. It is computed once per probe, outside the texel loop.
- **Others that read one probe's tile:** `wgsl/mark.ts` (2 distance reads), `wgsl/propagate.ts` (neighbour distance reads), `wgsl/irradiance-sh.ts` (the SH export), `wgsl/scroll.ts` (clearing entering planes' probe data) and `wgsl/probe-reset.ts`. They change the same way. `scroll` and `probe-reset` take `probeBase` in their uniforms instead of `layerBase`.
- **CPU:** `planVolumes` (atlas counts, `probeBase` instead of `layerBase`), `writeVolumeParameters` (`counts.w`), the probe-data readback in `ddgi-technique.ts`, the scroll and probe-reset uniforms, and `volumes.test.ts`. `layout.ts` and `saved-field.ts` size everything from `atlasCounts`, so their sizes follow by themselves.

This changes the shading module's WGSL interface (`ddgiAtlasLayer` goes, `ddgiProbeTile` comes, `counts.w` means something else), so the module's `version` goes from 2 to 3, and [docs/api/platform.md](../../api/platform.md) and the NOTES line on version 2 say so.

### Saved bakes

For option 2, an old file can't be misread. Its sections' sizes match the new layout only when no volume had padding, and in that case the layout is the same (see the identity above). Any file with padding fails the size check `loadField` already makes (`SavedFieldError`, problem `layout`). So no format version is strictly needed. Still, the header should record the layout, so the error message can say why. If the build lands before a release that ships #18's format 3, it can share that version. Option 1 changes every multi-volume layout and needs a version.

## Extra cost per lookup

These are operation counts, not timings. One "lookup" is one corner probe of one sample: sampling reads 8 corners per volume, and 16 in a fade band where two volumes blend.

**Today's corner**, counted by hand from `ddgiCornerWeight` plus the irradiance read: about 130 scalar arithmetic operations and **3 texture reads** (probe data, distance, irradiance). Finding the tile costs 1 integer add (`layerBase + y`). T1.6 measured that hoisting arithmetic out of this loop (with `inverseSqrt`) saved 16% of a renderer's GI cost at 1440p, so arithmetic here matters, not only reads.

The divisions are by values that are the same for every pixel (`W × H`, `W`, `k`). WGSL's integer `/` by such a value isn't a single instruction on any current GPU. None has a 32-bit integer divider, so compilers emit a sequence of roughly 10 to 15 instructions, plus WGSL's guard against dividing by zero. This is an estimate from how compilers lower integer division, not something we disassembled. The counts below use the float form instead: `u32((f32(i) + 0.5) × reciprocal)` with the reciprocal worked out once per sample, which is 3 operations. Why it is exact: `(i + 0.5) / d` is always at least `0.5 / d` from the nearest whole number. WGSL's float division may be off by 2.5 units in the last place, and the multiply adds half a unit. Together that is a relative error under about 2^-21.4, which stays below `0.5 / d` while `i` is under about 1.38 million. The planner would throw past **2^20 = 1,048,576 probes**, as it throws past 8 volumes. The largest setup measured here has 87,465.

| | Finding a tile, per corner | Extra over today | Extra texture reads | Indirections |
| --- | --- | --- | --- | --- |
| Today | 1 add | | | none |
| Option 1, two fold axes | 2 divisions (3 each), 2 remainders, 2 multiply-adds, 1 add | **+10** | 0 | none |
| Option 1, across only | 1 division, 1 remainder, 1 multiply-add, 1 add | **+5** | 0 | none |
| **Option 2** | index (2 multiply-adds, 1 add), 2 divisions (3 each), 2 remainders | **+10** | 0 | none |
| Option 2b (power-of-two layer) | index (3), 1 and, 1 shift + 1 and, 1 shift | +6 | 0 | none |
| Option 2 with integer `/` | as option 2, with each division about 12 to 17 instructions | ≈ +30 | 0 | none |

So option 2 adds about 10 operations to a corner's 130, **about 8% more arithmetic per probe sampled, with no extra reads and no lookup table**. Two volumes in a fade band pay it twice, as they pay everything twice. In the update kernels (blend, write, compose, scroll, probe-reset), the tile is computed once per probe, not per texel, so the cost there is negligible.

Option 1's per-row work could be hoisted, since a cage's 8 corners lie in 2 rows, bringing it to about +2 per corner. That means restructuring the corner loop in sample, trace and the host module, which is more change than option 2's single function. Without the hoist, it costs as much as option 2 and saves less.

What a texture cache sees is unchanged in kind. Neighbouring pixels still read the same few texels of the same tiles. Neighbouring corners were in different tiles before, and they still are.

## How each fits the settled rules

- **The shared-atlas rule** (m3-moving.md §4.1: one atlas set for all volumes, because a shading module may bind at most 6 textures). Both options keep it: still three 2D-array textures and one volume table. What changes is the rule's second half, "each layer is as large as the largest volume's footprint; volume v owns layers `[base_v, base_v + ny_v)`". Under option 2 a layer is still that large, but volumes no longer own whole layers. That is a design change and needs a DECISIONS entry when it's built, plus an "as built" note in m3-moving.md §4.1.
- **The one-fallback rule** (DECISIONS 2026-11-09, "Subgroups first: what 'fallback' means"). Neither option depends on an optional feature, so neither needs a fallback. Each is **one** layout for every number of volumes: with one volume, option 2's formula gives today's layout, not a second path. The old layout isn't kept beside it. What must not happen is "the old layout for one volume, the pool for several": that would be two GPU paths for one job. The float division is not a fallback either; it's the only form.
- **The 10-bit irradiance opt-in and the `rgba16float` distance fallback** are orthogonal. They change bytes per slot, not the slot count, so both options save in proportion: 86.0 MB instead of 51.7 MB on a device with the distance fallback.
- **No test hooks:** `ddgiProbeTile` is ordinary production code, tested on the CPU through its twin in `volumes.ts`.

## How it meets #18 (rotated volumes, PR #216)

#18 is changing `volumes.ts`, `sample.ts`, `trace.ts`, `scroll.ts`, `saved-field.ts` and others. It adds a rotation texel to the table (9 texels a row) and turns the cage and the probe positions, not the tile addressing. The two changes don't overlap in meaning, but they touch neighbouring lines in `DdgiVolume`, `ddgiCornerWeight`, `planVolumes` and the table writer. Building this on top of #18's merge avoids a messy conflict in the same functions. Option 2 needs no table texel, so it doesn't compete with #18 for table space.

## Done when (for the build)

- Unit tests: for every configuration in the tables above, the planner's padding is under one layer; for a single volume and for equal footprints, every probe's tile is the same as today's; `ddgiProbeTile`'s CPU twin matches a brute-force numbering; the planner throws past 2^20 probes.
- GPU (RTX 3060 and Intel UHD): `ddgi-volumes`, `ddgi-camera-volume`, `ddgi-saved-bake`, `ddgi-wake-air-probes`, `ddgi-shading-consistency` pass; `m4-textured-accuracy --curtain-volume` reads the same accuracy as #208 (+9.3% and +17.9%) within the run-to-run noise; DDGI's memory there is about 141 MB.
- Owed, under the bench lock: the sampling cost on `ddgi-volumes`' cost case and `ddgi-shading-timing`, before and after. This is recorded, not gated.

## Recommendation

**Build option 2, the pool in probe order with today's layer size and the float division, after #18 (PR #216) merges.**

- **Gain:** it removes all padding except what can sit in the last layer: **50.6 MB** of X3's 191.7 MB with the curtains on (26% of DDGI) and 19.2 MB on the Bistro camera-volume page. Every measured setup whose volumes differ in footprint had 9 to 45% of its atlas as padding. Saved bakes shrink by the same amount. Nested volumes also stop eating into the 256-layer limit. The curtains' volume would then add about 86 MB instead of 137 MB. That is a step toward the #10 decision's revisit condition ("its probe count and update time come down enough that a default costs nothing worth a toggle"), though it does nothing for update time.
- **Cost:** one addressing function replacing a two-part pattern on about 45 lines in 12 shader files. About 10 operations more per probe sampled (about 8%), no extra reads, no indirection. A shading-module version bump. A single volume's layout, bakes and debug views don't change at all.
- **Not option 1:** it saves less (41.9 MB at best in X3), needs a footprint search and two more uniforms, and costs as much per corner unless the corner loop is restructured.
- **Not 2b:** its 4 operations cheaper per corner don't pay for changing every single-volume layout and bake.

The shaders don't get too complex for the gain: the change is mechanical and in one place. Even so, the gain is only for setups with several volumes, which today are opt-in (X3's curtains toggle, X2, the GPU pages). If Dennis would rather not spend a build on that, nothing breaks by waiting. In the meantime, the advice in NOTES stands: prefer volumes of the same footprint, or nested boxes whose x-z footprint matches the coarse one's.
