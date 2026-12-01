# Moving gi onto the published sibling libraries

Plan written 2026-11-19 for Dennis's decision of that day (DECISIONS: gi uses the published `@pmndrs/bvh` and `@pmndrs/downsampler`; fixes go upstream as PRs or issues). Read against gi `main` 0d55a09, `radiance-cache` 7c80225, bvh 6163232 (0.1.0) and downsampler 78d5407 (0.1.0). **Steps A and B are done** (pmndrs/gi#63, branch `bvh-published`, 2026-11-28, on `@pmndrs/bvh` 0.1.1). **Step C is done** (pmndrs/gi#97, branch `sibling-c-ray-walk`, 2026-11-29). **Step D is built** (issue #98, branch `sibling-d-scene-trees`, 2026-11-30; pinned to the published `@pmndrs/bvh` 0.1.2 on 2026-12-01, merged as #166). **Step E is built** (#99, branch `sibling-e-levers`, 2026-12-01: two levers wired and off, two blocked on the package; RTX numbers in, M5 owed); F is open.


Read on 2026-11-19: gi `origin/main` 0d55a09, `origin/radiance-cache` 7c80225, bvh 6163232, downsampler 78d5407. Nothing was committed or filed.

**Update 2026-11-28: bvh 0.1.1 is out, and gi's `@pmndrs/rc-bvh` alias (Split RC) pins it** (branch `bump-bvh-0.1.1`). It ships three of the upstream items in §3: bvh#4 (item 1, a hit exactly at `tMax` is found), bvh#3 (item 2, bounded walk loops, faster on D3D12) and bvh#5 (item 4, `SceneTreesOptions.onTrianglesWritten`). Same layout (v2) and same peers as 0.1.0. downsampler#6 (item 5) is merged but not released. The migration itself (§5): steps A and B are done (#63), and the alias is gone.

## 1. Inventory (every import is in `packages/core/src/platform/`)

The trace imports are the same on both branches. 0.1.0 exports only `.`, `/worker`, `/three` and `/babylon`, so **every deep subpath import breaks**. Each one has to move to the root import.

| Import (used by) | 0.1.0 |
|---|---|
| root: `createTinyBvhBuilder`, `TinyBvhBuilder`, `TOPOLOGY_*`, `MeshTreeTopology`, `GPU_LAYOUT_*` (mesh-bvh-build, -topology, 6 tests) | root ✓ |
| `/gpu-layout` constants, `GpuLayoutMeshBvh` (layout, gpu-mesh-trees, deforming-trees) | root ✓ (layout v2) |
| `/gpu-hploc` `GpuHplocBuilder`, `planGpuHplocBatches` (gpu-mesh-trees) | root ✓ |
| `/gpu-lbvh` types `GpuLbvhBufferGeometry/MeshTree/Trees` | **renamed** (`GpuMeshBuffers`/`GpuMeshGeometry`, `GpuFirstTrees` result types) |
| `/gpu-mesh-refit` `GpuMeshRefit(+Kernels)` (deforming-trees) | root ✓; `setTree` with an offset now needs `nodeFormat` |
| `/gpu-refit` `GpuBvhRefit`, `BVH_REFIT_STAT*` (ray-queries, top-level-gpu) | root ✓ |
| `/gpu-instance-box`, `/refit-cpu` (`refitOnCpu`, `relativeSahCost`, `halfArea`, slot helpers, `PRIMITIVE_BOX_FLOATS`, `BVH_FLOAT_MAX`) | root ✓ (`refitOnCpu` refuses quantized nodes) |
| radiance-cache only: `/gpu-scan` (`createScanPipelines` with `{reduction, io, layout}`, `encodeScan`, `ScanIo`, `SCAN_*`) in compute/gpu-compute.ts, wgsl.ts | **gap**: not exported, and it has no io and no fallback. *Done (step A):* the scan is gi's, `platform/compute/scan.ts` and `workgroup-scan.ts` |
| radiance-cache only: `/wgsl-names` `wgslNameProblems` (compute.test, and DDGI's probe-reset and scroll tests) | **gap**: not exported. *Done (step A):* gi's copy, `platform/testing/wgsl-names.ts` (§3, item 3) |

Behind those imports, gi's own `platform/trace` (about 7,900 lines: walk, tree storage, GPU top level, deforming trees) is the pre-split code that bvh now owns (`src/trace`, `src/scene`). P3 deletes most of it.

## 2. Differences that matter

- **Layout:** `GPU_LAYOUT_VERSION` 1→2. The instance flags carry the mask in bits 8–15 and the material in bits 16–31. With masks on, gi's gather (`top-level-gpu.ts`) must write `0xff << 8`, or no ray hits anything. Defaults: 32-byte quantized nodes for scenes and walks (builders still write f32), static instances merged (only those marked `static: true`), a 40-byte hit record, and `BvhHit` with 7 fields.
- **Who owns the walk:** bvh, through `traceModuleWgsl({ traceSlot, triangleFilter: null, rayMasks, nodeFormat })`. gi keeps `giTraceClosest` and `giTraceAny` as its *platform contract* (contract/queries.ts, plus the gi* naming rule) as thin wrappers over `bvhTrace*`. gi also keeps a `bvhTrianglePasses` wrapper around `giMaterialPasses`, its alpha-aware `reference-tracer` (bvh's reference can't flag alpha-edge ambiguity), and `triangle-flags`.
- **Tie rule:** since 2026-11-17, when two boxes share an entry plane past `tMin`, the closest-hit walk enters the right one first (gi: left). On exact ties, hits may name another triangle, and the trace-bench numbers move.
- **Builders:** H-PLOC is capped at 256 MiB per batch (gi builds one batch; `gpuMaxBatchBytes: Infinity` restores that), `gpuQuantizeOnEmit` is on, and tinybvh runs from the `@pmndrs/bvh/worker` pool (with its Vite fix). `gpuMaxDepth` now also covers tinybvh trees.
- **The swap (#26, 2026-11-28):** gi no longer swaps tinybvh's trees in over the GPU's; tinybvh only builds what the GPU can't (DECISIONS 2026-11-28). bvh 0.1.1's `SceneTrees` swaps by default (`refine: true`); `refine: false` is gi's rule, so step D passes it. One gap: under `refine: false` a deforming mesh whose layout readback failed never gets a refit (gi refuses such a tree and falls back to tinybvh). pmndrs/bvh#8 asks for `refine: false` as the default and for that fallback.
- **Refit:** a deforming mesh refits an f32 copy and is re-quantized.
- **Dirty uploads:** BVH1/BVH2 upload only changed records, and a settled update costs about 5 µs. This is a win over gi's full rewrite.
- **Scan and sort:** subgroups only and internal (`scanTakeOrder()` takes no argument).
- **`SceneTrees` gaps:** `update` throws differently. gi's `requestTriangleFlags` install hook had no twin in 0.1.0; 0.1.1 adds `SceneTreesOptions.onTrianglesWritten` (bvh#5), so step D needs 0.1.1.

## 3. Upstream items

1. **Shipped in 0.1.1 (bvh#4): a hit exactly at `tMax` is now found.** The original item: **bvh issue: any-hit misses a hit at exactly `tMax`.** The docs promise `[tMin, tMax]` inclusive, and the triangle test is inclusive. Suspected cause: the slab test's entry distance (computed through `inverseDirection`) or `t = scaledT * (1/det)` rounds past a `tMax` that the caller computed exactly, and the any-hit walk has no slack the way the closest-hit walk's `farthest` does. Repro: pathtracer's interval boundary rays. Suggested fix: pad the `tMax` side of the slab test as the exit side already is, and pin it with an oracle case. gi's own walk has the same slab test, so the move adds no regression; gi gets the fix with step C.
2. **Shipped in 0.1.1 (bvh#3).** The original item: **bvh PR for #3.** Turn the four walk `loop {}`s in `wgsl.ts` and `query-wgsl.ts` into constant-bounded `for` loops, add the final returns, and fix the `walk-counters` anchor. This matters most to gi: GI-1.0's kernels are large, and pathtracer measured 3.3x on D3D12. Prove it with trace-oracle, query-oracle and trace-inline.
3. **Done in step A (#63).** The original item: **Scan: move it into gi's `platform/compute`; do not PR it.** Move `ScanIo` and the workgroup fallback (gpu-scan plus workgroup-scan, about 400 lines) into gi. Reasons: bvh's declared no-subgroups fallback is tinybvh, so it never needs the workgroup path; exporting a general scan widens bvh past BVHs; and gi already owns compaction, indirect args and `rebind`. This is gi's code, not a frozen sibling copy. Copy `wgslNameProblems` too (about 20 lines).
4. **Shipped in 0.1.1 (bvh#5, `SceneTreesOptions.onTrianglesWritten`).** The original item: **bvh PR (or issue): a triangle-flags hook on placement in `SceneTrees`**, the twin of `requestTriangleFlags` (MIGRATING §8). The other route is `meshStatus(mesh).placement`.
5. **Merged as downsampler#6, not yet released** (gi is on downsampler 0.1.x without it). The original item: **downsampler issue or PR: an ordered "first valid" uint fold with floor footprints** (see §4). DIVERGES l.164 already lists it as "no user has asked"; gi is that user.

## 4. Downsampler

| gi pass | Fit |
|---|---|
| `FilterProbeMask` (r32uint, about 8 levels, one dispatch per level) | **Needs a sibling change.** "First valid of the 2×2 children in raster order" isn't commutative, and Capsaicin drops the odd last row and column. downsampler's folds must be commutative, `'exact'` folds use the `2x…2x+2` footprint, and `'spd'` rejects folds. A `min` fold would be a divergence, so keep the hand-written pass (faithful port first) until item 5 lands. Small gain. |
| Hash-grid tile mips (4 levels) | **No.** Packed buffer cells, summed in workgroup memory, fused into `UpdateTiles`. Keep. |
| Hi-Z | **Drop-in, and new work:** RC4.2's SSGI needs Capsaicin's HZB. `{ source: depth, reduction: 'min' | 'max' }` under `'exact'` matches GPUMip DepthMin. Build it on downsampler from the start. |
| main: texture-store mips (alpha-weighted, sRGB through buffer copies, 9 levels) | **No.** The transform hook is planned but not built; `Reducer` `'weight'`/`'weighted'` covers 6 levels at most. Load time only. Keep. |
| main: sky SH, 19 sums to a scalar | **No.** `ScalarReduction` takes at most 8 channels. |

downsampler's SPEC §14 lists only these as gi's users. DDGI's per-frame mark, schedule and propagate reductions run over buffers, not pyramids.

## 5. Steps

**Order (DECISIONS 2026-11-19):** the radiance-cache merge (RC3.4, RC4.2–4.4), then #32 (`ddgi`→`gi`), then this migration. File items 1–5 now so that fixes ship in bvh 0.1.x. Work on one branch, `sibling-libs`, cut from main after the rename, in a worktree, as one PR with one commit per step.

| Step | Work | Size | Risk |
|---|---|---|---|
| A | **Done** (#63). Scan into `platform/compute` | S | low |
| B | **Done** (#63). Exact pin `@pmndrs/bvh@0.1.1` (not 0.1.0: step D needs its `onTrianglesWritten`); root imports; renamed types; delete `packages/bvh` and its pages (bvh-\*; the tlas-\* pages stay until D, see below), and with it the `@pmndrs/rc-bvh` alias, so `core` and `gi` take `@pmndrs/bvh` under its own name and `@pmndrs/reflections`' peer `@pmndrs/bvh ^0.1.0` (examples X1) no longer clashes with a workspace package of that name; `verify-packed`: bvh becomes a runtime dependency, not bundled; worker under Vite | M | low |
| C | **Done** (#97). Walk: `traceModuleWgsl` (f32 nodes, `rayMasks: false` first), `gi*` wrappers, `bvhTrianglePasses`, CPU tracer options | L | med |
| D | **Built** (#98, 2026-11-30; on bvh 0.1.2 since 2026-12-01, PR open). `SceneTrees` replaces gpu-mesh-trees, growable-storage, top-level-gpu, deforming-trees and the tree half of ray-queries; no `static` marks yet. gi's triangle flags install through `SceneTreesOptions.onTrianglesWritten` (bvh 0.1.1); the scene copy is the instance source and an updated slot is `replaceMesh` (bvh 0.1.2) | L | high |
| E | **Built** (#99, 2026-12-01; register below). Measured levers, each a register row with RTX and M5 numbers: quantized nodes, merged statics, `hitNormal: false` for shadow batches, masks | M | med |
| F | Motion: gi's own motion handling moves onto `@pmndrs/motion-vectors` (0.1.0 at first, 0.1.1 since 2026-12-01; DECISIONS 2026-11-27). The three adapter may keep three's `velocity` node as its source. What gi does with motion itself takes the package: the velocity contract the screen inputs promise, cut detection for history resets (screen-probe history, the GI denoiser, DDGI's change intake), camera motion from depth where an engine gives no velocity, and the package's oracle audit of three's velocity as a GPU page. Behind a toggle against today's path, judged by ghosting first (Dennis: ghosting is bad, latency is acceptable) | M | med |

**What B did beyond the table (2026-11-28):** gi's own mesh-tree and top-level workers gave way to `@pmndrs/bvh/worker`'s `createMeshBvhBuilder` and `createTopLevelBuilder`, or Vite would have inlined tinybvh into gi's dist with them; Vite dev servers (the examples, the viewer, verify:packed's app, and the README for users) keep `@pmndrs/bvh` out of `optimizeDeps`, as bvh's docs ask. The `tlas-oracle` and `tlas-bench` pages stay: they test gi's own top level (`top-level-gpu.ts` in `ray-queries`), which D replaces. tools/bvh (CPU tree tools of the copy) went with the copy.

**What C did beyond the table (2026-11-29):** each step is its own PR off main now (Dennis, 2026-11-29), not one commit on a shared `sibling-libs` branch. `GiRay` is an alias of `BvhRay`; `GiHit` stays gi's own five-field struct, since the radiance cache's kernels build one from stored hits. The trace bench's counted and tie-break walks copy the package's walk instead of gi's (the package's own `counters: true` walk has no origin counters and no tie-breaks). gi's `layout.ts`, `scene-assembly.ts` and the builders are untouched: D replaces them.

**What D did beyond the table (2026-11-30):** D waited for two bvh releases' worth of asks (bvh#9 `replaceMesh`, bvh#10 the caller's instance table; issue #98), so the moving-object path needs no workaround: the gather reads the scene copy's records, a moved instance is written once, and a reshaped slot keeps its tree until the new one is placed. gi's own lower `gpuMaxDepth` (a tools option) refuses GPU trees only, through a wrapper around the GPU builder, since the package's refuses tinybvh's too. The timer can take back a pass the update didn't record (`GpuTimer.dropPass`), so the two platform passes keep their names and are timed only when they run. The package's limit `RangeError`s become `GILimitError`. Poses are handed on with the scene copy's vertex buffer, again when it is replaced. `top-level-async`, `top-level-shape` and `mesh-bvh-async` went too, and `tlas-bench`; `tlas-oracle` stays, on the public surface. gi's CPU side of tracing (`layout`, `top-level`, `sah-builder`, `scene-assembly`, `triangle-packing`, `mesh-bvh*`) stays for now: the CPU tracer, the alpha-aware reference, `trace-gpu`'s batch kernel and about fifteen tool pages assemble f32 scenes with it, and moving them onto the package's `assembleTraceScene` (quantized by default, another box padding) is a tools change with pages of its own to run. Known gaps and the options chosen: DECISIONS 2026-11-30.

**Step E (2026-12-01, #99 with #53; DECISIONS 2026-12-01).** Quantized nodes and ray masks are toggles, `GIPlatformImplOptions.traceLevers` (`TraceLevers` in `trace/wgsl.ts`), off by default and read when the platform is made; both pass `trace-oracle` and `tlas-oracle` with the lever on (`VITE_GI_TRACE_LEVERS`). Merged statics and `hitNormal` are not wired: 0.1.2 refuses to merge with gi's instance source and can't un-merge an instance that moves, and has `hitNormal` on its batch kernel's record only. Both are measured bench-only so the upstream asks carry numbers. The `trace-levers` page times each as an interleaved A/B (8 rounds) and counts steps per ray with the package's counted walk; `bench/results/trace-levers.csv`. gi has no platform register, so the rows are here. Ratios are on over off, median of rounds (min-max), RTX 3060 Laptop, every run INVALID timing (hot, shared laptop GPU; the wired levers were run twice, hot and cool start, and agree):

| Lever | Toggle | Correctness (lever on) | RTX: speed | RTX: steps per ray, memory | M5 | Read |
|---|---|---|---|---|---|---|
| Quantized nodes | `traceLevers.quantizedNodes` (off) | `trace-oracle` PASS 85 s, `tlas-oracle` PASS 109 s, 0 mismatches | closest 0.89-0.93 on Bistro interior and Sponza's air rays, Sponza surface 1.00-1.02; any hit 1.02-1.17 (ranges 0.61-1.55) | +0.0 to +0.4%; nodes −50% (Sponza 192.9 → 96.4 MB, Bistro interior 31.6 → 15.8 MB) | owed (decides) | a memory lever; slower closest hits on the RTX |
| Ray masks | `traceLevers.rayMasks` (off) | `trace-oracle` PASS 88 s, `tlas-oracle` PASS 104 s, 0 mismatches | 0.97-1.01, every range spans 1 | identical; no memory | owed | costs nothing measurable; nothing gained until a technique masks |
| Merged statics (#53) | none: blocked (bvh 0.1.2 throws with an `instanceSource`; no un-merge; gi has no static signal) | not wired; bench-only answers match on ≥ 99.989% of rays | bench only, the package directly: Sponza 1.23-1.49, Bistro interior 1.17-1.54 (surface rays 1.49 and 1.28) | surface steps 118.5 → 81.7 and 119.2 → 90.3; nodes +0.2% / +1.0% | owed | the biggest lever; needs upstream (static marks through the instance source, un-merge on a move, merging after the first update) |
| `hitNormal: false` for shadow batches | none: nothing to wire (0.1.2's `hitNormal` is the batch kernel's record; any-hit never computes a normal) | not wired | bench only, closest hits without `bvhFinishClosest`: 1.00-1.01 | identical | owed (Metal may differ) | nothing to gain on the RTX; upstream ask (a trace-module `hitNormal`) is low priority |

**The check list is shorter since 2026-11-29 (Dennis; DECISIONS of that day):** no full `pnpm test:gpu` after a step. Each step runs the pages below that exercise what it changed, and its PR names the ones it left out.

**Step F, first piece (2026-11-30, #100):** camera-cut detection in the radiance cache from `@pmndrs/motion-vectors` (`cutDetection`, off; DECISIONS 2026-11-30). gi's velocity already has the package's convention, so nothing was converted. Left of F: the contract's wording, camera motion from depth as the no-velocity fallback, the oracle audit page (needs the package to ship its oracle materials), and a depth read that takes a float colour depth (an ask upstream).

**Step F, second piece (2026-12-01, #100, branch `motion-vectors-step-f2`; DECISIONS 2026-12-01):** gi pins `@pmndrs/motion-vectors` 0.1.1, which ships both upstream asks (a float colour depth read, motion-vectors#17; `MotionOracle` exported, #18). Cut detection reads any `FrameScreen` depth, with no skip and no copy on `radiance-cache-cut`. `FrameScreen.velocity` states the package's contract (wording only). `three-velocity-oracle` audits three's velocity as the adapter hands it over against the package's oracle: 0 px on camera and rigid motion, inside the package's 0.01 px bar. **Left of F:** camera motion from depth as the no-velocity fallback. It needs a platform change (an optional screen channel, so the cache can take velocity when there is one without three hosts dropping it) and a non-default setting judged by ghosting, since camera-only motion ghosts on moving objects; DECISIONS 2026-12-01 lists what it takes.

**Step F, third piece (2026-12-01, #100, branch `motion-vectors-step-f3`; DECISIONS 2026-12-01):** camera motion from depth for a host with no velocity, off. The platform gains `'preferred'` screen channels (`ScreenChannelNeed`), so the cache can take velocity when there is one while three keeps drawing it; the cache's `motionFromDepth` reprojects by `MotionFromDepth` on a screen without velocity, and `motionFromDepthAlways` (compare `rcdepthmotion`, E14) forces it for an A/B. New page `radiance-cache-depth-motion`. With this, F's work list is done; what stays open is Dennis's call on the defaults (`rccut`, `rcdepthmotion`) and the issue's gate pages with the depth path.

**Checks after each step (the original list):** lint, typecheck, unit tests. From C on, also: `trace-oracle` (0 mismatches), `trace-materials`, `trace-inline`, `trace-bench-quick` (all tracers agree), `trace-runtime-trees`, `ddgi-gpu-trees` (was `ddgi-tree-swap`), `ddgi-trees-no-subgroups`, `scene-*`, `three-composite`, `three-neutrality`, `three-deforming-gi`, `platform-compute` (both reduction paths), every `radiance-cache-*` page (hash-grid, image, overflow, probes, scenes, stability, temporal, three, viewer, world-cache), `examples-site`. Then the full `pnpm test:gpu`; accuracy pages within noise.

**Mac (M5 Pro):** the same correctness set after C and D. It is the deciding machine for E: quantized nodes were 3–7% slower there. Intel UHD gets correctness only.

**Overall:** about 1.5–2 weeks of agent time, with a net deletion of about 6–8k lines.
