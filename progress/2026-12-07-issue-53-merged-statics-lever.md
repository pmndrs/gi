## 2026-12-07 · #53 · merged static trees behind the `mergedStatics` trace lever, checked and timed · implementer (Opus 5.5)

Did: branched from main and merged #225's branch (`origin/fix/issue-53-21-merged-statics-triangle-trim`, still open: the static hint and bvh 0.1.3).
- `TraceLevers.mergedStatics` (trace/wgsl.ts), off by default; the walk's text doesn't change.
- `ray-queries.ts`: `mergeStaticInstances` follows the lever; `copyMergedGeometry` stays false (gi hands over its arrays once). `static: packed.static` goes in the snapshot, and the `staticChanged` of every handed-over upload goes into `trees.update`. New `rays.mergedStaticCounts`.
- `gi/triangle-flags` covers merged groups: a group's range (`MERGED_GROUP_RANGE`) takes each triangle's mesh from word 11's source instance. A merged-away mesh's flag request rewrites its group.
- Pages: `VITE_GI_TRACE_LEVERS=merged-statics` in `trace-oracle` and `trace-materials` gives every instance its own mesh copy, marked static, so every visible GI instance merges. `trace-levers`' `merged-statics` now runs through the platform, with a new `surface-shadow` set (sun shadow rays) and `VITE_TRACE_LEVERS_ROUNDS`.

Verified:
- Unit tests: `pnpm test` 2,422 passed; four new #53 tests in `mesh-trees.test.ts` (off by default, same hits, group flag rewrites, a moved instance leaves its group). `pnpm typecheck` clean.
- RTX 3060 Laptop (`--gpu nvidia`, ampere), Chrome 158, one bench-lock hold: `trace-oracle`, `trace-runtime-trees`, `scene-copy`, `trace-materials` PASS; then with `merged-statics`, `trace-oracle` and `trace-materials` PASS.
- Intel UHD (`--gpu intel`, gen-12lp), one page at a time: the same six runs, all PASS. With merging, every case merged (`many-instances` 200 instances, the mirrored box); 0 shared-edge rays slipped.
- Deliberate breaks fail. Reading instance 0 instead of word 11 in the flags kernel failed `trace-materials` (merged) on Intel: per-instance see-through 84.3% agree. Dropping `staticChanged` failed the moved-instance unit test. Both were reverted.

Numbers (RTX, `trace-levers`, `rays.encodeBatch`): merged against instanced. 12 VALID holds of 12 tries, 3 per scene and mode, 2 rounds each (6 ratios). Each hold queued in pmndrs/denoiser's GPU lock, then gi's bench lock, after cooling to 56 C. Starts 54-55 C, 0% thermal, loaded SM median 1,170-1,695 MHz, hottest 74-80 C. The watcher saw no other headless Chrome. Rows: `bench/results/trace-levers.csv` (2026-12-07, `bc32da54`).

| Scene | Set | Merged / instanced, median [min-max] | Steps per ray, instanced → merged |
| --- | --- | --- | --- |
| Sponza | surface, closest | 1.32 [1.14-1.41] | 118.5 → 85.7 |
| Sponza | surface, any | 1.31 [1.20-1.45] | 22.9 → 29.8 |
| Sponza | sun shadow, any | 1.78 [1.73-1.86] | 55.6 → 34.6 |
| Sponza | air grid, closest / any | 1.31 [1.05-1.32] / 1.20 [1.05-1.25] | 38.4 → 35.0 / 17.7 → 20.0 |
| Bistro int. | surface, closest | 1.34 [1.29-1.51] | 119.2 → 96.3 |
| Bistro int. | surface, any | 1.39 [1.31-2.53] | 42.5 → 43.6 |
| Bistro int. | sun shadow, any | 1.14 [1.03-1.24] | 17.2 → 24.2 |
| Bistro int. | air grid, closest / any | 1.12 [1.06-1.24] / 1.54 [1.49-1.58] | 44.0 → 39.5 / 29.2 → 25.8 |

- **The any-hit steps that rose (Sponza 22.9 → 29.8) still trace faster:** merged rays enter one instance instead of 1.8 and walk 5 top-level nodes instead of 8. That's an observation; the cause wasn't profiled.
- In these bench scenes every mesh is single-use, so all 132 (Sponza) and 1,186 (Bistro) instances merge into one group. Node bytes rise 0.2% and 1.1%. Agreement is 99.989% or more.

Not verified:
- DDGI's own probe-trace and shading passes with the lever (only the platform's batch kernels).
- What a static object leaving its group costs (the whole group is rebuilt).
- Load time, and the CPU memory merged-away meshes hold.
- The viewer by hand; X3.
- `tlas-oracle` with merging.

Next:
- **Default:** merging should become the default, since it was faster in every set and every round. Measure the group-leave cost, load time and CPU memory first. Merging also needs hosts to mark statics (`userData.giStatic`). Dennis decides.
- Ship #225 first: this branch carries it.
