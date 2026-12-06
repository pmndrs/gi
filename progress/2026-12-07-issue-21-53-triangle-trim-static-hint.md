## 2026-12-07 · #21 and #53 · the triangle trim call and the static hint, waiting for the bvh release · implementer (Opus 5.5)

Did:
- **#21, the triangle trim.** pmndrs/bvh#23 adds `SceneTrees.trimTriangles()`. Here, `askForNodeTrim` in `packages/core/src/platform/trace/ray-queries.ts` now asks for it, with the same rule as the node trim: once the scene has settled and nothing is building, trim when the records fill less than 3/4 of the buffer. New counter `PlatformRayQueries.triangleTrims`.
- **Pages.** `trace-runtime-trees` step 5 now requires the triangle trim whenever the extra mesh left the buffer under the trim share. `ddgi-memory` can add one 960-triangle ball after the load (`VITE_DDGI_MEMORY_ADD_BALL=1`) and reports the doubling buffers twice: once the ball is in (`ball_*`), and once the scene has settled (`settled_*`).
- **#53, the parts outside ray-queries.ts.**
  - `InstanceDescriptor.static` (contract/scene.ts): a hint that the instance never moves.
  - `PlatformScene` keeps the hint until the instance moves, is hidden or shown, or is destroyed. It names each such slot once in `SceneUpload.staticChanged`, and `packGiInstances()` gains a `static` array.
  - In three, `userData.giStatic === true` sets the hint (user-data.ts, scene-sync.ts).
  - The step E test that pinned bvh 0.1.2 refusing merged statics now pins the new behaviour: merging works with an instance source, and a merged instance that moves leaves its group.
- **Not committed:** the package.json files stay on bvh 0.1.2, with a `"//"` TODO. The branch was built against the local bvh build at `feat/triangle-trim` (bvh `main` plus #23), linked into node_modules by hand.

Verified: Windows, with the local bvh build linked.
- `pnpm typecheck` is clean. eslint is clean on every changed file. The full `pnpm lint` flags only my untracked local link scripts.
- vitest for `packages/core`, `packages/three` and `packages/ddgi` passes, including the new static-hint tests and the triangle half of the #21 trim test (the triangle buffer doubles, then trims to its size, with the hits unchanged).
- GPU pages, Intel UHD (`--gpu intel`, intel/gen-12lp), headless Chrome 158: `trace-runtime-trees`, `scene-copy`, `platform-recompiles`, `trace-oracle` and `ddgi-memory` (Sponza, with the ball) all PASS.
  - `trace-runtime-trees` step 5 ran four times: the cabinet row and the furnished room, each with GPU trees and with tinybvh only. In all four the vertex, node and triangle trims happened, 0 answers changed, and the oracle passed.
  - Cabinet row, triangles: 9.64 MB with 4.82 MB in use, trimmed to 4.82 MB. Furnished room: 25.90 MB with 17.77 MB in use, trimmed to 17.77 MB.
  - The first try served bvh's worker files from outside the worktree, and Vite refused them. These runs use a copy of the package inside `node_modules`.
- The same five pages on the **RTX 3060** (`--gpu nvidia`, nvidia/ampere), headless Chrome 158, in one bench-lock hold after the quiet runs (commit ce21bede, Sponza with the ball): all PASS. In `trace-runtime-trees` step 5, all four runs trimmed the vertex, node and triangle buffers, with 0 answers changed and the triangle rows the same as on Intel (9.64 to 4.82 MB, 25.90 to 17.77 MB). `ddgi-memory` gave the same byte counts as the Intel run in the table below.

Not verified:
- No timing: what a trim costs in its frame (one GPU copy of the buffer) is not measured.
- The viewer by hand.
- X3 itself. The Sponza ball row below comes from `ddgi-memory`.

Numbers: Sponza, `ddgi-memory` with `VITE_DDGI_MEMORY_ADD_BALL=1`, Intel UHD. These are byte counts of the buffers gi makes, so they don't depend on the GPU. MB means 10^6 bytes; each cell is buffer / in use.

| | vertex | nodes | tree triangles | acceleration | core total |
|---|---|---|---|---|---|
| loaded | 114.01 / 114.01 | 192.77 / 192.77 | 275.73 / 275.73 | 468.63 | 649.23 |
| one ball (960 triangles) added | 228.01 / 114.02 | 385.54 / 192.80 | 551.46 / 275.78 | 937.29 | 1231.90 |
| settled, 130 frames later, 3 trims | 128.27 / 114.02 | 192.80 / 192.80 | 275.78 / 275.78 | 468.76 | 663.63 |

Before this change the settled triangle buffer stayed at 551.46 MB, so the core total stayed at about 939 MB. The triangle trim gives back 275.7 MB more.

Next (after #23 merges and bvh is released; ray-queries.ts belongs to #23's H-PLOC staging until then):
- Pin the release in both package.json files and drop the TODO.
- Wire merged statics in ray-queries.ts:
  - a `TraceLevers.mergedStatics` lever, off by default;
  - `mergeStaticInstances` following it;
  - `static: packed.static` in `instanceSnapshot()`;
  - `staticChanged` from every handed-over upload into `trees.update`.
- `gi/triangle-flags` must also cover merged groups (`onTrianglesWritten` names them with `mesh: null`). For each record it reads the source instance (word 11) and takes that instance's mesh for the mask. Without that, merged triangles lose their cutout and single-sided tests.
- RTX numbers on gi's real closest-hit and any-hit passes before a default is picked.
