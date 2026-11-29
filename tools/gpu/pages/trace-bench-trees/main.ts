/**
 * Which tree builder traces fastest, scene by scene: the platform's walk over
 * four builders' trees of the same meshes, on the same rays.
 *
 * - `ours-tinybvh`: tinybvh's default builder (SIMD Bonsai), what the
 *   platform's mesh trees end up as;
 * - `ours-hploc`: our GPU H-PLOC, what the platform's mesh trees start as
 *   before tinybvh's replace them;
 * - `ours-tinybvh-hploc`: tinybvh's own scalar H-PLOC;
 * - `ours-tmbuild`: three-mesh-bvh's SAH with leaves of 4, the Three.js
 *   Split RC port's tree;
 * - `ours-tinybvh-recheck`: the first again at the end, to show the run's drift.
 *
 * Each also reports its trees' SAH cost against tinybvh's default.
 *
 * Without parameters it runs the Split RC gallery in both its forms
 * (config.ts, `GENERATED_SCENE_IDS`), which need no model files. The model
 * scenes run from the same page with the environment variable the bench reads:
 *
 *   VITE_DDGI_TRACE_QUERY="scene=sponza" pnpm test:gpu trace-bench-trees
 *
 * and likewise `bistro-interior` and `bistro-exterior`. Slow on those; run it
 * on its own.
 */
import { runTraceBenchPage } from '../trace-bench/run.ts';

await runTraceBenchPage({
    scenes: ['rc-gallery', 'rc-gallery-objects'],
    profile: 'full',
    query: 'tracer=ours-tinybvh,ours-hploc,ours-tinybvh-hploc,ours-tmbuild,ours-tinybvh-recheck',
});
