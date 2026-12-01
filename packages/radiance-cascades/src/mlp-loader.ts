/**
 * Loads `@pathtracer/mlp` (pmndrs/pathtracer's network, MIT) at run time, for
 * Split RC's network bounce only (`bounceSource: 'network'`, pmndrs/gi#152).
 *
 * The package is an optional sibling from a private repository. It is pinned
 * once, by the radiance cache that used it first (`linkedSiblings` in
 * packages/cache/package.json: a sibling may be pinned in one package.json
 * only, tools/sibling-manifests.ts), and resolved the same way for every
 * package: vite and vitest give the pinned clone, or a module that throws the
 * reason where it is missing or at another commit (tools/optional-siblings.ts),
 * and TypeScript reads the clone or the declarations in
 * packages/cache/src/neural-cache/mlp-unavailable.d.ts (tsconfig `paths`).
 * Nothing imports it statically, so a checkout or a bundle without it builds
 * and runs, and the technique runs its own bounce with one warning.
 *
 * In the published `@pmndrs/gi/radiance-cascades` the package stays external
 * and isn't a dependency (packages/gi/vite.config.ts, `OPTIONAL_RUNTIME_IMPORTS`):
 * the import rejects at run time where the package can't be resolved.
 *
 * Split RC's own copy of the cache's `mlp-loader.ts`: a technique package
 * imports no other technique's files.
 */

import type * as Mlp from '@pathtracer/mlp';

export type MlpModule = typeof Mlp;

export function loadMlp(): Promise<MlpModule> {
    return import('@pathtracer/mlp');
}
