import { resolve } from 'path';
import { configDefaults, defineConfig } from 'vitest/config';
import { optionalSiblingsPlugin } from './tools/optional-siblings.ts';

export default defineConfig({
    // Optional siblings (`@pathtracer/mlp`): the pinned clone, or a module that throws when loaded.
    plugins: [optionalSiblingsPlugin()],
    test: {
        environment: 'node',
        // A package with no tests yet (the M0 skeleton) is not a failure.
        passWithNoTests: true,
        // A test's time limit is here to stop a hang, not to measure speed. With vitest's
        // 5 s default, a different handful of sub-second tests timed out on every run that
        // shared the CPU with a render or another agent's suite (pmndrs/gi#8). Tests that
        // need longer still set their own limit; no test's own limit was changed.
        testTimeout: 30_000,
        // Agent worktrees under .claude/ are full checkouts; without this every
        // one of them runs its own copy of the suite.
        exclude: [
            ...configDefaults.exclude,
            '.claude/**',
            '**/dist/**',
            'tools/emsdk/**',
            // Runs publish.yml's steps in throwaway git repositories: about 30 s of
            // child processes, which starved other tests' timeouts when run beside
            // them. It has its own script and CI step: `pnpm test:release`.
            'tools/release/publish-workflow.test.ts',
        ],
    },
    resolve: {
        // The umbrella imports itself by name. Node's self-reference resolves that
        // through package.json `exports` to `dist/`, which doesn't exist before a
        // build, so point it at the source. Exact-match per subpath: a plain string
        // key is a prefix alias.
        alias: [
            { find: /^@pmndrs\/gi$/, replacement: resolve(__dirname, 'packages/gi/src/index.ts') },
            { find: /^@pmndrs\/gi\/(core|ddgi|three|radiance-cascades|radiance-cache)$/, replacement: resolve(__dirname, 'packages/gi/src/$1.ts') },
        ],
    },
});
