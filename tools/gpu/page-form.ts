/**
 * Quick and full forms of the long GPU pages. Runs in the browser, not in Node.
 *
 * Dennis's rule (2026-12-12): a whole test effort on the laptop stops at one
 * hour, and a page that takes many minutes is a design flaw. So the pages that
 * took 5 to 17 minutes on the RTX 3060 run a quick form by default: the same
 * checks with the same thresholds, on fewer frames, cases or rounds where the
 * page's own numbers allow it. Each page says in its header what its quick form
 * leaves out and why that keeps the check honest.
 *
 * The full form (the page as it was, for numbers that go into PROGRESS or a
 * decision) is one environment variable away, per page or for all of them:
 *
 *     VITE_RC_CHANGE_NOISE_FULL=1 pnpm test:gpu --filter radiance-cache-change-noise --timeout 3600000
 *     VITE_GPU_FULL=1 pnpm test:gpu --filter radiance-cache --timeout 3600000
 *
 * The full forms need a longer `--timeout` than the pages' `test.json`, which
 * is sized for the quick form so a hang is caught in minutes.
 */

export type PageForm = 'quick' | 'full';

/** `full` when the page's own variable or `VITE_GPU_FULL` is `1`, else `quick`. */
export function pageForm(variable: string): PageForm {
    const env = import.meta.env as Record<string, unknown>;
    return env[variable] === '1' || env.VITE_GPU_FULL === '1' ? 'full' : 'quick';
}
