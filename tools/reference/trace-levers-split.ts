/**
 * Step E's trace levers (`trace-levers`, pmndrs/gi#99) as short runs, so each stays inside the
 * clock rule (DECISIONS 2026-11-05: a VALID run starts below 70 C and throttles in under 5% of
 * its loaded samples). The page's default job (four comparisons on two scenes) holds the RTX
 * 3060 Laptop loaded for about 170 s and throttled in 60-80% of its samples on every try; one
 * comparison on one scene is about 20 s of load and was VALID in 4 runs of 8 from 50 C, with
 * `merged-statics` INVALID on both scenes (2026-12-01).
 *
 * Each run is one scene, one comparison and one ray mode (closest hits, then any hit), through `bench-lock run` with its cool wait and its
 * own clock file. The runs are queued one after another, so other jobs can take the lock between
 * them. A run whose verdict isn't VALID is retried once at the end. With `--append`, each VALID
 * run's rows go to `bench/results/trace-levers.csv` (`levers-to-csv.ts`).
 *
 *   node tools/reference/trace-levers-split.ts [--out bench/results/incoming/trace-levers-split]
 *     [--scenes sponza,bistro-interior] [--only quantized-nodes,ray-masks,finish-skipped,merged-statics]
 *     [--cool-below 51] [--cool-wait-max-minutes 8] [--append] [--dry-run]
 */

import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { judgeTiming, readClockSummary } from '../gpu/clock-note.ts';

const ROOT = resolve(import.meta.dirname, '..', '..');

const { values } = parseArgs({
    options: {
        out: { type: 'string', default: 'bench/results/incoming/trace-levers-split' },
        scenes: { type: 'string', default: 'sponza,bistro-interior' },
        only: { type: 'string', default: 'quantized-nodes,ray-masks,finish-skipped,merged-statics' },
        'cool-below': { type: 'string', default: '51' },
        'cool-wait-max-minutes': { type: 'string', default: '8' },
        append: { type: 'boolean' },
        'dry-run': { type: 'boolean' },
    },
});

interface Run {
    readonly name: string;
    readonly scene: string;
    readonly comparison: string;
    readonly mode: string;
    readonly json: string;
    readonly clock: string;
}

function list(text: string): string[] {
    return text.split(',').map((item) => item.trim()).filter(Boolean);
}

const outDir = resolve(ROOT, values.out);
mkdirSync(outDir, { recursive: true });
const runs: Run[] = [];
for (const scene of list(values.scenes)) {
    for (const comparison of list(values.only)) {
        // `finish-skipped` traces closest-hit rays only.
        for (const mode of comparison === 'finish-skipped' ? ['closest'] : ['closest', 'any']) {
            const name = `${scene}-${comparison}-${mode}`;
            runs.push({ name, scene, comparison, mode, json: join(outDir, `${name}.json`), clock: join(outDir, `${name}.clock.json`) });
        }
    }
}

function verdictOf(run: Run): string {
    const summary = existsSync(run.clock) ? readClockSummary(run.clock) : null;
    if (!summary || !existsSync(run.json)) return 'missing';
    return judgeTiming(summary).kind;
}

function execute(run: Run, attempt: string): string {
    const env = { ...process.env, VITE_TRACE_LEVERS_SCENES: run.scene, VITE_TRACE_LEVERS_ONLY: run.comparison, VITE_TRACE_LEVERS_MODES: run.mode };
    const args = ['tools/reference/bench-lock.ts', 'run', '--cool-below', values['cool-below'], '--cool-wait-max-minutes', values['cool-wait-max-minutes'], '--what', `trace levers ${run.name}${attempt}`, '--clock-file', run.clock, '--', 'pnpm', 'test:gpu', '--filter', 'trace-levers', '--gpu', 'nvidia', '--json', run.json];
    console.log(`\n== ${run.name}${attempt}`);
    if (values['dry-run']) return 'dry run';
    spawnSync(process.execPath, args, { cwd: ROOT, env, stdio: 'inherit', shell: false });
    const verdict = verdictOf(run);
    console.log(`== ${run.name}${attempt}: ${verdict.toUpperCase()}`);
    return verdict;
}

const verdicts = new Map<string, string>();
for (const run of runs) verdicts.set(run.name, execute(run, ''));
for (const run of runs) if (verdicts.get(run.name) !== 'valid' && !values['dry-run']) verdicts.set(run.name, execute(run, ' (retry)'));

const valid = runs.filter((run) => verdicts.get(run.name) === 'valid');
console.log(`\n${valid.length} of ${runs.length} runs VALID.`);
for (const run of runs) console.log(`  ${run.name}: ${verdicts.get(run.name)}`);

if (values.append) {
    for (const run of valid) {
        spawnSync(process.execPath, ['tools/gpu/pages/trace-bench/levers-to-csv.ts', run.json, '--append', '--clock-file', run.clock], { cwd: ROOT, stdio: 'inherit', shell: false });
    }
} else if (valid.length > 0) {
    console.log('\nRows (add --append to write them):');
    for (const run of valid) console.log(`  node tools/gpu/pages/trace-bench/levers-to-csv.ts ${run.json} --append --clock-file ${run.clock}`);
}
