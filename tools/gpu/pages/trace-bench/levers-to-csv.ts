/// <reference types="node" />
/**
 * Turns test-runner `--json` files from the `trace-levers` page (step E,
 * pmndrs/gi#99) into CSV rows: `bench/results/trace-levers-m5.csv` for the
 * Apple M5 (every row's note says a Mac's timing is a hint),
 * `bench/results/trace-levers.csv` for any other GPU.
 *
 *   node tools/gpu/pages/trace-bench/levers-to-csv.ts <runner.json> [--append] [--csv <file>] [--device <text>] [--commit <hash>] [--clock-file <file>]
 *
 * Columns: date, commit, device, browser, scene, metric, value, note. Per
 * comparison and set: `levers/<comparison>/<set>/ratio_{median,min,max}_of_rounds`
 * (on over off; above 1 the lever is faster), `off_mrays_per_s_median` and
 * `on_mrays_per_s_median` (loaded), `agreement`, and the counted walk's means
 * per side (`off_steps`, `on_steps`, `off_mesh_nodes`, ..., which don't depend
 * on the GPU's load); per comparison `levers/<comparison>/{off,on}_node_bytes`
 * and `..._node_bytes_in_use`. With the bench lock's clock file (`--clock-file`,
 * or `DDGI_CLOCK_FILE` when run under the lock) the clock's `note/...` rows too.
 * Without --append the rows are printed.
 */

import { existsSync } from 'node:fs';
import { appendFile, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { clockNoteRowsFromOption } from '../../clock-note.ts';
import type { RunSummary } from '../../contract.ts';
import { gitCommit } from '../../measured-commit.ts';
import { browserFromUserAgent, deviceNameFromAdapter, formatValue, type MetricRow } from './csv-rows.ts';
import type { LeversBenchData, WalkCounts } from './levers-bench.ts';
import { median } from './statistics.ts';

const CSV_HEADER = 'date,commit,device,browser,scene,metric,value,note';
const RESULTS = resolve(import.meta.dirname, '..', '..', '..', '..', 'bench', 'results');
const M5_CSV = resolve(RESULTS, 'trace-levers-m5.csv');
const OTHER_CSV = resolve(RESULTS, 'trace-levers.csv');
const NOTE = 'trace-levers page (step E); interleaved A/B; ratio on/off of loaded rates per round';
const APPLE_NOTE = `Mac GPU timing: a hint not the record; ${NOTE}`;

const COUNT_FIELDS: [string, keyof WalkCounts][] = [
    ['steps', 'steps'],
    ['mesh_nodes', 'meshNodes'],
    ['top_level_nodes', 'topLevelNodes'],
    ['instance_entries', 'instanceEntries'],
    ['triangle_tests', 'triangleTests'],
];

/** One page's rows. */
export function leversRows(data: LeversBenchData): MetricRow[] {
    const rows: MetricRow[] = [];
    for (const scene of data.scenes) {
        const name = scene.scene;
        rows.push({ scene: name, metric: 'levers/probes', value: scene.probes }, { scene: name, metric: 'levers/instances', value: scene.instances });
        for (const comparison of scene.comparisons) {
            const prefix = `levers/${comparison.comparison}`;
            if (comparison.memory) {
                rows.push(
                    { scene: name, metric: `${prefix}/off_node_bytes`, value: comparison.memory.off.nodes },
                    { scene: name, metric: `${prefix}/on_node_bytes`, value: comparison.memory.on.nodes },
                    { scene: name, metric: `${prefix}/off_node_bytes_in_use`, value: comparison.memory.off.nodesInUse },
                    { scene: name, metric: `${prefix}/on_node_bytes_in_use`, value: comparison.memory.on.nodesInUse },
                );
            }
            if (comparison.merged) {
                rows.push({ scene: name, metric: `${prefix}/static_instances`, value: comparison.merged.staticInstances }, { scene: name, metric: `${prefix}/merged_groups`, value: comparison.merged.groups });
                // Since #53 the comparison runs through the platform, which also reports these.
                if (comparison.merged.mergedInstances !== undefined) rows.push({ scene: name, metric: `${prefix}/merged_instances`, value: comparison.merged.mergedInstances });
                if (comparison.merged.meshesMergedAway !== undefined) rows.push({ scene: name, metric: `${prefix}/meshes_merged_away`, value: comparison.merged.meshesMergedAway });
            }
            for (const set of comparison.sets) {
                const setPrefix = `${prefix}/${set.set}`;
                rows.push(
                    { scene: name, metric: `${setPrefix}/ratio_median_of_rounds`, value: set.ratioMedian },
                    { scene: name, metric: `${setPrefix}/ratio_min_of_rounds`, value: set.ratioMin },
                    { scene: name, metric: `${setPrefix}/ratio_max_of_rounds`, value: set.ratioMax },
                    { scene: name, metric: `${setPrefix}/off_mrays_per_s_median`, value: median(set.offMraysPerRound) },
                    { scene: name, metric: `${setPrefix}/on_mrays_per_s_median`, value: median(set.onMraysPerRound) },
                    { scene: name, metric: `${setPrefix}/agreement`, value: set.agreement },
                );
                for (const [side, counts] of [['off', set.offCounts], ['on', set.onCounts]] as const) {
                    if (!counts) continue;
                    for (const [metric, field] of COUNT_FIELDS) rows.push({ scene: name, metric: `${setPrefix}/${side}_${metric}`, value: counts[field] });
                }
            }
        }
    }
    return rows;
}

async function main(): Promise<void> {
    const { values, positionals } = parseArgs({
        args: process.argv.slice(2),
        allowPositionals: true,
        options: { append: { type: 'boolean' }, csv: { type: 'string' }, device: { type: 'string' }, commit: { type: 'string' }, 'clock-file': { type: 'string' } },
    });
    if (positionals.length !== 1) {
        console.error('Usage: node tools/gpu/pages/trace-bench/levers-to-csv.ts <runner.json> [--append] [--csv <file>] [--device <text>] [--commit <hash>] [--clock-file <file>]');
        process.exit(2);
    }
    const summary = JSON.parse(await readFile(positionals[0], 'utf8')) as RunSummary;
    const device = values.device ?? deviceNameFromAdapter(summary.adapter);
    const apple = /apple/i.test(device);
    const lines: string[] = [];
    for (const page of summary.pages) {
        const data = page.data as unknown as LeversBenchData;
        if (data.benchmark !== 'trace-levers') continue;
        if (page.outcome !== 'pass') {
            console.error(`skipping ${page.name}: ${page.outcome}`);
            continue;
        }
        const prefix = [summary.startedAt.slice(0, 10), values.commit ?? summary.commit ?? gitCommit(), device, browserFromUserAgent(data.userAgent, data.browserVersion)];
        // The clock's rows name the run's scenes and comparisons, so several runs in one file stay apart.
        const runScenes = data.scenes.map((scene) => scene.scene).join('+');
        const runComparisons = [...new Set(data.scenes.flatMap((scene) => scene.comparisons.map((comparison) => comparison.comparison)))].join('+');
        const clockRows = clockNoteRowsFromOption(values['clock-file']).map((row) => ({ ...row, scene: runScenes, metric: row.metric.replace(/^note\//, `note/${runComparisons}/`) }));
        const rows: MetricRow[] = [...leversRows(data), ...clockRows];
        lines.push(...rows.map((row) => [...prefix, row.scene, row.metric, formatValue(row.value), apple ? APPLE_NOTE : NOTE].join(',')));
    }
    if (lines.length === 0) {
        console.error('no passing trace-levers pages in that file');
        process.exit(1);
    }
    const file = values.csv ? resolve(values.csv) : apple ? M5_CSV : OTHER_CSV;
    if (!values.append) {
        console.log([`# ${file}`, CSV_HEADER, ...lines].join('\n'));
        return;
    }
    if (!existsSync(file)) await writeFile(file, `${CSV_HEADER}\n`);
    await appendFile(file, `${lines.join('\n')}\n`);
    console.error(`added ${lines.length} rows to ${file}`);
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(import.meta.filename)) {
    main().catch((error: unknown) => {
        console.error(error instanceof Error ? error.message : error);
        process.exit(1);
    });
}
