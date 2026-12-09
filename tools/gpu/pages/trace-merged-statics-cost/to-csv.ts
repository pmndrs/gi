/// <reference types="node" />
/**
 * Turns test-runner `--json` files from the `trace-merged-statics-cost` page
 * (pmndrs/gi#244) into rows for `bench/results/trace-levers.csv`, the
 * merged-statics lever's family (#53's timing rows are there too).
 *
 *   node tools/gpu/pages/trace-merged-statics-cost/to-csv.ts <runner.json>... --hold <name> [--append] [--clock-file <file>] [--commit <hash>] [--device <text>]
 *
 * One hold is one bench-lock run holding several page runs (one mode each,
 * in a fresh browser); pass its JSON files in the order they ran, and the
 * hold's clock file (`--clock-file`) for its `note/...` rows. Metrics are
 * `merged-statics-cost/<hold>/<run>-<mode>/<what>`: `load/*` (from the
 * handover to the trees being ready), `memory/*` (the heap the platform and
 * adapter hold, and the arrays the trees keep), `move<k>/*` (a static object
 * moved: its frame, the frames to its group's switch, the extra time over
 * the baseline), `ddgi/*` (DDGI's trace and hit-shading passes).
 * Without --append the rows are printed.
 */

import { existsSync } from 'node:fs';
import { appendFile, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { clockNoteRowsFromOption } from '../../clock-note.ts';
import type { RunSummary } from '../../contract.ts';
import { gitCommit } from '../../measured-commit.ts';
import { browserFromUserAgent, deviceNameFromAdapter, formatValue, type MetricRow } from '../trace-bench/csv-rows.ts';
import type { ModeRun } from './main.ts';

const CSV_HEADER = 'date,commit,device,browser,scene,metric,value,note';
const CSV = resolve(import.meta.dirname, '..', '..', '..', '..', 'bench', 'results', 'trace-levers.csv');
const NOTE = 'trace-merged-statics-cost page (#244); one mode per fresh page; modes interleaved within the hold';

/** One mode-run's rows, under `prefix`. */
export function modeRunRows(run: ModeRun, prefix: string): MetricRow[] {
    const scene = run.scene;
    const rows: MetricRow[] = [];
    const add = (metric: string, value: number | null | undefined) => {
        if (value !== null && value !== undefined && Number.isFinite(value)) rows.push({ scene, metric: `${prefix}/${metric}`, value });
    };
    const load = run.load;
    add('load/ready_ms', load.readyMs);
    add('load/updates', load.updates);
    add('load/update_ms_total', load.updateMsTotal);
    add('load/first_update_ms', load.firstUpdateMs);
    add('load/long_task_ms', load.longTasks?.ms);
    add('load/gpu_build_ms', load.lastGpuBuildMs);
    add('load/merged_instances', load.merged.instances);
    add('load/merged_groups', load.merged.groups);
    add('load/meshes_merged_away', load.merged.meshesMergedAway);
    add('load/top_level_instances', load.topLevelInstances);
    add('load/gpu_trees_mb', load.gpuMemoryMb.total);
    if (run.cold) {
        add('load_cold/ready_ms', run.cold.load.readyMs);
        add('load_cold/update_ms_total', run.cold.load.updateMsTotal);
        add('load_cold/long_task_ms', run.cold.load.longTasks?.ms);
        if (run.cold.platformCollected !== null) add('memory/disposed_platform_collected', run.cold.platformCollected ? 1 : 0);
        if (run.cold.treesCollected !== null) add('memory/disposed_trees_collected', run.cold.treesCollected ? 1 : 0);
    }
    add('memory/heap_delta_mb', run.heap?.deltaMb);
    add('memory/merged_away_meshes', run.treeArrays?.mergedAwayMeshes);
    add('memory/merged_away_arrays_mb', run.treeArrays?.mergedAway.bufferMb);
    add('memory/group_arrays_mb', run.treeArrays?.groupVersions.bufferMb);
    add('memory/other_meshes_holding_arrays', run.treeArrays?.otherMeshesHolding);
    add('memory/other_arrays_mb', run.treeArrays?.other.bufferMb);
    run.moves.forEach((move, index) => {
        const at = `move${index + 1}`;
        add(`${at}/triangles`, move.triangles);
        add(`${at}/baseline_cpu_ms`, move.baseline.cpuMs);
        add(`${at}/baseline_wall_ms`, move.baseline.wallMs);
        add(`${at}/baseline_gpu_ms`, move.baseline.gpuSpanMs);
        add(`${at}/move_frame_cpu_ms`, move.moveFrame.cpuMs);
        add(`${at}/move_frame_wall_ms`, move.moveFrame.wallMs);
        add(`${at}/move_frame_gpu_ms`, move.moveFrame.gpuSpanMs);
        add(`${at}/move_frame_buffers_created_mb`, move.moveFrame.bytesCreatedMb);
        add(`${at}/frames_to_switch`, move.framesToSwitch);
        add(`${at}/worst_frame_wall_ms`, move.worstFrame.wallMs);
        add(`${at}/extra_to_switch_cpu_ms`, move.extraToSwitch.cpuMs);
        add(`${at}/extra_to_switch_wall_ms`, move.extraToSwitch.wallMs);
        add(`${at}/extra_to_switch_gpu_ms`, move.extraToSwitch.gpuSpanMs);
        add(`${at}/extra_until_settled_wall_ms`, move.extraUntilSettled.wallMs);
        add(`${at}/trim_frames`, move.trimFrames.length);
    });
    if (run.ddgiPasses) {
        add('ddgi/probes_per_frame', run.ddgiPasses.probesPerFrameMedian);
        add('ddgi/trace_ms_median', run.ddgiPasses.traceMs.median);
        add('ddgi/trace_ms_p90', run.ddgiPasses.traceMs.p90);
        add('ddgi/gi_direct_ms_median', run.ddgiPasses.directMs?.median);
        add('ddgi/gi_direct_ms_p90', run.ddgiPasses.directMs?.p90);
    }
    return rows;
}

async function main(): Promise<void> {
    const { values, positionals } = parseArgs({
        args: process.argv.slice(2),
        allowPositionals: true,
        options: { hold: { type: 'string' }, append: { type: 'boolean' }, device: { type: 'string' }, commit: { type: 'string' }, 'clock-file': { type: 'string' } },
    });
    if (positionals.length === 0 || !values.hold) {
        console.error('Usage: node tools/gpu/pages/trace-merged-statics-cost/to-csv.ts <runner.json>... --hold <name> [--append] [--clock-file <file>] [--commit <hash>] [--device <text>]');
        process.exit(2);
    }
    const lines: string[] = [];
    let runIndex = 0;
    let first: { prefix: string[]; scenes: Set<string> } | null = null;
    for (const file of positionals) {
        const summary = JSON.parse(await readFile(file, 'utf8')) as RunSummary;
        for (const page of summary.pages) {
            const data = page.data as { benchmark?: string; userAgent?: string; browserVersion?: string | null; runs?: ModeRun[] };
            if (data.benchmark !== 'trace-merged-statics-cost') continue;
            if (page.outcome !== 'pass' || !data.runs) {
                console.error(`skipping ${file}: ${page.outcome}`);
                continue;
            }
            const device = values.device ?? deviceNameFromAdapter(summary.adapter);
            const prefix = [summary.startedAt.slice(0, 10), values.commit ?? summary.commit ?? gitCommit(), device, browserFromUserAgent(data.userAgent ?? '', data.browserVersion ?? null)];
            first ??= { prefix, scenes: new Set() };
            for (const run of data.runs) {
                runIndex++;
                first.scenes.add(run.scene);
                const rows = modeRunRows(run, `merged-statics-cost/${values.hold}/${runIndex}-${run.mode}`);
                lines.push(...rows.map((row) => [...prefix, row.scene, row.metric, formatValue(row.value), NOTE].join(',')));
            }
        }
    }
    if (!first) {
        console.error('no passing trace-merged-statics-cost pages in those files');
        process.exit(1);
    }
    // The hold's clock: one note set for all its runs.
    const scenes = [...first.scenes].join('+');
    const clockRows = clockNoteRowsFromOption(values['clock-file']).map((row) => ({ ...row, scene: scenes, metric: row.metric.replace(/^note\//, `note/merged-statics-cost/${values.hold}/`) }));
    lines.push(...clockRows.map((row) => [...first.prefix, row.scene, row.metric, formatValue(row.value), NOTE].join(',')));
    if (!values.append) {
        console.log([`# ${CSV}`, CSV_HEADER, ...lines].join('\n'));
        return;
    }
    if (!existsSync(CSV)) await writeFile(CSV, `${CSV_HEADER}\n`);
    await appendFile(CSV, `${lines.join('\n')}\n`);
    console.error(`added ${lines.length} rows to ${CSV}`);
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(import.meta.filename)) {
    main().catch((error: unknown) => {
        console.error(error instanceof Error ? error.message : error);
        process.exit(1);
    });
}
