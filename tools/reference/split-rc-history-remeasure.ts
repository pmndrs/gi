/**
 * pmndrs/gi#145: re-measures Split RC's two history choices on the rebuilt
 * solver, as many short runs under the bench lock. The choices were "measured
 * and kept" on the first solver, which no longer exists:
 *
 * - `decay` (link `splitdecay`): the factor a direction's sums shrink by each
 *   frame, so it averages about 1 / (1 - decay) frames. 0.97 is the solver's
 *   (Chandra's), 0.94 the Three.js port's.
 * - `heldRays` (link `splitheld`): a direction holding this many rays or
 *   fewer does not shrink, so a rarely hit direction keeps its light. 2 is
 *   the solver's (Chandra's); 0 lets every direction fade.
 *
 * For each scene and each pair of the two, two runs, each its own bench-lock
 * hold so other lanes can take the GPU between them:
 *
 * - `viewer-split-rc-budget` at stride 4 alone: the settling curve, the
 *   flicker over 64 frames and the GPU time. With one stride the page has no
 *   reference of its own (`againstReference` is null); the bias against the
 *   default pair is the settled mean's ratio, printed at the end.
 * - `viewer-split-rc-response` with the scene's `light-step:0`: the share of
 *   the step still to go, frame by frame.
 *
 * Both pages read the pair from their link (`readSplitRcSettings`), which
 * falls back to the default for a value outside the viewer's choices. So
 * each run's report is checked for the pair it was asked for, and a run
 * that ran something else is marked so.
 *
 *   node tools/reference/split-rc-history-remeasure.ts [--out bench/results/incoming/split-rc-history]
 *     [--scenes two-room,sponza] [--decays 0.94,0.97,0.99] [--held 0,2,8] [--pages budget,response]
 *     [--gpu nvidia|intel] [--skip-existing] [--dry-run]
 *
 * `--dry-run` prints every run's command and environment without running it.
 * `--skip-existing` leaves out a run whose report is already there (to pick
 * up after an interruption). The reports are `<out>/<page>-<scene>-decay<d>-held<h>.json`.
 */

import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

const ROOT = resolve(import.meta.dirname, '..', '..');

const { values } = parseArgs({
    options: {
        out: { type: 'string', default: 'bench/results/incoming/split-rc-history' },
        scenes: { type: 'string', default: 'two-room,sponza' },
        decays: { type: 'string', default: '0.94,0.97,0.99' },
        held: { type: 'string', default: '0,2,8' },
        pages: { type: 'string', default: 'budget,response' },
        gpu: { type: 'string' },
        'skip-existing': { type: 'boolean' },
        'dry-run': { type: 'boolean' },
    },
});

/**
 * The viewer's choices (SPLIT_RC_DECAY_CHOICES and SPLIT_RC_HELD_RAYS_CHOICES in
 * apps/viewer/src/techniques/split-rc-settings.ts), repeated here so the script runs under plain
 * node without the viewer's imports. A value outside them would silently run the default, so it is
 * refused up front; the check on each report catches the lists drifting apart.
 */
const DECAY_CHOICES = [0.9, 0.94, 0.97, 0.985, 0.99];
const HELD_RAYS_CHOICES = [0, 1, 2, 4, 8];
/** The solver's defaults (DEFAULT_SPLIT_RC_HISTORY): the pair the others are compared with. */
const DEFAULT_DECAY = 0.97;
const DEFAULT_HELD_RAYS = 2;
/** One ray per 4 x 4 pixels: the viewer's default stride (DECISIONS 2026-11-30), set in the link so a later change of default doesn't change these runs. */
const RAY_STRIDE = 4;

type PageKind = 'budget' | 'response';
const PAGE_NAMES: Record<PageKind, string> = { budget: 'viewer-split-rc-budget', response: 'viewer-split-rc-response' };

interface Run {
    readonly name: string;
    readonly page: PageKind;
    readonly scene: string;
    readonly decay: number;
    readonly heldRays: number;
    readonly json: string;
}

function numberList(text: string, label: string, choices: readonly number[]): number[] {
    const numbers = text.split(',').map((item) => Number(item.trim()));
    for (const value of numbers) {
        if (!choices.includes(value)) throw new Error(`--${label}: ${value} is not one of the viewer's choices (${choices.join(', ')}); the page would run the default instead`);
    }
    return numbers;
}

const scenes = values.scenes.split(',').map((item) => item.trim()).filter(Boolean);
const decays = numberList(values.decays, 'decays', DECAY_CHOICES);
const heldChoices = numberList(values.held, 'held', HELD_RAYS_CHOICES);
const pages = values.pages.split(',').map((item) => item.trim()) as PageKind[];
for (const page of pages) if (!(page in PAGE_NAMES)) throw new Error(`--pages: '${page}' is neither budget nor response`);
if (values.gpu !== undefined && values.gpu !== 'nvidia' && values.gpu !== 'intel') throw new Error(`--gpu: '${values.gpu}' is neither nvidia nor intel`);

const outDir = resolve(ROOT, values.out);
mkdirSync(outDir, { recursive: true });

// Scene first, then page, so a scene's pairs run back to back and an interrupted set has whole scenes.
const runs: Run[] = [];
for (const scene of scenes) {
    for (const page of pages) {
        for (const decay of decays) {
            for (const heldRays of heldChoices) {
                const name = `${page}-${scene}-decay${decay}-held${heldRays}`;
                runs.push({ name, page, scene, decay, heldRays, json: join(outDir, `${name}.json`) });
            }
        }
    }
}

/** The link both pages read the Split RC settings from (`readSplitRcSettings`). */
function settingsLink(run: Run): string {
    return `splitstride=${RAY_STRIDE}&splitdecay=${run.decay}&splitheld=${run.heldRays}`;
}

function pageEnvironment(run: Run): Record<string, string> {
    if (run.page === 'budget') {
        // The budget page uses its own stride list, not the link's.
        return { VITE_SPLIT_RC_BUDGET_SCENE: run.scene, VITE_SPLIT_RC_BUDGET_STRIDES: String(RAY_STRIDE), VITE_SPLIT_RC_BUDGET_LINK: settingsLink(run) };
    }
    return { VITE_SPLIT_RC_RESPONSE_CASES: `${run.scene}:light-step:0`, VITE_SPLIT_RC_RESPONSE_LINK: settingsLink(run) };
}

interface PageReport {
    readonly outcome: string;
    readonly data: Record<string, unknown>;
}

/** The page's entry in the runner's `--json` report (tools/gpu/contract.ts, `RunSummary`), or null. */
function readPageReport(run: Run): PageReport | null {
    if (!existsSync(run.json)) return null;
    const summary = JSON.parse(readFileSync(run.json, 'utf8')) as { pages?: Array<{ name: string; outcome: string; data: Record<string, unknown> }> };
    const page = summary.pages?.find((entry) => entry.name === PAGE_NAMES[run.page]);
    return page ? { outcome: page.outcome, data: page.data } : null;
}

/** Whether the page ran the pair it was asked for: the link falls back to the default for a value it doesn't know. */
function ranRequestedPair(run: Run, report: PageReport): boolean {
    const settings = report.data.settings as { decay?: number; heldRays?: number } | undefined;
    return settings?.decay === run.decay && settings?.heldRays === run.heldRays;
}

function execute(run: Run): string {
    const env = { ...process.env, ...pageEnvironment(run) };
    const runner = ['tools/gpu/run.ts', '--filter', PAGE_NAMES[run.page], '--json', run.json, ...(values.gpu ? ['--gpu', values.gpu] : [])];
    const args = ['tools/reference/bench-lock.ts', 'run', '--what', `gi#145 split-rc history ${run.name}`, '--', process.execPath, ...runner];
    const shownEnv = Object.entries(pageEnvironment(run))
        .map(([key, value]) => `${key}='${value}'`)
        .join(' ');
    const shownArgs = args.map((arg) => (arg === process.execPath ? 'node' : arg.includes(' ') ? `"${arg}"` : arg)).join(' ');
    console.log(`\n== ${run.name}\n   ${shownEnv} node ${shownArgs}`);
    if (values['dry-run']) return 'dry run';
    if (values['skip-existing'] && readPageReport(run)) return describeReport(run);
    spawnSync(process.execPath, args, { cwd: ROOT, env, stdio: 'inherit', shell: false });
    const outcome = describeReport(run);
    console.log(`== ${run.name}: ${outcome}`);
    return outcome;
}

function describeReport(run: Run): string {
    const report = readPageReport(run);
    if (!report) return 'no report';
    if (!ranRequestedPair(run, report)) return `${report.outcome}, but it ran other settings than asked`;
    return report.outcome;
}

const outcomes = new Map<string, string>();
for (const run of runs) outcomes.set(run.name, execute(run));
if (values['dry-run']) process.exit(0);

// The numbers to compare, one line a run.
const round = (value: unknown, digits = 4): string => (typeof value === 'number' && Number.isFinite(value) ? String(Number(value.toFixed(digits))) : '?');

/** The settled mean (the budget page's last settling point) of a scene's run with the default pair, for the bias. */
function defaultSettledMean(scene: string): number | null {
    const run = runs.find((candidate) => candidate.page === 'budget' && candidate.scene === scene && candidate.decay === DEFAULT_DECAY && candidate.heldRays === DEFAULT_HELD_RAYS);
    return run ? settledMean(run) : null;
}

function budgetResult(run: Run): Record<string, unknown> | null {
    const results = readPageReport(run)?.data.results as Record<string, unknown>[] | undefined;
    return results?.[0] ?? null;
}

function settledMean(run: Run): number | null {
    const settling = budgetResult(run)?.settling as Array<{ mean: number }> | undefined;
    return settling && settling.length > 0 ? settling[settling.length - 1].mean : null;
}

console.log('\n== Results');
for (const run of runs) {
    const outcome = outcomes.get(run.name);
    const report = readPageReport(run);
    if (!report) {
        console.log(`  ${run.name}: ${outcome}`);
        continue;
    }
    if (run.page === 'budget') {
        const result = budgetResult(run) ?? {};
        const flicker = (result.flicker ?? {}) as Record<string, unknown>;
        const gpu = (result.gpuMs ?? {}) as Record<string, unknown>;
        const mean = settledMean(run);
        const reference = defaultSettledMean(run.scene);
        const bias = mean !== null && reference !== null && reference > 0 ? round(mean / reference - 1) : '?';
        console.log(
            `  ${run.name}: ${outcome}; settled mean ${round(mean)} (bias against decay ${DEFAULT_DECAY}, held ${DEFAULT_HELD_RAYS}: ${bias}), within 10% by frame ${result.framesTo90 ?? 'never'}, flicker detrended ${round(flicker.detrendedPerPixel, 5)} per pixel, ${round(flicker.detrendedBrightWeighted, 5)} bright-weighted, ${round(gpu.total, 3)} ms GPU`,
        );
    } else {
        const results = report.data.results as Array<Record<string, unknown>> | undefined;
        const result = results?.[0] ?? {};
        const still = (curve: unknown): string => {
            const summary = (curve ?? {}) as { stillToGo?: Record<string, number | null>; tooSmallToTime?: boolean };
            const shares = [1, 8, 32, 100, 300].map((frame) => `f${frame} ${round(summary.stillToGo?.[frame])}`).join(' ');
            return summary.tooSmallToTime ? `${shares} (step too small to time)` : shares;
        };
        console.log(`  ${run.name}: ${outcome}; still to go, whole picture ${still(result.whole)}; changed region ${still(result.changedRegion)}`);
    }
}
console.log(`\nReports in ${outDir}.`);
