// Use from the GI root. Each timed burst gets its own lock, cooldown, browser and clock verdict.
import { execFile, execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { promisify } from 'node:util';
import { NVIDIA_SMI_CLOCK_ARGS, parseClockLine } from '../gpu/clock-note.ts';
import { LOCK_HELD_ENV, startClockSampler, waitForCoolGpu, withBenchLock } from '../reference/bench-lock.ts';
import { arms, compare, query, score, windows } from './cooled-score.mjs';

const execute = promisify(execFile);
const read = file => JSON.parse(readFileSync(file, 'utf8'));
const save = (file, obj) => writeFileSync(file, JSON.stringify(obj, null, 2) + '\n');
const { AUDIT_GPU, AUDIT_OUTPUT, AUDIT_REPEATS = '2', AUDIT_STEPS } = process.env;
const output = AUDIT_OUTPUT ?? join('bench/results/incoming', 'cooled-' + Date.now());
const summary = join(output, 'summary.json');
const args = process.argv.slice(2);
const selected = args.length ? args : ['opening', 'late'];
const variants = AUDIT_STEPS === '1' ? arms : ['lower', 'depth', 'combined', 'response'];
const repeats = Number(AUDIT_REPEATS);
const rows = [];
function record(key, dir) {
    const run = read(join(output, dir, '001.json'));
    const row = score(run, key.arm, key.window, read(join(output, dir, 'telemetry.json')));
    rows.push({ ...key, dir, ...row });
    console.log(key, row.reasons ?? 'quality only', row.fps ?? row.flashes);
}
function report(manifest) {
    const comparisons = [];
    for (const row of rows.filter(r => r.arm !== 'lower' && r.gpu)) {
        const find = arm => rows.find(r => r.pass === row.pass && r.window === row.window && r.arm === arm);
        const base = find('lower');
        const prior = find(arms[arms.indexOf(row.arm)-1]);
        if (base) comparisons.push(compare(base, row));
        if (prior && prior !== base) comparisons.push(compare(prior, row));
    }
    save(summary, { manifest, rows, comparisons });
}
async function capture(key, dir) {
    const folder = join(output, dir);
    mkdirSync(folder);
    await withBenchLock(async ({ ownerPid }) => {
        const readings = [];
        // Read power and clocks in one call. Never apply settings or attribute
        // one card's telemetry to another when multiple NVIDIA GPUs exist.
        let extended = true;
        const readClock = async () => {
            const args = [NVIDIA_SMI_CLOCK_ARGS[0] + ',power.draw,power.limit,name,driver_version', NVIDIA_SMI_CLOCK_ARGS[1]];
            const queryGpu = options => execute('nvidia-smi', options, { timeout: 4000, windowsHide: true }).catch(() => null);
            let result = await queryGpu(extended ? args : NVIDIA_SMI_CLOCK_ARGS);
            if (!result && extended) {
                // Some drivers do not expose the optional power fields.
                extended = false;
                result = await queryGpu(NVIDIA_SMI_CLOCK_ARGS);
            }
            const atMs = Date.now();
            const lines = result?.stdout.trim().split(/\r?\n/);
            if (lines?.length !== 1) return null;
            const fields = lines[0].split(',').map(x => x.trim());
            const line = fields.slice(0, 5).join(',');
            const sample = parseClockLine(line);
            if (!sample) return null;
            readings.push({ ...sample, atMs, watts: Number(fields[5]), limitWatts: Number(fields[6]), name: fields[7], driver: fields[8] });
            return line;
        };
        const read = AUDIT_GPU === 'nvidia' ? readClock : async () => null;
        const start = await waitForCoolGpu({ read, belowC: 63 });
        readings.length = 0;
        const sampler = await startClockSampler({ file: join(folder, 'clock.json'), read, start: start ?? undefined });
        try {
            await execute(process.execPath, ['tools/audit/run.mjs', query(key.arm, key.window)], {
                env: { ...process.env, [LOCK_HELD_ENV]: String(ownerPid), AUDIT_OUTPUT: folder, AUDIT_SHORT_NAMES: '1' },
            }).catch(error => {
                console.error(error.stdout, error.stderr);
                throw error;
            });
        } finally {
            await sampler?.stop();
            save(join(folder, 'telemetry.json'), { start, readings });
        }
    }, { what: 'Sponza cooled ' + dir });
}

if (args[0] === '--score') {
    if (!AUDIT_OUTPUT) throw Error('Set AUDIT_OUTPUT to the existing capture directory');
    const manifest = read(join(output, 'plan.json'));
    for (const key of manifest.runs) record(key, key.dir);
    report(manifest);
} else {
    if (process.platform === 'win32' && AUDIT_GPU !== 'nvidia') throw Error('Set AUDIT_GPU=nvidia for the cooled RTX run');
    if (!Number.isSafeInteger(repeats) || repeats < 1 || new Set(selected).size !== selected.length ||
        selected.some(v => !Object.hasOwn(windows, v))) throw Error('Choose opening, late, earlyFlash or lateFlash once and positive AUDIT_REPEATS');
    const runs = [];
    for (let pass = 1; pass <= repeats; pass++) {
        for (const window of selected) for (const arm of pass % 2 ? variants : variants.toReversed()) {
            runs.push({ pass, window, arm, dir: [pass,window,arm].join('-') });
        }
    }
    const revision = cwd => execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8', cwd }).trim();
    const manifest = { gi: revision('.'), denoiser: revision(process.env.GI_DENOISER_SOURCE ?? '../Denoiser'), runs };
    mkdirSync(dirname(output), { recursive: true });
    mkdirSync(output);
    save(join(output, 'plan.json'), manifest);
    for (const key of runs) {
        await capture(key, key.dir);
        record(key, key.dir);
        report(manifest);
    }
}
console.log('Results written to', summary);
