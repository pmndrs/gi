import { readFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

// Gates for a paced 60 Hz replay. Apply to measurements, never to startup or readback time.
export function failures(run) {
    const p = new URLSearchParams(run.query);
    const result = [];
    const atMost = (value, limit, name) => {
        if (!Number.isFinite(value) || value > limit) result.push(name + ' ' + (value ?? 'missing') + ' (limit ' + limit + ')');
    };
    const scene = p.get('scene') ?? 'sponza';
    const q = run.quality?.summary;
    if (run.width !== 1920 || run.height !== 1080) result.push('expected 1920x1080');
    if (p.has('swing')) {
        atMost(Math.abs(q?.delayFrames), 12, 'swing lag in frames');
        if (!(q?.amplitude > 0.1)) result.push('weak moving lamp response');
    } else if (scene === 'room') {
        atMost(q?.rise90, 10, 'rise frames');
        atMost(q?.fall10, 10, 'fall frames');
        atMost(Math.abs(q?.plateau / 1.586 - 1), 0.05, 'relative plateau error');
        atMost(q?.tail30, 0.075, 'residual at frame 30');
    } else {
        if (run.intervals.length < 300) result.push('need at least 300 intervals');
        if (!(run.summary.fps >= 59)) result.push('below 59 fps');
        atMost(run.summary.p95, 18, 'p95 ms');
        atMost(run.summary.late, 0, 'intervals over 20 ms');
        if (!p.has('rail')) {
            atMost(q?.relativeDelta, 0.0035, 'held delta');
            atMost(q?.p99Reversal, 0.01, 'held tile reversal p99');
            atMost(run.moving?.summary?.p99Reversal, 0.015, 'moving tile reversal p99');
        }
    }
    if (p.get('method') === 'cascades') {
        if (!run.probes?.cascades?.length) result.push('missing capacity data');
        for (const [i, c] of (run.probes?.cascades ?? []).entries()) atMost(c.unassigned + c.refusedRequests, 0, 'cascade ' + i + ' missing cells');
    }
    return result;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    const dir = process.argv[2] ?? 'bench/results/incoming/gi-final';
    const expected = new Set(['realtime', 'cascades'].flatMap((m) => ['sponza', 'rail', 'classroom', 'room', 'swing'].map((s) => m + ' ' + s)));
    for (const name of (await readdir(dir)).filter((f) => f.endsWith('.json')).sort()) {
        const run = JSON.parse(await readFile(join(dir, name), 'utf8'));
        const p = new URLSearchParams(run.query);
        if (!['realtime', 'cascades'].includes(p.get('method'))) continue;
        const key = p.get('method') + ' ' + (p.has('swing') ? 'swing' : p.has('rail') ? 'rail' : (p.get('scene') ?? 'sponza'));
        const issues = failures(run);
        expected.delete(key);
        console.log(key, issues.length ? issues.join(', ') : 'pass');
        if (issues.length) process.exitCode = 1;
    }
    if (expected.size) {
        console.error('Missing cases', ...expected);
        process.exitCode = 1;
    }
}
