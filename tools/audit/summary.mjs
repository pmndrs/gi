// Regenerate a compact table from the per-run JSON without discarding the original traces.
import { readFile, readdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const root = process.argv[2] ?? 'bench/results/incoming/audit';
const rows = [];
for (const file of (await readdir(root)).filter((name) => name.endsWith('.json')).sort()) {
    const run = JSON.parse(await readFile(join(root, file), 'utf8'));
    const p = new URLSearchParams(run.query);
    // Exclude startup smoke checks and the Shadow Tree development-server
    // trials that fell back to a main-thread BVH build.
    if (p.get('frames') === '50' || (p.has('shadow') && !p.has('prod') && !p.has('bay'))) continue;
    const q = run.quality?.summary;
    const { fps, p95, late, giMs, MiB, cpuMs } = run.summary;
    const scene = p.has('shadow') ? 'shadow-tree' : (p.get('scene') ?? 'sponza');
    const filters = Object.entries(run.perPass ?? {}).filter(([k]) => k.includes('/gi1 '));
    const method = p.get('method') ?? (p.get('gi') === '0' ? 'direct' : 'cache');
    rows.push({
        scene,
        method,
        shot: run.mode,
        renderWidth: run.width,
        renderHeight: run.height,
        displayHeight: run.output?.[1],
        frames: run.intervals.length,
        fps,
        p95Ms: p95,
        over20ms: late,
        cpuMs,
        giTimedMs: giMs,
        giSamples: run.gpu.length,
        gi1IncludedMs: filters.length ? filters.reduce((s, [, v]) => s + v, 0) : undefined,
        giMiB: MiB,
        meanIrradiance: q?.mean,
        relativeDelta: q?.relativeDelta,
        relativeRms: q?.relativeRms,
        rise90: q?.rise90,
        fall10: q?.fall10,
        unassigned: run.probes?.cascades.reduce((s, c) => s + c.unassigned, 0),
        query: run.query,
    });
}
const cell = (value) => (typeof value === 'number' ? Number(value.toFixed(6)) : value == null ? '' : '"' + value.replaceAll('"', '""') + '"');
const csv = [Object.keys(rows[0]).join(','), ...rows.map((row) => Object.values(row).map(cell).join(','))].join('\n');
await writeFile(join(root, 'summary.csv'), csv + '\n');
console.log(rows.length + ' runs');
