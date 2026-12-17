// Run from the GI root. Raw and filtered are already totals. Never add Sphere direct twice.
// Point references in throw-bounces.json are means over frames 0 through 4 only.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const read = (file) => JSON.parse(readFileSync(file, 'utf8'));
const refs = read('tools/audit/throw-bounces.json').patches.slice(0, 2);
const cpu = refs[0];
const pixels = ['422,269', '441,269'];
const stage = 'Sphere direct';
function delta(pairs, get) {
    let sum = 0;
    for (const [a, b] of pairs) {
        const lit = get(a), dark = get(b);
        if (!Number.isFinite(lit) || !Number.isFinite(dark)) throw new Error('Expected finite paired luminances');
        sum += lit - dark;
    }
    return sum / pairs.length;
}

export function score(report, lit, dark) {
    const frames = lit.frames.filter((f) => f.frame >= 0);
    const control = dark.frames.filter((f) => f.frame >= 0);
    if (frames.length !== 120 || control.length !== 120 || frames.some((f, i) => f.frame !== i || control[i].frame !== i))
        throw new Error('Expected a frame-aligned throw');
    const explicit = stage in frames[0].stages;
    const pairs = frames.map((f, i) => [f, control[i]]);
    for (const pair of pairs) {
        for (const f of pair) {
            if ((stage in f.stages) !== explicit) throw new Error('Sphere direct stage differs between frames');
            for (const key of pixels) {
                const point = f.points?.[key];
                if (!point || !Number.isFinite(point.raw) || !Number.isFinite(point.filtered) ||
                    (explicit ? !Number.isFinite(point.direct) : point.direct != null))
                    throw new Error('Missing or inconsistent point sample ' + key);
            }
        }
    }
    if (new URLSearchParams(lit.query).has('matchMotion')) {
        const state = f => JSON.stringify([f.moving, f.recent, f.reset, f.changes?.regions.map(r => [r.bounds, r.reason, r.emits, r.moved])]);
        if (pairs.some(([a, b]) => state(a) !== state(b)) || !frames.some(f => f.moving > 0)) {
            throw new Error('Motion control did not reproduce the same emitter regions and resets');
        }
    }
    const regions = report.regions.map(({ patch, candidate, response }) => ({
        patch,
        displayReversals: candidate,
        response: response.map(({ start, endExclusive, twoBounces, directOnly, raw, filtered }) => {
            const direct = explicit ? delta(pairs.slice(start, endExclusive), (f) => f.stages[stage]?.[patch]?.mean) : null;
            return {
                start, endExclusive, twoBounces, raw, filtered, rawGain: raw / twoBounces, filteredGain: filtered / twoBounces,
                directOnly, direct, directGain: explicit && directOnly > 0 ? direct / directOnly : null,
            };
        }),
    }));
    const points = pixels.map((pixel) => {
        const p = cpu.points.find(({ x, y }) => x + ',' + y === pixel);
        const early = (field) => delta(pairs.slice(0, 5), (f) => f.points[pixel][field]);
        const raw = early('raw'), filtered = early('filtered'), direct = explicit ? early('direct') : null;
        const total = p.direct + p.indirect;
        // Normalize by unobstructed irradiance so a blocked sample never divides by zero.
        return {
            pixel, visibility: p.visibility, surfaceId: p.id, unoccluded: p.unoccluded,
            cpuDirect: p.direct, cpuTotal: total, direct, raw, filtered,
            directErrorOverOpen: explicit ? (direct - p.direct) / p.unoccluded : null,
            filteredErrorOverOpen: (filtered - total) / p.unoccluded,
        };
    });
    const categories = [];
    if (Object.keys(frames[0].points).length > pixels.length) {
        for (const visibility of ['visible', 'blocked', 'partial', 'back']) {
            const samples = refs.flatMap((patch) => patch.points.filter((p) => p.visibility === visibility));
            if (!samples.length) continue;
            const mean = (values) => values.reduce((sum, x) => sum + x, 0) / values.length;
            const field = (name, expected) => {
                const values = samples.map(({ x, y }) => delta(pairs.slice(0, 5), (f) => f.points[x + ',' + y][name]));
                return { mean: mean(values), mae: mean(values.map((v, i) => Math.abs(v - expected(samples[i])))) };
            };
            const total = (p) => p.direct + p.indirect;
            categories.push({
                visibility, count: samples.length, cpuDirect: mean(samples.map((p) => p.direct)), cpuTotal: mean(samples.map(total)),
                raw: field('raw', total), filtered: field('filtered', total),
                direct: explicit ? field('direct', (p) => p.direct) : null,
            });
        }
    }
    return { lit: lit.query, dark: dark.query, explicit, regions, categories, pointWindow: { start: 0, endExclusive: 5 }, points };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    const [lit, dark] = process.argv.slice(2);
    if (!dark) throw new Error('Usage: node tools/audit/direct-score.mjs LIT.json DARK.json');
    // Reuse the established pose, settings, stage and exposure checks. The
    // original comparison slot is unused, so supply the lit capture there too.
    const report = JSON.parse(execFileSync(process.execPath, ['tools/audit/response.mjs', lit, lit, dark], { encoding: 'utf8' }));
    const captures = [lit, dark].map((file) => { const r = read(file); return r.lab ?? r; });
    console.log(JSON.stringify(score(report, ...captures), (k, v) => typeof v === 'number' ? +v.toFixed(8) : v, 2));
}
