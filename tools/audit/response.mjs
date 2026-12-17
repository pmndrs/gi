// Isolate the light from an object by subtracting a dark replay of the same motion.
// The difference also includes any temporal response to different invalidation events.
import { readFileSync } from 'node:fs';
import { compare } from './swing-reference.mjs';

const read = (file) => JSON.parse(readFileSync(file, 'utf8'));
const room = read(new URL('./swing-reference.json', import.meta.url));
const direct = read(new URL('./throw-reference.json', import.meta.url));
const bounces = read(new URL('./throw-bounces.json', import.meta.url));
const fixture = read(new URL('./throw-fixture.json', import.meta.url));
const [originalFile, litFile, darkFile, ...runs] = process.argv.slice(2);
if (!darkFile) throw new Error('Pass original, candidate and dark Sponza recordings, then any 1080p room swings.');
const captures = [originalFile, litFile, darkFile].map((file) => {
    const data = read(file);
    return data.lab ?? data;
});
const [original, lit, dark] = captures;
const poses = (r) => JSON.stringify([r.camera, r.projection, r.patches.slice(0, fixture.patches.length), r.frames.filter((f) => f.frame >= 0).map((f) => [f.frame, f.transforms.map((m) => m.slice(0, 3))])]);
const identity = poses(fixture);
for (const r of captures) {
    if (r.width !== fixture.width || r.height !== fixture.height || r.frames.length !== 180 || r.frames.some((f, i) => f.frame !== i - 60) || poses(r) !== identity ||
        r.event !== (r === dark ? 'dark' : 'lit')) {
        throw new Error('Expected the recorded Sponza camera, patches, frames and seven sphere trajectories at matching resolutions.');
    }
}
const lighting = (r) => {
    const params = new URLSearchParams(r.query);
    for (const key of ['lab', 'repeat', 'crops']) params.delete(key);
    params.sort();
    return params.toString();
};
if (lighting(lit) !== lighting(dark)) throw new Error('Settings differ between lit and dark captures.');
const average = (a) => {
    if (!a.length || !a.every(Number.isFinite)) throw new Error('Missing stage data');
    return a.reduce((s, x) => s + x, 0) / a.length;
};
const regions = direct.patches.map(({ patch, series }) => {
    const total = bounces.patches.find((p) => p.name === patch).total;
    const score = (r) => {
        const values = r.frames.map((f) => f.stages.Display[patch].reversal);
        const window = (from, to) => average(values.slice(from + 60, to + 60));
        return { quiet: window(-50, 0), spawn: window(0, 5), collision: window(26, 55), post: window(0, 120) };
    };
    const response = [[0, 5], [5, 11], [11, 21], [26, 55], [95, 120]].map(([start, end]) => {
        const delta = (stage) => average(lit.frames.slice(60 + start, 60 + end).map((f, i) =>
            f.stages[stage][patch].mean - dark.frames[60 + start + i].stages[stage][patch].mean));
        const diagnostics = lit.frames.slice(60 + start, 60 + end).map((f) => f.diagnostics?.[patch]);
        const retained = diagnostics.every((d) => d?.history) ? average(diagnostics.map((d) => d.history.mean)) : undefined;
        return { start, endExclusive: end, retained, twoBounces: average(total.slice(start, end)), directOnly: average(series.slice(start, end)), raw: delta('Raw GI'), filtered: delta('Filtered GI') };
    });
    const trace = lit.frames.slice(60).map((f, i) => {
        const difference = (stage) => f.stages[stage][patch].mean - dark.frames[60 + i].stages[stage][patch].mean;
        return { raw: difference('Raw GI'), filtered: difference('Filtered GI') };
    });
    return { patch, original: score(original), candidate: score(lit), response, trace };
});
const masks = lit.frames[0].diagnostics ? lit.patches.map(({ name }) => {
    const frames = lit.frames.slice(60).map((f) => f.diagnostics[name]);
    const valid = frames.filter((d) => d.fraction > 0);
    return {
        name, maxCoverage: Math.max(...frames.map((d) => d.coverage)), minRetained: Math.min(...frames.map((d) => d.fraction)),
        validFrames: valid.length, receiverReversal: valid.length ? average(valid.map((d) => d.receivers.Display.reversal)) : null,
    };
}) : undefined;
const sources = captures.map((r) => ({ query: r.query, globalFrames: r.frames.slice(60).filter((f) => f.reset === 'global').length }));
const swings = runs.map((path) => compare(read(path), room));
console.log(JSON.stringify({ sources, regions, masks, swings }, (k, v) => typeof v === 'number' ? +v.toFixed(8) : v, 2));
