// Compare image-space histories fed by the same probe irradiance and guides.
// Thresholds are relative to each stage's own plateau and the shared raw midpoint.
import assert from 'node:assert/strict';
import { readFileSync, realpathSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const read = path => JSON.parse(readFileSync(path, 'utf8'));
const mean = samples => {
    assert.ok(samples.length && samples.every(Number.isFinite), 'Invalid or empty series');
    return samples.reduce((s, x) => s + x, 0) / samples.length;
};
const average = stats => mean(stats.map(s => s.mean));
const absolute = stats => mean(stats.map(s => s.reversal * Math.max(s.mean, 1e-8)));
const cross = (series, level, sign) => {
    const at = series.findIndex((_, i) => i + 2 < series.length && series.slice(i, i + 3).every(v => sign * (v - level) >= 0));
    return at === -1 ? null : at;
};

export function response(stats, raw, hold) {
    assert.equal(stats.length, raw.length);
    const quiet = stats.slice(10, 60);
    const out = { quiet: absolute(quiet), active: absolute(stats.slice(60)), activeMean: average(stats.slice(60)) };
    if (!hold) return out;
    assert.ok(Number.isSafeInteger(hold) && hold >= 120 && hold <= 720);
    assert.equal(stats.length, 60 + hold + 120);
    const off = 60 + hold;
    const low = s => average(s.slice(20, 60));
    const high = s => average(s.slice(off - 20, off));
    assert.ok(high(raw) > low(raw) && high(stats) > low(stats), 'No measurable step');
    const levels = { own: (low(stats) + high(stats)) / 2, shared: (low(raw) + high(raw)) / 2 };
    const values = stats.map(s => s.mean);
    const lit = values.slice(60, off), dark = values.slice(off);
    const crossings = Object.fromEntries(Object.entries(levels).map(([name, level]) =>
        [name, { rise: cross(lit, level, 1), decay: cross(dark, level, -1) }]));
    return {
        ...out, ...crossings, low: low(stats), high: high(stats), plateauReversal: absolute(stats.slice(off - 40, off)),
        tail: mean(dark.slice(-20)), remainingAt20: (dark[20] - low(raw)) / (high(raw) - low(raw)),
        trace: values.slice(60).map(v => (v - low(raw)) / (high(raw) - low(raw))),
    };
}

export function score(run) {
    const { query, lab, width, height } = run;
    const p = new URLSearchParams(query);
    const fixture = read('tools/audit/throw-fixture.json');
    assert.deepEqual([width, height, lab.camera, lab.projection], [1920, 1080, fixture.camera, fixture.projection]);
    assert.ok(!p.has('soak') && !p.has('diagnostics') && p.has('secondary') && (p.has('seventh') !== p.has('allSeven')));
    if (p.has('allSeven')) assert.ok(p.has('park') && p.has('multi') && p.get('capacity') === '7');
    const hold = p.has('park') ? Number(p.get('hold') ?? 120) : 0;
    assert.equal(p.has('park'), hold > 0);
    assert.ok(hold ? p.has('solo') && lab.event === 'lit' : p.has('matchMotion') && ['lit', 'dark'].includes(lab.event));
    const { frames } = lab;
    assert.equal(frames.length, 180 + hold);
    for (const [i, f] of frames.entries()) {
        assert.equal(f.frame, i - 60);
        if (hold) assert.equal(f.encoded, frames[0].encoded + i);
        if (p.has('allSeven')) assert.ok(f.explicit === 7 && f.overflow === 0, 'Unmatched explicit sources');
        if (i < 60) continue;
        const pose = fixture.frames.find(v => v.frame === (hold ? 0 : f.frame)).transforms.map(m => m.slice(0, 3));
        if (hold && f.frame >= hold) pose[6][1] = -30;
        assert.deepEqual(f.transforms.map(m => m.slice(0, 3)), pose);
    }
    if (hold && !p.has('allSeven')) {
        for (const name of ['Left curtain', 'Right curtain', 'Floor']) {
            assert.ok(frames[60].stages['Sphere direct'][name].mean > 0);
            assert.ok(frames[60 + hold].stages['Sphere direct'][name].mean < 0.00001);
        }
    }
    const layers = ['Raw indirect', 'Filtered indirect'];
    if (p.has('traceHistory')) layers.push('Short indirect');
    if (p.has('historyTest')) layers.push('Response', 'Soft', 'Strong');
    const patches = {};
    for (const name of ['Left curtain', 'Right curtain', 'Floor']) {
        const series = stage => frames.map(f => f.stages[stage][name]);
        const raw = series('Raw indirect');
        patches[name] = Object.fromEntries(layers.map(stage => [stage, response(series(stage), raw, hold)]));
    }
    return { query, hold, patches };
}

if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
    const files = process.argv.slice(2);
    assert.ok(files.length, 'Supply capture JSON files');
    console.log(JSON.stringify(files.map(file => ({ file, ...score(read(file)) })), null, 2));
}
