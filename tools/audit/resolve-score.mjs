// Use per-source-frame timings. Ordinary per-pass means count the inactive
// order as zero and cannot score interleaved experiments.
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';

const mean = values => values.reduce((a, b) => a + b, 0) / values.length;
function summarize(rows) {
    assert.ok(rows.length, 'Missing dispatch order');
    const ratios = rows.map(r => r.candidate / r.control).sort((a, b) => a - b);
    const quantile = f => ratios[Math.ceil(f * rows.length) - 1];
    const baseline = mean(rows.map(r => r.control));
    const candidate = mean(rows.map(r => r.candidate));
    return {
        samples: rows.length, baseline, candidate, meanSavingMs: baseline - candidate,
        medianRatio: quantile(0.5), p10Ratio: quantile(0.1), p90Ratio: quantile(0.9),
        wins: ratios.filter(r => r < 1).length,
    };
}
function score(file) {
    const { query, width, height, moving, pacing } = JSON.parse(readFileSync(file, 'utf8'));
    const params = new URLSearchParams(query);
    const control = params.get('depthTiles') === 'control';
    assert.ok(control || params.get('depthTiles') === 'compare');
    assert.ok(pacing && pacing.frames.length && !pacing.frames.some(f => f.hidden), 'Need a visible paired run');
    const frames = new Set(pacing.frames.map(f => f.frame));
    assert.equal(frames.size, pacing.frames.length);
    const rows = [];
    let invalid = 0;
    for (const { frame, ms } of pacing.passes) {
        assert.ok(frames.delete(frame), 'Repeated or unmatched frame');
        const first = ms['radiance-cache/ResolveDepthFirst'];
        const last = ms['radiance-cache/ResolveDepthLast'];
        assert.notEqual(first === undefined, last === undefined, 'Expected exactly one candidate');
        const resolve = ms['radiance-cache/ResolveEmitters'];
        const list = !control && params.has('lists') ? ms['radiance-cache/BuildLightLists'] : 0;
        const candidate = first ?? last;
        assert.ok([resolve, candidate, list].every(Number.isFinite), 'Missing timestamp');
        if (resolve <= 0 || candidate <= 0 || list < 0) { invalid++; continue; }
        rows.push({ first: first !== undefined, control: resolve + list, candidate });
    }
    const check = moving?.check;
    if (params.has('moving') || params.has('spikes')) {
        assert.equal(check?.pixels, width * height * 60, 'Missing paired readback');
        assert.equal(check.different, 0, 'Output mismatch at ' + JSON.stringify(check.first));
    }
    return {
        file, query, width, height, control, check, missing: frames.size, invalid,
        first: summarize(rows.filter(r => r.first)),
        last: summarize(rows.filter(r => !r.first)),
        combined: summarize(rows),
    };
}
const files = process.argv.slice(2).flatMap(path => statSync(path).isDirectory()
    ? readdirSync(path).filter(f => f.endsWith('.json')).sort().map(f => join(path, f))
    : [path]);
assert.ok(files.length, 'Pass paired captures or a directory');
console.log(JSON.stringify(files.map(score), null, 2));
