// Score parked seventh-ball light against the same dark moving geometry.
// Usage from GI root: node tools/audit/paired-response.mjs lit.json dark.json
import assert from 'node:assert/strict';
import { readFileSync, realpathSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { response, score } from './response-score.mjs';

export function match(lit, dark) {
    const canonical = run => {
        const p = new URLSearchParams(run.query);
        for (const key of ['lab', 'matchMotion']) p.delete(key);
        p.sort();
        return [p.toString(), run.width, run.height, run.adapter, run.browser, run.lab.camera, run.lab.projection, run.lab.patches];
    };
    assert.equal(lit.lab.event, 'lit');
    assert.equal(dark.lab.event, 'dark');
    assert.ok(new URLSearchParams(dark.query).has('matchMotion'));
    assert.deepEqual(canonical(lit), canonical(dark));
    const a = lit.lab.frames, b = dark.lab.frames;
    assert.equal(a.length, b.length);
    const registration = f => [f.frame, f.encoded, f.indirect, f.moving, f.recent, f.reset, f.transforms, f.changes.regions.filter(r => r.reason === 'geometry').map(r => [r.bounds, r.moved])];
    a.forEach((f,i) => assert.deepEqual(registration(f), registration(b[i]), 'Mismatch at ' + f.frame));
}

export function paired(lit, dark) {
    const { patches, hold } = score(lit);
    assert.ok(hold);
    match(lit, dark);
    const a = lit.lab.frames, b = dark.lab.frames;
    const results = {};
    for (const [name, layers] of Object.entries(patches)) {
        assert.ok(b.every(f => f.stages['Sphere direct'][name].mean === 0), 'Dark control still has direct light');
        // Patch means can be subtracted. Per-pixel reversal cannot be
        // reconstructed from patch means, so never emit a paired reversal.
        const series = key => a.map((f,i) => ({
            mean: f.stages[key][name].mean - b[i].stages[key][name].mean, reversal: 0,
        }));
        const raw = series('Raw indirect');
        results[name] = {};
        for (const key of Object.keys(layers)) {
            const { own, shared, low, high, tail, trace } = response(series(key), raw, hold);
            const mean = rows => rows.reduce((s, f) => s + f.stages[key][name].mean, 0) / rows.length;
            const darkBefore = mean(b.slice(20, 60)), darkAfter = mean(b.slice(-20));
            results[name][key] = {
                own, shared, low, high, tail, trace, darkBefore, darkAfter,
                darkDrift: darkBefore > 0 ? darkAfter / darkBefore - 1 : null,
                remaining: (tail - low) / (high - low),
            };
        }
    }
    return { query: lit.query, hold, patches: results };
}

if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
    const files = process.argv.slice(2);
    assert.equal(files.length, 2, 'Provide lit and matched dark captures, in that order');
    const [lit, dark] = files.map(file => JSON.parse(readFileSync(file, 'utf8')));
    console.log(JSON.stringify(paired(lit, dark), null, 2));
}
