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
    const registration = f => [f.frame, f.encoded, f.explicit, f.overflow, f.indirect, f.probeRegions, f.moving, f.recent, f.reset, f.transforms, f.changes.regions.filter(r => r.reason === 'geometry').map(r => [r.bounds, r.moved])];
    a.forEach((f,i) => assert.deepEqual(registration(f), registration(b[i]), 'Mismatch at ' + f.frame));
}

// Only the parked capture has isolated, known motion at frames 0 and hold.
export function checkWindows(frames, hold, params) {
    if (params.has('probeFrames')) {
        const world = Number(params.get('duration') ?? 32);
        const probe = Number(params.get('probeFrames'));
        for (const f of frames) {
            const age = f.frame < hold ? f.frame : f.frame - hold;
            if (age < 0) continue;
            assert.equal(f.indirect > 0, age < world, 'World window at ' + f.frame);
            assert.equal(f.probeRegions > 0, age < probe, 'Probe window at ' + f.frame);
        }
    }
}

export function paired(lit, dark) {
    const { patches, hold } = score(lit);
    assert.ok(hold);
    match(lit, dark);
    checkWindows(lit.lab.frames, hold, new URLSearchParams(lit.query));
    const a = lit.lab.frames, b = dark.lab.frames;
    const results = {};
    for (const [name, layers] of Object.entries(patches)) {
        const all = new URLSearchParams(lit.query).has('allSeven');
        const explicit = f => all ? f.stages['Emitter direct'][name].mean : 0;
        if (all) {
            assert.ok(explicit(a[60]) > explicit(b[60]), 'Missing direct light from seventh emitter');
            assert.ok(Math.abs(explicit(a[60 + hold]) - explicit(b[60 + hold])) < 1e-5, 'Removed direct light still present');
        } else {
            assert.ok(b.every(f => f.stages['Sphere direct'][name].mean === 0), 'Dark control still has direct light');
        }
        // Patch means can be subtracted. Per-pixel reversal cannot be
        // reconstructed from patch means, so never emit a paired reversal.
        const series = key => a.map((f,i) => ({
            mean: f.stages[key][name].mean - b[i].stages[key][name].mean, reversal: 0,
        }));
        const raw = series('Raw indirect');
        results[name] = {};
        for (const key of Object.keys(layers)) {
            const { own, shared, low, high, tail, trace } = response(series(key), raw, hold);
            // Include the same six starter lights in the dark drift metric,
            // whether their first segment runs in the probes or explicitly.
            // Paired response above always excludes the direct seventh light.
            const mean = rows => rows.reduce((s, f) => s + f.stages[key][name].mean + explicit(f), 0) / rows.length;
            const darkBefore = mean(b.slice(20, 60)), darkAfter = mean(b.slice(-20));
            const directBefore = b.slice(20, 60).reduce((s,f) => s + explicit(f), 0) / 40;
            const directAfter = b.slice(-20).reduce((s,f) => s + explicit(f), 0) / 20;
            // Include transient losses during the response, even if the
            // background recovers before the last twenty frames.
            const darkWindow = start => {
                if (darkBefore <= 0) return null;
                const windows = Array.from({ length: 45 }, (_, i) => mean(b.slice(start + i, start + i + 16)));
                return Math.min(...windows) / darkBefore - 1;
            };
            results[name][key] = {
                darkArrivalMin16: darkWindow(60), darkRemovalMin16: darkWindow(60 + hold),
                own, shared, low, high, tail, trace, darkBefore, darkAfter,
                ...(all ? { directBefore, directAfter, indirectDrift: darkBefore > directBefore
                    ? (darkAfter - directAfter) / (darkBefore - directBefore) - 1 : null } : {}),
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
