// Score the full seven-light daylight replay separately from the parked test.
// node tools/audit/launch-score.mjs baseline.json candidate.json ...
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const read = file => JSON.parse(readFileSync(file, 'utf8'));
const fixture = read(new URL('./throw-fixture.json', import.meta.url));
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;

export function launchWindow(samples) {
    assert.equal(samples.length, 180);
    assert.ok(samples.every(s => Number.isFinite(s.mean) && Number.isFinite(s.reversal)));
    const rows = samples.slice(60);
    const window = list => ({
        brightness: mean(list.map(s => s.mean)),
        reversal: mean(list.map(s => s.reversal)),
        absolute: mean(list.map(s => s.reversal * Math.max(s.mean, 1e-8))),
    });
    // Distinguish launch, where a real on/off step is expected, from motion.
    const later = rows.slice(2);
    const worst = list => {
        const scores = list.map(s => s.reversal);
        const values = scores.slice(9).map((_, i) => mean(scores.slice(i, i + 10)));
        const peak = Math.max(...values);
        return { firstFrame: rows.length - list.length + values.indexOf(peak), reversal: peak };
    };
    return {
        quiet: window(samples.slice(10, 60)),
        launch: samples.slice(59, 64).map(({ mean, reversal }, i) => ({ frame: i - 1, mean, reversal })),
        active: window(rows), later: window(later), impact: window(rows.slice(53, 63)),
        worst10: worst(rows), laterWorst10: worst(later),
    };
}

export function launchReport(input) {
    const r = input.lab ?? input;
    const p = new URLSearchParams(r.query);
    assert.ok(p.has('multi') && p.get('capacity') === '7' && !['seventh', 'solo', 'park', 'component'].some(k => p.has(k)));
    assert.ok(['dark', 'lit'].includes(r.event));
    assert.deepEqual([r.width, r.height], [1920, 1080]);
    for (const k of ['camera', 'projection', 'patches']) assert.deepEqual(r[k], fixture[k]);
    assert.equal(r.frames.length, 180);
    for (const [i, f] of r.frames.entries()) {
        assert.equal(f.frame, i - 60);
        const expected = i < 60 ? fixture.frames[0].transforms.slice(0, 6) : fixture.frames[i - 60].transforms;
        assert.deepEqual(f.transforms.map(m => m.slice(0, 3)), expected, 'Changed geometry at ' + f.frame);
    }
    const patches = {};
    for (const patch of ['Left curtain', 'Right curtain', 'Floor']) {
        patches[patch] = {};
        for (const stage of ['Emitter direct', 'Filtered indirect', 'Display'])
            patches[patch][stage] = launchWindow(r.frames.map(f => f.stages[stage][patch]));
    }
    return { query: r.query, event: r.event, patches };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    const paths = process.argv.slice(2);
    assert.ok(paths.length, 'Supply a daylight throw recording');
    console.log(JSON.stringify(paths.map(file => ({ file, ...launchReport(read(file)) })), null, 2));
}
