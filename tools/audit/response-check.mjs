import assert from 'node:assert/strict';
import test from 'node:test';
import { response } from './response-score.mjs';

const step = (hold, level, delay) => Array.from({ length: 180 + hold }, (_, i) => ({
    mean: i >= 60 + delay && i < 60 + hold + delay ? level : 1, reversal: 0.001,
}));
test('half-response requires three consecutive frames and measures from the actual removal', () => {
    for (const hold of [120, 360, 720]) {
        const raw = step(hold, 3, 1);
        const signal = step(hold, 2.5, 9);
        signal[60].mean = signal[61].mean = 2.5;
        signal[60 + hold].mean = 1;
        signal[65].mean = signal[66].mean = signal[67].mean = 1.8;
        const result = response(signal, raw, hold);
        assert.deepEqual(result.shared, { rise: 9, decay: 9 });
        assert.deepEqual(result.own, { rise: 5, decay: 9 });
        assert.equal(result.remainingAt20, 0);
        assert.equal(result.trace[hold], 0);
    }
});
test('dim histories can miss the common level and a flat input is invalid', () => {
    const raw = step(120, 3, 0);
    assert.equal(response(step(120, 1.5, 0), raw, 120).shared.rise, null);
    assert.throws(() => response(step(120, 1, 0), raw, 120));
    assert.throws(() => response(raw.slice(1), raw, 120));
    assert.throws(() => response(raw, raw, 360));
});

test('paired captures reject different gate, pose, or reset history', async () => {
    const { match } = await import('./paired-response.mjs');
    const lit = { query: 'lab=lit&fast=3', lab: { event: 'lit', frames: [{ frame: 0, encoded: 487, transforms: [[0, 0, 1]], indirect: 2, changes: { regions: [] } }] } };
    const dark = structuredClone(lit);
    dark.lab.event = 'dark';
    dark.query = 'fast=3&matchMotion&lab=dark';
    match(lit, dark);
    dark.query += '&fast=1.5';
    assert.throws(() => match(lit, dark));
    dark.query = 'fast=3&matchMotion&lab=dark';
    dark.lab.frames[0].indirect = 0;
    assert.throws(() => match(lit, dark));
    dark.lab.frames[0].indirect = 2;
    dark.lab.frames[0].transforms[0][1] = 2;
    assert.throws(() => match(lit, dark));
});
