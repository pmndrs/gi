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
    dark.lab.frames[0].probeRegions = 1;
    assert.throws(() => match(lit, dark));
    delete dark.lab.frames[0].probeRegions;
    dark.lab.frames[0].transforms[0][1] = 2;
    assert.throws(() => match(lit, dark));
});

test('both moves must arm and expire the correct world and probe regions', async () => {
    const { checkWindows } = await import('./paired-response.mjs');
    const frames = Array.from({ length: 240 }, (_, frame) => ({
        frame, indirect: Number(frame % 120 < 32), probeRegions: Number(frame % 120 < 12),
    }));
    const run = () => checkWindows(frames, 120, new URLSearchParams('probeFrames=12&duration=32'));
    run();
    frames[132].probeRegions = 1;
    assert.throws(run, /Probe window at 132/);
    frames[132].probeRegions = 0;
    frames[31].indirect = 0;
    assert.throws(run, /World window at 31/);
});

test('seven-light pairing isolates reflected response and reports background drift separately', async () => {
    const { paired } = await import('./paired-response.mjs');
    const { readFileSync } = await import('node:fs');
    const { camera, projection, frames } = JSON.parse(readFileSync('tools/audit/throw-fixture.json', 'utf8'));
    const pose = frames.find(f => f.frame === 0).transforms;
    const patches = value => Object.fromEntries(['Left curtain', 'Right curtain', 'Floor'].map(name =>
        [name, { mean: value, reversal: 0 }]));
    const fixture = lit => ({
        width: 1920, height: 1080,
        query: 'park&multi&solo&allSeven&secondary&capacity=7&' + (lit ? 'lab=lit' : 'lab=dark&matchMotion'),
        lab: { camera, projection, event: lit ? 'lit' : 'dark', frames: Array.from({ length: 300 }, (_, encoded) => {
            const frame = encoded - 60;
            const transforms = structuredClone(pose);
            if (frame >= 120) transforms[6][1] = -30;
            const direct = frame >= 0 && frame < 120 && lit ? 50 : 0;
            const ambient = frame >= 120 ? 1 : 2;
            const bounce = frame >= 5 && frame < 135 && lit ? 3 : 0;
            return { frame, encoded, transforms, explicit: 7, overflow: 0, changes: { regions: [] }, stages: {
                'Emitter direct': patches(8 + direct),
                'Raw indirect': patches(ambient + bounce),
                'Filtered indirect': patches(ambient + bounce),
            } };
        }) },
    });
    const lit = fixture(true), dark = fixture(false);
    const result = paired(lit, dark).patches.Floor['Filtered indirect'];
    assert.deepEqual(result.own, { rise: 5, decay: 15 });
    assert.equal(result.high, 3);
    assert.ok(Math.abs(result.darkDrift + 0.1) < 1e-6);
    assert.equal(result.indirectDrift, -0.5);
    dark.lab.frames[120].explicit = 6;
    assert.throws(() => paired(lit, dark), /Mismatch/);
    dark.lab.frames[120].explicit = 7;
    lit.lab.frames[180].stages['Emitter direct'] = patches(58);
    assert.throws(() => paired(lit, dark), /Removed direct/);
});
