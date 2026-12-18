import test from 'node:test';
import assert from 'node:assert/strict';
import { launchWindow } from './launch-score.mjs';

test('distinguishes the launch reversal from the worst ten later frames', () => {
    const frames = Array.from({ length: 180 }, (_, i) => ({ mean: 0.25, reversal: i === 61 ? 0.5 : i >= 113 && i <= 122 ? 0.01 : 0 }));
    const s = launchWindow(frames);
    assert.equal(s.launch[2].frame, 1);
    assert.equal(s.launch[2].reversal, 0.5);
    assert.equal(s.laterWorst10.firstFrame, 53);
    assert.equal(s.worst10.reversal, 0.05);
    assert.ok(Math.abs(s.impact.absolute - 0.0025) < 1e-9);
    assert.equal(s.quiet.absolute, 0);
    assert.throws(() => launchWindow(frames.slice(1)));
    frames[63].mean = NaN;
    assert.throws(() => launchWindow(frames));
});
