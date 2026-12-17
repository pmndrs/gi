// Synthetic signals on the real mask. No rendering required.
import { strict as assert } from 'node:assert';
import { score } from './direct-score.mjs';

const report = { regions: [{ patch: 'Left curtain', response: [
    { start: 0, endExclusive: 5, twoBounces: 2, directOnly: 1, raw: 2, filtered: 1 },
] }] };
const capture = (power, explicit = true) => ({
    frames: Array.from({ length: 120 }, (_, frame) => {
        const d = frame < 5 ? power : 100;
        const point = (v) => ({ raw: 5 + 2 * v, filtered: 6 + v, ...(explicit ? { direct: 7 + v } : {}) });
        return {
            frame, points: { '422,269': point(d), '441,269': point(0) },
            stages: explicit ? { 'Sphere direct': { 'Left curtain': { mean: 7 + d } } } : {},
        };
    }),
});
const lit = capture(1), dark = capture(0);
const result = score(report, lit, dark);
assert.equal(result.regions[0].response[0].directGain, 1);
assert.equal(result.regions[0].response[0].filteredGain, 0.5);
const [visible, blocked] = result.points;
assert.equal(visible.surfaceId, blocked.surfaceId);
assert.equal(visible.visibility, 'visible');
assert.equal(visible.direct, 1);
assert.equal(visible.raw, 2);
assert.equal(visible.filtered, 1);
assert.equal(blocked.visibility, 'blocked');
assert.equal(blocked.directErrorOverOpen, 0);
assert.equal(score(report, capture(1, false), capture(0, false)).points[0].direct, null);
assert.throws(() => score(report, lit, capture(0, false)), /differs/);
dark.frames[0].points['441,269'].direct = NaN;
assert.throws(() => score(report, lit, dark), /sample/);
console.log('Explicit sphere score checks passed.');
