import assert from 'node:assert/strict';
import { compare, harmonic, receiverGrid, reference, sphereIrradiance } from './swing-reference.mjs';

const grid = receiverGrid();
assert.equal(grid.length, 8640);
for (const point of grid) {
    const distance2 = point.x ** 2 + (point.y - 1.5) ** 2 + 16;
    const projection = (point.x * 0.7 + 12) / Math.sqrt(distance2);
    assert.ok(0.7 ** 2 + 9 - projection ** 2 > 0.36 ** 2, 'Near lamp occludes sampled wall');
}
assert.equal(sphereIrradiance(4, 2), Math.PI * 10 * 0.36 ** 2 / 4);
const sine = harmonic(Array.from({ length: 160 }, (_, i) => 2 + 3 * Math.cos(2 * Math.PI * (i - 9) / 80)));
assert.ok(Math.abs(sine.amplitude - 3) < 1e-12 && Math.abs(sine.delayFrames - 9) < 1e-12);
const ref = reference(2);
assert.ok(Math.abs(ref.step.mean - 1.582) < 0.02);
assert.ok(Math.abs(ref.swing.amplitude - 0.892) < 0.015);
assert.ok(Math.abs(ref.swing.delayFrames) < 1e-10);
assert.ok(ref.swing.uniquePositions.every((v) => v.mean >= v.direct));
const run = { query: 'scene=room&swing', width: 1920, height: 1080, quality: { series: Array(3).fill(ref.swing.series).flat() } };
assert.equal(compare(run, ref).relativeRmse, 0);
assert.throws(() => compare({ ...run, height: 720 }, ref));
console.log('Moving-room reference checks passed.');
