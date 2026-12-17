// Fast consistency checks. Use the saved data or pass the output of a fresh run.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = (path) => JSON.parse(readFileSync(path, 'utf8'));
const data = read(process.argv[2] ?? 'tools/audit/throw-bounces.json');
const baseline = read('tools/audit/throw-reference.json');
const avg = (xs) => xs.reduce((s, n) => s + n, 0) / xs.length;
const near = (a, b) => assert.ok(Math.abs(a - b) < 4e-8, 'Mismatch ' + a + ' vs ' + b);
assert.equal(data.triangles, baseline.triangles);
assert.equal(data.patches.length, 4);
let maxError = 0, blocked = 0, visible = 0, moving = 0;
for (const p of data.patches) {
    const old = baseline.patches.find((r) => r.patch === p.name);
    assert.equal(p.points.length, old.receivers);
    assert.equal(p.total.length, 120);
    assert.equal(p.direct.length, 120);
    for (const [i, v] of p.direct.entries()) {
        near(v, old.series[i]);
        maxError = Math.max(maxError, Math.abs(v - old.series[i]));
        assert.ok(v >= 0 && p.total[i] >= v);
    }
    for (const point of p.points) {
        assert.ok(p.surfaces.some((s) => s.id === point.id));
        assert.ok(point.indirect >= 0 && point.unoccluded >= point.direct);
        if (point.visibility === 'blocked') {
            assert.equal(point.direct, 0);
            assert.ok(point.unoccluded > 0);
            blocked++;
        }
        if (point.visibility === 'visible') visible++;
    }
    for (const s of p.summary) {
        const series = p.total.slice(s.start, s.end + 1);
        near(s.total, avg(series));
        near(s.total, s.direct + s.oneBounce + s.twoBounces);
        assert.ok(s.indirectSE >= 0 && s.unoccludedDirect >= s.direct);
        if (s.sphereRays > 0) moving++;
    }
    near(avg(p.points.map((q) => q.indirect + q.direct)), p.summary[0].total);
}
assert.ok(blocked && visible && moving);
console.log({ maxError, blocked, visible, windowsWithSphereOcclusion: moving });
