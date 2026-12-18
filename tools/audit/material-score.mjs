// Score only matched, static CPU receiver centers against an isolated hold.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
const read = path => JSON.parse(readFileSync(path, 'utf8'));
const cpu = read(process.argv[2]);
const { lab, width, height, query } = read(process.argv[3]);
const fixture = read('tools/audit/throw-fixture.json');
const p = new URLSearchParams(query);
assert.ok(cpu.park && cpu.source === 'tools/audit/throw-fixture.json' && p.has('secondary') && p.has('soak') && p.has('park') && p.has('solo') && !p.has('background'));
assert.deepEqual([width, height, lab.camera, lab.projection], [1920, 1080, fixture.camera, fixture.projection]);
const pose = fixture.frames.find(f => f.frame === 0).transforms.map(t => t.slice(0, 3));
assert.equal(lab.frames.length, 300);
for (let i = 60; i < lab.frames.length; i++) {
    const f = lab.frames[i];
    assert.equal(f.frame, i - 60);
    assert.equal(f.encoded - lab.frames[60].encoded, i - 60 + 4 * Math.max(0, i - 180));
    assert.deepEqual(f.transforms.map(t => t.slice(0, 3)), pose);
}
const ends = [120, 160, 200, 240];
const reference = { paths: cpu.pathsPerPoint, cpuDecals: !!cpu.decals, gpuDecals: !p.has('matchDecals') };
reference.matchedDecals = reference.cpuDecals === reference.gpuDecals;
const transport = lab.transport;
const stages = ['atSeed', 'fresh', 'delivered', 'rounded', 'center', 'blended', 'filtered', 'updatedSH', 'sh', 'raw'];
const metrics = ['support', 'backup', 'alignment', 'offset', 'unavailable'];
const checks = { maxRawError: 0, maxSHError: 0 };
if (transport) {
    assert.ok(reference.matchedDecals, 'Transport needs the matching CPU decal policy');
    assert.deepEqual(Object.keys(transport), ['0', '120', '240']);
    for (const [end, values] of Object.entries(transport)) {
        const raw = lab.patches.flatMap(patch => lab.rawGrid[patch.name][end]);
        for (const key of [...stages, ...metrics, 'raw20']) {
            assert.equal(values[key].length, raw.length);
            assert.ok(values[key].every(Number.isFinite));
        }
        raw.forEach((value, i) => {
            const error = Math.abs(values.raw20[i] - value);
            const shError = Math.abs(values.sh[i] - values.raw[i]);
            assert.ok(error <= 1e-8 + 1e-6 * value, 'Mismatched raw readback');
            assert.ok(shError <= 6e-8 + 0.001 * values.sh[i], 'SH replay disagrees with rgba16float output');
            checks.maxRawError = Math.max(checks.maxRawError, error);
            checks.maxSHError = Math.max(checks.maxSHError, shError);
        });
    }
}
function accumulate(row, point, index) {
    row.transport ??= [120, 240].map(end => ({ end, updatedCPU: 0,
        ...Object.fromEntries([...stages, ...metrics].map(k => [k, 0])) }));
    for (const totals of row.transport) {
        const lit = transport[totals.end];
        totals.updatedCPU += point.indirect * lit.support[index];
        for (const k of metrics) totals[k] += lit[k][index];
        for (const k of stages) totals[k] += lit[k][index] - transport[0][k][index];
    }
}
function summarize(row) {
    for (const totals of row.transport) {
        for (const k of metrics) totals[k] /= row.count;
        // Current rays only exist for freshly spawned taps. Normalize all
        // intermediate estimates by the same weighted receiver reference.
        for (const k of stages) {
            const cpu = k === 'raw' || k === 'sh' ? row.cpu : totals.updatedCPU;
            totals[k] = cpu > 0 ? totals[k] / cpu : null;
        }
    }
}
const result = [];
for (const patch of cpu.patches) {
    const box = lab.patches.find(q => q.name === patch.name);
    assert.deepEqual(box, fixture.patches.find(q => q.name === patch.name));
    const grid = lab.grid[patch.name];
    const raw = lab.rawGrid?.[patch.name];
    const samples = new Map();
    for (let j = 0; j < 32; j++) for (let i = 0; i < 48; i++) {
        const x = Math.round(box.x * width) + Math.floor((i + 0.5) * Math.round(box.w * width) / 48);
        const y = Math.round(box.y * height) + Math.floor((j + 0.5) * Math.round(box.h * height) / 32);
        samples.set(x + ',' + y, 48 * j + i);
    }
    const groups = new Map();
    for (const point of patch.points) {
        const index = samples.get(point.x + ',' + point.y);
        assert.ok(index !== undefined);
        samples.delete(point.x + ',' + point.y);
        const name = patch.surfaces.find(s => s.id === point.id).material;
        const material = name.startsWith('curtain_') ? 'fabric' : name;
        const row = groups.get(material) ?? { receiver: patch.name, material, count: 0, cpu: 0, gpu: ends.map(() => 0), raw: raw ? ends.map(() => 0) : undefined };
        if (transport) accumulate(row, point, lab.patches.indexOf(box) * 48 * 32 + index);
        row.count++;
        row.cpu += point.indirect;
        ends.forEach((end, n) => {
            const value = grid[end][index] - grid[0][index];
            assert.ok(Number.isFinite(value));
            row.gpu[n] += value;
            if (raw) {
                const beforeDenoising = raw[end][index] - raw[0][index];
                assert.ok(Number.isFinite(beforeDenoising));
                row.raw[n] += beforeDenoising;
            }
        });
        groups.set(material, row);
    }
    for (const row of groups.values()) {
        if (transport) summarize(row);
        result.push({ ...row, rawFractionCPU: row.raw?.map(v => row.cpu > 0 ? v / row.cpu : null),
            fractionCPU: row.gpu.map(v => row.cpu > 0 ? v / row.cpu : null),
            share: row.cpu / patch.points.reduce((a, b) => a + b.indirect, 0) });
    }
}
console.log(JSON.stringify({ query, reference, checks: transport ? checks : undefined, offsets: ends.map(end => lab.frames[end + 59].encoded - lab.frames[60].encoded), result }, null, 2));
