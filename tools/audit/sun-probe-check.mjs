import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

const required = ['ultra-light/sponza', 'curtains/curtains'].flatMap(name =>
    ['gltf', 'bin'].map(ext => 'examples/audit/local/' + name + '.' + ext));
test('check the changing footprint even when the center stays blocked', { skip: !required.every(path => existsSync(path)) }, () => {
    const dir = mkdtempSync(join(tmpdir(), 'gi-sun-test-'));
    try {
        const file = join(dir, 'replay.json');
        const pixel = { x: 1096, y: 776, frame: 174 };
        const fixture = {
            query: 'lights=32&sunFilter=3&denseSun', width: 1920, height: 1080,
            moving: { spikes: { display: {}, irradiance: {}, sentinels: [pixel] } },
        };
        writeFileSync(file, JSON.stringify(fixture));
        const inspect = coord => JSON.parse(execFileSync(process.execPath,
            ['tools/audit/check-silhouette.mjs', '--static', '--sun=' + coord, file], { encoding: 'utf8', stdio: 'pipe' }));
        const report = inspect('1096,776,174');
        assert(report.points['32/32/1096,776,174'].samples.every(s => s.toSun.emitter.includes('21 Octahedron') && !s.toSun.architecture));
        const samples = report.cases[0].records.sun.movingBlockersOnly;
        assert.deepEqual(samples.map(s => s.frame), [173,174,175]);
        for (const [i, expected] of [0.105, 0.250, 0.136].entries()) assert(Math.abs(samples[i].dense - expected) < 0.005);
        for (const [i, expected] of [0.139, 0.200, 0.162].entries()) assert(Math.abs(samples[i].reference8 - expected) < 0.005);
        assert.throws(() => inspect('1096,776'), /Supply --sun/);
    } finally {
        rmSync(dir, { recursive: true, force: true });
    }
});
