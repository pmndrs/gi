// Run in the GI root with a dedicated WebGPU browser per query.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.env.AUDIT_OUTPUT ?? join('bench/results/incoming', 'visibility-' + Date.now());
mkdirSync(join(dir, 'checks'), { recursive: true });
function run(name, ...args) {
    return execFileSync(process.execPath, ['tools/audit/' + name + '.mjs', ...args], {
        env: { ...process.env, AUDIT_OUTPUT: dir }, stdio: ['ignore', 'pipe', 'inherit'], encoding: 'utf8',
    });
}
const file = query => join(dir, query.replace(/[^a-z0-9.-]/gi, '_') + '.json');
const base = 'profile&method=realtime&merged&map&h=1080&frames=300&local=1&directional&film&adaptive&guide&rays=80000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.125&surface&lists&work&period=1';
const fixed = n => base.replace('lights=32', n === 8 ? 'shapes&capacity=12&orbitLights' : 'lights=' + n);
const rail = n => fixed(n).replace('frames=300', 'frames=900') + '&rail&stable';
const sparse = fixed(32) + '&movers=2&stable';
const digest = sparse.replace('frames=300', 'frames=60') + '&moving&directSeries&digest';
const lit = 'method=realtime&merged&map&h=1080&frames=360&diagnostics&local=1&directional&adaptive&rays=110000&points&lab=lit&guide&multi&seventh&capacity=1&shadows=57600&indirectMotion&surface&lists&period=1&matchMotion&stable';
const dark = lit.replace('lab=lit', 'lab=dark');
const room = 'scene=room&multi&fixture&swing&h=1080&frames=15&method=realtime&directSeries&local=1&directional&adaptive&guide&rays=110000&indirectMotion&surface&lists&period=1&stable';
const compare = [8, 32].flatMap(n => ['', '&stable'].map(option => fixed(n) + '&spikes' + option));
const rails = [rail(32), rail(8), rail(16), rail(32) + '&repeat'];
const lean = q => q.replace('rays=80000', 'rays=52000').replace('rays=110000', 'rays=52000')
    .replace('0.125', '0.0625').replace('&points', '&fraction=0.0625&points');
const headroom = [
    lean(rail(32)), lean(rail(16)), rail(32).replace('&stable', ''), lean(rail(32)) + '&repeat',
    lean(fixed(32)) + '&spikes&stable', lean(fixed(8)) + '&spikes&stable',
    fixed(32) + '&spikes&stable&noCaster', lean(lit), lean(dark),
];
const sun = process.argv.includes('--sun');
const sunRuns = [
    ...[2, 3].map(radius => lean(fixed(32)) + '&spikes&stable&sunFilter=' + radius),
    lean(rail(32)).replace('frames=900', 'frames=1800') + '&sunFilter=3',
    ...['', '&stable', '&stable&sunFilter=3'].map(opt => lean(fixed(32)).replace('frames=300', 'frames=120') + '&spikes' + opt),
];
const extra = process.argv.includes('--headroom');
const queries = sun ? sunRuns : extra ? headroom : [...rails, sparse, sparse + '&retrace', digest, digest + '&retrace', ...compare, room, lit, dark];
console.log('Results', dir);
if (!process.argv.includes('--score')) console.log(run('run', ...queries));
function read(q) {
    const r = JSON.parse(readFileSync(file(q), 'utf8'));
    const p = new URLSearchParams(q);
    assert.equal(r.width, 1920);
    assert.equal(r.height, 1080);
    assert.equal(r.intervals.length, Number(p.get('frames')));
    const c = r.stats.counters['radiance-cache'];
    // measure() snapshots stats before the seventh ball is launched.
    if (p.has('seventh')) {
        const launch = r.lab.frames.find(f => f.frame === 0);
        const direct = launch.stages['Sphere direct']['Left curtain'].mean;
        assert.equal(direct > 0, p.get('lab') === 'lit');
    }
    assert.equal(c['explicit emitters'], Number(p.get('lights') ?? (p.has('fixture') ? 3 : p.has('shapes') ? 8 : 0)));
    assert.ok(c['shadow rays at most'] <= Number(p.get('shadows') ?? 96000));
    if (p.has('work')) {
        const w = r.emitterWork;
        assert.equal(w.traced + w.stationary + w.inactive, w.pairs);
        assert.equal(w.pairs, c['shadow rays at most']);
        if (p.has('retrace')) assert.equal(w.stationary, 0);
    }
    return r;
}
if (sun) {
    const cases = queries.map(q => {
        const r = read(q);
        const s = r.moving?.spikes;
        return { query: q, summary: r.summary, floor: s?.sentinels?.find(p => p.x === 1072 && p.y === 688),
            display: s?.display.clear, linear: s?.irradiance.clear,
            displayPeak: s?.display.receiver.peakReversal, irradiancePeak: s?.irradiance.receiver.peakReversal };
    });
    writeFileSync(join(dir, 'checks/sun.json'), JSON.stringify(cases, null, 2) + '\n');
    run('summary', dir);
    console.table(cases.map(row => row.summary));
    process.exit(0);
}
if (extra) {
    for (const q of queries) read(q);
    const [test, off] = headroom.slice(-2);
    const score = JSON.parse(run('direct-score', file(test), file(off)));
    const report = {
        throw: score,
        results: headroom.slice(0, -2).map(q => {
            const r = read(q);
            return { query: q, summary: r.summary, quality: r.moving?.spikes };
        }),
    };
    writeFileSync(join(dir, 'checks/headroom.json'), JSON.stringify(report, null, 2) + '\n');
    run('summary', dir);
    console.table(report.results.slice(0, 4).map(row => row.summary));
    process.exit(0);
}
const test = read(digest), control = read(digest + '&retrace');
assert.ok(test.emitterWork.stationary > 0 && test.emitterWork.stochastic > 0);
assert.equal(test.moving.hashes.length, 60);
assert.deepEqual(test.moving.hashes, control.moving.hashes);
const spike = q => {
    const { display, irradiance, sentinels } = read(q).moving.spikes;
    const signal = ({ mean, receiver, clear, all }) => ({
        mean, receiverPeak: receiver.peakReversal, receiverP99: receiver.p99Reversal, allPeak: all.peakReversal, clear,
    });
    return { query: q, display: signal(display), irradiance: signal(irradiance), sentinels };
};
for (const q of [lit, dark, room]) read(q);
const report = {
    sparse: [sparse, sparse + '&retrace'].map(q => read(q).emitterWork),
    matchingDirectFrames: test.moving.hashes.length,
    spikes: compare.map(spike),
    room: JSON.parse(run('multi-reference', file(room)))[0],
    throw: JSON.parse(run('direct-score', file(lit), file(dark))),
};
delete report.room.file;
writeFileSync(join(dir, 'checks/visibility.json'), JSON.stringify(report, null, 2) + '\n');
writeFileSync(join(dir, 'checks/receivers.json'), run('check-silhouette', '--static', ...compare.map(file)));
run('summary', dir);
console.table(rails.map(q => ({ lights: read(q).stats.counters['radiance-cache']['explicit emitters'], ...read(q).summary })));
for (const i of [0, 2]) {
    const [baseline, stable] = report.spikes.slice(i, i + 2);
    for (const key of ['display', 'irradiance']) {
        assert.ok(stable[key].receiverP99 < baseline[key].receiverP99);
        assert.ok(stable[key].receiverPeak < baseline[key].receiverPeak);
        assert.ok(Math.abs(stable[key].mean / baseline[key].mean - 1) < 0.02);
    }
}
assert.ok(report.room.relativeRmse < 0.002);
for (const key of ['blocked', 'back']) {
    assert.equal(report.throw.categories.find(c => c.visibility === key).direct.mae, 0);
}
