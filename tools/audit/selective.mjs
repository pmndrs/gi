// GPU timings exclude all texture readback. Run from the GI root.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.env.AUDIT_OUTPUT ?? join('bench/results/incoming', 'selective-' + Date.now());
mkdirSync(dir, { recursive: true });
const run = (name, ...args) => execFileSync(process.execPath, ['tools/audit/' + name + '.mjs', ...args], {
    env: { ...process.env, AUDIT_OUTPUT: dir }, stdio: ['ignore', 'pipe', 'inherit'],
});
const file = query => join(dir, query.replace(/[^a-z0-9.-]/gi, '_') + '.json');
const rail = 'profile&method=realtime&merged&map&h=1080&frames=300&local=1&directional&film&rail&adaptive&guide&rays=80000&multi&shapes&indirectMotion&capacity=12&shadows=115200&orbitLights&fraction=0.125';
const stress = n => rail.replace('capacity=12', 'lights=' + n).replace('&shapes', '').replace('&orbitLights', '');
const fixed = q => q.replace('&rail', '');
const spikes = q => fixed(q) + '&spikes';
const timed = (q, frames) => q.replace('frames=300', 'frames=' + frames);
const options = '&surface&lists&work&period=1';
const room = 'scene=room&multi&fixture&swing&h=1080&frames=15&method=realtime&directSeries&local=1&directional&adaptive&guide&rays=110000&indirectMotion' + options;
const balls = timed(fixed(rail).replace('&shapes', ''), 60);
const hash = '&directSeries&moving&digest';
const one = balls + '&movers=1&work' + hash + '&period=1&surface';
const sparse = fixed(stress(32)) + '&movers=2&work&surface&period=1';
const checks = [
    [one + '&lists', one + '&retrace'],
    [timed(sparse, 60) + '&lists' + hash, timed(sparse, 60) + '&retrace' + hash],
];
const quality = [rail, stress(32)].map(q => [spikes(q), spikes(q) + options]);
const queries = [
    room, quality[0][1], quality[1][1],
    timed(stress(16), 900) + options, timed(stress(32), 900) + options, timed(rail, 1800) + options,
    ...checks[0], balls + '&movers=0' + options, spikes(rail) + options.replace('period=1', 'period=4'),
    timed(stress(32), 900) + options + '&repeat', timed(stress(32), 90) + '&textured' + options,
    quality[0][0], quality[1][0], sparse + '&lists', sparse + '&retrace', ...checks[1],
];
console.log('Results', dir);
if (!process.argv.includes('--score')) console.log(run('run', ...queries).toString());
const read = q => JSON.parse(readFileSync(file(q), 'utf8'));
for (const q of queries) {
    const r = read(q);
    const p = new URLSearchParams(q);
    const c = r.stats.counters['radiance-cache'];
    const expected = Number(p.get('lights') ?? (p.has('fixture') ? 3 : p.has('shapes') ? 8 : 6)) - Number(p.has('textured'));
    assert.equal(r.width, 1920);
    assert.equal(r.height, 1080);
    assert.equal(r.intervals.length, Number(p.get('frames')));
    assert.equal(c['explicit emitters'], expected);
    assert.ok(c['shadow rays at most'] <= Number(p.get('shadows') ?? 96000));
    if (p.has('work')) {
        const w = r.emitterWork;
        assert.equal(w.traced + w.staggered + w.stationary + w.inactive, w.pairs);
        assert.equal(w.pairs, c['shadow rays at most']);
        if (p.has('lists')) assert.ok(w.listFraction > 0 && w.listFraction <= 1);
        if (p.has('retrace')) assert.equal(w.stationary + w.staggered, 0);
    }
}
const report = {
    room: JSON.parse(run('multi-reference', file(room)))[0],
    exact: checks.map(([test, control]) => {
        const a = read(test), b = read(control);
        assert.equal(a.moving.hashes.length, 60);
        assert.ok(a.emitterWork.stationary > 0);
        const matches = a.moving.hashes.filter((h, i) => h === b.moving.hashes[i]).length;
        return { test, control, matches, frames: a.moving.hashes.length, work: a.emitterWork };
    }),
    spikes: quality.flat().map(q => {
        const s = read(q).moving.spikes;
        const summary = ({ mean, all, receiver }) => ({
            mean, peak: all.peakReversal, p99: all.p99Reversal, worst: all.worstTile,
            receiverPeak: receiver.peakReversal, receiverP99: receiver.p99Reversal,
        });
        return { query: q, display: summary(s.display), irradiance: summary(s.irradiance), sentinels: s.sentinels };
    }),
};
mkdirSync(join(dir, 'checks'), { recursive: true });
writeFileSync(join(dir, 'checks/selective.json'), JSON.stringify(report, null, 2) + '\n');
writeFileSync(join(dir, 'checks/silhouettes.json'), run('check-silhouette', '--static', ...quality.flat().map(file)));
run('summary', dir);
console.table(report.exact.map(({ frames, matches, work }) => ({ frames, matches, ...work })));
for (const row of report.exact) assert.equal(row.matches, row.frames, 'Visibility reuse disagrees with forced retracing');
