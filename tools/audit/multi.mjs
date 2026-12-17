// Timings and readbacks use separate sessions. Re-score by setting AUDIT_OUTPUT and passing --score.
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.env.AUDIT_OUTPUT ?? join('bench/results/incoming', 'multi-' + Date.now());
mkdirSync(dir, { recursive: true });
const invoke = (name, ...args) => execFileSync(process.execPath, ['tools/audit/' + name + '.mjs', ...args], {
    env: { ...process.env, AUDIT_OUTPUT: dir }, stdio: ['ignore', 'pipe', 'inherit'],
});
const file = (query) => join(dir, query.replace(/[^a-z0-9.-]/gi, '_') + '.json');
const mixed = 'profile&method=realtime&merged&map&h=1080&frames=300&local=1&directional&film&rail&adaptive&guide&rays=95000&multi&shapes&indirectMotion&capacity=12&shadows=115200&orbitLights';
const longer = mixed.replace('95000', '80000').replace('frames=300', 'frames=900');
const fixed = mixed.replace('&rail', '') + '&quality&moving';
const hit = q => q.replace('&multi', '');
const overflow = mixed.replace('95000', '80000').replace('capacity=12', 'capacity=6');
const room = 'scene=room&multi&fixture&swing&h=1080&frames=15&method=realtime&directSeries&local=1&directional&adaptive&guide&rays=110000&indirectMotion';
const sources = [room, ...['sphere', 'rectangle', 'mesh'].map(key => room + '&only=' + key)];
const lit = 'method=realtime&merged&map&h=1080&frames=360&diagnostics&local=1&directional&adaptive&rays=110000&points&lab=lit&guide&multi&seventh&capacity=1&shadows=57600&indirectMotion';
const dark = lit.replace('lab=lit', 'lab=dark');
const half = longer + '&fraction=0.125';
const single = half + '&bounce=1';
const lean = half.replace('80000', '65000').replace('115200', '80000');
const receiverRun = q => q.replace('&rail', '').replace('frames=900', 'frames=300') + '&quality&moving';
const queries = [
    mixed, hit(mixed), mixed.replace('95000', '80000'), mixed + '&refine', fixed, ...sources, lit, dark, mixed + '&repeat',
    longer, hit(longer), hit(fixed), overflow, longer + '&repeat',
    half, single, lean, receiverRun(single), single + '&repeat',
    receiverRun(half), hit(receiverRun(half)),
    receiverRun(lean), lean + '&repeat', half + '&repeat', half.replace('frames=900', 'frames=1800'),
];
console.log('Results', dir);
if (!process.argv.includes('--score')) console.log(invoke('run', ...queries).toString());
for (const q of queries) {
    const run = JSON.parse(readFileSync(file(q), 'utf8'));
    const p = new URLSearchParams(q);
    if (run.width !== 1920 || run.height !== 1080 || run.intervals.length !== Number(p.get('frames'))) throw new Error('Unexpected capture ' + q);
    if (!p.has('profile') || !p.has('multi')) continue;
    const c = run.stats.counters['radiance-cache'];
    if (c['explicit emitters'] !== (q === overflow ? 6 : 8) || c['hit-only overflow'] !== (q === overflow ? 2 : 0) ||
        c['emitter triangles'] !== 532 || c['emitter candidates'] !== 148 || !(c['shadow rays at most'] > 0 && c['shadow rays at most'] <= Number(p.get('shadows'))) ||
        !run.perPass['radiance-cache/TraceEmitters'] || !run.perPass['radiance-cache/ResolveEmitters']) {
        throw new Error('Unexpected emitter budget or missing timers ' + q);
    }
}
const fixture = JSON.parse(invoke('multi-reference', ...sources.map(file)));
const curtain = JSON.parse(invoke('direct-score', file(lit), file(dark)));
if (!curtain.explicit) throw new Error('Missing direct lighting channel');
writeFileSync(join(dir, 'multi-score.json'), JSON.stringify({ fixture, curtain }, null, 2) + '\n');
invoke('summary', dir);
console.table(fixture.map(({ only, relativeRmse, meanBias }) => ({ only, relativeRmse, meanBias })));
