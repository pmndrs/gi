// Matched motion ablations and paired, masked throws. Each query gets a fresh profile.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.env.AUDIT_OUTPUT ?? join('bench/results/incoming', 'receivers-' + Date.now());
mkdirSync(dir, { recursive: true });
const local = '&local=1&directional';
const budget = process.argv.includes('--budget');
const both = '&adaptive&guide' + (budget ? '&rays=110000' : '');
const room = 'scene=room&method=realtime&h=1080&frames=15' + local;
const swing = room + '&swing';
const shot = 'method=realtime&merged&map&h=1080&frames=360&diagnostics' + local;
const lit = shot + '&lab=lit&crops';
const dark = shot + '&lab=dark';
const profile = 'profile&method=realtime&merged&map&h=1080&frames=300' + local;
const rail = profile + '&film&rail';
const swings = [swing, swing + '&guide', swing + '&adaptive', swing + '&adaptive&guide'];
if (budget) swings.push(swing + both);
const file = (query) => join(dir, query.replace(/[^a-z0-9.-]/gi, '_') + '.json');
const run = (name, ...args) => execFileSync(process.execPath, ['tools/audit/' + name + '.mjs', ...args], {
    stdio: 'inherit', env: { ...process.env, AUDIT_OUTPUT: dir },
});
console.log('Results', dir);
if (!process.argv.includes('--score')) {
    run('run', ...swings, room + both, room, lit + both, lit, dark, dark + both,
        rail, rail + both, profile + '&film&quality&settle&moving' + both,
        profile + '&scene=classroom&quality&settle&moving' + both,
        ...(budget ? [] : [rail + both + '&rays=110000', swing + both + '&rays=110000']));
}
run('summary', dir);
run('curtain-summary', dir);
for (const suffix of ['', both]) {
    const report = execFileSync(process.execPath, ['tools/audit/response.mjs',
        file(lit), file(lit + suffix), file(dark + suffix), ...swings.map(file)]);
    writeFileSync(join(dir, suffix ? 'adaptive-response.json' : 'directional-response.json'), report);
}
run('light-response', dir);
if (!existsSync(join(dir, 'receivers.html'))) run('offline', file(lit), file(lit + both), join(dir, 'receivers.html'));
