import { execFileSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';

// One fresh output folder and one GPU lock for the complete sequence.
const dir = process.env.AUDIT_OUTPUT ?? join('bench/results/incoming', 'replay-' + Date.now());
mkdirSync(dir, { recursive: true });
const queries = [
    'scene=room&method=realtime&h=1080&frames=15&swing',
    'scene=room&method=cascades&h=1080&frames=15&swing',
    'method=cascades&merged&map&scene=classroom&h=1080&quality&settle&moving&frames=300',
    'profile&method=realtime&merged&map&h=1080&film&quality&settle&moving&frames=300',
    'profile&method=realtime&merged&map&scene=classroom&h=1080&quality&settle&moving&frames=300',
    'profile&method=realtime&merged&map&h=1080&film&rail&frames=300',
    'method=cascades&merged&map&h=1080&film&quality&settle&moving&frames=300',
    'method=cascades&merged&map&h=1080&film&rail&frames=300',
    'scene=room&method=realtime&h=1080&frames=15',
    'scene=room&method=cascades&h=1080&frames=15',
];
if (process.argv.includes('--directional')) {
    for (const [i, query] of queries.entries()) {
        if (query.includes('method=realtime')) queries[i] += '&local=1&directional';
    }
}
if (process.argv.includes('--baseline'))
    queries.push(
        ...[
            'profile&method=cache&merged&map&h=1080&film&quality&settle&moving&frames=300',
            'profile&method=cache&merged&map&scene=classroom&h=1080&quality&settle&moving&frames=300',
            'scene=room&method=cache&h=1080&frames=15',
            'method=split&merged&map&h=1080&film&frames=60&warm=30',
            'profile&method=cache&h=1080&frames=120',
            'scene=room&method=cache&h=1080&frames=15&swing',
        ],
    );
const run = (name, ...args) =>
    execFileSync(process.execPath, [`tools/audit/${name}.mjs`, ...args], { env: { ...process.env, AUDIT_OUTPUT: dir }, stdio: 'inherit' });
console.log('GI results', dir);
run('run', ...queries);
run('summary', dir);
run('regression', dir);
