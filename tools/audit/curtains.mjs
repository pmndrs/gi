// One serialized batch. Preserve the controls, both orders and an offline comparison.
import { execFileSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.env.AUDIT_OUTPUT ?? join('bench/results/incoming', 'curtains-' + Date.now());
mkdirSync(dir, { recursive: true });
const run = (name, ...args) =>
    execFileSync(process.execPath, ['tools/audit/' + name + '.mjs', ...args], {
        stdio: 'inherit',
        env: { ...process.env, AUDIT_OUTPUT: dir },
    });
const throwCase = (event, method = 'realtime') => 'method=' + method + '&merged&map&h=1080&frames=360&crops&lab=' + event;
const room = 'scene=room&method=realtime&h=1080&frames=15';
const conditions = [
    'lit',
    'lit&local=1',
    'none',
    'dark',
    'switch',
    'lit&noDenoiserReset',
    'lit&compact',
    'lit&radius=1',
    'lit&noJitter',
    'lit&local=1&repeat',
    'lit&repeat',
];
const caseFile = (event) => join(dir, throwCase(event).replace(/[^a-z0-9.-]/gi, '_') + '.json');
console.log('Results', dir);
run(
    'run',
    ...conditions.map((e) => throwCase(e)),
    throwCase('lit', 'direct'),
    throwCase('lit', 'cascades'),
    room,
    room + '&swing',
    room + '&local=1',
    room + '&local=1&swing',
);
run('curtain-summary', dir);
run('offline', caseFile('lit'), caseFile('lit&local=1'), join(dir, 'comparison.html'));
