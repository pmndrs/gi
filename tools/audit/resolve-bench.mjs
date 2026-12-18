// Same-input A/A followed by A/B, then lower emitter counts. All quality
// readbacks are performed after the timed segment, in a moving view.
import { execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.env.AUDIT_OUTPUT ?? join('bench/results/incoming', 'resolve-' + Date.now());
const raw = join(dir, 'raw');
mkdirSync(dir, { recursive: true });
mkdirSync(raw);
const query = 'profile&method=realtime&merged&map&h=1080&frames=180&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&work&period=1&rail&stable&sunFilter=3&reach=5&fast=3&votes=6&drawLast&pacing&denseSun&corners&depthTiles=compare&moving';
const suite = [
    query.replace('=compare', '=control'),
    query.replace('frames=180', 'frames=360'),
    query.replace('lights=32', 'lights=16'),
    query.replace('lights=32', 'shapes&capacity=8&orbitLights'),
    // Partial workgroups, centered sampling, all-lights baseline.
    query.replace('h=1080', 'h=540').replace('frames=180', 'frames=60')
        .replace('&surface', '').replace('&corners', '').replace('&lists', ''),
];
execFileSync(process.execPath, ['tools/audit/run.mjs', ...suite], {
    stdio: 'inherit', env: { ...process.env, AUDIT_OUTPUT: raw, AUDIT_SHORT_NAMES: '1' },
});
const summary = execFileSync(process.execPath, ['tools/audit/resolve-score.mjs', raw]);
const rows = JSON.parse(summary.toString());
if (rows.length !== suite.length) throw Error('Missing paired run');
writeFileSync(join(dir, 'summary.json'), summary);
console.table(rows.map(({ file, combined, first, last, missing, check }) => ({
    file, pairs: combined.samples, missing, pixels: check.pixels, different: check.different,
    firstRatio: first.medianRatio, lastRatio: last.medianRatio, savedMs: combined.meanSavingMs,
})));
console.log('Dual dispatch measures relative cost only. Results written to', dir);
