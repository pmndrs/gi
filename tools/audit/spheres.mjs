// Fresh profiles for timing. No texture readback or diagnostic targets in profileThrow.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.env.AUDIT_OUTPUT ?? join('bench/results/incoming', 'sphere-' + Date.now());
mkdirSync(dir, { recursive: true });
const invoke = (name, ...args) => execFileSync(process.execPath, ['tools/audit/' + name + '.mjs', ...args], {
    env: { ...process.env, AUDIT_OUTPUT: dir }, stdio: ['ignore', 'pipe', 'inherit'],
});
const file = (query) => join(dir, query.replace(/[^a-z0-9.-]/gi, '_') + '.json');
const profile = 'profile&method=realtime&merged&map&h=1080&frames=';
const shot = 'method=realtime&merged&map&h=1080&frames=360&diagnostics&local=1&directional&adaptive&rays=110000&points';
const timed = profile + '120&local=1&directional&adaptive&guide&rays=110000&profileThrow';
const rail = profile + '300&local=1&directional&film&rail&adaptive&guide&rays=110000&source=0';
const room = 'scene=room&method=realtime&h=1080&frames=15&local=1&directional&adaptive&guide&rays=110000';
const sphere = '&sphere=6';
const variants = { hit: '', guided: '&guide', explicit: '&guide' + sphere, matched: '&guide' + sphere + '&matchMotion' };
const lit = (suffix) => shot + '&lab=lit' + suffix + (suffix && suffix !== variants.matched ? '&crops' : '');
const dark = (suffix) => shot + '&lab=dark' + suffix;
console.log('Results', dir);
if (!process.argv.includes('--score')) {
    const queries = [
        ...Object.values(variants).flatMap((suffix) => [lit(suffix), dark(suffix)]),
        timed, timed + sphere, room + sphere + '&swing', room + sphere,
        rail + sphere, rail, timed + sphere + '&repeat', timed + '&repeat',
    ];
    console.log(invoke('run', ...queries).toString());
}
invoke('summary', dir);
const scores = {};
for (const [key, suffix] of Object.entries(variants)) {
    const a = file(lit(suffix)), b = file(dark(suffix));
    scores[key] = JSON.parse(invoke('direct-score', a, b));
    if (key !== 'guided' && key !== 'explicit') continue;
    // Match the two input filenames used by the shared chart builder.
    const name = key === 'guided' ? 'directional-response.json' : 'adaptive-response.json';
    writeFileSync(join(dir, name), invoke('response', file(lit(variants.guided)), a, b, file(room + sphere + '&swing')));
}
writeFileSync(join(dir, 'sphere-score.json'), JSON.stringify(scores, null, 2) + '\n');
invoke('light-response', dir, '--sphere');
const viewer = join(dir, 'sphere.html');
if (!existsSync(viewer)) invoke('offline', file(lit(variants.guided)), file(lit(variants.explicit)), viewer);
