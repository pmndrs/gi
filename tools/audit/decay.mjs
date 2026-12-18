// One command for both the local lab and the Windows handoff.
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { paired } from './paired-response.mjs';

const dir = process.env.AUDIT_OUTPUT ?? join('bench/results/incoming', 'decay-' + Date.now());
const passes = Number(process.env.AUDIT_REPEATS || '1');
if (!Number.isSafeInteger(passes) || passes < 1) throw new Error('Expected a positive repeat count');
const runs = {
    park: 'method=realtime&merged&h=1080&local=1&directional&adaptive&rays=52000&fraction=0.0625&lab=lit&guide&multi&seventh&capacity=1&shadows=57600&indirectMotion&surface&lists&period=1&stable&secondary&solo&park',
    room: 'method=realtime&merged&h=1080&local=1&directional&adaptive&guide&rays=52000&multi&capacity=1&shadows=57600&indirectMotion&scene=room&warm=60&frames=60&stepLab&fraction=0.0625',
    throw: 'method=realtime&merged&map&h=1080&local=1&directional&adaptive&rays=52000&fraction=0.0625&lab=lit&guide&multi&seventh&capacity=1&shadows=57600&indirectMotion&surface&lists&period=1&matchMotion&stable',
    timed: 'method=realtime&merged&map&h=1080&local=1&directional&adaptive&rays=52000&fraction=0.0625&profileThrow&frames=120&profile&guide&multi&seventh&capacity=1&shadows=57600&indirectMotion&surface&lists&period=1&stable',
    rail: 'profile&method=realtime&merged&map&h=1080&frames=900&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&work&period=1&rail&stable&sunFilter=3',
    spikes: 'profile&method=realtime&merged&map&h=1080&frames=300&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&work&period=1&stable&sunFilter=3&spikes',
};
runs.early = runs.spikes.replace('frames=300', 'frames=120');
runs.mixed = runs.park + '&background=.02';
runs.medium = runs.park + '&background=.05';
runs.bright = runs.park + '&background=.1';
runs.long = runs.mixed + '&hold=360';
runs.dark = runs.throw.replace('lab=lit', 'lab=dark');
runs.soak = runs.park + '&soak';
const gate = process.env.AUDIT_GATE ?? 'standard';
const lower = '&fast=3&votes=6';
const options = {
    response: [3, 1.5].map(ratio => '&fast=' + ratio + '&votes=6&fine&motionScale=32'),
    lookup: ['', '&lookupGuard=expiry', '&shortLevels=3&lookupGuard=expiry'].map(x => lower + '&fine&motionScale=32' + x),
    standard: ['', '&fast'],
    lower: ['', lower],
    both: ['', '&fast', lower],
    selective: [lower, lower + '&selective'],
    stability: [lower + '&drawLast', lower + '&drawLast&denseSun&corners'],
    contact: [lower, lower + '&fine', lower + '&fine&motionScale=32', lower + '&motionScale=32'],
    motion: [lower + '&secondary&fine', lower + '&secondary&fine&motionScale=32'],
    precision: [lower, lower + '&fine'],
    transport: ['', '&fine', '&freshLookup', '&cap=1', '&matchDecals'].map(extra =>
        lower + '&tails=all&share=1&transport' + extra),
    grazing: ['&denseSun&edges', '&denseSun&edges=grazing', '&denseSun&edges=grazing&fine', '&denseSun=6&edges=grazing&fine'].map(extra =>
        lower + '&drawLast&depthTiles' + extra),
    order: [lower, lower + '&drawLast'],
    // Same ray budget in each arm. Vary the share, level selection and visit history independently.
    convergence: ['share=0.5', 'share=1', 'share=0.5&samples=4', 'share=0.5&history=8'].map(query => lower + '&' + query),
};
options.lifetimes = [32, 12, 6].map(frames => '&fast=1.5&votes=6&fine&motionScale=32&duration=32&probeFrames=' + frames);
// Keep the direct shadow budget fixed when moving the six background
// emitters from the hit path to explicit sampling.
options.seven = ['&fast=3&votes=6&probeFrames=32', '&uniformWeight=.5&probeFrames=18',
    '&uniformWeight=.65&probeFrames=16&weight=.5'].map(extra => '&fine&motionScale=32&duration=32' + extra);
options.motion7 = options.seven;
options.persistence = ['&duration=32&probeFrames=18', '&duration=32&probeFrames=32', '&duration=48&probeFrames=32&weight=.5']
    .map(extra => '&fine&motionScale=32&uniformWeight=.5' + extra);
options.wide = ['&fine&probeFrames=18', '&fine=wide&probeFrames=18', '&fine=wide&probeFrames=24']
    .map(extra => '&motionScale=32&duration=32&uniformWeight=.5' + extra);
options.wideMotion = options.wide;
options.launch = ['', '&transmission', '&transmission&arrivalShadows'].map(extra => options.wide[1] + extra);
options.launchResponse = [options.launch[0], options.launch[2]];
const matched = ['paired', 'lifetimes', 'seven', 'persistence', 'wide', 'launchResponse'].includes(gate);
const movingSeven = ['motion7', 'wideMotion', 'launch'].includes(gate);
options.paired = [3, 2, 1.5].map(ratio => '&fast=' + ratio + '&votes=6&fine&motionScale=32');
if (!Object.hasOwn(options, gate)) throw new Error('Expected AUDIT_GATE=launch, launchResponse, seven, motion7, wide, wideMotion, persistence, lifetimes, paired, response, lookup, standard, lower, both, selective, order, stability, convergence, contact, motion, precision, transport or grazing');
const variants = options[gate];
const suite = process.argv.slice(2);
if (matched) {
    if (!suite.length) suite.push('mixed', 'medium', 'bright');
    if (suite.some(key => !['mixed', 'medium', 'bright', 'long'].includes(key))) throw Error('Use mixed, medium, bright or long for matched removal');
}
if (['seven', 'persistence', 'wide', 'launchResponse'].includes(gate)) {
    for (const key of ['mixed', 'medium', 'bright', 'long']) runs[key] = runs[key].replace('seventh&capacity=1', 'allSeven&capacity=7');
}
if (movingSeven) {
    if (!suite.length) suite.push('dark', 'throw', 'timed', 'early', 'spikes', 'rail');
    if (suite.some(key => !['dark', 'throw', 'timed', 'early', 'spikes', 'rail', 'room'].includes(key))) throw Error('Use motion7 for moving lights or room');
    const shadows = Number(process.env.AUDIT_THROW_SHADOWS ?? 57600);
    if (!Number.isSafeInteger(shadows) || shadows <= 0) throw Error('Expected a positive shadow ray budget');
    for (const key of ['dark', 'throw', 'timed'])
        runs[key] = runs[key].replace('seventh&capacity=1', 'capacity=7').replace('shadows=57600', 'shadows=' + shadows);
    runs.timed += '&pacing';
}
if (gate === 'response' || gate === 'lookup' || movingSeven || matched) {
    if (!suite.length) suite.push('mixed', 'long', 'park', 'room', 'dark', 'throw');
    for (const key of ['mixed', 'long', 'park', 'medium', 'bright']) runs[key] += '&traceHistory';
    for (const key of ['dark', 'throw']) runs[key] += '&secondary';
    for (const key of ['rail', 'early', 'spikes']) runs[key] += '&drawLast&denseSun&edges=grazing&depthTiles';
    runs.rail += '&pacing';
}
if (gate === 'contact') {
    if (!suite.length) suite.push('mixed');
    if (suite.some(key => !['mixed', 'park'].includes(key))) throw Error('Use mixed or park for contact');
}
if (gate === 'motion') {
    if (!suite.length) suite.push('dark', 'throw');
    if (suite.some(key => !['dark', 'throw'].includes(key))) throw Error('Use dark or throw for motion');
}
if (gate === 'transport') {
    if (!suite.length) suite.push('soak');
    if (suite.some(key => key !== 'soak')) throw Error('Use soak for transport');
    runs.soak = runs.soak.replace('fraction=0.0625', 'fraction=1');
}
if (gate === 'stability' || gate === 'grazing') {
    if (!suite.length) suite.push('rail', 'early', 'spikes');
    if (suite.some(key => !['rail', 'early', 'spikes'].includes(key))) throw Error('Use rail, early or spikes for ' + gate);
    runs.rail += '&pacing';
}
if (!suite.length) suite.push('park', 'throw', 'timed', 'rail', 'spikes');
const queries = [];
for (let pass = 0; pass < passes; pass++) {
    for (const key of suite) {
        if (key === 'ages') {
            for (const variant of ['', '&priority=4', '&tails=local', '&tails=all', '&priority=4&tails=local'])
                queries.push(runs.park + '&reach=5&lookupAges' + variant);
        } else {
            if (!Object.hasOwn(runs, key)) throw new Error('Unknown case ' + key);
            for (const variant of pass % 2 ? variants.toReversed() : variants) {
                // All lights are present at startup on the rail and spike tests.
                // Compare the sun filter in the third arm instead of new casters.
                const policy = gate === 'launch' && ['rail', 'early', 'spikes'].includes(key)
                    ? variant.replace('&arrivalShadows', '&softSun') : variant;
                const query = runs[key] + '&reach=5' + policy;
                queries.push(query);
                if (matched) queries.push(query.replace('lab=lit', 'lab=dark&matchMotion'));
            }
        }
    }
}
mkdirSync(dir, { recursive: true });
const raw = join(dir, 'raw');
mkdirSync(raw);
execFileSync(process.execPath, ['tools/audit/run.mjs', ...queries], {
    stdio: 'inherit', env: { ...process.env, AUDIT_OUTPUT: raw, AUDIT_SHORT_NAMES: '1' },
});
if (matched) {
    const read = i => JSON.parse(readFileSync(join(raw, String(i).padStart(3, '0') + '.json'), 'utf8'));
    const results = [];
    for (let i = 1; i <= queries.length; i += 2) results.push(paired(read(i), read(i + 1)));
    writeFileSync(join(dir, 'summary.json'), JSON.stringify(results, null, 2));
} else {
    writeFileSync(join(dir, 'summary.json'), execFileSync(process.execPath, ['tools/audit/bounce-score.mjs', raw], { maxBuffer: 64 * 1024 * 1024 }));
}
console.log('Results written to', dir);
