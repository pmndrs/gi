// Usage from GI checkout: node tools/audit/rail-pacing.mjs <raw-dir-or-run>...
// CPU and callback samples align with rail ticks. Older gpu[] arrays are compacted, so only use their whole-run means.
import { animationClock } from './animation-clock.mjs';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';

const files = process.argv.slice(2).flatMap(p => statSync(p).isDirectory()
    ? readdirSync(p).filter(f => f.endsWith('.json')).map(f => join(p, f))
    : [p]);
const mean = xs => xs.reduce((s, x) => s + x, 0) / xs.length;
const data = [];
for (const file of files) {
    const run = JSON.parse(readFileSync(file));
    const p = new URLSearchParams(run.query);
    if (!p.has('rail') || !run.intervals?.length) continue;
    p.sort();
    data.push({ file, run, key: p.toString() });
}
if (!data.length) throw Error('Provide rail captures');
const N = data[0].run.intervals.length;
if (data.some(d => d.run.intervals.length !== N || d.run.cpu.length !== N)) throw Error('Need same length rails');
const bins = (xs, width = (N%30===0 ? 30 : 1)) => Array.from({ length: xs.length / width }, (_, i) => mean(xs.slice(i * width, (i + 1) * width)));
const decompose = (traces) => {
    const center = mean(traces.flat());
    const sq = x => x * x;
    const total = mean(traces.flat().map(t => sq(t-center)));
    const run = mean(traces.map(xs => sq(mean(xs)-center)));
    const phase = mean(traces[0].map((_, i) => sq(mean(traces.map(xs => xs[i]))-center)));
    if (!total) return null;
    return { runFraction: run/total, sharedPhaseFraction: phase/total, residualFraction: 1-(run+phase)/total };
};
function cadence(xs) {
    const a = xs.slice(1), b = xs.slice(0, -1), ma = mean(a), mb = mean(b);
    const cov = mean(a.map((x,i)=>(x-ma)*(b[i]-mb)));
    const scale = Math.sqrt(mean(a.map(x => (x-ma)**2))*mean(b.map(x => (x-mb)**2)));
    const summary = { lag1: scale ? cov/scale : null, overBudget: xs.filter(x=>x>1000/60).length };
    for (const k of [1, 10, 30, 60]) {
        if (xs.length < k) continue;
        const windows = Array.from({length: xs.length+1-k}, (_,i)=>mean(xs.slice(i,i+k)));
        const peak = Math.max(...windows), start = windows.indexOf(peak);
        windows.sort((a,b)=>a-b);
        summary['rolling'+k] = {peak, start, p95: windows[Math.ceil(.95*windows.length)-1]};
    }
    return summary;
}
// Join delayed GPU records by frame ID, never by array position.
function aligned({ pacing, intervals, cpu }) {
    if (!pacing) return undefined;
    const { frames, passes, completed } = pacing;
    if (frames.length !== N) throw Error('Unexpected source frame count');
    const index = new Map(frames.map((f, i) => [f.frame, i]));
    if (index.size !== N) throw Error('Repeated source frame');
    const byTick = new Map();
    for (const row of passes) {
        const i = index.get(row.frame);
        if (i === undefined || byTick.has(i) || !Number.isInteger(row.received) || row.received < i || row.received >= N) throw Error('Invalid GPU frame');
        byTick.set(i, { lag: row.received - i, gpu: Object.values(row.ms).reduce((a, b) => a + b, 0), ms: row.ms });
    }
    const avg = xs => xs.length ? mean(xs) : null;
    const width = 60;
    return Array.from({ length: Math.ceil(N / width) }, (_, i) => {
        const start = i * width, end = Math.min(start + width, N);
        const source = frames.slice(start, end);
        const timed = source.map((_, n) => byTick.get(start + n)).filter(Boolean);
        const completedMs = completed.filter(s => start <= s.tick && s.tick < end).map(s => s.ms);
        const names = [...new Set(timed.flatMap(t => Object.keys(t.ms)))];
        return {
            start, end, samples: timed.length, hidden: source.filter(f => f.hidden).length,
            interval: mean(intervals.slice(start, end)), cpu: mean(cpu.slice(start, end)),
            gpu: avg(timed.map(t => t.gpu)), callbackMs: avg(completedMs), lagFrames: avg(timed.map(t => t.lag)),
            passes: Object.fromEntries(names.map(name => [name, avg(timed.map(t => t.ms[name] ?? 0))])),
        };
    });
}
const analyze = ds => {
    const moments = {};
    for (const series of ['cpu', 'intervals']) {
        const a = ds.map(d => d.run[series]);
        moments[series] = {};
        for (const n of [1, 10, 30, 90]) if (!(N%n)) moments[series]['frames'+n] = decompose(a.map(xs => bins(xs, n)));
    }
    const ranked = ds.slice().sort((a,b)=>mean(a.run.intervals)-mean(b.run.intervals));
    const first = ranked[0], last = ranked.at(-1);
    const deltas = Object.keys(first.run.perPass).map(pass => ({
        pass, fast: first.run.perPass[pass], slow: last.run.perPass[pass],
        difference: last.run.perPass[pass]-first.run.perPass[pass]
    })).sort((a,b)=>b.difference-a.difference);
    return { moments, fastest: first.file, slowest: last.file, deltas };
};
const groups = Object.groupBy(data, d => d.key);
console.log(JSON.stringify({
    frames: N,
    runs: data.map(({file,run:r})=>({file, query: r.query, ...r.summary, missing: N-r.gpu.length,
        animation: animationClock(r), aligned: aligned(r), cadence: cadence(r.intervals), intervalBins: bins(r.intervals), cpuBins: bins(r.cpu),
        emitterWorkLastFrame: r.emitterWork, finalFrame: r.stats.frame, latestPass: r.stats.passes[0]?.frame
    })),
    all: analyze(data),
    matched: Object.entries(groups).filter(([,g]) => g.length>1).map(([query,g])=>({query,runs:g.map(d=>d.file),...analyze(g)}))
}, (_,x)=>typeof x==='number'? +x.toFixed(6): x, 2));
