// The Windows reference is the lower gate, with exactly the same scene and budgets.
import { animationClock } from './animation-clock.mjs';
import assert from 'node:assert/strict';
import { judgeTiming, summarizeClockSamples } from '../gpu/clock-note.ts';

const scene = 'profile&method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&work&period=1&stable&sunFilter=3&reach=5&fast=3&votes=6';
const switches = ['depthTiles', 'drawLast', 'denseSun', 'edges=grazing', 'fine', 'motionScale=32'];
export const arms = ['lower', 'depth', 'order', 'sun', 'edges', 'fine', 'combined', 'response'];
export const windows = {
    opening: '&rail&pacing&warm=60&frames=60',
    late: '&rail&pacing&warm=60&frames=60&railStart=300',
    earlyFlash: '&spikes&frames=120',
    lateFlash: '&spikes&frames=300',
};
export function query(arm, window) {
    assert(arms.includes(arm) && Object.hasOwn(windows, window), 'Unknown comparison');
    const workload = arm === 'response' ? scene.replace('fast=3', 'fast=1.5') : scene;
    return [workload + windows[window], ...switches.slice(0, arms.indexOf(arm))].join('&');
}
const mean = xs => xs.length ? xs.reduce((sum, x) => sum + x, 0) / xs.length : null;
const sum = xs => xs.reduce((a,b) => a + b, 0);
const ms = value => Number.isFinite(value) && value >= 0;
const canonical = text => {
    const p = new URLSearchParams(text);
    p.delete('batch');
    p.sort();
    return p.toString();
};
function clock(samples, start) {
    const data = summarizeClockSamples(samples, new Date(samples.at(-1)?.atMs ?? 0));
    const verdict = judgeTiming({ ...data, loadedSamples: data?.loadedSamples ?? 0, start: start ?? undefined });
    return { ...data, verdict, watts: mean(samples.map(x => x.watts).filter(ms)) };
}
export function score(run, arm, window, telemetry = {}) {
    assert.equal(canonical(run.query), canonical(query(arm, window)), 'Unexpected workload');
    assert.equal(run.width, 1920);
    assert.equal(run.height, 1080);
    const counters = run.stats.counters['radiance-cache'];
    assert.equal(counters['explicit emitters'], 32);
    assert.equal(counters['hit-only overflow'], 0);
    assert.equal(counters['probe rays at most'], 49728);
    assert.equal(counters['shadow rays at most'], 115200);
    const common = { arm, window, adapter: run.adapter, browser: run.browser };
    if (window.endsWith('Flash')) {
        const { display, irradiance, firstFrame, frames } = run.moving.spikes;
        assert.equal(firstFrame, window === 'earlyFlash' ? 120 : 300);
        assert.equal(frames, 60);
        return { ...common, flashes: display.clear.above5, peak: display.clear.peak,
            tilePeak: display.receiver.peakReversal, tileP99: display.receiver.p99Reversal,
            displayMean: display.mean, linearMean: irradiance.mean, worst: display.clear.worstPixel };
    }
    const { intervals, cpu, pacing: { startMs, railStart = 0, frames, passes } } = run;
    assert.equal(railStart, window === 'late' ? 300 : 0);
    assert(Number.isFinite(startMs) && intervals.length === 60 && cpu.length === 60 && frames.length === 60);
    assert(intervals.every(x => ms(x) && x > 0) && cpu.every(ms));
    const ids = frames.map(f => f.frame);
    assert(ids.every((id, i) => Number.isInteger(id) && id === ids[0] + i), 'Nonconsecutive source frames');
    const gpu = Array(60).fill(null);
    for (const { frame, received, ms: row } of passes) {
        const tick = frame - ids[0];
        assert(Number.isInteger(tick) && tick >= 0 && tick <= received && Number.isInteger(received) && received < 60 && gpu[tick] === null,
            'Invalid GPU source or receive frame');
        const resolve = row['radiance-cache/ResolveEmitters'];
        const list = row['radiance-cache/BuildLightLists'];
        assert(ms(resolve) && ms(row['radiance-cache/gi1 reproject']) && Object.values(row).every(ms), 'Incomplete GI profile');
        assert(arm === 'lower' ? ms(list) : list === undefined, 'Unexpected list path');
        gpu[tick] = { frame, received, gi: sum(Object.values(row)), resolve: resolve + (list ?? 0) };
    }
    const samples = gpu.filter(Boolean);
    const { readings = [], start } = telemetry;
    const endMs = startMs + sum(intervals);
    const nvidia = run.adapter[0].toLowerCase() === 'nvidia';
    const full = clock(nvidia ? readings : [], nvidia ? start : null);
    const timed = clock(nvidia ? readings.filter(r => r.atMs >= startMs && r.atMs < endMs) : [], nvidia ? start : null);
    const reasons = [];
    if (start?.capped || start?.temperatureC >= 63) reasons.push('missed cooldown target');
    if (frames.some(f => f.hidden)) reasons.push('hidden tab');
    if (!samples.length) reasons.push('no GPU timing');
    for (const [label, c] of [['whole', full], ['timed', timed]]) {
        if (c.verdict.kind !== 'valid') reasons.push(label + ' ' + c.verdict.kind + ' ' + c.verdict.reason);
    }
    return { ...common, animation: animationClock(run), valid: reasons.length === 0, reasons, full, timed, start, startMs, railStart, firstFrame: ids[0],
        fps: 1000 / mean(intervals), p95: intervals.toSorted((a,b) => a-b)[56], late: intervals.filter(x => x > 20).length,
        cpuMs: mean(cpu), giMs: mean(samples.map(s => s.gi)), resolveMs: mean(samples.map(s => s.resolve)),
        missing: 60 - samples.length, gpu };
}
export function compare(a,b) {
    assert(a.window === b.window && a.firstFrame === b.firstFrame && a.browser === b.browser, 'Different source windows or browser');
    assert.deepEqual(a.adapter, b.adapter);
    const ticks = a.gpu.flatMap((row, i) => row && b.gpu[i] ? [i] : []);
    const accepted = a.valid && b.valid && ticks.length > 0;
    const delta = key => mean(ticks.map(i => b.gpu[i][key] - a.gpu[i][key]));
    return { pass: a.pass, window: a.window, from: a.arm, to: b.arm, commonFrames: ticks.length, accepted,
        ...(accepted ? { giMsDelta: delta('gi'), resolveMsDelta: delta('resolve'), fpsDelta: b.fps - a.fps,
            p95Delta: b.p95 - a.p95, medianMHz: [a.timed.smMhzLoaded.median, b.timed.smMhzLoaded.median] } : {}) };
}
