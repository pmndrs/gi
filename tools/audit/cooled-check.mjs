import assert from 'node:assert/strict';
import test from 'node:test';
import { compare, query, score } from './cooled-score.mjs';

function fixture(arm = 'lower', window = 'opening') {
    const frames = Array.from({ length: 60 }, (_, i) => ({ frame: 62+i, hidden: false }));
    const passes = frames.slice(0,58).map(({ frame }, i) => ({
        frame, received: i+2,
        ms: { 'radiance-cache/ResolveEmitters': 2, 'radiance-cache/gi1 reproject': 1,
            ...(arm === 'lower' ? { 'radiance-cache/BuildLightLists': 1 } : {}) },
    }));
    return { width: 1920, height: 1080, adapter: ['nvidia'], browser: 'x', query: query(arm, window),
        stats: { counters: { 'radiance-cache': {
            'explicit emitters': 32, 'hit-only overflow': 0, 'probe rays at most': 49728, 'shadow rays at most': 115200,
        } } },
        intervals: Array(60).fill(20), cpu: Array(60).fill(3),
        pacing: { startMs: 100000, railStart: window === 'late' ? 300 : 0, frames, passes } };
}
function telemetry() {
    return { start: { temperatureC: 62 }, readings: Array.from({ length: 8 }, (_, i) => ({
        atMs: 100000+200*i, smMhz: 780, memMhz: 6000, temperatureC: 64, utilizationPercent: 90, throttleReasons: 4, watts: 80,
    })) };
}
test('pair GPU times on shared source ticks and include separate list cost, even under power limiting', () => {
    const a = fixture(), b = fixture('combined');
    a.pacing.passes[3].ms['radiance-cache/ResolveEmitters'] = 99;
    b.pacing.passes.splice(3, 1);
    const lower = score(a, 'lower', 'opening', telemetry());
    const candidate = score(b, 'combined', 'opening', telemetry());
    assert.equal(lower.timed.watts, 80);
    assert.equal(lower.timed.samples, 6);
    assert.equal(candidate.missing, 3);
    const pair = compare(lower, candidate);
    assert.equal(pair.accepted, true);
    assert.equal(pair.commonFrames, 57);
    assert.equal(pair.resolveMsDelta, -1);
    assert.equal(pair.giMsDelta, -1);
});
test('cold burst requires its own timing verdict', () => {
    const run = fixture('depth', 'late');
    const check = clocks => score(run, 'depth', 'late', clocks);
    const hot = telemetry(), thermal = telemetry(), sparse = telemetry();
    hot.start.temperatureC = 63;
    assert.equal(check(hot).valid, false);
    hot.start.temperatureC = 70;
    thermal.readings[2].throttleReasons = 32;
    sparse.readings.splice(0,2);
    assert.equal(check(hot).timed.verdict.kind, 'invalid');
    assert.equal(check(thermal).valid, false);
    assert.equal(check(sparse).full.verdict.kind, 'valid');
    assert.equal(check(sparse).timed.verdict.kind, 'no-verdict');
    assert.equal(compare(check(sparse), check(hot)).accepted, false);
    assert.equal(check().valid, false);
    run.pacing.frames[30].hidden = true;
    assert.equal(check(telemetry()).valid, false);
});
test('reject mismatched switches, rail offsets or duplicate source rows', () => {
    const run = fixture();
    assert.throws(() => score(run, 'depth', 'opening'));
    run.pacing.railStart = 300;
    assert.throws(() => score(run, 'lower', 'opening'));
    run.pacing.railStart = 0;
    run.pacing.passes.push(run.pacing.passes[0]);
    assert.throws(() => score(run, 'lower', 'opening'));
});

test('separate callback jitter from the browser animation timeline', () => {
    const run = fixture();
    const check = () => score(run, 'lower', 'opening', telemetry());
    const rows = Array.from({ length: 61 }, (_, i) => ({ timestamp: i * 16, callback: i * 16 + (i % 2 ? 6 : 0) }));
    run.pacing.animation = rows;
    run.intervals = rows.slice(1).map((r,i) => r.callback - rows[i].callback);
    assert.equal(check().p95, 22);
    assert.equal(check().animation.timelineP95, 16);
    assert.equal(check().animation.intervalDifferenceP95, 6);
    rows[3].timestamp = 0;
    assert.throws(check, /Inconsistent/);
    rows.pop();
    assert.throws(check, /Missing/);
});
