// Score diagnostic and timing runs separately. Run from the GI checkout.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync, readdirSync } from 'node:fs';
import { basename, join } from 'node:path';

const read = (file) => JSON.parse(readFileSync(file, 'utf8'));
const ref = JSON.parse(execFileSync(process.execPath, ['tools/audit/bounce-reference.mjs'], { encoding: 'utf8' }));
const bounce = read('tools/audit/throw-bounces.json').patches;
const fixture = read('tools/audit/throw-fixture.json');
const mean = (values) => {
    assert.ok(values.length && values.every(Number.isFinite));
    return values.reduce((a, b) => a + b) / values.length;
};
const pose = (r) => [
    r.camera,
    r.projection,
    r.patches.slice(0, fixture.patches.length),
    r.frames.filter((f) => f.frame >= 0).map((f) => [f.frame, f.transforms.map((m) => m.slice(0, 3))]),
];

function step(rows, p) {
    assert.equal(rows.length, 372);
    const duration = p.has('reach') ? Number(p.get('duration') ?? 32) : 1;
    rows.forEach((r, i) => {
        assert.equal(r.frame, i - 12);
        assert.equal(r.encoded, rows[0].encoded + i);
        assert.equal(r.directPeak, 0);
        assert.equal(r.regions > 0, r.frame >= 0 && r.frame % 180 < duration);
    });
    const up = rows.slice(12, 192),
        down = rows.slice(192);
    assert.ok(up[0].witness > 0 && down[0].witness === 0);
    const stats = (key) => {
        const low = mean(rows.slice(0, 12).map((r) => r[key]));
        const high = mean(up.slice(-45).map((r) => r[key]));
        assert.ok(high > low);
        function cross(phase, target, sign) {
            const i = phase.findIndex((_, i) => i + 2 < phase.length && phase.slice(i, i + 3).every((r) => sign * (r[key] - target) >= 0));
            return i === -1 ? null : i;
        }
        const half = (low + high) / 2;
        return {
            rise: cross(up, half, 1),
            decay: cross(down, half, -1),
            halfCPU: cross(up, ref.mean / 2, 1),
            late: high / ref.mean,
            residual: mean(down.slice(-10).map((r) => r[key])) / ref.mean,
        };
    };
    return { raw: stats('raw'), filtered: stats('filtered') };
}

function sponza(lab, solo) {
    assert.deepEqual(pose(lab), pose(fixture));
    assert.equal(lab.event, 'lit');
    assert.equal(lab.frames.length, 180);
    lab.frames.forEach((f, i) => assert.equal(f.frame, i - 60));
    const frames = lab.frames.slice(60);
    assert.ok(frames.some((f) => f.moving > 0));
    return Object.fromEntries(
        ['Left curtain', 'Right curtain', 'Floor'].map((name) => {
            const get = (f, stage) => f.stages[stage][name];
            if (!solo) {
                const values = frames.map((f) => get(f, 'Display').reversal);
                const worst10 = Math.max(...values.slice(9).map((_, i) => mean(values.slice(i, i + 10))));
                const peak = Math.max(...values);
                const peakFrame = values.indexOf(peak);
                // All stages use the same patch and frame. Coincidence can narrow down
                // a flash but does not establish which pass caused it.
                const atPeak = Object.fromEntries(Object.entries(frames[peakFrame].stages)
                    .map(([stage, patches]) => [stage, patches[name].reversal]));
                const reversal4 = mean(frames.map(f => get(f, 'Display').reversal4));
                return [name, { reversal: mean(values), reversal4, worst10, peak, peakFrame, atPeak }];
            }
            const { total, direct: first } = bounce.find((p) => p.name === name);
            const stages = ['Raw indirect', 'Filtered indirect'];
            const ranges = [
                [0, 5],
                [5, 11],
                [11, 21],
                [26, 55],
                [95, 120],
            ];
            return [
                name,
                ranges.map(([start, end]) => {
                    const cpu = mean(total.slice(start, end).map((x, i) => x - first[start + i]));
                    assert.ok(cpu > 0);
                    const [raw, filtered] = stages.map((stage) => {
                        const pre = mean(lab.frames.slice(10, 60).map((f) => get(f, stage).mean));
                        assert.ok(pre < 0.00001, 'Unexpected background in isolated throw');
                        return (mean(frames.slice(start, end).map((f) => get(f, stage).mean)) - pre) / cpu;
                    });
                    return { start, end, cpu, raw, filtered };
                }),
            ];
        }),
    );
}

function motion(lab) {
    assert.deepEqual(pose(lab), pose(fixture));
    assert.ok(['lit', 'dark'].includes(lab.event) && lab.frames.length === 180);
    lab.frames.forEach((f, i) => assert.equal(f.frame, i - 60));
    return Object.fromEntries(['Left curtain', 'Right curtain', 'Floor'].map(name => {
        const stages = ['Raw indirect', 'Filtered indirect', 'Display'];
        return [name, Object.fromEntries(stages.map(stage => {
            const measure = frames => {
                const stats = frames.map(f => f.stages[stage][name]);
                // TemporalProbe normalizes by each frame's own mean. Undo that
                // before averaging to avoid rewarding a brighter receiver.
                return {
                    mean: mean(stats.map(s => s.mean)),
                    reversal: mean(stats.map(s => s.reversal)),
                    absolute: mean(stats.map(s => s.reversal * Math.max(s.mean, 1e-8))),
                };
            };
            const quiet = measure(lab.frames.slice(10, 60));
            const active = measure(lab.frames.slice(60));
            assert.ok(quiet.absolute > 0);
            return [stage, { quiet, active, change: active.absolute / quiet.absolute - 1 }];
        }))];
    }));
}

function parked(lab, p) {
    const soak = p.has('soak');
    const on = fixture.frames.find((f) => f.frame === 0).transforms;
    assert.deepEqual(lab.camera, fixture.camera);
    assert.deepEqual(lab.projection, fixture.projection);
    const hold = Number(p.get('hold') ?? 120);
    assert.ok(Number.isInteger(hold) && hold >= 120 && hold <= 720 && (!soak || hold === 120));
    assert.equal(lab.frames.length, 180 + hold);
    const duration = p.has('reach') ? Number(p.get('duration') ?? 32) : 1;
    for (const [i, f] of lab.frames.entries()) {
        assert.equal(f.frame, i - 60);
        assert.equal(f.encoded, lab.frames[0].encoded + i + (soak ? 4 * Math.max(0, i - 180) : 0));
        if (f.frame < 0) continue;
        const expected = on.map((a) => a.slice(0, 3));
        if (!soak && f.frame >= hold) expected[6][1] = -30;
        assert.deepEqual(
            f.transforms.map((a) => a.slice(0, 3)),
            expected,
        );
        assert.equal(f.indirect > 0, (soak ? f.encoded - lab.frames[60].encoded : f.frame % hold) < duration);
    }
    return Object.fromEntries(
        ['Left curtain', 'Right curtain', 'Floor'].map((name) => {
            const reference = bounce.find((patch) => patch.name === name);
            const cpu = reference.total[0] - reference.direct[0];
            const signal = (f, stage) => f.stages[stage][name].mean;
            assert.ok(signal(lab.frames[60], 'Sphere direct') > 0);
            if (soak) assert.ok(signal(lab.frames.at(-1), 'Sphere direct') > 0);
            else assert.ok(signal(lab.frames[60 + hold], 'Sphere direct') < 0.00001);
            const stats = (stage) => {
                const low = mean(lab.frames.slice(20, 60).map((f) => signal(f, stage)));
                const values = lab.frames.slice(60).map((f) => (signal(f, stage) - low) / cpu);
                if (soak) {
                    // Score reversals only on consecutive frames. Later observations
                    // are five renders apart and cannot resolve one-frame flashes.
                    const held = lab.frames.slice(120, 180).map(f => f.stages[stage][name]);
                    return {
                        held60to119: {
                            reversal: mean(held.map(m => m.reversal)),
                            reversal4: mean(held.map(m => m.reversal4)),
                        },
                        windows: [120, 160, 200, 240].map((end) => ({
                            lastFrame: lab.frames[59 + end].encoded - lab.frames[60].encoded,
                            fractionCPU: mean(values.slice(end - 20, end)),
                        })),
                    };
                }
                const up = values.slice(0, hold),
                    down = values.slice(hold);
                const late = mean(up.slice(-20));
                function crossing(phase, level, sign) {
                    const i = phase.findIndex((_, i) => i + 2 < phase.length && phase.slice(i, i + 3).every((x) => sign * (x - level) >= 0));
                    return i === -1 ? null : i;
                }
                return {
                    rise: crossing(up, late / 2, 1),
                    decay: crossing(down, late / 2, -1),
                    halfCPU: crossing(up, 0.5, 1),
                    late,
                    residual: mean(down.slice(-20)),
                };
            };
            return [name, { cpu, raw: stats('Raw indirect'), filtered: stats('Filtered indirect') }];
        }),
    );
}

const dirs = process.argv.slice(2);
assert.ok(dirs.length, 'Supply one or more run directories');
const results = [];
for (const dir of dirs) {
    for (const file of readdirSync(dir).filter((name) => name.endsWith('.json'))) {
        const r = read(join(dir, file));
        const p = new URLSearchParams(r.query);
        assert.equal(r.width, 1920);
        assert.equal(r.height, 1080);
        const run = { batch: basename(dir), query: r.query, adapter: r.adapter, browser: r.browser };
        if (r.bounce) run.room = step(r.bounce, p);
        else if (p.has('park')) run[p.has('soak') ? 'soak' : 'park'] = parked(r.lab, p);
        else if (r.lab && p.has('matchMotion') && p.has('secondary') && !p.has('solo')) {
            run.motion = motion(r.lab);
            if (r.lab.event === 'lit') run.day = sponza(r.lab, false);
        } else if (r.lab) run[p.has('solo') ? 'solo' : 'day'] = sponza(r.lab, p.has('solo'));
        else if (r.moving?.spikes) {
            const { display, irradiance } = r.moving.spikes;
            run.spikes = {
                displayPeak: display.receiver.peakReversal,
                irradiancePeak: irradiance.receiver.peakReversal,
                displayP99: display.receiver.p99Reversal,
                pixelPeak: display.clear.peak,
                above5: display.clear.above5,
                flashes: display.clear.flashes,
                irradianceMean: irradiance.mean,
                displayMean: display.mean,
            };
        } else {
            assert.ok(p.has('rail') || p.has('profileThrow'));
            assert.equal(r.intervals.length, Number(p.get('frames')));
            run.timing = { ...r.summary, frames: r.intervals.length, worst: Math.max(...r.intervals) };
        }
        results.push(run);
    }
}
console.log(JSON.stringify({ reference: ref, results }, null, 2));
