import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';

it('assigns sparse GPU timings to the source tick across a block boundary', () => {
    const dir = mkdtempSync(join(tmpdir(), 'gi-rail-'));
    try {
        const file = join(dir, 'replay.json');
        const frames = Array.from({ length: 120 }, (_, i) => ({ frame: 100 + i, hidden: i === 60 }));
        const run = {
            query: 'rail&pacing', cpu: frames.map(() => 3), intervals: frames.map(() => 17),
            gpu: [8, 12], perPass: { trace: 10 }, stats: { frame: 219, passes: [] },
            pacing: {
                frames,
                completed: [{ tick: 60, ms: 20 }],
                passes: [
                    { frame: 159, received: 62, ms: { trace: 8 } },
                    { frame: 161, received: 64, ms: { trace: 12 } },
                ],
            },
        };
        writeFileSync(file, JSON.stringify(run));
        const evaluate = () => JSON.parse(execFileSync(process.execPath, ['tools/audit/rail-pacing.mjs', file], { encoding: 'utf8', stdio: 'pipe' }));
        const [result] = evaluate().runs;
        expect(result.missing).toBe(118);
        expect(result.aligned[0]).toMatchObject({ gpu: 8, lagFrames: 3, samples: 1, hidden: 0, callbackMs: null });
        expect(result.aligned[1]).toMatchObject({ gpu: 12, samples: 1, hidden: 1, callbackMs: 20 });
        run.pacing.passes[1].frame = 159;
        writeFileSync(file, JSON.stringify(run));
        expect(evaluate).toThrow(/Invalid GPU frame/);
    } finally {
        rmSync(dir, { recursive: true, force: true });
    }
});

it('compares only paired resolves, prices the old list once and rejects differing pixels', () => {
    const dir = mkdtempSync(join(tmpdir(), 'gi-resolve-'));
    try {
        const file = join(dir, 'pair.json');
        const pass = (order: string, cost: number) => ({
            'radiance-cache/BuildLightLists': 1,
            'radiance-cache/ResolveEmitters': 3,
            ['radiance-cache/ResolveDepth' + order]: cost,
        });
        const run = {
            query: 'depthTiles=compare&moving&lists', width: 1, height: 2,
            moving: { check: { pixels: 120, different: 0 } },
            pacing: {
                frames: [7, 8, 9].map(frame => ({ frame, hidden: false })),
                passes: [{ frame: 7, ms: pass('First', 2) }, { frame: 9, ms: pass('Last', 3) }],
            },
        };
        const score = () => {
            writeFileSync(file, JSON.stringify(run));
            return JSON.parse(execFileSync(process.execPath, ['tools/audit/resolve-score.mjs', file], { encoding: 'utf8', stdio: 'pipe' }))[0];
        };
        const result = score();
        expect(result.missing).toBe(1);
        expect(result.first.medianRatio).toBe(0.5);
        expect(result.last.medianRatio).toBe(0.75);
        expect(result.combined.meanSavingMs).toBe(1.5);
        run.query = 'depthTiles=control&moving&lists';
        expect(score().last.medianRatio).toBe(1);
        run.moving.check.different = 1;
        expect(score).toThrow(/Output mismatch/);
        run.moving.check.different = 0;
        run.pacing.frames[0].hidden = true;
        expect(score).toThrow(/visible paired run/);
    } finally {
        rmSync(dir, { recursive: true, force: true });
    }
});
