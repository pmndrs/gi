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
