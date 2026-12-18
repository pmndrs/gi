import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, it } from 'vitest';

it('normalizes updated taps by their own support and checks the full reconstruction', () => {
    const dir = mkdtempSync(join(tmpdir(), 'gi-transport-'));
    try {
        const source = 'tools/audit/throw-fixture.json';
        const { camera, projection, patches, frames } = JSON.parse(readFileSync(source, 'utf8'));
        const { name, x, y, w, h } = patches[0];
        const point = {
            id: 1, indirect: 2,
            x: Math.round(x * 1920) + Math.floor(Math.round(w * 1920) / 96),
            y: Math.round(y * 1080) + Math.floor(Math.round(h * 1080) / 64),
        };
        const reference = { source, decals: true, park: true,
            patches: [{ name, points: [point], surfaces: [{ id: 1, material: 'curtain_01' }] }] };
        const values = (v: number) => new Array<number>(48 * 32).fill(v);
        const window = (lit: number) => ({
            atSeed: values(lit), fresh: values(lit * 0.5), delivered: values(lit * 0.4),
            rounded: values(lit * 0.4), center: values(lit * 0.4), blended: values(lit * 0.25),
            filtered: values(lit * 0.25), updatedSH: values(lit * 0.25),
            support: values(0.25), backup: values(0), alignment: values(1), offset: values(5), unavailable: values(0),
            sh: values(1 + lit), raw: values(1 + lit), raw20: values(1 + lit),
        });
        const transport = { 0: window(0), 120: window(1), 240: window(1) };
        const grid = { [name]: { 0: values(1), 120: values(2), 160: values(2), 200: values(2), 240: values(2) } };
        const lab = { transport, rawGrid: grid, grid, camera, projection, patches: [patches[0]],
            frames: Array.from({ length: 300 }, (_, i) => ({
                frame: i - 60, encoded: i + 4 * Math.max(0, i - 180), transforms: frames[0].transforms,
            })) };
        const cpu = join(dir, 'cpu.json'), gpu = join(dir, 'gpu.json');
        const score = () => {
            writeFileSync(cpu, JSON.stringify(reference));
            writeFileSync(gpu, JSON.stringify({ width: 1920, height: 1080, query: 'secondary&soak&park&solo&transport', lab }));
            return JSON.parse(execFileSync(process.execPath, ['tools/audit/material-score.mjs', cpu, gpu], { encoding: 'utf8', stdio: 'pipe' }));
        };
        expect(score().result[0].transport[1]).toMatchObject({ fresh: 1, delivered: 0.8, updatedSH: 0.5, raw: 0.5 });
        reference.decals = false;
        expect(score).toThrow(/decal policy/);
        reference.decals = true;
        transport[120].sh[0] = 0;
        expect(score).toThrow(/SH replay/);
        transport[120].sh[0] = 2;
        transport[240].raw20[0] = 0;
        expect(score).toThrow(/readback/);
    } finally {
        rmSync(dir, { recursive: true, force: true });
    }
});
