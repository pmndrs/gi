import { describe, expect, it } from 'vitest';
import type { Aabb } from '@pmndrs/gi-core/platform/contract/math';
import { compactReceivers } from './compact-receivers.ts';

function box(x: number, y = 0, z = 0, r = 1): Aabb {
    return { min: [x - r, y - r, z - r], max: [x + r, y + r, z + r] };
}

function covers(output: readonly Aabb[], inputs: readonly Aabb[]) {
    return inputs.every(b => output.some(a => [0, 1, 2].every(i => a.min[i] <= b.min[i] && a.max[i] >= b.max[i])));
}

function volume(b: Aabb) {
    return (b.max[0] - b.min[0]) * (b.max[1] - b.min[1]) * (b.max[2] - b.min[2]);
}

// Centers from examples/audit/stress-lights.ts. Approximate each fixture
// with its 0.29 m bounding sphere plus a one-meter local update margin.
function stress(frame: number) {
    const t = frame * 2 * Math.PI / 600;
    return Array.from({ length: 32 }, (_, i) => {
        const station = (i >> 1) % 8;
        const upper = (station + (i % 2) + (i >> 4)) % 2;
        const phase = i * 2.39996323;
        const angle = (2 + (i % 3)) * t + phase;
        return box(-3.45 + 1.35 * station + 0.3 * Math.sin(angle),
            1.1 + 1.85 * upper + 0.41 * Math.sin(3 * t + 2 * phase),
            (i % 2 ? 1 : -1) * (1.47 + 0.36 * Math.cos(angle)), 1.29);
    });
}

describe('SHaRC indirect receiver budget', () => {
    const normal = [box(99), box(102)];

    it('preserves fitting boxes, ordinary priority and input order', () => {
        const indirect = [box(10), box(-5)];
        expect(compactReceivers(normal, [], 16)).toBe(normal);
        expect(compactReceivers([], indirect, 16)).toBe(indirect);
        expect(compactReceivers(normal, indirect, 4)).toEqual([...normal, ...indirect]);
        expect(compactReceivers(normal, indirect, 2)).toBe(normal);
        expect(compactReceivers([], indirect, -1)).toEqual([]);
    });

    it('reserves hard and normal changes, including a single remaining soft slot', () => {
        const inputs = stress(0);
        for (let hard = 0; hard <= 13; hard++) {
            const output = compactReceivers(normal, inputs, 16 - hard);
            expect(output.length + hard).toBe(16);
            expect(output[0]).toBe(normal[0]);
            expect(output[1]).toBe(normal[1]);
            expect(covers(output.slice(2), inputs)).toBe(true);
        }
        expect(inputs).toEqual(stress(0));
    });

    it('contains every old and new box with uneven budgets and coincident centers', () => {
        for (let n = 1; n <= 64; n++) {
            const inputs = Array.from({ length: n }, (_, i) => box(i % 5, 0, 0, i / 10));
            for (let budget = 1; budget <= 16; budget++) {
                const output = compactReceivers([], inputs, budget);
                expect(output.length).toBe(Math.min(budget, n));
                expect(covers(output, inputs)).toBe(true);
            }
        }
    });

    it('keeps the 32-light stress layout local throughout a full cycle', () => {
        for (let frame = 0; frame < 600; frame++) {
            const inputs = stress(frame);
            const output = compactReceivers([], inputs, 16);
            expect(output.length).toBe(16);
            expect(covers(output, inputs)).toBe(true);
            const volumeSum = output.reduce((sum, b) => sum + volume(b), 0);
            expect(volumeSum).toBeLessThan(1.25 * inputs.length * volume(inputs[0]));
        }
    });
});
