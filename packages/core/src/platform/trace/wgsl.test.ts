import { describe, expect, it } from 'vitest';
import { traceModuleWgsl as bvhTraceModuleWgsl } from '@pmndrs/bvh';
import { batchEntryWgsl, HIT_RECORD_BYTES, HIT_RECORD_WORD, TRACE_WALK_OPTIONS, traceModuleWgsl, traceWalkOptions } from './wgsl.ts';

/** Size and alignment of the WGSL types a hit record uses (WGSL spec, "Alignment and size"). */
const TYPE_LAYOUT: Record<string, { size: number; align: number }> = {
    f32: { size: 4, align: 4 },
    u32: { size: 4, align: 4 },
    vec2f: { size: 8, align: 8 },
};

/** Byte offset of every member of a WGSL struct, and the struct's size, by the WGSL layout rules. */
function structLayout(wgsl: string, name: string): { offsets: Record<string, number>; size: number } {
    const start = wgsl.indexOf(`struct ${name} {`);
    const body = start < 0 ? undefined : wgsl.slice(wgsl.indexOf('{', start) + 1, wgsl.indexOf('}', start));
    if (!body) throw new Error(`struct ${name} not found`);
    const offsets: Record<string, number> = {};
    let offset = 0;
    let structAlign = 1;
    for (const match of body.matchAll(/(\w+)\s*:\s*(\w+)/g)) {
        const [, member, type] = match;
        const layout = TYPE_LAYOUT[type];
        if (!layout) throw new Error(`no layout for ${type}`);
        offset = Math.ceil(offset / layout.align) * layout.align;
        offsets[member] = offset;
        offset += layout.size;
        structAlign = Math.max(structAlign, layout.align);
    }
    return { offsets, size: Math.ceil(offset / structAlign) * structAlign };
}

describe('GiHitRecord', () => {
    it('has the layout the contract documents and the readers use', () => {
        const layout = structLayout(batchEntryWgsl('closest', 1), 'GiHitRecord');
        expect(layout.size).toBe(HIT_RECORD_BYTES);
        expect(layout.offsets).toEqual({
            t: HIT_RECORD_WORD.t * 4,
            instance: HIT_RECORD_WORD.instance * 4,
            triangle: HIT_RECORD_WORD.triangle * 4,
            frontFace: HIT_RECORD_WORD.frontFace * 4,
            barycentrics: HIT_RECORD_WORD.barycentrics * 4,
        });
    });
});

describe('step E trace levers', () => {
    const slot = { group: 0, firstBinding: 0 };

    it('leave the walk as it was with every lever off or left out', () => {
        // Off by default: the module is the package's walk with TRACE_WALK_OPTIONS, as before step E.
        const before = bvhTraceModuleWgsl({ ...TRACE_WALK_OPTIONS, traceSlot: slot });
        expect(traceModuleWgsl(slot)).toContain(before);
        expect(traceModuleWgsl(slot, {})).toBe(traceModuleWgsl(slot));
        expect(traceModuleWgsl(slot, { quantizedNodes: false, rayMasks: false })).toBe(traceModuleWgsl(slot));
        expect(traceWalkOptions()).toEqual(TRACE_WALK_OPTIONS);
    });

    it('compile quantized nodes when asked', () => {
        expect(traceWalkOptions({ quantizedNodes: true })).toEqual({ ...TRACE_WALK_OPTIONS, nodeFormat: 'quantized' });
        const quantized = traceModuleWgsl(slot, { quantizedNodes: true });
        expect(quantized).not.toBe(traceModuleWgsl(slot));
        expect(quantized).toContain(bvhTraceModuleWgsl({ ...TRACE_WALK_OPTIONS, nodeFormat: 'quantized', traceSlot: slot }));
    });

    it('compile ray masks when asked, keeping the contract functions', () => {
        expect(traceWalkOptions({ rayMasks: true })).toEqual({ ...TRACE_WALK_OPTIONS, rayMasks: true });
        const masked = traceModuleWgsl(slot, { rayMasks: true });
        expect(masked).toContain('fn bvhTraceClosestMasked(');
        expect(traceModuleWgsl(slot)).not.toContain('fn bvhTraceClosestMasked(');
        expect(masked).toContain('fn giTraceClosest(');
        expect(masked).toContain('fn giTraceAny(');
    });
});
