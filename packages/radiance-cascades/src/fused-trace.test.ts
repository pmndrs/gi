/**
 * What can be checked of the fused trace-and-deposit path without a GPU
 * (SRC.5e.3): the lane record that holds its ray, the bindings each
 * placement makes, the kernel's groups and storage buffers, and that the
 * kernel and the separate passes include the same WGSL functions rather
 * than copies. The GPU checks are `rc-split-technique`'s.
 */

import { describe, expect, it } from 'vitest';
import { splitRcLayout } from './layout.ts';
import { FUSED_GROUP, FUSED_LANES_BINDING, fusedTraceGroups, fusedTraceWgsl } from './platform-fused-trace.ts';
import { rayConeSpread, splitRcPlatformTraceWgsl } from './platform-transport.ts';
import { PROBE_GROUP_LAYOUT, SCREEN_GROUP_LAYOUT, splitRcShaderHead } from './probes.ts';
import { resolveSplitRcSettings } from './settings.ts';
import { LANE_BYTES, LANE_WITH_RAY_BYTES, LANE_WITH_RAY_WORD, LANE_WORD, laneBytes, RESULT_BYTES, STORED_RAY_BYTES } from './transport.ts';
import { splitRcBouncePassesWgsl, SPLIT_RC_BOUNCE_LIGHT_WGSL } from './wgsl/bounce.ts';
import { splitRcDepositPassesWgsl, SPLIT_RC_DEPOSIT_WGSL } from './wgsl/deposits.ts';
import { RAY_BYTES, RAY_FLOAT, splitRcLaneBindingsWgsl, splitRcRayPassesWgsl } from './wgsl/rays.ts';

const settings = resolveSplitRcSettings();
const layout = splitRcLayout(settings);
const history = { decay: 0.97, heldRays: 0, changeKeptRays: null };

/** The body of a WGSL struct as written, from its name to its closing brace. */
function structBody(code: string, name: string): string {
    const start = code.indexOf(`struct ${name} {`);
    expect(start).toBeGreaterThanOrEqual(0);
    return code.slice(start).split('}')[0];
}

/** The storage buffer entries of layout descriptors, as the kernel builder counts them. */
function storageBuffers(groups: readonly GPUBindGroupLayoutDescriptor[]): number {
    return groups.flatMap((group) => [...group.entries]).filter((entry) => entry.buffer?.type === 'storage' || entry.buffer?.type === 'read-only-storage').length;
}

describe('Split RC lanes that hold their rays', () => {
    it('lays the record out as result, source, ray: 68 bytes, 4-byte aligned', () => {
        expect(STORED_RAY_BYTES).toBe(RAY_BYTES);
        expect(LANE_WITH_RAY_BYTES).toBe(RESULT_BYTES + 4 + RAY_BYTES);
        expect(LANE_WITH_RAY_BYTES).toBe(68);
        // The result and the source where a transport's record has them, then the ray.
        expect(LANE_WITH_RAY_WORD).toEqual({ result: LANE_WORD.result, source: LANE_WORD.source, ray: LANE_BYTES / 4 });
        expect(laneBytes('own-buffer')).toBe(LANE_BYTES);
        expect(laneBytes('in-lanes')).toBe(LANE_WITH_RAY_BYTES);
    });

    it('declares the record with no vector, so nothing pads it, and the ray in the order of a packed ray', () => {
        const code = splitRcLaneBindingsWgsl('in-lanes', { group: 2, lanes: 0, access: 'read_write' });
        const record = structBody(code, 'SplitRcLaneWithRay');
        expect(record).not.toContain('vec');
        expect(record.indexOf('result: SplitRcStoredResult')).toBeLessThan(record.indexOf('source: u32'));
        expect(record.indexOf('source: u32')).toBeLessThan(record.indexOf('ray: SplitRcStoredRay'));
        const ray = structBody(code, 'SplitRcStoredRay');
        expect(ray).not.toContain('vec');
        const fields = ['origin', 'tMin', 'direction', 'tMax'] as const;
        const places = fields.map((field) => ray.indexOf(`${field}:`));
        expect([...places].sort((a, b) => a - b)).toEqual(places);
        // The same order as RAY_FLOAT, which the CPU readers use for both placements.
        expect([...fields].sort((a, b) => RAY_FLOAT[a] - RAY_FLOAT[b])).toEqual([...fields]);
    });
});

describe('Split RC lane bindings for each placement', () => {
    it('binds the rays apart only on the own-buffer placement', () => {
        const own = splitRcLaneBindingsWgsl('own-buffer', { group: 2, rays: 1, lanes: 2, access: 'read' });
        expect(own).toContain('@group(2) @binding(1) var<storage, read> rays: array<SplitRcRay>;');
        expect(own).toContain('@group(2) @binding(2) var<storage, read> lanes: array<SplitRcLane>;');
        const inLanes = splitRcLaneBindingsWgsl('in-lanes', { group: 2, lanes: 2, access: 'read' });
        expect(inLanes).not.toContain('rays:');
        expect(inLanes).toContain('@group(2) @binding(2) var<storage, read> lanes: array<SplitRcLaneWithRay>;');
        expect(() => splitRcLaneBindingsWgsl('own-buffer', { group: 2, lanes: 2, access: 'read' })).toThrow();
    });

    it('gives every placement the reader, and the writer only to a pass that may write', () => {
        for (const placement of ['own-buffer', 'in-lanes'] as const) {
            const read = splitRcLaneBindingsWgsl(placement, { group: 1, rays: 0, lanes: 1, access: 'read' });
            const write = splitRcLaneBindingsWgsl(placement, { group: 1, rays: 0, lanes: 1, access: 'read_write' });
            expect(read).toContain('fn splitRcLaneRay(lane: u32) -> SplitRcRay');
            expect(read).not.toContain('fn splitRcSetLaneRay');
            expect(write).toContain('fn splitRcSetLaneRay(lane: u32, ray: SplitRcRay)');
        }
    });

    it('reaches rays only through the two functions in the passes that read or write them', () => {
        for (const placement of ['own-buffer', 'in-lanes'] as const) {
            for (const code of [splitRcRayPassesWgsl(placement), splitRcDepositPassesWgsl(history, placement), splitRcBouncePassesWgsl(placement)]) {
                // `rays[` appears only inside the generated functions of the own-buffer placement.
                const outsideBindings = code.replace(splitRcLaneBindingsWgsl(placement, { group: 0, rays: 0, lanes: 0, access: 'read' }), '');
                const uses = outsideBindings.match(/\brays\[lane\]/g) ?? [];
                expect(uses.length).toBeLessThanOrEqual(placement === 'own-buffer' ? 2 : 0);
            }
        }
    });
});

describe('Split RC fused trace-and-deposit kernel', () => {
    const shaderHead = splitRcShaderHead(settings, layout, FUSED_GROUP.probes);
    const coneSpread = rayConeSpread(layout.cascades[layout.cascades.length - 1].bins);

    it('binds 4 storage buffers of its own with the second bounce and 3 without: 9 and 8 with the platform\'s 5', () => {
        expect(storageBuffers(fusedTraceGroups(true))).toBe(4);
        expect(storageBuffers(fusedTraceGroups(false))).toBe(3);
        // Groups 1 and 3 are the probe store's own layouts, so its bind groups bind to the kernel.
        expect(fusedTraceGroups(true)[FUSED_GROUP.probes - 1]).toBe(PROBE_GROUP_LAYOUT);
        expect(fusedTraceGroups(true)[FUSED_GROUP.screen - 1]).toBe(SCREEN_GROUP_LAYOUT);
        const lanes = fusedTraceGroups(true)[FUSED_GROUP.lanes - 1].entries;
        expect([...lanes].map((entry) => entry.binding)).toEqual([FUSED_LANES_BINDING.lanes, FUSED_LANES_BINDING.binSums, FUSED_LANES_BINDING.merged, FUSED_LANES_BINDING.laneKind]);
        expect([...fusedTraceGroups(false)[FUSED_GROUP.lanes - 1].entries].map((entry) => entry.binding)).toEqual([FUSED_LANES_BINDING.lanes, FUSED_LANES_BINDING.binSums]);
    });

    it('includes the separate passes\' own functions, not copies', () => {
        const withBounce = fusedTraceWgsl({ shaderHead, coneSpread, secondBounce: true });
        expect(withBounce).toContain(SPLIT_RC_DEPOSIT_WGSL);
        expect(withBounce).toContain(SPLIT_RC_BOUNCE_LIGHT_WGSL);
        expect(withBounce).toContain(splitRcPlatformTraceWgsl(coneSpread));
        expect(splitRcDepositPassesWgsl(history, 'own-buffer')).toContain(SPLIT_RC_DEPOSIT_WGSL);
        expect(splitRcBouncePassesWgsl('own-buffer')).toContain(SPLIT_RC_BOUNCE_LIGHT_WGSL);
        // Each function is defined once in the kernel.
        for (const name of ['splitRcTraceAndShade', 'bounceLightOf', 'depositPixelRay', 'depositHitRay', 'depositFromCell']) {
            expect(withBounce.split(`fn ${name}(`).length - 1).toBe(1);
        }
    });

    it('has no merged light, lane kind or rays from hits without the second bounce', () => {
        const withoutBounce = fusedTraceWgsl({ shaderHead, coneSpread, secondBounce: false });
        expect(withoutBounce).not.toContain('merged');
        expect(withoutBounce).not.toContain('splitRcLaneKind');
        expect(withoutBounce).not.toContain('depositHitRay(source');
        expect(withoutBounce).not.toContain('bounceLightOf');
        expect(withoutBounce).toContain('depositPixelRay(source, ray.direction, result);');
    });

    it('binds the probe storage in its own group, not the platform\'s group 0', () => {
        const code = fusedTraceWgsl({ shaderHead, coneSpread, secondBounce: true });
        expect(code).toContain(`@group(${FUSED_GROUP.probes}) @binding(1) var<storage, read_write> splitRcStorage`);
        expect(code).not.toMatch(/@group\(0\)/);
    });
});
