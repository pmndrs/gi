import { REVISION, Texture } from 'three';
import { describe, expect, it } from 'vitest';
import { PINNED_THREE_REVISION, checkThreeRevision, threeGpuTexture, watchFramebufferCopies } from './three-gpu-texture.ts';

/** A WebGPU backend's data map, as three r187 keeps it: a WeakMap from object to its data. */
function fakeBackend(isWebGPUBackend = true) {
    const data = new WeakMap<object, Record<string, unknown>>();
    return {
        isWebGPUBackend,
        get(object: object): Record<string, unknown> {
            let entry = data.get(object);
            if (!entry) {
                entry = {};
                data.set(object, entry);
            }
            return entry;
        },
    };
}

const fakeGpuTexture = { width: 4, height: 2, format: 'rgba16float', createView: () => ({}) };

describe('the backend step (three-gpu-texture.ts, D13)', () => {
    it('is pinned to the installed three, and fails loudly on any other revision', () => {
        expect(REVISION).toBe(PINNED_THREE_REVISION);
        expect(() => checkThreeRevision(REVISION)).not.toThrow();
        expect(() => checkThreeRevision('188')).toThrow(/checked on three r187; this is r188/);
        const backend = fakeBackend();
        expect(() => threeGpuTexture({ backend }, new Texture(), '186')).toThrow(/r186/);
    });

    it('reads the GPUTexture three stored for a texture, and null before three made one', () => {
        const backend = fakeBackend();
        const texture = new Texture();
        expect(threeGpuTexture({ backend }, texture)).toBeNull();
        backend.get(texture).texture = fakeGpuTexture;
        expect(threeGpuTexture({ backend }, texture)).toBe(fakeGpuTexture);
    });

    it('refuses a backend that is not WebGPU, and backend data of another shape', () => {
        expect(() => threeGpuTexture({ backend: fakeBackend(false) }, new Texture())).toThrow(/WebGPU backend/);
        const backend = fakeBackend();
        const texture = new Texture();
        texture.name = 'giNormal';
        backend.get(texture).texture = { not: 'a texture' };
        expect(() => threeGpuTexture({ backend }, texture)).toThrow(/'giNormal' isn't a GPUTexture/);
    });
});

/** A WebGPU backend with three r187's mid-pass copy method, recording what happens in order. */
function fakeCopyingBackend(isWebGPUBackend = true) {
    const events: string[] = [];
    const backend = {
        isWebGPUBackend,
        _copyFramebufferToTexture(_encoder: GPUCommandEncoder, texture: unknown, sourceGPU: GPUTexture, ...rest: unknown[]): void {
            events.push(`three copies ${sourceGPU.label} into ${String(texture)} (${rest.length} more arguments)`);
        },
    };
    return { backend, events };
}

const encoder = {} as GPUCommandEncoder;
const colour = { label: 'colour' } as GPUTexture;

describe("the copy watch for giBehindGlass 'same-pass' (three-gpu-texture.ts, issue #12)", () => {
    it("runs its listeners after three's own copy, with three's arguments unchanged", () => {
        const { backend, events } = fakeCopyingBackend();
        watchFramebufferCopies({ backend }, (_encoder, copied) => events.push(`listener sees ${copied.label}`));
        backend._copyFramebufferToTexture(encoder, 'viewport', colour);
        expect(events).toEqual(['three copies colour into viewport (0 more arguments)', 'listener sees colour']);
    });

    it('wraps the backend once however many listeners there are, and removes a listener', () => {
        const { backend, events } = fakeCopyingBackend();
        const removeFirst = watchFramebufferCopies({ backend }, () => events.push('first'));
        const wrapped = backend._copyFramebufferToTexture;
        watchFramebufferCopies({ backend }, () => events.push('second'));
        expect(backend._copyFramebufferToTexture).toBe(wrapped);
        removeFirst();
        backend._copyFramebufferToTexture(encoder, 'viewport', colour, { x: 0 }, 0, false);
        expect(events).toEqual(['three copies colour into viewport (3 more arguments)', 'second']);
    });

    it('fails loudly on another three revision, a backend that is not WebGPU, or a backend without the copy', () => {
        expect(() => watchFramebufferCopies({ backend: fakeCopyingBackend().backend }, () => {}, '188')).toThrow(/giBehindGlass: 'same-pass'.*r188/);
        expect(() => watchFramebufferCopies({ backend: fakeCopyingBackend(false).backend }, () => {})).toThrow(/WebGPU backend/);
        expect(() => watchFramebufferCopies({ backend: { isWebGPUBackend: true } }, () => {})).toThrow(/no _copyFramebufferToTexture/);
    });
});
