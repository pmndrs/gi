import { describe, expect, it } from 'vitest';
import type { ShadingModule } from '@pmndrs/gi-core/platform/contract/shading-module';
import { entryName, entryWgsl, sharedEntry } from './gi-light.ts';

/** A module of `techniqueId` whose entry points carry `prefix`, as the contract asks. */
function fakeShading(techniqueId: string, prefix: string): ShadingModule {
    return {
        techniqueId,
        code: `fn ${prefix}Irradiance(p: vec3f, n: vec3f, v: vec3f, uv: vec2f) -> vec3f { return vec3f(0.0); }\nfn ${prefix}Coverage(p: vec3f, n: vec3f) -> f32 { return 1.0; }`,
        entryPoints: { irradiance: `${prefix}Irradiance`, coverage: `${prefix}Coverage`, debugColor: `${prefix}DebugColor` },
        parameters: [],
        provides: { radiance: false },
        globalsCode: () => '',
        writeUniforms: () => {},
        version: 1,
    };
}

describe('the GI light and several platforms in one shader (issue #108)', () => {
    it("calls the module's own entry points, from an entry named after the technique", () => {
        const code = entryWgsl(fakeShading('radiance-cache', 'rcShading'));
        expect(code).toContain('fn giThreeLighting_radiance_cache(');
        expect(code).toContain('rcShadingIrradiance(position, normal, viewDirection, screenUV, )');
        expect(code).toContain('rcShadingCoverage(position, normal, )');
        expect(code).not.toMatch(/\bgiIrradiance\(|\bgiCoverage\(/);
    });

    it("shares one function, and so one copy of the WGSL, between two platforms' modules of one technique", () => {
        const first = fakeShading('ddgi', 'ddgiShading');
        const second = fakeShading('ddgi', 'ddgiShading');
        expect(second).not.toBe(first);
        // Two function nodes with the same WGSL would declare it twice in one shader.
        expect(sharedEntry(second)).toBe(sharedEntry(first));
    });

    it("gives two techniques' modules an entry each, under different names", () => {
        const probes = fakeShading('ddgi', 'ddgiShading');
        const cache = fakeShading('radiance-cache', 'rcShading');
        expect(sharedEntry(cache)).not.toBe(sharedEntry(probes));
        expect(entryName(cache)).not.toBe(entryName(probes));
    });
});
