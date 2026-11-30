import { describe, expect, it } from 'vitest';
import { RADIANCE_CACHE_SHADING_ENTRY_POINTS, RadianceCacheShadingModule, type RadianceCacheShadingSource } from './shading.ts';

/** Stand-in textures: the module only hands them on. */
function fakeSource(): RadianceCacheShadingSource {
    const texture = (label: string) => ({ label }) as GPUTexture;
    const textures = { irradiance: texture('irradiance'), probeAtlas: texture('probe atlas'), probeMask: texture('probe mask'), probeSH: texture('probe SH') };
    return { shadingTextures: () => textures };
}

describe("the radiance cache's shading module in a shader with another technique's (issue #108)", () => {
    const shading = new RadianceCacheShadingModule(fakeSource());

    it('names its entry points itself and defines each', () => {
        expect(shading.entryPoints).toBe(RADIANCE_CACHE_SHADING_ENTRY_POINTS);
        for (const name of Object.values(shading.entryPoints)) expect(shading.code).toContain(`fn ${name}(`);
        expect(shading.code).not.toMatch(/fn gi[A-Z]/);
    });

    it("starts every module-scope name with the cache's prefix, and publishes one code for every platform", () => {
        // Module scope is column 0 in this code; names inside function bodies (indented) may be anything.
        const moduleScope = [...shading.code.matchAll(/^(?:fn|const|struct|alias|var(?:<[^>]*>)?|override)\s+([A-Za-z_][A-Za-z0-9_]*)/gm)].map((match) => match[1]);
        expect(moduleScope.length).toBeGreaterThan(10);
        expect(moduleScope.filter((name) => !/^(rc|RC|Rc)/.test(name))).toEqual([]);
        expect(new RadianceCacheShadingModule(fakeSource(), true).code).toBe(shading.code);
    });

    it("keeps the contract's names on the globals wrappers", () => {
        const globals = shading.globalsCode(1);
        expect(globals).toContain('fn giIrradianceAt(position: vec3f, normal: vec3f, viewDirection: vec3f, screenUV: vec2f) -> vec3f');
        expect(globals).toContain('fn giCoverageAt(position: vec3f, normal: vec3f) -> f32');
        expect(globals).toContain('fn giDebugColorAt(position: vec3f, normal: vec3f, view: u32, screenUV: vec2f) -> vec3f');
    });
});
