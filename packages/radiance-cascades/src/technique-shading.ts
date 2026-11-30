/**
 * Split RC's shading module, in the shape every technique publishes
 * (`platform/contract/shading-module.ts`).
 *
 * - **`giIrradiance`** loads the solver's irradiance texture (`shaded`,
 *   `SHADED_FORMAT`) at the pixel `screenUV` names: irradiance E, which the
 *   renderer turns into reflected light with `albedo / π`. Where the
 *   texture's alpha says the solver has no light for the pixel yet (0), it
 *   returns nothing rather than a guess. Position, normal and view direction
 *   are not needed: the screen stage worked from the host's own depth and
 *   normals, and the texture is the screen's size, so a pixel reads its own
 *   texel.
 * - **`giCoverage`** is 1: the answer is for every pixel on screen.
 * - **`giDebugColor`** has no views to draw (the technique lists none) and
 *   shows what a white diffuse surface would reflect, E / π.
 *
 * One resource, read with `textureLoad` (no sampler). It is a 1 × 1 texture
 * with no light until the first screen stage, and a new texture after a
 * resize (hosts re-read `texture()` each frame). The texture it replaces
 * stays valid until the next screen stage, for a host that draws once more
 * before it notices. `version` doesn't change.
 *
 * Screen space only (`worldSpaceIrradiance: false`): it can't be another
 * technique's bounce source.
 */

import type { ShadingEntryPoints, ShadingModule, ShadingParameter } from '@pmndrs/gi-core/platform/contract/shading-module';

/** The one parameter's name, which is also its WGSL parameter name. */
export const SPLIT_RC_SHADING_PARAMETER = 'splitRcIrradiance';

const NAME = SPLIT_RC_SHADING_PARAMETER;

/**
 * The names of the contract's entry points in Split RC's WGSL below. Every name in the code starts
 * with `splitRc` or `SPLIT_RC`, so the module fits in one shader with another technique's (#108).
 */
export const SPLIT_RC_SHADING_ENTRY_POINTS = {
    irradiance: 'splitRcShadingIrradiance',
    coverage: 'splitRcShadingCoverage',
    debugColor: 'splitRcShadingDebugColor',
} as const satisfies ShadingEntryPoints;
const ENTRIES = SPLIT_RC_SHADING_ENTRY_POINTS;

const SHADING_WGSL = /* wgsl */ `
// ---- Split RC shading: the solver's irradiance by screen position ----
const SPLIT_RC_SHADING_INV_PI: f32 = 0.318309886183791;

// The texel of a size x size image under screenUV (0..1, top left 0), kept inside it.
fn splitRcShadingPixel(screenUV: vec2f, size: vec2u) -> vec2u {
    return min(vec2u(max(screenUV, vec2f(0.0)) * vec2f(size)), size - 1u);
}

fn ${ENTRIES.irradiance}(position: vec3f, normal: vec3f, viewDirection: vec3f, screenUV: vec2f, ${NAME}: texture_2d<f32>) -> vec3f {
    let texel = textureLoad(${NAME}, splitRcShadingPixel(screenUV, textureDimensions(${NAME})), 0);
    // Alpha 0: the solver has no light for this pixel yet (no probe, or none of its directions seen).
    return select(vec3f(0.0), texel.rgb, texel.a > 0.0);
}

fn ${ENTRIES.coverage}(position: vec3f, normal: vec3f, ${NAME}: texture_2d<f32>) -> f32 {
    return 1.0;
}

fn ${ENTRIES.debugColor}(position: vec3f, normal: vec3f, view: u32, screenUV: vec2f, ${NAME}: texture_2d<f32>) -> vec3f {
    return ${ENTRIES.irradiance}(position, normal, vec3f(0.0), screenUV, ${NAME}) * SPLIT_RC_SHADING_INV_PI;
}
`;

/** The entry points and the arguments each takes before the resource, for `globalsCode`'s wrappers (`wrapper`: the contract's name with `At`). */
const ENTRY_POINTS: readonly { readonly name: string; readonly wrapper: string; readonly arguments: string; readonly call: string; readonly returns: string }[] = [
    { name: ENTRIES.irradiance, wrapper: 'giIrradianceAt', arguments: 'position: vec3f, normal: vec3f, viewDirection: vec3f, screenUV: vec2f', call: 'position, normal, viewDirection, screenUV', returns: 'vec3f' },
    { name: ENTRIES.coverage, wrapper: 'giCoverageAt', arguments: 'position: vec3f, normal: vec3f', call: 'position, normal', returns: 'f32' },
    { name: ENTRIES.debugColor, wrapper: 'giDebugColorAt', arguments: 'position: vec3f, normal: vec3f, view: u32, screenUV: vec2f', call: 'position, normal, view, screenUV', returns: 'vec3f' },
];

export class SplitRcShadingModule implements ShadingModule {
    readonly techniqueId: string;
    readonly code = SHADING_WGSL;
    readonly entryPoints = SPLIT_RC_SHADING_ENTRY_POINTS;
    readonly parameters: readonly ShadingParameter[];
    /** Screen space: the irradiance entry point reads the pixel at `screenUV`, so it is no bounce source for another technique. */
    readonly provides = { radiance: false, worldSpaceIrradiance: false } as const;
    readonly version = 1;

    /** @param irradiance The solver's latest irradiance texture (`SHADED_FORMAT`). */
    constructor(techniqueId: string, irradiance: () => GPUTexture) {
        this.techniqueId = techniqueId;
        // rgba16float is filterable; the module reads it with textureLoad only.
        this.parameters = [{ kind: 'texture', name: NAME, dimension: '2d', sampleType: 'float', texture: irradiance }];
    }

    /**
     * `code`, the irradiance texture as a global at `group` (binding 0; no
     * uniforms), then the wrappers `giIrradianceAt(position, normal,
     * viewDirection, screenUV)`, `giCoverageAt(position, normal)` and
     * `giDebugColorAt(position, normal, view, screenUV)`.
     */
    globalsCode(group: number): string {
        const lines = [this.code, `// ---- Split RC shading globals (globalsCode(${group})) ----`, `@group(${group}) @binding(0) var ${NAME}: texture_2d<f32>;`];
        for (const entry of ENTRY_POINTS) {
            lines.push(`fn ${entry.wrapper}(${entry.arguments}) -> ${entry.returns} {`, `    return ${entry.name}(${entry.call}, ${NAME});`, '}');
        }
        return `${lines.join('\n')}\n`;
    }

    /** No `vec4f` parameters: nothing to write. */
    writeUniforms(target: Float32Array): void {
        void target;
    }
}
