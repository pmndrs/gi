/**
 * three's shadow map of the sun, described for the platform
 * (`GIPlatform.setSunShadowMap`, the `sunShadowMap` option of `ThreeGI`).
 *
 * With it, a GI ray's hit reads the sun's visibility from the map three
 * already drew for its own shadows, where the map covers the hit, and
 * traces a shadow ray only elsewhere. What that trades is in the platform's
 * `SunShadowMap`.
 *
 * Only a map this can describe exactly is handed over: one orthographic
 * shadow camera, one 2D depth texture. A cascaded shadow map (an array
 * texture), a light that does not cast shadows, or a renderer with shadows
 * off gives null, and the platform traces as always.
 */

import type { DirectionalLight, OrthographicCamera, Texture } from 'three';
import type { SunShadowMap } from '@pmndrs/gi-core';
import { threeGpuTexture, type RendererWithBackend } from './three-gpu-texture.ts';

/** The renderer as far as this file reads it. */
export interface ShadowRenderer extends RendererWithBackend {
    readonly shadowMap: { readonly enabled: boolean };
    /** True when the renderer draws depth reversed (nearer is larger). */
    readonly reversedDepthBuffer?: boolean;
}

/**
 * The world-to-map matrix the platform wants from three's `shadow.matrix`.
 * three's runs y from 0 at the map's last row to 1 at its first (it flips y
 * when it reads the map); the platform's has (0, 0) at the first texel's
 * corner. So row y becomes row w minus row y. Column-major, like three's
 * `elements`.
 */
export function shadowMatrixToMap(elements: ArrayLike<number>): number[] {
    const flipped = Array.from(elements);
    for (let column = 0; column < 4; column++) {
        flipped[column * 4 + 1] = elements[column * 4 + 3] - elements[column * 4 + 1];
    }
    return flipped;
}

/**
 * `sun`'s shadow map as three last drew it, or null when there is none the
 * platform can read (see the file comment). `gpuTexture` is how the map's
 * `GPUTexture` is found (three's backend; given for the unit test).
 */
export function sunShadowMapOf(
    sun: DirectionalLight | null,
    renderer: ShadowRenderer,
    gpuTexture: (texture: Texture) => GPUTexture | null = (texture) => threeGpuTexture(renderer, texture),
): SunShadowMap | null {
    if (!sun || !sun.castShadow || !renderer.shadowMap.enabled) return null;
    const shadow = sun.shadow;
    const depth = shadow.map?.depthTexture ?? null;
    const camera = shadow.camera as OrthographicCamera;
    if (!depth || (depth as { isArrayTexture?: boolean }).isArrayTexture === true || camera.isOrthographicCamera !== true) return null;
    const texture = gpuTexture(depth);
    if (!texture) return null;

    // `shadow.matrix` and the light's matrices are those of three's last render, like the map.
    const towardsSun: [number, number, number] = [
        sun.matrixWorld.elements[12] - sun.target.matrixWorld.elements[12],
        sun.matrixWorld.elements[13] - sun.target.matrixWorld.elements[13],
        sun.matrixWorld.elements[14] - sun.target.matrixWorld.elements[14],
    ];
    if (!(Math.hypot(...towardsSun) > 0)) return null;
    // One texel of the map on a surface facing the light, the larger of its two sides.
    const texelSize = Math.max((camera.right - camera.left) / texture.width, (camera.top - camera.bottom) / texture.height) / camera.zoom;
    return {
        texture,
        worldToMap: shadowMatrixToMap(shadow.matrix.elements),
        direction: towardsSun,
        normalOffset: texelSize,
        reversedDepth: renderer.reversedDepthBuffer === true,
    };
}
