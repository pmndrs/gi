import { DirectionalLight, DepthTexture, Matrix4, OrthographicCamera, PerspectiveCamera, Vector3, Vector4, type Texture } from 'three';
import { describe, expect, it } from 'vitest';
import { shadowMatrixToMap, sunShadowMapOf } from './sun-shadow-map.ts';

const RENDERER = { backend: {}, shadowMap: { enabled: true } };

/** A sun 10 m up a slanted line, with a 20 m wide shadow camera and a 1024 x 512 map, as three leaves them after a render. */
function sunWithMap() {
    const sun = new DirectionalLight(0xffffff, 3);
    sun.position.set(4, 10, 2);
    sun.castShadow = true;
    sun.shadow.camera = new OrthographicCamera(-10, 10, 5, -5, 0.5, 40);
    sun.updateMatrixWorld();
    sun.target.updateMatrixWorld();
    const depth = new DepthTexture(1024, 512);
    sun.shadow.map = { depthTexture: depth } as unknown as typeof sun.shadow.map;
    sun.shadow.updateMatrices(sun);
    const gpuTexture = { width: 1024, height: 512, format: 'depth32float', createView: () => ({}) } as unknown as GPUTexture;
    return { sun, depth, gpuTexture, find: (texture: Texture) => (texture === depth ? gpuTexture : null) };
}

/** The same direction, whatever the lengths. */
function expectDirection(found: readonly number[], expected: readonly number[]): void {
    const length = Math.hypot(...found);
    const expectedLength = Math.hypot(...expected);
    for (let axis = 0; axis < 3; axis++) expect(found[axis] / length).toBeCloseTo(expected[axis] / expectedLength, 6);
}

describe("three's shadow map of the sun, for the platform (sun-shadow-map.ts)", () => {
    it('describes the map: its texture, matrix, direction and texel size', () => {
        const { sun, gpuTexture, find } = sunWithMap();
        const map = sunShadowMapOf(sun, RENDERER, find)!;
        expect(map.texture).toBe(gpuTexture);
        expect(map.reversedDepth).toBe(false);
        // Towards the sun: its position minus its target's (the origin).
        expectDirection(map.direction, [4, 10, 2]);
        // 20 m over 1024 texels and 10 m over 512: the same texel either way.
        expect(map.normalOffset).toBeCloseTo(20 / 1024, 9);

        // A point straight down the light's axis lands in the middle of the map; three's own matrix agrees on x and depth.
        const onAxis = new Vector4(0, 0, 0, 1).applyMatrix4(new Matrix4().fromArray(map.worldToMap));
        expect(onAxis.x / onAxis.w).toBeCloseTo(0.5, 6);
        expect(onAxis.y / onAxis.w).toBeCloseTo(0.5, 6);
        const threes = new Vector4(0, 0, 0, 1).applyMatrix4(sun.shadow.matrix);
        expect(onAxis.z / onAxis.w).toBeCloseTo(threes.z / threes.w, 9);

        // A point towards the top of the light's view is in three's upper half (y near 1) and the map's first rows (y near 0).
        const up = new Vector3(0, 1, 0).applyQuaternion(sun.shadow.camera.quaternion).multiplyScalar(4);
        const high = new Vector4(up.x, up.y, up.z, 1);
        const inThree = high.clone().applyMatrix4(sun.shadow.matrix);
        const inMap = high.clone().applyMatrix4(new Matrix4().fromArray(map.worldToMap));
        expect(inThree.y / inThree.w).toBeCloseTo(0.9, 6);
        expect(inMap.y / inMap.w).toBeCloseTo(0.1, 6);
        expect(inMap.x / inMap.w).toBeCloseTo(inThree.x / inThree.w, 9);
    });

    it('flips only the y row of the matrix', () => {
        const elements = Array.from({ length: 16 }, (_, index) => index + 1);
        const flipped = shadowMatrixToMap(elements);
        for (let column = 0; column < 4; column++) {
            expect(flipped[column * 4 + 1]).toBe(elements[column * 4 + 3] - elements[column * 4 + 1]);
            for (const row of [0, 2, 3]) expect(flipped[column * 4 + row]).toBe(elements[column * 4 + row]);
        }
    });

    it('gives the direction the map was drawn for, not the light\'s newer one', () => {
        const { sun, find } = sunWithMap();
        // The sun has moved and three has not drawn its map again (`shadow.autoUpdate = false`, say).
        sun.position.set(-8, 3, 1);
        sun.updateMatrixWorld();
        expectDirection(sunShadowMapOf(sun, RENDERER, find)!.direction, [4, 10, 2]);
    });

    it('says a reversed depth buffer is one, and still points towards the sun', () => {
        const { sun, find } = sunWithMap();
        // As three's ShadowNode sets it before it draws.
        (sun.shadow.camera as unknown as { _reversedDepth: boolean })._reversedDepth = true;
        sun.shadow.camera.updateProjectionMatrix();
        sun.shadow.updateMatrices(sun);
        const map = sunShadowMapOf(sun, { ...RENDERER, reversedDepthBuffer: true }, find)!;
        expect(map.reversedDepth).toBe(true);
        expectDirection(map.direction, [4, 10, 2]);
    });

    it('hands nothing over when there is no map the platform can read', () => {
        const { sun, depth, find } = sunWithMap();
        expect(sunShadowMapOf(null, RENDERER, find)).toBeNull();
        expect(sunShadowMapOf(sun, { ...RENDERER, shadowMap: { enabled: false } }, find)).toBeNull();
        // three has not made the GPU texture yet (before its first render).
        expect(sunShadowMapOf(sun, RENDERER, () => null)).toBeNull();

        sun.castShadow = false;
        expect(sunShadowMapOf(sun, RENDERER, find)).toBeNull();
        sun.castShadow = true;

        // A cascaded shadow map is an array texture, which one matrix cannot describe.
        (depth as unknown as { isArrayTexture: boolean }).isArrayTexture = true;
        expect(sunShadowMapOf(sun, RENDERER, find)).toBeNull();
        (depth as unknown as { isArrayTexture: boolean }).isArrayTexture = false;

        sun.shadow.camera = new PerspectiveCamera() as unknown as OrthographicCamera;
        expect(sunShadowMapOf(sun, RENDERER, find)).toBeNull();
    });
});
