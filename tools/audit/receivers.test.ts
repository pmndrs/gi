import { describe, expect, it } from 'vitest';
import { Object3D, PerspectiveCamera, Raycaster, Sphere, Vector2, WebGPUCoordinateSystem } from 'three/webgpu';
import { diagnosticBytes, historyStats, ReceiverWindow, sphereProjection } from '../../examples/audit/receivers.ts';
import { TemporalProbe } from '../../examples/audit/temporal.ts';

describe('Rendering lab receiver diagnostics', () => {
    it('projects the spheres like a raycaster through pixel centers, including camera offsets', () => {
        const w = 80, h = 45;
        const camera = new PerspectiveCamera(58, w / h, 0.1, 100);
        camera.coordinateSystem = WebGPUCoordinateSystem;
        camera.position.set(-7, 2.3, 0.25);
        camera.lookAt(4, 2.1, 0);
        camera.setViewOffset(w, h, 3, 2, w, h);
        camera.updateMatrixWorld();
        const meshes = [
            [-2, 2, -1.3],
            [-3, 3, 1.8],
            [-10, 2.3, 0],
        ].map(([x, y, z]) => {
            const mesh = new Object3D();
            mesh.position.set(x, y, z);
            mesh.scale.setScalar(0.48);
            return mesh;
        });
        const spheres = meshes.map(mesh => new Sphere(mesh.position, mesh.scale.x));
        const check = sphereProjection({ camera, spheres: () => meshes }, w, h);
        const caster = new Raycaster();
        let excluded = 0, mismatches = 0;
        for (let j = 0; j < h; j++) {
            for (let i = 0; i < w; i++) {
                caster.setFromCamera(new Vector2(2 * (i + 0.5) / w - 1, 1 - 2 * (j + 0.5) / h), camera);
                if (check(i, j)) excluded++;
                if (check(i, j) !== spheres.some(s => caster.ray.intersectsSphere(s))) mismatches++;
            }
        }
        expect(mismatches).toBe(0);
        expect(excluded).toBeGreaterThan(0);
        expect(excluded).toBeLessThan(w * h / 4);
    });

    it('excludes a projected ball until the full reversal window is clean', () => {
        const mask = new ReceiverWindow(2);
        const covered = mask.push(new Uint8Array([0, 1]));
        expect(covered.coverage).toBe(0.5);
        expect(covered.fraction).toBe(0.5);
        for (let i = 0; i < 8; i++) {
            const after = mask.push(new Uint8Array(2));
            expect(after.coverage).toBe(0);
            expect(after.fraction).toBe(0.5);
        }
        expect(mask.push(new Uint8Array(2)).fraction).toBe(1);
        expect(() => mask.push(new Uint8Array(3))).toThrow();
    });

    it('removes emitter pixels from the differences and their normalization', () => {
        const probe = new TemporalProbe();
        const eligible = new Uint8Array([1, 0]);
        probe.push(new Float32Array([2, 1]), eligible);
        probe.push(new Float32Array([3, 999]), eligible);
        expect(probe.push(new Float32Array([2, 1]), eligible)).toMatchObject({ mean: 2, delta: 0.5, reversal: 0.5 });
    });

    it('separates empty, short and mature history and marks fully masked regions as unavailable', () => {
        const counts = new Float32Array([-1, 0, 3.5, 4, 8, 63]);
        expect(historyStats(counts, new Uint8Array([1, 1, 1, 1, 1, 0]))).toEqual({ mean: 3.1, peak: 8, empty: 0.4, short: 0.4 });
        expect(historyStats(counts, new Uint8Array(6))).toBeUndefined();
        expect(() => historyStats(new Float32Array([NaN]), new Uint8Array([1]))).toThrow();
    });

    it('packs fractional history, current sphere and eligible flags in separate channels', () => {
        const bytes = new Uint8ClampedArray(12);
        diagnosticBytes(bytes, new Float32Array([3.5, 64, -1]), new Uint8Array([0, 1, 0]), new Uint8Array([1, 0, 0]));
        expect([...bytes]).toEqual([14, 0, 255, 255, 255, 255, 0, 255, 0, 0, 0, 255]);
    });
});
