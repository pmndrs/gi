import type { PerspectiveCamera, Object3D } from 'three/webgpu';
import type { TemporalProbe } from './temporal.ts';

export interface ReceiverInputs {
    camera: PerspectiveCamera;
    /** Root-level uniform spheres of unit source radius, expressed in world space. */
    spheres: () => Object3D[];
    /** Optional enclosing sphere for a mesh centered at its root. */
    worldRadius?: (mesh: Object3D) => number;
}

export interface AreaDiagnostics {
    width: number;
    height: number;
    map: string;
    coverage: number;
    fraction: number;
    history?: ReturnType<typeof historyStats>;
    receivers: Record<string, ReturnType<TemporalProbe['push']>>;
}

// Fixed camera, unit-radius spherical emitters. Trace pixel centers against
// the analytic spheres in view space. A nearer wall can only cause excess
// exclusions, so this mask never assumes what is visible behind an emitter.
export function sphereProjection({ camera, spheres, worldRadius }: ReceiverInputs, width: number, height: number) {
    const p = camera.projectionMatrix.elements;
    const data = spheres().map(mesh => {
        const { x, y, z } = mesh.position.clone().applyMatrix4(camera.matrixWorldInverse);
        const radius = worldRadius?.(mesh) ?? mesh.scale.x;
        return { x, y, z, d: x * x + y * y + z * z - radius * radius };
    });
    return (i: number, j: number) => {
        const dx = ((2 * (i + 0.5)) / width - 1 + p[8]) / p[0];
        const dy = (1 - (2 * (j + 0.5)) / height + p[9]) / p[5];
        const length2 = 1 + dx * dx + dy * dy;
        for (const { x, y, z, d } of data) {
            const along = dx * x + dy * y - z;
            if (d <= 0 || (along > 0 && along * along >= d * length2)) return true;
        }
        return false;
    };
}

// A four-frame reversal reaches back eight frames. Reuse the union of
// projected emitters across this whole interval for all receiver metrics.
export class ReceiverWindow {
    private readonly age: Uint8Array;
    constructor(length: number) {
        this.age = new Uint8Array(length);
    }
    push(covered: Uint8Array) {
        if (covered.length !== this.age.length || !covered.length) throw new Error('Receiver grid changed size');
        const eligible = new Uint8Array(covered.length);
        let blocked = 0, kept = 0;
        for (let i = 0; i < covered.length; i++) {
            if (covered[i]) blocked++;
            this.age[i] = covered[i] ? 9 : Math.max(0, this.age[i] - 1);
            if (this.age[i] === 0) {
                eligible[i] = 1;
                kept++;
            }
        }
        return { eligible, coverage: blocked / covered.length, fraction: kept / covered.length };
    }
}

// Count after history clipping and appending this frame. A short history
// can arise from resets, disocclusion or adaptation to a lighting change.
export function historyStats(counts: Float32Array, eligible: Uint8Array) {
    let n = 0, sum = 0, peak = 0, short = 0, empty = 0;
    for (let i = 0; i < counts.length; i++) {
        if (!eligible[i]) continue;
        const count = Math.max(counts[i], 0);
        if (!Number.isFinite(count)) throw new Error('Non-finite GI-1 sample count');
        n++;
        sum += count;
        peak = Math.max(peak, count);
        if (!count) empty++;
        else if (count <= 4) short++;
    }
    return n ? { mean: sum / n, short: short / n, empty: empty / n, peak } : undefined;
}

// Pack display-independent data for the inspector. Statistics above keep
// full precision. The red channel has quarter-sample precision up to 63.75.
export function diagnosticBytes(bytes: Uint8ClampedArray, counts: Float32Array | undefined, covered: Uint8Array, eligible: Uint8Array) {
    for (let i = 0; i < covered.length; i++) {
        bytes[4 * i] = (counts?.[i] ?? 0) * 4;
        bytes[4 * i + 1] = covered[i] * 255;
        bytes[4 * i + 2] = eligible[i] * 255;
        bytes[4 * i + 3] = 255;
    }
}
