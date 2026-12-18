import { pcgHash } from './capsaicin-math.ts';
import type { SphereEmitter } from './sphere-light.ts';

type Triple = readonly [number, number, number];

/** One opaque, outward-emitting instance. Vertices are in world space with front-face winding. */
export interface MeshEmitter {
    instance: number;
    radiance: Triple;
    /** Flat xyz positions of a triangle soup or indexed geometry. */
    positions: ArrayLike<number>;
    indices?: ArrayLike<number>;
}
export type DirectEmitter = SphereEmitter | MeshEmitter;

export interface EmitterLightingOptions {
    /** All sources to sample explicitly this frame. Return after scene sync, in stable order. */
    sources: () => readonly DirectEmitter[];
    /** Reserved slots. Extra instances retain the usual hit path. Defaults to 8. */
    capacity?: number;
    /** Maximum shadow rays per frame across all slots. Defaults to 96,000. */
    maxShadowRays?: number;
    /** Include full-resolution isolated and raw totals in emitterOutputs. */
    diagnostics?: boolean;
    /** Reconstruct the receiver normal using depth derivatives. */
    geometricNormals?: boolean;
    /** Spend a second sample on uncertain visibility and mesh integration. */
    adaptiveVisibility?: boolean;
    /** Reject poorly supported visibility extrapolation across surface folds. */
    surfaceWeights?: boolean;
    /** Fade grazing mesh taps and prefilter uncertain shadow samples. Requires visibility history. */
    stableVisibility?: boolean;
    /** Integrate blended opacity along explicit shadow rays. Requires backend support. */
    shadowTransmission?: boolean;
    /** Use opaque sphere intersections on the frame a caster is added. Requires visibilityPeriod=1. */
    arrivalShadows?: boolean;
    /** Downweight taps with a nearer neighbor on both axes. Experimental, requires surfaceWeights. */
    cornerWeights?: boolean;
    /** Also limit taps next to a single foreground edge. Experimental grazing mode requires normal disagreement. */
    edgeWeights?: boolean | 'grazing';
    /** Build conservative per-tile lists by testing visibility support. */
    tileLists?: boolean;
    /** Replace tile lists with conservative 8x8 receiver-depth masks during resolve. */
    depthTiles?: boolean;
    /** Experimental. Issue the four visibility reads together on the depth-tiled path. */
    parallelTaps?: boolean;
    /** Audit only. Resolve a second time into comparison, leaving filtered on the original path. */
    compareResolve?: boolean;
    /** 0 disables reuse, 1 reuses unchanged visibility. Values 2–4 also stagger distant moving spheres (approximate). */
    visibilityPeriod?: number;
    visibilityHistory?: number;
}

export const MAX_LIGHTS = 32;
export const TABLE_BYTES = 16 + MAX_LIGHTS * 48;
export const TRIANGLE_BYTES = 48;

// Header (count, pitch, tiles across, tiles down) then three vec4s per emitter.
// The same array of ids is read in Populate so the primary hit partition and
// the light sample can never refer to different sources.
export const EMITTER_WGSL = /* wgsl */ `
struct RcEmitter {
    // instance slot + 1, first triangle, sampled faces, bitcast conservative radius
    info: vec4u,
    center: vec3f,
    radius: f32,
    radiance: vec3f,
    area: f32,
}
struct RcEmitterTable {
    grid: vec4u,
    lights: array<RcEmitter, ${MAX_LIGHTS}>,
}
`;

export function lightGrid(width: number, height: number, capacity: number, budget: number, adaptive: boolean) {
    const lanes = capacity * (adaptive ? 2 : 1);
    if (!Number.isInteger(capacity) || capacity < 1 || capacity > MAX_LIGHTS || !Number.isSafeInteger(budget) || budget < lanes)
        throw new RangeError('Invalid emitter capacity or shadow ray budget');
    let pitch = Math.max(1, Math.ceil(Math.sqrt(width * height * lanes / budget)));
    while (Math.ceil(width / pitch) * Math.ceil(height / pitch) * lanes > budget) pitch++;
    const w = Math.ceil(width / pitch), h = Math.ceil(height / pitch);
    return { pitch, w, h, maxRays: w * h * lanes };
}

export class EmitterTable {
    readonly values = new Float32Array(TABLE_BYTES / 4);
    readonly words = new Uint32Array(this.values.buffer);
    readonly slots = new Set<number>();
    triangles = new Float32Array(12);
    triangleCount = 0;
    candidateCount = 0;
    private readonly strata = new Float32Array(128 * 12);
    skipped = 0;

    // One contiguous CDF per instance. The proposal is uniform per unit area,
    // even with nonuniform scale, different tessellation or moving vertices.
    private mesh(light: MeshEmitter, base: number) {
        const { positions, indices } = light;
        const count = indices?.length ?? positions.length / 3;
        if (!Number.isSafeInteger(count) || count % 3 || positions.length % 3) throw new RangeError('Expected complete emitter triangles');
        const start = this.candidateCount;
        const required = (start + count / 3) * 12;
        if (required > this.triangles.length) {
            const next = new Float32Array(Math.max(required, this.triangles.length * 2));
            next.set(this.triangles);
            this.triangles = next;
        }
        const data = this.triangles;
        let area = 0, x = 0, y = 0, z = 0;
        for (let t = 0; t < count; t += 3) {
            const at = this.candidateCount * 12;
            for (let k = 0; k < 3; k++) {
                const i = indices ? indices[t + k] : t + k;
                if (!Number.isInteger(i) || i < 0 || 3 * i + 2 >= positions.length) throw new RangeError('Invalid emitter index');
                for (let j = 0; j < 3; j++) data[at + k * 4 + j] = positions[3 * i + j];
            }
            const ax = data[at], ay = data[at + 1], az = data[at + 2];
            const bx = data[at + 4] - ax, by = data[at + 5] - ay, bz = data[at + 6] - az;
            const cx = data[at + 8] - ax, cy = data[at + 9] - ay, cz = data[at + 10] - az;
            const a = Math.hypot(by * cz - bz * cy, bz * cx - bx * cz, bx * cy - by * cx) * 0.5;
            if (!Number.isFinite(a)) throw new RangeError('Invalid emitter vertex');
            if (a < 1e-12) continue;
            area += a;
            data[at + 3] = area;
            x += a * (ax + (bx + cx) / 3);
            y += a * (ay + (by + cy) / 3);
            z += a * (az + (bz + cz) / 3);
            data[at + 7] = 1;
            data[at + 11] = a;
            this.candidateCount++;
        }
        if (!area) return false;
        this.words[base + 1] = start;
        const faces = this.candidateCount - start;
        this.triangleCount += faces;
        // All receivers use the same stratification, so do this once on the
        // CPU. A large mesh costs at most 128 face tests per receiver. Each
        // representative has the area of its stratum, even if chosen twice.
        const limit = this.strata.length / 12;
        if (faces > limit) {
            const step = area / limit;
            let face = start;
            for (let i = 0; i < limit; i++) {
                const draw = (i + ((pcgHash(i) & 65535) + 0.5) / 65536) * step;
                while (face < this.candidateCount - 1 && data[12 * face + 3] <= draw) face++;
                const at = 12 * face;
                this.strata.set(data.subarray(at, at + 12), 12 * i);
                this.strata[12 * i + 7] = step / data[at + 11];
            }
            data.set(this.strata, 12 * start);
            this.candidateCount = start + limit;
        }
        this.words[base + 2] = this.candidateCount - start;
        this.values.set([x / area, y / area, z / area, Math.sqrt(area / Math.PI)], base + 4);
        // Unlike the equal-area radius, this encloses the actual candidate
        // geometry, including long thin lights. Bound from the packed center.
        let extent2 = 0;
        for (let at = 12 * start; at < 12 * this.candidateCount; at += 4) {
            const dx = data[at] - this.values[base + 4];
            const dy = data[at + 1] - this.values[base + 5];
            const dz = data[at + 2] - this.values[base + 6];
            extent2 = Math.max(extent2, dx * dx + dy * dy + dz * dz);
        }
        this.values[base + 3] = Math.sqrt(extent2) * 1.00001 + 1e-6;
        this.values[base + 11] = area;
        return true;
    }

    pack(sources: readonly DirectEmitter[], capacity: number, maxTriangles: number) {
        this.slots.clear();
        this.triangleCount = this.candidateCount = this.skipped = 0;
        this.values.fill(0);
        for (const source of sources) {
            const { instance, radiance } = source;
            if (!Number.isInteger(instance) || instance < 0 || instance >= 0xffffffff || this.slots.has(instance)) throw new RangeError('Invalid or duplicate emitter instance');
            if (this.slots.size >= capacity) { this.skipped++; continue; }
            const base = 4 + 12 * this.slots.size;
            if ('positions' in source) {
                const count = source.indices?.length ?? source.positions.length / 3;
                if (this.triangleCount + count / 3 > maxTriangles || !this.mesh(source, base)) { this.skipped++; continue; }
            } else {
                this.values.set(source.center, base + 4);
                this.values[base + 7] = source.radius;
            }
            this.values.set(radiance, base + 8);
            if (this.values[base + 7] <= 0 || !this.values.subarray(base + 4, base + 12).every(Number.isFinite) || radiance.some(x => x < 0))
                throw new RangeError('Invalid emitter geometry or radiance');
            this.words[base] = instance + 1;
            this.slots.add(instance);
        }
        this.words[0] = this.slots.size;
    }
}
