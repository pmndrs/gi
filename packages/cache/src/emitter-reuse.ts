import type { SceneChanges } from '@pmndrs/gi-core/platform/contract/scene-copy';
import { MAX_LIGHTS, TABLE_BYTES, type EmitterTable } from './emitter-table.ts';

const MAX_BOXES = 64;
const BOX_BASE = 4 + 4 * MAX_LIGHTS;
const CENTER_BASE = BOX_BASE + 8 * MAX_BOXES;
export const REUSE_BYTES = (CENTER_BASE + 4 * MAX_LIGHTS) * 4;

export const REUSE_WGSL = /* wgsl */ `
struct RcBlockerChange {
    lo: vec3f,
    mover: u32,
    hi: vec3f,
    padding: u32,
}
struct RcReuse {
    // Exact lane mask, changed box count, shape-compatible lane mask, new sphere lanes.
    flags: vec4u,
    halfSize: array<vec4f, ${MAX_LIGHTS}>,
    boxes: array<RcBlockerChange, ${MAX_BOXES}>,
    previousCenter: array<vec4f, ${MAX_LIGHTS}>,
}
@group(1) @binding(7) var<uniform> rcReuse: RcReuse;

// The caller must also validate receiver, normal and sample identity.
// For moving spheres this tests the current path only. Temporal decimation
// remains approximate even if no other object moved across this path.
fn rcEmitterPathClear(lane: u32, p: vec3f, center: vec3f, halfSize: vec3f) -> bool {
    if ((rcReuse.flags.z & (1u << lane)) == 0u) { return false; }
    if (rcReuse.flags.y == 0u) { return true; }
    let low = min(p, center - halfSize);
    let high = max(p, center + halfSize);
    let ray = center - p;
    let ad = abs(ray);
    for (var i = 0u; i < rcReuse.flags.y; i++) {
        let box = rcReuse.boxes[i];
        if (box.mover == emitters.lights[lane].info.x) { continue; }
        if (any(low > box.hi) || any(high < box.lo)) { continue; }
        // Segment vs padded box. Test the
        // three separating axes perpendicular to the ray without division.
        let offset = (p - box.lo) + (center - box.hi);
        let extent = (box.hi - box.lo) + 2.0 * halfSize;
        if (all(abs(cross(ray, offset)) <= ad.yzx * extent.zxy + ad.zxy * extent.yzx)) { return false; }
    }
    return true;
}

fn rcCanReuseEmitter(lane: u32, p: vec3f, endpoint: vec3f, exactRay: bool) -> bool {
    if ((rcReuse.flags.x & (1u << lane)) == 0u) { return false; }
    // For a deterministic sample the cached endpoint is enough. Cover
    // rounding of the ray construction as well as the CPU box padding.
    let pad = 1e-5 * max(vec3f(1), max(abs(p), abs(endpoint)));
    return rcEmitterPathClear(lane, p, endpoint, select(rcReuse.halfSize[lane].xyz, pad, exactRay));
}
`;

/** Compare the packed samples, not source references (arrays can mutate).
 * The masks are in dispatch lane order, so reordered lights cannot alias.
 * Pass the original frame changes before extracting any GI motion regions. */
export class EmitterReuse {
    private readonly data = new Uint32Array(REUSE_BYTES / 4);
    private readonly floats = new Float32Array(this.data.buffer);
    private readonly previous = new Uint32Array(TABLE_BYTES / 4);
    private triangles = new Float32Array(0);
    private readonly movers = new Map<number, number>();
    private last = NaN;

    get mask() { return this.data[0]; }
    get boxCount() { return this.data[1]; }

    reset() {
        this.last = NaN;
        this.data.fill(0, 0, 4);
    }

    private blockers(changes: SceneChanges) {
        this.movers.clear();
        let count = 0;
        for (const region of changes.regions) {
            if (region.reason === 'light') continue;
            // Merge both ends of a move. Never exempt a material edit,
            // creation, deletion or unattributed geometry change.
            const mover = region.reason === 'geometry' && region.moved !== undefined && region.instance !== undefined ? region.instance + 1 : 0;
            const old = mover ? this.movers.get(mover) : undefined;
            const at = old ?? BOX_BASE + 8 * count++;
            if (count > MAX_BOXES) return false;
            if (mover) this.movers.set(mover, at);
            this.data[at + 3] = mover;
            const { min, max } = region.bounds;
            for (let axis = 0; axis < 3; axis++) {
                const i = at + axis;
                const lo = min[axis], hi = max[axis];
                if (!(lo <= hi)) return false;
                const pad = 1e-5 * Math.max(1, Math.abs(lo), Math.abs(hi));
                this.floats[i] = old === undefined ? lo - pad : Math.min(this.floats[i], lo - pad);
                this.floats[i + 4] = old === undefined ? hi + pad : Math.max(this.floats[i + 4], hi + pad);
                if (!Number.isFinite(this.floats[i]) || !Number.isFinite(this.floats[i + 4])) return false;
            }
        }
        this.data[1] = count;
        return true;
    }

    pack(table: EmitterTable, changes: SceneChanges, frame: number, arrival = false): Uint32Array<ArrayBuffer> {
        this.data.fill(0, 0, 4);
        // Only explicit opaque spheres have an analytic shadow segment.
        // Keep this independent of reuse eligibility (e.g. a topology change).
        if (arrival && frame === this.last + 1) {
            for (const region of changes.regions) {
                if (region.reason !== 'geometry' || region.instance === undefined || region.moved !== undefined) continue;
                for (let lane = 0; lane < table.words[0]; lane++) {
                    const base = 4 + 12 * lane;
                    if (table.words[base] === region.instance + 1 && table.words[base + 2] === 0)
                        this.data[3] |= 1 << lane;
                }
            }
        }
        const valid = frame === this.last + 1 && !changes.global.length && !changes.lightsOverflowed && this.blockers(changes);
        const { words, values, triangles } = table;
        for (let lane = 0; valid && lane < words[0]; lane++) {
            const base = 4 + 12 * lane;
            const out = 4 + 4 * lane;
            const faces = words[base + 2];
            // Compare everything except RGB and translation. For meshes,
            // check the actual world-space samples too, including weights.
            let same = true;
            for (const k of [0, 1, 2, 3, 7, 11]) if (words[base + k] !== this.previous[base + k]) same = false;
            if (!same) continue;
            this.floats.fill(faces ? 0 : values[base + 7], out, out + 3);
            const start = 12 * words[base + 1];
            for (let j = start; same && j < start + 12 * faces; j++) {
                if (triangles[j] !== this.triangles[j]) same = false;
                const axis = j % 4;
                if (axis < 3) this.floats[out + axis] = Math.max(this.floats[out + axis], Math.abs(triangles[j] - values[base + 4 + axis]));
            }
            if (!same) continue;
            const stationary = [4, 5, 6].every(k => words[base + k] === this.previous[base + k]);
            if (stationary) this.data[0] |= 1 << lane;
            if (stationary || !faces) this.data[2] |= 1 << lane;
        }
        // Even when the host forces a retrace, keep the temporal filter's
        // center history. This replaces a duplicate vec3 per shadow sample.
        for (let lane = 0; lane < words[0]; lane++) {
            const start = 8 + 12 * lane;
            this.data.set(this.previous.subarray(start, start + 3), CENTER_BASE + 4 * lane);
        }
        this.last = frame;
        this.previous.set(words);
        const n = 12 * table.candidateCount;
        if (n > this.triangles.length) this.triangles = new Float32Array(n);
        if (n) this.triangles.set(triangles.subarray(0, n));
        return this.data;
    }
}
