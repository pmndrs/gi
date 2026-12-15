/**
 * Ray generation in WGSL: the paper's Algorithm 3 (section 5.1).
 *
 * Every ray is drawn from the R2 sequence, and it matters which part of the
 * sequence each probe draws from. Any contiguous run of R2 covers the sphere
 * evenly, so a probe that draws a run gets evenly spread rays. Algorithm 3
 * goes further: the probes inside one probe of the next cascade get runs
 * that follow each other, so that probe's rays are one run too, and so on up
 * to the last cascade. The last cascade has 2,048 directions a probe, and
 * only evenly spread rays fill them (Fig. 9).
 *
 * The passes, in the order `rays.ts` runs them:
 * 1. zero every probe's ray count;
 * 2. count the frame's rays per first-cascade probe (lines 4-6);
 * 3. add each cascade's counts into the probes of the next (lines 7-9);
 * 4. from the last cascade down, give every probe the start of its run: a
 *    probe splits its run among the probes inside it (lines 10-20);
 * 5. each ray takes the next place in its probe's run and gets its
 *    direction from it (lines 21-28).
 *
 * One line differs from the paper's pseudocode. Line 26 maps a place's point
 * to a direction on the whole sphere (`DecodeDir`), and line 27 flips the
 * ones that point into the surface. Two points of the sequence then give
 * the same ray. We map the point to a line instead (`projectLine()` in
 * `directions.ts`; `project_line` in Chandra, `trace.rs:178`),
 * so every point gives a different ray. Measured on `rc-split-rays`' floor,
 * one frame fills 77% of a last-cascade probe's directions this way and 73%
 * with the pseudocode's mapping (random directions: 61%).
 */

import { BLOCK_PLACE_SALT } from '../ray-grid.ts';
import { SPLIT_RC_RESULT_WGSL, type SplitRcRayPlacement } from '../transport.ts';
import { wgslFloat } from './math.ts';
import { splitRcPassWgsl, splitRcScreenWgsl } from './probes.ts';

/** The bind groups of the ray passes. Group 0 is the probe storage in every Split RC pass. */
export const RAY_GROUP = { probes: 0, pass: 1, rays: 2, screen: 3 } as const;

/** Bindings of the group with the ray passes' own data. */
export const RAY_GROUP_BINDING = { grid: 0, probeRays: 1, runCursor: 2, rays: 3, lanes: 4 } as const;

/** Bytes of the ray grid constants (`SplitRcRayGrid`), and the byte offsets of its fields. */
export const RAY_GRID_BYTES = 16;
export const RAY_GRID_OFFSET = { stride: 0, columns: 4, lanes: 8, tracedLanes: 12 } as const;

/**
 * The ray grid's constants in WGSL (RAY_GRID_BYTES, RAY_GRID_OFFSET), for the ray passes and the
 * network's training rays (`wgsl/hit-samples.ts`).
 */
export const SPLIT_RC_RAY_GRID_WGSL = /* wgsl */ `
// Which pixels trace: the screen in blocks of stride x stride pixels, one ray lane a block.
struct SplitRcRayGrid {
    // Pixels along each side of a block. 1 is the paper's one ray a pixel.
    stride: u32,
    // Blocks across the screen.
    columns: u32,
    // Blocks in all: the screen's ray lanes, the ones deposited.
    lanes: u32,
    // The lanes traced: the screen's, then the training rays from hits behind them (hitSamples, for the
    // bounce sources 'network' and 'hit-grid', wgsl/hit-samples.ts). Equal to lanes without.
    tracedLanes: u32,
}
`;

/** Bytes of a probe's ray record (`SplitRcProbeRays`), and the word offsets of its fields. */
export const PROBE_RAYS_BYTES = 12;
export const PROBE_RAYS_WORD = { count: 0, offset: 1, next: 2 } as const;

/**
 * Bytes of a ray (`SplitRcRay`), and the float offsets of its fields. On the separate passes the
 * rays are packed this far apart in a buffer of their own (the layout the stand-alone transport's
 * tracer needed until pmndrs/gi#129), and the platform transport reads them so.
 */
export const RAY_BYTES = 32;
export const RAY_FLOAT = { origin: 0, tMin: 3, direction: 4, tMax: 7 } as const;

/** A probe's run start before a probe of the next cascade, or the probe itself, has set it. */
export const NO_RUN = 0xffffffff;

/** A lane's source pixel when the lane has no ray this frame. */
export const NO_RAY = 0xffffffff;

/**
 * A ray starts this share of its level's first-cascade spacing in front of
 * its surface, so that rounding can't put its start behind the surface. The
 * paper spawns rays from the surface point and gives no offset. Chandra
 * moves each coordinate by 65,536 steps of its own float (`offset_ray`),
 * which is 0.4 to 0.8% of the coordinate's size: 4 to 8 mm a metre from the
 * world's origin, more farther out. This number is the Three.js port's: it
 * depends on the distance to the camera instead of to the origin, and is
 * 3 mm at the default spacing near the camera. Neither is measured against
 * the other.
 */
export const RAY_ORIGIN_OFFSET = 0.05;

/** Far end of every ray. The last cascade's interval has no end (section 3.2.1), so a ray runs until it hits. */
export const RAY_UNBOUNDED = 1e30;

/** Threads along each side of a workgroup of the passes that run once a ray lane. */
export const LANE_WORKGROUP_SIDE = 8;

/** Threads a workgroup of the passes that run once a probe slot. */
export const RAY_SLOT_WORKGROUP_SIZE = 64;

/** A ray as the buffers hold it, for every pass that reads or writes rays. */
export const SPLIT_RC_RAY_WGSL = /* wgsl */ `
// A ray as the transport takes it: two vec4f.
struct SplitRcRay {
    origin: vec3f,
    tMin: f32,
    direction: vec3f,
    // 0 for a lane without a ray.
    tMax: f32,
}

// A lane's source pixel when the lane has no ray this frame.
const SPLIT_RC_NO_RAY = ${NO_RAY}u;
`;

/** Where a pass binds the lanes' records, and the rays when they are a buffer of their own. */
export interface SplitRcLaneBindings {
    group: number;
    /** The binding of the rays' own buffer. Needed only on the 'own-buffer' placement: 'in-lanes' has none. */
    rays?: number;
    lanes: number;
    /** 'read_write' for a pass that writes rays or records; only then is `splitRcSetLaneRay` declared. */
    access: 'read' | 'read_write';
}

/**
 * The lanes' bindings, `rays` and `lanes`, and the two functions every pass
 * reaches a lane's ray through: `splitRcLaneRay(lane)` and, for a pass that
 * may write, `splitRcSetLaneRay(lane, ray)`. This is the only WGSL that
 * differs between the placements (`SplitRcRayPlacement` in `transport.ts`):
 * a pass reads a lane's source and result as `lanes[lane].source` and
 * `lanes[lane].result` on either. Needs `SPLIT_RC_RAY_WGSL` and
 * `SPLIT_RC_RESULT_WGSL` before it.
 */
export function splitRcLaneBindingsWgsl(placement: SplitRcRayPlacement, bindings: SplitRcLaneBindings): string {
    const { group, access } = bindings;
    if (placement === 'own-buffer') {
        if (bindings.rays === undefined) throw new Error("Split RC: the 'own-buffer' placement binds the rays, and no binding was given for them");
        const setter =
            access === 'read_write'
                ? /* wgsl */ `
fn splitRcSetLaneRay(lane: u32, ray: SplitRcRay) {
    rays[lane] = ray;
}`
                : '';
        return /* wgsl */ `
// One ray a lane, packed 32 bytes apart, as a transport traces them.
@group(${group}) @binding(${bindings.rays}) var<storage, ${access}> rays: array<SplitRcRay>;
// One record a lane: where its ray starts from, and what the transport found for it.
@group(${group}) @binding(${bindings.lanes}) var<storage, ${access}> lanes: array<SplitRcLane>;

fn splitRcLaneRay(lane: u32) -> SplitRcRay {
    return rays[lane];
}
${setter}
`;
    }
    const setter =
        access === 'read_write'
            ? /* wgsl */ `
fn splitRcSetLaneRay(lane: u32, ray: SplitRcRay) {
    lanes[lane].ray = SplitRcStoredRay(splitRcStoredVector(ray.origin), ray.tMin, splitRcStoredVector(ray.direction), ray.tMax);
}`
            : '';
    return /* wgsl */ `
// A ray as a lane's record holds it (STORED_RAY_BYTES in transport.ts): SplitRcRay's fields in
// the same order, each vector as three floats, so the record stays 4-byte aligned (68 bytes, not 80).
struct SplitRcStoredRay {
    origin: array<f32, 3>,
    tMin: f32,
    direction: array<f32, 3>,
    // 0 for a lane without a ray.
    tMax: f32,
}

// One ray lane's record with its ray inside (LANE_WITH_RAY_BYTES, LANE_WITH_RAY_WORD in
// transport.ts): SplitRcLane's fields where SplitRcLane has them, then the ray. Only the fused
// trace-and-deposit kernel traces these, so no ray buffer is needed.
struct SplitRcLaneWithRay {
    result: SplitRcStoredResult,
    source: u32,
    ray: SplitRcStoredRay,
}

// One record a lane: its ray, where the ray starts from, and what it found.
@group(${group}) @binding(${bindings.lanes}) var<storage, ${access}> lanes: array<SplitRcLaneWithRay>;

fn splitRcLaneRay(lane: u32) -> SplitRcRay {
    let stored = lanes[lane].ray;
    return SplitRcRay(splitRcVectorOf(stored.origin), stored.tMin, splitRcVectorOf(stored.direction), stored.tMax);
}
${setter}
`;
}

/** The ray passes. Needs the store's shader head (math, layout, probe storage in group 0) before it. */
export function splitRcRayPassesWgsl(placement: SplitRcRayPlacement): string {
    return /* wgsl */ `
${splitRcPassWgsl(RAY_GROUP.pass)}
${splitRcScreenWgsl(RAY_GROUP.screen)}
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_RESULT_WGSL}

${SPLIT_RC_RAY_GRID_WGSL}

// What the frame's rays mean for one probe, of any cascade.
struct SplitRcProbeRays {
    // Rays of this frame that start in the probe's cell.
    count: atomic<u32>,
    // Where the probe's run of the R2 sequence starts.
    offset: u32,
    // First-cascade probes only: how many of the run's places rays have taken so far.
    next: atomic<u32>,
}

const NO_RUN = ${NO_RUN}u;
const RAY_ORIGIN_OFFSET = ${wgslFloat(RAY_ORIGIN_OFFSET)};
const RAY_UNBOUNDED = ${wgslFloat(RAY_UNBOUNDED)};

@group(${RAY_GROUP.rays}) @binding(${RAY_GROUP_BINDING.grid}) var<uniform> rayGrid: SplitRcRayGrid;
// One record a probe slot, in the order of the probe records.
@group(${RAY_GROUP.rays}) @binding(${RAY_GROUP_BINDING.probeRays}) var<storage, read_write> probeRays: array<SplitRcProbeRays>;
// The next unused place of the R2 sequence this frame. Starts at 0 every frame; the frame's jitter moves the whole sequence.
@group(${RAY_GROUP.rays}) @binding(${RAY_GROUP_BINDING.runCursor}) var<storage, read_write> runCursor: atomic<u32>;
// One ray a lane, for the transport, and one record a lane. These passes write the ray and the
// record's source: the pixel the lane's ray starts from (y × screen width + x), or SPLIT_RC_NO_RAY.
// The deposit reads the ray's surface from it.
${splitRcLaneBindingsWgsl(placement, { group: RAY_GROUP.rays, rays: RAY_GROUP_BINDING.rays, lanes: RAY_GROUP_BINDING.lanes, access: 'read_write' })}

// The pixel a lane's block traces from this frame (tracedPixel() in ray-grid.ts). It may lie off
// the screen for a block that hangs over the edge.
fn tracedPixel(lane: u32) -> vec2u {
    let block = vec2u(lane % rayGrid.columns, lane / rayGrid.columns);
    let start = splitRcUnitFraction(splitRcPcg3d(vec3u(lane, ${BLOCK_PLACE_SALT[0]}u, ${BLOCK_PLACE_SALT[1]}u)).xy);
    let place = fract(start + splitRcR2Point(splitRcFrame.frame));
    let within = min(vec2u(place * f32(rayGrid.stride)), vec2u(rayGrid.stride - 1u));
    return block * rayGrid.stride + within;
}

// The ray a lane traces this frame: where it starts, and the first-cascade probe whose run it draws from.
struct LaneRay {
    // False when the lane has no ray: its pixel is off the screen or background, lies beyond the
    // last level of detail, or has no probe (the first cascade's pool or table was full).
    valid: bool,
    pixel: vec2u,
    surface: SplitRcSurface,
    level: i32,
    // The slot of the first-cascade probe of the surface's cell, in the ray's level.
    slot: u32,
}

// Counting and generating both go through here, so a ray is drawn from the probe it was counted in.
fn laneRay(lane: u32) -> LaneRay {
    var ray: LaneRay;
    ray.valid = false;
    ray.pixel = tracedPixel(lane);
    ray.surface = splitRcPixelSurface(ray.pixel);
    if (!ray.surface.valid) {
        return ray;
    }
    // A pixel that blends two levels of detail draws its ray in the finer one (rayLevel() in
    // cells.ts). The deposit puts the ray into the probes of both.
    ray.level = splitRcRayLevel(splitRcLevelsOf(ray.surface.position, splitRcFrame.camera, splitRcLevelBias()));
    if (ray.level < 0) {
        return ray;
    }
    let cell = splitRcSurfaceCell(ray.surface.position, ray.surface.normal, ray.level, 0u);
    ray.slot = splitRcLookup(0u, splitRcKeyOf(cell, ray.level));
    ray.valid = ray.slot != SPLIT_RC_NO_SLOT;
    return ray;
}

// The lane of a thread of a pass that runs once a lane, or SPLIT_RC_NO_RAY past the last lane.
fn laneOf(id: vec3u) -> u32 {
    let lane = id.y * rayGrid.columns + id.x;
    return select(lane, SPLIT_RC_NO_RAY, id.x >= rayGrid.columns || lane >= rayGrid.lanes);
}

// 1. A new frame: no probe has rays or a run yet. One thread a probe slot, of all cascades.
@compute @workgroup_size(${RAY_SLOT_WORKGROUP_SIZE})
fn clearProbeRays(@builtin(global_invocation_id) id: vec3u) {
    if (id.x == 0u) {
        atomicStore(&runCursor, 0u);
    }
    if (id.x >= arrayLength(&probeRays)) {
        return;
    }
    atomicStore(&probeRays[id.x].count, 0u);
    probeRays[id.x].offset = NO_RUN;
    atomicStore(&probeRays[id.x].next, 0u);
}

// 2. Counts each ray in the first-cascade probe of its surface (Algorithm 3, lines 4-6).
@compute @workgroup_size(${LANE_WORKGROUP_SIDE}, ${LANE_WORKGROUP_SIDE})
fn countRays(@builtin(global_invocation_id) id: vec3u) {
    let lane = laneOf(id);
    if (lane == SPLIT_RC_NO_RAY) {
        return;
    }
    let ray = laneRay(lane);
    if (ray.valid) {
        atomicAdd(&probeRays[splitRcProbeIndex(0u, ray.slot)].count, 1u);
    }
}

// 3, for cascades above the first, bottom up: every probe of the cascade below adds its rays to
// the probe of the cell around it (lines 7-9). One thread a slot of the cascade below.
@compute @workgroup_size(${RAY_SLOT_WORKGROUP_SIZE})
fn sumRaysIntoParents(@builtin(global_invocation_id) id: vec3u) {
    let cascade = splitRcPass.cascade;
    if (cascade == 0u) {
        return;
    }
    let finer = cascade - 1u;
    let slot = id.x;
    if (slot >= SPLIT_RC_CAPACITY[finer] || !splitRcIsAlive(finer, slot)) {
        return;
    }
    let index = splitRcProbeIndex(finer, slot);
    let count = atomicLoad(&probeRays[index].count);
    if (count == 0u) {
        return;
    }
    let parent = splitRcLookup(cascade, splitRcKeyOf(splitRcParentCell(splitRcProbeCell(index)), splitRcProbeLevel(index)));
    if (parent != SPLIT_RC_NO_SLOT) {
        atomicAdd(&probeRays[splitRcProbeIndex(cascade, parent)].count, count);
    }
}

// 4, for every cascade, top down: a probe takes its run, and splits it among the up to eight probes
// of the cascade below inside its cell, one after another (lines 10-20). One thread a slot.
//
// A probe of the last cascade has no probe around it, so it takes the next unused part of the
// sequence. So does a probe of a lower cascade whose surrounding probe is missing because that
// cascade's pool was full: its own rays are still one run. Only this thread writes the probe's run
// and those of the probes inside it, since every probe is inside one cell.
@compute @workgroup_size(${RAY_SLOT_WORKGROUP_SIZE})
fn assignRuns(@builtin(global_invocation_id) id: vec3u) {
    let cascade = splitRcPass.cascade;
    let slot = id.x;
    if (slot >= SPLIT_RC_CAPACITY[cascade] || !splitRcIsAlive(cascade, slot)) {
        return;
    }
    let index = splitRcProbeIndex(cascade, slot);
    var offset = probeRays[index].offset;
    if (offset == NO_RUN) {
        offset = atomicAdd(&runCursor, atomicLoad(&probeRays[index].count));
        probeRays[index].offset = offset;
    }
    if (cascade == 0u) {
        return;
    }
    let finer = cascade - 1u;
    let cell = splitRcProbeCell(index);
    let level = splitRcProbeLevel(index);
    for (var corner = 0u; corner < 8u; corner++) {
        let inside = cell * 2 + vec3i(vec3u(corner, corner >> 1u, corner >> 2u) & vec3u(1u));
        let child = splitRcLookup(finer, splitRcKeyOf(inside, level));
        if (child == SPLIT_RC_NO_SLOT) {
            continue;
        }
        let childIndex = splitRcProbeIndex(finer, child);
        probeRays[childIndex].offset = offset;
        offset += atomicLoad(&probeRays[childIndex].count);
    }
}

// 5. Every ray takes the next place of its probe's run, and its direction from that place of the
// R2 sequence, moved by the frame's jitter and flipped to the surface's side (lines 21-28).
@compute @workgroup_size(${LANE_WORKGROUP_SIDE}, ${LANE_WORKGROUP_SIDE})
fn generateRays(@builtin(global_invocation_id) id: vec3u) {
    let lane = laneOf(id);
    if (lane == SPLIT_RC_NO_RAY) {
        return;
    }
    let ray = laneRay(lane);
    if (!ray.valid) {
        // A direction of unit length and no reach: the transport has nothing to trace.
        splitRcSetLaneRay(lane, SplitRcRay(vec3f(0.0), 0.0, vec3f(0.0, 1.0, 0.0), 0.0));
        lanes[lane].source = SPLIT_RC_NO_RAY;
        return;
    }
    let index = splitRcProbeIndex(0u, ray.slot);
    let place = probeRays[index].offset + atomicAdd(&probeRays[index].next, 1u);
    let line = splitRcProjectLine(splitRcRayPoint(place, splitRcFrame.jitter));
    let direction = splitRcFaceForward(line, ray.surface.normal);
    let origin = ray.surface.position + ray.surface.normal * (splitRcProbeSpacing(ray.level, 0u) * RAY_ORIGIN_OFFSET);
    splitRcSetLaneRay(lane, SplitRcRay(origin, 0.0, direction, RAY_UNBOUNDED));
    lanes[lane].source = ray.pixel.y * textureDimensions(splitRcWorldPosition).x + ray.pixel.x;
}
`;
}
