/**
 * WGSL for the `rays` query backend: `giTraceClosest` and `giTraceAny` over
 * the two-level BVH, plus a batch kernel that traces a buffer of rays.
 *
 * The walk itself is `@pmndrs/bvh`'s (`traceModuleWgsl`; sibling migration
 * step C, pmndrs/gi#97, docs/internal/plans/sibling-migration.md). gi's own copy of it,
 * the pre-split code that package grew from, is gone. What stays here is gi's
 * *platform contract* (contract/queries.ts): the `GiRay` and `GiHit` types and
 * the two functions techniques call, as thin wrappers over `bvhTraceClosest`
 * and `bvhTraceAny`, and the walk's triangle filter, `bvhTrianglePasses`,
 * which asks gi's material test (`giMaterialPasses`, material-test-wgsl.ts).
 *
 * How the walk works (one loop and one stack for both levels, object-space
 * rays that keep `t` in world units, the watertight triangle test, far-first
 * any-hit) is documented with it, in `@pmndrs/bvh` (docs/internals/design/trace.md
 * there; docs/internal/design/trace.md here keeps gi's measurements).
 *
 * The walk is compiled with {@link TRACE_WALK_OPTIONS}: 64-byte f32 nodes, the
 * format gi's builders write, and ray masks compiled out. Quantized nodes and
 * masks are step E's measured levers (pmndrs/gi#99), not defaults taken here.
 */

import { traceModuleWgsl as bvhTraceModuleWgsl, type TraceModuleOptions } from '@pmndrs/bvh';
import type { BindingSlot, ModuleBindingEntry } from '../contract/wgsl.ts';
import { NO_MATERIALS_WGSL } from './material-test-wgsl.ts';

/** `GPUShaderStage.COMPUTE`. The global does not exist in Node, where the tests import this file. */
const SHADER_STAGE_COMPUTE = 0x4;

/** Bindings the trace module declares, in order. All are read-only storage buffers. */
export const TRACE_MODULE_ENTRIES: readonly ModuleBindingEntry[] = [
    // BVH nodes of every mesh.
    { visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
    // Triangles of every mesh, in tree order.
    { visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
    // Top level: header, instance records, top-level nodes.
    { visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
];

/**
 * How gi compiles `@pmndrs/bvh`'s walk, in one place so the bench's copies of
 * the walk (tools/gpu/pages/trace-bench) compile the same one.
 *
 * - `nodeFormat: 'f32'`: gi's trees are 64-byte f32 nodes (layout.ts). The
 *   package's default is 32-byte quantized nodes, which would read gi's
 *   buffers wrongly.
 * - `rayMasks: false`: no mask test in the walk, and instance masks are
 *   ignored. Since step D the top level's records carry every ray's mask
 *   (bits 8-15 all ones: the instance source in ray-queries.ts and the CPU
 *   top level both write it), so a masked walk would see every instance;
 *   masks stay off until a technique uses them (step E).
 * - `triangleFilter: null`: the filter is gi's, {@link TRIANGLE_FILTER_WGSL}.
 */
export const TRACE_WALK_OPTIONS = {
    nodeFormat: 'f32',
    rayMasks: false,
    triangleFilter: null,
} as const satisfies TraceModuleOptions;

/**
 * Step E's measured levers on the walk and the trees it reads (pmndrs/gi#99,
 * DECISIONS 2026-12-01). Each is off by default, and with every one off the
 * walk's text is exactly {@link TRACE_WALK_OPTIONS}' (wgsl.test.ts checks it).
 * Read once, when the platform is made: they change the walk's text and the
 * trees' format. Tools-facing (`GIPlatformImplOptions.traceLevers`) until
 * Dennis picks defaults from the RTX and M5 numbers.
 */
export interface TraceLevers {
    /**
     * The package's 32-byte quantized mesh nodes (`nodeFormat: 'quantized'`,
     * its own default) for the trees and the walk, instead of 64-byte f32
     * nodes. Half the node memory; the walk decodes each node's planes
     * against a frame read once per instance entered. Quantized boxes only
     * grow, so the hits are the same.
     */
    readonly quantizedNodes?: boolean;
    /**
     * Ray masks compiled into the walk (`rayMasks: true`): the instance mask
     * test on every instance entered. gi's records all carry every ray's mask
     * and `giTraceClosest` / `giTraceAny` trace with all ones, so nothing is
     * skipped: this measures what the feature costs before anyone uses it.
     */
    readonly rayMasks?: boolean;
    /**
     * Merged static instances (#53; `@pmndrs/bvh`'s `mergeStaticInstances`):
     * instances marked static (`InstanceDescriptor.static`) whose mesh has no
     * other instance are merged into world-space groups, one tree each, so a
     * ray leaving a surface walks one tree instead of entering every
     * overlapping instance box. A merged hit names its source instance and
     * its triangle in that instance's mesh, so the hits are the same. The
     * walk's text doesn't change (it always reads merged records); only the
     * trees do.
     */
    readonly mergedStatics?: boolean;
}

/** The walk's options for these levers: {@link TRACE_WALK_OPTIONS} with each lever that is on applied. */
export function traceWalkOptions(levers: TraceLevers = {}): TraceModuleOptions {
    return {
        ...TRACE_WALK_OPTIONS,
        ...(levers.quantizedNodes === true ? { nodeFormat: 'quantized' as const } : {}),
        ...(levers.rayMasks === true ? { rayMasks: true } : {}),
    };
}

/**
 * gi's side of the trace module: the contract types, the two contract
 * functions and the walk's triangle filter.
 *
 * `GiRay` is `BvhRay` under gi's name (the same four fields in the same
 * order, 32 bytes), so a ray goes to the walk without a copy. `GiHit` is its
 * own struct: `BvhHit` also carries the hit's material and normal, which gi
 * reads from its scene copy instead (`giSurfaceAt`), and techniques build a
 * `GiHit` from stored hits with its five fields.
 *
 * The filter: the walk asks it only about triangles whose flag bit 0 is set
 * (gi's flags kernel sets it, triangle-flags.ts), and a ray that passes
 * records nothing, so what lies behind the triangle is still found.
 * `giMaterialPasses` comes from elsewhere in the kernel: the material test
 * module over the scene copy, or `NO_MATERIALS_WGSL`.
 */
const TRIANGLE_FILTER_WGSL = /* wgsl */ `
// ---- gi's triangle filter: the material decides (trace/material-test-wgsl.ts) ----
fn bvhTrianglePasses(candidate: BvhCandidate) -> bool {
    return giMaterialPasses(candidate.instance, candidate.triangle, candidate.barycentrics, candidate.frontFace);
}
`;

const CONTRACT_WGSL = /* wgsl */ `
// ---- Contract types (see docs/api/platform.md) ------------------------------

// origin: vec3f, tMin: f32, direction: vec3f (normalized), tMax: f32.
alias GiRay = BvhRay;

struct GiHit {
    t: f32,              // distance along the ray; negative means no hit
    instance: u32,       // platform instance index
    triangle: u32,       // triangle index within the instance's mesh
    barycentrics: vec2f, // weights of vertices 1 and 2
    frontFace: bool,     // true on the side the mesh was authored as front (also when mirrored)
}

// Nearest hit, honouring see-through, single-sided and cutout materials (M4).
fn giTraceClosest(ray: GiRay) -> GiHit {
    let hit = bvhTraceClosest(ray);
    return GiHit(hit.t, hit.instance, hit.triangle, hit.barycentrics, hit.frontFace);
}

// True if anything blocks the ray. Stops at the first blocker found.
fn giTraceAny(ray: GiRay) -> bool {
    return bvhTraceAny(ray);
}

// The any-hit walk visits transparent intersections in arbitrary order.
// Their transmission multiplies. An opaque hit still ends the walk.
fn giTraceTransmission(ray: GiRay) -> f32 {
    giWalkTransmission = 1.0;
    let blocked = giTraceAny(ray);
    let transmission = giWalkTransmission;
    giWalkTransmission = -1.0;
    return select(transmission, 0.0, blocked);
}
`;

/**
 * The trace module: `@pmndrs/bvh`'s walk, gi's triangle filter, and the
 * contract's `GiRay`, `GiHit`, `giTraceClosest` and `giTraceAny`. Bindings
 * land at `slot`: nodes, triangles, top level, in that order. The filter
 * calls `giMaterialPasses`, which the kernel gets from elsewhere: the
 * material test module over the scene copy, or `NO_MATERIALS_WGSL` for a
 * tracer without one (material-test-wgsl.ts).
 *
 * `levers` (step E, {@link TraceLevers}) must match the trees the module
 * binds: the platform passes its own; gi's f32 scenes assembled on the CPU
 * (trace-gpu.ts) take none.
 */
export function traceModuleWgsl(slot: BindingSlot, levers: TraceLevers = {}): string {
    return `${bvhTraceModuleWgsl({ ...traceWalkOptions(levers), traceSlot: slot })}
${TRIANGLE_FILTER_WGSL}
${CONTRACT_WGSL}`;
}

/**
 * What a batch writes per ray in closest-hit mode. `GiHit` itself cannot live
 * in a buffer because `bool` is not host-shareable in WGSL, so `frontFace`
 * is stored as 0 or 1.
 */
export const HIT_RECORD_BYTES = 24;

/**
 * Word positions inside a `GiHitRecord`, for code that reads batch results
 * back. `frontFace` sits before `barycentrics` so the `vec2f` starts on an
 * 8-byte boundary and the record has no padding (`wgsl.test.ts` checks this
 * against the struct in `batchEntryWgsl`).
 */
export const HIT_RECORD_WORD = {
    t: 0,
    instance: 1,
    triangle: 2,
    frontFace: 3,
    barycentrics: 4,
} as const;

/** Workgroup size of the batch kernels. */
export const BATCH_WORKGROUP_SIZE = 64;

/**
 * The batch kernel's own part: its two bindings in `group` (rays in, results
 * out) and the entry point `giBatch`, which traces `arrayLength(giBatchRays)`
 * rays and writes one result per ray. The trace module comes separately (the
 * platform's kernel builder puts it in group 0).
 *
 * The ray count is the size of the bound `rays` range, so there is no uniform
 * to keep in step between several dispatches recorded into one command buffer.
 */
export function batchEntryWgsl(mode: 'closest' | 'any', group: number): string {
    const resultDeclaration =
        mode === 'closest'
            ? `struct GiHitRecord {
    t: f32,
    instance: u32,
    triangle: u32,
    frontFace: u32,   // 0 or 1
    barycentrics: vec2f,
}

@group(${group}) @binding(1) var<storage, read_write> giBatchResults: array<GiHitRecord>;`
            : `// 1 when the ray is blocked, 0 when it is clear.
@group(${group}) @binding(1) var<storage, read_write> giBatchResults: array<u32>;`;

    const body =
        mode === 'closest'
            ? `let hit = giTraceClosest(giBatchRays[rayIndex]);
    giBatchResults[rayIndex] = GiHitRecord(hit.t, hit.instance, hit.triangle, select(0u, 1u, hit.frontFace), hit.barycentrics);`
            : `giBatchResults[rayIndex] = select(0u, 1u, giTraceAny(giBatchRays[rayIndex]));`;

    return /* wgsl */ `
@group(${group}) @binding(0) var<storage, read> giBatchRays: array<GiRay>;
${resultDeclaration}

@compute @workgroup_size(${BATCH_WORKGROUP_SIZE})
fn giBatch(
    @builtin(workgroup_id) workgroup: vec3u,
    @builtin(num_workgroups) workgroupCount: vec3u,
    @builtin(local_invocation_index) localIndex: u32,
) {
    // Dispatches are 2D so a very large batch does not exceed 65535 workgroups in x.
    let rayIndex = (workgroup.y * workgroupCount.x + workgroup.x) * ${BATCH_WORKGROUP_SIZE}u + localIndex;
    if (rayIndex >= arrayLength(&giBatchRays)) {
        return;
    }
    ${body}
}
`;
}

/**
 * A whole batch kernel without a scene copy: the trace module at `traceSlot`,
 * no materials (every triangle blocks; material-test-wgsl.ts), and the
 * batch's own group 1.
 */
export function batchKernelWgsl(mode: 'closest' | 'any', traceSlot: BindingSlot = { group: 0, firstBinding: 0 }): string {
    return `${traceModuleWgsl(traceSlot)}
${NO_MATERIALS_WGSL}
${batchEntryWgsl(mode, 1)}`;
}
