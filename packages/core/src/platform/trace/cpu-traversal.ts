/**
 * The CPU walk: `@pmndrs/bvh`'s `createCpuTracer`, a port of the WGSL walk
 * step for step, with gi's materials as its triangle filter (sibling
 * migration step C, pmndrs/gi#97). gi's own port of the walk is gone with its
 * WGSL (wgsl.ts).
 *
 * It exists so the builders and the traversal logic (child order, two-level
 * descent, object-space rays, stack use) can be tested in plain Node against
 * the brute-force reference, with no GPU. It also reports the deepest stack
 * the walk used, which the GPU cannot tell us without a debug counter. It
 * runs in doubles, so it matches the GPU's decisions but not its rounding.
 *
 * Materials (T4.2), as the WGSL walk's `bvhTrianglePasses`: a triangle whose
 * flag bit 0 is set has its material consulted (`materialAt`; cutout alpha
 * through `uvAt` and the material's CPU store layer, the stochastic hash's
 * CPU twin), and a ray it lets through goes on without narrowing. Without
 * `materialAt` a flagged triangle blocks, as in a tracer with no scene copy
 * (`NO_MATERIALS_WGSL`).
 */

import {
    createCpuTracer as createBvhCpuTracer,
    newTraceStats as newBvhTraceStats,
    type CpuTraceStats as BvhCpuTraceStats,
    type TrianglePasses,
} from '@pmndrs/bvh';
import { materialAlphaAt, materialLetsRayPass, stochasticHashValue, type WalkMaterialLookup, type WalkUvLookup } from './material-test-wgsl.ts';
import type { TraceRay } from './trace-gpu.ts';
import type { TraceSceneData } from './scene-assembly.ts';
import { traceWalkOptions, type TraceLevers } from './wgsl.ts';

export interface CpuHit {
    readonly t: number;
    readonly instanceIndex: number;
    readonly triangleIndex: number;
    readonly u: number;
    readonly v: number;
    readonly frontFace: boolean;
}

/** Counters the walk fills in when asked. */
export type CpuTraceStats = BvhCpuTraceStats;

export function newTraceStats(): CpuTraceStats {
    return newBvhTraceStats();
}

export interface CpuTracer {
    closest(ray: TraceRay, stats?: CpuTraceStats): CpuHit | null;
    any(ray: TraceRay, stats?: CpuTraceStats): boolean;
}

export interface CpuTracerOptions {
    /** Materials for flagged triangles (T4.2); without it they block. */
    readonly materialAt?: WalkMaterialLookup;
    /** Corner uvs, for cutout alpha read from a texture; without it uvs are (0, 0). */
    readonly uvAt?: WalkUvLookup;
    /** Step E's levers the scene's trees were made with (wgsl.ts); none for gi's f32 scenes assembled on the CPU. */
    readonly levers?: TraceLevers;
}

export function createCpuTracer(scene: TraceSceneData, options: CpuTracerOptions = {}): CpuTracer {
    const materialAt = options.materialAt;
    const uvAt = options.uvAt;
    /** The WGSL filter's material call, giMaterialPasses, on the CPU. */
    const materialPasses: TrianglePasses | undefined = materialAt
        ? (candidate) => {
              const { instance, triangle, frontFace } = candidate;
              const [u, v] = candidate.barycentrics;
              const material = materialAt(instance, triangle);
              const uvsOf = (channel: 0 | 1) => uvAt?.(instance, triangle, channel) ?? null;
              return materialLetsRayPass(
                  material,
                  frontFace,
                  () => materialAlphaAt(material, u, v, uvsOf),
                  () => stochasticHashValue(instance, triangle, u, v),
              );
          }
        : undefined;
    // The same walk the GPU compiles (TRACE_WALK_OPTIONS): gi's f32 nodes, masks off, unless a lever says otherwise.
    const walk = traceWalkOptions(options.levers);
    const tracer = createBvhCpuTracer(
        { nodes: scene.nodes, triangles: scene.triangles, topLevel: scene.topLevel, nodeFormat: walk.nodeFormat ?? 'f32' },
        { triangleFilter: materialPasses, rayMasks: walk.rayMasks ?? false },
    );
    return {
        closest: (ray, stats) => {
            const hit = tracer.closest(ray, { stats });
            if (hit === null) return null;
            // The package's hit also carries a material and a normal; gi reads those from its scene copy.
            return { t: hit.t, instanceIndex: hit.instanceIndex, triangleIndex: hit.triangleIndex, u: hit.u, v: hit.v, frontFace: hit.frontFace };
        },
        any: (ray, stats) => tracer.any(ray, { stats }),
    };
}
