/**
 * One entry point for building a mesh tree on this thread, for gi's tests
 * and tools (the platform's trees build in `@pmndrs/bvh/worker`'s pool). tinybvh (WASM) is the only mesh builder
 * (B0, DECISIONS 2026-11-04); its WASM is started once per thread, on first use.
 */

import { createTinyBvhBuilder, type TinyBvhBuilder } from '@pmndrs/bvh';
import type { MeshBvh, MeshBvhBuildOptions, MeshGeometry } from './mesh-bvh.ts';
import { buildMeshBvhWithTinyBvh } from './mesh-bvh-topology.ts';

let tinyBvh: Promise<TinyBvhBuilder> | null = null;

export async function buildMeshBvhAsync(geometry: MeshGeometry, options: MeshBvhBuildOptions = {}): Promise<MeshBvh> {
    tinyBvh ??= createTinyBvhBuilder();
    return buildMeshBvhWithTinyBvh(geometry, await tinyBvh, { maxLeafPrimitives: options.maxLeafPrimitives });
}
