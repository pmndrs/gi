/**
 * The GPU tree builder reads new meshes from the scene copy's staging buffers
 * (#23, T3.16's review of T2.13).
 *
 * **Why.** A mesh the scene copy packs on the GPU reaches the GPU once, at
 * `createMesh` / `updateMesh`: its raw arrays are written into a staging
 * buffer with `queue.writeBuffer` (gpu-mesh-packing.ts). Handed to
 * `@pmndrs/bvh`'s `SceneTrees` as CPU arrays, the same indices and positions
 * were written a second time, by H-PLOC, into its own input buffers. The
 * staging buffer already holds them in a format H-PLOC takes (`GpuMeshBuffers`:
 * 3 floats a vertex, 16- or 32-bit indices), so H-PLOC can copy them on the
 * GPU instead, and the main thread writes each mesh's geometry once.
 *
 * **How, without a change to `@pmndrs/bvh`.** `SceneTrees.addMesh` takes CPU
 * arrays only, and keeps them: tinybvh (the fallback, for a tree the GPU
 * refuses) needs them. But the trees' GPU builder is a `FirstTreeBuilder` gi
 * may supply, and its requests carry the geometry object `addMesh` was given.
 * So the tracer offers each mesh's staged location under its geometry object
 * before the update that starts the builds ({@link StagedTreeGeometry.offer}),
 * and the wrapped builder ({@link StagedTreeGeometry.wrap}) swaps each
 * offered request's arrays for the staging buffer. Anything not offered
 * (meshes packed on the CPU, uploads queued before the trees existed, a
 * drift rebuild's pose, which is already on the GPU) goes through unchanged.
 * Should the package ever hand over a copy of the object instead, nothing
 * matches and the arrays are uploaded as before: slower, never wrong.
 *
 * **When the staging buffer is alive.** From the `createMesh` call until the
 * scene's `encode` after the one that uploads the mesh. The trees start their
 * GPU builds in the update right after that upload, and an uncapped build
 * (gi's: `gpuMaxBatchBytes: Infinity`) records its copies and submits within
 * `build`. So offers last one update ({@link StagedTreeGeometry.clear}), and a
 * capped build, whose later batches would read their geometry in later
 * frames, gets the arrays.
 */

import { isGpuMeshBuffers, type FirstTreeBuilder, type GpuMeshBuffers, type GpuTreeRequest } from '@pmndrs/bvh';
import type { StagedGeometry } from '../scene/gpu-mesh-packing.ts';
import type { MeshLayout } from '../scene/mesh-packing.ts';

/** Geometry bytes of the GPU builds the builder started (not its notBuilt), by where it read them from, since the tracer was made. */
export interface TreeBuildGeometryBytes {
    /** Indices and positions copied on the GPU from the scene copy's staging buffers: no second upload. */
    readonly fromStaging: number;
    /** Indices and positions given as CPU arrays, which the builder uploads with `queue.writeBuffer`. */
    readonly uploadedFromArrays: number;
}

/** What `FirstTreeBuilder.build` takes besides the requests (`GpuTreeBuildOptions`, not exported by the package's index). */
type BuildOptions = Parameters<FirstTreeBuilder['build']>[1];

/** The CPU arrays a request carries before it is swapped (gi gives positions and indices only). */
interface ArrayGeometry {
    readonly positions: Float32Array;
    readonly indices?: Uint16Array | Uint32Array | null;
}

/** One request's geometry: where the builder reads it from, and how many bytes. */
interface GeometryRead {
    readonly slot: number;
    readonly generation: number;
    readonly fromStaging: boolean;
    readonly bytes: number;
}

/** Bytes the builder uploads for these arrays: whole words, so an odd count of 16-bit indices takes one more. */
function arrayBytes(geometry: ArrayGeometry): number {
    const indices = geometry.indices;
    const indexBytes = !indices ? 0 : indices instanceof Uint16Array ? Math.ceil(indices.length / 2) * 4 : indices.byteLength;
    return geometry.positions.byteLength + indexBytes;
}

export class StagedTreeGeometry {
    /** This update's offers: the geometry object given to `addMesh` / `replaceMesh`, and its staged location. */
    private readonly offered = new Map<object, { readonly buffers: GpuMeshBuffers; readonly bytes: number }>();
    private fromStaging = 0;
    private uploadedFromArrays = 0;

    /**
     * Offers a mesh's staging location for the builds the next update starts.
     * `geometry` must be the very object handed to the trees: requests are
     * matched by it.
     */
    offer(geometry: ArrayGeometry, staged: StagedGeometry, layout: MeshLayout): void {
        const buffers: GpuMeshBuffers = {
            positionBuffer: staged.buffer,
            vertexCount: layout.vertexCount,
            positionStrideFloats: 3,
            positionOffsetFloats: staged.positionsWord,
            indexBuffer: staged.buffer,
            indexFormat: staged.indices16 ? 'uint16' : 'uint32',
            // In indices, not words or bytes: two 16-bit indices to a word.
            indexOffset: staged.indices16 ? staged.indicesWord * 2 : staged.indicesWord,
            triangleCount: layout.triangleCount,
        };
        this.offered.set(geometry, { buffers, bytes: arrayBytes(geometry) });
    }

    /** Drops this update's offers: the staging buffers may be destroyed at the scene's next encode. */
    clear(): void {
        this.offered.clear();
    }

    get bytes(): TreeBuildGeometryBytes {
        return { fromStaging: this.fromStaging, uploadedFromArrays: this.uploadedFromArrays };
    }

    /** `builder`, reading offered meshes from their staging buffers (see the file comment). */
    wrap(builder: FirstTreeBuilder): FirstTreeBuilder {
        return {
            prepare: () => builder.prepare(),
            build: (requests, options) => {
                const reads: GeometryRead[] = [];
                const builds = builder.build(this.swapStaged(requests, options, reads), options);
                // Counted once the builds have started: a mesh the builder didn't start (notBuilt) read
                // nothing, nor did a build that threw (it never gets here).
                const notBuilt = new Set(builds.notBuilt.map(({ slot, generation }) => `${slot}/${generation}`));
                for (const read of reads) {
                    if (notBuilt.has(`${read.slot}/${read.generation}`)) continue;
                    if (read.fromStaging) this.fromStaging += read.bytes;
                    else this.uploadedFromArrays += read.bytes;
                }
                return builds;
            },
        };
    }

    /** Swaps offered requests' arrays for their staging buffers, and lists where each request's geometry is read from in `reads`. */
    private swapStaged(requests: readonly GpuTreeRequest[], options: BuildOptions, reads: GeometryRead[]): readonly GpuTreeRequest[] {
        // A capped build may read a batch's geometry in a later frame, after the staging buffer is gone.
        const uncapped = options?.maxBatchBytes === undefined || options.maxBatchBytes === Infinity;
        return requests.map((request) => {
            const geometry = request.geometry;
            // A drift rebuild's pose: already on the GPU, uploaded by nobody.
            if (isGpuMeshBuffers(geometry)) return request;
            const offer = uncapped ? this.offered.get(geometry) : undefined;
            const { slot, generation } = request;
            if (!offer) {
                reads.push({ slot, generation, fromStaging: false, bytes: arrayBytes(geometry) });
                return request;
            }
            reads.push({ slot, generation, fromStaging: true, bytes: offer.bytes });
            return { ...request, geometry: offer.buffers };
        });
    }
}
