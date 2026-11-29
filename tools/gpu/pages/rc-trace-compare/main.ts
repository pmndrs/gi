/**
 * The two Split RC solvers' ray tracers, on the same rays of the gallery.
 *
 * `rc-port-kernels` found the Three.js port's whole trace kernel (ray
 * generation, walk, hit shading and deposit together) faster than the
 * rebuilt solver's nearest-hit pass alone. This page asks whether the walk
 * itself is faster, on the gallery's own scene and rays like the gallery's:
 *
 * - the rays: the moving rail's camera at tick 471, one pixel of each 2 x 2
 *   block (57,600 lanes, as the gallery at 640 x 360), each from its surface
 *   in a random direction on the surface's side, found on the CPU with the
 *   port's own tree; and a shadow ray from each of their hits towards the
 *   scene's point lamp, where the lamp reaches;
 * - ours: the gallery's transport (`createIntervalScene`, all four of its
 *   passes), and the same tracer (`RtIntervalTracer`) on its own, closest
 *   hit and visibility, over the scene's tree with its nodes quantized (the
 *   transport's format) and with 32-bit float nodes; and the same again over
 *   a second tree of the same triangles, from the package's scalar H-PLOC
 *   builder (leaves of one triangle). Counted on the CPU (NOTES, 2026-11-29),
 *   the default builder's tree costs a ray a third more box tests than the
 *   port's tree and the H-PLOC tree about as many, so this says how much of
 *   the walk's time is the tree;
 * - the port's: the scene merged into one world-space geometry and a
 *   three-mesh-bvh SAH tree with leaves of 4, exactly as the port's
 *   `setScene` builds them, traced by the library's `raycastFirstHit` as the
 *   port's `_trace` calls it, and its shadow test as the port's `_visibility`
 *   does it: the same closest-hit walk with a far end. The library's any-hit
 *   walk is timed too, for reference.
 *
 * Each tracer runs batches of dispatches submitted back to back, in an order
 * that changes every round, and each dispatch is timed on the GPU.
 *
 * This page measures. It fails only if the tracers disagree about what the
 * rays hit.
 */

import * as THREE from 'three/webgpu';
import { Fn, If, instanceIndex, storage, wgslFn } from 'three/tsl';
import { MeshBVH, SAH } from 'three-mesh-bvh';
import { BVHComputeData } from 'three-mesh-bvh/webgpu';
import { RealtimeRadianceCascades } from '../../../../examples/11-radiance-cascades/RealtimeRadianceCascades.js';
import { createIntervalScene } from '../../../../examples/11-radiance-cascades/interval-scene.ts';
import { makePassage } from '../../../../examples/11-radiance-cascades/scene.ts';
import { LANE_BYTES } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/transport.ts';
// The tracer packages the transport uses, by path: they are dependencies of ddgi-core, not of the tools.
import { buildCaps, RtIntervalTracer, sceneFormatOf } from '../../../../packages/ddgi-core/node_modules/@pmndrs/raytracer/dist/index.js';
import { assembleTraceScene, createTinyBvhBuilder, uploadTraceScene } from '../../../../packages/ddgi-core/node_modules/@pmndrs/rc-bvh/dist/index.js';
import { assert, reportGpuTest, summarizeAdapter } from '../../client.ts';
import type { AdapterSummary } from '../../contract.ts';

const WIDTH = 640;
const HEIGHT = 360;
/** Pixels along each side of the block that traces one ray, as the gallery's `stride=2`. */
const STRIDE = 2;
/** The rail tick `rc-port-kernels` ends its measured frames on. */
const TICK = 471;
/** How far in front of its surface a ray starts: the solvers' 5% of a 0.1 m first-cascade spacing. */
const RAY_START_OFFSET = 0.005;
/** The transport's offset of a shadow ray from its hit (`shadowBias`). */
const SHADOW_BIAS = 0.001;
/** Dispatches a batch, submitted back to back, and batches a tracer. */
const BATCH = 50;
const ROUNDS = 5;
/** Tracers agree on a closest hit when the distances differ by less than this share. */
const DISTANCE_TOLERANCE = 1e-3;
/** The share of rays the tracers must agree on. Rays that graze an edge may differ. */
const MIN_AGREEMENT = 0.995;

/** Deterministic random numbers in [0, 1), so every run traces the same rays (mulberry32). */
function random(seed: number) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function median(values: number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    return (sorted[(sorted.length - 1) >> 1] + sorted[sorted.length >> 1]) / 2;
}

/** 32 bytes a ray: origin, tMin, direction, tMax. The transport's and both tracers' layout. */
interface RaySet {
    data: Float32Array<ArrayBuffer>;
    count: number;
}

/** The gallery's scene, its rays and its shadow rays, made on the CPU with the port's own tree. */
function makeRays(geometry: THREE.BufferGeometry, camera: THREE.PerspectiveCamera, light: THREE.PointLight) {
    const bvh = (geometry as unknown as { boundsTree: MeshBVH }).boundsTree;
    const next = random(0x5eed);
    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const ray = new THREE.Ray();
    const normal = new THREE.Vector3();
    const direction = new THREE.Vector3();
    const columns = WIDTH / STRIDE, rows = HEIGHT / STRIDE;
    // Only lanes whose pixel shows a surface trace, in lane order, as in both solvers.
    const rays: number[] = [];
    const shadow: number[] = [];
    // Its own random numbers, so the pixels' rays stay the ones the first version of this page traced.
    const nextBounce = random(0xb0a7ce);
    const hitRays: number[] = [];
    const lamp = light.getWorldPosition(new THREE.Vector3());
    for (let row = 0; row < rows; row++) {
        for (let column = 0; column < columns; column++) {
            const x = column * STRIDE + Math.floor(next() * STRIDE), y = row * STRIDE + Math.floor(next() * STRIDE);
            ndc.set(((x + 0.5) / WIDTH) * 2 - 1, 1 - ((y + 0.5) / HEIGHT) * 2);
            raycaster.setFromCamera(ndc, camera);
            const surface = bvh.raycastFirst(raycaster.ray, THREE.DoubleSide);
            if (!surface?.face) continue;
            normal.copy(surface.face.normal);
            if (normal.dot(raycaster.ray.direction) > 0) normal.negate();
            // A direction uniform on the sphere, turned to the surface's side, as the solvers' projectLine and face-forward give.
            const z = next() * 2 - 1, angle = next() * 2 * Math.PI, r = Math.sqrt(1 - z * z);
            direction.set(r * Math.cos(angle), r * Math.sin(angle), z);
            if (direction.dot(normal) < 0) direction.negate();
            const origin = surface.point.clone().addScaledVector(normal, RAY_START_OFFSET);
            rays.push(origin.x, origin.y, origin.z, 0, direction.x, direction.y, direction.z, 1e30);
            // The shadow ray from this ray's hit towards the lamp, as the transport's shading makes it.
            ray.set(origin, direction);
            const hit = bvh.raycastFirst(ray, THREE.DoubleSide);
            if (!hit?.face) continue;
            normal.copy(hit.face.normal);
            if (normal.dot(direction) > 0) normal.negate();
            // The second bounce's ray from this hit: a random direction on its side, from just in front of it.
            const hz = nextBounce() * 2 - 1, hAngle = nextBounce() * 2 * Math.PI, hr = Math.sqrt(1 - hz * hz);
            const bounce = new THREE.Vector3(hr * Math.cos(hAngle), hr * Math.sin(hAngle), hz);
            if (bounce.dot(normal) < 0) bounce.negate();
            const bounceOrigin = hit.point.clone().addScaledVector(normal, RAY_START_OFFSET);
            hitRays.push(bounceOrigin.x, bounceOrigin.y, bounceOrigin.z, 0, bounce.x, bounce.y, bounce.z, 1e30);
            const start = hit.point.clone().addScaledVector(normal, SHADOW_BIAS);
            const toLamp = lamp.clone().sub(start);
            const length = toLamp.length();
            if (length >= light.distance || toLamp.dot(normal) <= 0 || length <= SHADOW_BIAS) continue;
            toLamp.divideScalar(length);
            shadow.push(start.x, start.y, start.z, 0, toLamp.x, toLamp.y, toLamp.z, length - SHADOW_BIAS);
        }
    }
    return {
        lanes: columns * rows,
        rays: { data: Float32Array.from(rays), count: rays.length / 8 },
        hitRays: { data: Float32Array.from(hitRays), count: hitRays.length / 8 },
        shadow: { data: Float32Array.from(shadow), count: shadow.length / 8 },
    };
}

/** Times batches of dispatches of our tracers: every dispatch in its own submit, each pass timed. */
function oursTimer(device: GPUDevice, passesPerDispatch: number) {
    const capacity = BATCH * passesPerDispatch * 2;
    const querySet = device.createQuerySet({ type: 'timestamp', count: capacity });
    const resolved = device.createBuffer({ size: capacity * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: capacity * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    return {
        async batch(encode: (encoder: GPUCommandEncoder, timer: { computePass(name: string): GPUComputePassTimestampWrites }) => void) {
            const names: string[] = [];
            const timer = {
                computePass(name: string): GPUComputePassTimestampWrites {
                    const index = names.length * 2;
                    names.push(name);
                    return { querySet, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1 };
                },
            };
            for (let dispatch = 0; dispatch < BATCH; dispatch++) {
                const encoder = device.createCommandEncoder();
                encode(encoder, timer);
                device.queue.submit([encoder.finish()]);
            }
            const encoder = device.createCommandEncoder();
            encoder.resolveQuerySet(querySet, 0, names.length * 2, resolved, 0);
            encoder.copyBufferToBuffer(resolved, 0, readback, 0, names.length * 16);
            device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPUMapMode.READ, 0, names.length * 16);
            const times = new BigUint64Array(readback.getMappedRange(0, names.length * 16));
            const byName: Record<string, number[]> = {};
            names.forEach((name, pass) => (byName[name] ??= []).push(Number(times[2 * pass + 1] - times[2 * pass]) / 1e6));
            readback.unmap();
            return byName;
        },
        dispose() {
            querySet.destroy();
            resolved.destroy();
            readback.destroy();
        },
    };
}

/** The port's walk as a kernel: one thread a ray, as the port's `_trace` and `_visibility` call the library. */
function portKernel(bvh: BVHComputeData, rays: RaySet, mode: 'closest' | 'visibility' | 'any-hit') {
    const fns = bvh.fns as unknown as Record<string, unknown>;
    const trace = mode === 'any-hit'
        ? wgslFn(/* wgsl */ `
            fn portAnyHit( origin: vec3f, direction: vec3f, maxDist: f32 ) -> vec4f {
                var ray: Ray;
                ray.origin = origin;
                ray.direction = direction;
                ray.maxDist = maxDist;
                return vec4f( select( 1.0, 0.0, bvh_RaycastAnyHit( ray ) ), 0.0, 0.0, 0.0 );
            }
        `, [fns.raycastAnyHit as never])
        : wgslFn(/* wgsl */ `
            fn portFirstHit( origin: vec3f, direction: vec3f, maxDist: f32 ) -> vec4f {
                var ray: Ray;
                ray.origin = origin;
                ray.direction = direction;
                ray.maxDist = maxDist;
                var hit: IntersectionResult;
                let didHit = bvh_RaycastFirstHit( ray, &hit );
                return vec4f( select( -1.0, hit.dist, didHit ), select( 1.0, 0.0, didHit ), 0.0, 0.0 );
            }
        `, [fns.raycastFirstHit as never]);
    // The port traces its rays without a far end (maxDist 0) and its shadow rays to 0.99 of the lamp's distance.
    const data = Float32Array.from(rays.data);
    for (let ray = 0; ray < rays.count; ray++) data[ray * 8 + 7] = mode === 'closest' ? 0 : data[ray * 8 + 7];
    const input = new THREE.StorageBufferAttribute(data, 4);
    const results = new THREE.StorageBufferAttribute(rays.count, 4);
    const source = storage(input, 'vec4', rays.count * 2).toReadOnly();
    const output = storage(results, 'vec4', rays.count);
    const node = Fn(() => {
        If(instanceIndex.lessThan(rays.count), () => {
            const start = source.element(instanceIndex.mul(2));
            const along = source.element(instanceIndex.mul(2).add(1));
            output.element(instanceIndex).assign(trace({ origin: start.xyz, direction: along.xyz, maxDist: along.w }));
        });
    })().compute(rays.count, [64]);
    return { node, results, input };
}

const startTime = performance.now();
const data: Record<string, unknown> = { width: WIDTH, height: HEIGHT, stride: STRIDE, tick: TICK, batch: BATCH, rounds: ROUNDS, backToBack: true };
let adapter: AdapterSummary | null = null;

try {
    const gpuAdapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    assert(gpuAdapter, 'no WebGPU adapter');
    adapter = summarizeAdapter(gpuAdapter);
    assert(gpuAdapter.features.has('timestamp-query'), 'this adapter has no timestamp-query: nothing can be timed');
    const renderer = new THREE.WebGPURenderer({
        trackTimestamp: true,
        requiredLimits: {
            maxStorageBuffersPerShaderStage: gpuAdapter.limits.maxStorageBuffersPerShaderStage,
            maxStorageBufferBindingSize: gpuAdapter.limits.maxStorageBufferBindingSize,
            maxBufferSize: gpuAdapter.limits.maxBufferSize,
        },
    });
    await renderer.init();
    const device = (renderer.backend as unknown as { device: GPUDevice }).device;

    // The gallery's scene and camera at the tick.
    const world = makePassage();
    const camera = new THREE.PerspectiveCamera(62, WIDTH / HEIGHT, 0.05, 40);
    world.pose(camera, TICK, 'rail');
    camera.updateMatrixWorld();
    world.scene.updateMatrixWorld(true);
    const lamps: THREE.PointLight[] = [];
    world.scene.traverse((object) => { if (object instanceof THREE.PointLight) lamps.push(object); });
    assert(lamps.length === 1, `the gallery has ${lamps.length} point lamps, this page expects one`);

    // The port's geometry and tree, as its setScene() makes them (`_collect`, then a SAH tree with leaves of 4).
    const port = new RealtimeRadianceCascades() as unknown as {
        _collect(scene: THREE.Scene, movable: Set<THREE.Mesh>, moving: unknown[]): { geometry: THREE.BufferGeometry };
    };
    const { geometry } = port._collect(world.scene, new Set(), []);
    // The tree reorders the index, never the vertices: three corners a triangle, in the scene's order.
    const positions = Float32Array.from(geometry.getAttribute('position').array as Float32Array);
    (geometry as unknown as { boundsTree: MeshBVH }).boundsTree = new MeshBVH(geometry, { strategy: SAH, targetLeafSize: 4 });
    const portBvh = new BVHComputeData(geometry, { attributes: { position: 'vec4f' } });
    portBvh.update();

    const { lanes, rays, hitRays, shadow } = makeRays(geometry, camera, lamps[0]);
    Object.assign(data, { triangles: positions.length / 9, rayLanes: lanes, rays: rays.count, hitRays: hitRays.count, shadowRays: shadow.count });

    const upload = (set: RaySet) => {
        const buffer = device.createBuffer({ size: Math.max(set.count, 1) * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(buffer, 0, set.data);
        return buffer;
    };
    const output = (bytes: number) => device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const rayBuffer = upload(rays);
    const shadowBuffer = upload(shadow);
    const hitRayBuffer = upload(hitRays);

    // Ours, as the gallery runs it: the transport over the interval scene, all four passes.
    const gallery = await createIntervalScene(device, world.scene);
    // Split RC's lane records, whose results the transport writes.
    const transportResults = output(rays.count * LANE_BYTES);

    // Ours on its own, over the same triangles: the default builder's tree (the transport's) and the
    // H-PLOC builder's, each with quantized nodes (the transport's format) and f32 nodes.
    const builder = await createTinyBvhBuilder();
    const triangles = { positions, triangleMaterials: new Uint16Array(positions.length / 9) };
    const trees = [
        // The default tree keeps the names earlier runs recorded.
        { suffix: '', layout: builder.buildLayout(triangles, { triangleLeaves: 'records' }).layout },
        { suffix: ', H-PLOC tree', layout: builder.buildLayout(triangles, { triangleLeaves: 'records', builder: 'hploc' }).layout },
    ];
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const caps = buildCaps({ features: device.features, limits: device.limits as unknown as Record<string, unknown> });
    const treesAndFormats = trees.flatMap((tree) => (['quantized', 'f32'] as const).map((nodeFormat) => ({ ...tree, nodeFormat })));
    const oursTracers = await Promise.all(treesAndFormats.map(async ({ suffix, layout, nodeFormat }) => {
        const packed = assembleTraceScene([layout], [{ meshIndex: 0, instanceIndex: 0, objectToWorld: identity, material: 0 }], undefined, { nodeFormat });
        const scene = uploadTraceScene(device, packed, `trace compare ${nodeFormat}${suffix}`);
        const options = { ...sceneFormatOf(packed), source: 'rays' as const, convention: 'open-low' as const };
        const closest = await RtIntervalTracer.create(device, caps, { ...options, output: 'hit' });
        const visible = await RtIntervalTracer.create(device, caps, { ...options, output: 'visible' });
        return {
            // What tells this tracer from the others in the names of its timings and agreements.
            label: `${nodeFormat} nodes${suffix}`,
            scene, closest, visible, hits: output(rays.count * closest.resultBytes),
            bounceHits: output(Math.max(hitRays.count, 1) * closest.resultBytes), seen: output(Math.max(shadow.count, 1) * 4),
        };
    }));

    // The port's walk.
    const portClosest = portKernel(portBvh, rays, 'closest');
    const portBounce = portKernel(portBvh, hitRays, 'closest');
    const portVisibility = portKernel(portBvh, shadow, 'visibility');
    const portAnyHit = portKernel(portBvh, shadow, 'any-hit');

    const timer = oursTimer(device, 4);
    const pool = () => (renderer.backend as unknown as { timestampQueryPool: { compute?: { timestamps: Map<string, number> } } }).timestampQueryPool.compute;
    const timePort = async (node: typeof portClosest.node) => {
        const uids: string[] = [];
        for (let dispatch = 0; dispatch < BATCH; dispatch++) {
            renderer.compute(node);
            uids.push((renderer.backend as unknown as { getTimestampUID(node: unknown): string }).getTimestampUID(node));
        }
        await renderer.resolveTimestampsAsync('compute');
        const times = uids.map((uid) => pool()?.timestamps.get(uid));
        assert(times.every((ms) => ms !== undefined && Number.isFinite(ms)), 'a dispatch of the port\'s walk went untimed');
        return times as number[];
    };

    type Variant = { name: string; run(): Promise<Record<string, number[]>> };
    const variants: Variant[] = [
        {
            name: 'ours, gallery transport (4 passes)',
            run: () => timer.batch((encoder, scope) => {
                gallery.transport.beginFrame();
                gallery.transport.encode(encoder, { rays: rayBuffer, results: transportResults, count: rays.count, timer: scope });
            }),
        },
        ...oursTracers.flatMap((tracer) => [
            {
                name: `ours, closest hit, ${tracer.label}`,
                run: () => timer.batch((encoder, scope) => {
                    tracer.closest.beginFrame();
                    tracer.closest.encode(encoder, tracer.scene, { source: rayBuffer, results: tracer.hits, count: rays.count, timestampWrites: scope.computePass('closest') });
                }),
            },
            {
                name: `ours, closest hit of the hits' rays, ${tracer.label}`,
                run: () => timer.batch((encoder, scope) => {
                    tracer.closest.beginFrame();
                    tracer.closest.encode(encoder, tracer.scene, { source: hitRayBuffer, results: tracer.bounceHits, count: hitRays.count, timestampWrites: scope.computePass('closest') });
                }),
            },
            {
                name: `ours, shadow rays, ${tracer.label}`,
                run: () => timer.batch((encoder, scope) => {
                    tracer.visible.beginFrame();
                    tracer.visible.encode(encoder, tracer.scene, { source: shadowBuffer, results: tracer.seen, count: shadow.count, timestampWrites: scope.computePass('visibility') });
                }),
            },
        ]),
        { name: 'port, closest hit (raycastFirstHit)', run: async () => ({ closest: await timePort(portClosest.node) }) },
        { name: 'port, closest hit of the hits\' rays (raycastFirstHit)', run: async () => ({ closest: await timePort(portBounce.node) }) },
        { name: 'port, shadow rays (raycastFirstHit with a far end, as the port)', run: async () => ({ visibility: await timePort(portVisibility.node) }) },
        { name: 'three-mesh-bvh, shadow rays (raycastAnyHit, not used by the port)', run: async () => ({ visibility: await timePort(portAnyHit.node) }) },
    ];

    // First runs compile the pipelines and upload the buffers; then one batch each to bring the clock up.
    for (const variant of variants) await variant.run();
    const samples = new Map<string, Record<string, number[]>>();
    const roundMedians = new Map<string, number[]>();
    for (let round = 0; round < ROUNDS; round++) {
        for (let turn = 0; turn < variants.length; turn++) {
            const variant = variants[(turn + round) % variants.length];
            const byName = await variant.run();
            const kept = samples.get(variant.name) ?? {};
            for (const [name, values] of Object.entries(byName)) (kept[name] ??= []).push(...values);
            samples.set(variant.name, kept);
            const perDispatch = Array.from({ length: BATCH }, (_, dispatch) => Object.values(byName).reduce((sum, values) => sum + values[dispatch], 0));
            roundMedians.set(variant.name, [...(roundMedians.get(variant.name) ?? []), median(perDispatch)]);
        }
    }
    data.timings = variants.map(({ name }) => {
        const byName = samples.get(name)!;
        const rounds = roundMedians.get(name)!;
        return {
            tracer: name,
            medianMs: median(rounds), lowRoundMs: Math.min(...rounds), highRoundMs: Math.max(...rounds),
            passes: Object.fromEntries(Object.entries(byName).map(([pass, values]) => [pass, median(values)])),
        };
    });

    // Do the tracers see the same thing?
    const read = async (buffer: GPUBuffer) => {
        const copy = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, 0, copy, 0, buffer.size);
        device.queue.submit([encoder.finish()]);
        await copy.mapAsync(GPUMapMode.READ);
        const bytes = copy.getMappedRange().slice(0);
        copy.destroy();
        return bytes;
    };
    const portT = new Float32Array(await renderer.getArrayBufferAsync(portClosest.results));
    const portBounceT = new Float32Array(await renderer.getArrayBufferAsync(portBounce.results));
    const portVisible = new Float32Array(await renderer.getArrayBufferAsync(portVisibility.results));
    // The share of rays whose closest hits are at the same distance in both tracers, or missed by both.
    const sameClosest = (ours: Float32Array, words: number, theirs: Float32Array, count: number) => {
        let same = 0;
        for (let ray = 0; ray < count; ray++) {
            const a = ours[ray * words], b = theirs[ray * 4];
            if ((a < 0 && b < 0) || Math.abs(a - b) <= DISTANCE_TOLERANCE * Math.max(1, b)) same++;
        }
        return same / Math.max(count, 1);
    };
    const agreement: Record<string, number> = {};
    for (const tracer of oursTracers) {
        const words = tracer.closest.resultBytes / 4;
        agreement[`closest, ${tracer.label}`] = sameClosest(new Float32Array(await read(tracer.hits)), words, portT, rays.count);
        agreement[`hits' rays, ${tracer.label}`] = sameClosest(new Float32Array(await read(tracer.bounceHits)), words, portBounceT, hitRays.count);
        const seen = new Uint32Array(await read(tracer.seen));
        let sameVisibility = 0;
        for (let ray = 0; ray < shadow.count; ray++) if ((seen[ray] === 1) === (portVisible[ray * 4 + 1] === 1)) sameVisibility++;
        agreement[`shadow, ${tracer.label}`] = sameVisibility / Math.max(shadow.count, 1);
    }
    data.agreement = agreement;
    for (const [what, share] of Object.entries(agreement)) assert(share >= MIN_AGREEMENT, `the tracers agree on only ${(share * 100).toFixed(2)}% of rays (${what})`);
    reportGpuTest({ status: 'pass', data, adapter, startTime });
} catch (error) {
    reportGpuTest({ status: 'fail', message: error instanceof Error ? error.message : String(error), data, adapter, startTime });
}
