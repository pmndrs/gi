/**
 * `rc-split-technique`'s check of the trace's early-out for hits with no
 * albedo (pmndrs/gi#148, `splitRcTraceAndShade` in
 * `packages/radiance-cascades/src/platform-transport.ts`): a black or metal
 * hit now skips its direct light, which was multiplied by zero. The claim is
 * that the picture does not change at all, so the check is bit for bit.
 *
 * The page compiles, beside the technique's own trace kernel, a reference
 * kernel of its own with the shading as it was before the early-out
 * (`traceAndShadeAsBefore` below, copied from the commit before it; the
 * reference lives here, not in the package). Both trace the same frame's
 * rays, from the same lanes, with the same frame number for the direct
 * light's random numbers, on the half-covered sky with a lamp and a grey
 * wall standing on the floor: many of the floor's rays hit the black
 * glowing ceiling and take the early-out, others hit the wall and do not.
 * Every result word of every traced lane must be equal. Then both kernels
 * are timed on those rays, back to back and in turns first.
 */

import { LIGHT_GROUP_COUNT } from '../../../../packages/core/src/platform/contract/scene.ts';
import type { GpuTimerScope } from '../../../../packages/core/src/platform/contract/timing.ts';
import type { SceneApi } from '../../../../packages/core/src/platform/contract/scene.ts';
import { GpuTimer } from '../../../../packages/core/src/platform/timing/gpu-timer.ts';
import { LINEAR_WORKGROUP_SIZE, linearDispatch, SPLIT_RC_LINEAR_DISPATCH_WGSL } from '../../../../packages/radiance-cascades/src/dispatch.ts';
import { rayConeSpread } from '../../../../packages/radiance-cascades/src/platform-transport.ts';
import { LANE_BYTES, LANE_WORD, RESULT_BYTES, RESULT_FLOAT, SPLIT_RC_RESULT_WGSL } from '../../../../packages/radiance-cascades/src/transport.ts';
import { wgslFloat } from '../../../../packages/radiance-cascades/src/wgsl/math.ts';
import { FRAME_BYTES, SPLIT_RC_FRAME_WGSL } from '../../../../packages/radiance-cascades/src/wgsl/probes.ts';
import { RAY_BYTES, RAY_FLOAT, SPLIT_RC_RAY_WGSL } from '../../../../packages/radiance-cascades/src/wgsl/rays.ts';
import { assert } from '../../client.ts';
import { readBuffer } from '../rc-split-shared/util.ts';
import { IDENTITY, rectangle, soupMesh, startRun } from './run.ts';
import type { DownView, ScreenStorage } from './screen.ts';

const WARM_ROUNDS = 5;
const ROUNDS = 30;
/** Frames of the solver before its rays are taken: its probes and runs are settled. */
const FRAMES = 10;

const ENTRY_POINT = 'referenceTrace';

/** The fewest hits with albedo and without that the comparison needs. */
const MIN_HITS_OF_EACH = 5000;

/**
 * The trace kernel as it was before pmndrs/gi#148, as a reference: the same
 * bindings as `SplitRcPlatformTransport`'s kernel (rays, lanes, the solver's
 * frame constants in group 1), and its shading with the direct light worked
 * out for every hit and multiplied by the albedo, zero or not.
 */
function referenceTraceWgsl(coneSpread: number): string {
    return /* wgsl */ `
${SPLIT_RC_RESULT_WGSL}
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
${SPLIT_RC_FRAME_WGSL}

@group(1) @binding(0) var<storage, read> splitRcRays: array<SplitRcRay>;
@group(1) @binding(1) var<storage, read_write> splitRcLanes: array<SplitRcLane>;
@group(1) @binding(2) var<uniform> splitRcFrame: SplitRcFrame;

const ALL_LIGHT_GROUPS: u32 = ${(1 << LIGHT_GROUP_COUNT) - 1}u;
const INV_PI: f32 = 0.318309886183791;
const MISS_DISTANCE: f32 = -1.0;
const RAY_CONE_SPREAD: f32 = ${wgslFloat(coneSpread)};

fn traceAndShadeAsBefore(stored: SplitRcRay, lane: u32) -> SplitRcResult {
    let ray = GiRay(stored.origin, stored.tMin, stored.direction, stored.tMax);
    let hit = giTraceClosest(ray);
    if (hit.t < 0.0) {
        return SplitRcResult(giSkyRadiance(ray.direction), MISS_DISTANCE, vec3f(0.0), 0u);
    }
    let surface = giSurfaceAtCone(ray, hit, RAY_CONE_SPREAD);
    let direct = giDirectIrradiance(surface, ALL_LIGHT_GROUPS, giDirectRandom(lane, splitRcFrame.frame));
    let radiance = surface.emission + surface.albedo * INV_PI * direct;
    return SplitRcResult(radiance, hit.t, surface.normal, splitRcPackAlbedo(giBounceAlbedo(surface)));
}

@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn ${ENTRY_POINT}(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = splitRcThreadNumber(id, workgroups);
    if (lane >= arrayLength(&splitRcRays)) {
        return;
    }
    let stored = splitRcRays[lane];
    if (stored.tMax <= 0.0) {
        return;
    }
    splitRcLanes[lane].result = splitRcStoredResult(traceAndShadeAsBefore(stored, lane));
}
`;
}

function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

/**
 * @param describe The scene: the page's timing scene, the half-covered sky
 * with a lamp, whose ceiling is black and glows. A grey wall is added.
 */
export async function earlyOutChecks(device: GPUDevice, storage: ScreenStorage, settings: Parameters<typeof startRun>[2], view: DownView, describe: (scene: SceneApi) => void) {
    const withWall = (scene: SceneApi) => {
        describe(scene);
        // 2 m along x, 0.2 m high, across the view: rays from the floor beside it hit it.
        const wall = soupMesh(scene, rectangle([-1, 0, 0.3], [2, 0, 0], [0, 0.2, 0]), 'grey wall');
        scene.createInstance({ mesh: wall, materials: [scene.createMaterial({ albedo: [0.6, 0.6, 0.6], doubleSided: true, label: 'grey wall' })], transform: IDENTITY, label: 'grey wall' });
    };
    const run = await startRun(device, storage, { ...settings, fusedTrace: false }, view.side, withWall);
    const timer = new GpuTimer(device);
    const lanesAsBefore: GPUBuffer[] = [];
    try {
        await run.settle(view);
        await run.frames(view, FRAMES);
        const solver = run.technique.solver;
        const transport = run.technique.transport;
        assert(solver && transport, 'the technique should be prepared on the separate passes');
        const job = solver.deposits.rayJob();
        const { platform } = run;
        const kernel = await platform.kernels.computeKernel({
            label: 'rc-split-technique trace as before #148',
            modules: [platform.shade.module],
            code: referenceTraceWgsl(rayConeSpread(solver.probes.layout.cascades[solver.probes.layout.cascades.length - 1].bins)),
            entryPoint: ENTRY_POINT,
            ownGroups: [{ label: 'rc-split-technique trace as before #148, group 1', entries: referenceGroupEntries() }],
        });
        // A copy of the lanes for the reference to write its results into: the sources are the same.
        const copy = device.createBuffer({ label: 'rc-split-technique lanes as before #148', size: job.results.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        lanesAsBefore.push(copy);
        const group = device.createBindGroup({
            label: 'rc-split-technique trace as before #148',
            layout: kernel.ownLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: job.rays, size: job.count * RAY_BYTES } },
                { binding: 1, resource: { buffer: copy, size: job.count * LANE_BYTES } },
                { binding: 2, resource: { buffer: solver.probes.buffers.frame } },
            ],
        });
        const encodeReference = (encoder: GPUCommandEncoder, scope?: GpuTimerScope) => {
            const pass = encoder.beginComputePass({ label: 'rc-split-technique trace as before #148', timestampWrites: scope?.computePass('trace') });
            kernel.bind(pass);
            pass.setBindGroup(1, group);
            pass.dispatchWorkgroups(...linearDispatch(job.count, device.limits.maxComputeWorkgroupsPerDimension));
            pass.end();
        };

        // Both kernels on the frame's rays, the reference into the copy of the lanes.
        const encoder = device.createCommandEncoder({ label: 'rc-split-technique early-out comparison' });
        encoder.copyBufferToBuffer(job.results, 0, copy, 0, job.results.size);
        transport.encode(encoder, job);
        encodeReference(encoder);
        device.queue.submit([encoder.finish()]);
        const [rays, now, before] = await Promise.all([readBuffer(device, job.rays), readBuffer(device, job.results), readBuffer(device, copy)]);
        const rayFloats = new Float32Array(rays);
        const nowWords = new Uint32Array(now);
        const beforeWords = new Uint32Array(before);
        const nowFloats = new Float32Array(now);
        let traced = 0;
        let unequal = 0;
        let hitsWithoutAlbedo = 0;
        let hitsWithAlbedo = 0;
        for (let lane = 0; lane < job.count; lane++) {
            if (!(rayFloats[lane * (RAY_BYTES / 4) + RAY_FLOAT.tMax] > 0)) continue;
            traced++;
            const first = lane * (LANE_BYTES / 4) + LANE_WORD.result;
            for (let word = 0; word < RESULT_BYTES / 4; word++) if (nowWords[first + word] !== beforeWords[first + word]) unequal++;
            if (nowFloats[first + RESULT_FLOAT.distance] >= 0) {
                if (nowWords[first + RESULT_FLOAT.albedo] === 0) hitsWithoutAlbedo++;
                else hitsWithAlbedo++;
            }
        }
        assert(traced > 1000, `only ${traced} lanes were traced`);
        // Thousands of each, so both branches of the shading are compared (measured on the M5 Pro: about 122,000 and 20,000 of 262,144).
        assert(hitsWithoutAlbedo > MIN_HITS_OF_EACH && hitsWithAlbedo > MIN_HITS_OF_EACH, `the scene should have many hits with and without albedo: ${hitsWithoutAlbedo} and ${hitsWithAlbedo} of ${traced}`);
        assert(unequal === 0, `${unequal} result words differ from the trace as it was before the early-out`);

        // Timed, back to back, in turns first.
        await timer.ready;
        let timing: Record<string, unknown> = { skipped: 'the GPU timer is not available' };
        if (timer.enabled) {
            const scoped = (prefix: string): GpuTimerScope => ({ computePass: (name) => timer.computePass(prefix + name) });
            for (let round = 0; round < WARM_ROUNDS + ROUNDS; round++) {
                await timer.waitForFreeSlot();
                timer.beginFrame(round);
                const timed = device.createCommandEncoder({ label: 'rc-split-technique early-out timing' });
                const order = round % 2 === 0 ? (['now', 'before'] as const) : (['before', 'now'] as const);
                for (const which of order) {
                    if (which === 'now') transport.encode(timed, { ...job, timer: scoped('now/') });
                    else encodeReference(timed, scoped('before/'));
                }
                timer.resolve(timed);
                device.queue.submit([timed.finish()]);
                timer.readback();
            }
            await timer.drain();
            const samples = timer.takeSamples().filter((sample) => sample.frame >= WARM_ROUNDS);
            const of = (prefix: string) => samples.map((sample) => sample.passes.filter(({ name }) => name.startsWith(prefix)).reduce((sum, { gpuMs }) => sum + gpuMs, 0));
            timing = { rounds: samples.length, traceMedianMs: { withEarlyOut: median(of('now/')), asBefore: median(of('before/')) } };
        }
        return { tracedLanes: traced, hitsWithoutAlbedo, hitsWithAlbedo, unequalResultWords: unequal, timing };
    } finally {
        for (const buffer of lanesAsBefore) buffer.destroy();
        timer.dispose();
        run.dispose();
    }
}

/** The reference kernel's own group: the rays, the lanes and the frame constants, as the technique's trace kernel binds them. */
function referenceGroupEntries(): GPUBindGroupLayoutEntry[] {
    const compute = GPUShaderStage.COMPUTE;
    return [
        { binding: 0, visibility: compute, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: compute, buffer: { type: 'storage' } },
        { binding: 2, visibility: compute, buffer: { type: 'uniform', minBindingSize: FRAME_BYTES } },
    ];
}
