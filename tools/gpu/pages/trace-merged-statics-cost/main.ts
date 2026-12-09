/**
 * What merged static trees cost before they can be the default
 * (pmndrs/gi#244, follow-up of #53). #236 added `TraceLevers.mergedStatics`,
 * off by default, and timed only the trace kernels (merged was faster in
 * every ray set). This page measures the three costs the issue names, plus
 * DDGI's own passes, on a manifest scene loaded as the viewer loads it and
 * handed to the three adapter, with the lever off ("instanced") and on
 * ("merged"), interleaved: each round runs both, and the order flips every
 * round, so the laptop GPU's drift falls on both sides.
 *
 * Every mesh whose geometry no other mesh uses gets `userData.giStatic`, in
 * both modes (the hint means nothing with the lever off), so the only
 * difference between the two is the lever: what flipping the default would
 * change for a host that marks its statics. `@pmndrs/bvh` merges only
 * single-use meshes (docs/notes/2026-12-07-tracing-bvh-merges-only-single-use-statics.md).
 *
 * Per mode-run, on one platform made with `gpuTiming` off (as the trim
 * pages, so no readback of the platform's own runs in a frame):
 *
 * 1. **Load:** the platform made and prepared (kernels compiled; not timed,
 *    the same in both modes), then the scene handed over: from `new ThreeGI`
 *    until an update leaves nothing building (every tree and the top-level
 *    shape placed; the loop waits on `rays.whenBuilt()` between updates, the
 *    earliest a host could see them). Main-thread time: each update's own ms
 *    (the adapter's sync, the merge, the platform's encode), and the long
 *    tasks (50 ms or more) Chrome saw in that window. This is timed twice: a
 *    cold first handover in the page (what a host's first load sees; then
 *    disposed, with a WeakRef check of whether the platform could be
 *    collected), and the measured run's own handover after it.
 * 2. **Settle:** frames at a small fixed batch (UNITS probes) until nothing
 *    has built for `BUFFER_TRIM.settledFrames` frames and a few more, so the
 *    load's buffer trims are behind us.
 * 3. **Memory:** the page's JS heap after `gc()`, against the same before the
 *    handover (`performance.memory`, exact with the runner's
 *    `GPU_TEST_EXPOSE_GC=1`; tools/gpu/chrome.ts). A sanity probe at the
 *    start checks that this number sees ArrayBuffers. Also, by walking the
 *    trees' bookkeeping (`SceneTrees.meshes`, package internals, read only):
 *    the arrays merged-away meshes keep by reference, the arrays each merged
 *    group keeps for slicing its next version, and any other mesh still
 *    holding its arrays.
 * 4. **A static object that moves:** two objects (the median-sized and the
 *    90th-percentile-sized single-use mesh) moved by MOVE_DISTANCE, one
 *    after the other. BASELINE_FRAMES frames before each move, then frames
 *    one at a time until the object has left its group (merged: its group's
 *    tree without it placed) and nothing has built for
 *    `BUFFER_TRIM.settledFrames` frames and a few more (so a trim the move
 *    caused is caught). Per frame, as `trace-trim-split` (#225) took it:
 *    the update's CPU ms, submit-to-done wall ms, the GPU's own stamped span
 *    (`FrameProbe`), and the buffers made and big copies.
 *
 * Then, on a second platform made with `gpuTiming` on (the same lever):
 *
 * 5. **DDGI's passes:** after the trees are built, DDGI_WARM_FRAMES frames,
 *    then DDGI_TIMED_FRAMES frames at TIMED_UNITS probes each, up to
 *    DDGI_FRAMES_IN_FLIGHT recorded before waiting; per reported frame the
 *    `ddgi/trace` pass (probe rays, closest hit) and `ddgi/gi-direct` (hit
 *    shading's shadow rays, any hit) from `stats.passes`.
 *
 * Environment: `VITE_MERGED_COST_SCENES` (default `sponza,bistro-interior`),
 * `VITE_MERGED_COST_MODES` (default `instanced,merged`), `VITE_MERGED_COST_ROUNDS`
 * (default 2: both orders once), `VITE_MERGED_COST_DDGI=off` skips step 5.
 *
 * **One mode per page load for the heap numbers.** A disposed platform's JS
 * objects stayed on the heap in this page (the heap never fell after
 * `dispose`), so the second mode-run in a page starts on the first one's
 * leftovers, and the first handover in a page also frees what the file load
 * left behind. The timing holds therefore run the page once per mode
 * (`VITE_MERGED_COST_MODES=instanced`, then `merged`, ...), each in a fresh
 * browser, so both modes start alike; `heap.deltaMb` (settled less before the
 * handover) is the number to compare.
 *
 * Manual (needs the scene downloads). Timing: under the bench lock, on its own:
 *   GPU_TEST_EXPOSE_GC=1 node tools/reference/bench-lock.ts run --cpu-timed --what "merged statics cost" -- pnpm test:gpu --gpu nvidia --filter trace-merged-statics-cost --json <file>
 * Rows: node tools/gpu/pages/trace-merged-statics-cost/to-csv.ts <file> [--append]
 */

import { PerspectiveCamera, type BufferGeometry, type Mesh, type Object3D } from 'three/webgpu';
import { loadScene, type LoadedScene } from '../../../../apps/viewer/src/scene/load-scene.ts';
import { loadAllManifests } from '../../../../apps/viewer/src/scene/manifests.ts';
import type { FrameBudget } from '../../../../packages/core/src/platform/contract/frame.ts';
import { GIPlatformImpl } from '../../../../packages/core/src/platform/gi-platform.ts';
import { BUFFER_TRIM } from '../../../../packages/core/src/platform/scene/buffer-trim.ts';
import type { MergedStaticCounts } from '../../../../packages/core/src/platform/trace/ray-queries.ts';
import { DDGITechnique } from '../../../../packages/ddgi/src/ddgi-technique.ts';
import { ThreeGI } from '../../../../packages/three/src/three-gi.ts';
import type { SceneManifest } from '../../../../scenes/src/manifest.ts';
import { assert } from '../../client.ts';
import { environmentFor, yieldToCallbacks } from '../ddgi-shared/viewer-scene.ts';
import { runThreePage } from '../three-shared/harness.ts';
import { FrameProbe, type FrameStamps } from '../trace-bench/frame-probe.ts';
import { fullBrowserVersion } from '../trace-bench/run.ts';

const env = import.meta.env as Record<string, unknown>;

function list(text: unknown, fallback: readonly string[]): string[] {
    const names = (typeof text === 'string' ? text : '')
        .split(',')
        .map((name) => name.trim())
        .filter((name) => name !== '');
    return names.length > 0 ? names : [...fallback];
}

function wholeNumber(text: unknown, fallback: number, name: string): number {
    if (typeof text !== 'string' || text.trim() === '') return fallback;
    const value = Number(text);
    if (!Number.isInteger(value) || value < 1) throw new Error(`${name}: "${text}" is not a whole number of 1 or more`);
    return value;
}

const SCENES = list(env.VITE_MERGED_COST_SCENES, ['sponza', 'bistro-interior']);
const ROUNDS = wholeNumber(env.VITE_MERGED_COST_ROUNDS, 2, 'VITE_MERGED_COST_ROUNDS');
const MEASURE_DDGI_PASSES = env.VITE_MERGED_COST_DDGI !== 'off';
/** A first handover in the run's mode before the measured one (ColdHandover); `VITE_MERGED_COST_COLD=off` skips it. */
const COLD_HANDOVER = env.VITE_MERGED_COST_COLD !== 'off';
const MODES = list(env.VITE_MERGED_COST_MODES, ['instanced', 'merged']).map((name) => {
    if (name !== 'instanced' && name !== 'merged') throw new Error(`VITE_MERGED_COST_MODES: unknown mode "${name}" (instanced, merged)`);
    return name;
});

/** Probes a frame while settling and around the moves: small, so a frame's own GPU work is short beside a tree build (as the trim pages). */
const UNITS = 64;
/** Probes a frame for timing DDGI's passes: one round of the deferred trace's 1,024-probe rounds. */
const TIMED_UNITS = 1024;
const DDGI_WARM_FRAMES = 10;
const DDGI_TIMED_FRAMES = 160;
/**
 * Frames recorded before waiting for the GPU, as `volume.start` does. Waiting on every frame left the
 * RTX idle between frames, so nvidia-smi saw too few loaded samples for the clock rule to judge a hold;
 * four in flight keep it busy. A frame's pass times come back only if its readback is free, so not every
 * timed frame reports (MIN_REPORTED_SHARE).
 */
const DDGI_FRAMES_IN_FLIGHT = 4;
const MIN_REPORTED_SHARE = 0.2;
/** Paused frames after the timed ones, so the last timed frames' timestamps come back. */
const DDGI_FLUSH_FRAMES = 8;
/** Frames before each move, for its baseline. */
const BASELINE_FRAMES = 20;
/** Frames past `BUFFER_TRIM.settledFrames` with nothing building before a phase counts as settled (a trim waits a frame or two, #21). */
const FRAMES_AFTER_SETTLE = 10;
const MAX_SETTLE_FRAMES = 1200;
/** Updates the handover may take before the page gives up. */
const MAX_HANDOVER_UPDATES = 400;
/** How far a moved object goes, in scene units (metres in both scenes): a nudge, enough to change its transform. */
const MOVE_DISTANCE = 0.05;
/** Which single-use meshes move, by their place in the list sorted by triangle count. */
const MOVE_PERCENTILES = [0.5, 0.9] as const;
const MEGABYTE = 1_000_000;

export type Mode = 'instanced' | 'merged';

const round = (value: number, digits = 3) => Number(value.toFixed(digits));
const megabytes = (bytes: number) => round(bytes / MEGABYTE, 2);
function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length === 0 ? Number.NaN : sorted[Math.floor(sorted.length / 2)];
}
function percentile(values: readonly number[], share: number): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length === 0 ? Number.NaN : sorted[Math.min(sorted.length - 1, Math.floor(share * sorted.length))];
}
const sum = (values: readonly number[]) => values.reduce((total, value) => total + value, 0);

// ---------------------------------------------------------------------------
// The scene's statics
// ---------------------------------------------------------------------------

interface StaticMarks {
    /** Meshes marked `giStatic` (their geometry is used by them alone). */
    readonly marked: number;
    /** Meshes in the scene. */
    readonly meshes: number;
    /** The objects the move step moves, with where they started. */
    readonly targets: { readonly mesh: Mesh; readonly triangles: number; readonly startY: number }[];
}

function triangleCount(geometry: BufferGeometry): number {
    const index = geometry.getIndex();
    return Math.floor((index ? index.count : geometry.getAttribute('position').count) / 3);
}

/** Whether the object and all its parents are visible (a hidden instance never merges). */
function shown(object: Object3D): boolean {
    for (let node: Object3D | null = object; node; node = node.parent) if (!node.visible) return false;
    return true;
}

/** Marks every single-use mesh static (both modes; the lever decides), and picks the objects to move. */
function markStatics(loaded: LoadedScene): StaticMarks {
    const meshes: Mesh[] = [];
    loaded.scene.traverse((object) => {
        const mesh = object as Mesh & { isSkinnedMesh?: boolean; isInstancedMesh?: boolean };
        if (mesh.isMesh === true && mesh.isSkinnedMesh !== true) meshes.push(mesh);
    });
    // An InstancedMesh is many instances of one mesh: never single use.
    const users = new Map<BufferGeometry, number>();
    for (const mesh of meshes) {
        const instances = (mesh as Mesh & { isInstancedMesh?: boolean; count?: number }).isInstancedMesh === true ? 2 : 1;
        users.set(mesh.geometry, (users.get(mesh.geometry) ?? 0) + instances);
    }
    const singleUse = meshes.filter((mesh) => users.get(mesh.geometry) === 1);
    for (const mesh of singleUse) mesh.userData.giStatic = true;
    const movable = singleUse.filter(shown).sort((a, b) => triangleCount(a.geometry) - triangleCount(b.geometry));
    assert(movable.length >= MOVE_PERCENTILES.length, `only ${movable.length} shown single-use meshes`);
    const picked = new Set<Mesh>();
    for (const share of MOVE_PERCENTILES) {
        let index = Math.min(movable.length - 1, Math.floor(share * movable.length));
        // Two different objects, even in a small scene.
        while (picked.has(movable[index])) index = (index + 1) % movable.length;
        picked.add(movable[index]);
    }
    const targets = [...picked].map((mesh) => ({ mesh, triangles: triangleCount(mesh.geometry), startY: mesh.position.y }));
    return { marked: singleUse.length, meshes: meshes.length, targets };
}

function resetTargets(marks: StaticMarks): void {
    for (const target of marks.targets) {
        target.mesh.position.y = target.startY;
        target.mesh.updateMatrixWorld(true);
    }
}

// ---------------------------------------------------------------------------
// One platform, the scene handed over
// ---------------------------------------------------------------------------

interface Session {
    readonly mode: Mode;
    readonly platform: GIPlatformImpl;
    readonly ddgi: DDGITechnique;
    readonly threeGI: ThreeGI;
    frame(budget: FrameBudget): void;
    dispose(): void;
}

export interface LoadResult {
    /** From `new ThreeGI` to the update after which nothing builds. */
    readonly readyMs: number;
    readonly constructMs: number;
    readonly updates: number;
    readonly firstUpdateMs: number;
    readonly updateMsTotal: number;
    readonly updateMsMax: number;
    /** Long tasks (50 ms or more) on the main thread in that window; null where Chrome reports none. */
    readonly longTasks: { readonly count: number; readonly ms: number; readonly maxMs: number } | null;
    readonly lastGpuBuildMs: number;
    readonly topLevelSnapshotMs: number | null;
    readonly merged: MergedStaticCounts;
    readonly topLevelInstances: number;
    readonly gpuMemoryMb: Record<string, number>;
}

function watchLongTasks(): { stop(): LoadResult['longTasks'] } {
    const durations: number[] = [];
    let observer: PerformanceObserver | null = null;
    try {
        observer = new PerformanceObserver((entries) => {
            for (const entry of entries.getEntries()) durations.push(entry.duration);
        });
        observer.observe({ type: 'longtask' });
    } catch {
        observer = null;
    }
    return {
        stop() {
            if (!observer) return null;
            for (const entry of observer.takeRecords()) durations.push(entry.duration);
            observer.disconnect();
            return { count: durations.length, ms: round(sum(durations)), maxMs: round(Math.max(0, ...durations)) };
        },
    };
}

/** Makes the platform (lever by mode), prepares it, then hands the scene over and times it until the trees are ready. */
async function openSession(device: GPUDevice, manifest: SceneManifest, loaded: LoadedScene, camera: PerspectiveCamera, mode: Mode, gpuTiming: boolean): Promise<{ session: Session; load: LoadResult }> {
    const platform = new GIPlatformImpl(device, { label: `merged-cost ${manifest.id} ${mode}`, gpuTiming, traceLevers: { mergedStatics: mode === 'merged' } });
    const volume = manifest.volume;
    const ddgi = platform.addTechnique(new DDGITechnique({ volume: { center: volume.center, size: volume.size, spacing: volume.probeSpacing }, warmUpPasses: 0 }));
    platform.setOutput(ddgi);
    await platform.prepare();
    await device.queue.onSubmittedWorkDone();

    // The handover: the clock runs from here.
    const longTasks = watchLongTasks();
    const updateMs: number[] = [];
    const started = performance.now();
    const threeGI = new ThreeGI(platform, loaded.scene, { budget: { paused: true }, environment: environmentFor(manifest), warn: () => {} });
    const constructMs = performance.now() - started;
    const update = (): void => {
        const before = performance.now();
        threeGI.update(camera, 0);
        updateMs.push(performance.now() - before);
    };
    update();
    await device.queue.onSubmittedWorkDone();
    while (platform.rays.building) {
        assert(updateMs.length < MAX_HANDOVER_UPDATES, `${manifest.id} ${mode}: still building after ${updateMs.length} updates`);
        await platform.rays.whenBuilt();
        update();
        await device.queue.onSubmittedWorkDone();
    }
    const readyMs = performance.now() - started;
    const tasks = longTasks.stop();

    const memory = platform.rays.memory;
    const load: LoadResult = {
        readyMs: round(readyMs),
        constructMs: round(constructMs),
        updates: updateMs.length,
        firstUpdateMs: round(updateMs[0]),
        updateMsTotal: round(sum(updateMs)),
        updateMsMax: round(Math.max(...updateMs)),
        longTasks: tasks,
        lastGpuBuildMs: round(platform.rays.meshTreeCounts.lastGpuBuildMs),
        topLevelSnapshotMs: platform.rays.topLevelCounters ? round(platform.rays.topLevelCounters['last snapshot ms (main thread)']) : null,
        merged: platform.rays.mergedStaticCounts,
        topLevelInstances: platform.rays.topLevelInstanceCount,
        gpuMemoryMb: {
            nodes: megabytes(memory.nodes),
            nodesInUse: megabytes(memory.nodesInUse),
            triangles: megabytes(memory.triangles),
            trianglesInUse: megabytes(memory.trianglesInUse),
            topLevel: megabytes(memory.topLevel),
            total: megabytes(memory.total),
        },
    };
    if (mode === 'merged') assert(load.merged.groups > 0, `${manifest.id}: the mergedStatics lever is on, but nothing merged`);
    const session: Session = {
        mode,
        platform,
        ddgi,
        threeGI,
        frame(budget) {
            threeGI.budget = budget;
            threeGI.update(camera, 1 / 60);
        },
        dispose() {
            threeGI.dispose();
            platform.dispose();
        },
    };
    return { session, load };
}

/** The trim counters now (vertex, node, triangle), as one number: a trim in a frame shows as a rise. */
function trimTotal(platform: GIPlatformImpl): number {
    return platform.sceneCopy.vertexTrims + platform.rays.nodeTrims + platform.rays.triangleTrims;
}

/** Frames at UNITS until nothing has built for the settle count and a few more; returns the frames run and the trims seen. */
async function settle(session: Session, device: GPUDevice): Promise<{ frames: number; trims: number }> {
    const trimsBefore = trimTotal(session.platform);
    let lastBuilding = 0;
    let index = 0;
    for (; index < MAX_SETTLE_FRAMES; index++) {
        session.frame({ units: UNITS });
        await device.queue.onSubmittedWorkDone();
        await yieldToCallbacks();
        if (session.platform.rays.building) lastBuilding = index;
        else if (index - lastBuilding > BUFFER_TRIM.settledFrames + FRAMES_AFTER_SETTLE) break;
    }
    return { frames: index + 1, trims: trimTotal(session.platform) - trimsBefore };
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

/** The page's JS heap after two full collections, or null without the runner's `GPU_TEST_EXPOSE_GC=1`. */
async function heapBytes(): Promise<number | null> {
    const collect = (globalThis as { gc?: () => void }).gc;
    const memory = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
    if (typeof collect !== 'function' || !memory) return null;
    collect();
    await yieldToCallbacks();
    collect();
    return memory.usedJSHeapSize;
}

export interface ArraysHeld {
    /** Unique ArrayBuffers reachable, and their bytes (a view into a bigger buffer keeps all of it). */
    readonly buffers: number;
    readonly bufferMb: number;
    /** The views' own bytes. */
    readonly viewMb: number;
}

/** Collects the ArrayBuffers (and views) reachable from `value` through plain objects and arrays, a few levels deep. */
function collectArrays(value: unknown, buffers: Set<ArrayBufferLike>, views: Set<ArrayBufferView>, depth = 0): void {
    if (value === null || typeof value !== 'object' || depth > 4) return;
    if (ArrayBuffer.isView(value)) {
        buffers.add(value.buffer);
        views.add(value);
        return;
    }
    if (value instanceof ArrayBuffer) {
        buffers.add(value);
        return;
    }
    const children = Array.isArray(value) ? value : Object.values(value as Record<string, unknown>);
    for (const child of children) collectArrays(child, buffers, views, depth + 1);
}

function arraysHeld(buffers: Set<ArrayBufferLike>, views: Set<ArrayBufferView>): ArraysHeld {
    return {
        buffers: buffers.size,
        bufferMb: megabytes(sum([...buffers].map((buffer) => buffer.byteLength))),
        viewMb: megabytes(sum([...views].map((view) => view.byteLength))),
    };
}

/** What `SceneTrees` keeps of a mesh (package internals, read only: `SceneTrees.meshes`). */
interface TreeMeshState {
    readonly group: number;
    readonly geometry: unknown;
    readonly merge: unknown;
    readonly mergedInto: number | null;
}

export interface TreeArrays {
    readonly mergedAwayMeshes: number;
    readonly mergedAway: ArraysHeld;
    readonly groups: number;
    readonly groupVersions: ArraysHeld;
    /** Meshes with a tree of their own that still hold their arrays (none expected once their GPU tree is in). */
    readonly otherMeshesHolding: number;
    readonly other: ArraysHeld;
}

function treeArrays(platform: GIPlatformImpl): TreeArrays | null {
    const trees = (platform.rays as unknown as { trees: { meshes: Map<number, TreeMeshState> } | null }).trees;
    if (!trees) return null;
    const mergedAway = { buffers: new Set<ArrayBufferLike>(), views: new Set<ArrayBufferView>() };
    const groups = { buffers: new Set<ArrayBufferLike>(), views: new Set<ArrayBufferView>() };
    const other = { buffers: new Set<ArrayBufferLike>(), views: new Set<ArrayBufferView>() };
    let mergedAwayMeshes = 0;
    let groupCount = 0;
    let otherMeshesHolding = 0;
    for (const state of trees.meshes.values()) {
        if (state.group >= 0) {
            groupCount++;
            collectArrays([state.geometry, state.merge], groups.buffers, groups.views);
        } else if (state.mergedInto !== null) {
            mergedAwayMeshes++;
            collectArrays(state.geometry, mergedAway.buffers, mergedAway.views);
        } else if (state.geometry !== null) {
            otherMeshesHolding++;
            collectArrays(state.geometry, other.buffers, other.views);
        }
    }
    return {
        mergedAwayMeshes,
        mergedAway: arraysHeld(mergedAway.buffers, mergedAway.views),
        groups: groupCount,
        groupVersions: arraysHeld(groups.buffers, groups.views),
        otherMeshesHolding,
        other: arraysHeld(other.buffers, other.views),
    };
}

/** Checks that `performance.memory` sees ArrayBuffers: a 64 MB array should move it by about 64 MB. */
async function heapSanity(): Promise<{ allocatedMb: number; seenMb: number } | null> {
    const before = await heapBytes();
    if (before === null) return null;
    const block = new Float32Array(16 * 1024 * 1024);
    block.fill(1);
    const after = await heapBytes();
    const result = { allocatedMb: megabytes(block.byteLength), seenMb: megabytes((after ?? before) - before) };
    // Kept alive until here, so the second collection can't take it.
    if (block[0] !== 1) throw new Error('unreachable');
    return result;
}

// ---------------------------------------------------------------------------
// A static object that moves
// ---------------------------------------------------------------------------

interface ProbedFrame {
    readonly index: number;
    readonly cpuMs: number;
    readonly wallMs: number;
    readonly gpuSpanMs: number;
    readonly building: boolean;
    readonly unmerged: number;
    readonly regroups: number;
    readonly trims: number;
    readonly stamps: FrameStamps;
}

async function probedFrame(session: Session, device: GPUDevice, probe: FrameProbe, index: number): Promise<ProbedFrame> {
    probe.beginFrame();
    const started = performance.now();
    session.frame({ units: UNITS });
    const submitted = performance.now();
    await device.queue.onSubmittedWorkDone();
    const done = performance.now();
    const stamps = await probe.endFrame();
    const rays = session.platform.rays;
    const merged = rays.mergedStaticCounts;
    return {
        index,
        cpuMs: submitted - started,
        wallMs: done - submitted,
        gpuSpanMs: stamps.gpuSpanMs,
        building: rays.building,
        unmerged: merged.unmerged,
        regroups: merged.regroups,
        trims: trimTotal(session.platform),
        stamps,
    };
}

function describeFrame(frame: ProbedFrame) {
    return {
        frame: frame.index,
        cpuMs: round(frame.cpuMs),
        wallMs: round(frame.wallMs),
        gpuSpanMs: round(frame.gpuSpanMs),
        building: frame.building,
        unmerged: frame.unmerged,
        regroups: frame.regroups,
        buffersCreated: frame.stamps.calls.buffersCreated,
        bigBuffersMb: frame.stamps.calls.bigBuffersCreated,
        bytesCreatedMb: megabytes(frame.stamps.calls.bytesCreated),
        createBufferCpuMs: round(frame.stamps.calls.createBufferCpuMs),
        bigCopiesMb: frame.stamps.calls.bigCopies,
        bigCopyGpuMs: frame.stamps.bigCopyGpuMs,
        writeBufferMb: megabytes(frame.stamps.calls.writeBufferBytes),
        mapAsyncs: frame.stamps.calls.mapAsyncs,
    };
}

export interface MoveResult {
    readonly triangles: number;
    readonly baseline: { readonly cpuMs: number; readonly wallMs: number; readonly gpuSpanMs: number };
    /** The move's own frame. */
    readonly moveFrame: ReturnType<typeof describeFrame>;
    /** Frames from the move to the one whose update placed the group's tree without the object (merged); null when instanced. */
    readonly framesToSwitch: number | null;
    readonly worstFrame: ReturnType<typeof describeFrame>;
    /** Frame time above the baseline's median, summed over the frames up to and including the switch (instanced: the move's frame). */
    readonly extraToSwitch: { readonly cpuMs: number; readonly wallMs: number; readonly gpuSpanMs: number };
    /** The same over every frame after the move, until settled (trims included). */
    readonly extraUntilSettled: { readonly cpuMs: number; readonly wallMs: number; readonly gpuSpanMs: number };
    readonly buildingFrames: number;
    readonly framesRun: number;
    readonly trimFrames: ReturnType<typeof describeFrame>[];
    /** Every frame from the move to two past the switch. */
    readonly frames: ReturnType<typeof describeFrame>[];
}

async function measureMove(session: Session, device: GPUDevice, probe: FrameProbe, target: StaticMarks['targets'][number]): Promise<MoveResult> {
    const baseline: ProbedFrame[] = [];
    for (let index = 0; index < BASELINE_FRAMES; index++) {
        baseline.push(await probedFrame(session, device, probe, index - BASELINE_FRAMES));
        await yieldToCallbacks();
    }
    const unmergedBefore = session.platform.rays.mergedStaticCounts.unmerged;
    const trimsBefore = trimTotal(session.platform);

    target.mesh.position.y = target.startY + MOVE_DISTANCE;
    target.mesh.updateMatrixWorld(true);

    const frames: ProbedFrame[] = [];
    let lastBuilding = 0;
    let switchIndex: number | null = null;
    for (let index = 0; index < MAX_SETTLE_FRAMES; index++) {
        const frame = await probedFrame(session, device, probe, index);
        frames.push(frame);
        await yieldToCallbacks();
        if (frame.building) lastBuilding = index;
        if (switchIndex === null && frame.unmerged > unmergedBefore) switchIndex = index;
        const left = session.mode === 'instanced' || switchIndex !== null;
        if (left && !frame.building && index - lastBuilding > BUFFER_TRIM.settledFrames + FRAMES_AFTER_SETTLE) break;
    }
    if (session.mode === 'merged') assert(switchIndex !== null, `the moved object (${target.triangles} triangles) never left its group in ${frames.length} frames`);

    const base = {
        cpuMs: median(baseline.map((frame) => frame.cpuMs)),
        wallMs: median(baseline.map((frame) => frame.wallMs)),
        gpuSpanMs: median(baseline.map((frame) => frame.gpuSpanMs)),
    };
    const extra = (span: readonly ProbedFrame[]) => ({
        cpuMs: round(sum(span.map((frame) => Math.max(0, frame.cpuMs - base.cpuMs)))),
        wallMs: round(sum(span.map((frame) => Math.max(0, frame.wallMs - base.wallMs)))),
        gpuSpanMs: round(sum(span.map((frame) => Math.max(0, frame.gpuSpanMs - base.gpuSpanMs)))),
    });
    const lastShown = switchIndex ?? 0;
    const worst = frames.reduce((worstSoFar, frame) => (frame.wallMs > worstSoFar.wallMs ? frame : worstSoFar), frames[0]);
    const trimFrames = frames.filter((frame, index) => frame.trims > (index === 0 ? trimsBefore : frames[index - 1].trims));
    return {
        triangles: target.triangles,
        baseline: { cpuMs: round(base.cpuMs), wallMs: round(base.wallMs), gpuSpanMs: round(base.gpuSpanMs) },
        moveFrame: describeFrame(frames[0]),
        framesToSwitch: switchIndex,
        worstFrame: describeFrame(worst),
        extraToSwitch: extra(frames.slice(0, lastShown + 1)),
        extraUntilSettled: extra(frames),
        buildingFrames: frames.filter((frame) => frame.building).length,
        framesRun: frames.length,
        trimFrames: trimFrames.map(describeFrame),
        frames: frames.slice(0, lastShown + 3).map(describeFrame),
    };
}

// ---------------------------------------------------------------------------
// DDGI's own passes
// ---------------------------------------------------------------------------

const TRACE_PASS = 'ddgi/trace';
const DIRECT_PASS = 'ddgi/gi-direct';
const PROBES_UPDATED = 'probes updated';

export interface DdgiPasses {
    readonly directLight: string | undefined;
    readonly frames: number;
    readonly probesPerFrameMedian: number;
    readonly traceMs: { readonly median: number; readonly p90: number };
    /** Null when hit shading runs inside the trace (`directLight: 'inline'`). */
    readonly directMs: { readonly median: number; readonly p90: number } | null;
}

async function measureDdgiPasses(device: GPUDevice, manifest: SceneManifest, loaded: LoadedScene, camera: PerspectiveCamera, mode: Mode): Promise<DdgiPasses> {
    const { session } = await openSession(device, manifest, loaded, camera, mode, true);
    try {
        // Sums by platform frame and pass name; a frame's list is complete each time, so later sums replace earlier ones.
        const byFrame = new Map<number, Map<string, number>>();
        const probesByFrame = new Map<number, number>();
        const note = () => {
            const stats = session.platform.stats;
            probesByFrame.set(stats.frame, session.ddgi.counters[PROBES_UPDATED] ?? 0);
            const sums = new Map<number, Map<string, number>>();
            for (const pass of stats.passes) {
                if (pass.gpuMs === undefined || !(pass.gpuMs >= 0)) continue;
                let passes = sums.get(pass.frame);
                if (!passes) {
                    passes = new Map();
                    sums.set(pass.frame, passes);
                }
                passes.set(pass.name, (passes.get(pass.name) ?? 0) + pass.gpuMs);
            }
            for (const [frame, passes] of sums) byFrame.set(frame, passes);
        };
        const timedFrames: number[] = [];
        for (let index = 0; index < DDGI_WARM_FRAMES + DDGI_TIMED_FRAMES; index++) {
            session.frame({ units: TIMED_UNITS });
            if (index >= DDGI_WARM_FRAMES) timedFrames.push(session.platform.stats.frame);
            if (index % DDGI_FRAMES_IN_FLIGHT === DDGI_FRAMES_IN_FLIGHT - 1) await device.queue.onSubmittedWorkDone();
            await yieldToCallbacks();
            note();
        }
        for (let index = 0; index < DDGI_FLUSH_FRAMES; index++) {
            session.frame({ paused: true });
            await device.queue.onSubmittedWorkDone();
            await yieldToCallbacks();
            note();
        }
        const trace = timedFrames.map((frame) => byFrame.get(frame)?.get(TRACE_PASS)).filter((ms): ms is number => ms !== undefined);
        const direct = timedFrames.map((frame) => byFrame.get(frame)?.get(DIRECT_PASS)).filter((ms): ms is number => ms !== undefined);
        assert(trace.length >= DDGI_TIMED_FRAMES * MIN_REPORTED_SHARE, `${manifest.id} ${mode}: only ${trace.length} of ${DDGI_TIMED_FRAMES} frames reported ${TRACE_PASS}`);
        return {
            directLight: session.ddgi.directLight,
            frames: trace.length,
            probesPerFrameMedian: median(timedFrames.map((frame) => probesByFrame.get(frame) ?? 0)),
            traceMs: { median: round(median(trace)), p90: round(percentile(trace, 0.9)) },
            directMs: direct.length > 0 ? { median: round(median(direct)), p90: round(percentile(direct, 0.9)) } : null,
        };
    } finally {
        session.dispose();
    }
}

// ---------------------------------------------------------------------------
// One mode-run, and the page
// ---------------------------------------------------------------------------

export interface ModeRun {
    readonly scene: string;
    readonly round: number;
    readonly mode: Mode;
    /** 0: this mode ran first in its round. */
    readonly orderInRound: number;
    readonly load: LoadResult;
    readonly settle: { readonly frames: number; readonly trims: number };
    /**
     * The page's heap (after gc) before the handover and once settled; `deltaMb` is what the platform and the
     * adapter hold (compare it between modes in fresh pages: see the file comment). `afterDisposeMb` is after the
     * moves and `dispose`, and `heldMb` settled less that: a disposed platform that freed its arrays shows a
     * positive `heldMb`; one still reachable shows the moves' own growth, negative.
     */
    readonly heap: { readonly beforeMb: number; readonly settledMb: number; readonly deltaMb: number; readonly afterDisposeMb: number | null; readonly heldMb: number | null } | null;
    readonly treeArrays: TreeArrays | null;
    readonly moves: MoveResult[];
    readonly ddgiPasses: DdgiPasses | null;
    readonly runMs: number;
    /** The first handover in the page, same mode (see {@link coldHandover}); null when not run. */
    readonly cold: ColdHandover | null;
}

/**
 * The page's first handover, in the run's own mode: the load a host sees (cold: first compile of the
 * adapter's code paths, the textures' first upload). Then disposed, so the measured run's heap starts
 * after what the file load left behind was freed (the first handover frees some of it, which made the
 * heap's before-and-after meaningless on the first run). Whether the disposed platform and its trees
 * could be collected is checked with WeakRefs after two full collections.
 */
export interface ColdHandover {
    readonly load: LoadResult;
    /** After dispose and gc: false means something still holds it. Null without gc(). */
    readonly platformCollected: boolean | null;
    readonly treesCollected: boolean | null;
}

async function coldHandover(device: GPUDevice, manifest: SceneManifest, loaded: LoadedScene, camera: PerspectiveCamera, mode: Mode): Promise<ColdHandover> {
    const { session, load } = await openSession(device, manifest, loaded, camera, mode, false);
    const trees = (session.platform.rays as unknown as { trees: object | null }).trees;
    const platformRef = new WeakRef(session.platform);
    const treesRef = trees ? new WeakRef(trees) : null;
    session.dispose();
    await device.queue.onSubmittedWorkDone();
    // The session's own closures go out of scope here; only what the platform left behind can hold them.
    const heap = await heapBytes();
    return {
        load,
        platformCollected: heap === null ? null : platformRef.deref() === undefined,
        treesCollected: heap === null || !treesRef ? null : treesRef.deref() === undefined,
    };
}

async function runMode(device: GPUDevice, probe: FrameProbe, manifest: SceneManifest, loaded: LoadedScene, marks: StaticMarks, camera: PerspectiveCamera, mode: Mode, roundIndex: number, orderInRound: number, log: (line: string) => void): Promise<ModeRun> {
    const runStarted = performance.now();
    resetTargets(marks);
    const cold = COLD_HANDOVER ? await coldHandover(device, manifest, loaded, camera, mode) : null;
    if (cold) log(`${manifest.id} ${mode}: cold handover ready in ${cold.load.readyMs} ms (${cold.load.updateMsTotal} ms in updates); after dispose and gc, platform collected: ${cold.platformCollected}, trees collected: ${cold.treesCollected}`);
    const heapBefore = await heapBytes();
    const { session, load } = await openSession(device, manifest, loaded, camera, mode, false);
    let settled: ModeRun['settle'];
    let heap: ModeRun['heap'] = null;
    let arrays: TreeArrays | null;
    const moves: MoveResult[] = [];
    try {
        log(
            `${manifest.id} ${mode} (round ${roundIndex}): ready in ${load.readyMs} ms (${load.updates} updates, ${load.updateMsTotal} ms in them, first ${load.firstUpdateMs}; ` +
                `long tasks ${load.longTasks ? `${load.longTasks.count} / ${load.longTasks.ms} ms` : 'n/a'}); merged ${load.merged.instances} instances into ${load.merged.groups} group(s), ` +
                `${load.merged.meshesMergedAway} meshes merged away; top level ${load.topLevelInstances}; GPU trees ${load.gpuMemoryMb.total} MB`,
        );
        settled = await settle(session, device);
        await device.queue.onSubmittedWorkDone();
        const heapSettled = await heapBytes();
        if (heapBefore !== null && heapSettled !== null) heap = { beforeMb: megabytes(heapBefore), settledMb: megabytes(heapSettled), deltaMb: megabytes(heapSettled - heapBefore), afterDisposeMb: null, heldMb: null };
        arrays = treeArrays(session.platform);
        log(
            `  settled after ${settled.frames} frames (${settled.trims} trims); heap ${heap ? `+${heap.deltaMb} MB (${heap.beforeMb} before the handover, ${heap.settledMb} settled)` : 'n/a (run with GPU_TEST_EXPOSE_GC=1)'}; ` +
                `arrays kept: merged-away ${arrays?.mergedAwayMeshes ?? 0} meshes ${arrays?.mergedAway.bufferMb ?? 0} MB, groups ${arrays?.groupVersions.bufferMb ?? 0} MB, other ${arrays?.otherMeshesHolding ?? 0} meshes ${arrays?.other.bufferMb ?? 0} MB`,
        );
        for (const target of marks.targets) {
            const move = await measureMove(session, device, probe, target);
            moves.push(move);
            log(
                `  move (${move.triangles} triangles): move frame CPU ${move.moveFrame.cpuMs} / wall ${move.moveFrame.wallMs} / GPU ${move.moveFrame.gpuSpanMs} ms (baseline ${move.baseline.cpuMs} / ${move.baseline.wallMs} / ${move.baseline.gpuSpanMs}); ` +
                    `switch after ${move.framesToSwitch ?? '-'} frames; worst frame ${move.worstFrame.frame}: ${move.worstFrame.cpuMs} / ${move.worstFrame.wallMs} / ${move.worstFrame.gpuSpanMs} ms; ` +
                    `extra to switch ${move.extraToSwitch.cpuMs} / ${move.extraToSwitch.wallMs} / ${move.extraToSwitch.gpuSpanMs} ms; until settled ${move.extraUntilSettled.wallMs} ms wall; ${move.trimFrames.length} trim frames`,
            );
        }
    } finally {
        session.dispose();
    }
    const heapAfterDispose = await heapBytes();
    if (heap && heapAfterDispose !== null) {
        heap = { ...heap, afterDisposeMb: megabytes(heapAfterDispose), heldMb: round(heap.settledMb - megabytes(heapAfterDispose), 2) };
        log(`  heap after dispose ${heap.afterDisposeMb} MB: the platform and adapter held ${heap.heldMb} MB`);
    }
    resetTargets(marks);
    const ddgiPasses = MEASURE_DDGI_PASSES ? await measureDdgiPasses(device, manifest, loaded, camera, mode) : null;
    if (ddgiPasses) log(`  DDGI passes (${ddgiPasses.probesPerFrameMedian} probes a frame, ${ddgiPasses.frames} frames): ${TRACE_PASS} ${ddgiPasses.traceMs.median} ms, ${DIRECT_PASS} ${ddgiPasses.directMs?.median ?? 'n/a'} ms (medians)`);
    return { scene: manifest.id, round: roundIndex, mode, orderInRound, load, settle: settled, heap, treeArrays: arrays, moves, ddgiPasses, runMs: round(performance.now() - runStarted), cold };
}


await runThreePage(async ({ device, data, log: logLine }) => {
    const log = (line: string): void => {
        logLine(line);
        console.log(line);
    };
    assert(device.features.has('timestamp-query'), 'this page needs timestamp-query');
    data.benchmark = 'trace-merged-statics-cost';
    data.userAgent = navigator.userAgent;
    data.browserVersion = await fullBrowserVersion();
    data.settings = { scenes: SCENES, rounds: ROUNDS, units: UNITS, timedUnits: TIMED_UNITS, moveDistance: MOVE_DISTANCE, settledFrames: BUFFER_TRIM.settledFrames, ddgiPasses: MEASURE_DDGI_PASSES };
    // Before any platform: the platform's device view binds each method at its first use (frame-probe.ts).
    const probe = new FrameProbe(device);
    data.heapSanity = await heapSanity();
    log(`heap sanity: ${data.heapSanity ? JSON.stringify(data.heapSanity) : 'no gc() (run with GPU_TEST_EXPOSE_GC=1): heap numbers skipped'}`);

    const runs: ModeRun[] = [];
    const scenes: Record<string, unknown>[] = [];
    data.runs = runs;
    data.scenes = scenes;
    const manifests = loadAllManifests();
    for (const sceneId of SCENES) {
        const manifest = manifests.find((entry) => entry.id === sceneId);
        assert(manifest, `no manifest ${sceneId}`);
        const loadStarted = performance.now();
        const loaded = await loadScene(manifest, () => {});
        const marks = markStatics(loaded);
        const bookmark = manifest.cameras[0];
        const camera = new PerspectiveCamera(bookmark.fovYDeg, 1, 0.05, loaded.diagonal * 2);
        camera.position.set(...bookmark.position);
        camera.lookAt(...bookmark.target);
        camera.updateMatrixWorld();
        scenes.push({ scene: sceneId, fileLoadMs: round(performance.now() - loadStarted), meshes: marks.meshes, markedStatic: marks.marked, moved: marks.targets.map((target) => ({ name: target.mesh.name, triangles: target.triangles })) });
        log(`${sceneId}: ${marks.marked} of ${marks.meshes} meshes marked static; moving ${marks.targets.map((target) => `${target.mesh.name || '(unnamed)'} (${target.triangles} triangles)`).join(' and ')}`);
        for (let roundIndex = 0; roundIndex < ROUNDS; roundIndex++) {
            const order: Mode[] = roundIndex % 2 === 0 ? MODES : [...MODES].reverse();
            for (const [orderInRound, mode] of order.entries()) runs.push(await runMode(device, probe, manifest, loaded, marks, camera, mode, roundIndex, orderInRound, log));
        }
    }
});
