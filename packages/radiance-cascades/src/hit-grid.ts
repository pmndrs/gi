/**
 * Split RC's hit grid on the GPU (bounce source `'hit-grid'`): a world-space
 * hash grid of surface irradiance that Split RC fills from its own samples
 * and reads at its rays' hits. `hit-grid-rule.ts` explains what it holds and
 * why; `wgsl/hit-grid.ts` holds the passes.
 *
 * It owns one buffer, the grid (`cells`, 12 MiB at the default 2^18 cells),
 * made only for a solver with this source: no other source's buffers or
 * shaders change. The look-up's counts are two words of the probe storage,
 * as the world cache's are (`surfaceLightCounts`), so `readStats()` reports
 * them the same way; the grid's own counts are its buffer's first words.
 *
 * A frame, on the separate passes only (the fused kernel has no storage
 * buffer to spare, as with the other sources that are not the cascades):
 * `seedNewProbes` after the history's ageing (with `newProbeSeedRays` only),
 * `addLight` after the trace and before the deposit, `update` after the
 * shading, which the solver calls itself (`solver.ts`). The response to
 * changes (`changeKeptSamples`) is in `update`'s resolve.
 */

import { binSumsEntries, binSumsLayoutEntries } from './deposits.ts';
import { LINEAR_WORKGROUP_SIZE, linearDispatch } from './dispatch.ts';
import { GPU_BUFFER_USAGE, GPU_MAP_MODE, GPU_SHADER_STAGE } from './gpu-constants.ts';
import { HIT_GRID_HEADER, HIT_GRID_HEADER_WORDS, hitGridBytes, resolveHitGridSettings, type SplitRcHitGridSettings } from './hit-grid-rule.ts';
import type { SplitRcProbes, SplitRcScreen } from './probes.ts';
import type { SplitRcRays } from './rays.ts';
import { beginPass, type GpuTimerScope } from './timing.ts';
import {
    HIT_GRID_BINDING,
    HIT_GRID_GROUP,
    HIT_GRID_SCREEN_BINDING,
    HIT_GRID_SEED_BINDING,
    HIT_GRID_SEED_GROUP,
    splitRcHitGridLookupWgsl,
    splitRcHitGridSeedWgsl,
    splitRcHitGridUpdateWgsl,
} from './wgsl/hit-grid.ts';

const COMPUTE = GPU_SHADER_STAGE.COMPUTE;

/** What the grid's passes counted in the last frame, from its buffer's header (`HIT_GRID_HEADER`). */
export interface SplitRcHitGridStats {
    /** Samples that found neither their cell nor an empty slot in their walk: more than a few means the table is too small. */
    dropped: number;
    /** Cells claimed this frame. */
    born: number;
    /** Cells holding a key after the frame. */
    live: number;
    /** Cells freed this frame: too long without a sample. */
    freed: number;
    /** The table's cells. */
    cells: number;
}

interface HitGridPipelines {
    addHitGridLight: GPUComputePipeline;
    fillHitGrid: GPUComputePipeline;
    resolveHitGrid: GPUComputePipeline;
}

/** The history a grid that seeds new probes writes their first sums into: the deposits' buffer, and how it is bound. */
export interface SplitRcSeedHistory {
    binSums: GPUBuffer;
    /** The first direction of the history's second range, or null when it is bound whole (`SplitRcDeposits.cutBin`). */
    cutBin: number | null;
}

/** The pass that seeds new probes (`newProbeSeedRays`), and its group over the history and the grid. */
interface SeedPass {
    pipeline: GPUComputePipeline;
    group: GPUBindGroup;
}

/** The bind groups made for the current ray buffers and screen textures, made again when either is replaced. */
interface HitGridGroups {
    lanes: GPUBuffer;
    lookup: GPUBindGroup;
    update: GPUBindGroup;
}

/** The history's two bindings in the seeding pass's group. */
const SEED_SUMS_BINDINGS = { binding: HIT_GRID_SEED_BINDING.binSums, highBinding: HIT_GRID_SEED_BINDING.binSumsHigh };

/**
 * Compiles the pass that seeds new probes (`wgsl/hit-grid.ts`,
 * `splitRcHitGridSeedWgsl`). Groups 0 and 1 are the probe storage and the
 * pass's cascade, as in the history's ageing; its own group holds the
 * history and the grid, made once the grid's buffer is (`groupFor`).
 */
async function compileSeedPass(
    device: GPUDevice,
    probes: SplitRcProbes,
    settings: SplitRcHitGridSettings,
    seedRays: number,
    history: SplitRcSeedHistory,
): Promise<{ pipeline: GPUComputePipeline; groupFor(cells: GPUBuffer): GPUBindGroup }> {
    const groupLayout = device.createBindGroupLayout({
        label: 'Split RC hit grid seed',
        entries: [...binSumsLayoutEntries(history.cutBin, SEED_SUMS_BINDINGS, 'storage'), { binding: HIT_GRID_SEED_BINDING.cells, visibility: COMPUTE, buffer: { type: 'read-only-storage' } }],
    });
    const groups: GPUBindGroupLayout[] = [];
    groups[HIT_GRID_SEED_GROUP.probes] = probes.probeGroupLayout;
    groups[HIT_GRID_SEED_GROUP.pass] = probes.passGroupLayout;
    groups[HIT_GRID_SEED_GROUP.seed] = groupLayout;
    const module = device.createShaderModule({ label: 'Split RC hit grid seed', code: probes.shaderHead + splitRcHitGridSeedWgsl({ grid: settings, seedRays, cutBin: history.cutBin }) });
    const pipeline = await device.createComputePipelineAsync({
        label: 'Split RC seedNewProbes',
        layout: device.createPipelineLayout({ label: 'Split RC hit grid seed', bindGroupLayouts: groups }),
        compute: { module, entryPoint: 'seedNewProbes' },
    });
    return {
        pipeline,
        groupFor: (cells) =>
            device.createBindGroup({
                label: 'Split RC hit grid seed',
                layout: groupLayout,
                entries: [...binSumsEntries(history.binSums, history.cutBin, SEED_SUMS_BINDINGS), { binding: HIT_GRID_SEED_BINDING.cells, resource: { buffer: cells } }],
            }),
    };
}

export class SplitRcHitGrid {
    private groups: HitGridGroups | null = null;
    private screenGroup: { views: readonly GPUTextureView[]; group: GPUBindGroup } | null = null;
    /** Set by `reset`: the grid is emptied at the next frame, in its encoder. */
    private clearPending = false;

    private constructor(
        private readonly device: GPUDevice,
        private readonly probes: SplitRcProbes,
        private readonly rays: SplitRcRays,
        readonly settings: SplitRcHitGridSettings,
        /** The grid: the header's counts, then the cells (`hit-grid-rule.ts`). Can be copied from. */
        readonly cells: GPUBuffer,
        private readonly layouts: { lookup: GPUBindGroupLayout; update: GPUBindGroupLayout; screen: GPUBindGroupLayout },
        private readonly pipelines: HitGridPipelines,
        /** The look-up's two counts' first byte within the probe storage, and their bytes. */
        private readonly counts: { offset: number; bytes: number },
        /** With `newProbeSeedRays`, the pass that seeds new probes; null without. */
        private readonly seed: SeedPass | null,
    ) {}

    /**
     * Makes the grid and compiles its passes, for a probe store made with
     * `surfaceLightCounts` and rays in a buffer of their own.
     *
     * With `newProbeSeedRays` it also compiles the pass that seeds new
     * probes, which writes into `history` (the deposits' sums).
     *
     * @throws RangeError for settings outside their ranges.
     * @throws Error for a store without the counts, rays kept in the lanes' records, or seeding without the history.
     */
    static async create(device: GPUDevice, probes: SplitRcProbes, rays: SplitRcRays, partialSettings: Partial<SplitRcHitGridSettings> = {}, history?: SplitRcSeedHistory): Promise<SplitRcHitGrid> {
        const settings = resolveHitGridSettings(partialSettings);
        const counts = probes.storageLayout.surfaceLightCounts;
        if (!counts) throw new Error("Split RC: the hit grid counts its look-ups in the probe storage, which needs a store made with surfaceLightCounts (bounceSource 'hit-grid')");
        if (rays.placement !== 'own-buffer') throw new Error("Split RC: the hit grid runs on the separate passes only, where the rays are a buffer of their own");
        if (settings.newProbeSeedRays !== null && !history) throw new Error('Split RC: a hit grid that seeds new probes (newProbeSeedRays) needs the history it writes their sums into');

        const lookup = device.createBindGroupLayout({
            label: 'Split RC hit grid look-up',
            entries: [
                { binding: HIT_GRID_BINDING.rayGrid, visibility: COMPUTE, buffer: { type: 'uniform' } },
                { binding: HIT_GRID_BINDING.rays, visibility: COMPUTE, buffer: { type: 'storage' } },
                { binding: HIT_GRID_BINDING.lanes, visibility: COMPUTE, buffer: { type: 'storage' } },
                { binding: HIT_GRID_BINDING.cells, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
            ],
        });
        const update = device.createBindGroupLayout({
            label: 'Split RC hit grid update',
            entries: [
                { binding: HIT_GRID_BINDING.rayGrid, visibility: COMPUTE, buffer: { type: 'uniform' } },
                { binding: HIT_GRID_BINDING.rays, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: HIT_GRID_BINDING.lanes, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: HIT_GRID_BINDING.cells, visibility: COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        // The screen's positions and normals as every Split RC pass binds them, and the shaded irradiance.
        const screen = device.createBindGroupLayout({
            label: 'Split RC hit grid screen',
            entries: [
                { binding: HIT_GRID_SCREEN_BINDING.worldPosition, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' } },
                { binding: HIT_GRID_SCREEN_BINDING.worldNormal, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' } },
                { binding: HIT_GRID_SCREEN_BINDING.shaded, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float' } },
            ],
        });
        const pipelineLayout = (label: string, groups: GPUBindGroupLayout[]) => device.createPipelineLayout({ label, bindGroupLayouts: groups });
        const lookupLayout = pipelineLayout('Split RC hit grid look-up', [probes.probeGroupLayout, lookup]);
        const resolveLayout = pipelineLayout('Split RC hit grid resolve', [probes.probeGroupLayout, update]);
        const fillLayout = pipelineLayout('Split RC hit grid fill', [probes.probeGroupLayout, update, screen]);
        const lookupModule = device.createShaderModule({ label: 'Split RC hit grid look-up', code: probes.shaderHead + splitRcHitGridLookupWgsl({ grid: settings, countsStart: counts.start }) });
        const updateModule = device.createShaderModule({ label: 'Split RC hit grid update', code: probes.shaderHead + splitRcHitGridUpdateWgsl({ grid: settings }) });
        const pipeline = (entryPoint: keyof HitGridPipelines, layout: GPUPipelineLayout, module: GPUShaderModule) =>
            device.createComputePipelineAsync({ label: `Split RC ${entryPoint}`, layout, compute: { module, entryPoint } });
        const [addHitGridLight, fillHitGrid, resolveHitGrid] = await Promise.all([
            pipeline('addHitGridLight', lookupLayout, lookupModule),
            pipeline('fillHitGrid', fillLayout, updateModule),
            pipeline('resolveHitGrid', resolveLayout, updateModule),
        ]);
        // Compiled before the buffer is made, as the others are; its group needs the buffer.
        const seedPass = settings.newProbeSeedRays !== null && history ? await compileSeedPass(device, probes, settings, settings.newProbeSeedRays, history) : null;

        const bytes = hitGridBytes(settings.cells);
        const { limits } = device;
        if (bytes > limits.maxStorageBufferBindingSize || bytes > limits.maxBufferSize) {
            throw new RangeError(`Split RC: a hit grid of ${settings.cells} cells is ${bytes} bytes, more than the device binds (${limits.maxStorageBufferBindingSize}) or holds (${limits.maxBufferSize}) in one buffer`);
        }
        // Made last, so a failed compile leaves nothing behind. A new buffer is zeroed: every slot empty.
        const cells = device.createBuffer({ label: 'Split RC hit grid', size: bytes, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST });
        const seed = seedPass ? { pipeline: seedPass.pipeline, group: seedPass.groupFor(cells) } : null;
        return new SplitRcHitGrid(
            device,
            probes,
            rays,
            settings,
            cells,
            { lookup, update, screen },
            { addHitGridLight, fillHitGrid, resolveHitGrid },
            { offset: counts.start * 4, bytes: counts.words * 4 },
            seed,
        );
    }

    /** Bytes of GPU memory the grid holds. */
    get bytes(): number {
        return this.cells.size;
    }

    /**
     * Zeroes the frame's look-up counts, then adds the grid's light to every
     * traced lane whose ray hit a surface that reflects light, and counts the
     * screen's hits the grid knew and did not. Call it after the trace and
     * before the deposit.
     *
     * @throws Error before the rays were generated.
     */
    addLight(encoder: GPUCommandEncoder, timer?: GpuTimerScope): void {
        const groups = this.groupsFor();
        if (this.clearPending) {
            encoder.clearBuffer(this.cells);
            this.clearPending = false;
        }
        // Commands, not buffers: the counts are words of the probe storage, read only by readStats().
        encoder.clearBuffer(this.probes.buffers.storage, this.counts.offset, this.counts.bytes);
        const pass = beginPass(encoder, 'Split RC hit grid look-up', timer, 'bounce-light');
        pass.setPipeline(this.pipelines.addHitGridLight);
        pass.setBindGroup(HIT_GRID_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(HIT_GRID_GROUP.grid, groups.lookup);
        pass.dispatchWorkgroups(...linearDispatch(this.rays.tracedLanes, this.device.limits.maxComputeWorkgroupsPerDimension));
        pass.end();
    }

    /**
     * Adds the frame's samples to the grid, then resolves it: the screen's
     * from the irradiance just shaded (`shaded`, which needs the
     * `TEXTURE_BINDING` usage here), and the training rays' from their light.
     * Call it after the shading, in the same encoder.
     */
    update(encoder: GPUCommandEncoder, screen: SplitRcScreen, shaded: GPUTextureView, timer?: GpuTimerScope): void {
        const groups = this.groupsFor();
        // The header's counts are this frame's.
        encoder.clearBuffer(this.cells, 0, HIT_GRID_HEADER_WORDS * 4);
        const limit = this.device.limits.maxComputeWorkgroupsPerDimension;
        const fill = beginPass(encoder, 'Split RC hit grid fill', timer, 'hit-grid-fill');
        fill.setPipeline(this.pipelines.fillHitGrid);
        fill.setBindGroup(HIT_GRID_GROUP.probes, this.probes.probeGroup);
        fill.setBindGroup(HIT_GRID_GROUP.grid, groups.update);
        fill.setBindGroup(HIT_GRID_GROUP.screen, this.screenGroupFor(screen, shaded));
        fill.dispatchWorkgroups(...linearDispatch(this.settings.screenSamples + this.rays.hitSamples, limit));
        fill.end();
        const resolve = beginPass(encoder, 'Split RC hit grid resolve', timer, 'hit-grid-resolve');
        resolve.setPipeline(this.pipelines.resolveHitGrid);
        resolve.setBindGroup(HIT_GRID_GROUP.probes, this.probes.probeGroup);
        resolve.setBindGroup(HIT_GRID_GROUP.grid, groups.update);
        resolve.dispatchWorkgroups(...linearDispatch(this.settings.cells, limit));
        resolve.end();
    }

    /** Whether the grid seeds new probes (`newProbeSeedRays`). */
    get seedsNewProbes(): boolean {
        return this.seed !== null;
    }

    /**
     * With `newProbeSeedRays`, starts every probe new this frame from the
     * grid's light at its place (`seedNewProbes` in `wgsl/hit-grid.ts`); does
     * nothing without. Call it after the history's ageing, which empties the
     * new probes' directions, and before the frame's rays are added.
     */
    seedNewProbes(encoder: GPUCommandEncoder, timer?: GpuTimerScope): void {
        if (!this.seed) return;
        // A grid emptied by a reset this frame has nothing to seed from yet: its clear comes with the look-up.
        if (this.clearPending) return;
        const pass = beginPass(encoder, 'Split RC hit grid seed', timer, 'hit-grid-seed');
        pass.setPipeline(this.seed.pipeline);
        pass.setBindGroup(HIT_GRID_SEED_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(HIT_GRID_SEED_GROUP.seed, this.seed.group);
        const limit = this.device.limits.maxComputeWorkgroupsPerDimension;
        for (const [index, cascade] of this.probes.layout.cascades.entries()) {
            pass.setBindGroup(HIT_GRID_SEED_GROUP.pass, this.probes.passGroups[index]);
            // One workgroup a probe slot.
            pass.dispatchWorkgroups(...linearDispatch(cascade.capacity * LINEAR_WORKGROUP_SIZE, limit));
        }
        pass.end();
    }

    /** Forgets every cell: the grid is emptied in the next frame's encoder, before its look-up. */
    reset(): void {
        this.clearPending = true;
    }

    /**
     * Reads back what the grid's passes counted in the last frame encoded.
     * Call it after that frame's encoder is submitted.
     */
    async readStats(): Promise<SplitRcHitGridStats> {
        const bytes = HIT_GRID_HEADER_WORDS * 4;
        const readback = this.device.createBuffer({ label: 'Split RC hit grid counts readback', size: bytes, usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST });
        try {
            const encoder = this.device.createCommandEncoder({ label: 'Split RC hit grid counts readback' });
            encoder.copyBufferToBuffer(this.cells, 0, readback, 0, bytes);
            this.device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPU_MAP_MODE.READ);
            const words = new Uint32Array(readback.getMappedRange());
            return {
                dropped: words[HIT_GRID_HEADER.dropped],
                born: words[HIT_GRID_HEADER.born],
                live: words[HIT_GRID_HEADER.live],
                freed: words[HIT_GRID_HEADER.freed],
                cells: this.settings.cells,
            };
        } finally {
            readback.destroy();
        }
    }

    dispose(): void {
        this.cells.destroy();
        this.groups = null;
        this.screenGroup = null;
    }

    /** The bind groups over the current ray buffers, made again when a new screen size replaces them. */
    private groupsFor(): HitGridGroups {
        const buffers = this.rays.buffers;
        if (!buffers) throw new Error("Split RC has no rays yet: call the rays' generate() first");
        if (this.groups && this.groups.lanes === buffers.lanes) return this.groups;
        if (!buffers.rays) throw new Error('Split RC: the hit grid reads the rays from a buffer of their own (the separate passes)');
        // Bound whole: the buffers hold exactly the traced lanes.
        const entries = [
            { binding: HIT_GRID_BINDING.rayGrid, resource: { buffer: this.rays.gridBuffer } },
            { binding: HIT_GRID_BINDING.rays, resource: { buffer: buffers.rays } },
            { binding: HIT_GRID_BINDING.lanes, resource: { buffer: buffers.lanes } },
            { binding: HIT_GRID_BINDING.cells, resource: { buffer: this.cells } },
        ];
        this.groups = {
            lanes: buffers.lanes,
            lookup: this.device.createBindGroup({ label: 'Split RC hit grid look-up', layout: this.layouts.lookup, entries }),
            update: this.device.createBindGroup({ label: 'Split RC hit grid update', layout: this.layouts.update, entries }),
        };
        return this.groups;
    }

    /** The fill's screen group over this frame's textures, made again when any of them is another one. */
    private screenGroupFor(screen: SplitRcScreen, shaded: GPUTextureView): GPUBindGroup {
        const views = [screen.worldPosition, screen.worldNormal, shaded];
        if (this.screenGroup && this.screenGroup.views.every((view, index) => view === views[index])) return this.screenGroup.group;
        const group = this.device.createBindGroup({
            label: 'Split RC hit grid screen',
            layout: this.layouts.screen,
            entries: [
                { binding: HIT_GRID_SCREEN_BINDING.worldPosition, resource: screen.worldPosition },
                { binding: HIT_GRID_SCREEN_BINDING.worldNormal, resource: screen.worldNormal },
                { binding: HIT_GRID_SCREEN_BINDING.shaded, resource: shaded },
            ],
        });
        this.screenGroup = { views, group };
        return group;
    }
}
