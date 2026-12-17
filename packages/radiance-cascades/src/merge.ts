/**
 * The merge of the cascades on the GPU: after the frame's rays are
 * deposited, every first-cascade direction gets the light of its whole
 * ray. `merge-rule.ts` explains the rule; `wgsl/merge.ts` holds the shader.
 */

import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import { binSumsEntries, binSumsLayoutEntries, type SplitRcDeposits } from './deposits.ts';
import { linearDispatch } from './dispatch.ts';
import type { SplitRcLayout } from './layout.ts';
import { mergedValueBytes, type SplitRcLightStorage } from './light-storage.ts';
import type { SplitRcProbes } from './probes.ts';
import { beginPass, type GpuTimerScope } from './timing.ts';
import { MERGE_GROUP, MERGE_GROUP_BINDING, MERGE_THREADS_PER_PROBE, splitRcMergePassWgsl } from './wgsl/merge.ts';
import { GPU_BUFFER_USAGE, GPU_SHADER_STAGE } from './gpu-constants.ts';

/** Threads of a cascade's merge pass: up to `MERGE_THREADS_PER_PROBE` a probe slot. */
function mergeThreads(cascade: SplitRcLayout['cascades'][number]): number {
    return cascade.capacity * Math.min(cascade.mergedValues, MERGE_THREADS_PER_PROBE);
}

export interface SplitRcMergeOptions {
    /** How the merged light is stored (`light-storage.ts`); 32-bit floats when left out. */
    lightStorage?: SplitRcLightStorage;
}

export class SplitRcMerge {
    private constructor(
        private readonly device: GPUDevice,
        private readonly probes: SplitRcProbes,
        /**
         * What every probe slot stores after the merge, a `vec4f` a value
         * (with `lightStorage: 'float16'` the same four numbers as 16-bit
         * floats in a `vec2u`, `light-storage.ts`):
         * the light in rgb and 1 in w, or all 0 where nothing is known. A
         * first-cascade probe has a value for each of its directions, which
         * the shading reads. A slot without a probe keeps what it last held.
         * Can be copied from.
         */
        readonly merged: GPUBuffer,
        /** How {@link merged} holds its values. Every stage that reads it compiles for this. */
        readonly lightStorage: SplitRcLightStorage,
        private readonly group: GPUBindGroup,
        private readonly pipeline: GPUComputePipeline,
    ) {}

    /**
     * Creates the storage and compiles the pass for a probe store and its deposits.
     *
     * @throws GILimitError when the storage needs more than the device allows.
     */
    static async create(device: GPUDevice, probes: SplitRcProbes, deposits: SplitRcDeposits, options: SplitRcMergeOptions = {}): Promise<SplitRcMerge> {
        const { lightStorage = 'float32' } = options;
        const { layout } = probes;
        const { limits } = device;
        const bytes = layout.mergedValues * mergedValueBytes(lightStorage);
        if (bytes > limits.maxStorageBufferBindingSize) throw new GILimitError('maxStorageBufferBindingSize', bytes, limits.maxStorageBufferBindingSize);
        if (bytes > limits.maxBufferSize) throw new GILimitError('maxBufferSize', bytes, limits.maxBufferSize);
        // Throws if a cascade's pass has more threads than a full grid of workgroups.
        for (const cascade of layout.cascades) linearDispatch(mergeThreads(cascade), limits.maxComputeWorkgroupsPerDimension);

        const merged = device.createBuffer({ label: 'Split RC merged light', size: bytes, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC });
        const compute = GPU_SHADER_STAGE.COMPUTE;
        // The history is one binding, or two ranges where the device binds less than its size at once.
        const sumsBindings = { binding: MERGE_GROUP_BINDING.binSums, highBinding: MERGE_GROUP_BINDING.binSumsHigh };
        const groupLayout = device.createBindGroupLayout({
            label: 'Split RC merge',
            entries: [
                ...binSumsLayoutEntries(deposits.cutBin, sumsBindings, 'read-only-storage'),
                { binding: MERGE_GROUP_BINDING.merged, visibility: compute, buffer: { type: 'storage' } },
            ],
        });
        const group = device.createBindGroup({
            label: 'Split RC merge',
            layout: groupLayout,
            entries: [
                ...binSumsEntries(deposits.binSums, deposits.cutBin, sumsBindings),
                { binding: MERGE_GROUP_BINDING.merged, resource: { buffer: merged } },
            ],
        });
        const groupLayouts: GPUBindGroupLayout[] = [];
        groupLayouts[MERGE_GROUP.probes] = probes.probeGroupLayout;
        groupLayouts[MERGE_GROUP.pass] = probes.passGroupLayout;
        groupLayouts[MERGE_GROUP.light] = groupLayout;
        const pipeline = await device.createComputePipelineAsync({
            label: 'Split RC mergeCascade',
            layout: device.createPipelineLayout({ label: 'Split RC merge', bindGroupLayouts: groupLayouts }),
            compute: {
                module: device.createShaderModule({ label: 'Split RC merge pass', code: probes.readingShaderHead + splitRcMergePassWgsl(deposits.cutBin, lightStorage) }),
                entryPoint: 'mergeCascade',
            },
        });
        return new SplitRcMerge(device, probes, merged, lightStorage, group, pipeline);
    }

    /** Bytes of GPU memory the merged light holds. */
    get bytes(): number {
        return this.merged.size;
    }

    /**
     * Merges the cascades. Call it once a frame, after all of the frame's
     * deposits.
     */
    merge(encoder: GPUCommandEncoder, timer?: GpuTimerScope): void {
        const { cascades } = this.probes.layout;
        const pass = beginPass(encoder, 'Split RC merge', timer, 'merge');
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(MERGE_GROUP.probes, this.probes.probeGroup);
        pass.setBindGroup(MERGE_GROUP.light, this.group);
        // From the last cascade down: a cascade reads what the next one stored.
        for (let cascade = cascades.length - 1; cascade >= 0; cascade--) {
            pass.setBindGroup(MERGE_GROUP.pass, this.probes.passGroups[cascade]);
            pass.dispatchWorkgroups(...linearDispatch(mergeThreads(cascades[cascade]), this.device.limits.maxComputeWorkgroupsPerDimension));
        }
        pass.end();
    }

    dispose(): void {
        this.merged.destroy();
    }
}
