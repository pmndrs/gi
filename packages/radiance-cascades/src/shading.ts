/**
 * Shading from the probes on the GPU: after the merge, every first-cascade
 * probe gets its irradiance map, and every pixel its irradiance.
 * `shading-rule.ts` explains the method; `wgsl/shading.ts` holds the shaders.
 */

import { GILimitError } from '@pmndrs/gi-core/platform/contract/errors';
import { linearDispatch } from './dispatch.ts';
import { IRRADIANCE_TEXELS } from './layout.ts';
import { irradianceTexelBytes } from './light-storage.ts';
import type { SplitRcMerge } from './merge.ts';
import type { SplitRcProbes, SplitRcScreen } from './probes.ts';
import { beginPass, type GpuTimerScope } from './timing.ts';
import {
    SHADE_WORKGROUP_SIDE,
    SHADED_FORMAT,
    SHADING_GROUP,
    SHADING_GROUP_BINDING,
    splitRcShadingPassesWgsl,
} from './wgsl/shading.ts';
import { GPU_BUFFER_USAGE, GPU_SHADER_STAGE } from './gpu-constants.ts';

interface ShadingPipelines {
    projectIrradiance: GPUComputePipeline;
    shadePixels: GPUComputePipeline;
}

export class SplitRcShading {
    private shadedView: GPUTextureView | null = null;
    private shadeGroup: GPUBindGroup | null = null;

    private constructor(
        private readonly device: GPUDevice,
        private readonly probes: SplitRcProbes,
        /**
         * The irradiance maps: 36 texels for each first-cascade probe slot,
         * a `vec4f` a texel (the probe's light summed with cosine weights in
         * rgb, the sum of the cosines in w). The paper's one buffer for the
         * shading (section 6). Stored as the merged light is
         * (`SplitRcMerge.lightStorage`): with `'float16'` a texel is four
         * 16-bit floats in a `vec2u`, its average light in place of the sum
         * (`packIrradianceTexel()` in `light-storage.ts`). Can be copied from.
         */
        readonly irradiance: GPUBuffer,
        private readonly projectGroup: GPUBindGroup,
        private readonly shadeGroupLayout: GPUBindGroupLayout,
        private readonly pipelines: ShadingPipelines,
    ) {}

    /**
     * Creates the storage and compiles the passes for a probe store and its merge.
     *
     * @throws GILimitError when the storage needs more than the device allows.
     */
    static async create(device: GPUDevice, probes: SplitRcProbes, merge: SplitRcMerge): Promise<SplitRcShading> {
        const { layout } = probes;
        const { limits } = device;
        // The maps are stored as the merged light is: both are light worked out again every frame.
        const { lightStorage } = merge;
        const bytes = layout.irradianceTexels * irradianceTexelBytes(lightStorage);
        if (bytes > limits.maxStorageBufferBindingSize) throw new GILimitError('maxStorageBufferBindingSize', bytes, limits.maxStorageBufferBindingSize);
        if (bytes > limits.maxBufferSize) throw new GILimitError('maxBufferSize', bytes, limits.maxBufferSize);
        // Throws if the pass that makes the maps has more threads than a full grid of workgroups.
        linearDispatch(layout.irradianceTexels, limits.maxComputeWorkgroupsPerDimension);

        const irradiance = device.createBuffer({ label: 'Split RC irradiance maps', size: bytes, usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC });
        const compute = GPU_SHADER_STAGE.COMPUTE;
        const projectGroupLayout = device.createBindGroupLayout({
            label: 'Split RC irradiance maps',
            entries: [
                { binding: SHADING_GROUP_BINDING.merged, visibility: compute, buffer: { type: 'read-only-storage' } },
                { binding: SHADING_GROUP_BINDING.irradiance, visibility: compute, buffer: { type: 'storage' } },
            ],
        });
        const shadeGroupLayout = device.createBindGroupLayout({
            label: 'Split RC shade',
            entries: [
                // Only read here; the shader module declares it once, writable, for the pass that fills it.
                { binding: SHADING_GROUP_BINDING.irradiance, visibility: compute, buffer: { type: 'storage' } },
                { binding: SHADING_GROUP_BINDING.shaded, visibility: compute, storageTexture: { access: 'write-only', format: SHADED_FORMAT } },
            ],
        });
        const projectGroup = device.createBindGroup({
            label: 'Split RC irradiance maps',
            layout: projectGroupLayout,
            entries: [
                { binding: SHADING_GROUP_BINDING.merged, resource: { buffer: merge.merged } },
                { binding: SHADING_GROUP_BINDING.irradiance, resource: { buffer: irradiance } },
            ],
        });

        const shadeGroups: GPUBindGroupLayout[] = [];
        shadeGroups[SHADING_GROUP.probes] = probes.probeGroupLayout;
        shadeGroups[SHADING_GROUP.pass] = probes.passGroupLayout;
        shadeGroups[SHADING_GROUP.light] = shadeGroupLayout;
        shadeGroups[SHADING_GROUP.screen] = probes.screenGroupLayout;
        // Making the maps reads no screen, so its layout ends before the screen's group, the last.
        const projectGroups = shadeGroups.slice(0, SHADING_GROUP.screen);
        projectGroups[SHADING_GROUP.light] = projectGroupLayout;

        const module = device.createShaderModule({ label: 'Split RC shading passes', code: probes.readingShaderHead + splitRcShadingPassesWgsl(probes.settings, lightStorage) });
        const [projectIrradiance, shadePixels] = await Promise.all([
            device.createComputePipelineAsync({
                label: 'Split RC projectIrradiance',
                layout: device.createPipelineLayout({ label: 'Split RC irradiance maps', bindGroupLayouts: projectGroups }),
                compute: { module, entryPoint: 'projectIrradiance' },
            }),
            device.createComputePipelineAsync({
                label: 'Split RC shadePixels',
                layout: device.createPipelineLayout({ label: 'Split RC shade', bindGroupLayouts: shadeGroups }),
                compute: { module, entryPoint: 'shadePixels' },
            }),
        ]);
        return new SplitRcShading(device, probes, irradiance, projectGroup, shadeGroupLayout, { projectIrradiance, shadePixels });
    }

    /** Bytes of GPU memory the irradiance maps hold. */
    get bytes(): number {
        return this.irradiance.size;
    }

    /**
     * Shades the screen: writes every pixel's irradiance to `shaded`. Call
     * it once a frame, after the merge.
     *
     * @param shaded A view of a texture of the screen's size and of format
     * `SHADED_FORMAT`, with the `STORAGE_BINDING` usage. It gets the
     * irradiance in rgb (times a surface's albedo / π, the diffuse light it
     * sends on), and in alpha 1 where a probe around the surface has light
     * and 0 where none has, or where the pixel has no surface.
     */
    shade(encoder: GPUCommandEncoder, screen: SplitRcScreen, shaded: GPUTextureView, timer?: GpuTimerScope): void {
        const pass = beginPass(encoder, 'Split RC shading', timer, 'shading');
        pass.setBindGroup(SHADING_GROUP.probes, this.probes.probeGroup);
        // Neither pass reads a cascade number: both work on the first cascade. The layout still wants the group.
        pass.setBindGroup(SHADING_GROUP.pass, this.probes.passGroups[0]);

        pass.setPipeline(this.pipelines.projectIrradiance);
        pass.setBindGroup(SHADING_GROUP.light, this.projectGroup);
        pass.dispatchWorkgroups(...linearDispatch(this.probes.layout.cascades[0].capacity * IRRADIANCE_TEXELS, this.device.limits.maxComputeWorkgroupsPerDimension));

        pass.setPipeline(this.pipelines.shadePixels);
        pass.setBindGroup(SHADING_GROUP.light, this.groupFor(shaded));
        pass.setBindGroup(SHADING_GROUP.screen, this.probes.screenGroup(screen));
        pass.dispatchWorkgroups(Math.ceil(screen.width / SHADE_WORKGROUP_SIDE), Math.ceil(screen.height / SHADE_WORKGROUP_SIDE));
        pass.end();
    }

    dispose(): void {
        this.irradiance.destroy();
    }

    /** The bind group that writes to a view, made again only when the view changes. */
    private groupFor(shaded: GPUTextureView): GPUBindGroup {
        if (this.shadeGroup && this.shadedView === shaded) return this.shadeGroup;
        this.shadedView = shaded;
        this.shadeGroup = this.device.createBindGroup({
            label: 'Split RC shade',
            layout: this.shadeGroupLayout,
            entries: [
                { binding: SHADING_GROUP_BINDING.irradiance, resource: { buffer: this.irradiance } },
                { binding: SHADING_GROUP_BINDING.shaded, resource: shaded },
            ],
        });
        return this.shadeGroup;
    }
}
