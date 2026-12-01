/**
 * A technique's irradiance at given points, read the way a renderer reads
 * it: through the technique's published shading module
 * (`platform/contract/shading-module.ts`), bound as globals
 * (`ShadingModule.globalsCode`) in a small compute kernel that calls
 * `giIrradianceAt(position, normal, viewDirection, screenUV)` and
 * `giCoverageAt(position, normal)` at each point.
 *
 * The same code reads every technique, so the page compares what each one
 * hands three, not each one's internals: Split RC's module loads its
 * irradiance texture at the point's screen position (and gives nothing
 * where the solver has no light yet), DDGI's samples its probe field at the
 * position and normal. Call `add` once a frame, after the frame was
 * submitted, to average the answer over frames; the module's textures are
 * re-read each time (a technique may make new ones).
 *
 * The kernel binds no platform module: a shading module stands alone
 * (textures, samplers and one uniform buffer), as a renderer's shader has it.
 */

import type { ShadingModule } from '../../../../packages/core/src/platform/contract/shading-module.ts';
import { readBuffer } from '../ddgi-shared/harness.ts';

/** Where a renderer would ask: a surface point, its normal, the direction from the camera to it, and the pixel's screen position. */
export interface ProbePoint {
    readonly position: readonly [number, number, number];
    readonly normal: readonly [number, number, number];
    readonly viewDirection: readonly [number, number, number];
    /** 0..1, top left 0: the pixel centre over the screen's size. */
    readonly screenUV: readonly [number, number];
}

/** Per point: the mean irradiance over the frames added, how many frames read none at all, and the mean coverage. */
export interface ProbeAverages {
    /** Interleaved RGB. */
    readonly irradiance: Float32Array;
    /** Frames whose irradiance was exactly zero (a screen technique with no light there yet), per point. */
    readonly darkFrames: Uint32Array;
    readonly coverage: Float32Array;
    readonly frames: number;
}

/** Bytes of a `ProbePoint` in the kernel: four vec4f. */
const POINT_BYTES = 64;
/** Per point: rgb sum of E and the dark frames, then the coverage sum. */
const SUMS_PER_POINT = 2;
const COMPUTE = GPUShaderStage.COMPUTE;

export class ShadingModuleProbe {
    private frames = 0;

    private constructor(
        private readonly device: GPUDevice,
        private readonly module: ShadingModule,
        private readonly pipeline: GPUComputePipeline,
        private readonly resourceLayout: GPUBindGroupLayout,
        private readonly uniformBuffer: GPUBuffer | null,
        private readonly uniformValues: Float32Array,
        private readonly samplers: Map<string, GPUSampler>,
        private readonly ioGroup: GPUBindGroup,
        private readonly sums: GPUBuffer,
        private readonly pointBuffer: GPUBuffer,
        private readonly pointCount: number,
    ) {}

    static async create(device: GPUDevice, module: ShadingModule, points: readonly ProbePoint[], label: string): Promise<ShadingModuleProbe> {
        // Group 0, the module's own resources in the order `globalsCode` declares them: textures and
        // samplers in parameter order from binding 0, then the uniform buffer when there are vec4f ones.
        const entries: GPUBindGroupLayoutEntry[] = [];
        const samplers = new Map<string, GPUSampler>();
        let uniformCount = 0;
        for (const parameter of module.parameters) {
            if (parameter.kind === 'texture') {
                entries.push({ binding: entries.length, visibility: COMPUTE, texture: { sampleType: parameter.sampleType, viewDimension: parameter.dimension } });
            } else if (parameter.kind === 'sampler') {
                entries.push({ binding: entries.length, visibility: COMPUTE, sampler: { type: parameter.filtering === 'linear' ? 'filtering' : 'non-filtering' } });
                samplers.set(
                    parameter.name,
                    device.createSampler({
                        label: `${label} ${parameter.name}`,
                        magFilter: parameter.filtering,
                        minFilter: parameter.filtering,
                        addressModeU: parameter.addressMode,
                        addressModeV: parameter.addressMode,
                        addressModeW: parameter.addressMode,
                    }),
                );
            } else {
                uniformCount++;
            }
        }
        const uniformValues = new Float32Array(uniformCount * 4);
        let uniformBuffer: GPUBuffer | null = null;
        if (uniformCount > 0) {
            entries.push({ binding: entries.length, visibility: COMPUTE, buffer: { type: 'uniform' } });
            uniformBuffer = device.createBuffer({ label: `${label} uniforms`, size: uniformValues.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        }
        const resourceLayout = device.createBindGroupLayout({ label: `${label} module resources`, entries });
        const ioLayout = device.createBindGroupLayout({
            label: `${label} points`,
            entries: [
                { binding: 0, visibility: COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        const code = /* wgsl */ `
${module.globalsCode(0)}

struct ProbePoint {
    position: vec4f,
    normal: vec4f,
    viewDirection: vec4f,
    screenUV: vec4f,
}
@group(1) @binding(0) var<storage, read> probePoints: array<ProbePoint>;
// Per point: E's rgb sum and the frames it read zero, then the coverage sum.
@group(1) @binding(1) var<storage, read_write> probeSums: array<vec4f>;

@compute @workgroup_size(64)
fn probeIrradiance(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&probePoints)) {
        return;
    }
    let point = probePoints[id.x];
    let irradiance = giIrradianceAt(point.position.xyz, point.normal.xyz, point.viewDirection.xyz, point.screenUV.xy);
    let coverage = giCoverageAt(point.position.xyz, point.normal.xyz);
    let dark = select(0.0, 1.0, all(irradiance == vec3f(0.0)));
    probeSums[id.x * ${SUMS_PER_POINT}u] += vec4f(irradiance, dark);
    probeSums[id.x * ${SUMS_PER_POINT}u + 1u] += vec4f(coverage, 0.0, 0.0, 0.0);
}
`;
        const pipeline = await device.createComputePipelineAsync({
            label,
            layout: device.createPipelineLayout({ bindGroupLayouts: [resourceLayout, ioLayout] }),
            compute: { module: device.createShaderModule({ label, code }), entryPoint: 'probeIrradiance' },
        });

        const pointData = new Float32Array(Math.max(1, points.length) * (POINT_BYTES / 4));
        points.forEach((point, index) => {
            const base = index * (POINT_BYTES / 4);
            pointData.set(point.position, base);
            pointData.set(point.normal, base + 4);
            pointData.set(point.viewDirection, base + 8);
            pointData.set(point.screenUV, base + 12);
        });
        const pointBuffer = device.createBuffer({ label: `${label} points`, size: pointData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(pointBuffer, 0, pointData);
        const sums = device.createBuffer({ label: `${label} sums`, size: Math.max(1, points.length) * SUMS_PER_POINT * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const ioGroup = device.createBindGroup({
            layout: ioLayout,
            entries: [
                { binding: 0, resource: { buffer: pointBuffer } },
                { binding: 1, resource: { buffer: sums } },
            ],
        });
        return new ShadingModuleProbe(device, module, pipeline, resourceLayout, uniformBuffer, uniformValues, samplers, ioGroup, sums, pointBuffer, points.length);
    }

    /** Adds the module's answer at every point now, as the latest submitted frame left its resources. */
    add(): void {
        const device = this.device;
        const entries: GPUBindGroupEntry[] = [];
        for (const parameter of this.module.parameters) {
            if (parameter.kind === 'texture') entries.push({ binding: entries.length, resource: parameter.texture().createView({ dimension: parameter.dimension }) });
            else if (parameter.kind === 'sampler') entries.push({ binding: entries.length, resource: this.samplers.get(parameter.name)! });
        }
        if (this.uniformBuffer) {
            this.module.writeUniforms(this.uniformValues);
            device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformValues as Float32Array<ArrayBuffer>);
            entries.push({ binding: entries.length, resource: { buffer: this.uniformBuffer } });
        }
        const resources = device.createBindGroup({ layout: this.resourceLayout, entries });
        const encoder = device.createCommandEncoder({ label: 'viewer-split-rc-accuracy probe' });
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, resources);
        pass.setBindGroup(1, this.ioGroup);
        pass.dispatchWorkgroups(Math.ceil(Math.max(1, this.pointCount) / 64));
        pass.end();
        device.queue.submit([encoder.finish()]);
        this.frames++;
    }

    /** The averages over every `add` so far. */
    async read(): Promise<ProbeAverages> {
        const values = new Float32Array(await readBuffer(this.device, this.sums, Math.max(1, this.pointCount) * SUMS_PER_POINT * 16));
        const frames = Math.max(1, this.frames);
        const irradiance = new Float32Array(this.pointCount * 3);
        const darkFrames = new Uint32Array(this.pointCount);
        const coverage = new Float32Array(this.pointCount);
        for (let point = 0; point < this.pointCount; point++) {
            const base = point * SUMS_PER_POINT * 4;
            for (let channel = 0; channel < 3; channel++) irradiance[point * 3 + channel] = values[base + channel] / frames;
            darkFrames[point] = Math.round(values[base + 3]);
            coverage[point] = values[base + 4] / frames;
        }
        return { irradiance, darkFrames, coverage, frames: this.frames };
    }

    dispose(): void {
        this.uniformBuffer?.destroy();
        this.sums.destroy();
        this.pointBuffer.destroy();
    }
}
