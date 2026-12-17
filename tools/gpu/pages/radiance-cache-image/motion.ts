import { historyChangesWords } from '../../../../packages/cache/src/screen-probe-history.ts';
import { historyChangesWgsl, MOTION_WGSL } from '../../../../packages/cache/src/wgsl/screen-probes.ts';
import { readBuffer } from '../ddgi-shared/harness.ts';

/** Exercise the production packing and WGSL with two poses of a moving emitter. */
export async function checkMotion(device: GPUDevice) {
    const old = { min: [-0.5, -0.5, 1.5], max: [0.5, 0.5, 2.5] } as const;
    const next = { min: [1.5, -0.5, -0.5], max: [2.5, 0.5, 0.5] } as const;
    const broad = { min: [-4, -4, -4], max: [4, 4, 4] } as const;
    const words = historyChangesWords({ everything: false, boxes: [broad] }, false, [broad, broad], [old, next]);
    const keep = 0xffffffff;
    const expected = [1, 1, keep, keep, keep, 6, keep];
    const module = device.createShaderModule({
        code: /* wgsl */ `
${historyChangesWgsl(0)}
${MOTION_WGSL}
@group(0) @binding(0) var<storage, read_write> caps: array<u32>;
@compute @workgroup_size(1) fn main() {
    let p = vec3f(0.0);
    let z = vec3f(0, 0, 1);
    let x = vec3f(1, 0, 0);
    caps[0] = rcMotionCap(p, z, z, 2.0); // old pose
    caps[1] = rcMotionCap(p, x, x, -1.0); // newly visible
    caps[2] = rcMotionCap(p, z, z, 0.5); // nearer blocker
    caps[3] = rcMotionCap(p, -z, z, 2.0); // behind receiver
    caps[4] = rcMotionCap(p, z, vec3f(0, 1, 0), 2.0); // other angular cell
    caps[5] = rcMotionCap(-2.0*z, z, z, 5.0); // soft response
    caps[6] = rcMotionCap(-8.0*z, z, z, 12.0); // distant
}`,
    });
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const output = device.createBuffer({ size: expected.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const changes = device.createBuffer({ size: words.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    try {
        device.queue.writeBuffer(changes, 0, words);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        for (const [group, buffer] of [output, changes].entries()) {
            pass.setBindGroup(group, device.createBindGroup({ layout: pipeline.getBindGroupLayout(group), entries: [{ binding: 0, resource: { buffer } }] }));
        }
        pass.dispatchWorkgroups(1);
        pass.end();
        device.queue.submit([encoder.finish()]);
        const caps = Array.from(new Uint32Array(await readBuffer(device, output, output.size)));
        if (caps.some((v, i) => v !== expected[i])) throw new Error('Unexpected motion history limits ' + caps.join(', '));
        return caps;
    } finally {
        output.destroy();
        changes.destroy();
    }
}
