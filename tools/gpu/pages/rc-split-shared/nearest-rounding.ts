/**
 * The 16-bit light storage's rounding to the nearest half
 * (`splitRcNearestHalves` in `packages/radiance-cascades/src/wgsl/light-storage.ts`,
 * pmndrs/gi#148), checked on any GPU, also where it has nothing to correct.
 *
 * WGSL leaves `pack2x16float`'s rounding to the implementation. Apple's
 * rounds to the nearest half, so on the Mac the helper's correction never
 * runs; NVIDIA's and Intel's D3D12 shaders round towards zero (NOTES), which
 * is what the correction is for. So the page compiles the library's helpers
 * twice: once as they are, and once in a module that also declares a
 * `pack2x16float` of its own that rounds towards zero. A module-scope
 * declaration shadows WGSL's built-in of that name, so the library's code,
 * unchanged, calls the page's truncating pack there. Each kernel stores the
 * helper's result and, beside it, what `pack2x16float` itself gave in that
 * module, which shows that the truncating one was the one called.
 *
 * Every value must come back as the CPU twin's (`storedHalfBits()` in
 * `light-storage.ts`), but at an exact tie between two halves, where the
 * helper keeps the lower one if the pack truncated. The inputs: values
 * spread over every exponent a half holds, subnormals among them, exact
 * ties, -0 (which must be stored as +0), and values above the largest half.
 */

import { halfBits, halfValue, MAX_HALF, storedHalfBits } from '../../../../packages/radiance-cascades/src/light-storage.ts';
import { splitRcLightStorageWgsl } from '../../../../packages/radiance-cascades/src/wgsl/light-storage.ts';
import { assert } from '../../client.ts';
import { Mismatches, readBuffer, seededRandom } from './util.ts';

const WORKGROUP_SIZE = 64;
/** Values checked: four a thread. */
const VALUE_COUNT = 4 * 65536;

/**
 * A `pack2x16float` that rounds towards zero, as NVIDIA's and Intel's do:
 * the 16 bits a value's 32-bit float truncates to, the sign kept. Declared
 * at module scope, it shadows the built-in.
 */
const TRUNCATING_PACK_WGSL = /* wgsl */ `
fn pageTruncatedHalf(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    let sign = (bits >> 16u) & 0x8000u;
    // The exponent with a 16-bit float's bias (15) in place of a 32-bit float's (127).
    let exponent = i32((bits >> 23u) & 0xffu) - 112;
    if (exponent >= 31) {
        return sign | 0x7c00u;
    }
    if (exponent <= 0) {
        // A subnormal half: the leading 1 among the fraction bits, the rest cut off.
        if (exponent < -10) {
            return sign;
        }
        return sign | (((bits & 0x7fffffu) | 0x800000u) >> u32(14 - exponent));
    }
    return sign | (u32(exponent) << 10u) | ((bits & 0x7fffffu) >> 13u);
}

fn pack2x16float(values: vec2f) -> u32 {
    return pageTruncatedHalf(values.x) | (pageTruncatedHalf(values.y) << 16u);
}
`;

function kernelWgsl(truncating: boolean): string {
    return /* wgsl */ `
${splitRcLightStorageWgsl('float16')}
${truncating ? TRUNCATING_PACK_WGSL : ''}
@group(0) @binding(0) var<storage, read> inputs: array<vec4f>;
// Per four values: the helper's two words, then what pack2x16float gave in this module.
@group(0) @binding(1) var<storage, read_write> outputs: array<vec4u>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn packValues(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&inputs)) {
        return;
    }
    let values = inputs[id.x];
    outputs[id.x] = vec4u(splitRcPackHalf4(values), pack2x16float(values.xy), pack2x16float(values.zw));
}
`;
}

/** The values packed: spread over every exponent, exact ties, -0 and values above the largest half. */
function inputValues(): Float32Array<ArrayBuffer> {
    const random = seededRandom(1480);
    const values = new Float32Array(VALUE_COUNT);
    for (let index = 0; index < VALUE_COUNT; index++) {
        const kind = index % 64;
        if (kind === 0) {
            values[index] = -0;
        } else if (kind === 1) {
            values[index] = MAX_HALF * (1 + random() * 3);
        } else if (kind < 6) {
            // Halfway between two neighbouring halves: exact in 32 bits.
            const bits = 1 + Math.floor(random() * 0x7bfe);
            values[index] = (halfValue(bits) + halfValue(bits + 1)) / 2;
        } else {
            // From below the smallest subnormal to the largest half, evenly over the exponents.
            values[index] = Math.min(2 ** (random() * 42 - 26), MAX_HALF);
        }
    }
    return values;
}

/** The pack of one module over the inputs: per value the helper's 16 bits and the module's `pack2x16float`'s. */
async function packOnGpu(device: GPUDevice, truncating: boolean, inputs: Float32Array<ArrayBuffer>): Promise<{ helper: Uint16Array; builtin: Uint16Array }> {
    const module = device.createShaderModule({ label: `rc-split nearest rounding, ${truncating ? 'truncating' : 'built-in'} pack`, code: kernelWgsl(truncating) });
    const messages = (await module.getCompilationInfo()).messages.filter((message) => message.type === 'error');
    assert(messages.length === 0, `the ${truncating ? 'truncating' : 'built-in'} pack's kernel did not compile: ${messages.map((message) => message.message).join(' | ')}`);
    const pipeline = await device.createComputePipelineAsync({ label: 'rc-split nearest rounding', layout: 'auto', compute: { module, entryPoint: 'packValues' } });
    const input = device.createBuffer({ label: 'rc-split nearest rounding inputs', size: inputs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const output = device.createBuffer({ label: 'rc-split nearest rounding outputs', size: inputs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    try {
        device.queue.writeBuffer(input, 0, inputs);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: output } }] }));
        pass.dispatchWorkgroups(Math.ceil(inputs.length / 4 / WORKGROUP_SIZE));
        pass.end();
        device.queue.submit([encoder.finish()]);
        const words = new Uint32Array(await readBuffer(device, output));
        const helper = new Uint16Array(inputs.length);
        const builtin = new Uint16Array(inputs.length);
        for (let vector = 0; vector < inputs.length / 4; vector++) {
            for (let half = 0; half < 4; half++) {
                const word = words[vector * 4 + (half >> 1)];
                const packed = words[vector * 4 + 2 + (half >> 1)];
                helper[vector * 4 + half] = (half & 1 ? word >>> 16 : word) & 0xffff;
                builtin[vector * 4 + half] = (half & 1 ? packed >>> 16 : packed) & 0xffff;
            }
        }
        return { helper, builtin };
    } finally {
        input.destroy();
        output.destroy();
    }
}

/** Checks one module's helper against the CPU twin; says how often its `pack2x16float` itself gave the nearest half. */
async function checkModule(device: GPUDevice, truncating: boolean, inputs: Float32Array<ArrayBuffer>) {
    const what = truncating ? 'with a truncating pack2x16float' : 'with the built-in pack2x16float';
    const { helper, builtin } = await packOnGpu(device, truncating, inputs);
    const wrong = new Mismatches();
    let ties = 0;
    let tiesKeptLower = 0;
    let builtinOffNearest = 0;
    let comparable = 0;
    inputs.forEach((value, index) => {
        const expected = storedHalfBits(value);
        // What pack2x16float should give on its own, for values a half holds (the helper clamps; the built-in does not).
        if (value >= 0 && value <= MAX_HALF && !Object.is(value, -0)) {
            comparable++;
            if (builtin[index] !== halfBits(value)) builtinOffNearest++;
        }
        const lower = halfValue(expected) > value ? expected - 1 : expected;
        const isTie = value > 0 && value < MAX_HALF && halfValue(lower) + (halfValue(lower + 1) - halfValue(lower)) / 2 === value;
        if (isTie) {
            ties++;
            if (helper[index] === lower) tiesKeptLower++;
            wrong.expect(helper[index] === lower || helper[index] === lower + 1, () => `${what}: ${value}, a tie, gave ${helper[index].toString(16)}, not ${lower.toString(16)} or the one above`);
            return;
        }
        wrong.expect(helper[index] === expected, () => `${what}: ${value} gave half ${helper[index].toString(16)} (${halfValue(helper[index])}), the nearest is ${expected.toString(16)} (${halfValue(expected)})`);
    });
    wrong.assertNone(`the rounding to the nearest half ${what}`);
    return { values: inputs.length, ties, tiesKeptLower, builtinPackShareOffNearest: builtinOffNearest / comparable };
}

export async function nearestRoundingChecks(device: GPUDevice) {
    const inputs = inputValues();
    const builtIn = await checkModule(device, false, inputs);
    const truncating = await checkModule(device, true, inputs);
    // The truncating pack must have been the one called: about half of all values sit above their lower half.
    assert(truncating.builtinPackShareOffNearest > 0.3, `the page's truncating pack2x16float did not take the built-in's place: only ${(truncating.builtinPackShareOffNearest * 100).toFixed(1)}% of values packed off the nearest half`);
    // A tie kept lower is what a truncating pack does; the helper must not have moved it up.
    assert(truncating.tiesKeptLower === truncating.ties, `${truncating.ties - truncating.tiesKeptLower} of ${truncating.ties} ties moved up with a truncating pack`);
    return { builtIn, truncating };
}
