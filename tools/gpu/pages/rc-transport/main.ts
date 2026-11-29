import { LANE_BYTES, RESULT_BYTES, RESULT_FLOAT, unpackAlbedo } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/split/transport.ts';
import { createRcTransport } from '../../../../packages/ddgi-core/src/techniques/radiance-cascades/transport.ts';
import { assert, runGpuTest } from '../../client.ts';
import { splitLanes } from '../rc-split-shared/lanes.ts';

const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
function triangle(x: number, z: number, width: number) {
    return { positions: Float32Array.of(x - width, -width, z, x, width, z, x + width, -width, z) };
}

/** The whole check, on trees from one builder: the answers do not depend on which builder made the trees. */
async function checkTransport(device: GPUDevice, meshTrees: 'tinybvh' | 'gpu-hploc') {
    // The light-to-receiver segment crosses the blue shutter exactly halfway.
    // The first ray sees the receiver, the second sees the shutter, and the third sees sky.
    const transport = await createRcTransport(device, {
        meshTrees,
        meshes: [triangle(0, 2, 0.8), triangle(-1, 1, 0.45)],
        instances: [
            { meshIndex: 0, instanceIndex: 0, objectToWorld: identity },
            { meshIndex: 1, instanceIndex: 1, objectToWorld: identity, material: 1 },
        ],
        materials: [
            { albedo: [1, 1, 1], emission: [0, 0.25, 0] },
            { albedo: [0, 0, 0], emission: [0, 0, 1] },
        ],
        lights: [{ position: [-2, 0, 0], intensity: [32, 0, 0] }],
    });
    const queryCount = 3;
    const rays = device.createBuffer({ size: 96, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    // The transport writes the results of Split RC's lane records.
    const results = device.createBuffer({ size: queryCount * LANE_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: queryCount * LANE_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(rays, 0, Float32Array.from([0, -1, 3].flatMap(x => [x, 0, 0, 0, 0, 0, 1, 100])));
    async function trace() {
        transport.beginFrame();
        const encoder = device.createCommandEncoder();
        transport.encode(encoder, { rays, results, count: queryCount });
        encoder.copyBufferToBuffer(results, 0, readback, 0, readback.size);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const data = readback.getMappedRange().slice(0);
        readback.unmap();
        // Each result as eleven numbers: radiance, distance, the hit's normal, and its albedo unpacked.
        const { results: floats, resultWords: words } = splitLanes(data, 'own-buffer');
        const actual: number[] = [];
        for (let ray = 0; ray < queryCount; ray++) {
            const first = (ray * RESULT_BYTES) / 4;
            actual.push(...floats.subarray(first, first + RESULT_FLOAT.albedo), ...unpackAlbedo(words[first + RESULT_FLOAT.albedo]));
        }
        return actual;
    }
    function expectWords(name: string, actual: number[], expected: number[]) {
        assert(actual.length === expected.length, name + ': ' + actual.length + ' numbers, expected ' + expected.length);
        expected.forEach((value, i) => {
            assert(Math.abs(actual[i] - value) < 1e-4, meshTrees + ' trees, ' + name + ' number ' + i + ': expected ' + value + ', got ' + actual[i]);
        });
    }
    // Both triangles face the rays, which travel along +z: the normal on the side a ray came from is -z.
    const receiver = [0, 0, -1, 1, 1, 1];
    const shutter = [0, 0, -1, 0, 0, 0];
    // A miss has no surface: no normal and no albedo.
    const miss = [0, 0, 0, -1, 0, 0, 0, 0, 0, 0];
    try {
        const closed = await trace();
        expectWords('closed', closed, [0, 0.25, 0, 2, ...receiver, 0, 0, 1, 1, ...shutter, ...miss]);
        const moved = [...identity];
        moved[12] = 6;
        transport.setTransform(1, moved);
        const open = await trace();
        // Unit-albedo Lambertian receiver, red point light of intensity 32, distance²=8, cosine=1/√2.
        const diffuse = 32 / (8 * Math.sqrt(2) * Math.PI);
        expectWords('open', open, [diffuse, 0.25, 0, 2, ...receiver, ...miss, ...miss]);
        if (meshTrees === 'tinybvh' || !device.features.has('subgroups' as GPUFeatureName)) {
            assert(transport.meshTreesBuiltBy.every(builder => builder === 'tinybvh'), 'tinybvh should have built every tree, got ' + transport.meshTreesBuiltBy.join(', '));
        } else {
            assert(transport.meshTreesBuiltBy.every(builder => builder === 'gpu-hploc'), 'the GPU should have built every tree, got ' + transport.meshTreesBuiltBy.join(', '));
        }
        return { closed, open, expectedDiffuse: diffuse, treesBuiltBy: transport.meshTreesBuiltBy };
    } finally {
        transport.dispose();
        rays.destroy();
        results.destroy();
        readback.destroy();
    }
}

await runGpuTest(async ({ device }) => ({
    tinybvh: await checkTransport(device, 'tinybvh'),
    // Without subgroups the tree package builds these with tinybvh too (its fallback); `treesBuiltBy` says which ran.
    gpuHploc: await checkTransport(device, 'gpu-hploc'),
}), { optionalFeatures: ['subgroups' as GPUFeatureName] });
