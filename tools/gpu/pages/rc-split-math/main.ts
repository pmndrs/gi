/**
 * SRC.4 step 1.2: the Split RC math in WGSL against its CPU twin.
 *
 * `packages/radiance-cascades/src/wgsl/math.ts`
 * repeats `settings.ts`, `directions.ts`, `cells.ts` and `sequence.ts` on
 * the GPU. The unit tests check the CPU functions against the paper. This
 * page runs every WGSL function on seeded random cases and compares each
 * result with the CPU's, so the two can't drift apart.
 *
 * Integer results must be equal. Float results must be within a small
 * tolerance, since WGSL lets `log2`, `atan2`, `sin` and `cos` be a few
 * rounding steps off. A case that sits within a rounding step of a boundary
 * (a cell face, a level's edge, a bin's edge) could land on either side for
 * that reason, so those checks are skipped for it, and the skips are counted.
 * The cascade of a hit distance has no such margin: both sides compare the
 * distance with the same 32-bit interval ends, and a quarter of the cases
 * put the hit exactly at an end or one float step beside it.
 *
 * Two sets of settings run: the defaults, and one with every value different
 * (so a constant wired to the wrong setting shows), the directions' layout
 * turned (`directionFrame: 'diagonal'`) among them. The defaults take the
 * frame from `VITE_SPLIT_RC_DIRECTION_FRAME` (`rc-split-shared/page-settings.ts`).
 *
 * `pnpm test:gpu --filter rc-split-math`
 */

import {
    cascadeOfDistance,
    intervalEnds,
    cellOf,
    decodeKey,
    hashKey,
    keyOf,
    levelIndex,
    levelOf,
    levelsOf,
    parentCell,
    probePosition,
    rayLevel,
    surfaceCell,
} from '../../../../packages/radiance-cascades/src/cells.ts';
import {
    binDirection,
    binOf,
    childBins,
    decodeDirection,
    encodeDirection,
    faceForward,
    parentBin,
    projectLine,
    toLayout,
    type Vec3,
} from '../../../../packages/radiance-cascades/src/directions.ts';
import { pcg3d, r2Point, rayPoint } from '../../../../packages/radiance-cascades/src/sequence.ts';
import {
    polarResolution,
    probeSpacing,
    resolveSplitRcSettings,
    type SplitRcSettings,
} from '../../../../packages/radiance-cascades/src/settings.ts';
import { splitRcMathWgsl } from '../../../../packages/radiance-cascades/src/wgsl/math.ts';
import { assert, runGpuTest } from '../../client.ts';
import { pageSettingsSummary, withPageSettings } from '../rc-split-shared/page-settings.ts';
import { Mismatches, randomDirection, readBuffer, seededRandom } from '../rc-split-shared/util.ts';

const CASES = 8192;

/** Floats of a case's input: six vec4s, see `Case` in the shader. */
const CASE_FLOATS = 24;

/** Words each result takes, in the order they are stored. `N` is the cascade count. */
function resultFields(cascades: number) {
    const sizes = {
        levelIndex: 1,
        levelOf: 1,
        levels: 2,
        weights: 2,
        rayLevel: 1,
        cascadeOfDistance: 1,
        probeSpacing: cascades,
        polarResolution: cascades,
        surfaceCells: 3 * cascades,
        keys: cascades,
        hashes: cascades,
        decodedCells: 3 * cascades,
        decodedLevels: cascades,
        cameraCell: 3,
        parentCell: 3,
        probePositions: 3 * cascades,
        encoded: 2,
        decodedDirection: 3,
        bin: 1,
        binDirection: 3,
        parentBin: 1,
        childBins: 4,
        projectedLine: 3,
        facing: 3,
        r2: 2,
        pcg: 3,
        pcgGeneral: 3,
        rayPoint: 2,
    };
    const offsets = {} as Record<keyof typeof sizes, number>;
    let words = 0;
    for (const name of Object.keys(sizes) as (keyof typeof sizes)[]) {
        offsets[name] = words;
        words += sizes[name];
    }
    return { offsets, words };
}

function fixtureWgsl(settings: SplitRcSettings, fields: ReturnType<typeof resultFields>): string {
    const fieldConstants = Object.entries(fields.offsets)
        .map(([name, offset]) => `const AT_${name} = ${offset}u;`)
        .join('\n');
    return /* wgsl */ `
${splitRcMathWgsl(settings)}

struct Case {
    position: vec4f,   // xyz: a surface position. w: a ray's hit distance (negative for a miss).
    normal: vec4f,     // xyz: the surface normal.
    camera: vec4f,     // xyz: the camera.
    direction: vec4f,  // xyz: a unit direction.
    point: vec4f,      // xy: a point of the unit square. zw: a frame's jitter.
    integers: vec4u,   // x: a place in the R2 sequence. y: a polar resolution. z: a level of detail. w: unused here.
}
@group(0) @binding(0) var<storage, read> cases: array<Case>;
@group(0) @binding(1) var<storage, read_write> results: array<u32>;

${fieldConstants}
const RESULT_WORDS = ${fields.words}u;

fn putU(index: u32, word: u32, value: u32) { results[index * RESULT_WORDS + word] = value; }
fn putI(index: u32, word: u32, value: i32) { putU(index, word, bitcast<u32>(value)); }
fn putF(index: u32, word: u32, value: f32) { putU(index, word, bitcast<u32>(value)); }
fn put2F(index: u32, word: u32, value: vec2f) { putF(index, word, value.x); putF(index, word + 1u, value.y); }
fn put3F(index: u32, word: u32, value: vec3f) { put2F(index, word, value.xy); putF(index, word + 2u, value.z); }
fn put3I(index: u32, word: u32, value: vec3i) { putI(index, word, value.x); putI(index, word + 1u, value.y); putI(index, word + 2u, value.z); }

@compute @workgroup_size(64)
fn evaluate(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x;
    if (index >= arrayLength(&cases)) {
        return;
    }
    let position = cases[index].position.xyz;
    let hitDistance = cases[index].position.w;
    let normal = cases[index].normal.xyz;
    let camera = cases[index].camera.xyz;
    let direction = cases[index].direction.xyz;
    let point = cases[index].point.xy;
    let jitter = cases[index].point.zw;
    let sequenceIndex = cases[index].integers.x;
    let theta = cases[index].integers.y;
    let level = i32(cases[index].integers.z);

    putF(index, AT_levelIndex, splitRcLevelIndex(position, camera, 0.0));
    putI(index, AT_levelOf, splitRcLevelOf(position, camera, 0.0));
    let levels = splitRcLevelsOf(position, camera, 0.0);
    putI(index, AT_levels, levels.level.x);
    putI(index, AT_levels + 1u, levels.level.y);
    put2F(index, AT_weights, levels.weight);
    putI(index, AT_rayLevel, splitRcRayLevel(levels));
    putU(index, AT_cascadeOfDistance, splitRcCascadeOfDistance(level, hitDistance));

    for (var cascade = 0u; cascade < SPLIT_RC_CASCADES; cascade++) {
        putF(index, AT_probeSpacing + cascade, splitRcProbeSpacing(level, cascade));
        putU(index, AT_polarResolution + cascade, splitRcPolarResolution(cascade));
        let cell = splitRcSurfaceCell(position, normal, level, cascade);
        let key = splitRcKeyOf(cell, level);
        let decoded = splitRcDecodeKey(key, camera, cascade);
        put3I(index, AT_surfaceCells + 3u * cascade, cell);
        putU(index, AT_keys + cascade, key);
        putU(index, AT_hashes + cascade, splitRcHashKey(key));
        put3I(index, AT_decodedCells + 3u * cascade, decoded.cell);
        putI(index, AT_decodedLevels + cascade, decoded.level);
        put3F(index, AT_probePositions + 3u * cascade, splitRcProbePosition(cell, level, cascade));
    }
    let firstCell = splitRcSurfaceCell(position, normal, level, 0u);
    put3I(index, AT_cameraCell, splitRcCellOf(camera, level, 0u));
    put3I(index, AT_parentCell, splitRcParentCell(firstCell));

    put2F(index, AT_encoded, splitRcEncodeDirection(direction));
    put3F(index, AT_decodedDirection, splitRcDecodeDirection(point));
    let bin = splitRcBinOf(direction, theta);
    putU(index, AT_bin, bin);
    put3F(index, AT_binDirection, splitRcBinDirection(bin, theta));
    putU(index, AT_parentBin, splitRcParentBin(bin, theta));
    let children = splitRcChildBins(bin, theta);
    for (var child = 0u; child < 4u; child++) {
        putU(index, AT_childBins + child, children[child]);
    }
    put3F(index, AT_projectedLine, splitRcProjectLine(point));
    put3F(index, AT_facing, splitRcFaceForward(direction, normal));

    put2F(index, AT_r2, splitRcR2Point(sequenceIndex));
    let hashed = splitRcPcg3d(vec3u(sequenceIndex, 29u, 968u));
    putU(index, AT_pcg, hashed.x);
    putU(index, AT_pcg + 1u, hashed.y);
    putU(index, AT_pcg + 2u, hashed.z);
    // The same hash on three arbitrary words: the bits of the case's point.
    let general = splitRcPcg3d(vec3u(sequenceIndex, bitcast<u32>(point.x), bitcast<u32>(point.y)));
    putU(index, AT_pcgGeneral, general.x);
    putU(index, AT_pcgGeneral + 1u, general.y);
    putU(index, AT_pcgGeneral + 2u, general.z);
    put2F(index, AT_rayPoint, splitRcRayPoint(sequenceIndex, jitter));
}`;
}

/** Distance from the nearest whole number. */
function toInteger(value: number): number {
    return Math.abs(value - Math.round(value));
}

/** Distance between two numbers on the circle of circumference 1. */
function circular(a: number, b: number): number {
    return toInteger(a - b);
}

function largestDifference(a: readonly number[], b: ArrayLike<number>, offset: number): number {
    let largest = 0;
    for (let i = 0; i < a.length; i++) largest = Math.max(largest, Math.abs(a[i] - b[offset + i]));
    return largest;
}

/**
 * Float tolerances. The GPU works in 32-bit floats (7 digits), and WGSL lets
 * its `log2`, `atan2`, `sin` and `cos` be a few rounding steps off.
 */
const TOLERANCE = {
    /** A level index, a number of octaves between -20 and 16. */
    levelIndex: 1e-4,
    /** A blend weight: a level index's error over log2(blendingRadius), at least 0.1375 at the default. */
    weight: 2e-3,
    /** A component of a unit direction. Intel's D3D12 shaders are up to 3.4e-5 off (DECISIONS 2026-12-01, #138). */
    direction: 5e-5,
    /** A coordinate of a point of the unit square. */
    point: 2e-6,
    /** A position, relative to its size. */
    position: 1e-5,
};

/** How close to a boundary a case may be before a check that depends on its side is skipped. */
const MARGIN = {
    /** Of a level index to a whole number. */
    index: 1e-3,
    /** Of a position to a cell face, in cells. */
    cell: 0.02,
    /** Of a direction to a bin's edge, in bins. */
    bin: 1e-3,
    /** Of a direction's sine of the polar angle to 0: near a pole the angle around it is ill-conditioned. */
    pole: 1e-2,
};

async function compare(device: GPUDevice, settings: SplitRcSettings, seed: number) {
    const random = seededRandom(seed);
    const cameras: Vec3[] = [
        [0, 0, 0],
        [40.27, -7.13, 12.91],
        // Far enough that cell coordinates pass 511 and wrap in the keys.
        [-300.53, 2.07, 1000.21],
    ];
    // Positions up to half a level past the last, so the last level and "beyond it" are both covered.
    const octaves = settings.levels + 0.5;

    const floats = new Float32Array(CASES * CASE_FLOATS);
    const integers = new Uint32Array(floats.buffer);
    for (let index = 0; index < CASES; index++) {
        const base = index * CASE_FLOATS;
        const camera = cameras[index % cameras.length];
        // From three octaves inside the first level's distance, where everything is level 0.
        const distance = settings.levelDistance * 2 ** (random() * (octaves + 3) - 3);
        const towards = randomDirection(random);
        floats.set([camera[0] + towards[0] * distance, camera[1] + towards[1] * distance, camera[2] + towards[2] * distance], base);
        // A hit distance over six decades, and a miss in one case of eight.
        floats[base + 3] = random() < 0.125 ? -1 : 10 ** (random() * 6 - 3);
        floats.set(randomDirection(random), base + 4);
        floats.set(camera, base + 8);
        floats.set(randomDirection(random), base + 12);
        floats.set([random(), random(), random(), random()], base + 16);
        integers[base + 20] = Math.floor(random() * 2 ** 32);
        integers[base + 21] = polarResolution(settings, Math.floor(random() * settings.cascades));
    }
    // The level of detail the cell functions run in: one of the case's own, where a key names one
    // cell. A position beyond the last level has none; it runs in level 0, and word 23 says so.
    const float3 = (base: number): Vec3 => [floats[base], floats[base + 1], floats[base + 2]];
    let atIntervalEnd = 0;
    for (let index = 0; index < CASES; index++) {
        const base = index * CASE_FLOATS;
        const [first, second] = levelsOf(settings, float3(base), float3(base + 8));
        const usable = [first, second].filter(({ level }) => level >= 0 && level < settings.levels);
        integers[base + 22] = usable.length === 0 ? 0 : usable[Math.floor(random() * usable.length)].level;
        integers[base + 23] = usable.length === 0 ? 0 : 1;
        // One case in four puts its hit exactly at the far end of a cascade's interval in its
        // level, or one 32-bit step to either side: where the cascade changes.
        if (index % 4 === 0) {
            const ends = intervalEnds(settings, integers[base + 22]);
            floats[base + 3] = ends[Math.floor(random() * ends.length)];
            integers[base + 3] += Math.floor(random() * 3) - 1;
            atIntervalEnd += 1;
        }
    }

    const fields = resultFields(settings.cascades);
    const caseBuffer = device.createBuffer({ size: floats.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const resultBuffer = device.createBuffer({ size: CASES * fields.words * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    let results: ArrayBuffer;
    try {
        device.queue.writeBuffer(caseBuffer, 0, floats);
        const pipeline = await device.createComputePipelineAsync({
            layout: 'auto',
            compute: { module: device.createShaderModule({ code: fixtureWgsl(settings, fields) }), entryPoint: 'evaluate' },
        });
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: caseBuffer } }, { binding: 1, resource: { buffer: resultBuffer } }],
        }));
        pass.dispatchWorkgroups(Math.ceil(CASES / 64));
        pass.end();
        device.queue.submit([encoder.finish()]);
        results = await readBuffer(device, resultBuffer);
    } finally {
        caseBuffer.destroy();
        resultBuffer.destroy();
    }
    const gpuU = new Uint32Array(results);
    const gpuI = new Int32Array(results);
    const gpuF = new Float32Array(results);

    const wrong = new Mismatches();
    const skipped = { level: 0, outsideLevels: 0, cell: 0, bin: 0, facing: 0 };
    const largest = { levelIndex: 0, weight: 0, direction: 0, point: 0 };
    const at = fields.offsets;
    const blendingOctaves = Math.max(Math.log2(settings.blendingRadius), 1e-3);

    for (let index = 0; index < CASES; index++) {
        const base = index * CASE_FLOATS;
        const out = index * fields.words;
        const position = float3(base);
        const hitDistance = floats[base + 3];
        const normal = float3(base + 4);
        const camera = float3(base + 8);
        const direction = float3(base + 12);
        const point: [number, number] = [floats[base + 16], floats[base + 17]];
        const jitter: [number, number] = [floats[base + 18], floats[base + 19]];
        const sequenceIndex = integers[base + 20];
        const theta = integers[base + 21];
        const level = integers[base + 22];
        const insideLevel = integers[base + 23] === 1;
        const where = `case ${index} (seed ${seed})`;

        // ---- levels of detail ----
        const cpuLevelIndex = levelIndex(settings, position, camera);
        const levelError = Math.abs(gpuF[out + at.levelIndex] - cpuLevelIndex);
        largest.levelIndex = Math.max(largest.levelIndex, levelError);
        wrong.expect(levelError < TOLERANCE.levelIndex, () => `${where}: levelIndex ${gpuF[out + at.levelIndex]}, CPU ${cpuLevelIndex}`);

        const cpuLevels = levelsOf(settings, position, camera);
        // The level changes where the index is whole, and the second level starts blendingOctaves before that.
        const nearLevelEdge = toInteger(cpuLevelIndex) < MARGIN.index || toInteger(cpuLevelIndex + blendingOctaves) < MARGIN.index;
        const weightError = largestDifference([cpuLevels[0].weight, cpuLevels[1].weight], gpuF, out + at.weights);
        if (nearLevelEdge) {
            skipped.level += 1;
        } else {
            wrong.expect(gpuI[out + at.levelOf] === levelOf(settings, position, camera), () => `${where}: levelOf ${gpuI[out + at.levelOf]}, CPU ${levelOf(settings, position, camera)}`);
            wrong.expect(
                gpuI[out + at.levels] === cpuLevels[0].level && gpuI[out + at.levels + 1] === cpuLevels[1].level,
                () => `${where}: levels ${gpuI[out + at.levels]}, ${gpuI[out + at.levels + 1]}, CPU ${cpuLevels[0].level}, ${cpuLevels[1].level}`,
            );
            largest.weight = Math.max(largest.weight, weightError);
            wrong.expect(weightError < TOLERANCE.weight, () => `${where}: weights off by ${weightError}`);
            wrong.expect(gpuI[out + at.rayLevel] === rayLevel(cpuLevels), () => `${where}: rayLevel ${gpuI[out + at.rayLevel]}, CPU ${rayLevel(cpuLevels)}`);
        }

        // ---- ray splitting ----
        // No margin: both sides compare the distance with the same 32-bit interval ends.
        const cpuCascade = cascadeOfDistance(settings, level, hitDistance);
        wrong.expect(gpuU[out + at.cascadeOfDistance] === cpuCascade, () => `${where}: cascadeOfDistance(${level}, ${hitDistance}) ${gpuU[out + at.cascadeOfDistance]}, CPU ${cpuCascade}`);

        // ---- cells and keys ----
        const offset = probeSpacing(settings, level, 0) * 0.25;
        const firstSpacing = probeSpacing(settings, level, 0);
        // Every cascade's cell faces are also first-cascade cell faces, so one margin covers them all.
        const nearFace = [0, 1, 2].some((axis) => toInteger((position[axis] + normal[axis] * offset) / firstSpacing) < MARGIN.cell);
        for (let cascade = 0; cascade < settings.cascades; cascade++) {
            const spacing = probeSpacing(settings, level, cascade);
            wrong.expect(Math.abs(gpuF[out + at.probeSpacing + cascade] / spacing - 1) < 1e-6, () => `${where}: probeSpacing(${level}, ${cascade}) ${gpuF[out + at.probeSpacing + cascade]}, CPU ${spacing}`);
            wrong.expect(gpuU[out + at.polarResolution + cascade] === polarResolution(settings, cascade), () => `${where}: polarResolution(${cascade})`);
        }
        if (camera.every((coordinate) => toInteger(coordinate / firstSpacing) > MARGIN.cell)) {
            wrong.expect(largestDifference(cellOf(settings, camera, level, 0), gpuI, out + at.cameraCell) === 0, () => `${where}: cellOf(camera) differs`);
        }
        if (!insideLevel) {
            // Beyond the last level of detail nothing has a cell, and level 0's cells that far out
            // are finer than a 32-bit float's steps.
            skipped.outsideLevels += 1;
        } else if (nearFace) {
            skipped.cell += 1;
        } else {
            for (let cascade = 0; cascade < settings.cascades; cascade++) {
                const cell = surfaceCell(settings, position, normal, level, cascade);
                const key = keyOf(cell, level);
                const gpuCell = [...gpuI.subarray(out + at.surfaceCells + 3 * cascade, out + at.surfaceCells + 3 * cascade + 3)];
                wrong.expect(largestDifference(cell, gpuCell, 0) === 0, () => `${where}: surfaceCell level ${level} cascade ${cascade} [${gpuCell}], CPU [${cell}]`);
                wrong.expect(gpuU[out + at.keys + cascade] === key, () => `${where}: keyOf cascade ${cascade} ${gpuU[out + at.keys + cascade]}, CPU ${key}`);
                wrong.expect(gpuU[out + at.hashes + cascade] === hashKey(key), () => `${where}: hashKey cascade ${cascade}`);
                // A key names its cell again, on the GPU and on the CPU.
                const decoded = decodeKey(settings, key, camera, cascade);
                wrong.expect(largestDifference(cell, decoded.cell, 0) === 0, () => `${where}: CPU decodeKey doesn't return the cell, cascade ${cascade}`);
                wrong.expect(
                    largestDifference(cell, gpuI, out + at.decodedCells + 3 * cascade) === 0 && gpuI[out + at.decodedLevels + cascade] === level,
                    () => `${where}: decodeKey cascade ${cascade} doesn't return the cell`,
                );
                const cpuProbe = probePosition(settings, cell, level, cascade);
                const scale = Math.max(1, ...cpuProbe.map(Math.abs));
                wrong.expect(largestDifference(cpuProbe, gpuF, out + at.probePositions + 3 * cascade) / scale < TOLERANCE.position, () => `${where}: probePosition cascade ${cascade} differs`);
            }
            const firstCell = surfaceCell(settings, position, normal, level, 0);
            wrong.expect(largestDifference(parentCell(firstCell), gpuI, out + at.parentCell) === 0, () => `${where}: parentCell differs`);
        }

        // ---- directions ----
        const frame = settings.directionFrame;
        const cpuEncoded = encodeDirection(direction, frame);
        // Off the layout's pole, where the angle around it is anyone's guess.
        const inLayout = toLayout(direction, frame);
        const sinPolar = Math.hypot(inLayout[0], inLayout[1]);
        if (sinPolar > MARGIN.pole) {
            const encodedError = Math.max(circular(gpuF[out + at.encoded], cpuEncoded[0]), Math.abs(gpuF[out + at.encoded + 1] - cpuEncoded[1]));
            largest.point = Math.max(largest.point, encodedError);
            wrong.expect(encodedError < TOLERANCE.point, () => `${where}: encodeDirection off by ${encodedError}`);
        }
        const directionChecks: [string, number, readonly number[]][] = [
            ['decodeDirection', at.decodedDirection, decodeDirection(point, frame)],
            ['projectLine', at.projectedLine, projectLine(point, frame)],
        ];
        const nearBinEdge = sinPolar < MARGIN.pole || toInteger(cpuEncoded[0] * 2 * theta) < MARGIN.bin || toInteger(cpuEncoded[1] * theta) < MARGIN.bin;
        if (nearBinEdge) {
            skipped.bin += 1;
        } else {
            const bin = binOf(direction, theta, frame);
            wrong.expect(gpuU[out + at.bin] === bin, () => `${where}: binOf theta ${theta} ${gpuU[out + at.bin]}, CPU ${bin}`);
            wrong.expect(gpuU[out + at.parentBin] === parentBin(bin, theta), () => `${where}: parentBin differs`);
            wrong.expect(largestDifference(childBins(bin, theta), gpuU, out + at.childBins) === 0, () => `${where}: childBins differ`);
            directionChecks.push(['binDirection', at.binDirection, binDirection(bin, theta, frame)]);
        }
        if (Math.abs(direction[0] * normal[0] + direction[1] * normal[1] + direction[2] * normal[2]) < 1e-4) {
            skipped.facing += 1;
        } else {
            directionChecks.push(['faceForward', at.facing, faceForward(direction, normal)]);
        }
        for (const [name, word, cpu] of directionChecks) {
            const error = largestDifference(cpu, gpuF, out + word);
            largest.direction = Math.max(largest.direction, error);
            wrong.expect(error < TOLERANCE.direction, () => `${where}: ${name} off by ${error}`);
        }

        // ---- the ray sequence ----
        const cpuR2 = r2Point(sequenceIndex);
        wrong.expect(gpuF[out + at.r2] === cpuR2[0] && gpuF[out + at.r2 + 1] === cpuR2[1], () => `${where}: r2Point(${sequenceIndex}) [${gpuF[out + at.r2]}, ${gpuF[out + at.r2 + 1]}], CPU [${cpuR2}]`);
        wrong.expect(largestDifference(pcg3d(sequenceIndex, 29, 968), gpuU, out + at.pcg) === 0, () => `${where}: pcg3d(${sequenceIndex}, 29, 968) differs`);
        wrong.expect(largestDifference(pcg3d(sequenceIndex, integers[base + 16], integers[base + 17]), gpuU, out + at.pcgGeneral) === 0, () => `${where}: pcg3d on arbitrary words differs`);
        const cpuRay = rayPoint(sequenceIndex, jitter);
        const rayError = Math.max(circular(gpuF[out + at.rayPoint], cpuRay[0]), circular(gpuF[out + at.rayPoint + 1], cpuRay[1]));
        wrong.expect(rayError < TOLERANCE.point, () => `${where}: rayPoint off by ${rayError}`);
        wrong.expect(gpuF[out + at.rayPoint] >= 0 && gpuF[out + at.rayPoint] < 1 && gpuF[out + at.rayPoint + 1] >= 0 && gpuF[out + at.rayPoint + 1] < 1, () => `${where}: rayPoint outside [0, 1)`);
    }
    wrong.assertNone(`WGSL math against the CPU, settings ${JSON.stringify(settings)}`);

    // The skips must stay a small share, or the checks above cover little.
    for (const [name, count] of Object.entries(skipped)) {
        assert(count < CASES * 0.2, `${name}: ${count} of ${CASES} cases skipped as too close to a boundary`);
    }
    return { skipped, hitsAtIntervalEnds: atIntervalEnd, largestError: largest };
}

await runGpuTest(async ({ device }) => {
    const defaults = await compare(device, resolveSplitRcSettings(withPageSettings({})), 1);
    // Every value different from the defaults: a spacing that is no power of two, five cascades, a
    // doubling ray length, intervals half as long again, few levels (so "beyond the last level" is
    // common), a wide blend, the directions' layout turned and second-bounce probes one level coarser.
    const varied = await compare(
        device,
        resolveSplitRcSettings({
            spacing: 0.1, cascades: 5, directions: 2, lengthScale: 2, intervalLength: 1.5, levelDistance: 1.5, levels: 5, blendingRadius: 2, maxProbes: 4096,
            directionFrame: 'diagonal', secondaryLevelsCoarser: 1,
        }),
        2,
    );
    return { cases: CASES, ranUnder: pageSettingsSummary(), defaults, varied, tolerance: TOLERANCE };
});
