/**
 * pmndrs/gi#60: a world-cache cell's update scratch adds up the frame's
 * samples as GI-1.0's fixed-point whole numbers (`cellSampleSums:
 * 'fixed-point'`, the default) or as floats by compare-and-swap (`'float'`).
 * The page builds the hash grid's shared module for each form and calls its
 * production functions (`HashGridCache_AddCellSample`, `..._StoreCellSample`,
 * `..._TakeCellSamples`) from thin test entry points, on a small grid's
 * words. Nothing here is in the production shaders.
 *
 * Checks, for each form:
 *
 * 1. **A crowded cell loses no sample**: 65,536 threads add (0.25, 0.5, 1)
 *    into one cell. Every partial sum is exact in both forms, so the sums must
 *    be exactly 65,536 times the sample and the count 65,536.
 * 2. **Varied samples**: 65,536 threads, 1,024 to each of 64 cells (as
 *    neighbours, the way a probe's rays crowd a cell), samples drawn in
 *    [0, 4). Fixed-point: exactly the sum of each sample rounded to 1/1,000.
 *    Float: within the bound on any order of float additions, (n - 1) × 2⁻²⁴
 *    × the sum (threads add in any order, so the sums are not repeatable to
 *    the bit; DECISIONS 2026-11-27's rule for Split RC's sums too).
 * 3. **Bad samples** (float): a cell of NaN samples, one of -1, one of +∞ and
 *    one of 3e38, 1,024 each: the sums are finite, NaN and -1 add nothing, ∞
 *    and 3e38 add at most `MAX_CELL_SAMPLE_RADIANCE` each, and every sample
 *    is counted. Fixed-point's values for them are only recorded (WGSL leaves
 *    a NaN's conversion to the implementation).
 * 4. **What fixed-point loses** (recorded for both, checked for float): 1,024
 *    samples of 1e-4 (below half a step of 1/1,000), and 65,536 samples of
 *    100 (a sum of 6,553,600, past 2³² thousandths, 4,294,967, where the
 *    whole-number sum wraps).
 * 5. **Write and take**: each of 64 cells written once (lever E8's
 *    `ShadeCells`) reads back its sample and a count of 1, and a take clears
 *    the scratch (a second take reads nothing).
 *
 * `VITE_RC_CELL_SUMS_TIMING=1` also times the add: 65,536 threads, each
 * adding a lit sample (three sums) or an unlit one (the count only), into 1,
 * 64, 1,024, 4,096 or 65,536 cells, as neighbours or spread across the
 * dispatch; the median GPU time of a dispatch over `TIMED_DISPATCHES`. A
 * measurement (DECISIONS 2026-11-06/09: no timing gates). Through the lock:
 * `node tools/reference/bench-lock.ts run -- pnpm test:gpu --filter radiance-cache-cell-sums --gpu nvidia`
 * with the variable set.
 */

import { hashGridCacheBufferLayout, hashGridCacheCapacity, MAX_CELL_SAMPLE_RADIANCE, DEFAULT_HASH_GRID_CACHE_OPTIONS, type CellSampleSums, type HashGridCacheBufferLayout } from '../../../../packages/cache/src/world-cache/capacity.ts';
import { cellScratchSamples, FLOAT_QUANTIZE } from '../../../../packages/cache/src/world-cache/hash-grid-cpu.ts';
import { HASH_GRID_CACHE_GROUP_ENTRIES, HASH_GRID_CONSTANTS_BYTES, hashGridCacheWgsl } from '../../../../packages/cache/src/world-cache/hash-grid-wgsl.ts';
import { assert, runGpuTest } from '../../client.ts';

const TIMING = (import.meta.env as Record<string, unknown>).VITE_RC_CELL_SUMS_TIMING === '1';

const WORKGROUP_SIZE = 64;
/** Threads of a crowded add, as Split RC's crowded probe (NOTES: 65,536 rays into one probe). */
const CROWD_THREADS = 65536;
/** The grid's cells: 2^8 buckets × 2^2 tiles × 85 cells = 87,040, room for 65,536 cells of one sample each. */
const GRID_OPTIONS = { ...DEFAULT_HASH_GRID_CACHE_OPTIONS, hashGridCacheNumBuckets: 8, hashGridCacheNumTilesPerBucket: 2 } as const;
/** Cells a check reads back at most. */
const MAX_READ_CELLS = 65536;
/** Samples in the varied check's table (thread i takes sample i % this). Prime, so no cell sees a repeating pattern. */
const VARIED_SAMPLES = 997;
const TIMED_DISPATCHES = 40;
const WARM_DISPATCHES = 5;
/** The unit roundoff of f32: a float addition's relative error is at most this. */
const F32_UNIT_ROUNDOFF = 2 ** -24;

const SHADER_STAGE_COMPUTE = 0x4;

/** The test's own group: what each thread does, its samples, and what the takes read. */
const TEST_GROUP_ENTRIES: GPUBindGroupLayoutEntry[] = [
    { binding: 0, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'uniform' } },
    { binding: 1, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: SHADER_STAGE_COMPUTE, buffer: { type: 'storage' } },
];

const ENTRY_POINT = { add: 'addSamples', store: 'storeSamples', take: 'takeSamples' } as const;
type EntryPoint = keyof typeof ENTRY_POINT;

const TEST_WGSL = /* wgsl */ `
struct CellSumsTest {
    thread_count: u32,
    cell_count: u32,
    sample_count: u32,  // thread i takes sample i % sample_count
    neighbours: u32,    // 1: a cell's threads are neighbours (cell i / (thread_count / cell_count)); 0: spread (i % cell_count)
}

@group(2) @binding(0) var<uniform> cell_sums_test: CellSumsTest;
@group(2) @binding(1) var<storage, read> cell_sums_samples: array<vec4f>;
@group(2) @binding(2) var<storage, read_write> cell_sums_taken: array<vec4f>;

fn cellSumsScratch(cell: u32) -> u32 {
    return HASHGRIDCACHE_UPDATECELLVALUEBUFFER + 4u * cell;
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn ${ENTRY_POINT.add}(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= cell_sums_test.thread_count) {
        return;
    }
    let per_cell = max(cell_sums_test.thread_count / cell_sums_test.cell_count, 1u);
    let cell = select(id.x % cell_sums_test.cell_count, id.x / per_cell, cell_sums_test.neighbours != 0u);
    HashGridCache_AddCellSample(cellSumsScratch(cell), cell_sums_samples[id.x % cell_sums_test.sample_count].xyz);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn ${ENTRY_POINT.store}(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= cell_sums_test.cell_count) {
        return;
    }
    HashGridCache_StoreCellSample(cellSumsScratch(id.x), cell_sums_samples[id.x % cell_sums_test.sample_count].xyz);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn ${ENTRY_POINT.take}(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= cell_sums_test.cell_count) {
        return;
    }
    cell_sums_taken[id.x] = HashGridCache_TakeCellSamples(cellSumsScratch(id.x));
}
`;

interface Dispatch {
    readonly threadCount: number;
    readonly cellCount: number;
    readonly samples: readonly (readonly [number, number, number])[];
    readonly neighbours: boolean;
}

/** One form's pipelines and buffers. */
class CellSumsRig {
    readonly layout: HashGridCacheBufferLayout;
    private readonly pipelines: Record<EntryPoint, GPUComputePipeline>;
    private readonly cacheGroup: GPUBindGroup;
    private readonly testGroup: GPUBindGroup;
    private readonly words: GPUBuffer;
    private readonly params: GPUBuffer;
    private readonly samples: GPUBuffer;
    private readonly taken: GPUBuffer;
    private readonly buffers: GPUBuffer[];

    private constructor(
        private readonly device: GPUDevice,
        layout: HashGridCacheBufferLayout,
        pipelines: Record<EntryPoint, GPUComputePipeline>,
        groupLayouts: readonly [GPUBindGroupLayout, GPUBindGroupLayout],
    ) {
        this.layout = layout;
        this.pipelines = pipelines;
        const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
        const constants = device.createBuffer({ label: 'cell-sums constants', size: HASH_GRID_CONSTANTS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.words = device.createBuffer({ label: 'cell-sums words', size: layout.words.bytes, usage: storage });
        const cellValues = device.createBuffer({ label: 'cell-sums cell values', size: layout.cellValues.bytes, usage: storage });
        this.params = device.createBuffer({ label: 'cell-sums params', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.samples = device.createBuffer({ label: 'cell-sums samples', size: Math.max(VARIED_SAMPLES, 64) * 16, usage: storage });
        this.taken = device.createBuffer({ label: 'cell-sums taken', size: MAX_READ_CELLS * 16, usage: storage });
        this.buffers = [constants, this.words, cellValues, this.params, this.samples, this.taken];
        this.cacheGroup = device.createBindGroup({
            label: 'cell-sums hash grid',
            layout: groupLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: constants } },
                { binding: 1, resource: { buffer: this.words } },
                { binding: 2, resource: { buffer: cellValues } },
            ],
        });
        this.testGroup = device.createBindGroup({
            label: 'cell-sums test',
            layout: groupLayouts[1],
            entries: [
                { binding: 0, resource: { buffer: this.params } },
                { binding: 1, resource: { buffer: this.samples } },
                { binding: 2, resource: { buffer: this.taken } },
            ],
        });
    }

    static async create(device: GPUDevice, sampleSums: CellSampleSums): Promise<CellSumsRig> {
        const layout = hashGridCacheBufferLayout(hashGridCacheCapacity(GRID_OPTIONS), false, sampleSums);
        const module = device.createShaderModule({ label: `cell-sums ${sampleSums}`, code: `${hashGridCacheWgsl(1, layout)}\n${TEST_WGSL}` });
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter((message) => message.type === 'error');
        assert(errors.length === 0, `the ${sampleSums} test module does not compile: ${errors.map((message) => `${message.lineNum}:${message.linePos} ${message.message}`).join(' | ')}`);
        const cacheLayout = device.createBindGroupLayout({ label: 'cell-sums hash grid', entries: [...HASH_GRID_CACHE_GROUP_ENTRIES] });
        const testLayout = device.createBindGroupLayout({ label: 'cell-sums test', entries: TEST_GROUP_ENTRIES });
        const emptyLayout = device.createBindGroupLayout({ label: 'cell-sums empty', entries: [] });
        const pipelineLayout = device.createPipelineLayout({ label: 'cell-sums', bindGroupLayouts: [emptyLayout, cacheLayout, testLayout] });
        const make = (entry: EntryPoint): Promise<GPUComputePipeline> =>
            device.createComputePipelineAsync({ label: `cell-sums ${sampleSums} ${entry}`, layout: pipelineLayout, compute: { module, entryPoint: ENTRY_POINT[entry] } });
        const [add, store, take] = await Promise.all([make('add'), make('store'), make('take')]);
        return new CellSumsRig(device, layout, { add, store, take }, [cacheLayout, testLayout]);
    }

    /** Empties the scratch (as a new cache is). */
    clear(): void {
        const encoder = this.device.createCommandEncoder({ label: 'cell-sums clear' });
        encoder.clearBuffer(this.words);
        this.device.queue.submit([encoder.finish()]);
    }

    /** Writes the dispatch's parameters and samples; the next encodes run it. */
    setDispatch(dispatch: Dispatch): void {
        const params = new Uint32Array([dispatch.threadCount, dispatch.cellCount, dispatch.samples.length, dispatch.neighbours ? 1 : 0]);
        this.device.queue.writeBuffer(this.params, 0, params);
        const samples = new Float32Array(dispatch.samples.length * 4);
        dispatch.samples.forEach((sample, index) => samples.set([...sample, 0], index * 4));
        this.device.queue.writeBuffer(this.samples, 0, samples);
    }

    encode(encoder: GPUCommandEncoder, entry: EntryPoint, threads: number, timestampWrites?: GPUComputePassTimestampWrites): void {
        const pass = encoder.beginComputePass({ label: `cell-sums ${entry}`, timestampWrites });
        pass.setPipeline(this.pipelines[entry]);
        pass.setBindGroup(0, this.device.createBindGroup({ layout: this.pipelines[entry].getBindGroupLayout(0), entries: [] }));
        pass.setBindGroup(1, this.cacheGroup);
        pass.setBindGroup(2, this.testGroup);
        pass.dispatchWorkgroups(Math.ceil(threads / WORKGROUP_SIZE));
        pass.end();
    }

    /**
     * Runs a dispatch of adds (or writes) on a cleared scratch, then reads the first `cellCount`
     * cells' words (four each) and takes them: rgb sums and count per cell, as UpdateTiles gets them.
     */
    async run(dispatch: Dispatch, entry: 'add' | 'store'): Promise<{ words: Uint32Array; taken: Float32Array }> {
        this.clear();
        this.setDispatch(dispatch);
        const encoder = this.device.createCommandEncoder({ label: `cell-sums ${entry}` });
        this.encode(encoder, entry, entry === 'add' ? dispatch.threadCount : dispatch.cellCount);
        this.device.queue.submit([encoder.finish()]);
        const words = await this.scratchWords(dispatch.cellCount);
        return { words, taken: await this.take(dispatch.cellCount) };
    }

    /** Takes (and clears) the first `cellCount` cells' samples. */
    async take(cellCount: number): Promise<Float32Array> {
        // The take reads cell_count from the parameters: a dispatch of cellCount cells, the rest as set.
        this.device.queue.writeBuffer(this.params, 4, new Uint32Array([cellCount]));
        const encoder = this.device.createCommandEncoder({ label: 'cell-sums take' });
        this.encode(encoder, 'take', cellCount);
        const readback = this.device.createBuffer({ label: 'cell-sums readback', size: cellCount * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        encoder.copyBufferToBuffer(this.taken, 0, readback, 0, cellCount * 16);
        this.device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const result = new Float32Array(readback.getMappedRange().slice(0));
        readback.unmap();
        readback.destroy();
        return result;
    }

    /** The raw scratch words of the first `cellCount` cells (four each), as `UpdateTiles` would read them. */
    async scratchWords(cellCount: number): Promise<Uint32Array> {
        const bytes = cellCount * 16;
        const readback = this.device.createBuffer({ label: 'cell-sums words readback', size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const encoder = this.device.createCommandEncoder({ label: 'cell-sums words readback' });
        encoder.copyBufferToBuffer(this.words, this.layout.updateScratch.updateCellValueBuffer * 4, readback, 0, bytes);
        this.device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(readback.getMappedRange().slice(0));
        readback.unmap();
        readback.destroy();
        return words;
    }

    dispose(): void {
        for (const buffer of this.buffers) buffer.destroy();
    }
}

/** A small deterministic generator (xorshift32), so a failure repeats. */
function makeRandom(seed: number): () => number {
    let state = seed >>> 0 || 1;
    return () => {
        state ^= state << 13;
        state >>>= 0;
        state ^= state >>> 17;
        state ^= state << 5;
        state >>>= 0;
        return state / 2 ** 32;
    };
}

/** `HashGridCache_QuantizeRadiance` on the CPU: f32(1000 × x) rounded, halves to even (WGSL's round). */
function quantize(value: number): number {
    const scaled = Math.fround(Math.fround(FLOAT_QUANTIZE) * Math.fround(value));
    const floor = Math.floor(scaled);
    const fraction = scaled - floor;
    if (fraction > 0.5) return floor + 1;
    if (fraction < 0.5) return floor;
    return floor % 2 === 0 ? floor : floor + 1;
}

/** Samples in [0, 4) away from fixed-point's halfway cases, where f32 and the CPU's rounding of 1000 × x could part. */
function variedSamples(): [number, number, number][] {
    const random = makeRandom(60);
    const draw = (): number => {
        for (;;) {
            const value = Math.fround(4 * random());
            const scaled = Math.fround(1000 * value);
            if (Math.abs(scaled - Math.floor(scaled) - 0.5) > 0.01) return value;
        }
    };
    return Array.from({ length: VARIED_SAMPLES }, () => [draw(), draw(), draw()]);
}

function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)];
}

await runGpuTest(
    async ({ device, log }) => {
        const failures: string[] = [];
        const fail = (message: string): void => {
            failures.push(message);
            log(`FAIL ${message}`);
        };
        const data: Record<string, unknown> = {};

        for (const sampleSums of ['fixed-point', 'float'] as const) {
            const rig = await CellSumsRig.create(device, sampleSums);
            const float = sampleSums === 'float';
            const result: Record<string, unknown> = {};

            // ---- 1. A crowded cell loses no sample ----
            {
                const sample = [0.25, 0.5, 1] as const;
                const { taken } = await rig.run({ threadCount: CROWD_THREADS, cellCount: 1, samples: [sample], neighbours: true }, 'add');
                const expected = [...sample.map((channel) => channel * CROWD_THREADS), CROWD_THREADS];
                const got = Array.from(taken.subarray(0, 4));
                if (got.some((value, channel) => value !== expected[channel])) fail(`${sampleSums}: ${CROWD_THREADS} samples into one cell read ${got.join(', ')}, not ${expected.join(', ')}`);
                result.crowdedCell = got;
            }

            // ---- 2. Varied samples, 1,024 into each of 64 cells ----
            {
                const samples = variedSamples();
                const cellCount = 64;
                const perCell = CROWD_THREADS / cellCount;
                const { words, taken } = await rig.run({ threadCount: CROWD_THREADS, cellCount, samples, neighbours: true }, 'add');
                let worstRelative = 0;
                let off = 0;
                for (let cell = 0; cell < cellCount; cell++) {
                    for (let channel = 0; channel < 3; channel++) {
                        let exact = 0;
                        let quantized = 0;
                        for (let thread = cell * perCell; thread < (cell + 1) * perCell; thread++) {
                            const value = samples[thread % samples.length][channel];
                            exact += value;
                            quantized += quantize(value);
                        }
                        const got = taken[cell * 4 + channel];
                        if (float) {
                            // Any order of n float additions of non-negative numbers is within (n - 1) u of the exact sum.
                            const bound = (perCell - 1) * F32_UNIT_ROUNDOFF * exact;
                            const error = Math.abs(got - exact);
                            worstRelative = Math.max(worstRelative, error / exact);
                            if (error > bound && ++off <= 3) fail(`float: cell ${cell} channel ${channel} sums to ${got}, ${exact} within ${bound}`);
                        } else {
                            // The whole-number sum itself, exactly (the take's f32 division may be a few ulps from the CPU's).
                            const sum = words[cell * 4 + channel];
                            if (sum !== quantized && ++off <= 3) fail(`fixed-point: cell ${cell} channel ${channel} sums to ${sum} thousandths, not ${quantized}`);
                            worstRelative = Math.max(worstRelative, Math.abs(got - exact) / exact);
                        }
                        // What UpdateTiles takes is what the words hold (the GPU pages' reader, cellScratchSamples).
                        const decoded = cellScratchSamples(words.subarray(cell * 4, cell * 4 + 4), sampleSums)[channel];
                        if (Math.abs(decoded - got) > 4 * F32_UNIT_ROUNDOFF * Math.abs(got) && ++off <= 3) fail(`${sampleSums}: cell ${cell} channel ${channel}'s words decode to ${decoded}, the take read ${got}`);
                    }
                    if (taken[cell * 4 + 3] !== perCell && ++off <= 3) fail(`${sampleSums}: cell ${cell} counts ${taken[cell * 4 + 3]} samples, not ${perCell}`);
                }
                result.varied = { cells: cellCount, samplesPerCell: perCell, worstRelativeToExact: worstRelative, boundRelative: (perCell - 1) * F32_UNIT_ROUNDOFF };
            }

            // ---- 3. Bad samples, and 4. what fixed-point loses ----
            {
                const cases = [
                    { name: 'NaN', value: Number.NaN, threads: 1024 },
                    { name: '-1', value: -1, threads: 1024 },
                    { name: '+infinity', value: Number.POSITIVE_INFINITY, threads: 1024 },
                    { name: '3e38', value: 3e38, threads: 1024 },
                    { name: '1e-4', value: 1e-4, threads: 1024 },
                    { name: '100', value: 100, threads: CROWD_THREADS },
                ] as const;
                const reads: Record<string, number[]> = {};
                for (const testCase of cases) {
                    const { taken } = await rig.run({ threadCount: testCase.threads, cellCount: 1, samples: [[testCase.value, testCase.value, testCase.value]], neighbours: true }, 'add');
                    const got = Array.from(taken.subarray(0, 4));
                    reads[testCase.name] = got;
                    if (got[3] !== testCase.threads) fail(`${sampleSums}: ${testCase.threads} samples of ${testCase.name} count ${got[3]}`);
                    if (!float) continue;
                    const sum = got[0];
                    const finite = got.slice(0, 3).every((value) => Number.isFinite(value));
                    if (!finite) fail(`float: samples of ${testCase.name} sum to ${got.slice(0, 3).join(', ')}, not a finite number`);
                    const bounded = Math.fround(MAX_CELL_SAMPLE_RADIANCE);
                    const expected =
                        testCase.name === 'NaN' || testCase.name === '-1'
                            ? 0
                            : testCase.name === '+infinity' || testCase.name === '3e38'
                              ? bounded * testCase.threads
                              : Math.fround(testCase.value) * testCase.threads;
                    const tolerance = expected * (testCase.threads - 1) * F32_UNIT_ROUNDOFF;
                    if (Math.abs(sum - expected) > tolerance) fail(`float: ${testCase.threads} samples of ${testCase.name} sum to ${sum}, not ${expected} within ${tolerance}`);
                }
                result.badAndEdgeSamples = reads;
            }

            // ---- 5. Write and take ----
            {
                const samples = variedSamples().slice(0, 64);
                const { words: written, taken } = await rig.run({ threadCount: 64, cellCount: 64, samples, neighbours: true }, 'store');
                let off = 0;
                samples.forEach((sample, cell) => {
                    // Float: the sample's bits. Fixed-point: its whole number of thousandths.
                    const expected = float ? Array.from(new Uint32Array(new Float32Array(sample).buffer)) : sample.map(quantize);
                    const got = Array.from(written.subarray(cell * 4, cell * 4 + 4));
                    if ((got.slice(0, 3).some((word, channel) => word !== expected[channel]) || got[3] !== 1 || taken[cell * 4 + 3] !== 1) && ++off <= 3) {
                        fail(`${sampleSums}: cell ${cell} written as words ${expected.join(', ')} holds ${got.join(', ')}`);
                    }
                });
                // The take cleared it: the words are zero, and a second take reads no samples.
                const words = await rig.scratchWords(64);
                if (words.some((word) => word !== 0)) fail(`${sampleSums}: the take left words in the scratch`);
                const again = await rig.take(64);
                if (again.some((value) => value !== 0)) fail(`${sampleSums}: a second take read samples`);
            }

            // ---- Timing (VITE_RC_CELL_SUMS_TIMING=1) ----
            if (TIMING && device.features.has('timestamp-query')) {
                const timings: { cells: number; arrangement: string; light: string; medianMs: number }[] = [];
                const querySet = device.createQuerySet({ type: 'timestamp', count: 2 * TIMED_DISPATCHES });
                const resolve = device.createBuffer({ size: 16 * TIMED_DISPATCHES, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
                const readback = device.createBuffer({ size: 16 * TIMED_DISPATCHES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
                for (const cells of [1, 64, 1024, 4096, CROWD_THREADS]) {
                    for (const neighbours of cells === 1 || cells === CROWD_THREADS ? [true] : [true, false]) {
                        for (const lit of [true, false]) {
                            rig.clear();
                            const sample: [number, number, number] = lit ? [0.25, 0.5, 1] : [0, 0, 0];
                            rig.setDispatch({ threadCount: CROWD_THREADS, cellCount: cells, samples: [sample], neighbours });
                            const warm = device.createCommandEncoder();
                            for (let index = 0; index < WARM_DISPATCHES; index++) rig.encode(warm, 'add', CROWD_THREADS);
                            device.queue.submit([warm.finish()]);
                            const timed = device.createCommandEncoder();
                            for (let index = 0; index < TIMED_DISPATCHES; index++) {
                                rig.encode(timed, 'add', CROWD_THREADS, { querySet, beginningOfPassWriteIndex: 2 * index, endOfPassWriteIndex: 2 * index + 1 });
                            }
                            timed.resolveQuerySet(querySet, 0, 2 * TIMED_DISPATCHES, resolve, 0);
                            timed.copyBufferToBuffer(resolve, 0, readback, 0, 16 * TIMED_DISPATCHES);
                            device.queue.submit([timed.finish()]);
                            await readback.mapAsync(GPUMapMode.READ);
                            const stamps = new BigUint64Array(readback.getMappedRange().slice(0));
                            readback.unmap();
                            const ms: number[] = [];
                            for (let index = 0; index < TIMED_DISPATCHES; index++) {
                                const value = Number(stamps[2 * index + 1] - stamps[2 * index]) / 1e6;
                                if (value > 0 && value < 1000) ms.push(value);
                            }
                            const arrangement = neighbours ? 'neighbours' : 'spread';
                            const light = lit ? 'lit' : 'unlit';
                            const medianMs = ms.length > 0 ? median(ms) : Number.NaN;
                            timings.push({ cells, arrangement, light, medianMs });
                            log(`${sampleSums}: ${CROWD_THREADS} samples into ${cells} cells (${arrangement}, ${light}): ${medianMs.toFixed(4)} ms`);
                        }
                    }
                }
                querySet.destroy();
                resolve.destroy();
                readback.destroy();
                result.timing = timings;
            } else if (TIMING) {
                log('timing asked for, but the device has no timestamp-query');
            }

            rig.dispose();
            data[sampleSums] = result;
            log(`${sampleSums}: ${JSON.stringify({ crowdedCell: result.crowdedCell, varied: result.varied })}`);
        }

        assert(failures.length === 0, `${failures.length} checks failed: ${failures.slice(0, 6).join(' | ')}`);
        return data;
    },
    { optionalFeatures: ['timestamp-query'] },
);
