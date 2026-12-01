/**
 * SRC.4 step 1.2: the sparse probe storage of Split RC on the GPU
 * (`packages/radiance-cascades/src/probes.ts`).
 *
 * After every frame the page reads the tables, the probe records, the free
 * lists and the counters back, and checks them against what the CPU
 * functions (`cells.ts`) say the frame needs. A dense grid, or probes that
 * don't keep their slots, or slots that are never freed, fail it.
 *
 * A room of surfaces on four levels of detail:
 * 1. **Every pixel finds its probe.** The first cascade's table holds
 *    exactly the keys the CPU computes for the pixels, each cascade above
 *    holds exactly the cells around the probes below, every key has a slot
 *    of its own, and the slot's record names the key's cell. A GPU pass also
 *    looks every pixel's probes up with the production lookup, also for
 *    the pixels on cell faces and level edges that the CPU comparison leaves
 *    out.
 * 2. **A probe keeps its slot.** The same frame again: every key has the
 *    slot it had, nothing is born.
 * 3. **An unseen probe is freed, and its slot is reused.** The camera moves:
 *    keys still needed keep their slots, new keys take slots from last
 *    frame's free list, and the slots of keys no longer needed are on the
 *    new free list.
 * 4. **A kept probe lives exactly its lifetime.** Every third first-cascade
 *    probe is told to stay 4 frames. With an empty screen those, and the
 *    probes of the cascades above around them, are there for 3 more frames
 *    in the same slots, and gone on the 4th.
 * 5. **Reset** forgets everything. **A key names a cell only near the
 *    camera** (it holds coordinates modulo 512), and two cases depend on it.
 *    A kept probe is let go when the camera jumps away, and doesn't come
 *    back when the camera returns. And when the whole view moves by exactly
 *    512 cells of the first level of detail, so each of that level's new
 *    cells has the key of an old one, every probe is new: none takes over an
 *    old probe's slot.
 *
 * A pool of 64 probes:
 * 6. **A full pool drops probes without corrupting others.** 150 cells ask
 *    for 64 slots: 64 get one each, 86 are counted as unassigned, and the 64
 *    keep their slots next frame. The same in the cascades above: 600
 *    cells far apart need 600 probes in each cascade, and each cascade holds
 *    what it can.
 * 7. **A full table too.** 600 cells ask a 256-entry table: the table
 *    refuses some, and everything in it is still consistent. Two frames
 *    after the load drops to 40 cells, all 40 have probes.
 * 8. **Many threads, one cell.** 65,536 pixels in one cell ask at once and
 *    get one probe in each cascade.
 *
 * The default settings (32,768 probes, 6.25 cm apart):
 * 9. **A dense floor at full size.** 49,152 pixels 3 cm apart: the tables
 *    checked as in section 1, with about 11,000 first-cascade probes, and
 *    slots kept on a second frame.
 *
 * Sections 1 to 9 run twice: as the store is by default, where a pixel
 * leaves out the probe requests of the pixel to its left
 * (`skipRepeatedRequests`, `SplitRcProbeOptions`), and again with it off,
 * where every pixel inserts as in the paper. Every check above must hold
 * either way. Then:
 * 10. **Skipping repeated requests keeps the tables.** Two stores, one with
 *    the skip and one without, rebuild from the same screens: the room with
 *    every surface (cell faces and level edges included, keyed by the GPU
 *    alone), the room from the moved camera, and the dense floor. Every
 *    cascade's table holds exactly the same keys in both. The CPU model
 *    (`rowInserts()` in `requests.ts`) gives how many inserts the skip
 *    leaves out of the room's first screen, as a number, not a check.
 *
 * Correctness only, nothing timed.
 * `pnpm test:gpu --filter rc-split-probes`
 */

import { decodeKey, EMPTY_KEY, hashKey, levelsOf } from '../../../../packages/radiance-cascades/src/cells.ts';
import type { Vec3 } from '../../../../packages/radiance-cascades/src/directions.ts';
import { SplitRcProbes, type SplitRcProbeOptions } from '../../../../packages/radiance-cascades/src/probes.ts';
import { pixelRequests, rowInserts } from '../../../../packages/radiance-cascades/src/requests.ts';
import type { SplitRcSettings } from '../../../../packages/radiance-cascades/src/settings.ts';
import { MAX_TABLE_STEPS, NO_SLOT } from '../../../../packages/radiance-cascades/src/wgsl/probes.ts';
import { assert, runGpuTest } from '../../client.ts';
import {
    asFloats,
    countWhere,
    findEntry,
    floorCells,
    frame,
    isAmbiguous,
    parentProbes,
    pixelProbes,
    readState,
    roomSurfaces,
    seenFrom,
    slotsByKey,
    TestScreen,
    type CascadeState,
    type Pixel,
    type ProbeSet,
    type StoreState,
} from '../rc-split-shared/probes.ts';
import { Mismatches, readBuffer, seededRandom } from '../rc-split-shared/util.ts';

interface Expectation {
    /** Every requested key must be in the table (false once a table overflows on purpose). */
    everyRequestInTable: boolean;
    /** Every key in the table must have a slot (false once a pool overflows on purpose). */
    everyKeyAssigned: boolean;
}

/**
 * Checks one cascade of a frame against the probes it was asked for, and
 * returns the probes it holds, which are what the next cascade is asked for.
 *
 * Always checked: the table holds only requested keys, each once and where a
 * lookup finds it; no two keys share a slot; a slot's record names its key's
 * cell and is alive; nothing else is alive; the counters and the free list
 * agree with all that.
 */
function checkCascade(what: string, settings: SplitRcSettings, camera: Vec3, frame: number, cascade: number, state: CascadeState, requested: ProbeSet, expectation: Expectation): ProbeSet {
    const wrong = new Mismatches();
    const capacity = state.freeList.length;
    const held: ProbeSet = new Map();
    const keysInTable = new Set<number>();
    const slotOwner = new Map<number, number>();

    state.tableKeys.forEach((key, entry) => {
        if (key === EMPTY_KEY) {
            wrong.expect(state.tableSlots[entry] === NO_SLOT, () => `empty entry ${entry} has slot ${state.tableSlots[entry]}`);
            return;
        }
        const probe = requested.get(key);
        wrong.expect(probe !== undefined, () => `key ${key} is in the table but no one asked for it`);
        wrong.expect(!keysInTable.has(key), () => `key ${key} is in the table twice`);
        keysInTable.add(key);
        wrong.expect(findEntry(state.tableKeys, key) === entry, () => `a lookup of key ${key} doesn't end at its entry ${entry}`);
        const slot = state.tableSlots[entry];
        if (slot === NO_SLOT || !probe) return;
        wrong.expect(slot < capacity, () => `key ${key} has slot ${slot}, past the capacity ${capacity}`);
        wrong.expect(!slotOwner.has(slot), () => `keys ${key} and ${slotOwner.get(slot)} share slot ${slot}`);
        slotOwner.set(slot, key);
        const record = state.record(slot);
        wrong.expect(
            record.level === probe.level && record.cell.every((coordinate, axis) => coordinate === probe.cell[axis]),
            () => `slot ${slot} of key ${key} holds cell [${record.cell}] level ${record.level}, expected [${probe.cell}] level ${probe.level}`,
        );
        wrong.expect(record.alive === frame, () => `slot ${slot} of key ${key} was last alive in frame ${record.alive}`);
        // A probe born this frame must not inherit the lifetime of the probe that had its slot before.
        wrong.expect(record.born !== frame || record.expiry === 0, () => `slot ${slot} of the new key ${key} is told to stay until frame ${record.expiry}`);
        // The record's cell must be the one the key names from this camera, on the CPU as well.
        const decoded = decodeKey(settings, key, camera, cascade);
        wrong.expect(decoded.level === probe.level && decoded.cell.every((coordinate, axis) => coordinate === probe.cell[axis]), () => `key ${key} decodes to [${decoded.cell}], not [${probe.cell}]`);
        held.set(key, probe);
    });

    if (expectation.everyRequestInTable) {
        for (const key of requested.keys()) wrong.expect(keysInTable.has(key), () => `requested key ${key} is not in the table`);
    }
    if (expectation.everyKeyAssigned) {
        wrong.expect(held.size === keysInTable.size, () => `${keysInTable.size - held.size} keys in the table have no slot`);
    }

    // Slots alive by their records are exactly the slots the table hands out.
    const aliveSlots = new Set<number>();
    for (let slot = 0; slot < capacity; slot++) if (state.record(slot).alive === frame) aliveSlots.add(slot);
    wrong.expect(aliveSlots.size === slotOwner.size && [...aliveSlots].every((slot) => slotOwner.has(slot)), () => `${aliveSlots.size} records are alive, but the table hands out ${slotOwner.size} slots`);

    const { counters } = state;
    wrong.expect(counters.probes === held.size, () => `the probes counter says ${counters.probes}, the table holds ${held.size}`);
    wrong.expect(counters.unassigned === keysInTable.size - held.size, () => `the unassigned counter says ${counters.unassigned}, ${keysInTable.size - held.size} keys have no slot`);
    wrong.expect(counters.free === capacity - held.size, () => `the free counter says ${counters.free}, ${capacity - held.size} slots hold no probe`);
    if (expectation.everyRequestInTable) wrong.expect(counters.refused === 0, () => `${counters.refused} requests were refused`);

    // The free list names every slot without a probe, once.
    const free = new Set(state.freeList.subarray(0, counters.free));
    wrong.expect(free.size === counters.free, () => 'a slot is on the free list twice');
    wrong.expect([...free].every((slot) => slot < capacity && !aliveSlots.has(slot)), () => 'a slot with a probe is on the free list');

    wrong.assertNone(`${what}, cascade ${cascade}`);
    return held;
}

/**
 * Checks every cascade of a frame, bottom up, and returns what each holds.
 * The first cascade was asked for `firstRequests`; each cascade above for the
 * cells around the probes the cascade below holds.
 */
function checkFrame(what: string, store: SplitRcProbes, camera: Vec3, state: StoreState, firstRequests: ProbeSet, expectation: Expectation): ProbeSet[] {
    assert(state.frame === store.frame, `${what}: the state was read in another frame`);
    const held: ProbeSet[] = [];
    let requests = firstRequests;
    for (const [cascade, cascadeState] of state.cascades.entries()) {
        held.push(checkCascade(what, store.settings, camera, state.frame, cascade, cascadeState, requests, expectation));
        requests = parentProbes(held[cascade]);
    }
    return held;
}

// ---------------------------------------------------------------------------
// GPU passes of the test, built on the production shader code
// ---------------------------------------------------------------------------

/**
 * Counts, per pixel, the probes the production lookup finds for it: one per
 * cascade and level of detail it uses, with a record that names the pixel's
 * cell and is alive. This is what a shading or ray pass will do.
 */
async function createPixelLookup(device: GPUDevice, store: SplitRcProbes) {
    const layout = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
    });
    const code = /* wgsl */ `
${store.shaderHead}
@group(1) @binding(0) var worldPosition: texture_2d<f32>;
@group(1) @binding(1) var worldNormal: texture_2d<f32>;
// Two words a pixel: the probes found, and the probes the pixel's levels of detail call for.
@group(1) @binding(2) var<storage, read_write> found: array<u32>;

@compute @workgroup_size(8, 8)
fn lookUp(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(worldPosition);
    if (any(id.xy >= size)) {
        return;
    }
    var count = 0u;
    var wanted = 0u;
    let surface = textureLoad(worldPosition, id.xy, 0);
    if (surface.w > 0.0) {
        let normal = textureLoad(worldNormal, id.xy, 0).xyz;
        let levels = splitRcLevelsOf(surface.xyz, splitRcFrame.camera, 0.0);
        for (var i = 0u; i < 2u; i++) {
            if (levels.weight[i] <= 0.0) {
                continue;
            }
            let level = levels.level[i];
            wanted += SPLIT_RC_CASCADES;
            for (var cascade = 0u; cascade < SPLIT_RC_CASCADES; cascade++) {
                let cell = splitRcSurfaceCell(surface.xyz, normal, level, cascade);
                let slot = splitRcLookup(cascade, splitRcKeyOf(cell, level));
                if (slot == SPLIT_RC_NO_SLOT) {
                    continue;
                }
                let index = splitRcProbeIndex(cascade, slot);
                if (splitRcIsAlive(cascade, slot) && all(splitRcProbeCell(index) == cell) && splitRcProbeLevel(index) == level) {
                    count += 1u;
                }
            }
        }
    }
    let pixel = id.y * size.x + id.x;
    found[2u * pixel] = count;
    found[2u * pixel + 1u] = wanted;
}`;
    const pipeline = await device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [store.probeGroupLayout, layout] }),
        compute: { module: device.createShaderModule({ code }), entryPoint: 'lookUp' },
    });
    return async (screen: TestScreen): Promise<Uint32Array> => {
        const found = device.createBuffer({ size: screen.width * screen.height * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        try {
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, store.probeGroup);
            pass.setBindGroup(1, device.createBindGroup({
                layout,
                entries: [
                    { binding: 0, resource: screen.screen.worldPosition },
                    { binding: 1, resource: screen.screen.worldNormal },
                    { binding: 2, resource: { buffer: found } },
                ],
            }));
            pass.dispatchWorkgroups(Math.ceil(screen.width / 8), Math.ceil(screen.height / 8));
            pass.end();
            device.queue.submit([encoder.finish()]);
            return new Uint32Array(await readBuffer(device, found));
        } finally {
            found.destroy();
        }
    };
}

/** Which first-cascade slots the keep pass below tells to stay. */
const KEEP_EVERY = 3;
const KEEP_FRAMES = 4;

/** Tells every third first-cascade probe that is alive to stay `KEEP_FRAMES` frames, as a ray deposit will. */
async function createKeepPass(device: GPUDevice, store: SplitRcProbes) {
    const code = /* wgsl */ `
${store.shaderHead}
@compute @workgroup_size(64)
fn keep(@builtin(global_invocation_id) id: vec3u) {
    let slot = id.x;
    if (slot < SPLIT_RC_CAPACITY[0] && splitRcIsAlive(0u, slot) && slot % ${KEEP_EVERY}u == 0u) {
        splitRcKeepProbe(slot, ${KEEP_FRAMES}u);
    }
}`;
    const pipeline = await device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [store.probeGroupLayout] }),
        compute: { module: device.createShaderModule({ code }), entryPoint: 'keep' },
    });
    return () => {
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, store.probeGroup);
        pass.dispatchWorkgroups(Math.ceil(store.layout.cascades[0].capacity / 64));
        pass.end();
        device.queue.submit([encoder.finish()]);
    };
}

// ---------------------------------------------------------------------------
// Sections 1 to 5: a room
// ---------------------------------------------------------------------------

/** The room's store settings: five levels of detail within a few metres. */
const ROOM_SETTINGS: Partial<SplitRcSettings> = { spacing: 0.125, levelDistance: 1, levels: 5, blendingRadius: 1.25, maxProbes: 4096 };
const ROOM_SCREEN = { width: 96, height: 64 } as const;

/** The room's surfaces, a pixel each, and the two cameras it is seen from. */
function roomScene() {
    // Far from the origin, so cell coordinates pass 511 and wrap in the keys.
    const anchor: Vec3 = [400.3, 0, -212.9];
    return {
        surfaces: roomSurfaces(anchor, ROOM_SCREEN.width, ROOM_SCREEN.height),
        // Cameras as the frame constants' 32-bit floats hold them, like the surfaces.
        firstCamera: asFloats([anchor[0], 0.9, anchor[2]]),
        movedCamera: asFloats([anchor[0] + 0.6, 0.9, anchor[2] + 0.35]),
    };
}

async function roomChecks(device: GPUDevice, options: SplitRcProbeOptions) {
    const store = await SplitRcProbes.create(device, ROOM_SETTINGS, options);
    const { settings, layout } = store;
    const screen = new TestScreen(device, ROOM_SCREEN.width, ROOM_SCREEN.height);
    const allFound: Expectation = { everyRequestInTable: true, everyKeyAssigned: true };
    try {
        const { surfaces, firstCamera, movedCamera } = roomScene();
        const lookUp = await createPixelLookup(device, store);
        const keepSome = await createKeepPass(device, store);

        // 1. Every pixel finds its probe.
        const firstPixels = seenFrom(settings, surfaces, firstCamera);
        const firstRequests = pixelProbes(settings, firstPixels, firstCamera);
        const levelsUsed = new Set([...firstRequests.values()].map(({ level }) => level));
        assert(levelsUsed.size >= 4, `the room should span four levels of detail, it spans ${levelsUsed.size}`);
        assert(countWhere(firstPixels, (pixel) => pixel !== null) > screen.width * screen.height * 0.6, 'too many pixels were left out as ambiguous');

        const first = await frame(device, store, screen, firstPixels, firstCamera);
        const firstHeld = checkFrame('1. first frame', store, firstCamera, first, firstRequests, allFound);
        firstHeld.forEach((held, cascade) => assert(held.size <= layout.cascades[cascade].capacity * 0.9, `the room needs ${held.size} probes of cascade ${cascade}, too close to its capacity`));
        assert(firstHeld.every((held, cascade) => cascade === 0 || held.size < firstHeld[cascade - 1].size), 'each cascade should hold fewer probes than the one below');

        const found = await lookUp(screen);
        const lookups = new Mismatches();
        firstPixels.forEach((pixel, index) => {
            const levels = pixel ? countWhere(levelsOf(settings, pixel.position, firstCamera), ({ weight }) => weight > 0) : 0;
            lookups.expect(found[2 * index] === levels * settings.cascades, () => `pixel ${index} found ${found[2 * index]} probes, expected ${levels * settings.cascades}`);
            lookups.expect(found[2 * index + 1] === levels * settings.cascades, () => `pixel ${index}: the GPU's levels call for ${found[2 * index + 1]} probes, the CPU's for ${levels * settings.cascades}`);
        });
        lookups.assertNone('1. the GPU lookup of every pixel');
        const pixelsOnTwoLevels = countWhere(firstPixels, (pixel) => pixel !== null && levelsOf(settings, pixel.position, firstCamera).every(({ weight }) => weight > 0));
        assert(pixelsOnTwoLevels > 50, `only ${pixelsOnTwoLevels} pixels blend two levels of detail`);

        // 2. A probe keeps its slot: the same frame again.
        const firstSlots = first.cascades.map(slotsByKey);
        const second = await frame(device, store, screen, firstPixels, firstCamera);
        checkFrame('2. the same frame again', store, firstCamera, second, firstRequests, allFound);
        second.cascades.forEach((cascadeState, cascade) => {
            const slots = slotsByKey(cascadeState);
            for (const [key, slot] of firstSlots[cascade]) {
                assert(slots.get(key) === slot, `2. cascade ${cascade}: key ${key} moved from slot ${slot} to ${slots.get(key)}`);
                assert(cascadeState.record(slot).born === 1, `2. cascade ${cascade}: slot ${slot} was born again`);
            }
        });
        const secondStats = await store.readStats();
        assert(secondStats.frame === 2, `readStats() says frame ${secondStats.frame}`);
        secondStats.cascades.forEach((stats, cascade) => {
            assert(stats.probes === firstHeld[cascade].size && stats.capacity === layout.cascades[cascade].capacity, `2. readStats() cascade ${cascade}: ${JSON.stringify(stats)}`);
            assert(stats.born === 0 && stats.unassigned === 0 && stats.refusedRequests === 0, `2. cascade ${cascade}: nothing should be born or dropped, got ${JSON.stringify(stats)}`);
        });

        // 3. The camera moves: probes still needed stay, new ones reuse free slots, the rest are freed.
        const movedPixels = seenFrom(settings, surfaces, movedCamera);
        const movedRequests = pixelProbes(settings, movedPixels, movedCamera);
        const third = await frame(device, store, screen, movedPixels, movedCamera);
        const thirdHeld = checkFrame('3. the camera moved', store, movedCamera, third, movedRequests, allFound);
        const turnover: { stayed: number; born: number; freed: number }[] = [];
        third.cascades.forEach((cascadeState, cascade) => {
            const before = slotsByKey(second.cascades[cascade]);
            const after = slotsByKey(cascadeState);
            const freeBefore = new Set(second.cascades[cascade].freeList.subarray(0, second.cascades[cascade].counters.free));
            const freeAfter = new Set(cascadeState.freeList.subarray(0, cascadeState.counters.free));
            const counts = { stayed: 0, born: 0, freed: 0 };
            for (const [key, slot] of after) {
                const record = cascadeState.record(slot);
                if (before.has(key)) {
                    counts.stayed += 1;
                    assert(before.get(key) === slot && record.born === 1, `3. cascade ${cascade}: key ${key} lost its slot ${before.get(key)} (now ${slot}, born ${record.born})`);
                } else {
                    counts.born += 1;
                    assert(record.born === 3, `3. cascade ${cascade}: new key ${key} says it was born in frame ${record.born}`);
                    assert(freeBefore.has(slot), `3. cascade ${cascade}: new key ${key} took slot ${slot}, which was not free`);
                }
            }
            for (const [key, slot] of before) {
                if (after.has(key)) continue;
                counts.freed += 1;
                assert(freeAfter.has(slot), `3. cascade ${cascade}: slot ${slot} of the unseen key ${key} was not freed`);
            }
            assert(cascadeState.counters.requested === counts.born, `3. cascade ${cascade}: ${cascadeState.counters.requested} slots requested for ${counts.born} new keys`);
            turnover.push(counts);
        });
        // The move must exercise all three paths, or the asserts above checked nothing.
        assert(turnover[0].stayed > 100 && turnover[0].born > 20 && turnover[0].freed > 20, `3. the camera move should keep, add and free first-cascade probes: ${JSON.stringify(turnover[0])}`);

        // 4. Kept probes live exactly their lifetime with nobody asking for them.
        keepSome();
        const thirdSlots = third.cascades.map(slotsByKey);
        const kept: ProbeSet = new Map([...thirdHeld[0]].filter(([key]) => thirdSlots[0].get(key)! % KEEP_EVERY === 0));
        assert(kept.size > 50 && kept.size < thirdHeld[0].size, `4. ${kept.size} of ${thirdHeld[0].size} probes kept`);
        const afterKeep = await readState(device, store);
        for (const [key, slot] of thirdSlots[0]) {
            const expected = kept.has(key) ? third.frame + KEEP_FRAMES - 1 : 0;
            assert(afterKeep.cascades[0].record(slot).expiry === expected, `4. slot ${slot} is told to stay until frame ${afterKeep.cascades[0].record(slot).expiry}, expected ${expected}`);
        }
        const emptyScreen: Pixel[] = [];
        const keptCounts: number[][] = [];
        for (let extra = 1; extra < KEEP_FRAMES; extra++) {
            const state = await frame(device, store, screen, emptyScreen, movedCamera);
            const held = checkFrame(`4. kept probes, frame ${state.frame}`, store, movedCamera, state, kept, allFound);
            keptCounts.push(held.map((probes) => probes.size));
            state.cascades.forEach((cascadeState, cascade) => {
                for (const [key, slot] of slotsByKey(cascadeState)) {
                    assert(thirdSlots[cascade].get(key) === slot, `4. frame ${state.frame}, cascade ${cascade}: kept key ${key} moved from slot ${thirdSlots[cascade].get(key)} to ${slot}`);
                }
            });
        }
        const afterLifetime = await frame(device, store, screen, emptyScreen, movedCamera);
        checkFrame('4. after the lifetime', store, movedCamera, afterLifetime, new Map(), allFound);
        afterLifetime.cascades.forEach((cascadeState, cascade) => {
            assert(cascadeState.counters.probes === 0 && cascadeState.counters.free === layout.cascades[cascade].capacity, `4. cascade ${cascade} still holds probes after the lifetime`);
        });

        // The room again: everything comes back, born now.
        const back = await frame(device, store, screen, firstPixels, firstCamera);
        checkFrame('4. the room again', store, firstCamera, back, firstRequests, allFound);
        for (const [, slot] of slotsByKey(back.cascades[0])) assert(back.cascades[0].record(slot).born === back.frame, '4. a probe of the empty frames survived');

        // 5. Reset, then a kept probe the camera leaves far behind.
        store.reset();
        const afterReset = await frame(device, store, screen, firstPixels, firstCamera);
        assert(afterReset.frame === 1, `5. reset should restart the frames, got frame ${afterReset.frame}`);
        const resetHeld = checkFrame('5. after reset', store, firstCamera, afterReset, firstRequests, allFound);
        afterReset.cascades.forEach((cascadeState, cascade) => {
            assert(cascadeState.counters.requested === resetHeld[cascade].size, `5. cascade ${cascade}: after reset every probe should be new`);
        });
        keepSome();
        // 2,000 m is 16,000 first-cascade cells: a key's 9 bits a coordinate can't tell that cell from a near one.
        const farCamera = asFloats([firstCamera[0] + 2000, firstCamera[1], firstCamera[2]]);
        const leftBehind = await frame(device, store, screen, emptyScreen, farCamera);
        checkFrame('5. the camera jumped away', store, farCamera, leftBehind, new Map(), allFound);
        // Back again, still within the lifetime: a probe that was let go stays gone.
        const returned = await frame(device, store, screen, emptyScreen, firstCamera);
        checkFrame('5. the camera came back', store, firstCamera, returned, new Map(), allFound);

        // The whole view moves by exactly 512 first-cascade cells of level 0: each of that level's
        // new cells has the key of an old cell. (Coarser cells move by 256 or fewer, a different
        // key.) 64 m is a whole number of float steps here, so the cells shift by exactly 512.
        const keyPeriod = 512 * settings.spacing;
        const shift = (position: Vec3): Vec3 => asFloats([position[0] + keyPeriod, position[1], position[2]]);
        const before = await frame(device, store, screen, firstPixels, firstCamera);
        const shiftedCamera = shift(firstCamera);
        const shiftedPixels = firstPixels.map((pixel) => pixel && { position: shift(pixel.position), normal: pixel.normal });
        const shiftedRequests = pixelProbes(settings, shiftedPixels, shiftedCamera);
        const sharedKeys = countWhere(shiftedRequests.keys(), (key) => firstRequests.has(key));
        assert(sharedKeys > 100, `5. only ${sharedKeys} cells of the shifted view have the key of an old cell`);
        const shifted = await frame(device, store, screen, shiftedPixels, shiftedCamera);
        const shiftedHeld = checkFrame('5. the view moved by 512 cells', store, shiftedCamera, shifted, shiftedRequests, allFound);
        shifted.cascades.forEach((cascadeState, cascade) => {
            for (const [key, slot] of slotsByKey(cascadeState)) {
                assert(cascadeState.record(slot).born === shifted.frame, `5. cascade ${cascade}: key ${key} took over the probe of another cell (slot ${slot}, born in frame ${cascadeState.record(slot).born})`);
            }
            assert(cascadeState.counters.requested === shiftedHeld[cascade].size, `5. cascade ${cascade}: ${cascadeState.counters.requested} new probes counted for ${shiftedHeld[cascade].size} new cells`);
        });
        assert(before.cascades[0].counters.probes === shiftedHeld[0].size, '5. the shifted view should need as many probes as the first');

        // The lookup on every surface, also those on cell faces and level edges that the screens
        // above leave out. Here the GPU's own levels say how many probes a pixel should find.
        store.reset();
        await frame(device, store, screen, surfaces, firstCamera);
        const foundUnfiltered = await lookUp(screen);
        const unfiltered = new Mismatches();
        surfaces.forEach((surface, index) => {
            unfiltered.expect(foundUnfiltered[2 * index] === foundUnfiltered[2 * index + 1], () => `pixel ${index} found ${foundUnfiltered[2 * index]} of ${foundUnfiltered[2 * index + 1]} probes`);
            unfiltered.expect((foundUnfiltered[2 * index + 1] > 0) === (surface !== null), () => `pixel ${index}: surface and probes wanted disagree`);
        });
        unfiltered.assertNone('5. the GPU lookup of every surface, edges included');
        const edgePixels = countWhere(surfaces, (surface) => surface !== null && isAmbiguous(settings, surface, firstCamera));
        assert(edgePixels > 100, `only ${edgePixels} surfaces are on a cell face or level edge`);

        return {
            probes: firstHeld.map((held) => held.size),
            capacity: layout.cascades.map(({ capacity }) => capacity),
            levelsOfDetail: levelsUsed.size,
            pixelsOnTwoLevels,
            cameraMove: turnover,
            keptProbesPerFrame: keptCounts,
            edgePixelsLookedUp: edgePixels,
            cellsSharingAnOldKey: sharedKeys,
            megabytes: store.bytes / 2 ** 20,
        };
    } finally {
        screen.destroy();
        store.dispose();
    }
}

// ---------------------------------------------------------------------------
// Sections 6 and 7: a pool of 64 probes
// ---------------------------------------------------------------------------

async function fullPoolChecks(device: GPUDevice, options: SplitRcProbeOptions) {
    // A first level wide enough that every cell below is in level 0 alone.
    const store = await SplitRcProbes.create(device, { spacing: 0.25, levelDistance: 32, levels: 2, maxProbes: 64 }, options);
    const { settings, layout } = store;
    const screen = new TestScreen(device, 32, 24);
    const capacity = layout.cascades[0].capacity;
    const tableSize = layout.cascades[0].tableSize;
    assert(capacity === 64 && tableSize === 256, `expected 64 probes in a 256-entry table, got ${capacity} in ${tableSize}`);
    try {
        const camera = asFloats([1.3, 1.1, 0.7]);
        const corner: Vec3 = [-3, 0, -2];

        // 6. 150 cells ask for 64 slots.
        const crowd = floorCells(settings, corner, 15, 10);
        const crowdRequests = pixelProbes(settings, crowd, camera);
        assert(crowdRequests.size === 150 && [...crowdRequests.values()].every(({ level }) => level === 0), 'the 150 cells should be 150 keys of level 0');
        // The table must take all 150 whatever order the threads insert in. Which entries end up
        // taken doesn't depend on the order, and no key walks farther than the longest run of them.
        assert(longestRun(tableSize, crowdRequests.keys()) < MAX_TABLE_STEPS / 2, 'the 150 keys cluster too much in the table for this test');
        const poolFull: Expectation = { everyRequestInTable: true, everyKeyAssigned: false };

        const crowded = await frame(device, store, screen, crowd, camera);
        const crowdedHeld = checkFrame('6. 150 cells, 64 slots', store, camera, crowded, crowdRequests, poolFull);
        assert(crowdedHeld[0].size === capacity, `6. ${crowdedHeld[0].size} probes for ${capacity} slots`);
        assert(crowded.cascades[0].counters.unassigned === 150 - capacity, `6. ${crowded.cascades[0].counters.unassigned} keys counted as unassigned, expected ${150 - capacity}`);
        const crowdedStats = await store.readStats();
        assert(crowdedStats.cascades[0].unassigned === 150 - capacity && crowdedStats.cascades[0].born === capacity, `6. readStats(): ${JSON.stringify(crowdedStats.cascades[0])}`);

        // The 64 that got a slot keep it; the others can't push them out.
        const crowdedSlots = slotsByKey(crowded.cascades[0]);
        const crowdedAgain = await frame(device, store, screen, crowd, camera);
        checkFrame('6. the same 150 cells again', store, camera, crowdedAgain, crowdRequests, poolFull);
        const slotsAgain = slotsByKey(crowdedAgain.cascades[0]);
        assert(slotsAgain.size === capacity, `6. ${slotsAgain.size} probes in the second crowded frame`);
        for (const [key, slot] of crowdedSlots) assert(slotsAgain.get(key) === slot, `6. key ${key} lost slot ${slot} to the crowd`);

        // 7. 600 cells ask a 256-entry table.
        const flood = floorCells(settings, corner, 30, 20);
        const floodRequests = pixelProbes(settings, flood, camera);
        assert(floodRequests.size === 600, 'the 600 cells should be 600 keys');
        const flooded = await frame(device, store, screen, flood, camera);
        const floodedHeld = checkFrame('7. 600 cells, a 256-entry table', store, camera, flooded, floodRequests, { everyRequestInTable: false, everyKeyAssigned: false });
        const keysInTable = countWhere(flooded.cascades[0].tableKeys, (key) => key !== EMPTY_KEY);
        const { refused } = flooded.cascades[0].counters;
        assert(refused >= 600 - tableSize, `7. the table can hold ${tableSize} of 600 keys, but only ${refused} requests were refused`);
        assert(keysInTable + refused === 600, `7. ${keysInTable} keys in the table and ${refused} refused don't add up to 600`);

        // The load drops. A slot freed this frame is handed out next frame, so by the second frame all 40 have probes.
        const few = floorCells(settings, corner, 8, 5);
        const fewRequests = pixelProbes(settings, few, camera);
        const afterFlood = await frame(device, store, screen, few, camera);
        checkFrame('7. 40 cells after the flood', store, camera, afterFlood, fewRequests, poolFull);
        const recovered = await frame(device, store, screen, few, camera);
        const recoveredHeld = checkFrame('7. 40 cells, second frame', store, camera, recovered, fewRequests, { everyRequestInTable: true, everyKeyAssigned: true });
        assert(recoveredHeld[0].size === 40, `7. ${recoveredHeld[0].size} of 40 cells have probes two frames after the flood`);

        // 8. A screen of 65,536 pixels, all in one cell: with every pixel inserting, every thread inserts the
        // same key at once; with skipRepeatedRequests (the default) only each row's first pixel does, 256 threads.
        const wide = new TestScreen(device, 256, 256);
        try {
            const random = seededRandom(11);
            const within = (from: number) => from + (0.1 + 0.8 * random()) * settings.spacing;
            const oneCell: Pixel[] = Array.from({ length: wide.width * wide.height }, () => ({ position: asFloats([within(0.5), settings.spacing * 0.1, within(-1)]), normal: [0, 1, 0] as const }));
            const oneRequest = pixelProbes(settings, oneCell, camera);
            assert(oneRequest.size === 1, `the pixels should share one cell, they are in ${oneRequest.size}`);
            // Twice, so the second frame's key finds the first frame's slot.
            await frame(device, store, wide, oneCell, camera);
            const together = await frame(device, store, wide, oneCell, camera);
            const togetherHeld = checkFrame('8. 65,536 pixels in one cell', store, camera, together, oneRequest, { everyRequestInTable: true, everyKeyAssigned: true });
            assert(togetherHeld.every((held) => held.size === 1), `8. one cell should have one probe a cascade, got ${togetherHeld.map((held) => held.size)}`);
        } finally {
            wide.destroy();
        }

        return {
            crowd: { requested: 150, probes: crowdedHeld[0].size, unassigned: crowded.cascades[0].counters.unassigned },
            flood: { requested: 600, keysInTable, refused, probes: floodedHeld[0].size },
            probesFirstFrameAfterFlood: afterFlood.cascades[0].counters.probes,
        };
    } finally {
        screen.destroy();
        store.dispose();
    }
}

/** The longest run of taken entries in a table of `size` entries after linear-probing inserts of `keys`. */
function longestRun(size: number, keys: Iterable<number>): number {
    const taken = new Uint8Array(size);
    for (const key of keys) {
        let entry = hashKey(key) & (size - 1);
        while (taken[entry]) entry = (entry + 1) & (size - 1);
        taken[entry] = 1;
    }
    let longest = 0;
    let run = 0;
    // Twice around, so a run across the end of the table is counted whole.
    for (let i = 0; i < size * 2 && run < size; i++) {
        run = taken[i % size] ? run + 1 : 0;
        longest = Math.max(longest, run);
    }
    return longest;
}

// ---------------------------------------------------------------------------
// Section 9: the default settings
// ---------------------------------------------------------------------------

const DENSE_FLOOR_SCREEN = { width: 256, height: 192 } as const;

/** A floor under a camera, a pixel every 3 cm: about half the default first cascade's spacing, as on a real screen. */
function denseFloorScene() {
    const camera = asFloats([12.3, 1.6, -4.1]);
    const { width, height } = DENSE_FLOOR_SCREEN;
    const surfaces: Pixel[] = [];
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            surfaces.push({ position: asFloats([camera[0] + (x - width / 2 + 0.5) * 0.03, 0.004, camera[2] + (y - height / 2 + 0.5) * 0.03]), normal: [0, 1, 0] });
        }
    }
    return { camera, surfaces };
}

async function defaultSizeChecks(device: GPUDevice, options: SplitRcProbeOptions) {
    const store = await SplitRcProbes.create(device, {}, options);
    const { settings, layout } = store;
    const screen = new TestScreen(device, DENSE_FLOOR_SCREEN.width, DENSE_FLOOR_SCREEN.height);
    try {
        const { camera, surfaces } = denseFloorScene();
        const pixels = seenFrom(settings, surfaces, camera);
        const requests = pixelProbes(settings, pixels, camera);
        const everything: Expectation = { everyRequestInTable: true, everyKeyAssigned: true };
        const first = await frame(device, store, screen, pixels, camera);
        const held = checkFrame('9. default settings', store, camera, first, requests, everything);
        assert(held[0].size > 8000, `9. the floor should need thousands of first-cascade probes, it needs ${held[0].size}`);
        const firstSlots = first.cascades.map(slotsByKey);
        const second = await frame(device, store, screen, pixels, camera);
        checkFrame('9. default settings, again', store, camera, second, requests, everything);
        second.cascades.forEach((cascadeState, cascade) => {
            const slots = slotsByKey(cascadeState);
            for (const [key, slot] of firstSlots[cascade]) assert(slots.get(key) === slot, `9. cascade ${cascade}: key ${key} moved from slot ${slot} to ${slots.get(key)}`);
        });
        return {
            probes: held.map((probes) => probes.size),
            capacity: layout.cascades.map(({ capacity }) => capacity),
            megabytes: store.bytes / 2 ** 20,
        };
    } finally {
        screen.destroy();
        store.dispose();
    }
}

/** Section 6, second half: every cascade above the first runs out of slots. */
async function fullUpperCascadeChecks(device: GPUDevice, options: SplitRcProbeOptions) {
    // A first level of detail 63 m wide, so that all 600 cells below are well inside level 0 alone.
    const store = await SplitRcProbes.create(device, { spacing: 0.25, levelDistance: 63, levels: 2, maxProbes: 1024 }, options);
    const { settings, layout } = store;
    const screen = new TestScreen(device, 32, 24);
    try {
        // 600 cells, 8 cells apart: a last-cascade cell is 8 first-cascade cells wide, so no two share
        // a cell in any cascade, and every cascade is asked for 600 probes. Only the first has that many slots.
        const camera = asFloats([1.3, 1.1, 0.7]);
        const pixels: Pixel[] = [];
        for (let row = 0; row < 20; row++) {
            for (let column = 0; column < 30; column++) {
                pixels.push({ position: asFloats([(column - 15) * 8 * settings.spacing + 0.1, 0.025, (row - 10) * 8 * settings.spacing + 0.1]), normal: [0, 1, 0] });
            }
        }
        const requests = pixelProbes(settings, pixels, camera);
        assert(requests.size === 600 && [...requests.values()].every(({ level }) => level === 0), 'the 600 cells should be 600 keys of level 0');
        const capacities = layout.cascades.map(({ capacity }) => capacity);
        assert(capacities[0] >= 600 && capacities.slice(1).every((capacity) => capacity < 600), `expected room for 600 probes in the first cascade only, got ${capacities}`);

        const poolFull: Expectation = { everyRequestInTable: true, everyKeyAssigned: false };
        const state = await frame(device, store, screen, pixels, camera);
        const held = checkFrame('6. full cascades above the first', store, camera, state, requests, poolFull);
        // Each cascade holds what it has room for, of the cells around what the one below holds.
        const expected = capacities.map((capacity, cascade) => Math.min(capacity, cascade === 0 ? 600 : capacities[cascade - 1]));
        held.forEach((probes, cascade) => assert(probes.size === expected[cascade], `6. cascade ${cascade} holds ${probes.size} probes, expected ${expected[cascade]}`));

        const slots = state.cascades.map(slotsByKey);
        const again = await frame(device, store, screen, pixels, camera);
        checkFrame('6. full cascades above the first, again', store, camera, again, requests, poolFull);
        again.cascades.forEach((cascadeState, cascade) => {
            const slotsAgain = slotsByKey(cascadeState);
            for (const [key, slot] of slots[cascade]) assert(slotsAgain.get(key) === slot, `6. cascade ${cascade}: key ${key} lost slot ${slot}`);
        });
        return { requested: 600, capacity: capacities, probes: held.map((probes) => probes.size) };
    } finally {
        screen.destroy();
        store.dispose();
    }
}

// ---------------------------------------------------------------------------
// Section 10: skipping repeated requests keeps the tables
// ---------------------------------------------------------------------------

/** The keys in each cascade's table, whatever entries they sit at: the order of inserts moves keys between entries. */
function tableKeys(state: StoreState): Set<number>[] {
    return state.cascades.map((cascade) => new Set([...cascade.tableKeys].filter((key) => key !== EMPTY_KEY)));
}

/**
 * Rebuilds two stores from the same screen, one built with
 * `skipRepeatedRequests` and one without, and checks that each cascade's
 * table holds the same keys in both. Returns the keys per cascade.
 */
async function compareTables(what: string, device: GPUDevice, stores: { without: SplitRcProbes; withSkip: SplitRcProbes }, screen: TestScreen, pixels: readonly Pixel[], camera: Vec3): Promise<number[]> {
    const without = await frame(device, stores.without, screen, pixels, camera);
    const withSkip = await frame(device, stores.withSkip, screen, pixels, camera);
    const keysWithout = tableKeys(without);
    const keysWithSkip = tableKeys(withSkip);
    const wrong = new Mismatches();
    keysWithout.forEach((keys, cascade) => {
        const other = keysWithSkip[cascade];
        const onlyWithout = [...keys].filter((key) => !other.has(key));
        const onlyWithSkip = [...other].filter((key) => !keys.has(key));
        wrong.expect(
            onlyWithout.length === 0 && onlyWithSkip.length === 0,
            () => `cascade ${cascade}: ${onlyWithout.length} keys only without the skip (${onlyWithout.slice(0, 4)}), ${onlyWithSkip.length} only with it (${onlyWithSkip.slice(0, 4)})`,
        );
        // A table that refused inserts may hold different keys for a reason of its own: the comparison would prove nothing.
        for (const [name, state] of [['without', without], ['with', withSkip]] as const) {
            wrong.expect(state.cascades[cascade].counters.refused === 0, () => `cascade ${cascade}, ${name} the skip: ${state.cascades[cascade].counters.refused} inserts refused`);
        }
    });
    wrong.assertNone(`10. ${what}`);
    return keysWithout.map((keys) => keys.size);
}

/**
 * The first-cascade inserts of a screen by the CPU model, with and without
 * the skip: a row of the screen at a time, as the shader compares pixels.
 * Also checks on the CPU that both insert the keys `pixelProbes()` expects.
 */
function modelInserts(settings: SplitRcSettings, pixels: readonly Pixel[], width: number, camera: Vec3) {
    const requests = pixels.map((pixel) => pixelRequests(settings, pixel, camera));
    const rows = Array.from({ length: Math.ceil(requests.length / width) }, (_, row) => requests.slice(row * width, (row + 1) * width));
    const expected = [...pixelProbes(settings, pixels, camera).keys()].sort((a, b) => a - b);
    const count = (skipRepeatedRequests: boolean) => {
        const inserted = rows.flatMap((row) => rowInserts(row, skipRepeatedRequests).flat());
        const keys = [...new Set(inserted)].sort((a, b) => a - b);
        assert(keys.length === expected.length && keys.every((key, index) => key === expected[index]), `10. the CPU model inserts other keys than pixelProbes() expects (skip ${skipRepeatedRequests ? 'on' : 'off'})`);
        return inserted.length;
    };
    return { without: count(false), withSkip: count(true) };
}

async function skipKeepsTablesChecks(device: GPUDevice) {
    const created: SplitRcProbes[] = [];
    const pair = async (settings: Partial<SplitRcSettings>) => {
        const without = await SplitRcProbes.create(device, settings, { skipRepeatedRequests: false });
        created.push(without);
        const withSkip = await SplitRcProbes.create(device, settings, { skipRepeatedRequests: true });
        created.push(withSkip);
        assert(!without.skipRepeatedRequests && withSkip.skipRepeatedRequests, '10. the stores were not made with the skip as asked');
        return { without, withSkip };
    };
    const roomScreen = new TestScreen(device, ROOM_SCREEN.width, ROOM_SCREEN.height);
    const floorScreen = new TestScreen(device, DENSE_FLOOR_SCREEN.width, DENSE_FLOOR_SCREEN.height);
    try {
        const room = await pair(ROOM_SETTINGS);
        const { surfaces, firstCamera, movedCamera } = roomScene();
        // Every surface, those on cell faces and level edges too: there the GPU alone says which keys a pixel asks for.
        const roomKeys = await compareTables('the room, every surface', device, room, roomScreen, surfaces, firstCamera);
        // A second frame from elsewhere: the tables are rebuilt from the frame's own screen.
        const movedKeys = await compareTables('the room, the camera moved', device, room, roomScreen, surfaces, movedCamera);
        const roomInserts = modelInserts(room.without.settings, surfaces, ROOM_SCREEN.width, firstCamera);

        const floor = await pair({});
        const { camera, surfaces: floorSurfaces } = denseFloorScene();
        const floorKeys = await compareTables('the dense floor, default settings', device, floor, floorScreen, floorSurfaces, camera);
        const floorInserts = modelInserts(floor.without.settings, floorSurfaces, DENSE_FLOOR_SCREEN.width, camera);
        assert(floorInserts.withSkip < floorInserts.without, `10. on the dense floor the skip should leave inserts out: ${JSON.stringify(floorInserts)}`);

        return {
            keysPerCascade: { room: roomKeys, roomMoved: movedKeys, denseFloor: floorKeys },
            firstCascadeInsertsByCpuModel: { room: roomInserts, denseFloor: floorInserts },
        };
    } finally {
        roomScreen.destroy();
        floorScreen.destroy();
        for (const store of created) store.dispose();
    }
}

/** Sections 1 to 9 with the store built one way; a failure names the way. */
async function storeChecks(device: GPUDevice, options: SplitRcProbeOptions) {
    const variant = options.skipRepeatedRequests === false ? 'with every pixel inserting' : 'by default (skipRepeatedRequests)';
    try {
        const room = await roomChecks(device, options);
        const fullPool = { ...(await fullPoolChecks(device, options)), upperCascades: await fullUpperCascadeChecks(device, options) };
        const defaultSize = await defaultSizeChecks(device, options);
        return { room, fullPool, defaultSize };
    } catch (error) {
        throw new Error(`the store ${variant}: ${error instanceof Error ? error.message : String(error)}`, { cause: error });
    }
}

await runGpuTest(async ({ device }) => {
    // The default skips a neighbour's repeated requests; the paper's every pixel inserts is checked beside it.
    const byDefault = await storeChecks(device, {});
    const everyPixelInserts = await storeChecks(device, { skipRepeatedRequests: false });
    const skipKeepsTables = await skipKeepsTablesChecks(device);
    return { ...byDefault, everyPixelInserts, skipKeepsTables };
});
