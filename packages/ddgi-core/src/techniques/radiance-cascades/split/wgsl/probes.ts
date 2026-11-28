/**
 * The sparse probes in WGSL (section 6 of the paper): what is stored, how a
 * cell's probe is found, and the passes that rebuild the tables every frame.
 *
 * Each cascade has a hash table from a cell's key to a slot in that
 * cascade's pool of probes. The tables are rebuilt every frame from what the
 * frame needs: visible pixels ask for first-cascade probes, and every probe
 * asks for the probe of the next cascade around it. Two frames' tables are
 * kept, so a key that was in last frame's table gets the same slot again and
 * the probe keeps its light. A key that is new takes a slot from the list of
 * slots that held no probe last frame.
 *
 * `probes.ts` owns the buffers and runs the passes.
 */

import { KEY_LEVEL_BITS } from '../cells.ts';
import type { SplitRcLayout } from '../layout.ts';
import { wgslUintArray } from './math.ts';

/** A table entry's slot, or a lookup's answer, when the key has no probe. */
export const NO_SLOT = 0xffffffff;

/**
 * Table entries an insert or a lookup walks before it gives up. A table has
 * four entries for each probe its cascade can hold, so walks are a few steps
 * while the cascade has room. When far more cells ask than it can hold, the
 * table fills and walks run to this limit.
 */
export const MAX_TABLE_STEPS = 64;

/** Threads a workgroup of the rebuild passes. */
export const PROBE_WORKGROUP_SIZE = 64;

/** Bytes of the frame constants (`SplitRcFrame`). */
export const FRAME_BYTES = 32;

/** Byte offsets of `SplitRcFrame`'s fields. `normalEncoding` sits in what was the struct's padding, so the size stays 32. */
export const FRAME_OFFSET = { camera: 0, frame: 12, jitter: 16, normalEncoding: 24 } as const;

/**
 * How the screen's normals are stored, as `SplitRcFrame.normalEncoding`
 * holds it (`SplitRcScreen.normalEncoding`): signed floats used as they are,
 * or 0..1 values that map to -1..1, as the platform's `FrameScreen` allows.
 */
export const NORMAL_ENCODING = { snormFloat: 0, unorm: 1 } as const;

/** What changes every frame, as WGSL: the probe storage binds it, and so does the platform's transport (`platform-transport.ts`). */
export const SPLIT_RC_FRAME_WGSL = /* wgsl */ `
struct SplitRcFrame {
    // World position of the camera: the centre of the levels of detail.
    camera: vec3f,
    // Counts up from 1. A probe record's frame numbers start at 0, so nothing is alive before the first frame.
    // 32 bits last 828 days at 60 frames a second; the count is not made to wrap.
    frame: u32,
    // This frame's shift of every ray's place in the R2 sequence (frameJitter() in sequence.ts).
    jitter: vec2f,
    // How the screen's normals are stored: SPLIT_RC_NORMALS_SNORM_FLOAT or SPLIT_RC_NORMALS_UNORM.
    normalEncoding: u32,
}

// Normals stored as signed floats, used as they are.
const SPLIT_RC_NORMALS_SNORM_FLOAT = ${NORMAL_ENCODING.snormFloat}u;
// Normals stored as 0..1 values: n * 0.5 + 0.5.
const SPLIT_RC_NORMALS_UNORM = ${NORMAL_ENCODING.unorm}u;
`;

/** Bytes of a probe's record (`SplitRcProbe`). */
export const PROBE_BYTES = 32;

/** Word (4-byte) offsets of `SplitRcProbe`'s fields, for code that reads the records back. `raysSeen` is a float. */
export const PROBE_WORD = { cell: 0, levelAndFrameRays: 3, born: 4, alive: 5, expiry: 6, raysSeen: 7 } as const;

/**
 * Bits of a probe's level of detail in the record's `levelAndFrameRays`
 * word: as many as a key has for it, five. The 27 bits above them count this
 * frame's rays: up to 134 million a probe a frame, which is 16 rays for every
 * pixel of a 4K screen. A count that passed that would start again from 0,
 * and the probe would weigh too little for a frame; the level is never
 * touched, because the carry leaves the word at its top.
 */
export const PROBE_LEVEL_BITS = KEY_LEVEL_BITS;

/**
 * What the rebuild counts, per cascade and per frame. Read back as
 * statistics, and `requested` and `free` also run the allocation.
 */
export const COUNTER = {
    /** Probes alive this frame. */
    probes: 0,
    /** Keys that were new this frame and asked for a slot. */
    requested: 1,
    /** Slots without a probe after this frame: the length of the free list. */
    free: 2,
    /** Keys that were new and got no slot, because the cascade's pool was full. */
    unassigned: 3,
    /** Inserts the table refused, because it had no room within `MAX_TABLE_STEPS`. */
    refused: 4,
} as const;

export const COUNTER_KINDS = Object.keys(COUNTER).length;

/** Counters of one frame. Two frames' are kept, like the tables. */
export function countersPerFrame(layout: SplitRcLayout): number {
    return COUNTER_KINDS * layout.cascades.length;
}

/** The bind groups of the rebuild passes. Group 0 is the probe storage in every Split RC pass. */
export const REBUILD_GROUP = { probes: 0, pass: 1, allocation: 2, screen: 3 } as const;

/**
 * Group of the bindings every pass that finds probes needs: the frame
 * constants, the tables and the probe records.
 */
export const PROBE_GROUP_BINDING = { frame: 0, tableKeys: 1, tableSlots: 2, probes: 3 } as const;

/** Group of the one constant a per-cascade pass reads: its cascade. */
export const PASS_GROUP_BINDING = { pass: 0 } as const;

/** Group of the bindings only the rebuild needs. */
export const ALLOCATION_GROUP_BINDING = { freeList: 0, counters: 1 } as const;

/** Group of the screen textures the pixels' probes come from. */
export const SCREEN_GROUP_BINDING = { worldPosition: 0, worldNormal: 1 } as const;

/** The layout as WGSL constants: where each cascade's share of every buffer starts, and how large it is. */
export function splitRcLayoutWgsl(layout: SplitRcLayout): string {
    const of = (pick: (cascade: SplitRcLayout['cascades'][number]) => number) => wgslUintArray(layout.cascades.map(pick));
    return /* wgsl */ `
// Per cascade: entries of its hash table (a power of two) and its first entry within one frame's tables.
const SPLIT_RC_TABLE_SIZE = ${of((cascade) => cascade.tableSize)};
const SPLIT_RC_TABLE_OFFSET = ${of((cascade) => cascade.tableOffset)};
// Table entries of all cascades, for one frame. The buffer holds two frames'.
const SPLIT_RC_TABLE_ENTRIES = ${layout.tableEntries}u;
// Per cascade: the most probes, and its first probe within the pool.
const SPLIT_RC_CAPACITY = ${of((cascade) => cascade.capacity)};
const SPLIT_RC_SLOT_OFFSET = ${of((cascade) => cascade.slotOffset)};
// Per cascade: the directions of a probe, and the first direction of its first probe among all directions.
// A probe's directions follow each other: slot × directions from the cascade's first.
const SPLIT_RC_BINS = ${of((cascade) => cascade.bins)};
const SPLIT_RC_BIN_OFFSET = ${of((cascade) => cascade.binOffset)};
// Per cascade: the values a probe stores after the merge, and the first value of its first probe.
const SPLIT_RC_MERGED_VALUES = ${of((cascade) => cascade.mergedValues)};
const SPLIT_RC_MERGED_OFFSET = ${of((cascade) => cascade.mergedOffset)};
`;
}

/**
 * The stored probes and how to find one. Needs the math (`math.ts`) and the
 * layout constants before it.
 *
 * @param group The bind group the pass puts these bindings in.
 */
export function splitRcProbeStorageWgsl(group: number): string {
    return /* wgsl */ `
${SPLIT_RC_FRAME_WGSL}
struct SplitRcProbe {
    // The probe's cell in its cascade.
    cell: vec3i,
    // The probe's level of detail in the low SPLIT_RC_PROBE_LEVEL_BITS bits, and above them the rays
    // deposited into the probe this frame: a whole number, so that every ray adds to it with one
    // atomic add and no retry (addRaySeen in wgsl/deposits.ts). The two share a word because the
    // record has none to spare, and a count of its own would be one more buffer.
    levelAndFrameRays: atomic<u32>,
    // The frame the probe took this slot.
    born: u32,
    // The last frame the probe was in its cascade's table. Equal to the current frame while it lives.
    alive: u32,
    // The last frame the probe stays without a pixel asking for it. Only first-cascade probes use it.
    expiry: atomic<u32>,
    // The rays deposited into the probe up to last frame, shrunk by the history's decay each frame
    // (Chandra's probe "quality"). This frame's rays are counted in levelAndFrameRays, and the
    // history folds them in here at the start of the next frame (ageHistory in wgsl/deposits.ts).
    // The merge and the shading weigh a probe by the two together: splitRcRaysSeen().
    raysSeen: f32,
}

const SPLIT_RC_PROBE_LEVEL_BITS = ${PROBE_LEVEL_BITS}u;
const SPLIT_RC_PROBE_LEVEL_MASK = ${(1 << PROBE_LEVEL_BITS) - 1}u;

const SPLIT_RC_NO_SLOT = ${NO_SLOT}u;
const SPLIT_RC_MAX_TABLE_STEPS = ${MAX_TABLE_STEPS}u;

@group(${group}) @binding(${PROBE_GROUP_BINDING.frame}) var<uniform> splitRcFrame: SplitRcFrame;
// The keys of both frames' tables: this frame's at one half, last frame's at the other, swapping every frame.
@group(${group}) @binding(${PROBE_GROUP_BINDING.tableKeys}) var<storage, read_write> splitRcTableKeys: array<atomic<u32>>;
// The slot of each table entry's probe within its cascade, or SPLIT_RC_NO_SLOT.
@group(${group}) @binding(${PROBE_GROUP_BINDING.tableSlots}) var<storage, read_write> splitRcTableSlots: array<u32>;
// The probe records of all cascades.
@group(${group}) @binding(${PROBE_GROUP_BINDING.probes}) var<storage, read_write> splitRcProbes: array<SplitRcProbe>;

// The first entry of a cascade's table, this frame's or last frame's.
fn splitRcTableBase(cascade: u32, lastFrame: bool) -> u32 {
    let half = (splitRcFrame.frame + u32(lastFrame)) & 1u;
    return half * SPLIT_RC_TABLE_ENTRIES + SPLIT_RC_TABLE_OFFSET[cascade];
}

// Puts a key into this frame's table of a cascade, unless it is there already. False when the table
// has no room for it within the step limit.
//
// Linear probing: the key goes to the first entry from its hash that is empty or already holds it.
// Nothing is removed within a frame, so every thread with the same key walks the same entries and
// stops at the same one, and a key is never in the table twice.
fn splitRcInsert(cascade: u32, key: u32) -> bool {
    let base = splitRcTableBase(cascade, false);
    let mask = SPLIT_RC_TABLE_SIZE[cascade] - 1u;
    var entry = splitRcHashKey(key) & mask;
    for (var step = 0u; step < SPLIT_RC_MAX_TABLE_STEPS; step++) {
        // WGSL's exchange is weak: it may fail although the entry was empty. Then it is tried
        // again, because moving on would let another thread put the same key here as well.
        loop {
            let exchange = atomicCompareExchangeWeak(&splitRcTableKeys[base + entry], SPLIT_RC_EMPTY_KEY, key);
            if (exchange.exchanged || exchange.old_value == key) {
                return true;
            }
            if (exchange.old_value != SPLIT_RC_EMPTY_KEY) {
                break;
            }
        }
        entry = (entry + 1u) & mask;
    }
    return false;
}

// The slot of a key's probe in a cascade, or SPLIT_RC_NO_SLOT. Valid for this frame's table once the
// frame's slots are assigned; last frame's table is always complete.
fn splitRcLookupIn(cascade: u32, key: u32, lastFrame: bool) -> u32 {
    let base = splitRcTableBase(cascade, lastFrame);
    let mask = SPLIT_RC_TABLE_SIZE[cascade] - 1u;
    var entry = splitRcHashKey(key) & mask;
    for (var step = 0u; step < SPLIT_RC_MAX_TABLE_STEPS; step++) {
        let stored = atomicLoad(&splitRcTableKeys[base + entry]);
        if (stored == key) {
            return splitRcTableSlots[base + entry];
        }
        if (stored == SPLIT_RC_EMPTY_KEY) {
            break;
        }
        entry = (entry + 1u) & mask;
    }
    return SPLIT_RC_NO_SLOT;
}

fn splitRcLookup(cascade: u32, key: u32) -> u32 {
    return splitRcLookupIn(cascade, key, false);
}

// Index of a cascade's slot in the probe records.
fn splitRcProbeIndex(cascade: u32, slot: u32) -> u32 {
    return SPLIT_RC_SLOT_OFFSET[cascade] + slot;
}

// Whether a slot of a cascade holds a probe this frame.
fn splitRcIsAlive(cascade: u32, slot: u32) -> bool {
    return splitRcProbes[splitRcProbeIndex(cascade, slot)].alive == splitRcFrame.frame;
}

// A probe's level of detail, by its index in the records. Today every caller hands the level to
// splitRcKeyOf(), which would drop the count's bits by itself; the mask is for the caller that
// uses the level as a number.
fn splitRcProbeLevel(index: u32) -> i32 {
    return i32(atomicLoad(&splitRcProbes[index].levelAndFrameRays) & SPLIT_RC_PROBE_LEVEL_MASK);
}

// The rays a probe has seen: those of the frames before, shrunk, and this frame's. See SplitRcProbe.
fn splitRcRaysSeen(cascade: u32, slot: u32) -> f32 {
    let index = splitRcProbeIndex(cascade, slot);
    let thisFrame = atomicLoad(&splitRcProbes[index].levelAndFrameRays) >> SPLIT_RC_PROBE_LEVEL_BITS;
    return splitRcProbes[index].raysSeen + f32(thisFrame);
}

// Keeps a first-cascade probe for \`frames\` frames, counting this one, even if no pixel asks for it
// again. A probe a pixel asks for needs no call: it lives that frame anyway. The second bounce's
// probes sit where rays hit, and no pixel may ever see them, so their rays keep them (10 frames in
// Chandra).
fn splitRcKeepProbe(slot: u32, frames: u32) {
    atomicMax(&splitRcProbes[splitRcProbeIndex(0u, slot)].expiry, splitRcFrame.frame + frames - 1u);
}
`;
}

/**
 * The one constant of a pass that runs once a cascade: which cascade.
 *
 * @param group The bind group the pass puts it in.
 */
export function splitRcPassWgsl(group: number): string {
    return /* wgsl */ `
struct SplitRcPass {
    // The cascade a per-cascade pass works on.
    cascade: u32,
}
@group(${group}) @binding(${PASS_GROUP_BINDING.pass}) var<uniform> splitRcPass: SplitRcPass;
`;
}

/**
 * The screen textures, and a pixel's surface read from them. Needs the
 * probe storage before it: the frame constants say how normals are stored.
 *
 * @param group The bind group the pass puts them in.
 */
export function splitRcScreenWgsl(group: number): string {
    return /* wgsl */ `
// World position of each pixel's surface, with w > 0 where there is a surface, and its world normal
// (stored as splitRcFrame.normalEncoding says).
@group(${group}) @binding(${SCREEN_GROUP_BINDING.worldPosition}) var splitRcWorldPosition: texture_2d<f32>;
@group(${group}) @binding(${SCREEN_GROUP_BINDING.worldNormal}) var splitRcWorldNormal: texture_2d<f32>;

// A stored normal as a world-space normal. Signed floats are used as they are, as before the
// encoding was a setting. Values of 0..1 map back to -1..1 and are made unit length again, since
// 8 bits a channel leave them a little off; the floor on the length keeps a background pixel's
// mid-grey (a zero vector) from becoming NaN.
fn splitRcDecodeNormal(stored: vec3f) -> vec3f {
    if (splitRcFrame.normalEncoding != SPLIT_RC_NORMALS_UNORM) {
        return stored;
    }
    let signed = stored * 2.0 - 1.0;
    return signed * inverseSqrt(max(dot(signed, signed), 1e-12));
}

struct SplitRcSurface {
    position: vec3f,
    normal: vec3f,
    // False on the background, and for a pixel off the screen.
    valid: bool,
}

fn splitRcPixelSurface(pixel: vec2u) -> SplitRcSurface {
    var surface: SplitRcSurface;
    surface.valid = false;
    if (any(pixel >= textureDimensions(splitRcWorldPosition))) {
        return surface;
    }
    let position = textureLoad(splitRcWorldPosition, pixel, 0);
    surface.position = position.xyz;
    surface.normal = splitRcDecodeNormal(textureLoad(splitRcWorldNormal, pixel, 0).xyz);
    surface.valid = position.w > 0.0;
    return surface;
}
`;
}

/**
 * The passes that rebuild the tables, in the order `probes.ts` runs them.
 * Needs the math, the layout constants and the probe storage (in group
 * `REBUILD_GROUP.probes`) before it.
 */
export function splitRcProbePassesWgsl(layout: SplitRcLayout): string {
    const cascades = layout.cascades.length;
    return /* wgsl */ `
${splitRcPassWgsl(REBUILD_GROUP.pass)}
${splitRcScreenWgsl(REBUILD_GROUP.screen)}
// Per cascade, the slots that held no probe last frame: the first counter(COUNTER_FREE) entries of its share.
@group(${REBUILD_GROUP.allocation}) @binding(${ALLOCATION_GROUP_BINDING.freeList}) var<storage, read_write> splitRcFreeList: array<u32>;
// Two frames of counters, swapping like the tables. See COUNTER in wgsl/probes.ts for what each counts.
@group(${REBUILD_GROUP.allocation}) @binding(${ALLOCATION_GROUP_BINDING.counters}) var<storage, read_write> splitRcCounters: array<atomic<u32>>;

const COUNTER_PROBES = ${COUNTER.probes}u;
const COUNTER_REQUESTED = ${COUNTER.requested}u;
const COUNTER_FREE = ${COUNTER.free}u;
const COUNTER_UNASSIGNED = ${COUNTER.unassigned}u;
const COUNTER_REFUSED = ${COUNTER.refused}u;
const COUNTERS_PER_FRAME = ${countersPerFrame(layout)}u;

// Index of a counter of a cascade, this frame's or last frame's.
fn counterIndex(kind: u32, cascade: u32, lastFrame: bool) -> u32 {
    let half = (splitRcFrame.frame + u32(lastFrame)) & 1u;
    return half * COUNTERS_PER_FRAME + kind * ${cascades}u + cascade;
}

// Asks for a probe: puts its key into this frame's table, and counts the insert if the table refuses it.
fn requestProbe(cascade: u32, key: u32) {
    if (!splitRcInsert(cascade, key)) {
        atomicAdd(&splitRcCounters[counterIndex(COUNTER_REFUSED, cascade, false)], 1u);
    }
}

// 1. Empties this frame's tables and zeroes its counters. Last frame's stay, at the other half.
@compute @workgroup_size(${PROBE_WORKGROUP_SIZE})
fn clearTables(@builtin(global_invocation_id) id: vec3u) {
    let half = splitRcFrame.frame & 1u;
    if (id.x < SPLIT_RC_TABLE_ENTRIES) {
        atomicStore(&splitRcTableKeys[half * SPLIT_RC_TABLE_ENTRIES + id.x], SPLIT_RC_EMPTY_KEY);
        splitRcTableSlots[half * SPLIT_RC_TABLE_ENTRIES + id.x] = SPLIT_RC_NO_SLOT;
    }
    if (id.x < COUNTERS_PER_FRAME) {
        atomicStore(&splitRcCounters[half * COUNTERS_PER_FRAME + id.x], 0u);
    }
}

// 2. First-cascade probes of last frame that were told to stay (splitRcKeepProbe) ask for themselves again.
@compute @workgroup_size(${PROBE_WORKGROUP_SIZE})
fn requestKeptProbes(@builtin(global_invocation_id) id: vec3u) {
    let slot = id.x;
    if (slot >= SPLIT_RC_CAPACITY[0]) {
        return;
    }
    let index = splitRcProbeIndex(0u, slot);
    let frame = splitRcFrame.frame;
    // Alive last frame, and told to stay at least until this one. A record never used has expiry 0.
    if (splitRcProbes[index].alive + 1u != frame || atomicLoad(&splitRcProbes[index].expiry) < frame) {
        return;
    }
    let cell = splitRcProbes[index].cell;
    let key = splitRcKeyOf(cell, splitRcProbeLevel(index));
    // A key holds a cell's coordinates modulo 512, which names one cell only near the camera. A
    // kept probe the camera has left that far behind is let go, or its key would name another cell.
    if (any(splitRcDecodeKey(key, splitRcFrame.camera, 0u).cell != cell)) {
        return;
    }
    requestProbe(0u, key);
}

// 3. Every pixel with a surface asks for the first-cascade probe of its cell, in each level of
// detail it uses (Algorithm 1, lines 2-4, and section 4.1).
@compute @workgroup_size(8, 8)
fn requestPixelProbes(@builtin(global_invocation_id) id: vec3u) {
    let surface = splitRcPixelSurface(id.xy);
    if (!surface.valid) {
        return;
    }
    let levels = splitRcLevelsOf(surface.position, splitRcFrame.camera, 0.0);
    for (var i = 0u; i < 2u; i++) {
        if (levels.weight[i] > 0.0) {
            let level = levels.level[i];
            requestProbe(0u, splitRcKeyOf(splitRcSurfaceCell(surface.position, surface.normal, level, 0u), level));
        }
    }
}

// 4, for cascades above the first: every probe of the cascade below asks for the probe of the cell
// around it (Algorithm 1, line 6). Runs after the cascade below has its slots.
@compute @workgroup_size(${PROBE_WORKGROUP_SIZE})
fn requestParentProbes(@builtin(global_invocation_id) id: vec3u) {
    let cascade = splitRcPass.cascade;
    if (cascade == 0u) {
        return;
    }
    let finer = cascade - 1u;
    let slot = id.x;
    if (slot >= SPLIT_RC_CAPACITY[finer] || !splitRcIsAlive(finer, slot)) {
        return;
    }
    let index = splitRcProbeIndex(finer, slot);
    requestProbe(cascade, splitRcKeyOf(splitRcParentCell(splitRcProbes[index].cell), splitRcProbeLevel(index)));
}

// 5. Gives every key of a cascade's table that has no slot yet its slot: the slot it had last
// frame, or a free one. One thread per table entry, and no two entries hold the same key, so no two
// threads write one probe. The first cascade runs it twice: once for the keys the screen asked for,
// and again after a caller's passes have asked for more. A pool with too few free slots then runs
// out for the caller's probes, not for the ones a pixel is looking at.
@compute @workgroup_size(${PROBE_WORKGROUP_SIZE})
fn assignSlots(@builtin(global_invocation_id) id: vec3u) {
    let cascade = splitRcPass.cascade;
    if (id.x >= SPLIT_RC_TABLE_SIZE[cascade]) {
        return;
    }
    let entry = splitRcTableBase(cascade, false) + id.x;
    let key = atomicLoad(&splitRcTableKeys[entry]);
    // Without a key there is nothing to do, and a slot here means an earlier run gave the key its own.
    if (key == SPLIT_RC_EMPTY_KEY || splitRcTableSlots[entry] != SPLIT_RC_NO_SLOT) {
        return;
    }

    let decoded = splitRcDecodeKey(key, splitRcFrame.camera, cascade);
    var slot = splitRcLookupIn(cascade, key, true);
    // A key holds a cell's coordinates modulo 512, so after the camera has jumped, last frame's
    // table can hold this key for a cell 512 cells away. That is another probe with another
    // place's light: this cell starts fresh, and the old slot is freed like any unused one.
    if (slot != SPLIT_RC_NO_SLOT && any(splitRcProbes[splitRcProbeIndex(cascade, slot)].cell != decoded.cell)) {
        slot = SPLIT_RC_NO_SLOT;
    }
    let isNew = slot == SPLIT_RC_NO_SLOT;
    if (isNew) {
        // The free list was written at the end of last frame. Each new key takes the next entry.
        let request = atomicAdd(&splitRcCounters[counterIndex(COUNTER_REQUESTED, cascade, false)], 1u);
        if (request >= atomicLoad(&splitRcCounters[counterIndex(COUNTER_FREE, cascade, true)])) {
            atomicAdd(&splitRcCounters[counterIndex(COUNTER_UNASSIGNED, cascade, false)], 1u);
            return;
        }
        slot = splitRcFreeList[SPLIT_RC_SLOT_OFFSET[cascade] + request];
    }

    let index = splitRcProbeIndex(cascade, slot);
    splitRcProbes[index].cell = decoded.cell;
    // A probe that lives on keeps its count of last frame's rays, beside its level, until the
    // history folds it into its rays seen. A new probe has seen none, whatever the slot held.
    let lastFrameRays = select(atomicLoad(&splitRcProbes[index].levelAndFrameRays) & ~SPLIT_RC_PROBE_LEVEL_MASK, 0u, isNew);
    atomicStore(&splitRcProbes[index].levelAndFrameRays, lastFrameRays | u32(decoded.level));
    splitRcProbes[index].alive = splitRcFrame.frame;
    if (isNew) {
        splitRcProbes[index].born = splitRcFrame.frame;
        atomicStore(&splitRcProbes[index].expiry, 0u);
        splitRcProbes[index].raysSeen = 0.0;
    }
    splitRcTableSlots[entry] = slot;
    atomicAdd(&splitRcCounters[counterIndex(COUNTER_PROBES, cascade, false)], 1u);
}

// 6. Lists a cascade's slots without a probe this frame: next frame's free list.
@compute @workgroup_size(${PROBE_WORKGROUP_SIZE})
fn listFreeSlots(@builtin(global_invocation_id) id: vec3u) {
    let cascade = splitRcPass.cascade;
    let slot = id.x;
    if (slot >= SPLIT_RC_CAPACITY[cascade] || splitRcIsAlive(cascade, slot)) {
        return;
    }
    let position = atomicAdd(&splitRcCounters[counterIndex(COUNTER_FREE, cascade, false)], 1u);
    splitRcFreeList[SPLIT_RC_SLOT_OFFSET[cascade] + position] = slot;
}
`;
}
