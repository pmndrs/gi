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

import { KEY_LEVEL_BITS, LEVEL_BIAS_FALL, LEVEL_BIAS_FULL, LEVEL_BIAS_LEAST_RISE, LEVEL_BIAS_ROOMY, LEVEL_BIAS_TARGET } from '../cells.ts';
import type { SplitRcLayout } from '../layout.ts';
import { wgslFloat, wgslUintArray } from './math.ts';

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

/**
 * The most boxes of scene changes one frame's constants hold
 * (`SplitRcFrame.changeBoxes`). A frame with more is merged down to this
 * many on the CPU (`fitChangeBoxes()` in `probes.ts`).
 */
export const SPLIT_RC_MAX_CHANGE_BOXES = 8;

/**
 * Bytes of a box of `SplitRcFrame.changeBoxes` (`SplitRcChangeBox`): two
 * vec3f, each aligned to 16 bytes in WGSL, so 32 bytes, a multiple of 16 as
 * an array in a uniform needs.
 */
export const CHANGE_BOX_BYTES = 32;

/** Byte offsets of a `SplitRcChangeBox`'s corners within the box. */
export const CHANGE_BOX_OFFSET = { min: 0, max: 16 } as const;

/**
 * Byte offsets of `SplitRcFrame`'s fields, by WGSL's uniform layout rules.
 * `normalEncoding` and `changeCount` sit in what was the 32-byte struct's
 * padding. `changeEverywhere` starts the next 16 bytes, and the boxes, an
 * array of 16-byte-aligned structs, start at the 16 after it.
 */
export const FRAME_OFFSET = { camera: 0, frame: 12, jitter: 16, normalEncoding: 24, changeCount: 28, changeEverywhere: 32, motionKeptRays: 36, changeBoxes: 48 } as const;

/**
 * Bytes of the frame constants (`SplitRcFrame`): 304. The buffer's size and
 * every layout's `minBindingSize` for it follow from this.
 */
export const FRAME_BYTES = FRAME_OFFSET.changeBoxes + SPLIT_RC_MAX_CHANGE_BOXES * CHANGE_BOX_BYTES;

/**
 * How the screen's normals are stored, as `SplitRcFrame.normalEncoding`
 * holds it (`SplitRcScreen.normalEncoding`): signed floats used as they are,
 * or 0..1 values that map to -1..1, as the platform's `FrameScreen` allows.
 */
export const NORMAL_ENCODING = { snormFloat: 0, unorm: 1 } as const;

/** What changes every frame, as WGSL: the probe storage binds it, and so does the platform's transport (`platform-transport.ts`). */
export const SPLIT_RC_FRAME_WGSL = /* wgsl */ `
// The most boxes of scene changes a frame holds (SPLIT_RC_MAX_CHANGE_BOXES in wgsl/probes.ts).
const SPLIT_RC_MAX_CHANGE_BOXES = ${SPLIT_RC_MAX_CHANGE_BOXES}u;

// A box where the scene changed, in world space.
struct SplitRcChangeBox {
    min: vec3f,
    max: vec3f,
}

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
    // The frame's scene changes, for the history's response to them (changeKeptRays in history.ts):
    // how many of changeBoxes hold a box, and 1 for a change with no bounds (the sun, the sky), which
    // every direction counts as crossing. Both 0 in a frame without changes, and always with the
    // response off.
    changeCount: u32,
    changeEverywhere: u32,
    motionKeptRays: f32, // negative for ordinary change events
    changeBoxes: array<SplitRcChangeBox, SPLIT_RC_MAX_CHANGE_BOXES>,
}

// Normals stored as signed floats, used as they are.
const SPLIT_RC_NORMALS_SNORM_FLOAT = ${NORMAL_ENCODING.snormFloat}u;
// Normals stored as 0..1 values: n * 0.5 + 0.5.
const SPLIT_RC_NORMALS_UNORM = ${NORMAL_ENCODING.unorm}u;
`;

/** Bytes of a probe's record in the storage's records range. */
export const PROBE_BYTES = 32;

/** Words (4 bytes) of a probe's record. */
export const PROBE_WORDS = PROBE_BYTES / 4;

/**
 * Word offsets of a probe record's fields within the record. The shaders
 * reach them through accessor functions (`splitRcProbeCell` and the rest in
 * `splitRcProbeStorageWgsl`); code that reads the records back uses these.
 *
 * - `cell`: three words, the probe's cell in its cascade as signed integers.
 * - `levelAndFrameRays`: the level of detail in the low `PROBE_LEVEL_BITS`
 *   bits, and above them the rays deposited into the probe this frame.
 * - `born`: the frame the probe took its slot.
 * - `alive`: the last frame the probe was in its cascade's table.
 * - `expiry`: the last frame a first-cascade probe stays without a pixel asking for it.
 * - `raysSeen`: a float, the rays of the frames before, shrunk by the decay.
 *
 * The offsets are those of the struct the records were before they became
 * words (a vec3i and five words, 32 bytes), so a record reads back as it did.
 */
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

/** A range of the probe storage, in 32-bit words. */
export interface SplitRcStorageRange {
    /** Its first word within the storage. */
    start: number;
    words: number;
}

/**
 * Where everything of the probe storage sits. The storage is one buffer of
 * 32-bit words, bound in every pass that finds probes as
 * `splitRcStorage: array<atomic<u32>>`, so that a pass spends one storage
 * binding on it and not five. Its ranges, in this order:
 *
 * | range        | words                          | what it holds |
 * |--------------|--------------------------------|---------------|
 * | `tableKeys`  | 2 × `tableEntries`             | the keys of both frames' hash tables, this frame's at one half and last frame's at the other |
 * | `tableSlots` | 2 × `tableEntries`             | the slot of each table entry's probe within its cascade, or `NO_SLOT` |
 * | `probes`     | `slots` × `PROBE_WORDS`        | the probe records of all cascades, fields at `PROBE_WORD` |
 * | `freeList`   | `slots`                        | per cascade, the slots that held no probe last frame |
 * | `counters`   | 2 × `countersPerFrame(layout)` | two frames of `COUNTER`s, swapping like the tables |
 * | `levelBias`  | 1                              | the level-of-detail bias in octaves, an f32's bits (`adaptiveLevels`); 0 with it off |
 * | `surfaceLightCounts` | `SURFACE_LIGHT_COUNT_WORDS`, or none | this frame's `SURFACE_LIGHT_COUNT`s; only in a store made for the bounce source `'world-cache'` |
 *
 * Every word is an atomic because the keys, the counters and some record
 * fields are added to by many threads at once. The rest are read and
 * written with atomicLoad and atomicStore, in the passes and at the places
 * that read and wrote them plainly when they were buffers of their own.
 */
export interface SplitRcProbeStorageLayout {
    tableKeys: SplitRcStorageRange;
    tableSlots: SplitRcStorageRange;
    probes: SplitRcStorageRange;
    freeList: SplitRcStorageRange;
    counters: SplitRcStorageRange;
    /** One word: this frame's level-of-detail bias (`nextLevelBias()` in `cells.ts`). */
    levelBias: SplitRcStorageRange;
    /** Null in a store made without them, so the default storage is word for word what it was. */
    surfaceLightCounts: SplitRcStorageRange | null;
    /** Words of the whole storage. */
    words: number;
}

/**
 * What the world cache's pass counts (`addSurfaceLight` in `wgsl/bounce.ts`),
 * in words from the start of the storage's `surfaceLightCounts`: the rays'
 * hits the source knew (weight above 0) and those it did not (weight 0). A
 * ray that left the scene is neither. Only this frame's are kept: the pass
 * zeroes them before it counts, and nothing in the solver reads them.
 */
export const SURFACE_LIGHT_COUNT = { answered: 0, missed: 1 } as const;

/** Words the surface light's counts take. */
export const SURFACE_LIGHT_COUNT_WORDS = Object.keys(SURFACE_LIGHT_COUNT).length;

/** Ranges the probe storage holds beyond the ones every store has. */
export interface SplitRcProbeStorageOptions {
    /** The counts of the world cache's pass (`SURFACE_LIGHT_COUNT`). Off by default. */
    surfaceLightCounts?: boolean;
}

/** The ranges of the probe storage for a layout, one after another in the order of {@link SplitRcProbeStorageLayout}. */
export function probeStorageLayout(layout: SplitRcLayout, options: SplitRcProbeStorageOptions = {}): SplitRcProbeStorageLayout {
    let next = 0;
    const range = (words: number): SplitRcStorageRange => {
        const start = next;
        next += words;
        return { start, words };
    };
    const tableKeys = range(layout.tableEntries * 2);
    const tableSlots = range(layout.tableEntries * 2);
    const probes = range(layout.slots * PROBE_WORDS);
    const freeList = range(layout.slots);
    const counters = range(countersPerFrame(layout) * 2);
    const levelBias = range(1);
    // Last, so every other range starts where it does without them, and so do the shaders' constants.
    const surfaceLightCounts = options.surfaceLightCounts ? range(SURFACE_LIGHT_COUNT_WORDS) : null;
    return { tableKeys, tableSlots, probes, freeList, counters, levelBias, surfaceLightCounts, words: next };
}

/** The bind groups of the rebuild passes. Group 0 is the probe storage in every Split RC pass. */
export const REBUILD_GROUP = { probes: 0, pass: 1, screen: 2 } as const;

/**
 * Group of the bindings every pass that finds probes needs: the frame
 * constants, and the probe storage (`probeStorageLayout`).
 */
export const PROBE_GROUP_BINDING = { frame: 0, storage: 1 } as const;

/** Group of the one constant a per-cascade pass reads: its cascade. */
export const PASS_GROUP_BINDING = { pass: 0 } as const;

/** Group of the screen textures the pixels' probes come from. */
export const SCREEN_GROUP_BINDING = { worldPosition: 0, worldNormal: 1 } as const;

/**
 * The layout as WGSL constants: where each range of the probe storage
 * starts, and where each cascade's share of every buffer starts, and how
 * large it is.
 */
export function splitRcLayoutWgsl(layout: SplitRcLayout): string {
    const of = (pick: (cascade: SplitRcLayout['cascades'][number]) => number) => wgslUintArray(layout.cascades.map(pick));
    const storage = probeStorageLayout(layout);
    return /* wgsl */ `
// The first word of each range of the probe storage, splitRcStorage (probeStorageLayout() in wgsl/probes.ts).
// Both frames' table keys; both frames' table slots; the probe records; the free lists; both frames' counters.
const SPLIT_RC_TABLE_KEYS_START = ${storage.tableKeys.start}u;
const SPLIT_RC_TABLE_SLOTS_START = ${storage.tableSlots.start}u;
const SPLIT_RC_PROBES_START = ${storage.probes.start}u;
const SPLIT_RC_FREE_LIST_START = ${storage.freeList.start}u;
const SPLIT_RC_COUNTERS_START = ${storage.counters.start}u;
// The one word of the level-of-detail bias: an f32's bits.
const SPLIT_RC_LEVEL_BIAS_WORD = ${storage.levelBias.start}u;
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
 * How a pass uses the probe storage. `'atomic'`: it may write, so every word
 * is an atomic. `'read'`: it only reads, while no other thread writes, so the
 * words are plain `u32` and the functions that write are left out.
 *
 * The difference is speed on D3D12: HLSL has no atomic load, so Dawn writes
 * WGSL's `atomicLoad` as an atomic OR with 0, a read-modify-write. Threads that
 * look up the same probes then queue on the same words; on an RTX 3060 that made
 * the shading pass twice as slow and the merge four times (pmndrs/gi#263).
 * Metal reads atomics as plain loads.
 */
export type SplitRcStorageAccess = 'atomic' | 'read';

/**
 * The stored probes and how to find one. Needs the math (`math.ts`) and the
 * layout constants before it.
 *
 * @param group The bind group the pass puts these bindings in.
 * @param access How the pass uses the storage: see {@link SplitRcStorageAccess}.
 */
export function splitRcProbeStorageWgsl(group: number, access: SplitRcStorageAccess = 'atomic'): string {
    // A word of the storage, as the access reads it.
    const read = (word: string) => (access === 'atomic' ? `atomicLoad(&splitRcStorage[${word}])` : `splitRcStorage[${word}]`);
    // WGSL that writes the storage: left out where the storage is read only.
    const writes = (wgsl: string) => (access === 'atomic' ? wgsl : '');
    return /* wgsl */ `
${SPLIT_RC_FRAME_WGSL}
// A probe's record: SPLIT_RC_PROBE_WORDS words of the storage's records range, read and written
// through the accessor functions below. The fields' words within the record:
const SPLIT_RC_PROBE_WORDS = ${PROBE_WORDS}u;
// The probe's cell in its cascade: three words, each an i32's bits.
const SPLIT_RC_PROBE_CELL = ${PROBE_WORD.cell}u;
// The probe's level of detail in the low SPLIT_RC_PROBE_LEVEL_BITS bits, and above them the rays
// deposited into the probe this frame: a whole number, so that every ray adds to it with one
// atomic add and no retry (addRaySeen in wgsl/deposits.ts). The two share a word because the
// record has none to spare.
const SPLIT_RC_PROBE_LEVEL_AND_FRAME_RAYS = ${PROBE_WORD.levelAndFrameRays}u;
// The frame the probe took this slot.
const SPLIT_RC_PROBE_BORN = ${PROBE_WORD.born}u;
// The last frame the probe was in its cascade's table. Equal to the current frame while it lives.
const SPLIT_RC_PROBE_ALIVE = ${PROBE_WORD.alive}u;
// The last frame the probe stays without a pixel asking for it. Only first-cascade probes use it.
const SPLIT_RC_PROBE_EXPIRY = ${PROBE_WORD.expiry}u;
// The rays deposited into the probe up to last frame, an f32's bits, shrunk by the history's decay
// each frame (Chandra's probe "quality"). This frame's rays are counted in the level's word, and the
// history folds them in here at the start of the next frame (ageHistory in wgsl/deposits.ts). The
// merge and the shading weigh a probe by the two together: splitRcRaysSeen().
const SPLIT_RC_PROBE_RAYS_SEEN = ${PROBE_WORD.raysSeen}u;

const SPLIT_RC_PROBE_LEVEL_BITS = ${PROBE_LEVEL_BITS}u;
const SPLIT_RC_PROBE_LEVEL_MASK = ${(1 << PROBE_LEVEL_BITS) - 1}u;

const SPLIT_RC_NO_SLOT = ${NO_SLOT}u;
const SPLIT_RC_MAX_TABLE_STEPS = ${MAX_TABLE_STEPS}u;

@group(${group}) @binding(${PROBE_GROUP_BINDING.frame}) var<uniform> splitRcFrame: SplitRcFrame;
// The probe storage: the tables' keys and slots, the probe records, the free lists and the counters,
// each a range of words starting at its SPLIT_RC_*_START (probeStorageLayout() in wgsl/probes.ts).
// One buffer, so that a pass spends one storage binding on all of it. ${access === 'atomic' ? `Every word is an atomic since
// some are added to by many threads at once. A word no other thread writes meanwhile is read and
// written with atomicLoad and atomicStore: WGSL's atomics are relaxed, so they promise no ordering a
// plain load and store did not.
@group(${group}) @binding(${PROBE_GROUP_BINDING.storage}) var<storage, read_write> splitRcStorage: array<atomic<u32>>;` : `This pass only reads it,
// and no other thread writes it meanwhile, so its words are plain: an atomic load is a read-modify-write
// on D3D12 (pmndrs/gi#263).
@group(${group}) @binding(${PROBE_GROUP_BINDING.storage}) var<storage, read_write> splitRcStorage: array<u32>;`}

// Octaves every level of detail is coarser this frame: what a pass hands the level functions of the
// math. The rebuild's first pass sets it (adaptLevelBias); every later pass of the frame reads the
// same value. A constant 0 with adaptiveLevels off, so those shaders read nothing.
fn splitRcLevelBias() -> f32 {
    if (!SPLIT_RC_ADAPTIVE_LEVELS) {
        return 0.0;
    }
    return bitcast<f32>(${read('SPLIT_RC_LEVEL_BIAS_WORD')});
}

// Whether the frame brings scene changes (SplitRcFrame.changeCount and changeEverywhere). The same
// for every thread of a pass.
fn splitRcFrameHasChanges() -> bool {
    return splitRcFrame.changeCount > 0u || splitRcFrame.changeEverywhere != 0u;
}

// The first entry of a cascade's table, this frame's or last frame's.
fn splitRcTableBase(cascade: u32, lastFrame: bool) -> u32 {
    let half = (splitRcFrame.frame + u32(lastFrame)) & 1u;
    return half * SPLIT_RC_TABLE_ENTRIES + SPLIT_RC_TABLE_OFFSET[cascade];
}

${writes(`// Puts a key into this frame's table of a cascade, unless it is there already. False when the table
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
            let exchange = atomicCompareExchangeWeak(&splitRcStorage[SPLIT_RC_TABLE_KEYS_START + base + entry], SPLIT_RC_EMPTY_KEY, key);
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
`)}
// The slot of a key's probe in a cascade, or SPLIT_RC_NO_SLOT. Valid for this frame's table once the
// frame's slots are assigned; last frame's table is always complete.
fn splitRcLookupIn(cascade: u32, key: u32, lastFrame: bool) -> u32 {
    let base = splitRcTableBase(cascade, lastFrame);
    let mask = SPLIT_RC_TABLE_SIZE[cascade] - 1u;
    var entry = splitRcHashKey(key) & mask;
    for (var step = 0u; step < SPLIT_RC_MAX_TABLE_STEPS; step++) {
        let stored = ${read('SPLIT_RC_TABLE_KEYS_START + base + entry')};
        if (stored == key) {
            return ${read('SPLIT_RC_TABLE_SLOTS_START + base + entry')};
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

// The storage word of a field of a probe's record (SPLIT_RC_PROBE_CELL and the rest), by the
// probe's index in the records.
fn splitRcProbeWord(index: u32, field: u32) -> u32 {
    return SPLIT_RC_PROBES_START + index * SPLIT_RC_PROBE_WORDS + field;
}

// A probe's cell in its cascade.
fn splitRcProbeCell(index: u32) -> vec3i {
    let first = splitRcProbeWord(index, SPLIT_RC_PROBE_CELL);
    return vec3i(
        bitcast<i32>(${read('first')}),
        bitcast<i32>(${read('first + 1u')}),
        bitcast<i32>(${read('first + 2u')}),
    );
}

${writes(`fn splitRcSetProbeCell(index: u32, cell: vec3i) {
    let first = splitRcProbeWord(index, SPLIT_RC_PROBE_CELL);
    atomicStore(&splitRcStorage[first], bitcast<u32>(cell.x));
    atomicStore(&splitRcStorage[first + 1u], bitcast<u32>(cell.y));
    atomicStore(&splitRcStorage[first + 2u], bitcast<u32>(cell.z));
}
`)}
// The frame a probe took its slot.
fn splitRcProbeBorn(index: u32) -> u32 {
    return ${read('splitRcProbeWord(index, SPLIT_RC_PROBE_BORN)')};
}

${writes(`fn splitRcSetProbeBorn(index: u32, frame: u32) {
    atomicStore(&splitRcStorage[splitRcProbeWord(index, SPLIT_RC_PROBE_BORN)], frame);
}
`)}
// The last frame a probe was in its cascade's table.
fn splitRcProbeAlive(index: u32) -> u32 {
    return ${read('splitRcProbeWord(index, SPLIT_RC_PROBE_ALIVE)')};
}

${writes(`fn splitRcSetProbeAlive(index: u32, frame: u32) {
    atomicStore(&splitRcStorage[splitRcProbeWord(index, SPLIT_RC_PROBE_ALIVE)], frame);
}
`)}
// The last frame a first-cascade probe stays without a pixel asking for it.
fn splitRcProbeExpiry(index: u32) -> u32 {
    return ${read('splitRcProbeWord(index, SPLIT_RC_PROBE_EXPIRY)')};
}

${writes(`fn splitRcSetProbeExpiry(index: u32, frame: u32) {
    atomicStore(&splitRcStorage[splitRcProbeWord(index, SPLIT_RC_PROBE_EXPIRY)], frame);
}
`)}
${writes(`// Sets the rays a probe saw in the frames before this one (SPLIT_RC_PROBE_RAYS_SEEN).
fn splitRcSetRaysSeen(index: u32, raysSeen: f32) {
    atomicStore(&splitRcStorage[splitRcProbeWord(index, SPLIT_RC_PROBE_RAYS_SEEN)], bitcast<u32>(raysSeen));
}
`)}
// Whether a slot of a cascade holds a probe this frame.
fn splitRcIsAlive(cascade: u32, slot: u32) -> bool {
    return splitRcProbeAlive(splitRcProbeIndex(cascade, slot)) == splitRcFrame.frame;
}

// A probe's level of detail, by its index in the records. Today every caller hands the level to
// splitRcKeyOf(), which would drop the count's bits by itself; the mask is for the caller that
// uses the level as a number.
fn splitRcProbeLevel(index: u32) -> i32 {
    return i32(${read('splitRcProbeWord(index, SPLIT_RC_PROBE_LEVEL_AND_FRAME_RAYS)')} & SPLIT_RC_PROBE_LEVEL_MASK);
}

// The rays a probe has seen: those of the frames before, shrunk, and this frame's. See
// SPLIT_RC_PROBE_RAYS_SEEN.
fn splitRcRaysSeen(cascade: u32, slot: u32) -> f32 {
    let index = splitRcProbeIndex(cascade, slot);
    let thisFrame = ${read('splitRcProbeWord(index, SPLIT_RC_PROBE_LEVEL_AND_FRAME_RAYS)')} >> SPLIT_RC_PROBE_LEVEL_BITS;
    return bitcast<f32>(${read('splitRcProbeWord(index, SPLIT_RC_PROBE_RAYS_SEEN)')}) + f32(thisFrame);
}

${writes(`// Keeps a first-cascade probe for \`frames\` frames, counting this one, even if no pixel asks for it
// again. A probe a pixel asks for needs no call: it lives that frame anyway. The second bounce's
// probes sit where rays hit, and no pixel may ever see them, so their rays keep them (10 frames in
// Chandra).
fn splitRcKeepProbe(slot: u32, frames: u32) {
    atomicMax(&splitRcStorage[splitRcProbeWord(splitRcProbeIndex(0u, slot), SPLIT_RC_PROBE_EXPIRY)], splitRcFrame.frame + frames - 1u);
}`)}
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

/** Choices compiled into the rebuild passes (`SplitRcProbeOptions` in `probes.ts`). */
export interface SplitRcProbePassOptions {
    /** Whether a pixel skips the requests its left neighbour makes too (`requestPixelProbes`). */
    skipRepeatedRequests: boolean;
}

/**
 * The passes that rebuild the tables, in the order `probes.ts` runs them.
 * Needs the math, the layout constants and the probe storage (in group
 * `REBUILD_GROUP.probes`) before it.
 */
export function splitRcProbePassesWgsl(layout: SplitRcLayout, options: SplitRcProbePassOptions): string {
    const cascades = layout.cascades.length;
    return /* wgsl */ `
${splitRcPassWgsl(REBUILD_GROUP.pass)}
${splitRcScreenWgsl(REBUILD_GROUP.screen)}
// Whether a pixel leaves out the probe requests its left neighbour makes too (requestPixelProbes).
// A constant, so the variant that is off compiles without the neighbour's read.
const SKIP_REPEATED_REQUESTS = ${options.skipRepeatedRequests};

// The free lists and the counters are ranges of the probe storage. The free list: per cascade, the
// slots that held no probe last frame, the first counter(COUNTER_FREE) entries of its share, from
// SPLIT_RC_FREE_LIST_START. The counters: two frames of them from SPLIT_RC_COUNTERS_START, swapping
// like the tables. See COUNTER in wgsl/probes.ts for what each counts.

const COUNTER_PROBES = ${COUNTER.probes}u;
const COUNTER_REQUESTED = ${COUNTER.requested}u;
const COUNTER_FREE = ${COUNTER.free}u;
const COUNTER_UNASSIGNED = ${COUNTER.unassigned}u;
const COUNTER_REFUSED = ${COUNTER.refused}u;
const COUNTERS_PER_FRAME = ${countersPerFrame(layout)}u;

// Index of a counter of a cascade, this frame's or last frame's, within the counters' range.
fn counterIndex(kind: u32, cascade: u32, lastFrame: bool) -> u32 {
    let half = (splitRcFrame.frame + u32(lastFrame)) & 1u;
    return half * COUNTERS_PER_FRAME + kind * ${cascades}u + cascade;
}

// Asks for a probe: puts its key into this frame's table, and counts the insert if the table refuses it.
fn requestProbe(cascade: u32, key: u32) {
    if (!splitRcInsert(cascade, key)) {
        atomicAdd(&splitRcStorage[SPLIT_RC_COUNTERS_START + counterIndex(COUNTER_REFUSED, cascade, false)], 1u);
    }
}

// Moves the level-of-detail bias by how full the pools were last frame (nextLevelBias() in cells.ts,
// which explains the numbers). A cascade wanted the probes it had and the ones it had no slot for.
// One thread runs it, before any pass of the frame reads the bias.
fn adaptLevelBias() {
    var fullness = 0.0;
    for (var cascade = 0u; cascade < ${cascades}u; cascade++) {
        let had = atomicLoad(&splitRcStorage[SPLIT_RC_COUNTERS_START + counterIndex(COUNTER_PROBES, cascade, true)]);
        let missed = atomicLoad(&splitRcStorage[SPLIT_RC_COUNTERS_START + counterIndex(COUNTER_UNASSIGNED, cascade, true)]);
        fullness = max(fullness, f32(had + missed) / f32(SPLIT_RC_CAPACITY[cascade]));
    }
    var bias = bitcast<f32>(atomicLoad(&splitRcStorage[SPLIT_RC_LEVEL_BIAS_WORD]));
    if (fullness > ${wgslFloat(LEVEL_BIAS_FULL)}) {
        let rise = max(log2(fullness / ${wgslFloat(LEVEL_BIAS_TARGET)}) / 4.0, ${wgslFloat(LEVEL_BIAS_LEAST_RISE)});
        bias = min(bias + rise, f32(SPLIT_RC_LEVELS - 1));
    } else if (fullness < ${wgslFloat(LEVEL_BIAS_ROOMY)}) {
        bias = max(bias - ${wgslFloat(LEVEL_BIAS_FALL)}, 0.0);
    }
    atomicStore(&splitRcStorage[SPLIT_RC_LEVEL_BIAS_WORD], bitcast<u32>(bias));
}

// 1. Empties this frame's tables and zeroes its counters. Last frame's stay, at the other half.
// Its first thread also sets the frame's level-of-detail bias, from last frame's counters.
@compute @workgroup_size(${PROBE_WORKGROUP_SIZE})
fn clearTables(@builtin(global_invocation_id) id: vec3u) {
    if (SPLIT_RC_ADAPTIVE_LEVELS && id.x == 0u) {
        adaptLevelBias();
    }
    let half = splitRcFrame.frame & 1u;
    if (id.x < SPLIT_RC_TABLE_ENTRIES) {
        atomicStore(&splitRcStorage[SPLIT_RC_TABLE_KEYS_START + half * SPLIT_RC_TABLE_ENTRIES + id.x], SPLIT_RC_EMPTY_KEY);
        atomicStore(&splitRcStorage[SPLIT_RC_TABLE_SLOTS_START + half * SPLIT_RC_TABLE_ENTRIES + id.x], SPLIT_RC_NO_SLOT);
    }
    if (id.x < COUNTERS_PER_FRAME) {
        atomicStore(&splitRcStorage[SPLIT_RC_COUNTERS_START + half * COUNTERS_PER_FRAME + id.x], 0u);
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
    if (splitRcProbeAlive(index) + 1u != frame || splitRcProbeExpiry(index) < frame) {
        return;
    }
    let cell = splitRcProbeCell(index);
    let key = splitRcKeyOf(cell, splitRcProbeLevel(index));
    // A key holds a cell's coordinates modulo 512, which names one cell only near the camera. A
    // kept probe the camera has left that far behind is let go, or its key would name another cell.
    if (any(splitRcDecodeKey(key, splitRcFrame.camera, 0u).cell != cell)) {
        return;
    }
    requestProbe(0u, key);
}

// The keys of the first-cascade probes a pixel asks for: the probe of its surface's cell in each of
// the one or two levels of detail it uses (Algorithm 1, lines 2-4, and section 4.1), at the index of
// that level in splitRcLevelsOf. SPLIT_RC_EMPTY_KEY, which no cell's key equals, for a level it does
// not use, and both for a pixel without a surface or off the screen. pixelRequests() in
// requests.ts is the same on the CPU.
//
// requestPixelProbes reads it for its own pixel and for the pixel to its left. Both are this one
// function, so a thread's view of its neighbour's requests is what the neighbour's own thread
// requests.
fn pixelRequests(pixel: vec2u) -> vec2u {
    var keys = vec2u(SPLIT_RC_EMPTY_KEY);
    let surface = splitRcPixelSurface(pixel);
    if (!surface.valid) {
        return keys;
    }
    let levels = splitRcLevelsOf(surface.position, splitRcFrame.camera, splitRcLevelBias());
    for (var i = 0u; i < 2u; i++) {
        if (levels.weight[i] > 0.0) {
            let level = levels.level[i];
            keys[i] = splitRcKeyOf(splitRcSurfaceCell(surface.position, surface.normal, level, 0u), level);
        }
    }
    return keys;
}

// 3. Every pixel with a surface asks for the first-cascade probe of its cell, in each level of
// detail it uses (pixelRequests).
//
// With SKIP_REPEATED_REQUESTS, a pixel leaves out a key the pixel to its left asks for as well.
// Neighbouring pixels mostly share a cell, so most inserts would only find their key already
// there. An insert of a key that is in the table changes nothing, so the table ends the same: in a
// row, every run of pixels that ask for a key starts with a pixel whose left neighbour does not
// ask for it (or with the row's first pixel), and that pixel inserts it. The comparison is by
// key, against both of the neighbour's: a key holds its level, and the neighbour may use that
// level at the other index (a pixel on levels L and L+1 beside one on L-1 and L). keysToInsert()
// in requests.ts is the same on the CPU.
@compute @workgroup_size(8, 8)
fn requestPixelProbes(@builtin(global_invocation_id) id: vec3u) {
    let own = pixelRequests(id.xy);
    // Off, or for a row's first pixel, the neighbour asks for nothing, which matches no key.
    var left = vec2u(SPLIT_RC_EMPTY_KEY);
    if (SKIP_REPEATED_REQUESTS && id.x > 0u) {
        left = pixelRequests(vec2u(id.x - 1u, id.y));
    }
    for (var i = 0u; i < 2u; i++) {
        let key = own[i];
        if (key != SPLIT_RC_EMPTY_KEY && key != left.x && key != left.y) {
            requestProbe(0u, key);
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
    requestProbe(cascade, splitRcKeyOf(splitRcParentCell(splitRcProbeCell(index)), splitRcProbeLevel(index)));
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
    let key = atomicLoad(&splitRcStorage[SPLIT_RC_TABLE_KEYS_START + entry]);
    // Without a key there is nothing to do, and a slot here means an earlier run gave the key its own.
    if (key == SPLIT_RC_EMPTY_KEY || atomicLoad(&splitRcStorage[SPLIT_RC_TABLE_SLOTS_START + entry]) != SPLIT_RC_NO_SLOT) {
        return;
    }

    let decoded = splitRcDecodeKey(key, splitRcFrame.camera, cascade);
    var slot = splitRcLookupIn(cascade, key, true);
    // A key holds a cell's coordinates modulo 512, so after the camera has jumped, last frame's
    // table can hold this key for a cell 512 cells away. That is another probe with another
    // place's light: this cell starts fresh, and the old slot is freed like any unused one.
    if (slot != SPLIT_RC_NO_SLOT && any(splitRcProbeCell(splitRcProbeIndex(cascade, slot)) != decoded.cell)) {
        slot = SPLIT_RC_NO_SLOT;
    }
    let isNew = slot == SPLIT_RC_NO_SLOT;
    if (isNew) {
        // The free list was written at the end of last frame. Each new key takes the next entry.
        let request = atomicAdd(&splitRcStorage[SPLIT_RC_COUNTERS_START + counterIndex(COUNTER_REQUESTED, cascade, false)], 1u);
        if (request >= atomicLoad(&splitRcStorage[SPLIT_RC_COUNTERS_START + counterIndex(COUNTER_FREE, cascade, true)])) {
            atomicAdd(&splitRcStorage[SPLIT_RC_COUNTERS_START + counterIndex(COUNTER_UNASSIGNED, cascade, false)], 1u);
            return;
        }
        slot = atomicLoad(&splitRcStorage[SPLIT_RC_FREE_LIST_START + SPLIT_RC_SLOT_OFFSET[cascade] + request]);
    }

    let index = splitRcProbeIndex(cascade, slot);
    splitRcSetProbeCell(index, decoded.cell);
    // A probe that lives on keeps its count of last frame's rays, beside its level, until the
    // history folds it into its rays seen. A new probe has seen none, whatever the slot held.
    let levelWord = splitRcProbeWord(index, SPLIT_RC_PROBE_LEVEL_AND_FRAME_RAYS);
    let lastFrameRays = select(atomicLoad(&splitRcStorage[levelWord]) & ~SPLIT_RC_PROBE_LEVEL_MASK, 0u, isNew);
    atomicStore(&splitRcStorage[levelWord], lastFrameRays | u32(decoded.level));
    splitRcSetProbeAlive(index, splitRcFrame.frame);
    if (isNew) {
        splitRcSetProbeBorn(index, splitRcFrame.frame);
        splitRcSetProbeExpiry(index, 0u);
        splitRcSetRaysSeen(index, 0.0);
    }
    atomicStore(&splitRcStorage[SPLIT_RC_TABLE_SLOTS_START + entry], slot);
    atomicAdd(&splitRcStorage[SPLIT_RC_COUNTERS_START + counterIndex(COUNTER_PROBES, cascade, false)], 1u);
}

// 6. Lists a cascade's slots without a probe this frame: next frame's free list.
@compute @workgroup_size(${PROBE_WORKGROUP_SIZE})
fn listFreeSlots(@builtin(global_invocation_id) id: vec3u) {
    let cascade = splitRcPass.cascade;
    let slot = id.x;
    if (slot >= SPLIT_RC_CAPACITY[cascade] || splitRcIsAlive(cascade, slot)) {
        return;
    }
    let position = atomicAdd(&splitRcStorage[SPLIT_RC_COUNTERS_START + counterIndex(COUNTER_FREE, cascade, false)], 1u);
    atomicStore(&splitRcStorage[SPLIT_RC_FREE_LIST_START + SPLIT_RC_SLOT_OFFSET[cascade] + position], slot);
}
`;
}
