/**
 * The GPU scheduler (docs/internal/design/m2-lights.md §4.3): which probes this
 * frame's update list holds. It replaces M1's CPU cursor, because the
 * urgencies it orders by live on the GPU (`ddgi/mark` and the feedback rule
 * write them). The list is still one buffer filled with exactly
 * `updateCount` entries, so the trace, blend and write dispatches keep sizes
 * the CPU knows, and Budget v2 still sees the units it handed out.
 *
 * Four dispatches, every frame:
 * 1. `ddgi/schedule-count`, one thread per probe: takes the probe's feedback
 *    request (m2-lights.md §4.6) into its record, which also ends its quiet
 *    run and starts no new one for `restWokenHoldFrames` (DV-02: a change
 *    nobody reported is near, so it stays awake while the field around it
 *    takes the change in, as the whole field does after a reported one), and ends
 *    every probe's quiet run in a frame whose scene changes ask for it
 *    (`restartQuietRuns`); counts the probes that rest; a fine probe awaiting its
 *    keys' change is flagged as still waiting while any of its key
 *    neighbours is taking the change in (T2.4d; at most KEY_WAIT_FRAMES
 *    since its mark), and a waiting probe is listed by nobody; a probe owed
 *    updates and not waiting gets the priority `urgency × camera weight`, sorted into one of 32
 *    buckets, each twice as urgent as the one below. The buckets' histogram
 *    is counted **subgroups first** (one atomic per bucket present in a
 *    subgroup) or by the **declared fallback** (one atomic per thread).
 * 2. `ddgi/schedule-select`, one thread: the bucket where the priority share
 *    `P` fills up (the boundary). Probes above it all fit; from the boundary
 *    bucket, as many as there is room for.
 * 3. `ddgi/schedule-write`, one thread per probe: the chosen probes reserve
 *    list slots (subgroups first: one atomic per subgroup; fallback: one per
 *    thread) and are stamped with the frame.
 * 4. `ddgi/schedule-fill`, one workgroup: the rest of the list comes from the
 *    round robin, the scrambled order `order[i] = (i × stride) mod N` from
 *    the cursor on, skipping probes stamped this frame. A window of
 *    `updateCount` entries holds at most the listed ones stamped, but probes
 *    waiting for their keys are skipped too, so the fill goes on past the
 *    window, through the whole order if it must, and takes waiting probes
 *    only in a second pass, when nothing else is left. The cursor moves past the entries it
 *    used (stamped entries it passes were updated this frame anyway), so
 *    every probe still comes up once per pass of the round robin. The
 *    compaction is a workgroup scan: subgroups first, the declared fallback
 *    in workgroup memory.
 *
 *    **Resting probes** (DV-02, issue #16; `ddgiProbeRests` in common.ts): a
 *    resting probe whose re-check isn't due yet takes its place in the
 *    window as if it were updated, so the cursor moves at the same pace and
 *    the sweep takes as long as before, but it isn't listed. The list then
 *    holds fewer than `updateCount` probes; the fill records how many
 *    (`listLength`) and writes UPDATE_LIST_NO_PROBE into the entries after
 *    them, which the trace, blend, write and compose kernels skip. A probe
 *    owed updates never rests, so the priority share is untouched.
 *
 * With nothing owed and nothing resting, the list is exactly M1's cursor
 * order: the first `updateCount` entries from the cursor.
 *
 * Bindings (group 1, one layout for all four): uniforms, the probe history
 * (plain words: each thread owns its probe's record in these dispatches),
 * the feedback requests, the schedule state (SCHEDULE_STATE_WORD) and the
 * update list: 4 storage buffers.
 */

import {
    KEY_NEIGHBOURS,
    PRIORITY_BUCKET_OFFSET,
    PRIORITY_BUCKETS,
    PROBE_HISTORY_FLAG,
    PROBE_HISTORY_UPDATES,
    PROBE_HISTORY_WORD,
    PROBE_HISTORY_WORDS,
    SCHEDULE_STATE_WORD,
} from '../layout.ts';
import { KEY_WAIT_FRAMES } from '../settings.ts';
import type { AtlasPacking } from '../volumes.ts';
import { ddgiCommonWgsl } from './common.ts';
import type { PhaseBReduction } from './blend.ts';

export const SCHEDULE_WORKGROUP_SIZE = 256;

/** How the histogram and the compactions combine threads: subgroups first, or the declared fallback. */
export type ScheduleReduction = PhaseBReduction;

/** The four kernels' entry points, in the order they run. */
export const SCHEDULE_ENTRY_POINTS = {
    count: 'ddgiScheduleCount',
    select: 'ddgiScheduleSelect',
    write: 'ddgiScheduleWrite',
    fill: 'ddgiScheduleFill',
} as const;

/** The smallest subgroup WebGPU allows; sizes the fill's per-subgroup totals. */
const MIN_SUBGROUP_SIZE = 4;

function reductionWgsl(reduction: ScheduleReduction): string {
    if (reduction === 'subgroups') {
        return /* wgsl */ `
// ---- Subgroups first ----

// The histogram: each pass of the loop counts one bucket present in the
// subgroup (the smallest still pending) with one atomic, so a subgroup whose
// probes share a few buckets makes a few atomics instead of one per probe.
// The loop runs while any lane is pending, which is uniform in the subgroup
// but not, to WGSL's analysis, in the workgroup; the diagnostic allows that.
@diagnostic(off, subgroup_uniformity)
fn ddgiCountBucket(bucket: u32) {
    var pending = bucket != DDGI_NO_BUCKET;
    loop {
        if (!subgroupAny(pending)) {
            break;
        }
        let leader = subgroupMin(select(DDGI_NO_BUCKET, bucket, pending));
        let mine = pending && bucket == leader;
        let count = subgroupAdd(select(0u, 1u, mine));
        if (subgroupElect()) {
            atomicAdd(&ddgiScheduleState[DDGI_STATE_HISTOGRAM + leader], count);
        }
        pending = pending && !mine;
    }
}

// Reserves one list slot per taking thread from a counter: one atomic per
// subgroup, each lane its offset inside the subgroup's share. Called by every
// thread in uniform control flow.
fn ddgiReserveSlot(take: bool, counter: u32) -> u32 {
    let flag = select(0u, 1u, take);
    let count = subgroupAdd(flag);
    let offset = subgroupExclusiveAdd(flag);
    var base = 0u;
    if (subgroupElect() && count > 0u) {
        base = atomicAdd(&ddgiScheduleState[counter], count);
    }
    // subgroupElect's lane is the lowest active one, the lane subgroupBroadcastFirst reads.
    return subgroupBroadcastFirst(base) + offset;
}
`;
    }
    return /* wgsl */ `
// ---- The declared fallback without subgroups ----

fn ddgiCountBucket(bucket: u32) {
    if (bucket != DDGI_NO_BUCKET) {
        atomicAdd(&ddgiScheduleState[DDGI_STATE_HISTOGRAM + bucket], 1u);
    }
}

fn ddgiReserveSlot(take: bool, counter: u32) -> u32 {
    if (take) {
        return atomicAdd(&ddgiScheduleState[counter], 1u);
    }
    return 0u;
}
`;
}

/**
 * The fill's exclusive scan over one chunk of the window, subgroups first:
 * each subgroup scans itself, and one pass over the subgroups' totals joins
 * them. That needs subgroups to hold consecutive thread indices in order,
 * which a 1-D workgroup does on the GPUs we know, but WebGPU doesn't promise;
 * the kernel checks it on entry and takes the workgroup scan when it fails.
 */
function fillScanWgsl(reduction: ScheduleReduction): string {
    const workgroupScan = /* wgsl */ `
// The declared fallback: a Hillis-Steele scan in workgroup memory.
fn ddgiWorkgroupScan(flag: u32, thread: u32) -> u32 {
    ddgiFillScan[thread] = flag;
    workgroupBarrier();
    for (var step = 1u; step < DDGI_SCHEDULE_WORKGROUP_SIZE; step = step * 2u) {
        var before = 0u;
        if (thread >= step) {
            before = ddgiFillScan[thread - step];
        }
        workgroupBarrier();
        ddgiFillScan[thread] = ddgiFillScan[thread] + before;
        workgroupBarrier();
    }
    let inclusive = ddgiFillScan[thread];
    if (thread == DDGI_SCHEDULE_WORKGROUP_SIZE - 1u) {
        ddgiFillChunkTotal = inclusive;
    }
    workgroupBarrier();
    return inclusive - flag;
}
`;
    if (reduction !== 'subgroups') {
        return /* wgsl */ `
${workgroupScan}
fn ddgiChunkScan(flag: u32, thread: u32, lane: u32, laneCount: u32, ordered: bool) -> u32 {
    return ddgiWorkgroupScan(flag, thread);
}
`;
    }
    return /* wgsl */ `
${workgroupScan}
fn ddgiSubgroupScan(flag: u32, thread: u32, lane: u32, laneCount: u32) -> u32 {
    let inSubgroup = subgroupExclusiveAdd(flag);
    let subgroupTotal = subgroupAdd(flag);
    let subgroupIndex = thread / laneCount;
    if (lane == 0u) {
        ddgiFillSubgroupTotals[subgroupIndex] = subgroupTotal;
    }
    workgroupBarrier();
    if (thread == 0u) {
        var running = 0u;
        let subgroups = (DDGI_SCHEDULE_WORKGROUP_SIZE + laneCount - 1u) / laneCount;
        for (var index = 0u; index < subgroups; index++) {
            let total = ddgiFillSubgroupTotals[index];
            ddgiFillSubgroupTotals[index] = running;
            running += total;
        }
        ddgiFillChunkTotal = running;
    }
    workgroupBarrier();
    return ddgiFillSubgroupTotals[subgroupIndex] + inSubgroup;
}

fn ddgiChunkScan(flag: u32, thread: u32, lane: u32, laneCount: u32, ordered: bool) -> u32 {
    if (ordered) {
        return ddgiSubgroupScan(flag, thread, lane, laneCount);
    }
    return ddgiWorkgroupScan(flag, thread);
}
`;
}

/** The kernels for one reduction, built for the technique's atlas packing (`ddgiAtlasTileWgsl` says why). */
export function scheduleKernelWgsl(reduction: ScheduleReduction, atlasPacking: AtlasPacking): string {
    const enable = reduction === 'subgroups' ? 'enable subgroups;\n' : '';
    const subgroupBuiltins = reduction === 'subgroups' ? '@builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_size) laneCount: u32,' : '';
    // The fallback has no subgroup builtins: the scan ignores them.
    const laneArguments = reduction === 'subgroups' ? 'lane, laneCount' : '0u, 1u';
    return /* wgsl */ `${enable}
${ddgiCommonWgsl(atlasPacking)}

// ---- DDGI scheduler kernels (techniques/ddgi) ------------------------------------------

const DDGI_SCHEDULE_WORKGROUP_SIZE: u32 = ${SCHEDULE_WORKGROUP_SIZE}u;
const DDGI_PRIORITY_BUCKETS: u32 = ${PRIORITY_BUCKETS}u;
const DDGI_PRIORITY_BUCKET_OFFSET: i32 = ${PRIORITY_BUCKET_OFFSET};
// A probe owed nothing is in no bucket.
const DDGI_NO_BUCKET: u32 = 0xffffffffu;
// The probe history, read as words (PROBE_HISTORY_WORD in layout.ts).
const DDGI_HISTORY_WORDS: u32 = ${PROBE_HISTORY_WORDS}u;
const DDGI_HISTORY_UPDATES: u32 = ${PROBE_HISTORY_WORD.updates}u;
const DDGI_HISTORY_URGENCY: u32 = ${PROBE_HISTORY_WORD.urgency}u;
const DDGI_HISTORY_SCHEDULE_AND_FLAGS: u32 = ${PROBE_HISTORY_WORD.scheduleAndFlags}u;
const DDGI_OWED_SHIFT: u32 = ${PROBE_HISTORY_UPDATES.owedShift}u;
const DDGI_OWED_MASK: u32 = ${PROBE_HISTORY_UPDATES.owedMask}u;
// The scheduled frame sits above the flags' 8 bits; 24 bits only need to differ from this frame's.
const DDGI_SCHEDULED_SHIFT: u32 = 8u;
const DDGI_FLAGS_MASK: u32 = 0xffu;
const DDGI_FLAG_AWAITING_CHANGE: u32 = ${PROBE_HISTORY_FLAG.awaitingChange}u;
const DDGI_FLAG_TAKING_CHANGE: u32 = ${PROBE_HISTORY_FLAG.takingChange}u;
const DDGI_FLAG_WAITING_FOR_KEYS: u32 = ${PROBE_HISTORY_FLAG.waitingForKeys}u;
const DDGI_HISTORY_AWAITING_SINCE: u32 = ${PROBE_HISTORY_WORD.awaitingSinceFrame}u;
const DDGI_HISTORY_PENDING_CHANGE: u32 = ${PROBE_HISTORY_WORD.pendingChange}u;
const DDGI_HISTORY_WAKE_UNTIL: u32 = ${PROBE_HISTORY_WORD.wakeUntil}u;
const DDGI_HISTORY_QUIET_RUN: u32 = ${PROBE_HISTORY_WORD.quietRun}u;
const DDGI_HISTORY_LAST_UPDATE_SECONDS: u32 = ${PROBE_HISTORY_WORD.lastUpdateSeconds}u;
const DDGI_HISTORY_QUIET_SINCE: u32 = ${PROBE_HISTORY_WORD.quietSinceFrame}u;
// The scheduler's 24-bit frame stamps, for the frames since a probe was last listed.
const DDGI_STAMP_MASK: u32 = 0xffffffu;
// The fill's scan counts two things at once, one in each half of a word (a
// chunk holds at most DDGI_SCHEDULE_WORKGROUP_SIZE of either, far below
// 2^16): the window's entries used in the low half, the probes listed in the high.
const DDGI_FILL_USES: u32 = 1u;
const DDGI_FILL_LISTS: u32 = 1u << 16u;
const DDGI_FILL_USES_MASK: u32 = 0xffffu;
const DDGI_FILL_LISTS_SHIFT: u32 = 16u;
const DDGI_KEY_NEIGHBOURS: u32 = ${KEY_NEIGHBOURS}u;
// The longest a fine probe waits for its keys, in frames since its mark (KEY_WAIT_FRAMES in settings.ts).
const DDGI_KEY_WAIT_FRAMES: u32 = ${KEY_WAIT_FRAMES}u;
// The schedule state's words (SCHEDULE_STATE_WORD in layout.ts).
const DDGI_STATE_CURSOR_PROBE: u32 = ${SCHEDULE_STATE_WORD.cursorProbe}u;
const DDGI_STATE_ABOVE_TOTAL: u32 = ${SCHEDULE_STATE_WORD.aboveTotal}u;
const DDGI_STATE_ABOVE_SLOTS: u32 = ${SCHEDULE_STATE_WORD.aboveSlots}u;
const DDGI_STATE_BOUNDARY_SLOTS: u32 = ${SCHEDULE_STATE_WORD.boundarySlots}u;
const DDGI_STATE_BOUNDARY_BUCKET: u32 = ${SCHEDULE_STATE_WORD.boundaryBucket}u;
const DDGI_STATE_BOUNDARY_ROOM: u32 = ${SCHEDULE_STATE_WORD.boundaryRoom}u;
const DDGI_STATE_LISTED: u32 = ${SCHEDULE_STATE_WORD.listed}u;
const DDGI_STATE_OWED: u32 = ${SCHEDULE_STATE_WORD.owed}u;
const DDGI_STATE_LIST_LENGTH: u32 = ${SCHEDULE_STATE_WORD.listLength}u;
const DDGI_STATE_RESTING: u32 = ${SCHEDULE_STATE_WORD.resting}u;
const DDGI_STATE_HISTOGRAM: u32 = ${SCHEDULE_STATE_WORD.histogram}u;

@group(1) @binding(0) var<uniform> ddgi: DdgiUniforms;
@group(1) @binding(1) var<storage, read_write> ddgiHistoryWords: array<u32>;
@group(1) @binding(2) var<storage, read_write> ddgiFeedbackRequests: array<u32>;
@group(1) @binding(3) var<storage, read_write> ddgiScheduleState: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> ddgiUpdateList: array<u32>;

// The fill's scan (one workgroup).
var<workgroup> ddgiFillScan: array<u32, DDGI_SCHEDULE_WORKGROUP_SIZE>;
var<workgroup> ddgiFillSubgroupTotals: array<u32, ${SCHEDULE_WORKGROUP_SIZE / MIN_SUBGROUP_SIZE}>;
var<workgroup> ddgiFillChunkTotal: u32;
// The window's entries used so far (probes listed, and resting probes passed over).
var<workgroup> ddgiFillWindowUsed: u32;
// The round robin's probes listed before this chunk.
var<workgroup> ddgiFillListedBefore: u32;
// Probes listed at priority (the list's first entries).
var<workgroup> ddgiFillListed: u32;
var<workgroup> ddgiFillCursor: u32;
// Positions after the cursor the fill used: the last used one's plus 1 (0: it never filled the window).
var<workgroup> ddgiFillUsed: u32;
// The round robin's probes listed up to and including the window's last entry.
var<workgroup> ddgiFillListedAtEnd: u32;
// The list's length this frame.
var<workgroup> ddgiFillListLength: u32;
var<workgroup> ddgiFillUnordered: atomic<u32>;
// A plain copy of ddgiFillUnordered for workgroupUniformLoad (see the fill kernel).
var<workgroup> ddgiFillUnorderedCopy: u32;

${reductionWgsl(reduction)}
${fillScanWgsl(reduction)}

fn ddgiTotalProbes() -> u32 {
    let counts = ddgiProbeCount();
    return counts.x * counts.y * counts.z;
}

// The frame as a probe's stamp stores it (24 bits).
fn ddgiFrameStamp() -> u32 {
    return ddgi.frame & (0xffffffffu >> DDGI_SCHEDULED_SHIFT);
}

fn ddgiStampOf(probeIndex: u32) -> u32 {
    return ddgiHistoryWords[probeIndex * DDGI_HISTORY_WORDS + DDGI_HISTORY_SCHEDULE_AND_FLAGS] >> DDGI_SCHEDULED_SHIFT;
}

// Marks the probe as listed this frame (keeps its flags).
fn ddgiStamp(probeIndex: u32) {
    let word = probeIndex * DDGI_HISTORY_WORDS + DDGI_HISTORY_SCHEDULE_AND_FLAGS;
    ddgiHistoryWords[word] = (ddgiHistoryWords[word] & DDGI_FLAGS_MASK) | (ddgiFrameStamp() << DDGI_SCHEDULED_SHIFT);
}

// Bucket b holds priorities in [2^(b - offset), 2^(b + 1 - offset)); the
// ends take everything beyond them.
fn ddgiPriorityBucket(priority: f32) -> u32 {
    if (!(priority > 0.0)) {
        return 0u;
    }
    let bucket = i32(floor(log2(priority))) + DDGI_PRIORITY_BUCKET_OFFSET;
    return u32(clamp(bucket, 0, i32(DDGI_PRIORITY_BUCKETS) - 1));
}

fn ddgiWaitingForKeys(probeIndex: u32) -> bool {
    return (ddgiHistoryWords[probeIndex * DDGI_HISTORY_WORDS + DDGI_HISTORY_SCHEDULE_AND_FLAGS] & DDGI_FLAG_WAITING_FOR_KEYS) != 0u;
}

// Whether a fine probe awaiting a change still waits for its keys (T2.4d):
// some key neighbour of it is still taking the change in, and it has waited
// less than DDGI_KEY_WAIT_FRAMES since its mark. *Why it waits:* a fine
// probe traced before its keys are done bounces its rays off a field that
// still holds the old light, and keeps that in its history; meanwhile
// ddgi/propagate passes it its keys' change. The keys' takingChange flag
// lives in word 5, which no thread of this dispatch writes (each thread
// writes only its own word 5 here, and keys never wait), so the read can't race.
fn ddgiStillWaitsForKeys(probeIndex: u32) -> bool {
    let base = probeIndex * DDGI_HISTORY_WORDS;
    if ((ddgiHistoryWords[base + DDGI_HISTORY_SCHEDULE_AND_FLAGS] & DDGI_FLAG_AWAITING_CHANGE) == 0u) {
        return false;
    }
    // Frames compare modulo 2^32, as the frame counter wraps.
    if (ddgi.frame - ddgiHistoryWords[base + DDGI_HISTORY_AWAITING_SINCE] >= DDGI_KEY_WAIT_FRAMES) {
        return false;
    }
    let counts = ddgiProbeCount();
    let probe = ddgiProbeCoordinates(probeIndex, counts);
    for (var neighbour = 0u; neighbour < DDGI_KEY_NEIGHBOURS; neighbour++) {
        let key = ddgiKeyNeighbourOffset(neighbour, probe);
        if (!key.exists) {
            continue;
        }
        let keyIndex = ddgiProbeIndex(key.slot);
        if ((ddgiHistoryWords[keyIndex * DDGI_HISTORY_WORDS + DDGI_HISTORY_SCHEDULE_AND_FLAGS] & DDGI_FLAG_TAKING_CHANGE) != 0u) {
            return true;
        }
    }
    return false;
}

// Whether the probe rests this frame (ddgiProbeRests in common.ts), from its record.
fn ddgiRecordRests(probeIndex: u32) -> bool {
    let base = probeIndex * DDGI_HISTORY_WORDS;
    let owed = (ddgiHistoryWords[base + DDGI_HISTORY_UPDATES] >> DDGI_OWED_SHIFT) & DDGI_OWED_MASK;
    let flags = ddgiHistoryWords[base + DDGI_HISTORY_SCHEDULE_AND_FLAGS] & DDGI_FLAGS_MASK;
    return ddgiProbeRests(
        owed,
        flags,
        bitcast<f32>(ddgiHistoryWords[base + DDGI_HISTORY_PENDING_CHANGE]),
        ddgiHistoryWords[base + DDGI_HISTORY_WAKE_UNTIL],
        ddgiHistoryWords[base + DDGI_HISTORY_QUIET_RUN],
        ddgiHistoryWords[base + DDGI_HISTORY_QUIET_SINCE],
    );
}

// Whether a resting probe's re-check is due: restRecheckFrames or more since
// it was last listed (its stamp; 24-bit stamps compare modulo 2^24).
fn ddgiRecheckDue(probeIndex: u32) -> bool {
    return ((ddgiFrameStamp() - ddgiStampOf(probeIndex)) & DDGI_STAMP_MASK) >= ddgi.restRecheckFrames;
}

// A resting probe the round robin passes over (DV-02): for its history's
// fade (T1.12, ddgiHysteresisStep) it counts as updated now, as it would
// have been with resting off. Its light has been checked as settled and the
// scene was still, so nothing it remembers went stale while it rested.
// Without this, the first update after a wake faded the history over all
// the seconds since its last re-check (up to RESTING_RECHECK_SECONDS), so
// woken probes took the change in much faster than with resting off: on
// two-room, 7.7 s after the crate began to glow, the dark room was 7% brighter.
// One fill thread per window entry, and a probe is in the window once, so
// nothing else writes this word in this dispatch.
fn ddgiPassOverRestingProbe(probeIndex: u32) {
    ddgiHistoryWords[probeIndex * DDGI_HISTORY_WORDS + DDGI_HISTORY_LAST_UPDATE_SECONDS] = bitcast<u32>(ddgi.clockSeconds);
}

// Starts the probe's quiet run again: it may not rest until it has had
// DDGI_RESTING_QUIET_UPDATES quiet updates again (ddgi/blend counts them).
fn ddgiEndQuietRun(probeIndex: u32, holdFrames: u32) {
    let base = probeIndex * DDGI_HISTORY_WORDS;
    ddgiHistoryWords[base + DDGI_HISTORY_QUIET_RUN] = 0u;
    if (holdFrames > 0u) {
        // The next run may start no sooner than this (ddgiNextQuietRun keeps a start that lies ahead).
        ddgiHistoryWords[base + DDGI_HISTORY_QUIET_SINCE] = ddgi.frame + holdFrames;
    }
}

// Sets or clears the probe's waitingForKeys flag (keeps the rest of word 5).
fn ddgiSetWaitingForKeys(probeIndex: u32, waiting: bool) {
    let word = probeIndex * DDGI_HISTORY_WORDS + DDGI_HISTORY_SCHEDULE_AND_FLAGS;
    ddgiHistoryWords[word] = (ddgiHistoryWords[word] & ~DDGI_FLAG_WAITING_FOR_KEYS) | select(0u, DDGI_FLAG_WAITING_FOR_KEYS, waiting);
}

// The probe's bucket from its record, or DDGI_NO_BUCKET when it owes nothing
// or waits for its keys (the flag ddgi/schedule-count set this frame).
fn ddgiOwedBucket(probeIndex: u32) -> u32 {
    let base = probeIndex * DDGI_HISTORY_WORDS;
    let owed = (ddgiHistoryWords[base + DDGI_HISTORY_UPDATES] >> DDGI_OWED_SHIFT) & DDGI_OWED_MASK;
    if (owed == 0u || ddgiWaitingForKeys(probeIndex)) {
        return DDGI_NO_BUCKET;
    }
    let urgency = bitcast<f32>(ddgiHistoryWords[base + DDGI_HISTORY_URGENCY]);
    return ddgiPriorityBucket(urgency * ddgiCameraWeight(ddgiProbeCoordinates(probeIndex, ddgiProbeCount())));
}

// A feedback request (written by last frame's ddgi/blend with atomicMax on
// the urgency's bits) becomes one owed update at that urgency, and is cleared.
// It ends the probe's quiet run too: the request means its own update or a
// neighbour's found a change nobody reported, so it must not go back to rest
// until its updates are quiet again (DV-02, the wake path for such changes).
fn ddgiTakeFeedbackRequest(probeIndex: u32) {
    let request = ddgiFeedbackRequests[probeIndex];
    if (request == 0u) {
        return;
    }
    ddgiFeedbackRequests[probeIndex] = 0u;
    // A change nobody reported is near: the probe stays awake while the field around it takes the change in (DV-02).
    ddgiEndQuietRun(probeIndex, ddgi.restWokenHoldFrames);
    let base = probeIndex * DDGI_HISTORY_WORDS;
    let updates = ddgiHistoryWords[base + DDGI_HISTORY_UPDATES];
    let owed = max((updates >> DDGI_OWED_SHIFT) & DDGI_OWED_MASK, 1u);
    ddgiHistoryWords[base + DDGI_HISTORY_UPDATES] = (updates & ~(DDGI_OWED_MASK << DDGI_OWED_SHIFT)) | (owed << DDGI_OWED_SHIFT);
    // Non-negative floats order like their bits.
    ddgiHistoryWords[base + DDGI_HISTORY_URGENCY] = max(ddgiHistoryWords[base + DDGI_HISTORY_URGENCY], request);
}

fn ddgiScheduleProbe(group: vec3u, groups: vec3u, thread: u32) -> u32 {
    // Dispatches past 65,535 workgroups use two dimensions.
    return (group.x + group.y * groups.x) * DDGI_SCHEDULE_WORKGROUP_SIZE + thread;
}

// (a * b) mod n without overflowing 32 bits, for n < 2^31: double and add
// over b's bits. b is a window position (at most the list's length), so this
// takes about a dozen steps.
fn ddgiAddMod(a: u32, b: u32, n: u32) -> u32 {
    let sum = a + b;
    return select(sum, sum - n, sum >= n);
}

fn ddgiMulMod(a: u32, b: u32, n: u32) -> u32 {
    var result = 0u;
    var addend = a % n;
    var bits = b;
    loop {
        if (bits == 0u) {
            break;
        }
        if ((bits & 1u) != 0u) {
            result = ddgiAddMod(result, addend, n);
        }
        addend = ddgiAddMod(addend, addend, n);
        bits = bits >> 1u;
    }
    return result;
}

// The round robin's entry 'position' after the cursor.
fn ddgiOrderAfterCursor(cursorProbe: u32, position: u32, probeCount: u32) -> u32 {
    return ddgiAddMod(cursorProbe, ddgiMulMod(ddgi.scrambleStride, position, probeCount), probeCount);
}

// ---- 1. count ----
@compute @workgroup_size(DDGI_SCHEDULE_WORKGROUP_SIZE)
fn ${SCHEDULE_ENTRY_POINTS.count}(
    @builtin(workgroup_id) group: vec3u,
    @builtin(num_workgroups) groups: vec3u,
    @builtin(local_invocation_index) thread: u32,
) {
    let probeIndex = ddgiScheduleProbe(group, groups, thread);
    var bucket = DDGI_NO_BUCKET;
    var rests = false;
    if (probeIndex < ddgiTotalProbes()) {
        // The scene reported a change this frame: every quiet run starts again (DV-02).
        if (ddgi.restartQuietRuns != 0u) {
            ddgiEndQuietRun(probeIndex, 0u);
        }
        ddgiTakeFeedbackRequest(probeIndex);
        ddgiSetWaitingForKeys(probeIndex, ddgiStillWaitsForKeys(probeIndex));
        bucket = ddgiOwedBucket(probeIndex);
        rests = ddgiRecordRests(probeIndex);
    }
    // Every thread, in uniform control flow (the subgroup form needs it).
    ddgiCountBucket(bucket);
    // The resting count, for the census: one atomic per subgroup, as a slot reservation.
    _ = ddgiReserveSlot(rests, DDGI_STATE_RESTING);
}

// ---- 2. select ----
// One thread: from the most urgent bucket down, the bucket where the
// priority share fills up.
@compute @workgroup_size(1)
fn ${SCHEDULE_ENTRY_POINTS.select}() {
    let share = ddgi.priorityCount;
    var owed = 0u;
    for (var bucket = 0u; bucket < DDGI_PRIORITY_BUCKETS; bucket++) {
        owed += atomicLoad(&ddgiScheduleState[DDGI_STATE_HISTOGRAM + bucket]);
    }
    // Every owed probe fits: no boundary.
    var boundary = -1;
    var above = owed;
    var room = 0u;
    if (owed > share) {
        var cumulative = 0u;
        for (var bucket = i32(DDGI_PRIORITY_BUCKETS) - 1; bucket >= 0; bucket--) {
            let count = atomicLoad(&ddgiScheduleState[DDGI_STATE_HISTOGRAM + u32(bucket)]);
            if (cumulative + count >= share) {
                boundary = bucket;
                above = cumulative;
                room = share - cumulative;
                break;
            }
            cumulative += count;
        }
    }
    atomicStore(&ddgiScheduleState[DDGI_STATE_ABOVE_TOTAL], above);
    atomicStore(&ddgiScheduleState[DDGI_STATE_ABOVE_SLOTS], 0u);
    atomicStore(&ddgiScheduleState[DDGI_STATE_BOUNDARY_SLOTS], 0u);
    atomicStore(&ddgiScheduleState[DDGI_STATE_BOUNDARY_BUCKET], bitcast<u32>(boundary));
    atomicStore(&ddgiScheduleState[DDGI_STATE_BOUNDARY_ROOM], room);
    atomicStore(&ddgiScheduleState[DDGI_STATE_LISTED], above + room);
    atomicStore(&ddgiScheduleState[DDGI_STATE_OWED], owed);
}

// ---- 3. write ----
@compute @workgroup_size(DDGI_SCHEDULE_WORKGROUP_SIZE)
fn ${SCHEDULE_ENTRY_POINTS.write}(
    @builtin(workgroup_id) group: vec3u,
    @builtin(num_workgroups) groups: vec3u,
    @builtin(local_invocation_index) thread: u32,
) {
    let probeIndex = ddgiScheduleProbe(group, groups, thread);
    let boundary = bitcast<i32>(atomicLoad(&ddgiScheduleState[DDGI_STATE_BOUNDARY_BUCKET]));
    var takeAbove = false;
    var takeBoundary = false;
    if (probeIndex < ddgiTotalProbes()) {
        let bucket = ddgiOwedBucket(probeIndex);
        if (bucket != DDGI_NO_BUCKET) {
            takeAbove = i32(bucket) > boundary;
            takeBoundary = i32(bucket) == boundary;
        }
    }
    // Every thread, in uniform control flow: slots above the boundary first
    // (all of them fit), then the boundary bucket's, up to its room.
    let aboveSlot = ddgiReserveSlot(takeAbove, DDGI_STATE_ABOVE_SLOTS);
    let boundaryRank = ddgiReserveSlot(takeBoundary, DDGI_STATE_BOUNDARY_SLOTS);
    if (takeAbove) {
        ddgiUpdateList[aboveSlot] = probeIndex;
        ddgiStamp(probeIndex);
    } else if (takeBoundary && boundaryRank < atomicLoad(&ddgiScheduleState[DDGI_STATE_BOUNDARY_ROOM])) {
        ddgiUpdateList[atomicLoad(&ddgiScheduleState[DDGI_STATE_ABOVE_TOTAL]) + boundaryRank] = probeIndex;
        ddgiStamp(probeIndex);
    }
}

// ---- 4. fill ----
@compute @workgroup_size(DDGI_SCHEDULE_WORKGROUP_SIZE)
fn ${SCHEDULE_ENTRY_POINTS.fill}(
    @builtin(local_invocation_index) thread: u32,
    ${subgroupBuiltins}
) {
    let probeCount = ddgiTotalProbes();
    if (thread == 0u) {
        ddgiFillListed = atomicLoad(&ddgiScheduleState[DDGI_STATE_LISTED]);
        ddgiFillCursor = atomicLoad(&ddgiScheduleState[DDGI_STATE_CURSOR_PROBE]);
        ddgiFillWindowUsed = 0u;
        ddgiFillListedBefore = 0u;
        ddgiFillUsed = 0u;
        ddgiFillListedAtEnd = 0u;
        atomicStore(&ddgiFillUnordered, 0u);
    }
    // Read through workgroupUniformLoad, so the loop below stays in uniform control flow.
    let listed = workgroupUniformLoad(&ddgiFillListed);
    let cursorProbe = workgroupUniformLoad(&ddgiFillCursor);
    // The round robin's share of the window: the entries the priority share left.
    let need = ddgi.updateCount - min(listed, ddgi.updateCount);
    ${reduction === 'subgroups' ? '// Subgroups hold consecutive threads in order (see fillScanWgsl), or this dispatch takes the workgroup scan.\n    if (subgroupBroadcastFirst(thread) + lane != thread) {\n        atomicStore(&ddgiFillUnordered, 1u);\n    }' : ''}
    // Safari 26's compiler lacks workgroupUniformLoad's atomic overload (light-grid.ts has the
    // same copy), so one thread copies the flag into a plain word after a barrier.
    workgroupBarrier();
    if (thread == 0u) {
        ddgiFillUnorderedCopy = atomicLoad(&ddgiFillUnordered);
    }
    let ordered = workgroupUniformLoad(&ddgiFillUnorderedCopy) == 0u;
    // Positions run through the order twice at most: the first pass skips
    // probes waiting for their keys, the second takes only those, so no probe
    // is taken twice and the list is always full. Usually the first
    // updateCount positions are enough, as before T2.4d.
    let positions = 2u * probeCount;
    for (var start = 0u; start < positions; start += DDGI_SCHEDULE_WORKGROUP_SIZE) {
        let windowUsed = workgroupUniformLoad(&ddgiFillWindowUsed);
        if (windowUsed >= need) {
            break;
        }
        let listedBefore = workgroupUniformLoad(&ddgiFillListedBefore);
        let position = start + thread;
        var probeIndex = 0u;
        // The position uses one of the window's entries...
        var uses = false;
        // ...and its probe is listed: always, unless it rests and its re-check isn't due.
        var lists = false;
        if (position < positions) {
            probeIndex = ddgiOrderAfterCursor(cursorProbe, position, probeCount);
            let secondPass = position >= probeCount;
            uses = ddgiStampOf(probeIndex) != ddgiFrameStamp() && ddgiWaitingForKeys(probeIndex) == secondPass;
            lists = uses && (!ddgiRecordRests(probeIndex) || ddgiRecheckDue(probeIndex));
        }
        let counts = select(0u, DDGI_FILL_USES, uses) | select(0u, DDGI_FILL_LISTS, lists);
        let ranks = ddgiChunkScan(counts, thread, ${laneArguments}, ordered);
        let useRank = ranks & DDGI_FILL_USES_MASK;
        let listRank = ranks >> DDGI_FILL_LISTS_SHIFT;
        if (uses && windowUsed + useRank < need) {
            if (lists) {
                ddgiUpdateList[listed + listedBefore + listRank] = probeIndex;
                ddgiStamp(probeIndex);
            } else {
                ddgiPassOverRestingProbe(probeIndex);
            }
            if (windowUsed + useRank == need - 1u) {
                // The window's last entry: the cursor moves past it, and the
                // round robin listed every listed position up to it.
                ddgiFillUsed = position + 1u;
                ddgiFillListedAtEnd = listedBefore + listRank + select(0u, 1u, lists);
            }
        }
        if (thread == 0u) {
            // Whole chunks only while the window isn't full (the loop ends at the chunk that fills it).
            ddgiFillWindowUsed = windowUsed + (ddgiFillChunkTotal & DDGI_FILL_USES_MASK);
            ddgiFillListedBefore = listedBefore + (ddgiFillChunkTotal >> DDGI_FILL_LISTS_SHIFT);
        }
    }
    workgroupBarrier();
    if (thread == 0u) {
        atomicStore(&ddgiScheduleState[DDGI_STATE_CURSOR_PROBE], ddgiOrderAfterCursor(cursorProbe, ddgiFillUsed, probeCount));
        // A window that filled up counts to its last entry; one the order ran
        // out before (every chunk taken whole) counts every chunk.
        let roundRobinListed = select(ddgiFillListedBefore, ddgiFillListedAtEnd, ddgiFillUsed > 0u);
        ddgiFillListLength = min(listed + roundRobinListed, ddgi.updateCount);
        atomicStore(&ddgiScheduleState[DDGI_STATE_LIST_LENGTH], ddgiFillListLength);
    }
    // The entries after the list's last hold no probe (resting probes were passed over).
    let listLength = workgroupUniformLoad(&ddgiFillListLength);
    for (var entry = listLength + thread; entry < ddgi.updateCount; entry += DDGI_SCHEDULE_WORKGROUP_SIZE) {
        ddgiUpdateList[entry] = DDGI_NO_PROBE;
    }
}
`;
}
