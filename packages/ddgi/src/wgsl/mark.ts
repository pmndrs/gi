/**
 * The `ddgi/mark` kernel: the change estimate (docs/internal/design/m2-lights.md
 * §4.2). It runs only in frames whose `SceneChanges` report a change, before
 * the trace, and tells each probe how much its light changed, from the
 * lights' own numbers and the field's stored data, never from new rays. So
 * ray noise can't fake a change, and a still scene is never touched (T1.5b
 * measured every rule that read the change from the probes' own noisy
 * estimates biasing the field).
 *
 * One thread per (table entry, probe in the entry's box). The CPU writes the
 * table (mark-table.ts): one entry per changed point or spot light over the
 * whole volume (past MAX_LOCAL_LIGHT_ENTRIES in a frame, a small box around
 * each and one bound over every probe); and one entry per global change (a
 * directional light, the environment, more light changes than are listed),
 * its box the whole volume. Each entry's threads start at its `firstThread`,
 * so a thread finds its entry by binary search.
 *
 * Per probe, for an entry:
 * - **a local light:** its unshadowed irradiance vector per colour channel,
 *   `E_c × direction to the light`, before and after (three's falloff and
 *   cone: the light-falloff module hit shading uses, without a surface
 *   cosine; the range window counted back as bounce, issue #218,
 *   ddgiMarkIrradianceVectors). `r_c = lightChangeScale × |after_c − before_c| / mean_c
 *   × max(visibility, 0.25)`, with `mean_c` the probe's stored mean
 *   irradiance in that channel; where the light at the probe got weaker,
 *   against what is left, `r_c / (1 − r_c)`; `r = max_c r_c`;
 * - **a directional light:** `r` from the CPU (the change of its irradiance
 *   vector relative to the old one), times `0.25 + 0.75 × openness` toward
 *   the old and new direction;
 * - **the environment:** `r` from the sky's radiance SH, now against when
 *   the field last took a sky change (T2.6a; the platform's sky-change
 *   module): per channel, `(|Δc₀| + |Δc₁…₃|) / c₀`, the change of bands 0
 *   and 1 relative to the sky's mean, where the sky got darker against what
 *   is left; the largest channel; times `0.25 + 0.75 × openness` over six
 *   directions. A `setEnvironment` that changed nothing gives 0 and marks
 *   nothing;
 * - **everywhere:** `r` from the CPU as it is;
 * - **geometry** (T2.M1, docs/internal/design/m3-moving.md §5.1; one entry per old or
 *   new box of a moved object, or the box of one added, removed, shown or
 *   hidden): with `s = min(1, moved / spacing)` for a move and 1 for a whole
 *   change,
 *   - the **near set**, probes within NEAR_SET_SPACINGS of the box, off
 *     probes included (the change may free them, and they go first,
 *     FREED_PROBE_URGENCY_SHARE): `r = s`. They are traced themselves, with
 *     the full count of updates, since their distances change too;
 *   - the **far set**, active probes within FAR_SET_SPACINGS that can see the
 *     box: their stored mean distance toward its centre reaches where that
 *     direction enters the box, less half a spacing (a test against the
 *     centre itself would fail for the old box, since the object hid its own
 *     centre); or their mover mask has the object's bit (they saw it at their
 *     last update); for an object that gives off light (the entry's
 *     emitter flag, T3.4), every active probe within reach, since its light
 *     reaches the others through bounces. `r = min(1, Ω / Ω_ref × contrast) × s` (T3.4): Ω the
 *     box's projected area over the distance squared, the share of the view
 *     the object covers; contrast the brightest stored mean near the box's
 *     centre over the probe's own, at least 1; Ω_ref a hemisphere
 *     (FAR_SET_REFERENCE_SOLID_ANGLE says why).
 *     They are served like a local light's probes (keys and propagation on
 *     the key-probe path).
 *   - for a move or a pose, probes within WAKE_SPACINGS of the box are also
 *     **woken** (below; not for a whole change, ddgiMarkGeometry says why);
 * - **a receiver** (T3.4, m3-moving.md §5.3; an object rays don't see, where
 *   it is now): probes within WAKE_SPACINGS of its box are woken, and
 *   nothing is marked as changed (its light didn't change).
 *
 * **Waking** a probe sets its `wakeUntil` to the frame plus WAKE_FRAMES:
 * until then `ddgi/blend`'s classification keeps it on even with no surface
 * within reach. A woken probe that is off for "no surface nearby" is also
 * owed WAKE_OWED_UPDATES at FREED_PROBE_URGENCY_SHARE (a whole change's
 * urgency), so its fixed-ray update switches it back on in the next frame
 * and its two warming updates follow at once. Wakes aren't counted as marks
 * and don't move the change clock: no light changed.
 *
 * Then the probe's record (PROBE_HISTORY_WORD in layout.ts):
 * `pendingChange += r`, `urgency = max(urgency, pendingChange)`, the marked
 * flag, and once `pendingChange` is over the tolerance, `owed = max(owed, K)`
 * updates at priority (T2.4b): K for a local change, and after a global
 * change on a big volume `farProbeUpdates` for probes away from the view
 * (m2-lights.md §6.4). Many entries can mark one probe, so these are atomics.
 *
 * **Key probes** (T2.4c, m2-lights.md §4.5), when the frame's change takes
 * the key-probe path (`keyProbes`, on a volume too big for every probe's K
 * updates): a marked key probe's urgency is its change times
 * `keyProbeBoost`, and away from the view's core it owes `keyOwedUpdates`;
 * every fine probe (since T2.4d, near the view too) waits for its keys: its
 * urgency is its change times `keyResidualShare`, it owes `fineOwedUpdates`
 * (1), and it is flagged as awaiting a change, with the frame it started
 * waiting, so `ddgi/propagate` passes it its keys' change meanwhile, the
 * scheduler leaves it untraced until its keys are done, and its own blend
 * cuts its history only for what propagation hasn't brought. Without the
 * key-probe path, "far probes owe 2" is the fallback.
 *
 * **The change clock** (T2.4c): the largest change marked this frame goes
 * into the census (`atomicMax`), and a second, one-thread dispatch
 * (`ddgiAdvanceChangeClock`) adds it to the volume's change clock, which
 * every probe stamps at its update and propagation measures shares of a
 * key's change by.
 * The blend cuts the history from `pendingChange` at the probe's next update,
 * for the updates it was promised.
 * Probes that are off or not updated yet are skipped: off probes owe
 * nothing, and a new probe has no history to cut.
 *
 * The marks are counted for the census (the "probes marked" counters):
 * **subgroups first**, one atomic per subgroup with `subgroupAdd`; the
 * declared fallback, one atomic per marking thread. Both count the same.
 *
 * Bindings (group 1): uniforms, the mark table, the probe history (as
 * atomic words), the census (3 storage buffers), the probe-data and
 * distance atlases (sampled) and the atlas sampler. Platform modules: the
 * light falloff (no bindings) and the sky change (two uniforms). The clock
 * dispatch uses the same groups.
 */

import {
    CENSUS_CHANGE_CLOCK,
    CENSUS_LARGEST_CHANGE,
    CENSUS_PROBES_MARKED,
    CENSUS_PROBES_MARKED_TOTAL,
    CHANGE_CLOCK_UNITS,
    MARK_ENTRY_FLAG,
    MARK_KIND,
    MARK_LIGHT_KIND,
    PROBE_HISTORY_FLAG,
    PROBE_HISTORY_UPDATES,
    PROBE_HISTORY_WORD,
    PROBE_HISTORY_WORDS,
} from '../layout.ts';
import {
    FAR_SET_CONTRAST_SPACINGS,
    FAR_SET_REFERENCE_SOLID_ANGLE,
    FAR_SET_SPACINGS,
    FREED_PROBE_URGENCY_SHARE,
    MAX_GLOBAL_CHANGE,
    NEAR_SET_SPACINGS,
    WAKE_FRAMES,
    WAKE_OWED_UPDATES,
    WAKE_SPACINGS,
} from '../mark-table.ts';
import { NEAR_CAMERA_WEIGHT } from '../settings.ts';
import type { AtlasPacking } from '../volumes.ts';
import { ddgiCommonWgsl } from './common.ts';
import type { PhaseBReduction } from './blend.ts';

export const MARK_WORKGROUP_SIZE = 64;

/** The mark module's entry points: the mark, then the clock (one thread). */
export const MARK_ENTRY_POINTS = { mark: 'ddgiMark', clock: 'ddgiAdvanceChangeClock' } as const;

/**
 * The visibility filter's floor (m2-lights.md §4.2): a probe whose distance
 * moments say the light is hidden still gets this share of the change,
 * because it may see lit surfaces through a door.
 */
export const MARK_VISIBILITY_FLOOR = 0.25;

/**
 * Below this mean irradiance a probe counts as dark: a light's change there
 * is measured against this instead of dividing by (almost) zero. Tiny on
 * purpose: a light switched on next to a dark probe really is a change of
 * 100% and more, and the probe should take the new light at once.
 */
export const MARK_DARK_IRRADIANCE = 1e-6;

/** How the kernel counts its marks for the census: subgroups first, or the declared fallback. */
export type MarkReduction = PhaseBReduction;

function countWgsl(reduction: MarkReduction): string {
    if (reduction === 'subgroups') {
        return /* wgsl */ `
// Subgroups first: one atomic per subgroup for the census, and the largest
// change for the change clock. Called by every thread, in uniform control
// flow; the change is 0 for a thread that marked nothing.
fn ddgiCountMarks(change: f32) {
    let marked = change > 0.0;
    let marks = subgroupAdd(select(0u, 1u, marked));
    let largest = subgroupMax(change);
    if (subgroupElect() && marks > 0u) {
        atomicAdd(&ddgiCensus[DDGI_CENSUS_PROBES_MARKED], marks);
        atomicAdd(&ddgiCensus[DDGI_CENSUS_PROBES_MARKED_TOTAL], marks);
        // Non-negative floats order like their bits.
        atomicMax(&ddgiCensus[DDGI_CENSUS_LARGEST_CHANGE], bitcast<u32>(largest));
    }
}
`;
    }
    return /* wgsl */ `
// The declared fallback without subgroups: each marking thread counts itself.
fn ddgiCountMarks(change: f32) {
    if (change > 0.0) {
        atomicAdd(&ddgiCensus[DDGI_CENSUS_PROBES_MARKED], 1u);
        atomicAdd(&ddgiCensus[DDGI_CENSUS_PROBES_MARKED_TOTAL], 1u);
        atomicMax(&ddgiCensus[DDGI_CENSUS_LARGEST_CHANGE], bitcast<u32>(change));
    }
}
`;
}

/** The kernel for one reduction, built for the technique's atlas packing (`ddgiAtlasTileWgsl` says why). */
export function markKernelWgsl(reduction: MarkReduction, atlasPacking: AtlasPacking): string {
    const enable = reduction === 'subgroups' ? 'enable subgroups;\n' : '';
    return /* wgsl */ `${enable}
${ddgiCommonWgsl(atlasPacking)}

// ---- DDGI mark kernel (techniques/ddgi) ------------------------------------------------

const DDGI_MARK_WORKGROUP_SIZE: u32 = ${MARK_WORKGROUP_SIZE}u;
const DDGI_CENSUS_PROBES_MARKED: u32 = ${CENSUS_PROBES_MARKED}u;
const DDGI_CENSUS_PROBES_MARKED_TOTAL: u32 = ${CENSUS_PROBES_MARKED_TOTAL}u;
const DDGI_CENSUS_LARGEST_CHANGE: u32 = ${CENSUS_LARGEST_CHANGE}u;
const DDGI_CENSUS_CHANGE_CLOCK: u32 = ${CENSUS_CHANGE_CLOCK}u;
// The change clock's fixed point: units per 1.0 of relative change (CHANGE_CLOCK_UNITS in layout.ts).
const DDGI_CHANGE_CLOCK_UNITS: f32 = ${CHANGE_CLOCK_UNITS}.0;
const DDGI_MARK_LOCAL_LIGHT: u32 = ${MARK_KIND.localLight}u;
const DDGI_MARK_DIRECTIONAL_LIGHT: u32 = ${MARK_KIND.directionalLight}u;
const DDGI_MARK_ENVIRONMENT: u32 = ${MARK_KIND.environment}u;
const DDGI_MARK_LIGHT_SPOT: u32 = ${MARK_LIGHT_KIND.spot}u;
const DDGI_MARK_GEOMETRY: u32 = ${MARK_KIND.geometry}u;
const DDGI_MARK_FLAG_EMITTER: u32 = ${MARK_ENTRY_FLAG.emitter}u;
// Geometry changes (m3-moving.md §5.1; NEAR_SET_SPACINGS etc. in mark-table.ts).
const DDGI_NEAR_SET_SPACINGS: f32 = ${NEAR_SET_SPACINGS};
const DDGI_FAR_SET_SPACINGS: f32 = ${FAR_SET_SPACINGS};
const DDGI_FAR_SET_REFERENCE_SOLID_ANGLE: f32 = ${FAR_SET_REFERENCE_SOLID_ANGLE};
const DDGI_FAR_SET_CONTRAST_SPACINGS: f32 = ${FAR_SET_CONTRAST_SPACINGS};
// A far probe sees the box when its mean distance toward it reaches the box's near face, less this share of a spacing.
const DDGI_FAR_SET_DISTANCE_SLACK_SPACINGS: f32 = 0.5;
// An off probe the change may free goes first (FREED_PROBE_URGENCY_SHARE in mark-table.ts).
const DDGI_FREED_PROBE_URGENCY_SHARE: f32 = ${FREED_PROBE_URGENCY_SHARE};
// Woken air probes (WAKE_* in mark-table.ts).
const DDGI_MARK_RECEIVER: u32 = ${MARK_KIND.receiver}u;
const DDGI_WAKE_SPACINGS: f32 = ${WAKE_SPACINGS};
const DDGI_WAKE_FRAMES: u32 = ${WAKE_FRAMES}u;
const DDGI_WAKE_OWED_UPDATES: u32 = ${WAKE_OWED_UPDATES}u;
const DDGI_HISTORY_WAKE_UNTIL: u32 = ${PROBE_HISTORY_WORD.wakeUntil}u;
const DDGI_HISTORY_MOVER_MASK: u32 = ${PROBE_HISTORY_WORD.moverMask}u;
const DDGI_HISTORY_AWAITING_SINCE: u32 = ${PROBE_HISTORY_WORD.awaitingSinceFrame}u;
const DDGI_MARK_VISIBILITY_FLOOR: f32 = ${MARK_VISIBILITY_FLOOR};
const DDGI_MARK_DARK_IRRADIANCE: f32 = ${MARK_DARK_IRRADIANCE};
// A darkening leaves at least this share of the light, as far as its change is
// measured (so a light switched off counts as a change of 100x, MAX_GLOBAL_CHANGE).
const DDGI_MARK_SMALLEST_REMAINDER: f32 = ${1 / MAX_GLOBAL_CHANGE};
// A light with no range reaches this far (ddgiMarkReach): further than any range.
const DDGI_MARK_UNLIMITED_REACH: f32 = 3.0e38;
// The largest relative change a global change carries (MAX_GLOBAL_CHANGE in mark-table.ts).
const DDGI_MARK_LARGEST_CHANGE: f32 = ${MAX_GLOBAL_CHANGE}.0;
// Keeps ln(rho) finite in ddgiNeededUpdates.
const DDGI_MARK_SMALLEST_BOUNCE_SHARE: f32 = 0.001;
// The openness factor for global changes (m2-lights.md §4.2): a probe that
// sees open sky sees the change directly, one deep inside still gets a quarter.
const DDGI_OPENNESS_FLOOR: f32 = 0.25;
// The probe history, read as words (PROBE_HISTORY_WORD in layout.ts).
const DDGI_HISTORY_WORDS: u32 = ${PROBE_HISTORY_WORDS}u;
const DDGI_HISTORY_PENDING_CHANGE: u32 = ${PROBE_HISTORY_WORD.pendingChange}u;
const DDGI_HISTORY_URGENCY: u32 = ${PROBE_HISTORY_WORD.urgency}u;
const DDGI_HISTORY_SCHEDULE_AND_FLAGS: u32 = ${PROBE_HISTORY_WORD.scheduleAndFlags}u;
const DDGI_HISTORY_MEAN_RED_GREEN: u32 = ${PROBE_HISTORY_WORD.meanRedGreen}u;
const DDGI_HISTORY_MEAN_BLUE_NOISE: u32 = ${PROBE_HISTORY_WORD.meanBlueNoise}u;
const DDGI_FLAG_MARKED: u32 = ${PROBE_HISTORY_FLAG.marked}u;
const DDGI_FLAG_TAKING_CHANGE: u32 = ${PROBE_HISTORY_FLAG.takingChange}u;
const DDGI_FLAG_AWAITING_CHANGE: u32 = ${PROBE_HISTORY_FLAG.awaitingChange}u;
const DDGI_HISTORY_UPDATES: u32 = ${PROBE_HISTORY_WORD.updates}u;
const DDGI_OWED_SHIFT: u32 = ${PROBE_HISTORY_UPDATES.owedShift}u;
const DDGI_OWED_MASK: u32 = ${PROBE_HISTORY_UPDATES.owedMask}u;
// After a global change, probes at least this near the camera's view owe the full K (m2-lights.md §6.4).
const DDGI_NEAR_CAMERA_WEIGHT: f32 = ${NEAR_CAMERA_WEIGHT};

// One light's state in the table (MARK_LIGHT_WORD in layout.ts). A side that
// doesn't exist (a light created or destroyed this frame) has intensity 0.
struct DdgiMarkLight {
    position: vec3f,
    kind: u32,              // MARK_LIGHT_KIND
    direction: vec3f,       // unit, the way the light travels (spot, directional)
    range: f32,             // three's window; 0 = none
    intensity: vec3f,       // colour x intensity, platform units
    cosInnerCone: f32,
    cosOuterCone: f32,
    spare0: f32,
    spare1: f32,
    spare2: f32,
}

// An entry's geometry block (MARK_GEOMETRY_WORD in layout.ts), for MARK_KIND.geometry.
struct DdgiMarkGeometry {
    regionMin: vec3f,       // the changed region's world box
    moved: f32,             // how far the object moved, metres; negative for a whole change (added, removed, shown, hidden)
    regionMax: vec3f,
    moverBit: u32,          // its bit in the probes' mover masks; 0 when it isn't a hot mover
}

// One entry (MARK_ENTRY_WORD in layout.ts): a box of probes and what changed there.
struct DdgiMarkEntry {
    boxMin: vec3u,
    kind: u32,              // MARK_KIND
    boxSize: vec3u,
    firstThread: u32,       // the threads before this entry's
    globalChange: f32,      // r for the global kinds, worked out on the CPU
    flags: u32,             // MARK_ENTRY_FLAG
    spare1: f32,
    spare2: f32,
    before: DdgiMarkLight,
    after: DdgiMarkLight,
    geometry: DdgiMarkGeometry,
}

struct DdgiMarkTable {
    entryCount: u32,
    threadCount: u32,
    spare0: u32,
    spare1: u32,
    entries: array<DdgiMarkEntry>,
}

@group(1) @binding(0) var<uniform> ddgi: DdgiUniforms;
@group(1) @binding(1) var<storage, read> ddgiMarkTable: DdgiMarkTable;
@group(1) @binding(2) var<storage, read_write> ddgiProbeHistoryWords: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> ddgiCensus: array<atomic<u32>>;
@group(1) @binding(4) var ddgiProbeData: texture_2d_array<f32>;
@group(1) @binding(5) var ddgiDistanceAtlas: texture_2d_array<f32>;
@group(1) @binding(6) var ddgiAtlasSampler: sampler;

${countWgsl(reduction)}

// The entry a thread belongs to: the last one whose firstThread is at most
// the thread's index (entries are in order of firstThread).
fn ddgiMarkEntryOf(thread: u32) -> u32 {
    var low = 0u;
    var high = ddgiMarkTable.entryCount;
    while (high - low > 1u) {
        let middle = (low + high) / 2u;
        if (ddgiMarkTable.entries[middle].firstThread <= thread) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

// How far a light reaches, for the mark: its range, or no limit for a light
// with none (range 0, three's distance 0).
fn ddgiMarkReach(light: DdgiMarkLight) -> f32 {
    return select(light.range, DDGI_MARK_UNLIMITED_REACH, light.range <= 0.0);
}

// The share of a light's light beyond its range window that the mark counts
// for one side of a change (issue #218): 1 for the side that reaches as far
// as the other or further, the ratio of the reaches for the side that
// reaches less (0 against a side with no range).
fn ddgiMarkReachShare(light: DdgiMarkLight, widestReach: f32) -> f32 {
    let reach = ddgiMarkReach(light);
    return select(reach / widestReach, 1.0, reach >= widestReach);
}

// A point or spot light's irradiance vector at a point, per colour channel,
// as the mark judges a change by it: column c is E_c times the unit direction
// to the light. No surface cosine: the vector is what a probe at the point
// gets from the light, before any surface turns it into a bounce.
//
// Three's falloff and cone, and its range window only partly (issue #218): a
// light with a range lights nothing past it directly, but its bounce does
// reach past it, and the probes there see only that bounce. So the light the
// window cuts is counted back, as if the light reached, which is the estimate
// T2.4b's rule makes for a light with no range at the probes that see only its
// bounce. With the same range on both sides that is the light without its
// window: a ranged light's change is judged at every probe as an unranged
// light's is. A change of the range itself moves how much of the light the
// surfaces within it catch and bounce on, which the unwindowed light doesn't
// show, so on the side that reaches less the part beyond its window counts
// for the ratio of the reaches ('widestReach' is the larger of the two).
fn ddgiMarkIrradianceVectors(light: DdgiMarkLight, point: vec3f, widestReach: f32) -> mat3x3f {
    let toLight = light.position - point;
    let lightDistance = length(toLight);
    let direction = toLight / max(lightDistance, 1.0e-20);
    let unwindowed = giShadeDistanceAttenuation(lightDistance, 0.0);
    // three's window at this distance, 0..1 (1 for a light with no range).
    let window = giShadeDistanceAttenuation(lightDistance, light.range) / unwindowed;
    var attenuation = unwindowed * (window + ddgiMarkReachShare(light, widestReach) * (1.0 - window));
    if (light.kind == DDGI_MARK_LIGHT_SPOT) {
        attenuation *= giShadeSpotAttenuation(dot(-direction, light.direction), light.cosOuterCone, light.cosInnerCone);
    }
    let irradiance = light.intensity * attenuation;
    return mat3x3f(direction * irradiance.r, direction * irradiance.g, direction * irradiance.b);
}

// How visible a point at 'distance' along 'direction' is from the probe, by
// one Chebyshev test on the probe's distance moments, as sampling does
// (ddgiAccumulateField). The stored distances stop at distanceClamp, so the
// test can't see past it: beyond it, "nothing nearer" is all it can say,
// and the test asks only that much. 'direction' is in world space; the tile
// is in the volume's frame (DV-09).
fn ddgiMarkVisibility(probe: vec3i, direction: vec3f, distance: f32) -> f32 {
    let volume = ddgiUniformVolume();
    let scale = ddgiAtlasScale(volume, volume.distanceTexels);
    let tile = ddgiProbeTile(volume, probe);
    let uv = ddgiTileUv(ddgiTileTexel(ddgiDirectionToVolume(volume, direction), volume.distanceTexels), tile, scale);
    let moments = textureSampleLevel(ddgiDistanceAtlas, ddgiAtlasSampler, uv, tile.layer, 0.0).xy;
    let tested = min(distance, ddgi.distanceClamp);
    if (tested <= moments.x) {
        return 1.0;
    }
    let variance = abs(moments.y - moments.x * moments.x);
    let excess = tested - moments.x;
    return variance / (variance + excess * excess);
}

// A change at one probe: r, which cuts its history, and the error it leaves
// against the new light, which sets how many updates it needs (ddgiNeededUpdates).
struct DdgiProbeChange {
    change: f32,
    againstNew: f32,
}

// A local light's change at one probe (the file comment).
fn ddgiMarkLocalChange(entry: DdgiMarkEntry, probe: vec3i, position: vec3f, mean: vec3f) -> DdgiProbeChange {
    let widestReach = max(ddgiMarkReach(entry.before), ddgiMarkReach(entry.after));
    let before = ddgiMarkIrradianceVectors(entry.before, position, widestReach);
    let after = ddgiMarkIrradianceVectors(entry.after, position, widestReach);
    // Per channel, as vectors: a light that keeps its distance but moves to
    // the other side of the probe changes the vector and not its length, and
    // a colour change at equal brightness changes a channel and not the
    // luminance; a luminance difference would miss both.
    let change = vec3f(length(after[0] - before[0]), length(after[1] - before[1]), length(after[2] - before[2]));
    // Visibility toward wherever the light is lit: the larger of the two sides.
    let visibility = max(ddgiMarkLightVisibility(entry.before, probe, position), ddgiMarkLightVisibility(entry.after, probe, position));
    let relative = ddgi.lightChangeScale * change / max(mean, vec3f(DDGI_MARK_DARK_IRRADIANCE)) * max(visibility, DDGI_MARK_VISIBILITY_FLOOR);
    // A darkening is measured against the light that is left: the tolerance
    // is a share of the new light, and a light halved leaves an error of 100%
    // of it, not 50% (T2.4b). A brightening stays against the old light, so
    // both directions are cut at least by the size of the change.
    let darker = vec3<bool>(length(after[0]) < length(before[0]), length(after[1]) < length(before[1]), length(after[2]) < length(before[2]));
    let cut = select(relative, relative / max(vec3f(1.0) - relative, vec3f(DDGI_MARK_SMALLEST_REMAINDER)), darker);
    // Against the new light a brightening by r is r / (1 + r): a lamp switched
    // on next to a dark probe is a 100% error, which the bounces carry in a
    // known number of updates, however dark the probe was.
    let againstNew = select(relative / (vec3f(1.0) + relative), cut, darker);
    return DdgiProbeChange(max(cut.r, max(cut.g, cut.b)), max(againstNew.r, max(againstNew.g, againstNew.b)));
}

// Visibility of a local light's position from the probe; 0 for a side that
// isn't lit (a light created or destroyed this frame).
fn ddgiMarkLightVisibility(light: DdgiMarkLight, probe: vec3i, position: vec3f) -> f32 {
    if (!any(light.intensity > vec3f(0.0))) {
        return 0.0;
    }
    let toLight = light.position - position;
    let lightDistance = length(toLight);
    return ddgiMarkVisibility(probe, toLight / max(lightDistance, 1.0e-20), lightDistance);
}

// How much open space the probe sees in a direction, 0..1: the same test at
// the distance clamp, the farthest the moments know about.
fn ddgiMarkOpenness(probe: vec3i, direction: vec3f) -> f32 {
    return ddgiMarkVisibility(probe, direction, ddgi.distanceClamp);
}

// A global change's share at one probe (the file comment).
fn ddgiMarkGlobalChange(entry: DdgiMarkEntry, probe: vec3i) -> f32 {
    if (entry.kind == DDGI_MARK_DIRECTIONAL_LIGHT) {
        // Toward the light: against the way it travels, old and new.
        let openness = max(ddgiMarkOpenness(probe, -entry.before.direction), ddgiMarkOpenness(probe, -entry.after.direction));
        return entry.globalChange * (DDGI_OPENNESS_FLOOR + (1.0 - DDGI_OPENNESS_FLOOR) * openness);
    }
    if (entry.kind == DDGI_MARK_ENVIRONMENT) {
        let skyChange = ddgiMarkSkyChange();
        if (!(skyChange > 0.0)) {
            return 0.0;
        }
        // The sky can come from anywhere: the mean over the six axis directions.
        var openness = 0.0;
        for (var axis = 0u; axis < 6u; axis++) {
            var direction = vec3f(0.0);
            direction[axis % 3u] = select(1.0, -1.0, axis >= 3u);
            openness += ddgiMarkOpenness(probe, direction);
        }
        return entry.globalChange * skyChange * (DDGI_OPENNESS_FLOOR + (1.0 - DDGI_OPENNESS_FLOOR) * openness / 6.0);
    }
    return entry.globalChange;
}

// How much the sky changed since the field last took a sky change
// (m2-lights.md §4.2): per channel, the change of its band-0 and band-1
// radiance SH, |Δc₀| + |Δ(c₁, c₂, c₃)|, relative to its mean c₀. Band 0 is
// the sky's brightness, band 1 which way its light comes from (the bright
// side following the sun); bands 0-1 carry nearly all of what a probe's
// irradiance sees of a smooth sky. Where the channel got darker, against
// what is left, as for the lights (T2.4b); a channel that was black and
// isn't any more is a full replacement (DDGI_MARK_LARGEST_CHANGE).
fn ddgiMarkSkyChange() -> f32 {
    let before0 = giSkyRadianceShBefore(0u);
    let now0 = giSkyRadianceShNow(0u);
    var difference = abs(now0 - before0);
    for (var channel = 0u; channel < 3u; channel++) {
        let before1 = vec3f(giSkyRadianceShBefore(1u)[channel], giSkyRadianceShBefore(2u)[channel], giSkyRadianceShBefore(3u)[channel]);
        let now1 = vec3f(giSkyRadianceShNow(1u)[channel], giSkyRadianceShNow(2u)[channel], giSkyRadianceShNow(3u)[channel]);
        difference[channel] += length(now1 - before1);
    }
    let darker = now0 < before0;
    let against = select(before0, max(now0, before0 * DDGI_MARK_SMALLEST_REMAINDER), darker);
    // A channel black before and after has no light to change; one black only before is new light.
    let relative = select(select(vec3f(0.0), vec3f(DDGI_MARK_LARGEST_CHANGE), difference > vec3f(0.0)), difference / against, against > vec3f(0.0));
    return min(max(relative.r, max(relative.g, relative.b)), DDGI_MARK_LARGEST_CHANGE);
}

// How a change is served at one probe (ddgiServing): the updates it is
// promised, the share of its change its urgency is, and whether it waits for
// its keys (a fine probe away from the view on the key-probe path).
struct DdgiServing {
    promised: u32,
    urgencyShare: f32,
    awaiting: bool,
}

// Adds r to the probe's record: pendingChange += r (a compare-and-swap loop,
// WGSL has no float atomics), urgency = max(urgency, pendingChange times its
// share) (r and the sums are never negative, and non-negative floats order
// like their bits), the marked flag, and the awaiting flag for a fine probe
// that waits for its keys. Once the change adds up to more than the
// tolerance, the probe is owed its promised updates at priority (the GPU
// scheduler keeps the promise; a smaller change cuts nothing, so it isn't
// worth the budget).
fn ddgiMarkProbe(probeIndex: u32, change: f32, serving: DdgiServing) {
    let base = probeIndex * DDGI_HISTORY_WORDS;
    var old = atomicLoad(&ddgiProbeHistoryWords[base + DDGI_HISTORY_PENDING_CHANGE]);
    var pending = bitcast<f32>(old) + change;
    loop {
        let swapped = atomicCompareExchangeWeak(&ddgiProbeHistoryWords[base + DDGI_HISTORY_PENDING_CHANGE], old, bitcast<u32>(pending));
        if (swapped.exchanged) {
            break;
        }
        old = swapped.old_value;
        pending = bitcast<f32>(old) + change;
    }
    atomicMax(&ddgiProbeHistoryWords[base + DDGI_HISTORY_URGENCY], bitcast<u32>(pending * serving.urgencyShare));
    let flagsBefore = atomicOr(&ddgiProbeHistoryWords[base + DDGI_HISTORY_SCHEDULE_AND_FLAGS], DDGI_FLAG_MARKED | select(0u, DDGI_FLAG_AWAITING_CHANGE, serving.awaiting));
    // The frame it started waiting for its keys, for the scheduler's bound on
    // the wait (KEY_WAIT_FRAMES). Only the thread whose atomicOr set the flag
    // writes it: a change that keeps going doesn't restart the wait.
    if (serving.awaiting && (flagsBefore & DDGI_FLAG_AWAITING_CHANGE) == 0u) {
        atomicStore(&ddgiProbeHistoryWords[base + DDGI_HISTORY_AWAITING_SINCE], ddgi.frame);
    }
    if (pending > ddgi.changeTolerance) {
        ddgiOweUpdates(base, serving.promised);
        atomicOr(&ddgiProbeHistoryWords[base + DDGI_HISTORY_SCHEDULE_AND_FLAGS], DDGI_FLAG_TAKING_CHANGE);
    }
}

// owed = max(owed, promised), in bits 16-23 of the updates word, whose low
// bits (k) other threads don't touch in this dispatch: a compare-and-swap
// loop, because WGSL has no atomic on part of a word.
fn ddgiOweUpdates(base: u32, promised: u32) {
    var old = atomicLoad(&ddgiProbeHistoryWords[base + DDGI_HISTORY_UPDATES]);
    loop {
        let owed = (old >> DDGI_OWED_SHIFT) & DDGI_OWED_MASK;
        if (owed >= promised) {
            break;
        }
        let next = (old & ~(DDGI_OWED_MASK << DDGI_OWED_SHIFT)) | (promised << DDGI_OWED_SHIFT);
        let swapped = atomicCompareExchangeWeak(&ddgiProbeHistoryWords[base + DDGI_HISTORY_UPDATES], old, next);
        if (swapped.exchanged) {
            break;
        }
        old = swapped.old_value;
    }
}

// Whole updates, 1..255 (the owed count's 8 bits).
fn ddgiWholeUpdates(updates: f32) -> u32 {
    return clamp(u32(round(updates)), 1u, DDGI_OWED_MASK);
}

// How a change is served at the probe (m2-lights.md §4.5, §6.4):
// - on the key-probe path (keyProbes, this frame): a key owes K updates, or
//   as many as the bounces need (ddgiNeededUpdates) when that is more, at
//   keyProbeBoost times the urgency, so the keys go first; away from the
//   view's core (camera weight under 0.5) it owes at most keyOwedUpdates
//   (the full count when every key's fits in the response window, the CPU
//   decides). Every fine probe, near the view or not (T2.4d), owes
//   fineOwedUpdates at keyResidualShare of the urgency and waits for its
//   keys: their updates bring it the change through ddgi/propagate, and it
//   is traced itself only once they are done (ddgi/schedule-count), so its
//   own update reads a field that has taken the change in. *Why near fine
//   probes too:* traced first, they spent their updates while the room they
//   bounce off still held the old light (the furnished room's view was 23%
//   off at 0.5 s; PROGRESS 2026-11-06, T2.6a and T2.4d);
// - otherwise near the view (camera weight 0.5 or more): the full count at
//   full urgency; away from it, after a global change on a big volume, "far
//   probes owe 2" (farOwedUpdates is K when that rule is off this frame),
//   left noisier and later for it; after a local change, the full count.
fn ddgiServing(entry: DdgiMarkEntry, probe: vec3i, againstNew: f32) -> DdgiServing {
    let full = max(ddgiWholeUpdates(ddgi.changeUpdates), ddgiNeededUpdates(againstNew));
    let near = ddgiCameraWeight(probe) >= DDGI_NEAR_CAMERA_WEIGHT;
    if (ddgi.keyProbes != 0u) {
        if (ddgiIsKeyProbe(probe)) {
            let promised = select(min(full, ddgiWholeUpdates(ddgi.keyOwedUpdates)), full, near);
            return DdgiServing(promised, ddgi.keyProbeBoost, false);
        }
        return DdgiServing(ddgiWholeUpdates(ddgi.fineOwedUpdates), ddgi.keyResidualShare, true);
    }
    // A geometry change's far set is local too: the full count, like a light's.
    if (entry.kind == DDGI_MARK_LOCAL_LIGHT || entry.kind == DDGI_MARK_GEOMETRY || near) {
        return DdgiServing(full, 1.0, false);
    }
    return DdgiServing(min(full, ddgiWholeUpdates(ddgi.farOwedUpdates)), 1.0, false);
}

// The updates a change needs at best (T2.4b): even an update that keeps
// nothing of the old value (h = 0) bounces its estimate off the field, which
// still holds the old light, so the error against the new light shrinks by
// rho (changeBounceShare) an update at most. Within the tolerance after
// ln(epsilon / error) / ln(rho) of them. On two-room (rho about 0.8) a light
// halved needs 14, not K = 8.
fn ddgiNeededUpdates(againstNew: f32) -> u32 {
    let tolerance = ddgi.changeTolerance;
    if (!(againstNew > tolerance)) {
        return 0u;
    }
    let bounce = clamp(ddgi.changeBounceShare, DDGI_MARK_SMALLEST_BOUNCE_SHARE, 1.0 - DDGI_MARK_SMALLEST_BOUNCE_SHARE);
    return min(u32(ceil(log(tolerance / againstNew) / log(bounce))), DDGI_OWED_MASK);
}

// The updates a change of r promises a probe that is traced itself: K, or as many as the bounces need.
fn ddgiFullUpdates(againstNew: f32) -> u32 {
    return max(ddgiWholeUpdates(ddgi.changeUpdates), ddgiNeededUpdates(againstNew));
}

// Where a ray from 'origin' along 'direction' enters a box: 0 when it starts
// inside, a large distance when it misses (the slab test).
fn ddgiRayBoxEntry(origin: vec3f, direction: vec3f, boxMin: vec3f, boxMax: vec3f) -> f32 {
    let inverse = 1.0 / select(direction, vec3f(1.0e-12), abs(direction) < vec3f(1.0e-12));
    let toMin = (boxMin - origin) * inverse;
    let toMax = (boxMax - origin) * inverse;
    let near = max(max(min(toMin.x, toMax.x), min(toMin.y, toMax.y)), min(toMin.z, toMax.z));
    let far = min(min(max(toMin.x, toMax.x), max(toMin.y, toMax.y)), max(toMin.z, toMax.z));
    return select(3.0e38, max(near, 0.0), far >= max(near, 0.0));
}

// Whether the probe can see the region: its stored mean distance toward the
// box's centre reaches where that direction enters the box, less half a
// spacing. The stored distances stop at distanceClamp, so past it "nothing
// nearer than the clamp" is the most the moments can say, and that counts.
// 'direction' is in world space; the tile is in the volume's frame (DV-09).
fn ddgiMarkSeesRegion(probe: vec3i, direction: vec3f, entryDistance: f32, smallestSpacing: f32) -> bool {
    let volume = ddgiUniformVolume();
    let scale = ddgiAtlasScale(volume, volume.distanceTexels);
    let tile = ddgiProbeTile(volume, probe);
    let uv = ddgiTileUv(ddgiTileTexel(ddgiDirectionToVolume(volume, direction), volume.distanceTexels), tile, scale);
    let meanDistance = textureSampleLevel(ddgiDistanceAtlas, ddgiAtlasSampler, uv, tile.layer, 0.0).x;
    return meanDistance >= min(entryDistance, ddgi.distanceClamp) - DDGI_FAR_SET_DISTANCE_SLACK_SPACINGS * smallestSpacing;
}

// Whether the probe's latest blended update saw the object (its mover mask has the object's bit).
fn ddgiMarkSawMover(probeIndex: u32, moverBit: u32) -> bool {
    let mask = atomicLoad(&ddgiProbeHistoryWords[probeIndex * DDGI_HISTORY_WORDS + DDGI_HISTORY_MOVER_MASK]);
    return (mask & moverBit) != 0u;
}

// Whether a point lies within 'spacings' probe spacings of an entry's region
// (per world axis; a turned volume's cell measured by the world box it spans, DV-09).
fn ddgiNearRegion(position: vec3f, geometry: DdgiMarkGeometry, spacings: f32) -> bool {
    let margin = spacings * ddgiWorldCellExtent(ddgiUniformVolume());
    return all(position >= geometry.regionMin - margin) && all(position <= geometry.regionMax + margin);
}

// Wakes a probe (the file comment): awake until WAKE_FRAMES from now, and,
// when it is off for "no surface nearby", owed its way back into shading at
// once. Probes off inside geometry aren't woken: no point inside a solid is
// shaded. Every thread that wakes a probe in a frame stores the same frame,
// later than any stored before, so a plain atomic store will do; 0 means
// "not awake", so a wake that lands on frame 0 (the counter wrapping) takes 1.
fn ddgiWakeProbe(probeIndex: u32, state: u32) {
    let base = probeIndex * DDGI_HISTORY_WORDS;
    let until = ddgi.frame + DDGI_WAKE_FRAMES;
    atomicStore(&ddgiProbeHistoryWords[base + DDGI_HISTORY_WAKE_UNTIL], select(until, 1u, until == 0u));
    if (state == DDGI_STATE_OFF_NO_SURFACE_NEARBY) {
        ddgiOweUpdates(base, DDGI_WAKE_OWED_UPDATES);
        // A whole change's urgency (r = 1) at the freed probes' share; non-negative floats order like their bits.
        atomicMax(&ddgiProbeHistoryWords[base + DDGI_HISTORY_URGENCY], bitcast<u32>(DDGI_FREED_PROBE_URGENCY_SHARE));
    }
}

// A receiver entry at one probe: wakes it when it is within WAKE_SPACINGS of
// the receiver's box (the probe box covers that by grid index; this checks
// where relocation put it). Marks no change, so it returns 0.
fn ddgiMarkReceiver(entry: DdgiMarkEntry, probe: vec3i, probeIndex: u32, data: DdgiProbeData) -> f32 {
    if (ddgiNearRegion(ddgiProbePosition(probe, data.offset), entry.geometry, DDGI_WAKE_SPACINGS)) {
        ddgiWakeProbe(probeIndex, data.state);
    }
    return 0.0;
}

// A geometry entry's mark at one probe (the file comment): returns the change
// it marked, 0 for none. Off probes count in the near set (the change may
// free them); probes not updated yet never do (their first update starts
// from nothing anyway). For a move or a pose, probes within WAKE_SPACINGS are
// woken first, in any state, so one that warms or comes back on stays on
// while the object is near. Not for a whole change (an object created,
// destroyed, shown or hidden): a scene's first frame creates everything, and
// a room's box would wake every probe in it for WAKE_FRAMES, its warm-up and
// calibration included; probes near the surfaces of a new object come on by
// classification anyway.
fn ddgiMarkGeometry(entry: DdgiMarkEntry, probe: vec3i, probeIndex: u32, data: DdgiProbeData) -> f32 {
    let geometry = entry.geometry;
    let spacing = ddgiUniformVolume().spacing;
    let smallestSpacing = min(spacing.x, min(spacing.y, spacing.z));
    let position = ddgiProbePosition(probe, data.offset);
    if (geometry.moved > 0.0 && ddgiNearRegion(position, geometry, DDGI_WAKE_SPACINGS)) {
        ddgiWakeProbe(probeIndex, data.state);
    }
    // How much of a whole change the move is: a drag that moves a little every frame marks a little every frame.
    let moveShare = select(min(1.0, geometry.moved / smallestSpacing), 1.0, geometry.moved < 0.0);
    if (!(moveShare > 0.0) || data.state == DDGI_STATE_NOT_UPDATED_YET) {
        return 0.0;
    }
    if (ddgiNearRegion(position, geometry, DDGI_NEAR_SET_SPACINGS)) {
        let urgencyShare = select(1.0, DDGI_FREED_PROBE_URGENCY_SHARE, ddgiIsOff(data.state));
        ddgiMarkProbe(probeIndex, moveShare, DdgiServing(ddgiFullUpdates(moveShare), urgencyShare, false));
        return moveShare;
    }
    if (data.state != DDGI_STATE_ACTIVE) {
        return 0.0;
    }
    // The probe box covers the reach by grid index; this checks the probe where relocation put it.
    let farMargin = DDGI_FAR_SET_SPACINGS * ddgiWorldCellExtent(ddgiUniformVolume());
    if (any(position < geometry.regionMin - farMargin) || any(position > geometry.regionMax + farMargin)) {
        return 0.0;
    }
    let toCentre = 0.5 * (geometry.regionMin + geometry.regionMax) - position;
    let distance = max(length(toCentre), 1.0e-6);
    let direction = toCentre / distance;
    let entryDistance = ddgiRayBoxEntry(position, direction, geometry.regionMin, geometry.regionMax);
    // An object that gives off light changes the light at probes that can't
    // see it too, through the surfaces it lights: an emissive panel that is a
    // room's only light changes every probe in the room. So its far set is
    // every active probe in reach, as a light's is; the visibility test is
    // for objects that only block or bounce light (T3.4: with the test, an
    // unfolded emissive panel left 392 of 1,434 probes unmarked, 66% off on
    // average, and the room 6-15% under rest for good).
    let emitter = (entry.flags & DDGI_MARK_FLAG_EMITTER) != 0u;
    let seen = emitter || ddgiMarkSeesRegion(probe, direction, entryDistance, smallestSpacing) || (geometry.moverBit != 0u && ddgiMarkSawMover(probeIndex, geometry.moverBit));
    if (!seen) {
        return 0.0;
    }
    // The share of the probe's view the object covers: the box's faces that
    // face the probe, each by how squarely (a box's area seen from a
    // direction), over the distance squared. Then times how much brighter the
    // light around the object is than the probe's own, as a share of
    // Omega_ref, capped at a whole change (FAR_SET_REFERENCE_SOLID_ANGLE in
    // mark-table.ts says why).
    let size = geometry.regionMax - geometry.regionMin;
    let projectedArea = abs(direction.x) * size.y * size.z + abs(direction.y) * size.x * size.z + abs(direction.z) * size.x * size.y;
    let solidAngle = projectedArea / (distance * distance);
    let contrast = max(1.0, ddgiRegionBrightness(geometry) / max(ddgiBrightness(ddgiMarkStoredMean(probeIndex)), DDGI_MARK_DARK_IRRADIANCE));
    let change = min(1.0, solidAngle / DDGI_FAR_SET_REFERENCE_SOLID_ANGLE * contrast) * moveShare;
    ddgiMarkProbe(probeIndex, change, ddgiServing(entry, probe, change));
    return change;
}

// A stored mean's brightness: its channels added up.
fn ddgiBrightness(mean: vec3f) -> f32 {
    return mean.r + mean.g + mean.b;
}

// How bright the light around a region is (the far set's contrast): the
// brightest stored mean among the active probes within
// FAR_SET_CONTRAST_SPACINGS of the region's centre. The brightest, because
// the probe at the centre may be inside the object and those beside it may
// be in its shadow; a doorway's probes are lit from the room beyond. 0 when
// none is active (then the contrast is 1).
fn ddgiRegionBrightness(geometry: DdgiMarkGeometry) -> f32 {
    let volume = ddgiUniformVolume();
    let counts = vec3i(ddgiProbeCount());
    // The region's centre in window probes, along the volume's own axes (DV-09).
    let centre = ddgiDirectionToVolume(volume, 0.5 * (geometry.regionMin + geometry.regionMax) - volume.origin) / volume.spacing;
    let first = max(vec3i(ceil(centre - DDGI_FAR_SET_CONTRAST_SPACINGS)), vec3i(0));
    let last = min(vec3i(floor(centre + DDGI_FAR_SET_CONTRAST_SPACINGS)), counts - 1);
    var brightest = 0.0;
    for (var y = first.y; y <= last.y; y++) {
        for (var z = first.z; z <= last.z; z++) {
            for (var x = first.x; x <= last.x; x++) {
                // The loop runs over window probes (positions); a camera-following volume keeps each in a wrapping slot,
                // which is where its probe data and history are.
                let neighbour = ddgiProbeSlot(volume, vec3i(x, y, z));
                if (ddgiReadProbeData(ddgiProbeData, volume, neighbour).state != DDGI_STATE_ACTIVE) {
                    continue;
                }
                let neighbourIndex = u32(neighbour.x) + u32(counts.x) * (u32(neighbour.z) + u32(counts.z) * u32(neighbour.y));
                brightest = max(brightest, ddgiBrightness(ddgiMarkStoredMean(neighbourIndex)));
            }
        }
    }
    return brightest;
}

// The probe's stored mean irradiance (written by ddgi/blend).
fn ddgiMarkStoredMean(probeIndex: u32) -> vec3f {
    let base = probeIndex * DDGI_HISTORY_WORDS;
    let redGreen = unpack2x16float(atomicLoad(&ddgiProbeHistoryWords[base + DDGI_HISTORY_MEAN_RED_GREEN]));
    let blue = unpack2x16float(atomicLoad(&ddgiProbeHistoryWords[base + DDGI_HISTORY_MEAN_BLUE_NOISE])).x;
    return vec3f(redGreen, blue);
}

// One thread's mark: the change at its probe for its entry, or 0 when it has
// none (past the end, a probe that is off or new, or no change there).
fn ddgiMarkThread(thread: u32) -> f32 {
    if (thread >= ddgiMarkTable.threadCount) {
        return 0.0;
    }
    let entry = ddgiMarkTable.entries[ddgiMarkEntryOf(thread)];
    let local = thread - entry.firstThread;
    let inBox = vec3u(local % entry.boxSize.x, local / (entry.boxSize.x * entry.boxSize.z), (local / entry.boxSize.x) % entry.boxSize.z);
    // The table's boxes are in window probes (mark-table.ts); a camera-following volume keeps each in a wrapping slot.
    let probe = ddgiProbeSlot(ddgiUniformVolume(), vec3i(entry.boxMin + inBox));
    let probeIndex = ddgiProbeIndex(probe);
    let data = ddgiReadProbeData(ddgiProbeData, ddgiUniformVolume(), probe);
    if (entry.kind == DDGI_MARK_GEOMETRY) {
        return ddgiMarkGeometry(entry, probe, probeIndex, data);
    }
    if (entry.kind == DDGI_MARK_RECEIVER) {
        return ddgiMarkReceiver(entry, probe, probeIndex, data);
    }
    if (data.state != DDGI_STATE_ACTIVE) {
        return 0.0;
    }

    var change = DdgiProbeChange(0.0, 0.0);
    if (entry.kind == DDGI_MARK_LOCAL_LIGHT) {
        change = ddgiMarkLocalChange(entry, probe, ddgiProbePosition(probe, data.offset), ddgiMarkStoredMean(probeIndex));
    } else {
        // The CPU's r is already against the new light where the light got weaker (mark-table.ts).
        let global = ddgiMarkGlobalChange(entry, probe);
        change = DdgiProbeChange(global, global);
    }
    if (!(change.change > 0.0)) {
        return 0.0;
    }
    ddgiMarkProbe(probeIndex, change.change, ddgiServing(entry, probe, change.againstNew));
    return change.change;
}

@compute @workgroup_size(DDGI_MARK_WORKGROUP_SIZE)
fn ddgiMark(
    @builtin(workgroup_id) group: vec3u,
    @builtin(num_workgroups) groups: vec3u,
    @builtin(local_invocation_index) localThread: u32,
) {
    // Dispatches past 65,535 workgroups use two dimensions.
    let thread = (group.x + group.y * groups.x) * DDGI_MARK_WORKGROUP_SIZE + localThread;
    let change = ddgiMarkThread(thread);
    ddgiCountMarks(change);
}

// The change clock (T2.4c, m2-lights.md §4.5): adds this frame's largest
// change to the volume's clock, in fixed point, wrapping modulo 2^32; at
// least one unit for any change, so a frame with a change always moves it.
// One thread, after the mark.
@compute @workgroup_size(1)
fn ddgiAdvanceChangeClock() {
    let largest = bitcast<f32>(atomicLoad(&ddgiCensus[DDGI_CENSUS_LARGEST_CHANGE]));
    if (largest > 0.0) {
        atomicAdd(&ddgiCensus[DDGI_CENSUS_CHANGE_CLOCK], u32(ceil(largest * DDGI_CHANGE_CLOCK_UNITS)));
    }
}
`;
}
