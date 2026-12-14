/**
 * WGSL shared by DDGI's kernels (`ddgi/trace`, `ddgi/blend`, `ddgi/write`,
 * `ddgi/census`, `ddgi/mark`, `ddgi/schedule-*`): the sampling function and
 * its constants, the uniform block, probe indexing, the camera weight, ray
 * directions and random numbers. Every kernel
 * includes it once; none of it binds anything. Built for one atlas packing,
 * as the sampling code is (`ddgiSampleWgsl`).
 */

import { IRRADIANCE_10BIT_STEPS, IRRADIANCE_ENCODING_GAMMA, PROBE_HISTORY_FLAG, PROBE_HISTORY_QUIET_RUN, UPDATE_LIST_NO_PROBE } from '../layout.ts';
import { FIXED_RAYS, MAX_RAYS_PER_PROBE, OUT_OF_VIEW_WEIGHT, RESTING_QUIET_UPDATES } from '../settings.ts';
import type { AtlasPacking } from '../volumes.ts';
import { ddgiSampleWgsl } from './sample.ts';

/** `DdgiUniforms`; its byte layout is `UNIFORM_WORD` in layout.ts (checked by a unit test). */
export function ddgiCommonWgsl(atlasPacking: AtlasPacking): string {
    return /* wgsl */ `
${ddgiSampleWgsl(atlasPacking)}
// ---- DDGI common (techniques/ddgi) -----------------------------------------------------

struct DdgiUniforms {
    // The four vec4f parameters of ddgiSampleIrradiance, exactly as a renderer
    // passes them; read them through ddgiUniformVolume() (named fields).
    volumeOrigin: vec4f,
    volumeSpacing: vec4f,
    volumeCounts: vec4f,
    volumeTexels: vec4f,
    // This frame's rotation of the blended rays.
    rayRotation: mat3x3f,
    // Blending (phase C).
    hysteresis: f32,
    irradianceChangeThreshold: f32,
    maxBrightnessChange: f32,
    distanceSharpness: f32,
    // Rays.
    maxRayDistance: f32,
    distanceClamp: f32,       // distances in the distance atlas never exceed this
    bounceEnergy: f32,
    // Classification and relocation (phase B).
    minFrontFaceDistance: f32,
    relocation: u32,          // 0 or 1
    classification: u32,      // 0 or 1
    // This frame.
    raysPerProbe: u32,
    updateCount: u32,         // probes in the update list
    frame: u32,
    // Hysteresis that knows the time between a probe's updates (phase C;
    // docs/internal/design/ddgi.md). The clock is the technique's own, in seconds.
    adaptiveHysteresis: u32,  // 0: every update keeps 'hysteresis'
    clockSeconds: f32,
    inverseMemorySeconds: f32, // 1 / tau; 0 never forgets
    maxHistorySamples: f32,   // n_max
    updatesPerSample: f32,    // a: n is at most (blended updates) / a during the ramp; 1 = a plain mean
    rampUpdates: f32,         // K: the ramp lasts a probe's first K blended updates
    // Change-driven history (docs/internal/design/m2-lights.md §4.1, §4.2): ddgi/mark
    // and the cut in ddgi/blend.
    changeDrivenHistory: u32, // 0: no cut, the M1 rule alone
    changeTolerance: f32,     // epsilon: what a changed probe's history is cut for
    changeUpdates: f32,       // K: updates a changed probe is expected to get soon
    lightChangeScale: f32,    // the share of a light's change at a probe the probe is taken to see
    // The GPU scheduler (docs/internal/design/m2-lights.md §4.3, §4.6, §6.4).
    feedback: u32,            // 0: the feedback rule is off
    priorityCount: u32,       // P: at most this many probes of the list go to probes owed updates
    scrambleStride: u32,      // the round robin's order: order[i] = (i * stride) mod probe count
    farOwedUpdates: f32,      // updates far probes owe after a global change this frame (K when the rule is off)
    cameraFalloffDistance: f32, // the camera weight's falloff: 4 spacings
    cameraPosition: vec4f,    // xyz: the camera; w: how far outside the frustum still counts as in view
    // The view's planes, xyz pointing inwards and normalised, w the offset:
    // a point p is inside when dot(xyz, p) + w >= 0 for all six.
    frustumLeft: vec4f,
    frustumRight: vec4f,
    frustumBottom: vec4f,
    frustumTop: vec4f,
    frustumNear: vec4f,
    frustumFar: vec4f,
    // The share of a probe's light taken to come back through the field (rho), for the cut (ddgi/blend).
    changeBounceShare: f32,
    // Key probes and propagation (T2.4c, docs/internal/design/m2-lights.md §4.5).
    keyProbes: u32,           // 1: changes marked this frame take the key-probe path (the setting, on a volume too big for every probe's K updates)
    keyProbeBoost: f32,       // a marked key's urgency is its change times this
    keyResidualShare: f32,    // a fine probe waiting for its keys: urgency share, and the least of its change its own update is cut for
    keyOwedUpdates: f32,      // updates a key away from the view's core owes
    fineOwedUpdates: f32,     // updates a fine probe waiting for its keys owes
    propagation: u32,         // 1: keys taking in a change pass it to their fine neighbours (ddgi/blend, ddgi/propagate)
    holdFineProbes: u32,      // the test mode (settings.holdFineProbes): fine probes waiting for their keys are not blended
    // The sun layer (T2.6b): the sun's colour x intensity (rgb; w unused), what
    // one unit of its white-reference layer stands for. ddgi/blend weighs that
    // layer by it in the probe's mean, so the mean is the probe's real light.
    sunLight: vec4f,
    // Several volumes (m3-moving.md §4.1, volumes.ts): each is updated with
    // uniforms of its own, and its probes' points are listed from here on in
    // the points debug view (the volumes' probes one after another). With the
    // tile pool it is also the volume's first tile slot (ddgiAtlasTile).
    probeBase: u32,
    // RTXGI's back-face rule (settings.backFaceRayThreshold, ddgi/blend): back-face
    // rays are left out of the irradiance average, and an update whose blended
    // rays hit back faces at least this share of the time isn't blended.
    // Negative: the rule is off and back-face rays are black samples.
    backFaceRayThreshold: f32,
    // The camera-following volume (m3-moving.md §4.2, scroll.ts): xyz the
    // lattice coordinates of its window's first probe, whose world position
    // is volumeOrigin (whole numbers; 0 for a fixed volume); w the irradiance
    // atlas's range (DdgiVolume.irradianceRange: 0 for half floats holding E),
    // as the volume table's window texel has them.
    volumeWindow: vec4f,
    // Resting probes (DV-02, issue #16; RESTING_* in settings.ts), in frames.
    restRecheckFrames: u32,   // a resting probe is listed again once this many frames have passed since it was last listed; 0: no probe rests this frame
    restQuietFrames: u32,     // a quiet run must span this many frames before its probe rests
    restartQuietRuns: u32,    // 1: the scene reported a change this frame, so ddgi/schedule-count starts every probe's quiet run again
    restWokenHoldFrames: u32, // a probe the feedback rule woke starts no quiet run for this many frames
    // The volume's turn from its own frame into world space, a unit
    // quaternion (x, y, z, w) about volumeOrigin (DV-09, volume-frame.ts);
    // (0, 0, 0, 1) for an axis-aligned volume. As the table's rotation texel.
    volumeRotation: vec4f,
}

const DDGI_MAX_RAYS: u32 = ${MAX_RAYS_PER_PROBE}u;
// The first rays of every probe: fixed directions, never rotated or blended;
// they feed classification and relocation (phase B in ddgi/blend). Set
// aside only while relocation or classification is on (ddgiSetAsideRays).
const DDGI_FIXED_RAYS: u32 = ${FIXED_RAYS}u;
// 1 / golden ratio, for spherical Fibonacci points.
const DDGI_GOLDEN_FRACTION: f32 = 0.618033988749895;
const DDGI_TWO_PI: f32 = 6.28318530717959;
// The 10-bit irradiance encoding (IRRADIANCE_ENCODING_GAMMA, IRRADIANCE_10BIT_STEPS in layout.ts).
const DDGI_IRRADIANCE_ENCODING_GAMMA: f32 = ${IRRADIANCE_ENCODING_GAMMA}.0;
const DDGI_IRRADIANCE_10BIT_STEPS: f32 = ${IRRADIANCE_10BIT_STEPS}.0;
// An update-list entry that holds no probe (UPDATE_LIST_NO_PROBE in layout.ts):
// the entries after the list's last when the round robin passed resting
// probes over. Every kernel that reads the list returns on it.
const DDGI_NO_PROBE: u32 = ${UPDATE_LIST_NO_PROBE}u;
// Resting probes (ddgiProbeRests): the quiet updates a probe needs in a row,
// and the flags that keep it awake whatever its quiet run (marked, awaiting a
// change, taking one in, waiting for its keys; PROBE_HISTORY_FLAG in layout.ts).
const DDGI_RESTING_QUIET_UPDATES: u32 = ${RESTING_QUIET_UPDATES}u;
const DDGI_REST_BLOCKING_FLAGS: u32 = ${PROBE_HISTORY_FLAG.marked | PROBE_HISTORY_FLAG.awaitingChange | PROBE_HISTORY_FLAG.takingChange | PROBE_HISTORY_FLAG.waitingForKeys}u;
// The history's quietRun word (PROBE_HISTORY_QUIET_RUN in layout.ts): the
// run's quiet updates in the low half, the stored light it began with in the high.
const DDGI_QUIET_COUNT_MASK: u32 = ${PROBE_HISTORY_QUIET_RUN.countMask}u;
const DDGI_QUIET_START_LIGHT_SHIFT: u32 = ${PROBE_HISTORY_QUIET_RUN.startLightShift}u;

// Whether a probe rests this frame (DV-02, issue #16; RESTING_* in
// settings.ts), from its history record: nothing owed, no change marked or
// being taken in, not woken, and a quiet run of at least
// DDGI_RESTING_QUIET_UPDATES updates spanning at least restQuietFrames
// (a run whose start lies ahead, as the feedback rule sets it, spans none).
// The blend starts a run again when the probe's light moved by more than
// RESTING_SETTLED_SHARE since it began (ddgiNextQuietRun), so a run that
// spans the quiet time is one over which the light has settled.
// The round robin passes a resting probe over until restRecheckFrames have
// passed since it was last listed (ddgi/schedule-fill), and its re-check
// keeps the history length it rested with (ddgi/blend). The scheduler and the
// blend both ask this of the same record in the same frame (nothing writes
// the record between them), so they agree on which updates are re-checks.
fn ddgiProbeRests(owed: u32, flags: u32, pendingChange: f32, wakeUntil: u32, quietRun: u32, quietSinceFrame: u32) -> bool {
    if (ddgi.restRecheckFrames == 0u) {
        return false;
    }
    if (owed != 0u || (flags & DDGI_REST_BLOCKING_FLAGS) != 0u || pendingChange > 0.0 || wakeUntil != 0u) {
        return false;
    }
    // Frames compare modulo 2^32, as the frame counter wraps: signed, so a start ahead spans less than 0.
    let quietUpdates = quietRun & DDGI_QUIET_COUNT_MASK;
    return quietUpdates >= DDGI_RESTING_QUIET_UPDATES && bitcast<i32>(ddgi.frame - quietSinceFrame) >= i32(ddgi.restQuietFrames);
}

// This volume. The kernels never read its valid extent (only sampling's
// coverage does, through the volume table), so the whole window stands in.
fn ddgiUniformVolume() -> DdgiVolume {
    let volume = ddgiVolume(ddgi.volumeOrigin, ddgi.volumeSpacing, ddgi.volumeCounts, ddgi.volumeTexels);
    let window = vec3i(round(ddgi.volumeWindow.xyz));
    var placed = ddgiVolumeInWindow(volume, window, vec3f(window), vec3f(window + volume.counts - 1), volume.fade);
    placed.irradianceRange = ddgiIrradianceRange();
    placed.rotation = ddgi.volumeRotation;
    placed.probeBase = i32(ddgi.probeBase);
    return placed;
}

// ---- Writing the irradiance atlas (DV-05; wgsl/sample.ts decodes) ----

// How this technique's irradiance atlas stores E (DdgiVolume.irradianceRange):
// 0 for half floats holding E, else the 10-bit encoding's range.
fn ddgiIrradianceRange() -> f32 {
    return ddgi.volumeWindow.w;
}

// The 10-bit encoding of irradiance E, in [0, 1] before rounding:
// (E / range)^(1 / gamma), clipped at the range. pow is undefined for a
// base of 0, hence the select.
fn ddgiEncodeIrradiance(irradiance: vec3f, irradianceRange: f32) -> vec3f {
    let relative = clamp(irradiance / irradianceRange, vec3f(0.0), vec3f(1.0));
    return select(pow(relative, vec3f(1.0 / DDGI_IRRADIANCE_ENCODING_GAMMA)), vec3f(0.0), relative <= vec3f(0.0));
}

// An encoded value rounded to one of the 1023 steps a unorm channel holds,
// up or down with the probability of being nearer that way ('random' in
// [0, 1) per channel): stochastic rounding. Why: the blend reads the stored
// value back next update, and one update moves a converged texel by less
// than a step (1 - hysteresis is 0.005 when every probe updates every
// frame), so rounding to the nearest step would never move it at all: the
// furnace would stall wherever it started (measured on the RTX 3060: 1.5%
// low after 1800 frames, -0.2% with this). Stochastic rounding moves it a
// step with the right probability, so the stored value is right on average.
// The result is an exact multiple of 1 / 1023, which the store keeps as it is.
fn ddgiStochasticTenBit(encoded: vec3f, random: vec3f) -> vec3f {
    return min(floor(encoded * DDGI_IRRADIANCE_10BIT_STEPS + random), vec3f(DDGI_IRRADIANCE_10BIT_STEPS)) / DDGI_IRRADIANCE_10BIT_STEPS;
}

// The same, rounded to the nearest step: for values computed afresh each
// time from values already stored (the composed atlas), which nothing reads
// back into a blend, so they can't stall.
fn ddgiNearestTenBit(encoded: vec3f) -> vec3f {
    return round(encoded * DDGI_IRRADIANCE_10BIT_STEPS) / DDGI_IRRADIANCE_10BIT_STEPS;
}

fn ddgiProbeCount() -> vec3u {
    return vec3u(ddgiUniformVolume().counts);
}

// ---- Probes, slots and window probes ----
// A kernel's probe is its slot: where its data lives (probe index, history
// record, atlas tiles, probe-data texel). Positions and neighbours are
// worked out in window probes (wgsl/sample.ts, ddgiWindowProbe), where a
// camera-following volume's probes sit in order; a fixed volume's slot is
// its window probe.

// The probe index of a slot: x + nx * (z + nz * y), as the update list holds it.
fn ddgiProbeIndex(slot: vec3i) -> u32 {
    let counts = ddgiProbeCount();
    return u32(slot.x) + counts.x * (u32(slot.z) + counts.z * u32(slot.y));
}

// The slot of the window probe 'offset' steps from the one in 'slot' (each
// step -1, 0 or 1): neighbours wrap around the slots as the window does. The
// caller makes sure the neighbour is inside the window.
fn ddgiNeighbourSlot(slot: vec3i, offset: vec3i) -> vec3i {
    let counts = ddgiUniformVolume().counts;
    let neighbour = slot + offset;
    return select(select(neighbour, neighbour - counts, neighbour >= counts), neighbour + counts, neighbour < vec3i(0));
}

// The tiles of one of this volume's slots in the atlases every volume shares
// (volumes.ts). Kernels that work on one probe per workgroup find it once.
fn ddgiSlotTile(slot: vec3i) -> DdgiTile {
    return ddgiProbeTile(ddgiUniformVolume(), slot);
}

// Tiles across one atlas layer, the same for every volume. Irradiance layer L
// (light groups) has its tiles L times this many tiles to the right.
fn ddgiAtlasTilesAcross() -> i32 {
    return i32(ddgiUniformVolume().atlasTiles.x);
}

// Slot (x, y, z) of probe index p = x + nx * (z + nz * y).
fn ddgiProbeCoordinates(index: u32, counts: vec3u) -> vec3i {
    let x = index % counts.x;
    let z = (index / counts.x) % counts.z;
    let y = index / (counts.x * counts.z);
    return vec3i(vec3u(x, y, z));
}

// The world position of the probe in 'slot': its grid point in the window
// plus its relocation offset (stored in spacings along the volume's own
// axes), turned into world space with the volume (DV-09).
fn ddgiProbePosition(slot: vec3i, offset: vec3f) -> vec3f {
    let volume = ddgiUniformVolume();
    return ddgiVolumeOffsetToWorld(volume, (vec3f(ddgiWindowProbe(volume, slot)) + offset) * volume.spacing);
}

// Off probes trace only their fixed rays, so they can come back on when the scene changes.
fn ddgiIsOff(state: u32) -> bool {
    return state == DDGI_STATE_OFF_INSIDE_GEOMETRY || state == DDGI_STATE_OFF_NO_SURFACE_NEARBY;
}

fn ddgiTracedRays(state: u32) -> u32 {
    return select(ddgi.raysPerProbe, DDGI_FIXED_RAYS, ddgiIsOff(state));
}

// How many of a probe's first rays are fixed rays, kept out of the blend
// (DV-07, as RTXGI: DDGIGetProbeRayDirection and ProbeBlendingCS.hlsl). Only
// relocation and classification read them, so with both off there are none:
// every ray turns with the frame's rotation and is blended. With either on,
// DDGI_FIXED_RAYS.
fn ddgiSetAsideRays() -> u32 {
    return select(0u, DDGI_FIXED_RAYS, ddgi.relocation != 0u || ddgi.classification != 0u);
}

// ---- The camera weight (docs/internal/design/m2-lights.md §4.3) ----
// SPEC's response target is judged on the image, and nearby, visible probes
// are what the image shows, so the scheduler serves them first (Lumen's
// priority does the same). Used by ddgi/schedule-* and by ddgi/mark (which
// probes count as near after a global change).

// A probe outside the view counts this much less.
const DDGI_OUT_OF_VIEW_WEIGHT: f32 = ${OUT_OF_VIEW_WEIGHT};

// Inside the view's six planes, or within the margin (cameraPosition.w) of
// them: a probe up to a cell's diagonal outside still lights visible points.
fn ddgiInView(position: vec3f) -> bool {
    let margin = -ddgi.cameraPosition.w;
    let point = vec4f(position, 1.0);
    return dot(ddgi.frustumLeft, point) >= margin && dot(ddgi.frustumRight, point) >= margin
        && dot(ddgi.frustumBottom, point) >= margin && dot(ddgi.frustumTop, point) >= margin
        && dot(ddgi.frustumNear, point) >= margin && dot(ddgi.frustumFar, point) >= margin;
}

// 1 / (1 + (d / (4 spacings))^2), times DDGI_OUT_OF_VIEW_WEIGHT outside the
// view. Taken at the probe's grid point: relocation moves it less than half a
// spacing, which the falloff hardly notices.
fn ddgiCameraWeight(slot: vec3i) -> f32 {
    let position = ddgiProbePosition(slot, vec3f(0.0));
    let scaled = length(position - ddgi.cameraPosition.xyz) / ddgi.cameraFalloffDistance;
    let weight = 1.0 / (1.0 + scaled * scaled);
    return select(weight * DDGI_OUT_OF_VIEW_WEIGHT, weight, ddgiInView(position));
}

// ---- Key probes (T2.4c, docs/internal/design/m2-lights.md §4.5) ----
// A key probe's lattice index is even, or it is the window's first or last
// on every axis: about one probe in 8, the coarse level of a virtual
// two-level grid at twice the spacing. For a fixed volume the lattice index
// is the grid index (isKeyProbe in layout.ts is the CPU twin). Why the
// lattice's parity, not the window's: when a camera-following volume's
// window moves one plane, only the planes at its ends change role; by the
// window's parity every probe would, in the middle of taking in a change.

fn ddgiIsKeyAxis(windowIndex: i32, latticeIndex: i32, count: i32) -> bool {
    // & 1 rather than % 2: lattice indices can be negative, and & reads their parity right.
    return (latticeIndex & 1) == 0 || windowIndex == 0 || windowIndex == count - 1;
}

fn ddgiIsKeyProbe(slot: vec3i) -> bool {
    let volume = ddgiUniformVolume();
    let windowProbe = ddgiWindowProbe(volume, slot);
    let lattice = volume.window + windowProbe;
    return ddgiIsKeyAxis(windowProbe.x, lattice.x, volume.counts.x)
        && ddgiIsKeyAxis(windowProbe.y, lattice.y, volume.counts.y)
        && ddgiIsKeyAxis(windowProbe.z, lattice.z, volume.counts.z);
}

// Key neighbour j (0..7) of a fine probe as an offset in grid steps, the
// slot it is in, and whether j is one of its neighbours (keyNeighbourOffset
// in layout.ts): on an axis where the probe is a key the offset is 0 and
// that axis's bit of j must be 0; otherwise the bit chooses the key one step
// below (0) or above (1). A fine index is never the window's first or last,
// so both are inside the window. Every key neighbour has the same trilinear
// weight: on the key lattice a fine probe sits halfway between its keys on
// each axis where it isn't a key.
struct DdgiKeyNeighbour {
    offset: vec3i,
    slot: vec3i,
    exists: bool,
}

fn ddgiKeyNeighbourOffset(neighbour: u32, slot: vec3i) -> DdgiKeyNeighbour {
    let volume = ddgiUniformVolume();
    let windowProbe = ddgiWindowProbe(volume, slot);
    let lattice = volume.window + windowProbe;
    var offset = vec3i(0);
    var exists = true;
    for (var axis = 0u; axis < 3u; axis++) {
        let above = ((neighbour >> axis) & 1u) != 0u;
        if (ddgiIsKeyAxis(windowProbe[axis], lattice[axis], volume.counts[axis])) {
            exists = exists && !above;
        } else {
            offset[axis] = select(-1, 1, above);
        }
    }
    return DdgiKeyNeighbour(offset, ddgiNeighbourSlot(slot, offset), exists);
}

// Point i of n spherical Fibonacci points (Keinert et al. 2015): equal-area
// rings in z, golden-angle steps around it. Evenly spread for any n.
fn ddgiSphericalFibonacci(index: u32, count: u32) -> vec3f {
    let i = f32(index);
    let phi = DDGI_TWO_PI * fract(i * DDGI_GOLDEN_FRACTION);
    let cosTheta = 1.0 - (2.0 * i + 1.0) / f32(count);
    let sinTheta = sqrt(saturate(1.0 - cosTheta * cosTheta));
    return vec3f(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
}

// Ray 'index' of a probe, in the volume's own frame (DV-09), where its tiles
// and offset are: the fixed rays (ddgiSetAsideRays) never rotate; the blended
// ones turn with this frame's rotation, so successive updates sample new
// directions. The blend, classification and relocation work with these;
// tracing needs ddgiRayWorldDirection.
fn ddgiRayDirection(index: u32) -> vec3f {
    let setAside = ddgiSetAsideRays();
    if (index < setAside) {
        return ddgiSphericalFibonacci(index, DDGI_FIXED_RAYS);
    }
    return ddgi.rayRotation * ddgiSphericalFibonacci(index - setAside, ddgi.raysPerProbe - setAside);
}

// Ray 'index' of a probe in world space, as it is traced: ddgiRayDirection
// turned with the volume. The same direction for an axis-aligned volume.
fn ddgiRayWorldDirection(index: u32) -> vec3f {
    return ddgiDirectionToWorld(ddgiUniformVolume(), ddgiRayDirection(index));
}

// PCG hash (Jarzynski and Olano 2020), for decorrelated random numbers.
fn ddgiHash(value: u32) -> u32 {
    let state = value * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn ddgiRandom(a: u32, b: u32, c: u32) -> f32 {
    let bits = ddgiHash(a ^ ddgiHash(b ^ ddgiHash(c)));
    // The top 24 bits as a float in [0, 1).
    return f32(bits >> 8u) * (1.0 / 16777216.0);
}
`;
}
