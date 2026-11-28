/**
 * The second bounce in WGSL (section 6 of the paper, "Multibounce").
 *
 * A ray's hit sends back the light that falls on it directly. To add the
 * light that reaches the hit by a bounce, the hits get probes of their own:
 * "we use the hit point of rays traced in the previous frame to spawn rays
 * and probes for a secondary cache. We then sample from the secondary cache
 * for all ray hits". The secondary cache is not a second structure. Its
 * probes go into the same tables and pools as the pixels', two levels of
 * detail coarser than a pixel there would have, and are merged with them.
 *
 * Three passes, each a thread a ray lane. They work on the frame's ray
 * buffers in place, so the bounce needs no buffer of its own:
 * 1. while the probe tables are rebuilt, last frame's hits ask for their
 *    probes;
 * 2. each lane's ray of last frame is replaced by a ray from its hit, in a
 *    random direction. The host traces these, and the deposit adds them to
 *    their probes (`depositHitRays` in `wgsl/deposits.ts`). Then the lanes
 *    are free for the frame's rays from the pixels;
 * 3. after each trace, a ray that hit a surface gets, on top of what the
 *    transport found, the surface's albedo times the light its second-bounce
 *    probe held last frame. The rays from the hits get it too, which is how
 *    a third bounce and more arrive, a frame apart each.
 */

import { LINEAR_WORKGROUP_SIZE, SPLIT_RC_LINEAR_DISPATCH_WGSL } from '../dispatch.ts';
import { SPLIT_RC_RESULT_WGSL } from '../transport.ts';
import { wgslFloat } from './math.ts';
import { RAY_ORIGIN_OFFSET, RAY_UNBOUNDED, SPLIT_RC_RAY_WGSL } from './rays.ts';

/** The bind groups of the bounce passes. Group 0 is the probe storage in every Split RC pass. */
export const BOUNCE_GROUP = { probes: 0, rays: 1 } as const;

/** Bindings of the group with the frame's rays, their lanes' records, and last frame's merged light. */
export const BOUNCE_GROUP_BINDING = { rays: 0, lanes: 1, merged: 2 } as const;

/**
 * The least total cosine a hit's light is divided by. Only there to keep a
 * division by zero out, for a probe with no light on the hit's side;
 * Chandra's number (`rc.rs:673`).
 */
export const MIN_BOUNCE_WEIGHT = 1e-5;

/** A third word for the hash that picks a bounce ray's direction, so it shares nothing with the rays' other hashes. */
export const BOUNCE_DIRECTION_SALT = 173;

/** The bounce passes. Needs the store's shader head (math, layout, probe storage in group 0) before it. */
export const SPLIT_RC_BOUNCE_PASSES_WGSL = /* wgsl */ `
${SPLIT_RC_RAY_WGSL}
${SPLIT_RC_RESULT_WGSL}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}

const RAY_ORIGIN_OFFSET = ${wgslFloat(RAY_ORIGIN_OFFSET)};
const RAY_UNBOUNDED = ${wgslFloat(RAY_UNBOUNDED)};
const MIN_BOUNCE_WEIGHT = ${wgslFloat(MIN_BOUNCE_WEIGHT)};

// One ray a lane and what it found. Between frames these hold last frame's rays from the pixels.
@group(${BOUNCE_GROUP.rays}) @binding(${BOUNCE_GROUP_BINDING.rays}) var<storage, read_write> rays: array<SplitRcRay>;
// Each lane's record: its source (the pixel a ray from the screen starts at, the key of its probe
// for a ray from a hit, or SPLIT_RC_NO_RAY) and its ray's result.
@group(${BOUNCE_GROUP.rays}) @binding(${BOUNCE_GROUP_BINDING.lanes}) var<storage, read_write> lanes: array<SplitRcLane>;
// What the merge stored last frame: this frame's merge runs after the deposits.
@group(${BOUNCE_GROUP.rays}) @binding(${BOUNCE_GROUP_BINDING.merged}) var<storage, read> merged: array<vec4f>;

// The surface a lane's ray hit.
struct Hit {
    // False when the lane has no ray, the ray left the scene, or the transport gave no normal.
    valid: bool,
    position: vec3f,
    normal: vec3f,
    albedo: vec3f,
}

fn hitOf(lane: u32) -> Hit {
    var hit: Hit;
    hit.valid = false;
    if (lanes[lane].source == SPLIT_RC_NO_RAY) {
        return hit;
    }
    let result = splitRcResultOf(lanes[lane].result);
    // A surface is a hit (a miss has a distance of -1) with a normal (the transport gives none for
    // what reflects nothing it can describe), and a place only if the numbers are numbers.
    if (!splitRcAreFinite(vec4f(result.normal, result.distance)) || result.distance < 0.0 || dot(result.normal, result.normal) < 0.5) {
        return hit;
    }
    hit.position = rays[lane].origin + rays[lane].direction * result.distance;
    hit.normal = result.normal;
    hit.albedo = splitRcUnpackAlbedo(result.albedo);
    hit.valid = true;
    return hit;
}

// Where a surface point's second-bounce probe is: its level of detail, and its key in the first cascade.
struct SecondaryProbe {
    // False where the levels of detail end.
    valid: bool,
    level: i32,
    key: u32,
}

fn secondaryProbeAt(position: vec3f, normal: vec3f) -> SecondaryProbe {
    var probe: SecondaryProbe;
    probe.level = splitRcSecondaryLevel(position, splitRcFrame.camera);
    probe.valid = probe.level >= 0;
    if (probe.valid) {
        probe.key = splitRcKeyOf(splitRcSurfaceCell(position, normal, probe.level, 0u), probe.level);
    }
    return probe;
}

// 1. Last frame's hits ask for their second-bounce probes. Runs inside the probe store's rebuild,
// while the lanes still hold last frame's rays.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn requestHitProbes(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = splitRcThreadNumber(id, workgroups);
    if (lane >= arrayLength(&lanes)) {
        return;
    }
    let hit = hitOf(lane);
    if (!hit.valid) {
        return;
    }
    let probe = secondaryProbeAt(hit.position, hit.normal);
    if (probe.valid) {
        // A table too full to take the key leaves the hit without a probe: its lane then gets no ray below.
        splitRcInsert(0u, probe.key);
    }
}

// 2. Each lane's ray of last frame becomes a ray from its hit (compute_secondary_rays() in
// Chandra), and its source the key of the hit's probe, for the deposit.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn generateHitRays(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = splitRcThreadNumber(id, workgroups);
    if (lane >= arrayLength(&lanes)) {
        return;
    }
    let hit = hitOf(lane);
    var probe: SecondaryProbe;
    probe.valid = false;
    if (hit.valid) {
        probe = secondaryProbeAt(hit.position, hit.normal);
    }
    // Only a hit whose probe got a slot traces: a ray without a probe would have nowhere to go.
    if (!probe.valid || splitRcLookup(0u, probe.key) == SPLIT_RC_NO_SLOT) {
        rays[lane] = SplitRcRay(vec3f(0.0), 0.0, vec3f(0.0, 1.0, 0.0), 0.0);
        lanes[lane].source = SPLIT_RC_NO_RAY;
        return;
    }
    // A random direction on the hit's side. Algorithm 3's evenly spread runs are for rays counted
    // per probe beforehand, which hits are not.
    let random = splitRcUnitFraction(splitRcPcg3d(vec3u(lane, splitRcFrame.frame, ${BOUNCE_DIRECTION_SALT}u)).xy);
    let direction = splitRcFaceForward(splitRcProjectLine(random), hit.normal);
    // Lifted off the surface by the share of the spacing a pixel's ray there would be: the hit's
    // own level's, not its coarser probe's.
    let lift = splitRcProbeSpacing(splitRcLevelOf(hit.position, splitRcFrame.camera, 0.0), 0u) * RAY_ORIGIN_OFFSET;
    rays[lane] = SplitRcRay(hit.position + hit.normal * lift, 0.0, direction, RAY_UNBOUNDED);
    lanes[lane].source = probe.key;
}

// The average light over the cosine lobe of a normal at a surface point, from the merged light its
// second-bounce probe held last frame (sample_secondary() in Chandra). Black where it has none.
fn secondaryLight(position: vec3f, normal: vec3f) -> vec3f {
    let probe = secondaryProbeAt(position, normal);
    if (!probe.valid) {
        return vec3f(0.0);
    }
    let slot = splitRcLookup(0u, probe.key);
    // A probe that took its slot this frame has no light yet: the slot's merged values are still
    // those of the probe that held it before. (Chandra has no such test: there a new probe
    // reflects its slot's old light for a frame, until the merge writes its own.)
    if (slot == SPLIT_RC_NO_SLOT || splitRcProbeBorn(splitRcProbeIndex(0u, slot)) == splitRcFrame.frame) {
        return vec3f(0.0);
    }
    let theta = splitRcPolarResolution(0u);
    let firstValue = SPLIT_RC_MERGED_OFFSET[0] + slot * SPLIT_RC_MERGED_VALUES[0];
    var sum = vec4f(0.0);
    for (var bin = 0u; bin < SPLIT_RC_BINS[0]; bin++) {
        let cosine = dot(splitRcBinDirection(bin, theta), normal);
        let light = merged[firstValue + bin];
        if (cosine > 0.0 && light.w > 0.0) {
            sum += vec4f(light.rgb, 1.0) * cosine;
        }
    }
    return sum.rgb / max(sum.w, MIN_BOUNCE_WEIGHT);
}

// 3. After a trace: a ray that hit a surface also brings the light that surface reflects from its
// second-bounce probe (get_emission() in Chandra). The albedo over pi times the irradiance is the
// albedo times the average light over the cosine lobe.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn addBounceLight(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let lane = splitRcThreadNumber(id, workgroups);
    if (lane >= arrayLength(&lanes)) {
        return;
    }
    let hit = hitOf(lane);
    if (!hit.valid || all(hit.albedo == vec3f(0.0))) {
        return;
    }
    let radiance = splitRcVectorOf(lanes[lane].result.radiance) + hit.albedo * secondaryLight(hit.position, hit.normal);
    lanes[lane].result.radiance = splitRcStoredVector(radiance);
}
`;
