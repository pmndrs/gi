/**
 * The `ddgi/trace` kernel (docs/internal/design/ddgi.md, "Revision after T1.5a"):
 * one thread per ray of every probe in this frame's update list. It traces
 * inline with `giTraceClosest`, shades the hit, and writes each ray's
 * radiance and signed distance to the ray results for `ddgi/blend`.
 *
 * Why its own kernel: tracing, shading and blending in one 256-thread
 * workgroup was register-bound (RTX 3060 2.48 ms against 1.22 ms split, at
 * 512 probes × 256 rays; DECISIONS 2026-11-05).
 *
 * - Fixed rays (the first 32, while relocation or classification is on;
 *   none with both off, DV-07) need only the hit distance and whether it was
 *   a front face (for phase B); they are not shaded.
 * - Blended rays: a miss sees the sky; a back face is black with a shortened
 *   distance; a front face gets emission plus albedo / π × (direct light +
 *   bounce light from the current field).
 *
 * Two versions, chosen by `DDGITechniqueOptions.directLight`:
 *
 * - **deferred** (the default since T2.2, {@link deferredTraceKernelWgsl}): a
 *   front face's direct light is left to the platform's `gi/direct`. The
 *   kernel stores emission + albedo / π × bounce and, if a light can reach
 *   the hit, appends its surface record to the ray scratch's work list;
 *   `gi/direct` adds the direct light before `ddgi/blend` reads the ray
 *   (docs/internal/design/m2-lights.md §2). It traces one round of at most
 *   {@link DIRECT_ROUND_PROBES} probes per dispatch, so the work list needs
 *   room for one round only.
 * - **inline** (M1's, {@link traceKernelWgsl}): the kernel traces the shadow
 *   rays itself with `giDirectIrradiance`. Kept for comparison. Since T2.2 it
 *   draws a ray's light-choice and soft-shadow numbers with `giDirectRandom`
 *   (the ray's index and the frame), as `gi/direct` does, so the two paths'
 *   fields can be compared texel by texel (`ddgi-direct`).
 *
 * **Light groups** (T2.5, light-groups.ts; deferred only): each irradiance
 * layer gets a result of its own per ray. One closest hit per ray, as
 * without layers; the bounce lookup works out the 8 probes' weights once
 * (`ddgiCornerWeight`, the same code renderers use) and reads each layer's
 * irradiance with them, so a layer's bounce comes from that layer alone
 * (SPEC's HomeFig rule 1). The sky and emission go into the environment
 * layer, and `gi/direct` puts each light group's direct light into its own.
 *
 * **Several volumes** (M3, volumes.ts): the kernel traces the probes of the
 * volume in its uniforms, and its bounce lookup reads every volume through
 * the volume table, blended by priority as renderers read them.
 *
 * Uses the platform's group 0 (scene copy, rays, hit shading) and its own
 * group 1. Storage buffers: tracer 3 + scene copy 2 + update list + the ray
 * scratch (deferred) or its ray results (inline) = 7, with or without layers
 * (the layers are in the one ray scratch).
 *
 * Both are built for the technique's atlas packing, as all its kernels are
 * (`ddgiAtlasTileWgsl` says why).
 */

import type { LayerPlan } from '../light-groups.ts';
import type { AtlasPacking } from '../volumes.ts';
import { ddgiCommonWgsl } from './common.ts';

export const TRACE_WORKGROUP_SIZE = 64;

/**
 * The light groups whose lights reach DDGI's probes: every group. With light
 * groups on (T2.5) each still reaches them, into its own layer
 * (`DirectLightFrame.groupLayers`). The one definition: the inline kernel's
 * WGSL and the deferred path's `gi/direct` both take it from here.
 */
export const DDGI_LIGHT_GROUP_MASK = 0xf;

/**
 * Probes per deferred trace round. The work list needs room for one round's
 * blended rays (1,024 × 224 × 32 bytes = 7.3 MB at the default 256 rays a
 * probe), where a whole 4,096-probe warm-up batch would need 29 MB
 * (docs/internal/design/m2-lights.md §2, "Memory"). Batches at Budget v2's calibrated
 * sizes on Sponza are one round.
 */
export const DIRECT_ROUND_PROBES = 1024;

/** Bytes of `DdgiTraceRound`, the deferred kernel's per-round uniform. */
export const TRACE_ROUND_BYTES = 16;

/** Constants both versions share. */
const TRACE_CONSTANTS_WGSL = /* wgsl */ `
const DDGI_TRACE_WORKGROUP_SIZE: u32 = ${TRACE_WORKGROUP_SIZE}u;
// The light groups that reach the probes (DDGI_LIGHT_GROUP_MASK in trace.ts).
const DDGI_ALL_LIGHT_GROUPS: u32 = ${DDGI_LIGHT_GROUP_MASK}u;
// A back-face hit is stored at this share of its distance, negative to mark
// it a back face. Pulling the mean distance short in that direction makes the
// Chebyshev test treat it as blocked: the "double-sided distance" leak fix
// (NOTES, 84x).
const DDGI_BACK_FACE_DISTANCE_SHARE: f32 = 0.2;
// The distance stored for a miss: farther than any hit worth telling apart,
// and still a finite half float (the largest is 65,504). The blend clamps
// distances anyway; phase B takes a miss as the most open direction.
const DDGI_MISS_DISTANCE: f32 = 60000.0;

// The cone one probe ray stands for, for the mip textures are read at
// (giSurfaceAtCone): a probe's rays split the sphere's 4 pi steradians
// evenly, so each covers a cone about sqrt(4 pi / raysPerProbe) radians
// wide, 0.22 at the default 256 rays.
fn ddgiRayConeSpread() -> f32 {
    return sqrt(4.0 * DDGI_PI / f32(ddgi.raysPerProbe));
}
`;

/** The inline trace kernel (the file comment). */
export function traceKernelWgsl(atlasPacking: AtlasPacking): string {
    return /* wgsl */ `
${ddgiCommonWgsl(atlasPacking)}

// ---- DDGI trace kernel, direct light inline (techniques/ddgi) ---------------------------
${TRACE_CONSTANTS_WGSL}

@group(1) @binding(0) var<uniform> ddgi: DdgiUniforms;
@group(1) @binding(1) var<storage, read> ddgiUpdateList: array<u32>;
@group(1) @binding(2) var<storage, read_write> ddgiRays: array<vec2u>;
@group(1) @binding(3) var ddgiIrradianceAtlas: texture_2d_array<f32>;
@group(1) @binding(4) var ddgiDistanceAtlas: texture_2d_array<f32>;
@group(1) @binding(5) var ddgiProbeData: texture_2d_array<f32>;
// Linear, clamp to edge: tiles have borders, so filtering never needs to wrap.
@group(1) @binding(6) var ddgiAtlasSampler: sampler;
// Every volume's sampling parameters, a row each in priority order, for the bounce light (volumes.ts).
@group(1) @binding(8) var ddgiVolumeTable: texture_2d<f32>;

// What radiance travels back along a blended ray that hit a front face:
// emission + albedo / pi × (direct light + bounce light).
//
// The bounce is read before the direct light on purpose. The direct light
// traces a shadow ray (an any-hit traversal loop, the most expensive part of
// this kernel in sunlit scenes), and whatever is still needed afterwards stays
// in registers through that loop. Folding the bounce in first leaves only the
// running sum and albedo / pi alive there. Measured (T1.9a, RTX 3060, the same
// probes): 512 probes on Sponza 17-30% faster, two-room 11%, Cornell 20%.
fn ddgiShadeRay(ray: GiRay, hit: GiHit, random: vec2f) -> vec3f {
    let surface = giSurfaceAtCone(ray, hit, ddgiRayConeSpread());
    // Bounce light from the current field: the field already holds every
    // earlier bounce, so this gives unlimited bounces over updates.
    // Every volume, blended by priority as renderers read them (wgsl/sample.ts), so light bounces between volumes.
    let bounce = ddgiSampleVolumes(
        surface.position, surface.normal, ray.direction,
        ddgiIrradianceAtlas, ddgiAtlasSampler, ddgiDistanceAtlas, ddgiAtlasSampler, ddgiProbeData, ddgiVolumeTable,
    ).irradiance;
    // Only the bounce term's albedo is capped (giBounceAlbedo, bounceAlbedoCap), as native RTXGI.
    let emittedAndBounced = surface.emission + giBounceAlbedo(surface) * (1.0 / DDGI_PI) * (ddgi.bounceEnergy * bounce);
    let direct = giDirectIrradiance(surface, DDGI_ALL_LIGHT_GROUPS, random);
    return emittedAndBounced + surface.albedo * (1.0 / DDGI_PI) * direct;
}

// Workgroup (x, y, z): x walks a probe's rays 64 at a time; y and z give the
// update-list slot (z only past 65,535 probes).
@compute @workgroup_size(DDGI_TRACE_WORKGROUP_SIZE)
fn ddgiTrace(
    @builtin(workgroup_id) group: vec3u,
    @builtin(num_workgroups) groups: vec3u,
    @builtin(local_invocation_index) thread: u32,
) {
    let slot = group.y + group.z * groups.y;
    if (slot >= ddgi.updateCount) {
        return;
    }
    let rayIndex = group.x * DDGI_TRACE_WORKGROUP_SIZE + thread;
    let probeIndex = ddgiUpdateList[slot];
    // An entry after the list's last (resting probes were passed over, DV-02).
    if (probeIndex == DDGI_NO_PROBE) {
        return;
    }
    let probe = ddgiProbeCoordinates(probeIndex, ddgiProbeCount());
    let probeData = ddgiReadProbeData(ddgiProbeData, ddgiUniformVolume(), probe);
    if (rayIndex >= ddgiTracedRays(probeData.state)) {
        return;
    }
    let rayRecord = slot * ddgi.raysPerProbe + rayIndex;

    let isFixed = rayIndex < ddgiSetAsideRays();
    // Traced in world space: the probe's ray turned with the volume (DV-09).
    let direction = ddgiRayWorldDirection(rayIndex);
    let ray = GiRay(ddgiProbePosition(probe, probeData.offset), 0.0, direction, ddgi.maxRayDistance);
    let hit = giTraceClosest(ray);

    var radiance = vec3f(0.0);
    var signedDistance: f32;
    if (hit.t < 0.0) {
        signedDistance = DDGI_MISS_DISTANCE;
        if (!isFixed) {
            radiance = giSkyRadiance(direction);
        }
    } else if (!hit.frontFace) {
        // Back faces are black and short (see DDGI_BACK_FACE_DISTANCE_SHARE).
        signedDistance = -DDGI_BACK_FACE_DISTANCE_SHARE * hit.t;
    } else {
        signedDistance = hit.t;
        if (!isFixed) {
            // gi/direct's random numbers for this ray (giDirectRandom), so this kernel and the
            // deferred one light the same ray alike and their fields can be compared texel by texel.
            radiance = ddgiShadeRay(ray, hit, giDirectRandom(rayRecord, ddgi.frame));
        }
    }
    ddgiRays[rayRecord] = vec2u(pack2x16float(radiance.rg), pack2x16float(vec2f(radiance.b, signedDistance)));
}
`;
}

/** A ray's shading and its results, with one irradiance layer (groups off): M1's sums. */
const ONE_LAYER_RESULTS_WGSL = /* wgsl */ `
        var radiance = vec3f(0.0);
        var signedDistance: f32;
        if (hit.t < 0.0) {
            signedDistance = DDGI_MISS_DISTANCE;
            if (!isFixed) {
                radiance = giSkyRadiance(direction);
            }
        } else if (!hit.frontFace) {
            // Back faces are black and short (see DDGI_BACK_FACE_DISTANCE_SHARE).
            signedDistance = -DDGI_BACK_FACE_DISTANCE_SHARE * hit.t;
        } else {
            signedDistance = hit.t;
            if (!isFixed) {
                let surface = giSurfaceAtCone(ray, hit, ddgiRayConeSpread());
                radiance = ddgiEmittedAndBounced(ray, surface);
                // Only hits a light can reach go on the list (half of Sponza's face away from the sun).
                deferred = giNeedsDirect(surface);
                if (deferred) {
                    record = giSurfaceRecord(surface);
                }
            }
        }
        giStoreRayResult(rayRecord, radiance, signedDistance);`;

/** Emission plus albedo / π × bounce, with one irradiance layer: every volume's field through `ddgiSampleVolumes`. */
const ONE_LAYER_SHADING_WGSL = /* wgsl */ `
// Emission + albedo / pi × bounce light from the current field. The direct
// part, albedo / pi × direct light, is added by gi/direct.
fn ddgiEmittedAndBounced(ray: GiRay, surface: GiSurface) -> vec3f {
    // Bounce light from the current field: the field already holds every
    // earlier bounce, so this gives unlimited bounces over updates.
    // Every volume, blended by priority as renderers read them (wgsl/sample.ts), so light bounces between volumes.
    let bounce = ddgiSampleVolumes(
        surface.position, surface.normal, ray.direction,
        ddgiIrradianceAtlas, ddgiAtlasSampler, ddgiDistanceAtlas, ddgiAtlasSampler, ddgiProbeData, ddgiVolumeTable,
    ).irradiance;
    // The bounce term's albedo is capped (giBounceAlbedo, bounceAlbedoCap); gi/direct's isn't, as native RTXGI.
    return surface.emission + giBounceAlbedo(surface) * (1.0 / DDGI_PI) * (ddgi.bounceEnergy * bounce);
}
`;

/** `layer0, layer1, ...` for each layer of a plan, each line built by `line(layer)`. */
function perLayer(plan: LayerPlan, line: (layer: number) => string, separator = '\n'): string {
    return plan.layers.map((_, layer) => line(layer)).join(separator);
}

/**
 * The layered bounce lookup and shading (light groups): every layer's
 * irradiance read with one set of probe weights, each written out with a
 * constant index (a loop indexing a private array would put it in local
 * memory, NOTES).
 */
function layeredShadingWgsl(plan: LayerPlan): string {
    const layers = plan.layers.length;
    return /* wgsl */ `
// One value per irradiance layer (light-groups.ts): ${plan.layers.map((layer, index) => `${index} ${layer.kind}${layer.kind === 'lightGroup' ? ` ${layer.group}` : ''}`).join(', ')}.
struct DdgiLayerRadiance {
${perLayer(plan, (layer) => `    layer${layer}: vec3f,`)}
}

const DDGI_IRRADIANCE_LAYERS: f32 = ${layers}.0;

// One volume's field in every layer at a surface point, before normalising:
// the 8 probes' weights once (ddgiCornerWeight, as ddgiAccumulateVolume has
// them), each layer's tile read with them. Layer L's tile sits L blocks of
// the atlas to the right (light-groups.ts), so its coordinates are layer 0's
// plus L / layers.
struct DdgiLayeredField {
    sums: DdgiLayerRadiance,
    weight: f32,
}

fn ddgiLayeredVolume(volume: DdgiVolume, worldPosition: vec3f, worldNormal: vec3f, worldViewDirection: vec3f) -> DdgiLayeredField {
    // Read in the volume's own frame, as ddgiAccumulateVolume reads it (DV-09).
    let surface = ddgiSurfaceInVolume(volume, worldPosition, worldNormal, worldViewDirection);
    let position = surface.position;
    let normal = surface.normal;
    let samplePoint = ddgiBiasedPoint(volume, position, normal, surface.viewDirection);
    let cage = ddgiCage(volume, samplePoint);
    let blockScale = ddgiAtlasScale(volume, volume.irradianceTexels);
    // The layered atlas is 'layers' blocks wide.
    let irradianceScale = DdgiAtlasScale(blockScale.tile, blockScale.inverseSize * vec2f(1.0 / DDGI_IRRADIANCE_LAYERS, 1.0));
    let distanceScale = ddgiAtlasScale(volume, volume.distanceTexels);
    let normalInTile = ddgiTileTexel(normal, volume.irradianceTexels);
    var sums = DdgiLayerRadiance();
    var weightSum = 0.0;
    for (var corner = 0u; corner < 8u; corner++) {
        let weighted = ddgiCornerWeight(corner, volume, cage, samplePoint, position, normal, ddgiDistanceAtlas, ddgiAtlasSampler, ddgiProbeData, distanceScale);
        if (!weighted.counts) {
            continue;
        }
        let uv = ddgiTileUv(normalInTile, weighted.tile, irradianceScale);
        let atlasLayer = weighted.tile.layer;
        // Each layer read as sampling reads a tile (DV-05's 10-bit atlas decoded before filtering).
${perLayer(plan, (layer) => `        sums.layer${layer} += weighted.weight * ddgiReadIrradiance(ddgiIrradianceAtlas, ddgiAtlasSampler, uv + vec2f(${layer}.0 / DDGI_IRRADIANCE_LAYERS, 0.0), atlasLayer, volume.irradianceRange);`)}
        weightSum += weighted.weight;
    }
    return DdgiLayeredField(sums, weightSum);
}

// Every layer of 'value' divided by 'divisor', or scaled by 'scale', or 'a' + 'b'.
fn ddgiDivideLayers(value: DdgiLayerRadiance, divisor: f32) -> DdgiLayerRadiance {
    return DdgiLayerRadiance(${perLayer(plan, (layer) => `value.layer${layer} / divisor`, ', ')});
}

fn ddgiScaleLayers(value: DdgiLayerRadiance, scale: f32) -> DdgiLayerRadiance {
    return DdgiLayerRadiance(${perLayer(plan, (layer) => `value.layer${layer} * scale`, ', ')});
}

fn ddgiAddLayers(a: DdgiLayerRadiance, b: DdgiLayerRadiance) -> DdgiLayerRadiance {
    return DdgiLayerRadiance(${perLayer(plan, (layer) => `a.layer${layer} + b.layer${layer}`, ', ')});
}

// Every volume's irradiance in every layer at a surface point, blended by
// priority by the rule ddgiSampleVolumes follows for one layer
// (wgsl/sample.ts: its ddgiBlend* helpers), so a layer's bounce comes from
// that layer alone and from every volume.
fn ddgiLayeredIrradiance(position: vec3f, normal: vec3f, viewDirection: vec3f) -> DdgiLayerRadiance {
    let count = ddgiVolumeCount(ddgiVolumeTable);
    var blended = DdgiLayerRadiance();
    var gatheredWeight = 0.0;
    var firstRead = DdgiLayerRadiance();
    var firstContributing = DdgiLayerRadiance();
    var volumesRead = 0u;
    var contributingVolumes = 0u;
    var nearest = DdgiNearestVolume(0u, DDGI_FARTHEST_DISTANCE);
    for (var index = 0u; index < count; index++) {
        let volume = ddgiTableVolume(ddgiVolumeTable, index);
        let edgeCoverage = ddgiVolumeEdgeCoverage(volume, position);
        if (!ddgiBlendReads(edgeCoverage)) {
            nearest = ddgiNearerVolume(nearest, index, volume, position);
            continue;
        }
        let field = ddgiLayeredVolume(volume, position, normal, viewDirection);
        let irradiance = ddgiDivideLayers(field.sums, max(field.weight, DDGI_MIN_WEIGHT_SUM));
        if (volumesRead == 0u) {
            firstRead = irradiance;
        }
        volumesRead++;
        let share = ddgiBlendShare(edgeCoverage, field.weight, gatheredWeight);
        if (share > 0.0) {
            if (contributingVolumes == 0u) {
                firstContributing = irradiance;
            }
            contributingVolumes++;
            blended = ddgiAddLayers(blended, ddgiScaleLayers(irradiance, share));
            gatheredWeight += share;
        }
        if (ddgiBlendDone(gatheredWeight, contributingVolumes)) {
            break;
        }
    }
    if (volumesRead == 0u && count > 0u) {
        // Outside every volume: the nearest one's nearest cell, with no weight (ddgiNearerVolume, wgsl/sample.ts).
        let field = ddgiLayeredVolume(ddgiTableVolume(ddgiVolumeTable, nearest.index), position, normal, viewDirection);
        firstRead = ddgiDivideLayers(field.sums, max(field.weight, DDGI_MIN_WEIGHT_SUM));
    }
    // As ddgiBlendIrradiance: the first volume read when none added weight, the one volume's own value when one did.
    if (contributingVolumes == 0u) {
        return firstRead;
    }
    if (contributingVolumes == 1u) {
        return firstContributing;
    }
    return ddgiDivideLayers(blended, gatheredWeight);
}

// Per layer: albedo / pi × that layer's bounce (each layer bounces only its
// own light), and emission in the environment layer (${plan.environmentLayer}). The direct part,
// albedo / pi × each group's direct light, is added to its layer by gi/direct.
fn ddgiEmittedAndBouncedLayers(ray: GiRay, surface: GiSurface) -> DdgiLayerRadiance {
    let bounce = ddgiLayeredIrradiance(surface.position, surface.normal, ray.direction);
    // The bounce term's albedo is capped (giBounceAlbedo, bounceAlbedoCap); gi/direct's isn't, as native RTXGI.
    let reflected = giBounceAlbedo(surface) * (1.0 / DDGI_PI) * ddgi.bounceEnergy;
    var result = DdgiLayerRadiance(${perLayer(plan, (layer) => `reflected * bounce.layer${layer}`, ', ')});
    result.layer${plan.environmentLayer} += surface.emission;
    return result;
}
`;
}

/** A ray's shading and its results with layers: the sky into the environment layer, the hit distance with layer 0. */
function layeredResultsWgsl(plan: LayerPlan): string {
    return /* wgsl */ `
        var radiance = DdgiLayerRadiance();
        var signedDistance: f32;
        if (hit.t < 0.0) {
            signedDistance = DDGI_MISS_DISTANCE;
            if (!isFixed) {
                radiance.layer${plan.environmentLayer} = giSkyRadiance(direction);
            }
        } else if (!hit.frontFace) {
            // Back faces are black and short (see DDGI_BACK_FACE_DISTANCE_SHARE).
            signedDistance = -DDGI_BACK_FACE_DISTANCE_SHARE * hit.t;
        } else {
            signedDistance = hit.t;
            if (!isFixed) {
                let surface = giSurfaceAtCone(ray, hit, ddgiRayConeSpread());
                radiance = ddgiEmittedAndBouncedLayers(ray, surface);
                // Only hits a light can reach go on the list (half of Sponza's face away from the sun).
                deferred = giNeedsDirect(surface);
                if (deferred) {
                    record = giSurfaceRecord(surface);
                }
            }
        }
        // The hit distance travels with layer 0; a fixed ray needs nothing else (it isn't blended).
        giStoreRayLayerResult(rayRecord, 0u, radiance.layer0, signedDistance);
        if (!isFixed) {
${plan.layers
    .slice(1)
    .map((_, index) => `            giStoreRayLayerResult(rayRecord, ${index + 1}u, radiance.layer${index + 1}, 0.0);`)
    .join('\n')}
        }`;
}

/**
 * The deferred version (see the file comment), around the platform's side
 * of the ray scratch (`HitShading.direct.traceWgsl('ddgiRayScratch', ...)`),
 * for the volume's irradiance layers (`plan`; one layer with groups off,
 * which gives M1's kernel).
 *
 * The body is shaped for the work list's append: no thread returns before
 * `giDeferDirect`, which every thread calls in uniform control flow. The one
 * early return left (a workgroup past its round) depends only on the
 * workgroup and uniforms, so it is uniform for the whole workgroup.
 */
export function deferredTraceKernelWgsl(directScratchWgsl: string, plan: LayerPlan, atlasPacking: AtlasPacking): string {
    const layered = plan.layers.length > 1;
    return /* wgsl */ `
${ddgiCommonWgsl(atlasPacking)}

// ---- DDGI trace kernel, direct light deferred to gi/direct (techniques/ddgi) ------------
${TRACE_CONSTANTS_WGSL}

// This dispatch's round: update-list slots firstSlot .. firstSlot + slotCount.
struct DdgiTraceRound {
    firstSlot: u32,
    slotCount: u32,
    reserved0: u32,
    reserved1: u32,
}

@group(1) @binding(0) var<uniform> ddgi: DdgiUniforms;
@group(1) @binding(1) var<storage, read> ddgiUpdateList: array<u32>;
@group(1) @binding(2) var<storage, read_write> ddgiRayScratch: GiRayScratch;
@group(1) @binding(3) var ddgiIrradianceAtlas: texture_2d_array<f32>;
@group(1) @binding(4) var ddgiDistanceAtlas: texture_2d_array<f32>;
@group(1) @binding(5) var ddgiProbeData: texture_2d_array<f32>;
// Linear, clamp to edge: tiles have borders, so filtering never needs to wrap.
@group(1) @binding(6) var ddgiAtlasSampler: sampler;
// Every volume's sampling parameters, a row each in priority order, for the bounce light (volumes.ts).
@group(1) @binding(8) var ddgiVolumeTable: texture_2d<f32>;
// One 256-byte slot per round, chosen with a dynamic offset.
@group(1) @binding(7) var<uniform> ddgiTraceRound: DdgiTraceRound;

// The platform's side of the ray scratch: giStoreRayResult, giNeedsDirect, giSurfaceRecord, giDeferDirect.
${directScratchWgsl}

${layered ? layeredShadingWgsl(plan) : ONE_LAYER_SHADING_WGSL}

// Workgroup (x, y): x walks a probe's rays 64 at a time; y is the probe's
// place in this round (a round has at most DIRECT_ROUND_PROBES probes).
@compute @workgroup_size(DDGI_TRACE_WORKGROUP_SIZE)
fn ddgiTrace(
    @builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_index) thread: u32,
) {
    let slot = ddgiTraceRound.firstSlot + group.y;
    // The whole workgroup or none: an entry after the list's last holds no
    // probe (resting probes were passed over, DV-02). || stops at the first true.
    if (group.y >= ddgiTraceRound.slotCount || slot >= ddgi.updateCount || ddgiUpdateList[slot] == DDGI_NO_PROBE) {
        return;
    }
    let rayIndex = group.x * DDGI_TRACE_WORKGROUP_SIZE + thread;
    let probeIndex = ddgiUpdateList[slot];
    let probe = ddgiProbeCoordinates(probeIndex, ddgiProbeCount());
    let probeData = ddgiReadProbeData(ddgiProbeData, ddgiUniformVolume(), probe);
    let rayRecord = slot * ddgi.raysPerProbe + rayIndex;

    var deferred = false;
    var record = GiSurfaceRecord();
    if (rayIndex < ddgiTracedRays(probeData.state)) {
        let isFixed = rayIndex < ddgiSetAsideRays();
        // Traced in world space: the probe's ray turned with the volume (DV-09).
        let direction = ddgiRayWorldDirection(rayIndex);
        let ray = GiRay(ddgiProbePosition(probe, probeData.offset), 0.0, direction, ddgi.maxRayDistance);
        let hit = giTraceClosest(ray);
${layered ? layeredResultsWgsl(plan) : ONE_LAYER_RESULTS_WGSL}
    }
    giDeferDirect(deferred, record, rayRecord);
}
`;
}
