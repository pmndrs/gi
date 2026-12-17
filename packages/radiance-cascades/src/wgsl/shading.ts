/**
 * Shading from the probes in WGSL (section 6 of the paper, "Shading").
 * `shading-rule.ts` explains the method and is its CPU twin.
 *
 * Two passes, in the order `shading.ts` runs them:
 * 1. every living first-cascade probe works out its irradiance map: for each
 *    of 36 normals, its merged light weighted by the cosine to that normal;
 * 2. every pixel reads the maps of the 8 probes around its surface at its
 *    own normal, in each level of detail it uses, and writes the irradiance.
 */

import { KEY_OFFSET } from '../cells.ts';
import { LINEAR_WORKGROUP_SIZE, SPLIT_RC_LINEAR_DISPATCH_WGSL } from '../dispatch.ts';
import { IRRADIANCE_SIZE, IRRADIANCE_TEXELS } from '../layout.ts';
import { directionCount, polarResolution, type SplitRcSettings } from '../settings.ts';
import { irradianceWeight, MIN_LEVEL_WEIGHT } from '../shading-rule.ts';
import type { SplitRcLightStorage } from '../light-storage.ts';
import { lightArrayType, loadIrradianceTexelWgsl, loadMergedWgsl, splitRcLightStorageWgsl, storeIrradianceTexelWgsl } from './light-storage.ts';
import { wgslFloat, wgslFloat32 } from './math.ts';
import { splitRcPassWgsl, splitRcScreenWgsl } from './probes.ts';

/** The bind groups of the shading passes. Group 0 is the probe storage in every Split RC pass. */
export const SHADING_GROUP = { probes: 0, pass: 1, light: 2, screen: 3 } as const;

/**
 * Bindings of the group with the shading passes' own data. The pass that
 * makes the maps binds the first two, the pass that shades pixels the last
 * two.
 */
export const SHADING_GROUP_BINDING = { merged: 0, irradiance: 1, shaded: 2 } as const;

/**
 * Bytes of a texel of an irradiance map in 32-bit floats: a `vec4f`, the
 * cosine-weighted light in rgb and the cosines' sum in w. With
 * `lightStorage: 'float16'` a texel is half that
 * (`irradianceTexelBytes()` in `light-storage.ts`).
 */
export const IRRADIANCE_TEXEL_BYTES = 16;

/** The format of the texture the shading writes: irradiance in rgb, and in alpha 1 where it is known and 0 where not. */
export const SHADED_FORMAT: GPUTextureFormat = 'rgba16float';

/**
 * The most irradiance a pixel is given: the largest number the output's
 * 16-bit floats hold. A backend may store anything brighter as infinity,
 * which whatever reads the texture next (an upscaler, a blur) spreads
 * around. Apple Metal clamps by itself; other backends are not checked.
 */
export const MAX_SHADED = 65504;

/** Threads along each side of a workgroup of the pass that runs once a pixel. */
export const SHADE_WORKGROUP_SIDE = 8;

/**
 * The most weights the irradiance maps' weight table may hold: the most
 * elements every WGSL implementation must accept in one array constructor
 * (WGSL, "Limits", 2047). The table holds one weight for each texel of a map
 * and each first-cascade direction: 36 x 32 = 1,152 with the default
 * settings, and 36 x 50 = 1,800 at the most, with 5 directions along the
 * polar axis. With more, the shader works each weight out as it goes, as it
 * did before the table.
 */
export const MAX_IRRADIANCE_WEIGHT_TABLE = 2047;

/**
 * The weights of the first cascade's directions in each texel of an
 * irradiance map (`irradianceWeight()` in `shading-rule.ts`), direction by
 * direction: the 36 texels' weights for direction 0, then for direction 1,
 * and so on. A probe's threads are its map's texels, side by side, and they
 * take the same direction at the same step of their loop, so they read
 * weights side by side.
 *
 * Each is worked out in 64-bit floats and rounded to 32 bits once. The GPU
 * worked them out in 32-bit floats before the table, so a weight may differ
 * from what it was in its last bits. `rc-split-shade` compares the maps with
 * the CPU within a tolerance, which covers that.
 *
 * Null when the table would hold more than {@link MAX_IRRADIANCE_WEIGHT_TABLE} weights.
 */
export function irradianceWeightTable(settings: SplitRcSettings): number[] | null {
    const directions = directionCount(settings, 0);
    if (directions * IRRADIANCE_TEXELS > MAX_IRRADIANCE_WEIGHT_TABLE) return null;
    const theta = polarResolution(settings, 0);
    const weights: number[] = [];
    for (let bin = 0; bin < directions; bin++) {
        for (let texel = 0; texel < IRRADIANCE_TEXELS; texel++) weights.push(Math.fround(irradianceWeight(texel, bin, theta, settings.directionFrame)));
    }
    return weights;
}

/**
 * How the pass that makes the maps gets a direction's weight in a texel:
 * `texelWeightsOf(texel)` once a thread, then `irradianceWeight(weights, bin)`
 * for each direction. From the table where there is one, else worked out.
 */
function irradianceWeightsWgsl(settings: SplitRcSettings): string {
    const table = irradianceWeightTable(settings);
    if (table) {
        return /* wgsl */ `
// The weight of each first-cascade direction in each texel, direction by direction (irradianceWeightTable() in
// wgsl/shading.ts). The same for every probe, so it is made once, on the CPU, with the shader.
const IRRADIANCE_WEIGHTS = array<f32, ${table.length}>(${table.map(wgslFloat32).join(', ')});

struct TexelWeights {
    texel: u32,
}

fn texelWeightsOf(texel: u32) -> TexelWeights {
    return TexelWeights(texel);
}

fn irradianceWeight(weights: TexelWeights, bin: u32) -> f32 {
    return IRRADIANCE_WEIGHTS[bin * IRRADIANCE_TEXELS + weights.texel];
}
`;
    }
    return /* wgsl */ `
// Too many directions for a table of weights (MAX_IRRADIANCE_WEIGHT_TABLE in wgsl/shading.ts): each weight is
// the cosine between the texel's direction and the direction's, worked out here (irradianceWeight() in
// shading-rule.ts).
struct TexelWeights {
    towards: vec3f,
    theta: u32,
}

fn texelWeightsOf(texel: u32) -> TexelWeights {
    let size = u32(IRRADIANCE_SIZE);
    let towards = octahedralDecode((vec2f(f32(texel % size), f32(texel / size)) + 0.5) / f32(size));
    return TexelWeights(towards, splitRcPolarResolution(0u));
}

fn irradianceWeight(weights: TexelWeights, bin: u32) -> f32 {
    return max(dot(weights.towards, splitRcBinDirection(bin, weights.theta)), 0.0);
}
`;
}

/**
 * The shading passes. Needs the store's shader head (math, layout, probe storage in group 0) before it.
 *
 * @param settings The store's settings, for the first cascade's directions.
 * @param lightStorage How the merged light and the irradiance maps are stored (`light-storage.ts`).
 */
export function splitRcShadingPassesWgsl(settings: SplitRcSettings, lightStorage: SplitRcLightStorage = 'float32'): string {
    return /* wgsl */ `
${splitRcPassWgsl(SHADING_GROUP.pass)}
${splitRcScreenWgsl(SHADING_GROUP.screen)}
${SPLIT_RC_LINEAR_DISPATCH_WGSL}
${splitRcLightStorageWgsl(lightStorage)}
// Texels along each side of a probe's irradiance map, and in all.
const IRRADIANCE_SIZE = ${IRRADIANCE_SIZE};
const IRRADIANCE_TEXELS = ${IRRADIANCE_TEXELS}u;
// The least total weight the levels of detail are divided by (MIN_LEVEL_WEIGHT in shading-rule.ts).
const MIN_LEVEL_WEIGHT = ${wgslFloat(MIN_LEVEL_WEIGHT)};
// The largest number the output's format holds.
const MAX_SHADED = ${wgslFloat(MAX_SHADED)};

// What the merge stored: light in rgb and 1 in w, or all 0 where nothing is known.
@group(${SHADING_GROUP.light}) @binding(${SHADING_GROUP_BINDING.merged}) var<storage, read> merged: array<${lightArrayType(lightStorage)}>;
// The irradiance maps: IRRADIANCE_TEXELS texels for each first-cascade probe slot. A texel holds
// its probe's light summed with cosine weights in rgb, and the sum of the cosines in w.
@group(${SHADING_GROUP.light}) @binding(${SHADING_GROUP_BINDING.irradiance}) var<storage, read_write> irradiance: array<${lightArrayType(lightStorage)}>;
// Where the pixels' irradiance goes.
@group(${SHADING_GROUP.light}) @binding(${SHADING_GROUP_BINDING.shaded}) var shaded: texture_storage_2d<${SHADED_FORMAT}, write>;

// 1 for a number that is 0 or above, -1 below: the side of an axis, with 0 on the positive side.
fn sideOf(value: vec2f) -> vec2f {
    return select(vec2f(-1.0), vec2f(1.0), value >= vec2f(0.0));
}

// A direction as a point of the unit square by the octahedral map (octahedralEncode() in shading-rule.ts).
fn octahedralEncode(direction: vec3f) -> vec2f {
    let flat = direction / (abs(direction.x) + abs(direction.y) + abs(direction.z));
    // The lower half of the sphere is folded outwards over the square's corners.
    let folded = select((1.0 - abs(flat.yx)) * sideOf(flat.xy), flat.xy, flat.z >= 0.0);
    return folded * 0.5 + 0.5;
}

fn octahedralDecode(point: vec2f) -> vec3f {
    let flat = point * 2.0 - 1.0;
    let z = 1.0 - abs(flat.x) - abs(flat.y);
    let unfolded = select((1.0 - abs(flat.yx)) * sideOf(flat), flat, z >= 0.0);
    return normalize(vec3f(unfolded, z));
}

// The index of the texel at a column and row that may be one step outside the map: across an edge
// the map continues mirrored along that edge, across a corner at the opposite corner
// (octahedralTexel() in shading-rule.ts).
fn octahedralTexel(texel: vec2i) -> u32 {
    let last = IRRADIANCE_SIZE - 1;
    let outside = (texel < vec2i(0)) | (texel > vec2i(last));
    var folded = texel;
    if (outside.x && outside.y) {
        folded = select(vec2i(0), vec2i(last), texel < vec2i(0));
    } else if (outside.y) {
        folded = vec2i(last - texel.x, clamp(texel.y, 0, last));
    } else if (outside.x) {
        folded = vec2i(clamp(texel.x, 0, last), last - texel.y);
    }
    return u32(folded.y * IRRADIANCE_SIZE + folded.x);
}
${irradianceWeightsWgsl(settings)}
// 1. A first-cascade probe's irradiance map (irradianceMap() in shading-rule.ts). One thread a texel.
@compute @workgroup_size(${LINEAR_WORKGROUP_SIZE})
fn projectIrradiance(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) workgroups: vec3u) {
    let thread = splitRcThreadNumber(id, workgroups);
    let slot = thread / IRRADIANCE_TEXELS;
    if (slot >= SPLIT_RC_CAPACITY[0] || !splitRcIsAlive(0u, slot)) {
        return;
    }
    let texel = thread % IRRADIANCE_TEXELS;
    let weights = texelWeightsOf(texel);
    let firstValue = SPLIT_RC_MERGED_OFFSET[0] + slot * SPLIT_RC_MERGED_VALUES[0];
    var sum = vec4f(0.0);
    for (var bin = 0u; bin < SPLIT_RC_BINS[0]; bin++) {
        let light = ${loadMergedWgsl(lightStorage, 'firstValue + bin')};
        // A direction without light is left out, and so is its cosine: the average stays an average.
        if (light.w > 0.0) {
            sum += vec4f(light.rgb, 1.0) * irradianceWeight(weights, bin);
        }
    }
    // Each invocation owns one texel. A surviving world-space probe keeps
    // the same slot, so its previous projection is available in place.
    // Never mix in a recycled slot, a lighting switch or missing coverage.
    if (splitRcFrame.motionKeptRays >= 0.0 && splitRcProbeBorn(splitRcProbeIndex(0u, slot)) != splitRcFrame.frame && sum.w > 0.0) {
        let previous = ${loadIrradianceTexelWgsl(lightStorage, 'slot * IRRADIANCE_TEXELS + texel')};
        if (previous.w > 0.0) {
            // Average normalized irradiance without changing the coverage weight.
            sum = vec4f(mix(previous.rgb * (sum.w / previous.w), sum.rgb, 0.25), sum.w);
        }
    }
    ${storeIrradianceTexelWgsl(lightStorage, 'slot * IRRADIANCE_TEXELS + texel', 'sum')};
}

// The irradiance on a surface point in rgb, and in w whether it is known (shade() in shading-rule.ts).
fn shadeSurface(position: vec3f, normal: vec3f) -> vec4f {
    // The four texels around the normal. Texel centres are at whole numbers plus a half.
    let onMap = octahedralEncode(normal) * f32(IRRADIANCE_SIZE) - 0.5;
    let lowerTexel = vec2i(floor(onMap));
    let alongMap = onMap - vec2f(lowerTexel);
    var texels: array<u32, 4>;
    var texelWeights: array<f32, 4>;
    for (var corner = 0u; corner < 4u; corner++) {
        let upper = vec2u(corner & 1u, corner >> 1u) == vec2u(1u);
        texels[corner] = octahedralTexel(lowerTexel + vec2i(upper));
        let weights = select(1.0 - alongMap, alongMap, upper);
        texelWeights[corner] = weights.x * weights.y;
    }

    let levels = splitRcLevelsOf(position, splitRcFrame.camera, splitRcLevelBias());
    var blended = vec4f(0.0);
    for (var i = 0u; i < 2u; i++) {
        if (!(levels.weight[i] > 0.0)) {
            continue;
        }
        let level = levels.level[i];
        let spacing = splitRcProbeSpacing(level, 0u);
        // The point the surface picked its cell from, in cells, measured from the probes: they sit at cell centres.
        let point = (position + normal * (spacing * ${wgslFloat(KEY_OFFSET)})) / spacing - 0.5;
        let lower = vec3i(floor(point));
        let along = point - vec3f(lower);
        var sum = vec4f(0.0);
        for (var corner = 0u; corner < 8u; corner++) {
            let upper = (vec3u(corner, corner >> 1u, corner >> 2u) & vec3u(1u)) == vec3u(1u);
            let slot = splitRcLookup(0u, splitRcKeyOf(lower + vec3i(upper), level));
            if (slot == SPLIT_RC_NO_SLOT) {
                continue;
            }
            // By distance, and by the rays the probe has seen, as in the merge.
            let weights = select(1.0 - along, along, upper);
            let probeWeight = weights.x * weights.y * weights.z * splitRcRaysSeen(0u, slot);
            for (var texel = 0u; texel < 4u; texel++) {
                sum += ${loadIrradianceTexelWgsl(lightStorage, 'slot * IRRADIANCE_TEXELS + texels[texel]')} * (texelWeights[texel] * probeWeight);
            }
        }
        // A level without any probe that has light is left out of the blend.
        if (sum.w > 0.0) {
            blended += vec4f(sum.rgb / sum.w, 1.0) * levels.weight[i];
        }
    }
    // Irradiance is pi times the average light over the cosine lobe, kept inside what the output holds.
    let light = blended.rgb / max(blended.w, MIN_LEVEL_WEIGHT) * SPLIT_RC_PI;
    return vec4f(min(light, vec3f(MAX_SHADED)), f32(blended.w > 0.0));
}

// 2. Every pixel's irradiance. A pixel without a surface gets all 0.
@compute @workgroup_size(${SHADE_WORKGROUP_SIDE}, ${SHADE_WORKGROUP_SIDE})
fn shadePixels(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= textureDimensions(shaded))) {
        return;
    }
    let surface = splitRcPixelSurface(id.xy);
    var result = vec4f(0.0);
    if (surface.valid) {
        result = shadeSurface(surface.position, surface.normal);
    }
    textureStore(shaded, id.xy, result);
}
`;
}
