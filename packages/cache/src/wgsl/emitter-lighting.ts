import { REUSE_WGSL } from '../emitter-reuse.ts';
import { EMITTER_WGSL } from '../emitter-table.ts';
import { RAY_ORIGIN_WGSL } from './screen-probes.ts';
import { RECEIVER_NORMAL_WGSL } from './geometry-wgsl.ts';

export function emitterCommon(geometry: boolean, surfaceWeights: boolean) {
    return /* wgsl */ `
${EMITTER_WGSL}
@group(1) @binding(3) var<uniform> emitters: RcEmitterTable;
${RECEIVER_NORMAL_WGSL}
const SURFACE_WEIGHTS = ${surfaceWeights};
// A shared sample location lets one passing silhouette erase every light.
// Interleave stable per-light lattices, independent of frame or motion.
fn rcTapOffset(lane: u32, pitch: u32) -> vec2u {
    if (!SURFACE_WEIGHTS || emitters.grid.x == 1u) { return vec2u(pitch / 2u); }
    let offset = fract(vec2f(0.5) + f32(lane) * vec2f(0.754877666, 0.569840296));
    return vec2u(offset * f32(pitch));
}
// Store a 5+5 bit octahedral normal in the unused half channel. Integers
// through 1023 are exactly representable in rgba16float.
fn rcFold(n: vec2f) -> vec2f {
    return (1.0 - abs(n.yx)) * select(vec2f(-1), vec2f(1), n >= vec2f(0));
}
fn rcPackTapNormal(n: vec3f) -> f32 {
    let xy = n.xy / dot(abs(n), vec3f(1));
    let q = round((0.5 * select(xy, rcFold(xy), n.z < 0.0) + 0.5) * 31.0);
    return dot(q, vec2f(1,32));
}
fn rcUnpackTapNormal(code: f32) -> vec3f {
    let xy = vec2f(vec2u(u32(code) & 31u, u32(code) >> 5u)) * (2.0/31.0) - 1.0;
    let z = 1.0 - abs(xy.x) - abs(xy.y);
    return normalize(vec3f(select(xy, rcFold(xy), z < 0.0), z));
}
// Reconstruct mesh irradiance relative to its projected center cosine.
// A small floor keeps this ratio bounded on an extended source at grazing
// angles. This improves folds where adjacent pixels have different normals.
fn rcMeshFactor(facing: f32, d2: f32, area: f32) -> f32 {
    let scale = max(d2, 0.25 * area);
    let footprint = min(0.25, 0.2 * sqrt(area / scale));
    return max(footprint, facing * inverseSqrt(scale)) * (area / scale);
}
fn rcLitNormal(pixel: vec2u, p: vec3f, stable: bool) -> vec3f {
    let n = rcLoadNormal(pixel);
    return ${geometry ? 'rcReceiverNormal(pixel, p, n, stable)' : 'n'};
}
fn rcLightPoint(pixel: vec2u) -> vec3f {
    return rcTransformPointProjection((vec2f(pixel) + 0.5) / vec2f(rcFrame.bufferDimensions), rcLoadDepth(pixel));
}
`;
}

export function emitterTrace(period: number, feedback: boolean, corners = false, edges: boolean | 'grazing' = false, transmission = false, arrival = false) {
    return /* wgsl */ `
${period ? REUSE_WGSL : ''}
const PERIOD = ${period}u;
// One invocation per pair. In strict mode reuse the emitter field for
// the end of the actual shadow segment. Its center lives in the lane table.
var<private> rcShadowEnd: vec3f;
${RAY_ORIGIN_WGSL}
@group(1) @binding(4) var visibility: texture_storage_2d_array<rgba16float, write>;
struct RcLightHistory {
    receiver: vec3f,
    stages: u32,
    emitter: vec3f,
    id: u32,
    ${period ? `normal: vec3f,
    status: u32,
    // Last raw sample and its integrated weight. Apply both filter stages
    // even when skipping a trace, so a penumbra can finish settling.
    sample: vec2f,
    age: u32,
    stochastic: u32,` : ''}
}
struct RcLightTriangle {
    a: vec3f,
    cdf: f32,
    b: vec3f,
    correction: f32,
    c: vec3f,
}
@group(1) @binding(5) var<storage, read_write> history: array<RcLightHistory>;
@group(1) @binding(6) var<storage, read> triangles: array<RcLightTriangle>;

fn rcPair(hash: u32) -> vec2f {
    return (vec2f(vec2u(hash & 65535u, hash >> 16u)) + 0.5) / 65536.0;
}

// Weight a face by its projected solid angle. The centroid approximation is
// accurate for small faces. Integrate large nearby faces from the spherical
// polygon edges when they are fully above the receiver's horizon.
fn rcEdge(a: vec3f, b: vec3f, n: vec3f) -> f32 {
    let axis = cross(a, b);
    let len = length(axis);
    return dot(n, axis) * atan2(len, dot(a, b)) / max(len, 1e-12);
}

fn rcTriangleWeight(t: RcLightTriangle, p: vec3f, n: vec3f) -> f32 {
    let a = t.a - p;
    let b = t.b - p;
    let c = t.c - p;
    let areaNormal = cross(b - a, c - a);
    let center = (a + b + c) * (1.0 / 3.0);
    let outgoing = -dot(areaNormal, center);
    if (outgoing <= 0.0) { return 0.0; }
    let distance2 = max(dot(center, center), 1e-8);
    let angles = vec3f(dot(n, a), dot(n, b), dot(n, c));
    if (min(min(angles.x, angles.y), angles.z) > 0.0 && dot(areaNormal, areaNormal) > 0.0004 * distance2 * distance2) {
        return max(0.0, -0.5 * (rcEdge(a, b, n) + rcEdge(b, c, n) + rcEdge(c, a, n)));
    }
    return clamp(0.5 * dot(n, center) * outgoing / (distance2 * distance2), 0.0, 3.141592654);
}

fn rcShadowVisibility(ray: GiRay) -> f32 {
    return ${transmission ? 'giTraceTransmission(ray)' : 'select(1.0, 0.0, giTraceAny(ray))'};
}

fn rcShadowSample(face: u32, p: vec3f, n: vec3f, seed: u32) -> f32 {
    let t = triangles[face];
    let uv = rcPair(seed);
    let q = mix(t.a, mix(t.b, t.c, uv.y), sqrt(uv.x));
    let to = q - p;
    let d = length(to);
    if (d < 1e-4 || dot(n, to) <= 0.0) { return 0.0; }
    rcShadowEnd = q;
    return rcShadowVisibility(GiRay(p, 0.0, to / d, d - max(0.0001, d * 0.00005)));
}

// A weighted reservoir selects a shadow target. Integrate unoccluded
// irradiance deterministically so back-facing triangles cannot cause flashes.
// Above the candidate limit, use equal-area strata from the mesh CDF.
fn rcMeshSample(light: RcEmitter, p: vec3f, n: vec3f, seed: u32, refine: bool) -> vec2f {
    var total = 0.0;
    var first = light.info.y;
    var second = first;
    for (var i = 0u; i < light.info.z; i++) {
        let face = light.info.y + i;
        let t = triangles[face];
        let weight = rcTriangleWeight(t, p, n) * t.correction;
        total += weight;
        let u = rcPair(rcPcgHash(seed ^ rcPcgHash(i)));
        if (u.x * total < weight) { first = face; }
        if (u.y * total < weight) { second = face; }
    }
    if (total <= 0.0) { return vec2f(0); }
    var visible = rcShadowSample(first, p, n, seed);
    if (refine) { visible = 0.5 * (visible + rcShadowSample(second, p, n, rcPcgHash(seed + 1u))); }
    return vec2f(visible, min(3.141592654, total));
}

fn rcSphereSample(light: RcEmitter, p: vec3f, axis: vec3f, d: f32, seed: u32) -> f32 {
    let ratio = light.radius / d;
    let span = ratio * ratio / (1.0 + sqrt(max(0.0, 1.0 - ratio * ratio)));
    let uv = rcPair(seed);
    let phi = 6.283185307 * uv.x;
    let h = uv.y * span;
    let tangent = sqrt(h * (2.0 - h)) * vec2f(cos(phi), sin(phi));
    let dir = rcFromProbeFrame(vec3f(tangent, 1.0 - h), axis);
    let chord = sqrt(max(0.0, light.radius * light.radius - d * d * h * (2.0 - h)));
    let tMax = max(0.0, d * (1.0 - h) - chord - 0.0001);
    rcShadowEnd = p + tMax * dir;
    return rcShadowVisibility(GiRay(p, 0.0, dir, tMax));
}

${arrival ? `// A newly registered sphere can illuminate receivers before its triangles
// participate in the shadow walk. Test only the current sample segment.
fn rcArrivalShadow(lane: u32, p: vec3f, end: vec3f) -> bool {
    var mask = rcReuse.flags.w & ~(1u << lane);
    let segment = end - p;
    let length2 = dot(segment, segment);
    if (length2 <= 0.0) { return false; }
    while (mask != 0u) {
        let blocker = emitters.lights[firstTrailingBit(mask)];
        mask &= mask - 1u;
        let delta = blocker.center - p;
        let t = saturate(dot(segment, delta) / length2);
        let offset = delta - t * segment;
        if (dot(offset, offset) < blocker.radius * blocker.radius) { return true; }
    }
    return false;
}
` : ''}
fn rcSampleLight(tile: vec2u, lane: u32, index: u32) -> vec4f {
    let light = emitters.lights[lane];
    let pitch = emitters.grid.y;
    let pixel = min(tile * pitch + rcTapOffset(lane, pitch), rcFrame.bufferDimensions - 1u);
    if (rcIsSkyPixel(pixel) || !any(light.radiance > vec3f(0))) { return vec4f(0); }
    let world = rcLightPoint(pixel);
    let n = rcLitNormal(pixel, world, false);
    let p = rcRayOrigin(pixel, n);
    let delta = light.center - p;
    let d = length(delta);
    if (light.info.z > 0u && dot(n, delta) < -bitcast<f32>(light.info.w)) { return vec4f(0); }
    let eye = distance(world, rcFrame.eye);
    let prev = history[index];
    let previousCenter = ${period === 1 ? 'rcReuse.previousCenter[lane].xyz' : 'prev.emitter'};
    let reuse = prev.id == light.info.x && distance(prev.receiver, p) < 0.001 * eye &&
        distance(previousCenter, light.center) < 0.5 * light.radius;
    let old = unpack2x16float(prev.stages);
    let seed = rcPcgHash(index ^ rcPcgHash(light.info.x));
    var value = 0.0;
    var unoccluded = 1.0;
    ${period ? `
    rcShadowEnd = p;
    var status = 1u;
    var sampledTarget = light.center;
    var age = 0u;
    if (reuse && prev.stochastic == 0u && all(prev.receiver == p) && all(prev.normal == n) && !ADAPTIVE) {
        if (all(previousCenter == light.center) && rcCanReuseEmitter(lane, p, prev.emitter, PERIOD == 1u)) {
            status = 2u;
        } else if (PERIOD > 1u && light.info.z == 0u && d > 5.0 * light.radius &&
            dot(n, delta) > light.radius && prev.age + 1u < PERIOD &&
            ((rcFrame.frameIndex + seed) % PERIOD) != 0u &&
            distance(prev.emitter, light.center) < 0.15 * light.radius &&
            rcEmitterPathClear(lane, p, light.center, rcReuse.halfSize[lane].xyz)) {
            // Only visibility is held. Evaluate the new cosine and distance
            // at each pixel. Do not accumulate drift from multiple moves.
            status = 3u;
        }
    }
    if (status != 1u) {
        value = prev.sample.x;
        unoccluded = prev.sample.y;
        sampledTarget = prev.emitter;
        age = prev.age + 1u;
    } else` : ''} if (light.info.z > 0u) {
        let sample = rcMeshSample(light, p, n, seed, ADAPTIVE && (!reuse || (old.y > 0.01 && old.y < 0.99)));
        value = sample.x;
        if (sample.y <= 0.0) { return vec4f(0); }
        unoccluded = min(2.0, sample.y / rcMeshFactor(dot(n, delta), d * d, light.area));
    } else {
        if (d <= light.radius || dot(n, delta) < -light.radius) { return vec4f(0); }
        value = rcSphereSample(light, p, delta / d, d, seed);
        if (ADAPTIVE && (!reuse || rcRefineSphereVisibility(dot(n, delta), light.radius, old.y, reuse))) {
            value = 0.5 * (value + rcSphereSample(light, p, delta / d, d, rcPcgHash(seed + 1u)));
        }
    }
    ${period === 1 ? 'if (status == 1u) { sampledTarget = rcShadowEnd; }' : ''}
    ${arrival ? `let newlyBlocked = rcReuse.flags.w != 0u && rcArrivalShadow(lane, p, sampledTarget);
    if (newlyBlocked) { value = 0.0; }` : ''}
    let rawSample = vec2f(value, unoccluded);
    // Near a mesh the cosine approximation varies rapidly as its triangles
    // cross the horizon. Filter the integrated signal, not just the binary
    // hit. Track a moving fold for a short distance while normals agree.
    var blend = reuse;
    // A nearly edge-on source should not suddenly take a full share of
    // the denominator as its projected area crosses zero.
    let support = select(1.0, smoothstep(0.0, 0.04, unoccluded), STABLE_VISIBILITY && light.info.z > 0u);
    if (SURFACE_WEIGHTS && light.info.z > 0u) {
        // Farther away, leave the changing solid angle instantaneous.
        let current = mix(1.0, unoccluded, smoothstep(1.5, 3.0, d / light.radius));
        value *= unoccluded / max(current, 1e-8);
        unoccluded = current;
        ${period ? `let local = d < 1.5 * light.radius;
        let drift = distance(p, prev.receiver);
        blend = prev.id == light.info.x && distance(previousCenter, light.center) < 0.5 * light.radius &&
            dot(prev.normal, n) > 0.75 && (drift < 0.001 * eye || (local && drift < 0.20 * light.radius));` : ''}
    }
    ${arrival ? 'if (newlyBlocked) { blend = false; }' : ''}
    ${period ? `if (STABLE_VISIBILITY && blend && RETAIN > 0.0) {
        // Prefilter a pair of raw visibility samples before the running
        // stages. Keep the current projected angle and radiance live.
        let scale = rawSample.y / max(unoccluded, 1e-8);
        value = 0.5 * (value + prev.sample.x * scale);
    }` : ''}
    var first = min(value, 65504.0);
    if (blend) {
        first = mix(first, old.x, RETAIN);
        value = mix(first, old.y, RETAIN);
    } else { value = first; }
    // A blended curtain makes the same ray a new random experiment each
    // frame. A backend without feedback must conservatively refresh it.
    ${period ? `let stochastic = ${feedback ? 'u32(giTraceUsedStochasticAlpha())' : '1u'};` : ''}
    ${corners ? `
    // At a foreground edge one or both derivatives can flip. Limit
    // the weight of the resulting tap before normalizing the four taps.
    let hi = rcFrame.bufferDimensions - 1u;
    let lo = max(pixel, vec2u(1)) - 1u;
    let near = min(pixel + 1u, hi);
    let dx = min(distance(rcLightPoint(vec2u(lo.x, pixel.y)), rcFrame.eye),
                 distance(rcLightPoint(vec2u(near.x, pixel.y)), rcFrame.eye));
    let dy = min(distance(rcLightPoint(vec2u(pixel.x, lo.y)), rcFrame.eye),
                 distance(rcLightPoint(vec2u(pixel.x, near.y)), rcFrame.eye));
    let corner = max(dx, dy);
    ${edges === 'grazing' ? `// A single edge alone is a poor predictor of unreliable light.
    // Preserve full support for front-facing taps and only extend the
    // corner rule toward single edges on grazing surfaces.
    let cosine = abs(dot(n, rcFrame.eye - world)) / max(eye, 1e-6);
    let agreement = dot(n, rcLoadNormal(pixel));
    let trusted = max(smoothstep(0.5, 0.8, cosine), smoothstep(0.90, 0.98, agreement));
    let distanceToEdge = mix(min(dx, dy), corner, trusted);` : edges ? 'let distanceToEdge = min(dx, dy);' : 'let distanceToEdge = corner;'}
    let edgeWeight = mix(1.0 / 64.0, 1.0, smoothstep(0.90, 0.98, distanceToEdge / max(eye, 1e-6)));
    ${edges === 'grazing' ? `// A foreground neighbor can appear while the actual receiver and
    // shadow ray remain stable. Sphere taps carry visibility alone, so a
    // change in the reconstructed normal need not erase their support.
    let confidence = select(edgeWeight, max(edgeWeight, 0.375), light.info.z == 0u && reuse);` : 'let confidence = edgeWeight;'}` : ''}
    history[index] = RcLightHistory(p, pack2x16float(vec2f(first, value)),
        ${period ? 'sampledTarget, light.info.x, n, status, rawSample, age, stochastic' : 'light.center, light.info.x'});
    return vec4f(value * unoccluded, select(0.0, rcPackTapNormal(n), SURFACE_WEIGHTS), eye, support${corners ? ' * confidence' : ''});
}

@compute @workgroup_size(8, 8)
fn rcTraceEmitters(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= emitters.grid.zw)) { return; }
    let index = id.x + (id.y + id.z * emitters.grid.w) * emitters.grid.z;
    let v = rcSampleLight(id.xy, id.z, index);
    if (v.w == 0.0) { history[index].id = 0u; }
    textureStore(visibility, id.xy, i32(id.z), v);
}
`;
}
// One bit per light, including bit 31. A light cannot affect this cell
// if all potential taps are zero. Interleaved phases use a conservative
// 3x3 neighborhood, the centered lattice needs just the four bilinear taps.
export function emitterLists(interleaved: boolean) {
    return /* wgsl */ `
@group(1) @binding(0) var taps: texture_2d_array<f32>;
@group(1) @binding(1) var lists: texture_storage_2d<r32uint, write>;
@group(1) @binding(2) var<uniform> grid: vec4u;
@compute @workgroup_size(8, 8)
fn rcBuildLightLists(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy > grid.zw)) { return; }
    let lo = max(vec2i(id.xy) - 1, vec2i(0));
    let hi = min(vec2i(id.xy), vec2i(grid.zw) - 1);
    var mask = 0u;
    for (var lane = 0u; lane < grid.x; lane++) {
        let i = i32(lane);
        let v = vec4f(textureLoad(taps, lo, i, 0).x, textureLoad(taps, hi, i, 0).x,
            textureLoad(taps, vec2i(lo.x, hi.y), i, 0).x, textureLoad(taps, vec2i(hi.x, lo.y), i, 0).x);
        var supported = any(v > vec4f(0));
        ${interleaved ? `// Depending on the per-lane phase, either axis can reach
        // from the preceding sample to the next one.
        let far = min(vec2i(id.xy) + 1, vec2i(grid.zw) - 1);
        supported = supported || any(vec4f(
            textureLoad(taps, far, i, 0).x,
            textureLoad(taps, vec2i(far.x, lo.y), i, 0).x,
            textureLoad(taps, vec2i(far.x, hi.y), i, 0).x,
            textureLoad(taps, vec2i(lo.x, far.y), i, 0).x) > vec4f(0))
            || textureLoad(taps, vec2i(hi.x, far.y), i, 0).x > 0.0;` : ''}
        if (supported) { mask |= 1u << lane; }
    }
    textureStore(lists, id.xy, vec4u(mask));
}
`;
}

const DEPTH_MASK = /* wgsl */ `
// One 8x8 workgroup cooperates on a conservative light mask. Depth
// and visibility are read from the same textures as the final resolve.
// Positive finite distances sort like unsigned bits. Invert for min so
// both extrema can use zero-initialized workgroup storage.
var<workgroup> rcNearest: atomic<u32>;
var<workgroup> rcFarthest: atomic<u32>;
var<workgroup> rcLights: atomic<u32>;
fn rcDepthMask(pixel: vec2u, lane: u32) -> u32 {
    let last = rcFrame.bufferDimensions - 1u;
    let valid = min(pixel, last);
    if (!rcIsSkyPixel(valid)) {
        let eye = bitcast<u32>(distance(rcLightPoint(valid), rcFrame.eye));
        atomicMax(&rcNearest, ~eye);
        atomicMax(&rcFarthest, eye);
    }
    workgroupBarrier();
    let pitch = emitters.grid.y;
    let far = bitcast<f32>(atomicLoad(&rcFarthest));
    if (lane < emitters.grid.x && far > 0.0) {
        let near = bitcast<f32>(~atomicLoad(&rcNearest));
        // Pad beyond the resolve's 3.5% falloff, including at the near plane.
        let margin = max(0.011, far * 0.036);
        let origin = pixel & vec2u(0xfffffff8u);
        let offset = vec2f(rcTapOffset(lane, pitch));
        let hi = vec2i(emitters.grid.zw) - 1;
        let a = clamp(vec2i(floor((vec2f(origin) - offset) / f32(pitch))), vec2i(0), hi);
        let b = clamp(vec2i(floor((vec2f(min(origin + 7u, last)) - offset) / f32(pitch))) + 1, vec2i(0), hi);
        var keep = false;
        for (var y = a.y; y <= b.y; y++) {
            for (var x = a.x; x <= b.x; x++) {
                let s = textureLoad(visibility, vec2i(x,y), i32(lane), 0);
                keep = keep || (s.x > 0.0 && s.z >= near - margin && s.z <= far + margin);
            }
        }
        if (keep) { atomicOr(&rcLights, 1u << lane); }
    }
    workgroupBarrier();
    return atomicLoad(&rcLights);
}
`;

export function emitterResolve(binding: number, depthTiles = false, parallel = false) {
    const weightedTap = /* wgsl */ `let depth = saturate(1.0 - abs(eye - s.z) / max(0.01, eye * 0.035));
            var weight = w.x * w.y * depth * s.w;
            if (SURFACE_WEIGHTS && mesh) {
                weight *= smoothstep(0.1, 0.95, dot(n, rcUnpackTapNormal(s.y)));
            }
            sum += weight * vec2f(s.x, 1);`;
    const corners = ['00', '10', '01', '11'];
    return /* wgsl */ `
${binding ? `@group(1) @binding(${binding}) var lists: texture_2d<u32>;` : ''}
@group(1) @binding(4) var visibility: texture_2d_array<f32>;
${depthTiles ? DEPTH_MASK : ''}
fn rcDirectEmitters(pixel: vec2u${depthTiles ? ', depthMask: u32' : ''}) -> vec3f {
    if (emitters.grid.x == 0u || rcIsSkyPixel(pixel)) { return vec3f(0); }
    let p = rcLightPoint(pixel);
    let n = rcLitNormal(pixel, p, STABLE_VISIBILITY);
    let geometric = rcLitNormal(pixel, p, false);
    let eye = distance(p, rcFrame.eye);
    let pitch = emitters.grid.y;
    let cell = select(vec2i(floor((vec2f(pixel) - f32(pitch / 2u)) / f32(pitch))) + 1, vec2i(pixel / pitch), SURFACE_WEIGHTS);
    var result = vec3f(0);
    ${binding || depthTiles ? `var mask = ${depthTiles ? 'depthMask' : 'textureLoad(lists, cell, 0).x'};
    while (mask != 0u) {
        let lane = firstTrailingBit(mask);
        mask &= mask - 1u;` : 'for (var lane = 0u; lane < emitters.grid.x; lane++) {'}
        let light = emitters.lights[lane];
        let delta = light.center - p;
        let d2 = dot(delta, delta);
        let mesh = light.info.z > 0u;
        var facing = dot(n, delta);
        if (STABLE_VISIBILITY && !mesh) {
            // The shading fallback must not introduce sphere light behind
            // the geometric horizon. Taper the cap across the penumbra.
            facing = min(facing, 2.0 * dot(geometric, delta) + light.radius);
        }
        if (!mesh && (d2 <= light.radius * light.radius || facing <= -light.radius)) { continue; }
        let grid = (vec2f(pixel) - vec2f(rcTapOffset(lane, pitch))) / f32(pitch);
        let f = fract(grid);
        var sum = vec2f(0);
        ${parallel ? `// Independent reads allow the texture unit to work ahead of the normal weights.
        let end = vec2i(emitters.grid.zw) - 1;
        let lo = clamp(vec2i(floor(grid)), vec2i(0), end);
        let hi = clamp(vec2i(floor(grid)) + 1, vec2i(0), end);
        ${corners.map(c => `let tap${c} = textureLoad(visibility, vec2i(${c[0] === '0' ? 'lo' : 'hi'}.x, ${c[1] === '0' ? 'lo' : 'hi'}.y), i32(lane), 0);`).join('\n        ')}
        ${corners.map(c => `{
            let s = tap${c};
            let w = vec2f(${c[0] === '0' ? '1.0 - ' : ''}f.x, ${c[1] === '0' ? '1.0 - ' : ''}f.y);
            ${weightedTap}
        }`).join('\n        ')}` : `for (var i = 0u; i < 4u; i++) {
            let corner = vec2u(i & 1u, i >> 1u);
            let tile = clamp(vec2i(floor(grid)) + vec2i(corner), vec2i(0), vec2i(emitters.grid.zw) - 1);
            let s = textureLoad(visibility, tile, i32(lane), 0);
            let w = select(1.0 - f, f, corner == vec2u(1));
            ${weightedTap}
        }`}
        // At a thin silhouette a single distant tap can have arbitrarily
        // small support. Avoid amplifying it into a full shadow or highlight.
        let value = sum.x / max(sum.y, select(1e-5, 0.12, SURFACE_WEIGHTS));
        if (mesh) {
            result += light.radiance * value * rcMeshFactor(facing, d2, light.area);
        } else {
            // Exact cosine integral above the horizon. Smooth the clipped
            // interval with a quadratic that joins both endpoints and slopes.
            let r = light.radius;
            let x = max(0.0, facing + r);
            let projected = select(x * x / (4.0 * r), facing, facing >= r);
            result += light.radiance * value * (3.141592654 * r * r * projected * inverseSqrt(d2) / d2);
        }
    }
    return result;
}
`;
}
