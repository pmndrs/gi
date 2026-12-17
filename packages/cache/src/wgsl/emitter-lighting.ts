import { EMITTER_WGSL } from '../emitter-table.ts';
import { RAY_ORIGIN_WGSL } from './screen-probes.ts';
import { RECEIVER_NORMAL_WGSL } from './geometry-wgsl.ts';

export function emitterCommon(geometry: boolean) {
    return /* wgsl */ `
${EMITTER_WGSL}
@group(1) @binding(3) var<uniform> emitters: RcEmitterTable;
${RECEIVER_NORMAL_WGSL}
// Reconstruct mesh irradiance relative to its projected center cosine.
// A small floor keeps this ratio bounded on an extended source at grazing
// angles. This improves folds where adjacent pixels have different normals.
fn rcMeshFactor(facing: f32, d2: f32, area: f32) -> f32 {
    let scale = max(d2, 0.25 * area);
    let footprint = min(0.25, 0.2 * sqrt(area / scale));
    return max(footprint, facing * inverseSqrt(scale)) * (area / scale);
}
fn rcLitNormal(pixel: vec2u, p: vec3f) -> vec3f {
    let n = rcLoadNormal(pixel);
    return ${geometry ? 'rcReceiverNormal(pixel, p, n)' : 'n'};
}
fn rcLightPoint(pixel: vec2u) -> vec3f {
    return rcTransformPointProjection((vec2f(pixel) + 0.5) / vec2f(rcFrame.bufferDimensions), rcLoadDepth(pixel));
}
`;
}

export const EMITTER_TRACE = /* wgsl */ `
${RAY_ORIGIN_WGSL}
@group(1) @binding(4) var visibility: texture_storage_2d_array<rgba16float, write>;
struct RcLightHistory {
    receiver: vec3f,
    stages: u32,
    emitter: vec3f,
    id: u32,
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

fn rcShadowSample(face: u32, p: vec3f, n: vec3f, seed: u32) -> f32 {
    let t = triangles[face];
    let uv = rcPair(seed);
    let q = mix(t.a, mix(t.b, t.c, uv.y), sqrt(uv.x));
    let to = q - p;
    let d = length(to);
    if (d < 1e-4 || dot(n, to) <= 0.0) { return 0.0; }
    let blocked = giTraceAny(GiRay(p, 0.0, to / d, d - max(0.0001, d * 0.00005)));
    return select(1.0, 0.0, blocked);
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
    return select(1.0, 0.0, giTraceAny(GiRay(p, 0.0, dir, tMax)));
}

fn rcSampleLight(tile: vec2u, lane: u32, index: u32) -> vec4f {
    let light = emitters.lights[lane];
    let pitch = emitters.grid.y;
    let pixel = min(tile * pitch + pitch / 2u, rcFrame.bufferDimensions - 1u);
    if (rcIsSkyPixel(pixel) || !any(light.radiance > vec3f(0))) { return vec4f(0); }
    let world = rcLightPoint(pixel);
    let n = rcLitNormal(pixel, world);
    let p = rcRayOrigin(pixel, n);
    let delta = light.center - p;
    let d = length(delta);
    let eye = distance(world, rcFrame.eye);
    let prev = history[index];
    let reuse = prev.id == light.info.x && distance(prev.receiver, p) < 0.001 * eye &&
        distance(prev.emitter, light.center) < 0.5 * light.radius;
    let old = unpack2x16float(prev.stages);
    let seed = rcPcgHash(index ^ rcPcgHash(light.info.x));
    var value = 0.0;
    var unoccluded = 1.0;
    if (light.info.z > 0u) {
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
    var first = min(value, 65504.0);
    if (reuse) {
        first = mix(first, old.x, RETAIN);
        value = mix(first, old.y, RETAIN);
    } else { value = first; }
    history[index] = RcLightHistory(p, pack2x16float(vec2f(first, value)), light.center, light.info.x);
    return vec4f(value * unoccluded, 0, eye, 1);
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

export const EMITTER_RESOLVE = /* wgsl */ `
@group(1) @binding(4) var visibility: texture_2d_array<f32>;
fn rcDirectEmitters(pixel: vec2u) -> vec3f {
    if (emitters.grid.x == 0u || rcIsSkyPixel(pixel)) { return vec3f(0); }
    let p = rcLightPoint(pixel);
    let n = rcLitNormal(pixel, p);
    let eye = distance(p, rcFrame.eye);
    let pitch = emitters.grid.y;
    let grid = (vec2f(pixel) - f32(pitch / 2u)) / f32(pitch);
    let f = fract(grid);
    var result = vec3f(0);
    for (var lane = 0u; lane < emitters.grid.x; lane++) {
        let light = emitters.lights[lane];
        let delta = light.center - p;
        let d2 = dot(delta, delta);
        let facing = dot(n, delta);
        let mesh = light.info.z > 0u;
        if (!mesh && (d2 <= light.radius * light.radius || facing <= -light.radius)) { continue; }
        var sum = vec2f(0);
        for (var i = 0u; i < 4u; i++) {
            let corner = vec2u(i & 1u, i >> 1u);
            let tile = clamp(vec2i(floor(grid)) + vec2i(corner), vec2i(0), vec2i(emitters.grid.zw) - 1);
            let s = textureLoad(visibility, tile, i32(lane), 0);
            let w = select(1.0 - f, f, corner == vec2u(1));
            let depth = saturate(1.0 - abs(eye - s.z) / max(0.01, eye * 0.035));
            sum += w.x * w.y * depth * s.w * vec2f(s.x, 1);
        }
        let value = sum.x / max(sum.y, 1e-5);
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
