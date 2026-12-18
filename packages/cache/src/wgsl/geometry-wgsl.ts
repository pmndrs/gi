/** Requires FRAME_WGSL and screenDepthWgsl(). Call once per receiver, outside the light loop. */
export const RECEIVER_NORMAL_WGSL = /* wgsl */ `
// Device depth is affine on a triangle. Prefer the centered derivative when
// the two slopes agree. At a crease, use the neighbor closest in depth.
fn rcReceiverSlope(pixel: vec2i, stepPx: vec2i, z: f32) -> vec2f {
    let hi = vec2i(rcFrame.bufferDimensions) - 1;
    let a = max(pixel - stepPx, vec2i(0));
    let b = min(pixel + stepPx, hi);
    let za = rcLoadDepth(vec2u(a));
    let zb = rcLoadDepth(vec2u(b));
    let sky = select(1.0, 0.0, rcFrame.reversedDepth != 0u);
    // A valid one-pixel device depth change has magnitude at most one.
    let da = select(z - za, 2.0, za == sky || all(a == pixel));
    let db = select(zb - z, 2.0, zb == sky || all(b == pixel));
    let centered = abs(da - db) <= 0.25 * max(abs(da), abs(db)) + 1.2e-7;
    let slope = select(select(db, da, abs(da) < abs(db)), 0.5 * (da + db), centered);
    return vec2f(slope, select(0.0, 1.0, centered));
}

// p is the original reconstructed world position before ray origin bias.
// n is the unit shading normal, used when the depth neighborhood is unreliable.
fn rcReceiverNormal(pixel: vec2u, p: vec3f, n: vec3f, stable: bool) -> vec3f {
    let z = rcLoadDepth(pixel);
    let sx = rcReceiverSlope(vec2i(pixel), vec2i(1, 0), z);
    let sy = rcReceiverSlope(vec2i(pixel), vec2i(0, 1), z);
    if (max(abs(sx.x), abs(sy.x)) > 1.0) { return n; }
    // Differentiate the homogeneous divide. Both tangents share a scale that
    // cancels on normalization. The second screen axis points down.
    let v = p - rcFrame.eye;
    let m = rcFrame.inverseViewProjection;
    let stepNdc = vec2f(2.0, -2.0) / vec2f(rcFrame.bufferDimensions);
    let tx = (m[0].xyz - v * m[0].w) * stepNdc.x;
    let ty = (m[1].xyz - v * m[1].w) * stepNdc.y;
    let tz = m[2].xyz - v * m[2].w;
    let dx = tx + tz * sx.x;
    let dy = ty + tz * sy.x;
    let x2 = dot(dx, dx);
    let y2 = dot(dy, dy);
    // A thin foreground object may have background on both sides.
    if (x2 > 256.0 * dot(tx, tx) || y2 > 256.0 * dot(ty, ty)) { return n; }
    // A steep one-sided slope at a fold is unreliable. A silhouette can
    // switch the chosen neighbor for just one frame without covering the
    // receiver. Use its own normal when neither side gives a shallow slope.
    if (stable && ((sx.y == 0.0 && x2 > 2.0 * dot(tx, tx)) ||
                   (sy.y == 0.0 && y2 > 2.0 * dot(ty, ty)))) { return n; }
    let g = cross(dy, dx);
    let g2 = dot(g, g);
    if (g2 <= 1e-8 * x2 * y2) { return n; }
    let ng = select(g, -g, dot(g, v) > 0.0) * inverseSqrt(g2);
    return select(n, ng, dot(ng, n) >= 0.15);
}

// Decide before drawing the current sample. Taking extra samples only after
// a miss or a hit would bias the average. Use a fresh sample pair on refinement.
fn rcRefineSphereVisibility(facing: f32, radius: f32, historyVisibility: f32, historyValid: bool) -> bool {
    let partial = historyValid && historyVisibility > 0.05 && historyVisibility < 0.95;
    return facing > -radius && (facing < radius || partial);
}
`;
