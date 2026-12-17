/**
 * How two test-view renders of one scene compare: DDGI with instanced trees
 * against DDGI with merged static trees (`ddgi-merged-statics`). Pure
 * functions on the read-back rgb images, so they are unit tested
 * (compare.test.ts).
 */

export interface ImageComparison {
    /** Plain average of every rgb value, per image. */
    readonly meanReference: number;
    readonly meanCompared: number;
    /** |compared − reference| / reference of the two means. */
    readonly meanRelative: number;
    /** Pixels whose rgb sum differs by more than `pixelTolerance` of the reference's (above the floor). */
    readonly differingShare: number;
    /** The largest per-pixel relative difference (with the same floor). */
    readonly worstRelative: number;
    readonly pixels: number;
}

/**
 * Compares two rgb images pixel by pixel. A pixel's difference is relative to
 * max(the reference's rgb sum, `floor`), so near-black pixels (deep shadow, the
 * sky in an indirect image) don't count a tiny absolute change as a big one.
 */
export function compareImages(reference: Float32Array, compared: Float32Array, pixelTolerance: number, floor: number): ImageComparison {
    if (reference.length !== compared.length || reference.length % 3 !== 0) throw new Error(`images differ in size: ${reference.length} and ${compared.length} values`);
    const pixels = reference.length / 3;
    let sumReference = 0;
    let sumCompared = 0;
    let differing = 0;
    let worst = 0;
    for (let pixel = 0; pixel < pixels; pixel++) {
        const base = pixel * 3;
        const a = reference[base] + reference[base + 1] + reference[base + 2];
        const b = compared[base] + compared[base + 1] + compared[base + 2];
        sumReference += a;
        sumCompared += b;
        const relative = Math.abs(b - a) / Math.max(a, floor);
        if (relative > pixelTolerance) differing++;
        worst = Math.max(worst, relative);
    }
    const meanReference = sumReference / reference.length;
    const meanCompared = sumCompared / compared.length;
    return {
        meanReference,
        meanCompared,
        meanRelative: meanReference > 0 ? Math.abs(meanCompared - meanReference) / meanReference : meanCompared === 0 ? 0 : Number.POSITIVE_INFINITY,
        differingShare: pixels > 0 ? differing / pixels : 0,
        worstRelative: worst,
        pixels,
    };
}

/**
 * The share of pixels whose primary ray hit a different place: the test view's
 * world positions (xyz per pixel, 0 on sky pixels) further apart than
 * `distance`. With the same trees' hits this is 0 up to grazing edges; a merged
 * group missing a mesh, or a mesh in the wrong place, shows up here first.
 */
export function movedHitShare(reference: Float32Array, compared: Float32Array, distance: number): number {
    if (reference.length !== compared.length || reference.length % 3 !== 0) throw new Error(`position images differ in size: ${reference.length} and ${compared.length} values`);
    const pixels = reference.length / 3;
    let moved = 0;
    for (let pixel = 0; pixel < pixels; pixel++) {
        const base = pixel * 3;
        const apart = Math.hypot(compared[base] - reference[base], compared[base + 1] - reference[base + 1], compared[base + 2] - reference[base + 2]);
        if (apart > distance) moved++;
    }
    return pixels > 0 ? moved / pixels : 0;
}
