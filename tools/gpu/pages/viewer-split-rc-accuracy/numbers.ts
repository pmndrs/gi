/**
 * The numbers `viewer-split-rc-accuracy` reports, as pure functions on
 * per-sample RGB values, so they run in the page and in vitest alike.
 *
 * The page takes its samples on a grid over the screen (one pixel every
 * `stride` pixels each way), so a "sample image" is `columns × rows` RGB
 * values, row 0 at the top. The whole-view numbers are the radiance-cache
 * accuracy page's (`accuracyNumbers`: tools/compare's definitions) taken on
 * that image: bias of the mean, and the mean and 95th-percentile error of
 * 8 × 8-sample blocks, which are 8 × stride pixels wide on screen.
 */

import { accuracyNumbers, BLOCK, type AccuracyNumbers, type RgbImage } from '../radiance-cache-accuracy/accuracy.ts';

/** What the surface match found at a sample (`reference.ts`, `SAMPLE_STATUS_WGSL` has the same numbers). */
export const SAMPLE_STATUS = {
    /** Nothing drawn at the pixel: the sky, or the far plane. */
    sky: 0,
    /** GI's first surface along the pixel's ray is the one three drew: the sample is compared. */
    matched: 1,
    /** GI's first surface is nearer than three's (a cut-out GI reads as solid, say): not compared. */
    giNearer: 2,
    /** GI has no surface where three drew one, or only a farther one (a mesh GI leaves out, the sky dome): not compared. */
    giFarther: 3,
    /**
     * Another surface lies in front of the sample, along its normal, nearer than Split RC lifts a ray's start
     * off it (`GapClearance` in `reference.ts`): a gap the technique's rays start beyond, and the reference's
     * inside. Not compared: the two answer different questions there.
     */
    inGap: 4,
} as const;

/** Where the samples are on screen. */
export interface SampleGrid {
    readonly columns: number;
    readonly rows: number;
    /** Pixels between samples, each way; a sample is the middle pixel of its stride × stride cell. */
    readonly stride: number;
}

/** The block of `accuracyNumbers`, in screen pixels. */
export function blockPixels(grid: SampleGrid): number {
    return BLOCK * grid.stride;
}

/** Rec. 709 luminance of an RGB triple. */
export function luminance(red: number, green: number, blue: number): number {
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
}

/** One technique's irradiance (or the reference's) at every sample, interleaved RGB. */
export function sampleImage(grid: SampleGrid, rgb: Float32Array): RgbImage {
    if (rgb.length !== grid.columns * grid.rows * 3) throw new Error(`${rgb.length} values for a ${grid.columns} × ${grid.rows} sample grid`);
    return { width: grid.columns, height: grid.rows, rgb };
}

/** A technique's irradiance against the reference's over the compared samples (`mask`, 1 = compared). */
export function againstReference(grid: SampleGrid, reference: Float32Array, test: Float32Array, mask: Uint8Array): AccuracyNumbers {
    return accuracyNumbers(sampleImage(grid, reference), sampleImage(grid, test), mask);
}

/** How the samples' surface match went, as shares. */
export interface MatchShares {
    readonly samples: number;
    /** Of all samples: nothing drawn. */
    readonly sky: number;
    /** Of the samples on a surface three drew: compared, GI nearer, GI farther. */
    readonly matched: number;
    readonly giNearer: number;
    readonly giFarther: number;
    readonly inGap: number;
}

export function matchShares(status: Uint32Array): MatchShares {
    const counts = [0, 0, 0, 0, 0];
    for (const value of status) counts[value] = (counts[value] ?? 0) + 1;
    const surfaces = status.length - counts[SAMPLE_STATUS.sky];
    const ofSurfaces = (count: number): number => (surfaces > 0 ? count / surfaces : 0);
    return {
        samples: status.length,
        sky: status.length > 0 ? counts[SAMPLE_STATUS.sky] / status.length : 0,
        matched: ofSurfaces(counts[SAMPLE_STATUS.matched]),
        giNearer: ofSurfaces(counts[SAMPLE_STATUS.giNearer]),
        giFarther: ofSurfaces(counts[SAMPLE_STATUS.giFarther]),
        inGap: ofSurfaces(counts[SAMPLE_STATUS.inGap]),
    };
}

/** One technique's numbers on one material. */
export interface MaterialTechniqueNumbers {
    /** Mean luminance of the irradiance over the material's compared samples. */
    readonly mean: number;
    /** sum(T − R) / sum(R) over the material's samples and the three channels: the bias of the mean, as for the whole view. */
    readonly bias: number;
}

export interface MaterialRow {
    /** The platform's material slot (`GiSurface.material`). */
    readonly slot: number;
    /** The material's label (its three name), or `slot <n>` without one. */
    readonly name: string;
    readonly samples: number;
    /** Of the view's compared samples. */
    readonly share: number;
    /** Mean luminance of GI's albedo there: dark materials turn a gap in light into a larger gap on screen. */
    readonly albedo: number;
    /** Mean luminance of the reference's irradiance. */
    readonly reference: number;
    readonly techniques: Readonly<Record<string, MaterialTechniqueNumbers>>;
}

/** What `materialRows` reads, per compared sample. */
export interface MaterialInputs {
    /** Material slot per sample. */
    readonly slots: Uint32Array;
    /** 1 where the sample is compared. */
    readonly mask: Uint8Array;
    /** GI's albedo per sample, interleaved RGB. */
    readonly albedo: Float32Array;
    readonly reference: Float32Array;
    /** Each technique's irradiance per sample, interleaved RGB. */
    readonly techniques: Readonly<Record<string, Float32Array>>;
    readonly name: (slot: number) => string | undefined;
}

/**
 * The view's materials with at least `minSamples` compared samples, the
 * largest first: each one's reference and each technique's mean luminance
 * and bias. Smaller materials are left out of the table (their numbers are
 * mostly the reference's noise) but stay in the whole-view numbers.
 */
export function materialRows(inputs: MaterialInputs, minSamples: number): MaterialRow[] {
    interface Sums {
        samples: number;
        albedo: number;
        referenceLuminance: number;
        referenceSum: number;
        testLuminance: Map<string, number>;
        testSum: Map<string, number>;
    }
    const bySlot = new Map<number, Sums>();
    const names = Object.keys(inputs.techniques);
    let compared = 0;
    for (let sample = 0; sample < inputs.slots.length; sample++) {
        if (!inputs.mask[sample]) continue;
        compared++;
        const slot = inputs.slots[sample];
        let sums = bySlot.get(slot);
        if (!sums) {
            sums = { samples: 0, albedo: 0, referenceLuminance: 0, referenceSum: 0, testLuminance: new Map(), testSum: new Map() };
            bySlot.set(slot, sums);
        }
        const base = sample * 3;
        const reference = inputs.reference;
        sums.samples++;
        sums.albedo += luminance(inputs.albedo[base], inputs.albedo[base + 1], inputs.albedo[base + 2]);
        sums.referenceLuminance += luminance(reference[base], reference[base + 1], reference[base + 2]);
        sums.referenceSum += reference[base] + reference[base + 1] + reference[base + 2];
        for (const name of names) {
            const test = inputs.techniques[name];
            sums.testLuminance.set(name, (sums.testLuminance.get(name) ?? 0) + luminance(test[base], test[base + 1], test[base + 2]));
            sums.testSum.set(name, (sums.testSum.get(name) ?? 0) + test[base] + test[base + 1] + test[base + 2]);
        }
    }
    const rows: MaterialRow[] = [];
    for (const [slot, sums] of bySlot) {
        if (sums.samples < minSamples) continue;
        const techniques: Record<string, MaterialTechniqueNumbers> = {};
        for (const name of names) {
            const testSum = sums.testSum.get(name) ?? 0;
            techniques[name] = {
                mean: (sums.testLuminance.get(name) ?? 0) / sums.samples,
                bias: sums.referenceSum > 0 ? (testSum - sums.referenceSum) / sums.referenceSum : Number.NaN,
            };
        }
        rows.push({
            slot,
            name: inputs.name(slot) ?? `slot ${slot}`,
            samples: sums.samples,
            share: compared > 0 ? sums.samples / compared : 0,
            albedo: sums.albedo / sums.samples,
            reference: sums.referenceLuminance / sums.samples,
            techniques,
        });
    }
    return rows.sort((a, b) => b.samples - a.samples);
}

/** Values in an array that are not finite, and finite ones below zero: irradiance has neither. */
export function badValues(values: Float32Array): { nonFinite: number; negative: number } {
    let nonFinite = 0;
    let negative = 0;
    for (const value of values) {
        if (!Number.isFinite(value)) nonFinite++;
        else if (value < 0) negative++;
    }
    return { nonFinite, negative };
}

/**
 * The names of the six groups `normalAxisGroups` puts samples in: the axis the
 * normal is nearest and its sign. Split RC's directions are laid out around
 * world z (`directions.ts`), so a surface facing ±z has its half of the
 * sphere split along rows of directions and one facing ±x or ±y along
 * columns: the two read light near the normal differently, which is why a
 * view is split this way.
 */
export const NORMAL_AXIS_NAMES = ['+x', '-x', '+y', '-y', '+z', '-z'] as const;

/** Each sample's group by its normal's largest component (an index into `NORMAL_AXIS_NAMES`); normals interleaved xyz. */
export function normalAxisGroups(normals: Float32Array): Uint32Array {
    const groups = new Uint32Array(normals.length / 3);
    for (let sample = 0; sample < groups.length; sample++) {
        let axis = 0;
        for (let candidate = 1; candidate < 3; candidate++) {
            if (Math.abs(normals[sample * 3 + candidate]) > Math.abs(normals[sample * 3 + axis])) axis = candidate;
        }
        groups[sample] = axis * 2 + (normals[sample * 3 + axis] < 0 ? 1 : 0);
    }
    return groups;
}

/**
 * Each sample's ring by its distance from `centre`: ring k holds distances
 * from k × width up to (k + 1) × width. Positions interleaved xyz. For telling
 * how a room's light falls off away from a doorway.
 */
export function distanceRings(positions: Float32Array, centre: readonly [number, number, number], width: number): Uint32Array {
    const rings = new Uint32Array(positions.length / 3);
    for (let sample = 0; sample < rings.length; sample++) {
        const distance = Math.hypot(positions[sample * 3] - centre[0], positions[sample * 3 + 1] - centre[1], positions[sample * 3 + 2] - centre[2]);
        rings[sample] = Math.floor(distance / width);
    }
    return rings;
}

/** The screen pixel a sample stands for: the middle pixel of its stride × stride cell (as `reference.ts` and the probe pick it). */
export function samplePixel(grid: SampleGrid, sample: number): { readonly x: number; readonly y: number } {
    const column = sample % grid.columns;
    const row = Math.floor(sample / grid.columns);
    return { x: column * grid.stride + Math.floor(grid.stride / 2), y: row * grid.stride + Math.floor(grid.stride / 2) };
}

/**
 * An image's values at every sample, interleaved RGB: the image's pixel under
 * the sample's pixel centre. The image may be another size than the screen
 * (a 1920 × 1080 Cycles reference under a 1280 × 720 page), as long as it
 * frames the same view: the sample's centre is taken as a share of the
 * screen and found in the image at the same share.
 */
export function sampleAtGrid(image: RgbImage, grid: SampleGrid, screen: { readonly width: number; readonly height: number }): Float32Array {
    const values = new Float32Array(grid.columns * grid.rows * 3);
    for (let sample = 0; sample < grid.columns * grid.rows; sample++) {
        const pixel = samplePixel(grid, sample);
        const x = Math.min(image.width - 1, Math.floor(((pixel.x + 0.5) / screen.width) * image.width));
        const y = Math.min(image.height - 1, Math.floor(((pixel.y + 0.5) / screen.height) * image.height));
        const source = (y * image.width + x) * 3;
        values.set(image.rgb.subarray(source, source + 3), sample * 3);
    }
    return values;
}

/**
 * Irradiance E turned into the light a Lambertian surface of `albedo` sends to
 * the camera, `albedo × E / π`, per sample and channel: the GI term the
 * composite adds, and the quantity a Cycles reference's GI composite holds
 * (its diffuse passes × Diffuse Colour). Weighting a technique's E with the
 * reference's own albedo compares E with E there, with bright materials
 * weighing more, as they do on screen.
 */
export function weightByAlbedo(albedo: Float32Array, irradiance: Float32Array): Float32Array {
    if (albedo.length !== irradiance.length) throw new Error(`${albedo.length} albedo values for ${irradiance.length} irradiance values`);
    const radiance = new Float32Array(irradiance.length);
    for (let index = 0; index < radiance.length; index++) radiance[index] = (albedo[index] * irradiance[index]) / Math.PI;
    return radiance;
}
