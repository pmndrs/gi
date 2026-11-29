/**
 * How many probes, directions and table entries each cascade holds, and
 * where each cascade's share starts in the pooled arrays.
 *
 * Storage follows section 6 of the paper: one hash table per cascade maps a
 * cell's key to a slot in a pool of probes. The tables are small and rebuilt
 * every frame. The pool is large (every direction of every probe) and keeps
 * a probe's light while the probe lives.
 */

import { directionCount, polarResolution, type SplitRcSettings } from './settings.ts';

/** Texels along each side of a probe's octahedral irradiance map (section 6: "a 6x6 octahedral-mapped irradiance field"). */
export const IRRADIANCE_SIZE = 6;
export const IRRADIANCE_TEXELS = IRRADIANCE_SIZE * IRRADIANCE_SIZE;

/** Table entries per probe a cascade can hold. Chandra's tables hold four entries a probe (`cache.rs:240`), so lookups stay short. */
export const TABLE_ENTRIES_PER_PROBE = 4;

/** The fewest probes a cascade holds, however few the first cascade has. */
const MIN_CASCADE_CAPACITY = 64;

export interface CascadeLayout {
    /** Directions along the polar axis (Θₙ). */
    theta: number;
    /** Directions per probe (2 Θₙ²). */
    bins: number;
    /**
     * Merged values per probe. The first cascade keeps one per direction, for
     * shading. A higher cascade is only ever read by the cascade below, which
     * wants the average of four directions (Eq. 7), so it stores that average
     * directly: a quarter as many values (section 6, "pre-averaging").
     */
    mergedValues: number;
    /** Most probes. */
    capacity: number;
    /** Hash-table entries, a power of two. */
    tableSize: number;
    /** First table entry, within one frame's tables. */
    tableOffset: number;
    /** First probe slot. */
    slotOffset: number;
    /** First direction. */
    binOffset: number;
    /** First merged value. */
    mergedOffset: number;
}

export interface SplitRcLayout {
    cascades: CascadeLayout[];
    /** Table entries of all cascades, for one frame. Two frames' tables are kept. */
    tableEntries: number;
    /** Probe slots of all cascades. */
    slots: number;
    /** Directions of all probes of all cascades. */
    bins: number;
    /** Merged values of all probes of all cascades. */
    mergedValues: number;
    /** Irradiance texels of the first cascade's probes. */
    irradianceTexels: number;
}

/**
 * Most probes of a cascade.
 *
 * On a flat surface a coarser cell holds four finer probes, and Chandra sizes
 * each cascade at a quarter of the one below (`cache.rs:256`). At edges and on
 * thin geometry a coarser cell holds fewer, so a quarter runs out first there.
 * The Three.js port measured about three finer probes a cell in its courtyard
 * and sizes by a third, with a quarter spare. We take the port's larger size.
 */
export function cascadeCapacity(maxProbes: number, cascade: number): number {
    if (cascade === 0) return maxProbes;
    return Math.max(Math.ceil((maxProbes * 1.25) / 3 ** cascade), MIN_CASCADE_CAPACITY);
}

export function splitRcLayout(settings: SplitRcSettings): SplitRcLayout {
    const cascades: CascadeLayout[] = [];
    let tableEntries = 0;
    let slots = 0;
    let bins = 0;
    let mergedValues = 0;
    for (let cascade = 0; cascade < settings.cascades; cascade++) {
        const capacity = cascadeCapacity(settings.maxProbes, cascade);
        const tableSize = 2 ** Math.ceil(Math.log2(capacity * TABLE_ENTRIES_PER_PROBE));
        const binCount = directionCount(settings, cascade);
        const merged = cascade === 0 ? binCount : binCount / 4;
        cascades.push({
            theta: polarResolution(settings, cascade),
            bins: binCount,
            mergedValues: merged,
            capacity,
            tableSize,
            tableOffset: tableEntries,
            slotOffset: slots,
            binOffset: bins,
            mergedOffset: mergedValues,
        });
        tableEntries += tableSize;
        slots += capacity;
        bins += capacity * binCount;
        mergedValues += capacity * merged;
    }
    const irradianceTexels = cascades[0].capacity * IRRADIANCE_TEXELS;
    // Every index into the pools is a 32-bit integer on the GPU.
    for (const [name, count] of Object.entries({ tableEntries: tableEntries * 2, slots, bins, mergedValues, irradianceTexels })) {
        if (!Number.isSafeInteger(count) || count > 0xffffffff) {
            throw new RangeError(`Split RC ${name} (${count}) exceeds 32-bit addressing; lower maxProbes, cascades or directions`);
        }
    }
    return { cascades, tableEntries, slots, bins, mergedValues, irradianceTexels };
}
