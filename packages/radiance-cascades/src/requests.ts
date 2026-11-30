/**
 * The probes the screen's pixels ask for, on the CPU: the keys a pixel
 * requests, and which of them it inserts when it skips the ones its left
 * neighbour requests too (`SplitRcProbeOptions.skipRepeatedRequests`).
 *
 * The functions follow `pixelRequests` and `requestPixelProbes` in
 * `wgsl/probes.ts` line for line, so that the tests here say what the shader
 * does. The GPU page `rc-split-probes` checks that a table built with the
 * skip holds the same keys as one built without.
 *
 * Why skipping keeps the table: an insert of a key that is already in the
 * table changes nothing, so the table ends holding every key some pixel
 * inserts. A pixel skips a key only when its left neighbour requests it too.
 * Walk left from any pixel that requests a key, through the pixels that
 * request it as well: the walk stops at the row's first pixel, or at a pixel
 * whose left neighbour does not request the key. Either way that pixel does
 * not skip the key, and inserts it. So every key requested anywhere in a row
 * is inserted by some pixel of the row.
 */

import { EMPTY_KEY, keyOf, levelsOf, surfaceCell } from './cells.ts';
import type { Vec3 } from './directions.ts';
import type { SplitRcSettings } from './settings.ts';

/** A pixel's surface, or null for the background. */
export type PixelSurface = { position: Vec3; normal: Vec3 } | null;

/**
 * The keys of the first-cascade probes a pixel requests: one for each of the
 * two levels of detail `levelsOf()` gives, in that order, and `EMPTY_KEY` for
 * a level it does not use (weight 0). No cell's key equals `EMPTY_KEY`.
 */
export type PixelRequests = readonly [number, number];

/** What a background pixel, or the missing neighbour of a row's first pixel, requests: nothing. */
export const NO_REQUESTS: PixelRequests = [EMPTY_KEY, EMPTY_KEY];

/**
 * The keys a pixel requests: the probe of its surface's cell in each level
 * of detail it uses (the paper's Algorithm 1, lines 2-4, and section 4.1).
 * `pixelRequests` in `wgsl/probes.ts`.
 */
export function pixelRequests(settings: SplitRcSettings, surface: PixelSurface, camera: Vec3): PixelRequests {
    if (!surface) return NO_REQUESTS;
    const levels = levelsOf(settings, surface.position, camera);
    const keyAt = (index: number): number => {
        const { level, weight } = levels[index];
        if (weight <= 0) return EMPTY_KEY;
        return keyOf(surfaceCell(settings, surface.position, surface.normal, level, 0), level);
    };
    return [keyAt(0), keyAt(1)];
}

/**
 * The keys a pixel inserts into the table: those it requests that the pixel
 * to its left does not. `left` is that neighbour's requests, or
 * `NO_REQUESTS` for a row's first pixel and with the skip off, so that
 * every requested key is inserted.
 *
 * A key is compared with both of the neighbour's keys, not only the one at
 * the same index: a key holds its level, and the neighbour may use that
 * level at the other index. A pixel on levels L and L+1 has level L first;
 * a neighbour on levels L-1 and L has it second.
 */
export function keysToInsert(own: PixelRequests, left: PixelRequests): number[] {
    return own.filter((key) => key !== EMPTY_KEY && key !== left[0] && key !== left[1]);
}

/**
 * The keys each pixel of a row inserts, left to right, with the skip on or
 * off (`requestPixelProbes` in `wgsl/probes.ts`, for one row).
 */
export function rowInserts(row: readonly PixelRequests[], skipRepeatedRequests: boolean): number[][] {
    return row.map((own, x) => keysToInsert(own, skipRepeatedRequests && x > 0 ? row[x - 1] : NO_REQUESTS));
}
