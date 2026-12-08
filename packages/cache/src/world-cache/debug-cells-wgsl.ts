/**
 * The world caches' side of the radiance cache's cells debug view (EX.1,
 * `RADIANCE_CACHE_DEBUG_VIEW.worldCacheCells`): for a surface point, which of
 * the cache's cells hold it and how full they are
 * (`worldCacheDebugCells`, world-cache.ts). Read only: the view must not
 * keep a cell alive or change what the cache learns, so neither function
 * touches a tile or a slot's age. Nothing on the caches' own path calls
 * them; the technique compiles them into its debug kernel only.
 *
 * - **The hash grid** (Capsaicin's GI-1.2) keys a cell by the arriving ray
 *   too: its direction's bin (5 per axis), whether the ray was shorter than a
 *   tile, and the cell's place in the tile projected along the direction's
 *   dominant axis (`HashGridCache_GetDesc`). A point has no single cell, so
 *   the view asks for every key a ray reaching the point's front side could
 *   have made: every direction bin a unit direction can fall in that has a
 *   direction arriving against the normal, each dominant axis the bin
 *   allows, short and long. It reports how many of those cells exist and the
 *   fill of the fullest. About a hundred `FindCell`s a pixel: a debug view's
 *   cost, not a shading path's.
 * - **SHaRC** keys a cell by position, level and the normal's bin, so a point
 *   has one cell at its own level (`sharcLevel`). The view reads that one,
 *   not the coarser cell the lookup falls back to while it is thin, so a
 *   young cell shows as one.
 */

import type { HashGridCacheBufferLayout } from './capacity.ts';
import { hashGridCacheWgsl } from './hash-grid-wgsl.ts';
import { sharcCommonWgsl, type SharcCompileOptions } from './sharc/sharc-wgsl.ts';
import { WORLD_CACHE_DEBUG_CELLS_WGSL } from './world-cache.ts';

/** The hash grid's `worldCacheDebugCells`, with its bindings in `group` (entries `HASH_GRID_CACHE_GROUP_ENTRIES`). */
export function hashGridDebugCellsWgsl(group: number, layout: HashGridCacheBufferLayout): string {
    return /* wgsl */ `
${hashGridCacheWgsl(group, layout)}
${WORLD_CACHE_DEBUG_CELLS_WGSL}
// ---- The cells debug view (EX.1; debug-cells-wgsl.ts) ----

// HashGridCache_GetDesc bins each direction component d as floor(0.5 + (0.5 d + 0.5) * 4) = floor(2 d + 2.5):
// bin b, 0 to 4, holds d in [b / 2 - 1.25, b / 2 - 0.75), centred on b / 2 - 1.
const HASHGRIDCACHE_DEBUG_BINS_PER_AXIS: u32 = 5u;
const HASHGRIDCACHE_DEBUG_BIN_HALF_WIDTH: f32 = 0.25;
// How far a direction is moved along one axis, from its bin's centre, to make that axis the dominant
// one: less than the bin's half width, so it stays in the bin.
const HASHGRIDCACHE_DEBUG_DOMINANT_NUDGE: f32 = 0.1;

// The mip-0 cell's own samples (its direct value's count, UpdateTiles), over the cap the cache keeps.
fn HashGridCache_DebugCellFill(cell_index: u32) -> f32 {
    let value = HashGridCache_UnpackRadiance(g_HashGridCache_CellValues[HASHGRIDCACHE_VALUEBUFFER + cell_index]);
    return value.w / max(g_HashGridCacheConstants.max_sample_count, 1.0);
}

fn worldCacheDebugCells(position: vec3f, normal: vec3f) -> WorldCacheDebugCells {
    var found = 0u;
    var fill = 0.0;
    let bin_count = HASHGRIDCACHE_DEBUG_BINS_PER_AXIS * HASHGRIDCACHE_DEBUG_BINS_PER_AXIS * HASHGRIDCACHE_DEBUG_BINS_PER_AXIS;
    for (var bin_index = 0u; bin_index < bin_count; bin_index++) {
        let bin = vec3u(
            bin_index % HASHGRIDCACHE_DEBUG_BINS_PER_AXIS,
            (bin_index / HASHGRIDCACHE_DEBUG_BINS_PER_AXIS) % HASHGRIDCACHE_DEBUG_BINS_PER_AXIS,
            bin_index / (HASHGRIDCACHE_DEBUG_BINS_PER_AXIS * HASHGRIDCACHE_DEBUG_BINS_PER_AXIS),
        );
        let centre = vec3f(bin) * 0.5 - 1.0;
        let low = max(centre - HASHGRIDCACHE_DEBUG_BIN_HALF_WIDTH, vec3f(-1.0));
        let high = min(centre + HASHGRIDCACHE_DEBUG_BIN_HALF_WIDTH, vec3f(1.0));
        // A ray's direction is a unit vector, so only bins whose box reaches the unit sphere occur:
        // the box's nearest point to the origin inside it, its farthest outside or on it.
        let nearest = clamp(vec3f(0.0), low, high);
        let farthest = max(abs(low), abs(high));
        if (dot(nearest, nearest) > 1.0 || dot(farthest, farthest) < 1.0) {
            continue;
        }
        // A ray that lit this side of the surface arrives against its normal: skip bins where every
        // direction leaves it (the smallest dot product over the box is not negative), which would
        // find the other side's cells on a thin, two-sided surface.
        let least_cosine = dot(select(high, low, normal > vec3f(0.0)), normal);
        if (least_cosine >= 0.0) {
            continue;
        }
        // The cell's place in its tile is projected along the direction's dominant axis. Inside one
        // bin only the axes tied for the largest centre can be dominant (another axis's bin is at
        // least 0.5 smaller, so all of its directions are smaller), so each tied axis is a key of its own.
        let largest = max(max(abs(centre.x), abs(centre.y)), abs(centre.z));
        for (var axis = 0u; axis < 3u; axis++) {
            if (abs(centre[axis]) != largest) {
                continue;
            }
            var direction = centre;
            direction[axis] += HASHGRIDCACHE_DEBUG_DOMINANT_NUDGE * sign(centre[axis]);
            // The key's short-ray flag: a ray longer than any tile, then one shorter (hit distance 0).
            for (var short_ray = 0u; short_ray < 2u; short_ray++) {
                let hit_distance = select(HASHGRIDCACHE_LOOKUP_HIT_DISTANCE, 0.0, short_ray == 1u);
                let data = HashGridCache_Data(g_HashGridCacheConstants.eye_position, position, direction, hit_distance);
                // FindCell only reads (it stops at the bucket's first empty slot); the tile is not touched.
                let cell = HashGridCache_FindCell(data);
                if (cell.cell_index != kGI1_InvalidId) {
                    found += 1u;
                    fill = max(fill, HashGridCache_DebugCellFill(cell.cell_index));
                }
            }
        }
    }
    return WorldCacheDebugCells(found, min(fill, 1.0), HashGridCache_GetCellSize(position));
}
`;
}

/** SHaRC's `worldCacheDebugCells`, with its read-only bindings in `group` (entries `SHARC_LOOKUP_GROUP_ENTRIES`). */
export function sharcDebugCellsWgsl(group: number, options: SharcCompileOptions): string {
    return /* wgsl */ `
${sharcCommonWgsl(group, options, 'read')}
${WORLD_CACHE_DEBUG_CELLS_WGSL}
// ---- The cells debug view (EX.1; debug-cells-wgsl.ts) ----

// The point's own cell: its level by distance (sharcLevel) and its normal's bin, as an insert keys it.
// Its resolved weight over minSamples, the weight a level needs before the lookup reads it.
fn worldCacheDebugCells(position: vec3f, normal: vec3f) -> WorldCacheDebugCells {
    let level = sharcLevel(position);
    let size = sharcCellSize(level);
    let slot = sharcFind(sharcKey(position, sharcNormalBin(normal), level));
    if (slot < 0) {
        return WorldCacheDebugCells(0u, 0.0, size);
    }
    let weight = g_SharcResolved[u32(slot)].w;
    // With minSamples 0 every level is read as soon as it exists, so any cell is as full as needed.
    let fill = select(1.0, weight / g_Sharc.minSamples, g_Sharc.minSamples > 0.0);
    return WorldCacheDebugCells(1u, clamp(fill, 0.0, 1.0), size);
}
`;
}
