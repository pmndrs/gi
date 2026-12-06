// The radiance cache's world cache (phase 3): the slot the screen cache hands its probe rays
// to, and Capsaicin's hash grid behind it (docs/internal/design/radiance-cache.md, "World cache as a slot").
export {
    checkHashGridCacheLimits,
    COMPACT_HASH_GRID_CACHE_SIZE,
    DEFAULT_HASH_GRID_CACHE_OPTIONS,
    HASH_GRID_COUNTER,
    hashGridCacheBufferLayout,
    hashGridCacheCapacity,
    type HashGridCacheBufferLayout,
    type HashGridCacheCapacity,
    type HashGridCacheOptions,
    type HashGridCacheSize,
} from './capacity.ts';
export { HashGridCache, type HashGridCacheBuffers } from './hash-grid-cache.ts';
export { HASH_GRID_CACHE_GROUP_ENTRIES } from './hash-grid-wgsl.ts';
// EX.2: a world cache's cells in use, read back late (`WorldCache.cellsInUse`).
export { type LateCount } from './late-count-readback.ts';
// Phase 6 experiment P6.1: the SHaRC-style hash cache from pmndrs/pathtracer, the slot's second backend.
export { SharcCache, type SharcCacheBuffers, type SharcCacheOptions } from './sharc/sharc-cache.ts';
export { DEFAULT_SHARC_SETTINGS, resolveSharcSettings, type SharcSettings } from './sharc/sharc-settings.ts';
export {
    WORLD_CACHE_PROBE_RAY_BYPASS,
    WORLD_CACHE_PROBE_RAY_BYTES,
    WORLD_CACHE_PROBE_RAYS_HEADER_BYTES,
    WORLD_CACHE_PROBE_RAYS_WGSL,
    WORLD_CACHE_RADIANCE_SLOT_BYTES,
    type WorldCache,
    type WorldCacheContext,
    type WorldCacheFrame,
    type WorldCacheLookup,
    type WorldCacheProbeRays,
} from './world-cache.ts';
