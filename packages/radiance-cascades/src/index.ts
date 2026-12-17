// Split Radiance Cascades (Freeman and Sannikov), engine-free: sparse probes in
// cascades around what the screen shows (docs/radiance-cascades/SPEC.md).
// Published as `@pmndrs/gi/radiance-cascades` (packages/gi/src/radiance-cascades.ts).
//
// It runs one way: as a technique on the GI platform,
// `gi.addTechnique(new SplitRcTechnique())`, like DDGI and the radiance cache.
// The platform's tracer, sky, lights and hit shading trace its rays. Until
// pmndrs/gi#129 it could also run without the platform, through
// `SplitRadianceCascades` and a stand-alone transport on @pmndrs/raytracer;
// both are gone from here. The solver, its transport interface and the
// platform's kernels stay inside the package (its tests and the repository's
// GPU pages import them by file), so its frame layout is free to change.
export * from './technique.ts';
export { splitRcProbeBudget, SPLIT_RC_REALTIME, SPLIT_RC_LOW_MEMORY, type SplitRcLowMemoryPreset } from './presets.ts';
export type { SplitRcSettings } from './settings.ts';
export type { SplitRcHistorySettings } from './history.ts';
export type { SplitRcProbeStats, SplitRcCascadeStats, SplitRcSurfaceLightStats } from './probes.ts';
export { SHADED_FORMAT } from './wgsl/shading.ts';
export { SplitRcShadingModule } from './technique-shading.ts';
