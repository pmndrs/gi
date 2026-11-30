// Split Radiance Cascades (Freeman and Sannikov), engine-free: sparse probes in
// cascades around what the screen shows (docs/radiance-cascades/SPEC.md).
// Published as `@pmndrs/gi/radiance-cascades` (packages/gi/src/radiance-cascades.ts).
//
// Two ways to run it:
// - on the GI platform: `gi.addTechnique(new SplitRcTechnique())`. The platform's
//   tracer, sky, lights and hit shading trace its rays;
// - without the platform: `SplitRadianceCascades` with a transport of your own, or
//   the stand-alone one from `createRcTransport` (./standalone), which traces with
//   @pmndrs/raytracer over @pmndrs/bvh trees.
export * from './standalone/transport.ts';
export * from './solver.ts';
export type { SplitRcSettings } from './settings.ts';
export type { SplitRcHistorySettings, SplitRcChanges } from './history.ts';
export type { SplitRcScreen, SplitRcProbeStats, SplitRcCascadeStats } from './probes.ts';
export type { SplitRcTransport, SplitRcRayJob } from './transport.ts';
export { SHADED_FORMAT } from './wgsl/shading.ts';
export { binSumsBytes, binSumsRanges, type BinSumsRanges } from './deposits.ts';
export * from './technique.ts';
export { SplitRcPositions, POSITION_FORMAT, type SplitRcPositionCamera, type SplitRcPositionInput } from './positions.ts';
export { SplitRcPlatformTransport, type SplitRcPlatformTransportOptions } from './platform-transport.ts';
export { SplitRcShadingModule } from './technique-shading.ts';
