// `@pmndrs/gi/radiance-cascades`: Split Radiance Cascades, engine-free. It runs on
// the platform from `@pmndrs/gi/core` (`gi.addTechnique(new SplitRcTechnique())`),
// or without it through `SplitRadianceCascades` and a transport.
//
// Its stand-alone transport traces with @pmndrs/raytracer, bundled here, over
// @pmndrs/bvh trees (a dependency).
export * from '@pmndrs/gi-radiance-cascades';
