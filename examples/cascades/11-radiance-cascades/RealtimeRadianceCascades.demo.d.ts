/**
 * The Three.js port exactly as `pmndrs/upscaler`'s `examples/s5-radiance-cascades`
 * ships it (copied at upscaler commit 8179115), for the Sponza scene: there the
 * Three.js arm must be the demo itself. `RealtimeRadianceCascades.js` beside it
 * is this gallery's patched copy (moving meshes, hits stored per ray), which the
 * lamp gallery and the shutter scene keep. The demo's copy has no
 * `hitScratchBytes` and ignores `setScene`'s list of moving meshes.
 */
export { RealtimeRadianceCascades } from './RealtimeRadianceCascades.js';
