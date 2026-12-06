/**
 * An opt-in setup for Sponza (issue #10; DECISIONS 2026-12-06): a second,
 * finer DDGI volume round the curtains, nested inside the manifest's 1 m
 * volume.
 *
 * *Why:* the curtains are single sheets of cloth with folds a few
 * centimetres deep, and light changes across a fold faster than probes 1 m
 * apart can follow. Without GTAO, textured Sponza reads 22 to 26% brighter
 * than Cycles, most of it on and around the cloth (DECISIONS 2026-11-05,
 * the curtains entry). Probes 0.25 m apart round the cloth follow it much
 * better, for real memory and a slower sweep of every probe, so this is a
 * page setting with a compare toggle, not a library default.
 *
 * Plain data (no three, no GPU): the example uses it, and so does the
 * accuracy page that measures it against Cycles
 * (`tools/gpu/pages/m4-textured-accuracy/run.ts --curtain-volume`).
 */

import type { DDGIVolumeSettings } from '@pmndrs/gi/ddgi';

/**
 * The box round the curtains, in Sponza's metres (y up, floor at 0).
 *
 * The curtain meshes' world boxes (NewSponza_Curtains_1k.gltf, every node's
 * transform applied) span x −7.9 to +8.83, y 0 to 6.2 and z −3.75 to +3.66:
 * - the ground floor's drawn curtains in both colonnades, z −3.75 to −2.45
 *   and +2.36 to +3.66, x −7.9 to +8.21, up to 4.45 m;
 * - the hanging ones under the first-floor gallery, 3.4 to 6.2 m;
 * - the one across the atrium's east end, x 7.68 to 8.83, z −2.85 to +2.85.
 *
 * One box takes them all, grown by about half a metre on x and z, so the
 * cloth's back faces (towards the arcades) have probes behind them too, and
 * up to 6.5 m. One box rather than one per colonnade: the volumes share one
 * atlas whose layers are all as wide as the widest volume (volumes.ts), and
 * every volume adds its own rows of layers, so three thin boxes would hold
 * more texture than one box with the atrium between them.
 *
 * **0.25 m across the cloth, 0.5 m up it.** The folds hang vertically, so the
 * light changes fast along x and z and slowly along y. The array layers are
 * the y rows, so this halves the layers the box adds to the atlas. Measured
 * against Cycles (m4-textured-accuracy, RTX 3060, issue #10's progress
 * entry), 0.5 m on y is no worse than 0.25 m: colonnade +9.3% and upper
 * gallery +17.9%, against +9.4% and +19.1% with 0.25 m on every axis, at
 * 35,280 probes and 192 MB of DDGI instead of 68,040 and 259 MB.
 *
 * With n probes spanning n − 1 spacings: 72 × 14 × 35 = 35,280 probes.
 */
export const CURTAIN_VOLUME: DDGIVolumeSettings = {
    center: [0.475, 3.25, 0],
    size: [17.75, 6.5, 8.5],
    spacing: [0.25, 0.5, 0.25],
    // Higher than the 1 m volume's 0: inside the box only it is read, and in
    // its fade band the coarse volume fills in (volumes.ts, "Priority").
    priority: 1,
};

/** The volumes DDGI starts with when the setup is on: the curtains' box first, then the scene's own. */
export function withCurtainVolume(sceneVolume: DDGIVolumeSettings): DDGIVolumeSettings[] {
    return [CURTAIN_VOLUME, sceneVolume];
}
