/**
 * The compressed web copy of Intel's New Sponza that example X3 serves
 * (examples/together/x3-courtyard-balls; DECISIONS 2026-11-29 and
 * 2026-12-05), rebuilt from the 1k conversion `pnpm assets:fetch` makes:
 *
 *   node tools/assets/sponza-web.ts [downloads folder] [output folder]
 *
 * Defaults: `assets/downloads` and `examples/public/assets/sponza`. It reads
 * the base package and the curtains add-on (the same two parts and places
 * as scenes/manifests/sponza.json, both at the origin) and writes
 * `sponza-main.glb` and `sponza-curtains.glb` there. It never writes into
 * the downloads folder; the steps between go through a temporary folder.
 *
 * Each part goes through four `@gltf-transform/cli` commands (pinned below,
 * run with npx), in this order:
 *
 * 1. `optimize` with textures and compression left out: dedup, instance,
 *    palette, flatten, weld, prune and sparse. Two of its steps are off
 *    because they changed how surfaces reflect (issue #92):
 *    - `join`: merging meshes bakes each node's rotation into its vertices,
 *      and 4.5.1 rotates tangents wrongly (`applyTangentMatrix` overwrites
 *      x before it computes y and z). Every curtain is rotated, so 62% of
 *      their tangents came out more than 1° off (median 32°), and the normal
 *      maps lit them from the wrong direction.
 *    - `simplify`: it only looks at positions, so it moved vertex normals
 *      by 32° and texture coordinates by 3.5 texels at the 95th percentile.
 *    `flatten` keeps each node's matrix, and `weld` changes no vertex
 *    attribute on this source: renders of their output match the source's
 *    pixel for pixel.
 * 2. `webp` on the normal maps only, near-lossless. Lossy WebP turns the
 *    fabric's weave into smears at any quality: it always stores colour at
 *    half resolution (4:2:0), and a normal map keeps its X and Y in colour.
 * 3. `webp` on the remaining PNG textures (base colour, metal/roughness and
 *    the palette swatches), lossy at the CLI's default quality.
 * 4. `meshopt`: geometry quantized and compressed (`EXT_meshopt_compression`,
 *    decoded by three's `MeshoptDecoder`, no wasm to host). Its 8-bit
 *    octahedral normals and tangents are off by 0.3° on average and 0.65°
 *    at the 95th percentile, too little to see.
 *
 * The textures are already 1024 × 1024 in the 1k conversion, so nothing is
 * resized. The output is deterministic for one CLI version. The
 * measurements behind these choices are in PROGRESS (issue #92).
 */

import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const CLI = '@gltf-transform/cli@4.5.1';
const PARTS = [
    { input: 'sponza-intel/main_sponza_1k/NewSponza_Main_1k.gltf', output: 'sponza-main.glb' },
    { input: 'sponza-intel-curtains/pkg_a_curtains_1k/NewSponza_Curtains_1k.gltf', output: 'sponza-curtains.glb' },
];
const WEBP = {
    /**
     * Near-lossless WebP's preprocessing level for the normal maps (sharp's
     * `quality` when `nearLossless` is on: 100 is lossless, lower lets it
     * round more pixel values before the lossless coder). At 60 no channel
     * of any normal map moves by more than 2 of 255 levels, under 1° of
     * normal. Renders at 60 differ from those at sharp's default 80 by
     * 0.2-0.4 of 255 levels on average, with under 0.05% of pixels off by
     * more than 8, and the copy is 7.6 MB smaller.
     */
    normalMapNearLosslessLevel: '60',
};

const downloads = resolve(process.argv[2] ?? 'assets/downloads');
const outFolder = resolve(process.argv[3] ?? 'examples/public/assets/sponza');
mkdirSync(outFolder, { recursive: true });

function gltfTransform(args: string[]): void {
    // npx is a .cmd on Windows, so it runs through the shell.
    execFileSync('npx', ['-y', CLI, ...args], { stdio: ['ignore', 'inherit', 'inherit'], shell: process.platform === 'win32' });
}

const workFolder = mkdtempSync(join(tmpdir(), 'sponza-web-'));
try {
    for (const part of PARTS) {
        const geometry = join(workFolder, `geometry-${part.output}`);
        const normalMaps = join(workFolder, `normal-maps-${part.output}`);
        const allTextures = join(workFolder, `all-textures-${part.output}`);
        const output = join(outFolder, part.output);

        gltfTransform(['optimize', join(downloads, part.input), geometry, '--join', 'false', '--simplify', 'false', '--compress', 'false', '--texture-compress', 'false']);
        gltfTransform(['webp', geometry, normalMaps, '--slots', 'normalTexture', '--near-lossless', 'true', '--quality', WEBP.normalMapNearLosslessLevel]);
        // The normal maps are WebP by now, so `--formats png` picks up every other texture.
        gltfTransform(['webp', normalMaps, allTextures, '--formats', 'png']);
        gltfTransform(['meshopt', allTextures, output]);

        console.log(`${part.output}: ${(statSync(output).size / 2 ** 20).toFixed(2)} MiB`);
    }
} finally {
    rmSync(workFolder, { recursive: true, force: true });
}
