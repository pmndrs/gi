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
 * Each part goes through these steps, in this order. All are
 * `@gltf-transform/cli` commands (pinned below, run with npx), except the
 * third and the choice of textures in the first, which use the same
 * version's library, and the seventh, which uses meshoptimizer's.
 *
 * 1. `resize` the textures of the materials in HALF_RESOLUTION_MATERIALS to
 *    512 × 512 (issue #192): at every view X3's camera can reach, their full
 *    resolution never reaches the screen (see the list). A texture is only
 *    halved when every material that uses it is on the list
 *    (./texture-resolution.ts). This runs on the source `.gltf`, whose
 *    textures still have their file names.
 * 2. `optimize` with textures and compression left out: dedup, instance,
 *    palette, flatten, weld, prune and sparse. Its `join` waits for step 3,
 *    and its `simplify` is off because it changed how surfaces reflect
 *    (issue #92): it only looks at positions, so it moved vertex normals by
 *    32° and texture coordinates by 3.5 texels at the 95th percentile.
 *    `flatten` keeps each node's matrix, and `weld` changes no vertex
 *    attribute on this source: renders of their output match the source's
 *    pixel for pixel.
 * 3. Join (issue #192), which merges meshes that share a material into one
 *    draw each, in three parts:
 *    - Bake each mesh node's transform into its vertices, leaving the node at
 *      the identity (./bake-node-transforms.ts). `join` would do it itself,
 *      but 4.5.1 rotates tangents wrongly there (`applyTangentMatrix`
 *      overwrites x before it computes y and z): every node in Sponza is
 *      rotated, so 62% of the curtains' tangents came out more than 1° off
 *      (median 32°), and the normal maps lit the fabric from the wrong side
 *      (#92, #188). Nodes whose vertex streams are shared keep their
 *      transforms and stay out of the join. Joining takes the draws from
 *      448 to 77 and costs 6.5 MB of download (DECISIONS 2026-12-06).
 *    - Quantize the texture coordinates that lie in [0, 1] to 12 bits, as
 *      step 6 would anyway. `quantize` leaves coordinates outside [0, 1] as
 *      floats, so a joined primitive with any such vertex would keep all its
 *      coordinates as floats; quantizing first keeps the two kinds apart,
 *      because `join` only merges primitives whose attributes have the same
 *      type.
 *    - `join` the nodes at the identity. It moves none of their vertices,
 *      so the source's tangents arrive as they were.
 *    - Store the texture coordinates still left as floats as signed 16-bit
 *      where they fit [−1, 1], moved by whole texture repeats where every
 *      texture they read repeats (./quantize-wide-texcoords.ts; issue #192).
 *      Three sets take it (the curtains' `curtain_03`, the doors' metal), 0.5
 *      MB less; renders don't change. The biggest float set, `curtain_01`,
 *      runs from −0.027 to 1.003 and can't fit without a texture transform.
 * 4. `webp` on the normal maps only, near-lossless. Lossy WebP turns the
 *    fabric's weave into smears at any quality: it always stores colour at
 *    half resolution (4:2:0), and a normal map keeps its X and Y in colour.
 * 5. `webp` on the remaining PNG textures (base colour, metal/roughness and
 *    the palette swatches), lossy at the CLI's default quality.
 * 6. `meshopt`: geometry quantized and compressed (`EXT_meshopt_compression`,
 *    decoded by three's `MeshoptDecoder`, no wasm to host). Its 8-bit
 *    octahedral normals and tangents are off by 0.3° on average and 0.65°
 *    at the 95th percentile, too little to see.
 * 7. Re-encode `meshopt`'s vertex streams with meshoptimizer's codec version
 *    1 under `KHR_meshopt_compression` (./meshopt-codec-v1.ts; issue #192):
 *    the CLI writes only the older EXT extension, which allows version 0.
 *    Lossless (every stream decodes to the same bytes) and 3.4 MB smaller on
 *    disk. Not a smaller download from GitHub Pages, which gzips `.glb`
 *    files: gzip had already been taking that redundancy out.
 *
 * The textures are 1024 × 1024 in the 1k conversion, and all but step 1's
 * keep that. The output is deterministic for one CLI version. The
 * measurements behind these choices are in PROGRESS (issues #92 and #192).
 */

import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { join as joinMeshes, quantize } from '@gltf-transform/functions';
import { bakeMeshNodeTransforms, isAtIdentity } from './bake-node-transforms.ts';
import { reencodeMeshoptWithCodecV1 } from './meshopt-codec-v1.ts';
import { quantizeWideTexcoords } from './quantize-wide-texcoords.ts';
import { chooseTexturesToHalve, uriPattern } from './texture-resolution.ts';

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

/**
 * The materials whose textures (base colour, metal/roughness and normal map)
 * go from 1024 to 512 texels a side in step 1 (issue #192).
 *
 * How they were picked: X3 draws at most 1280 × 720 pixels and its camera
 * only orbits and zooms around one point on the atrium floor, (8, 1, 0),
 * with panning off. A scratch page rendered 107 such views (5 distances from
 * 2.5 to 16 m, every 20° round, 5 heights, inside the atrium or the east
 * hall), writing for each pixel its material and the mip level the GPU
 * picks for a 1024-texel texture there. On every material below, the full
 * resolution (level 0) outweighs level 1 on at most 0.1% of the pixels it
 * covers over all the views, and is blended in at all on at most 3%: the
 * rest of the time the GPU already samples level 1, which is what a
 * 512-texel texture holds. So halving them saves download without changing
 * what X3 shows. Most sit high up (the second floor's columns, the
 * ceilings, the roof) or at the far ends (the doors, the lion fountain).
 *
 * Kept at 1024 because level 0 does show: the curtains (level 0 outweighs
 * level 1 on 33-58% of their pixels), the floor (0.4%, but up to 7% blended
 * in, and the balls roll on it), and the stone walls, trims and door frames
 * near the camera (0.3-19%). The per-material shares are in
 * progress/2026-12-06-issue-192-texture-resolution.md.
 */
const HALF_RESOLUTION_MATERIALS = [
    'ceiling_plaster_01',
    'ceiling_plaster_02',
    'column_1stfloor',
    'column_brickwall_01',
    'column_head_2ndfloor_02',
    'column_head_2ndfloor_03',
    'metal_door',
    'ornament_01',
    'ornament_lion',
    'roof_tiles_01',
    'stone_trims_02',
    'window_frame_01',
    'wood_01',
    'wood_door_01',
];
const HALF_RESOLUTION = '512';
/**
 * Step 3's signed texture coordinates: all 16 bits, a step of 1/32,767 (0.03
 * of a texel on a 1024 texture). 13 bits would match the other coordinates'
 * step, but saves only 19 KB more.
 */
const WIDE_TEXCOORD_BITS = 16;

const downloads = resolve(process.argv[2] ?? 'assets/downloads');
const outFolder = resolve(process.argv[3] ?? 'examples/public/assets/sponza');
mkdirSync(outFolder, { recursive: true });

function gltfTransform(args: string[]): void {
    // npx is a .cmd on Windows, so it runs through the shell.
    execFileSync('npx', ['-y', CLI, ...args], { stdio: ['ignore', 'inherit', 'inherit'], shell: process.platform === 'win32' });
}

/**
 * Step 1: halves the textures that only HALF_RESOLUTION_MATERIALS use, or
 * copies the part as it is if it has none. Returns the listed materials this
 * part doesn't have, so a name that no part has (a typo, or a changed source)
 * can be caught.
 */
async function halveTextures(input: string, output: string): Promise<string[]> {
    const document = await new NodeIO().registerExtensions(ALL_EXTENSIONS).read(input);
    const { halved, sharedWithKept, missingMaterials } = chooseTexturesToHalve(document, HALF_RESOLUTION_MATERIALS);
    const listedHere = HALF_RESOLUTION_MATERIALS.length - missingMaterials.length;
    console.log(`halving ${halved.length} textures of ${listedHere} listed materials`);
    for (const texture of sharedWithKept) console.warn(`keeping ${texture.getURI()} at full size: a material that isn't listed uses it too`);
    const pattern = uriPattern(halved);
    if (pattern) gltfTransform(['resize', input, output, '--pattern', pattern, '--width', HALF_RESOLUTION, '--height', HALF_RESOLUTION]);
    else gltfTransform(['copy', input, output]);
    return missingMaterials;
}

/** Step 3: reads a part, joins its meshes (keeping their tangents) and writes it back out. */
async function joinKeepingTangents(input: string, output: string): Promise<void> {
    // Every extension registered, so the source's (its lights) survive the round trip.
    const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
    const document = await io.read(input);
    const { bakedNodes, keptNodes } = bakeMeshNodeTransforms(document);
    console.log(`baked the transforms of ${bakedNodes} mesh nodes; ${keptNodes} share vertex streams and keep theirs`);
    // The same 12 bits as step 6's `meshopt` (its default), so step 6 leaves these coordinates as they are.
    await document.transform(quantize({ pattern: /^TEXCOORD_/, quantizeTexcoord: 12 }), joinMeshes({ filter: isAtIdentity }));
    const wide = quantizeWideTexcoords(document, { bits: WIDE_TEXCOORD_BITS });
    console.log(`texture coordinates outside [0, 1]: ${wide.quantizedSets} sets (${wide.quantizedVertices} vertices) to signed 16-bit, ${wide.shiftedSets} of them moved by whole repeats; ${wide.keptSets} sets (${wide.keptVertices} vertices) stay float`);
    await io.write(output, document);
}

/** Step 7: the meshopt vertex streams in codec version 1, under KHR_meshopt_compression. */
async function reencodeWithCodecV1(file: string): Promise<void> {
    const { glb, report } = await reencodeMeshoptWithCodecV1(readFileSync(file));
    writeFileSync(file, glb);
    console.log(`codec v1: ${report.vertexStreams} vertex streams, ${report.vertexBytesBefore} → ${report.vertexBytesAfter} bytes`);
}

const workFolder = mkdtempSync(join(tmpdir(), 'sponza-web-'));
// Listed materials that no part has so far; each part removes the ones it has.
let listedButNowhere = new Set(HALF_RESOLUTION_MATERIALS);
try {
    for (const part of PARTS) {
        const resized = join(workFolder, `resized-${part.output}`);
        const geometry = join(workFolder, `geometry-${part.output}`);
        const joined = join(workFolder, `joined-${part.output}`);
        const normalMaps = join(workFolder, `normal-maps-${part.output}`);
        const allTextures = join(workFolder, `all-textures-${part.output}`);
        const output = join(outFolder, part.output);

        const missingHere = new Set(await halveTextures(join(downloads, part.input), resized));
        listedButNowhere = new Set([...listedButNowhere].filter((name) => missingHere.has(name)));
        gltfTransform(['optimize', resized, geometry, '--join', 'false', '--simplify', 'false', '--compress', 'false', '--texture-compress', 'false']);
        await joinKeepingTangents(geometry, joined);
        gltfTransform(['webp', joined, normalMaps, '--slots', 'normalTexture', '--near-lossless', 'true', '--quality', WEBP.normalMapNearLosslessLevel]);
        // The normal maps are WebP by now, so `--formats png` picks up every other texture.
        gltfTransform(['webp', normalMaps, allTextures, '--formats', 'png']);
        gltfTransform(['meshopt', allTextures, output]);
        await reencodeWithCodecV1(output);

        console.log(`${part.output}: ${(statSync(output).size / 2 ** 20).toFixed(2)} MiB`);
    }
} finally {
    rmSync(workFolder, { recursive: true, force: true });
}
if (listedButNowhere.size > 0) throw new Error(`HALF_RESOLUTION_MATERIALS names materials neither part has: ${[...listedButNowhere].join(', ')}`);
