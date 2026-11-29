/**
 * The compressed web copy of Intel's New Sponza that example X3 serves
 * (examples/together/x3-courtyard-balls; DECISIONS 2026-11-29), rebuilt
 * from the 1k conversion `pnpm assets:fetch` makes:
 *
 *   node tools/assets/sponza-web.ts [downloads folder] [output folder]
 *
 * Defaults: `assets/downloads` and `examples/public/assets/sponza`. It reads
 * the base package and the curtains add-on (the same two parts and places
 * as scenes/manifests/sponza.json, both at the origin) and writes
 * `sponza-main.glb` and `sponza-curtains.glb` there. It never writes into
 * the downloads folder.
 *
 * Each part goes through one `@gltf-transform/cli` `optimize` (pinned below,
 * run with npx): dedup, instance, flatten, join, weld, prune and the rest of
 * its defaults; a light mesh simplification (error 0.0001 of each mesh's
 * size); every texture to WebP at the conversion's 1024 × 1024; and the
 * geometry quantized and compressed with meshopt (`EXT_meshopt_compression`,
 * decoded by three's `MeshoptDecoder`, no wasm to host).
 *
 * The output is deterministic for one CLI version. The attempts and their
 * sizes are in the X3 PR notes.
 */

import { execFileSync } from 'node:child_process';
import { mkdirSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';

const CLI = '@gltf-transform/cli@4.5.1';
const PARTS = [
    { input: 'sponza-intel/main_sponza_1k/NewSponza_Main_1k.gltf', output: 'sponza-main.glb' },
    { input: 'sponza-intel-curtains/pkg_a_curtains_1k/NewSponza_Curtains_1k.gltf', output: 'sponza-curtains.glb' },
];
const SIMPLIFY_ERROR = '0.0001';

const downloads = resolve(process.argv[2] ?? 'assets/downloads');
const outFolder = resolve(process.argv[3] ?? 'examples/public/assets/sponza');
mkdirSync(outFolder, { recursive: true });

for (const part of PARTS) {
    const output = join(outFolder, part.output);
    // npx is a .cmd on Windows, so it runs through the shell.
    execFileSync(
        'npx',
        ['-y', CLI, 'optimize', join(downloads, part.input), output, '--compress', 'meshopt', '--texture-compress', 'webp', '--texture-size', '1024', '--simplify', 'true', '--simplify-error', SIMPLIFY_ERROR],
        { stdio: ['ignore', 'inherit', 'inherit'], shell: process.platform === 'win32' },
    );
    console.log(`${part.output}: ${(statSync(output).size / 2 ** 20).toFixed(2)} MiB`);
}
