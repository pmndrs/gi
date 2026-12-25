/**
 * Serves example X3's Sponza from the `@pmndrs/sponza` package (issue #192):
 * the examples site's `<base>assets/sponza/` holds the package's folders X3
 * loads, and nothing else of the package.
 *
 * The package is about 98 MB, in tiers and add-ons. X3 uses one tier and one
 * add-on (SPONZA_PARTS in X3's sponza-files.ts, about 82 MB), so the dev
 * server serves only their folders and the build copies only those into
 * `examples/dist`. Each folder
 * is copied whole: a `.gltf` names its `.bin` and textures by paths relative
 * to itself. Intel's `LICENSE.txt` goes beside them, with the credits the
 * licence asks for.
 *
 * Not a `public/` folder: the files stay in node_modules, pinned by the root
 * package.json, instead of in git.
 */

import { cpSync, createReadStream, existsSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, extname, join, resolve, sep } from 'node:path';
import type { Plugin } from 'vite';
import { SPONZA_PARTS, SPONZA_SITE_FOLDER } from '../../examples/together/x3-courtyard-balls/sponza-files.ts';

/** The package's folders X3 loads: the folder of each of its parts. */
const SPONZA_FOLDERS = [...new Set(SPONZA_PARTS.map((part) => part.split('/')[0]))];

/** Files from the package's top level that go with them. */
const SPONZA_TOP_FILES = ['LICENSE.txt'];

const CONTENT_TYPES: Record<string, string> = {
    '.gltf': 'model/gltf+json',
    '.bin': 'application/octet-stream',
    '.avif': 'image/avif',
    '.webp': 'image/webp',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.txt': 'text/plain; charset=utf-8',
};

/** The installed package's folder (resolved through its `exports`, which map every file). */
function packageFolder(): string {
    const require = createRequire(import.meta.url);
    return dirname(require.resolve('@pmndrs/sponza/manifest.json'));
}

/** The package file a site path under SPONZA_SITE_FOLDER names, if it is one the site serves. */
function servedFile(folder: string, sitePath: string): string | null {
    const relative = decodeURIComponent(sitePath.split('?')[0]).replace(/^\/+/, '');
    const file = resolve(folder, relative);
    if (!file.startsWith(folder + sep)) return null;
    const allowed = SPONZA_TOP_FILES.includes(relative) || SPONZA_FOLDERS.some((served) => file.startsWith(join(folder, served) + sep));
    return allowed && existsSync(file) && statSync(file).isFile() ? file : null;
}

export function sponzaPackagePlugin(): Plugin {
    let base = '/';
    let outDir = '';
    return {
        name: 'gi-sponza-package',
        configResolved(config) {
            base = config.base;
            outDir = resolve(config.root, config.build.outDir);
        },
        configureServer(server) {
            const folder = packageFolder();
            server.middlewares.use(`${base}${SPONZA_SITE_FOLDER}`, (request, response, next) => {
                const file = servedFile(folder, request.url ?? '');
                if (!file) return next();
                response.setHeader('Content-Type', CONTENT_TYPES[extname(file)] ?? 'application/octet-stream');
                response.setHeader('Content-Length', statSync(file).size);
                createReadStream(file).pipe(response);
            });
        },
        writeBundle() {
            const folder = packageFolder();
            const target = join(outDir, SPONZA_SITE_FOLDER);
            // dereference: pnpm's node_modules is links, and the site needs the files.
            for (const served of SPONZA_FOLDERS) cpSync(join(folder, served), join(target, served), { recursive: true, dereference: true });
            for (const file of SPONZA_TOP_FILES) cpSync(join(folder, file), join(target, file), { dereference: true });
        },
    };
}
