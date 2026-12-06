/**
 * Serves the test pages with vite's dev server, so a page can import
 * TypeScript (including the shared client helper) with no build step.
 */

import { createReadStream, existsSync, readdirSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { extname, join, relative, resolve, sep } from 'node:path';
import type { ServerResponse } from 'node:http';
import { createServer, searchForWorkspaceRoot, type Connect, type ViteDevServer } from 'vite';
import { EXAMPLES_SITE_BASE, EXAMPLES_SITE_DOWNLOADS, EXAMPLES_SITE_DOWNLOADS_LIST, EXAMPLES_SITE_FILES, REFERENCE_FILES } from './contract.ts';
import { optionalSiblings, optionalSiblingsPlugin } from '../optional-siblings.ts';
import { linkedSiblingEntries } from '../sibling-manifests.ts';

/** The folder served as the site root: it holds client.ts, preflight.html and pages/. */
export const SITE_ROOT = import.meta.dirname;

export interface TestSiteServer {
    /** For example http://127.0.0.1:5290 */
    origin: string;
    close(): Promise<void>;
}

/**
 * Sibling libraries from a local clone for development (`linkedSiblings`,
 * tools/sibling-manifests.ts): a required one through its `link:` dependency in
 * node_modules (none at the moment), an optional one through
 * `optionalSiblingsPlugin` (`@pathtracer/mlp` for the neural tail, P6.4). They live outside this repo, so vite serves their real folders only
 * when they are listed in `server.fs.allow`.
 */
const LINKED_SIBLINGS = [
    ...Object.keys(linkedSiblingEntries(resolve(SITE_ROOT, '../..')))
        .map((name) => resolve(SITE_ROOT, '../../node_modules', name))
        .filter((path) => existsSync(path))
        .map((path) => realpathSync(path)),
    ...optionalSiblings().flatMap((sibling) => (sibling.folder ? [sibling.folder] : [])),
];

/** Where `pnpm examples:build` writes the examples site. */
const EXAMPLES_DIST = resolve(SITE_ROOT, '../../examples/dist');

/** The downloaded models (gitignored; `pnpm assets:fetch`), for the built viewer's `?assets=` (contract.ts, EXAMPLES_SITE_DOWNLOADS). */
const DOWNLOADS_ROOT = resolve(SITE_ROOT, '../../assets/downloads');

/** The Cycles references (gitignored; `tools/reference/README.md`). */
const REFERENCES_ROOT = resolve(SITE_ROOT, '../../bench/references');

const CONTENT_TYPES: Readonly<Record<string, string>> = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json',
    '.wasm': 'application/wasm',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.svg': 'image/svg+xml',
    '.gltf': 'model/gltf+json',
    '.glb': 'model/gltf-binary',
};

/** Every file under `directory`, with its size; empty when the directory doesn't exist. */
function listFiles(directory: string): Array<{ path: string; bytes: number }> {
    if (!existsSync(directory)) return [];
    const files: Array<{ path: string; bytes: number }> = [];
    const walk = (folder: string): void => {
        for (const entry of readdirSync(folder, { withFileTypes: true })) {
            const path = join(folder, entry.name);
            if (entry.isDirectory()) walk(path);
            else files.push({ path: relative(directory, path).split(sep).join('/'), bytes: statSync(path).size });
        }
    };
    walk(directory);
    return files;
}

/**
 * Serves the files of `directory` as a static host does: a folder's
 * index.html for a path ending in `/`, 404 for anything missing (which the
 * browser logs, so the runner fails the page). No vite transforms: the
 * built files are served as they are. `anyOrigin` lets pages on other
 * origins read them (CORS), as a host for a viewer's `?assets=` must.
 */
function serveStatic(directory: string, { anyOrigin = false } = {}): Connect.NextHandleFunction {
    return (request, response: ServerResponse) => {
        if (anyOrigin) response.setHeader('Access-Control-Allow-Origin', '*');
        const urlPath = decodeURIComponent((request.url ?? '/').split('?')[0]);
        const path = resolve(directory, `.${urlPath.endsWith('/') ? `${urlPath}index.html` : urlPath}`);
        if (!path.startsWith(directory + sep) || !existsSync(path) || !statSync(path).isFile()) {
            response.statusCode = 404;
            response.end('Not found');
            return;
        }
        response.setHeader('Content-Type', CONTENT_TYPES[extname(path)] ?? 'application/octet-stream');
        response.end(readFileSync(path));
    };
}

export async function startTestSite(): Promise<TestSiteServer> {
    const server: ViteDevServer = await createServer({
        root: SITE_ROOT,
        // Do not pick up a vite config from the repo: the test site is self-contained.
        configFile: false,
        logLevel: 'warn',
        appType: 'mpa',
        // The published names, pointed at the source as the examples' own config does, so a page can
        // run examples/three as a user writes it (`@pmndrs/gi/three`).
        resolve: {
            alias: [
                { find: /^@pmndrs\/gi$/, replacement: resolve(SITE_ROOT, '../../packages/gi/src/index.ts') },
                { find: /^@pmndrs\/gi\/(core|ddgi|three|radiance-cascades)$/, replacement: resolve(SITE_ROOT, '../../packages/gi/src/$1.ts') },
            ],
        },
        // The pages have no npm dependencies; skip the dependency pre-bundling scan.
        optimizeDeps: { noDiscovery: true, include: [] },
        server: {
            host: '127.0.0.1',
            port: 5290,
            // Take the next free port if a dev server is already running.
            strictPort: false,
            // Pages are reloaded by the runner; hot reload would only add noise.
            hmr: false,
            fs: { allow: [searchForWorkspaceRoot(SITE_ROOT), ...LINKED_SIBLINGS] },
            watch: null,
        },
        plugins: [
            optionalSiblingsPlugin(),
            {
                // The built examples site, as a static subdirectory (contract.ts, EXAMPLES_SITE_BASE).
                name: 'examples-site',
                configureServer(devServer) {
                    // Only these explicitly selected inputs are exposed to the local comparison page.
                    const upstream = process.env.GI_CHANDRA_ROOT;
                    const inputs = new Map<string, string | undefined>([
                        ['/sponza.obj', upstream && join(upstream, 'assets/sponza.obj')],
                        ['/diffuse.f32', process.env.GI_CHANDRA_LINEAR],
                        ['/primary.u8', process.env.GI_CHANDRA_PRIMARY],
                        ['/specular.f32', process.env.GI_CHANDRA_SPECULAR],
                    ]);
                    devServer.middlewares.use('/rc-chandra-input', (request, response) => {
                        if (request.url === '/inputs.json') {
                            response.setHeader('Content-Type', 'application/json');
                            response.end(JSON.stringify([...inputs].filter(([, file]) => file && existsSync(file)).map(([url]) => url)));
                            return;
                        }
                        const file = inputs.get(request.url ?? '');
                        if (!file || !existsSync(file)) {
                            response.statusCode = 404;
                            response.end();
                            return;
                        }
                        response.setHeader('Content-Type', 'application/octet-stream');
                        createReadStream(file).on('error', error => response.destroy(error)).pipe(response);
                    });
                    devServer.middlewares.use(EXAMPLES_SITE_FILES, (_request, response) => {
                        response.setHeader('Content-Type', 'application/json');
                        response.end(JSON.stringify(listFiles(EXAMPLES_DIST)));
                    });
                    devServer.middlewares.use(EXAMPLES_SITE_BASE, serveStatic(EXAMPLES_DIST));
                    // The downloads, as a host a built viewer's `?assets=` names would serve them.
                    devServer.middlewares.use(EXAMPLES_SITE_DOWNLOADS_LIST, (_request, response) => {
                        const folders = existsSync(DOWNLOADS_ROOT) ? readdirSync(DOWNLOADS_ROOT, { withFileTypes: true }).filter((entry) => entry.isDirectory()).map((entry) => entry.name) : [];
                        response.setHeader('Content-Type', 'application/json');
                        response.end(JSON.stringify(folders));
                    });
                    devServer.middlewares.use(EXAMPLES_SITE_DOWNLOADS, serveStatic(DOWNLOADS_ROOT, { anyOrigin: true }));
                },
            },
            {
                // One scene's reference files (contract.ts, REFERENCE_FILES).
                name: 'reference-files',
                configureServer(devServer) {
                    devServer.middlewares.use(REFERENCE_FILES, (request, response) => {
                        const scene = new URL(request.url ?? '', 'http://localhost').searchParams.get('scene') ?? '';
                        response.setHeader('Content-Type', 'application/json');
                        const valid = /^[a-z0-9-]+$/.test(scene);
                        const folder = join(REFERENCES_ROOT, scene);
                        response.end(JSON.stringify({ url: `/@fs/${folder.split(sep).join('/')}`, files: valid ? listFiles(folder) : [] }));
                    });
                },
            },
            {
                // Chrome asks for /favicon.ico on every page and logs a 404 as a
                // console error, which the runner would count as a failure.
                name: 'no-favicon-404',
                configureServer(devServer) {
                    devServer.middlewares.use('/favicon.ico', (_request, response) => {
                        response.statusCode = 204;
                        response.end();
                    });
                },
            },
        ],
    });
    await server.listen();
    const origin = server.resolvedUrls?.local[0]?.replace(/\/$/, '');
    if (!origin) {
        await server.close();
        throw new Error('The vite test server started but reported no local address.');
    }
    return { origin, close: () => server.close() };
}
