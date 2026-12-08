/**
 * Finds a downloaded model file (`assets/downloads/<asset>/<path>`) and
 * returns a URL the page can fetch.
 *
 * Three places can serve it, tried in this order:
 *  - a host the link names, `?assets=<base URL>`: `<base>/<asset>/<path>`,
 *    the same layout as `assets/downloads` (issue #181). This is how the
 *    published viewer (`/gi/viewer/` on the examples site, which hosts no
 *    large downloads) opens Sponza or Bistro. The host must allow the page's
 *    origin (CORS) when it is another one;
 *  - the viewer's own dev server (`apps/viewer/vite.config.ts` injects
 *    `__DOWNLOADS_DIRS__`, read through `/@fs/<absolute path>`);
 *  - the GPU test runner's dev server, which has no config. There the module
 *    itself is served from `/@fs/<repo>/apps/viewer/src/...`, so the repo's
 *    `assets` folder is found relative to `import.meta.url`.
 *
 * A built viewer without `?assets=` has none of them: `modelFilesAvailable`
 * says so, and the panel marks the scenes that need downloads.
 *
 * Folders are tried in order and the first that has the file wins. Vite
 * answers a missing file with its HTML page, so each candidate is checked by
 * content type, not just by status.
 */

/** Absolute paths of the downloads folders, injected by `apps/viewer/vite.config.ts` (dev server only). */
declare const __DOWNLOADS_DIRS__: string[] | undefined;

/** The link's parameter that names a host for the downloads. */
export const ASSETS_URL_PARAMETER = 'assets';

/**
 * The `?assets=` base of a page's link, as an absolute URL ending in `/`, or
 * null when the link has none or it isn't an http(s) address. A relative value
 * is read against the page (`?assets=/downloads/`).
 */
export function assetsBaseFromLink(search: string, pageUrl: string): string | null {
    const value = new URLSearchParams(search).get(ASSETS_URL_PARAMETER);
    if (!value) return null;
    let base: URL;
    try {
        base = new URL(value, pageUrl);
    } catch {
        return null;
    }
    if (base.protocol !== 'http:' && base.protocol !== 'https:') return null;
    // Without the slash, `new URL('sponza-intel/...', base)` would replace the last folder of the base.
    if (!base.pathname.endsWith('/')) base.pathname += '/';
    base.search = '';
    base.hash = '';
    return base.href;
}

/** The current page's `?assets=` base, or null (also null outside a browser page, as in unit tests). */
function linkedAssetsBase(): string | null {
    if (typeof location === 'undefined') return null;
    return assetsBaseFromLink(location.search, location.href);
}

/** True when the module is served by a vite dev server (`/@fs/...`), which can read the repo's own downloads folder. */
function servedFromRepository(): boolean {
    return new URL(import.meta.url).pathname.startsWith('/@fs/');
}

/**
 * Whether this page has anywhere to load downloaded models from: a dev server
 * on a checkout, or a `?assets=` host. False on the published viewer opened
 * without `?assets=`.
 */
export function modelFilesAvailable(): boolean {
    return linkedAssetsBase() !== null || typeof __DOWNLOADS_DIRS__ !== 'undefined' || servedFromRepository();
}

function candidateUrls(asset: string, path: string): string[] {
    const urls: string[] = [];
    const linked = linkedAssetsBase();
    if (linked) urls.push(new URL(`${asset}/${path}`, linked).href);
    if (typeof __DOWNLOADS_DIRS__ !== 'undefined') {
        for (const directory of __DOWNLOADS_DIRS__) {
            urls.push(`/@fs/${directory.replaceAll('\\', '/')}/${asset}/${path}`);
        }
    }
    if (servedFromRepository()) {
        const here = new URL(import.meta.url);
        // .../apps/viewer/src/scene/model-url.ts -> .../assets/downloads/
        urls.push(new URL(`../../../../assets/downloads/${asset}/${path}`, here).pathname);
        // A clean re-fetch can leave a converted output only in the backup folder for a while.
        urls.push(new URL(`../../../../assets/downloads.bak/${asset}/${path}`, here).pathname);
    }
    return urls;
}

export async function findModelUrl(asset: string, path: string): Promise<string> {
    const candidates = candidateUrls(asset, path);
    if (candidates.length === 0) {
        throw new Error(
            `This scene needs the download "${asset}", which this site doesn't host. Add ?${ASSETS_URL_PARAMETER}=<address of a folder laid out like assets/downloads> to the link, or run the viewer from a checkout ("pnpm assets:fetch --only ${asset}", then "pnpm dev").`,
        );
    }
    const unreachable: string[] = [];
    for (const url of candidates) {
        let response: Response;
        try {
            response = await fetch(url, { method: 'HEAD' });
        } catch {
            // A host that is down, or that doesn't allow this page's origin (CORS): try the next place.
            unreachable.push(new URL(url, location.href).origin);
            continue;
        }
        const isHtml = (response.headers.get('content-type') ?? '').includes('text/html');
        if (response.ok && !isHtml) return url;
    }
    const linked = linkedAssetsBase();
    const where = linked ? `${linked} (from ?${ASSETS_URL_PARAMETER}=)` : 'assets/downloads';
    const blocked = unreachable.length > 0 ? `; couldn't reach ${[...new Set(unreachable)].join(', ')} (down, or not allowing this page's origin)` : '';
    throw new Error(`model file ${asset}/${path} not found under ${where} (tried ${candidates.length} folder(s))${blocked}; run "pnpm assets:fetch --only ${asset}"`);
}
