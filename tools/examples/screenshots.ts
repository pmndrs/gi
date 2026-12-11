/// <reference types="node" />
/**
 * Screenshots of every page of the built examples site, for looking at:
 * serves examples/dist under /gi/ with the GPU test server (as
 * the `examples-site` GPU page does), opens each page in headless Chrome
 * at 1280 × 720, waits until it reports GI (`window.ddgiExample`, or the
 * hello example's `window.helloState`) and a few seconds more, and saves a
 * PNG. The RC rail uses its deterministic capture controls for a warm rail
 * pose and three matching views of the receiver. Prints browser errors.
 *
 *   PAGES_BASE=/gi/ pnpm examples:build
 *   node tools/examples/screenshots.ts [--out <dir>] [--filter <path substring>] [--gpu nvidia|intel]
 *   node tools/examples/screenshots.ts --filter cascades/11-radiance-cascades
 *   node tools/examples/screenshots.ts --compare-backends --out docs/radiance-cascades/images
 *   Default output: bench/screenshots/t5.6 (gitignored).
 *   Without --gpu, Chrome picks the GPU (the NVIDIA on the dev laptop); --gpu intel
 *   pins the Intel UHD and, as in the GPU test runner, turns off Dawn's blob cache.
 *
 * The GPU page is the check; this is for eyes. Run it under the bench lock.
 */

import { mkdtempSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { CdpClient } from '../gpu/cdp.ts';
import { discoverGpuLuid, findBrowser, removeProfile, startChrome, withoutBlobCacheFor } from '../gpu/chrome.ts';
import { installShutdownHandlers, registerCleanup, runCleanups } from '../gpu/cleanup.ts';
import { EXAMPLES_SITE_BASE, EXAMPLES_SITE_FILES, type GpuChoice } from '../gpu/contract.ts';
import { startTestSite } from '../gpu/server.ts';

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const VIEWPORT = { width: 1280, height: 720 };
const READY_TIMEOUT_MS = 120_000;
/** After the page reports GI, let it run this long before the picture: settled probes, a few seconds of motion. */
const SETTLE_MS = 4000;
/** Pages worth a second picture with other settings. */
const EXTRA_PAGES = ['ddgi/06-materials/?scene=glass-wall', 'ddgi/06-materials/?scene=uv-board', 'ddgi/10-debug/?view=gi-only', 'ddgi/10-debug/?view=coverage', 'ddgi/10-debug/?view=probe-states', 'webgpu/hello/?view=gi'];

interface PageState {
    frames: number;
    giMean?: number | null;
    error: string | null;
}

/**
 * Read in the page: an example's state, the hello example's, or the viewer's
 * (`window.__viewer`, issue #181) put in the same shape, its frames counting
 * only once it says it is ready. The viewer reports no GI mean (undefined, not null).
 */
const PAGE_STATE = `window.ddgiExample ?? window.helloState ?? (window.__viewer
    ? { frames: window.__viewer.ready ? window.__viewer.frames : 0, error: window.__viewer.errors[0] ?? null }
    : null)`;

async function saveScreenshot(cdp: CdpClient, file: string): Promise<void> {
    const { data } = await cdp.send<{ data: string }>('Page.captureScreenshot', { format: 'png' }, 60_000);
    await writeFile(file, Buffer.from(data, 'base64'));
}

async function waitForRail(cdp: CdpClient): Promise<void> {
    const deadline = Date.now() + READY_TIMEOUT_MS;
    while (!(await cdp.evaluate<boolean>('Boolean(window.__rcRailVerify)'))) {
        if (Date.now() > deadline) throw new Error(`Split RC capture unavailable: ${await cdp.evaluate("document.getElementById('status')?.textContent")}`);
        await new Promise((wait) => setTimeout(wait, 250));
    }
}

/** Same 640×360 rail poses and frame progression as tools/gpu/pages/rc-backends. */
async function captureComparison(cdp: CdpClient, out: string, backend: string): Promise<void> {
    await waitForRail(cdp);
    for (const frame of [112, 288]) {
        const options = JSON.stringify({ frame, frames: 48, advance: true, camera: 'rail', cue: 'sequence', view: 'lit' });
        const result = await cdp.send<{
            result: { value: { frame: number; backend: string; png: string } };
            exceptionDetails?: { text: string; exception?: { description?: string } };
        }>('Runtime.evaluate', {
            expression: `(async () => {
                const control = window.__rcRailVerify;
                await control.render(${options});
                const shot = await control.render({ frames: 24, advance: true, captureSize: 'display' });
                if (shot.width !== 640 || shot.height !== 360) throw Error('expected 640×360 presented pixels');
                const canvas = document.createElement('canvas');
                canvas.width = shot.width;
                canvas.height = shot.height;
                canvas.getContext('2d').putImageData(new ImageData(shot.pixels, shot.width, shot.height), 0, 0);
                await control.render({ frames: 1, advance: false, view: 'direct' });
                await control.render({ frames: 1, advance: false, view: 'indirect' });
                return { frame: shot.frame, backend: shot.backend, png: canvas.toDataURL('image/png') };
            })()`,
            awaitPromise: true,
            returnByValue: true,
        }, READY_TIMEOUT_MS);
        if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
        const shot = result.result.value;
        if (shot.backend !== backend || shot.frame !== frame + 71) throw new Error('matched capture used the wrong backend or pose');
        const file = join(out, `rail-${shot.frame}-${backend}.png`);
        await writeFile(file, Buffer.from(shot.png.slice('data:image/png;base64,'.length), 'base64'));
        console.log(`Split RC: ${backend}, tick ${shot.frame} -> ${file}`);
    }
}

async function captureRail(cdp: CdpClient, out: string): Promise<void> {
    await waitForRail(cdp);
    await cdp.evaluate("document.getElementById('panel').open = false");
    const shots = [
        { camera: 'rail', cue: 'amber', view: 'lit', frame: 100, frames: 64 },
        { camera: 'receiver', cue: 'blue', view: 'lit', frame: 0, frames: 64 },
        { camera: 'receiver', cue: 'blue', view: 'indirect', frame: 0, frames: 1 },
        { camera: 'receiver', cue: 'blue', view: 'direct', frame: 0, frames: 1 },
    ];
    for (const shot of shots) {
        const options = JSON.stringify({ ...shot, advance: false, occupancy: true });
        const capture = await cdp.send<{
            result: { value: { renderedFrames: number; occupancy: { peakProbes: number[]; capacities: number[]; probeBytes: number } } };
            exceptionDetails?: { text: string; exception?: { description?: string } };
        }>('Runtime.evaluate', {
            expression: `window.__rcRailVerify.render(${options}).then(({renderedFrames, occupancy}) => ({renderedFrames, occupancy}))`,
            awaitPromise: true,
            returnByValue: true,
        }, READY_TIMEOUT_MS);
        if (capture.exceptionDetails) throw new Error(capture.exceptionDetails.exception?.description ?? capture.exceptionDetails.text);
        const file = join(out, `11-radiance-cascades-${shot.camera}-${shot.cue}-${shot.view}.png`);
        await saveScreenshot(cdp, file);
        const { renderedFrames, occupancy } = capture.result.value;
        const slots = occupancy.peakProbes.map((count, n) => `${count}/${occupancy.capacities[n]}`).join(', ');
        console.log(`Split RC: ${renderedFrames} completed draws, ${shot.camera} pose ${shot.frame}, peak probes [${slots}], ${occupancy.probeBytes} probe bytes -> ${file}`);
    }
}

async function main(): Promise<number> {
    installShutdownHandlers();
    const { values } = parseArgs({ args: process.argv.slice(2), options: {
        out: { type: 'string', default: join(repoRoot, 'bench', 'screenshots', 't5.6') },
        filter: { type: 'string', default: '' },
        'compare-backends': { type: 'boolean', default: false },
        gpu: { type: 'string' },
    } });
    const out = resolve(values.out);
    if (values.gpu !== undefined && values.gpu !== 'nvidia' && values.gpu !== 'intel') throw new Error('--gpu must be nvidia or intel');
    const gpu: GpuChoice | null = values.gpu ?? null;

    const site = await startTestSite();
    const closeSite = registerCleanup(() => site.close());
    const files = (await (await fetch(`${site.origin}${EXAMPLES_SITE_FILES}`)).json()) as Array<{ path: string }>;
    const pages = files
        .map((file) => file.path)
        .filter((path) => path.endsWith('index.html') && path !== 'index.html')
        .map((path) => path.replace(/index\.html$/, ''))
        .sort();
    if (pages.length === 0) throw new Error(`examples/dist is empty: run PAGES_BASE=${EXAMPLES_SITE_BASE} pnpm examples:build first.`);
    const compare = values['compare-backends'];
    const selected = compare
        ? ['three', 'split'].map(backend => `cascades/11-radiance-cascades/?scene=gallery&resolve=native&stride=2&backend=${backend}`)
        : [...pages, ...EXTRA_PAGES].filter((page) => page.includes(values.filter));
    if (selected.length === 0) throw new Error(`No example matched --filter "${values.filter}".`);

    // Only Intel needs pinning: headless Chrome gives the discrete NVIDIA GPU by default.
    const luid = gpu === 'intel' ? await discoverGpuLuid('intel') : null;
    const profileDir = mkdtempSync(join(tmpdir(), 'ddgi-examples-chrome-'));
    // Every example is a GI page opened in the same browser: on the Intel UHD, without Dawn's
    // blob cache, as in the GPU test runner (pmndrs/gi#7).
    const withoutBlobCache = withoutBlobCacheFor(gpu);
    const chrome = startChrome(findBrowser(null), { profileDir, luid, withoutGpu: false, withoutBlobCache });
    let cdp: CdpClient | null = null;
    const closeChrome = registerCleanup(async () => {
        cdp?.close();
        await chrome.stop();
        await removeProfile(profileDir);
    });

    let failures = 0;
    try {
        await chrome.ready();
        const targets = (await (await fetch(`${chrome.devtoolsOrigin}/json/list`)).json()) as Array<{ type: string; webSocketDebuggerUrl: string }>;
        const target = targets.find((candidate) => candidate.type === 'page');
        if (!target) throw new Error('Chrome started without a page target.');
        cdp = await CdpClient.connect(target.webSocketDebuggerUrl);
        await Promise.all([cdp.send('Page.enable'), cdp.send('Runtime.enable'), cdp.send('Log.enable')]);
        await cdp.send('Emulation.setDeviceMetricsOverride', { ...(compare ? { width: 640, height: 360 } : VIEWPORT), deviceScaleFactor: 1, mobile: false });

        let browserErrors: string[] = [];
        cdp.on('Log.entryAdded', (params) => {
            const entry = params.entry as { level: string; text: string };
            if (entry.level === 'error' || /WGSL|WebGPU/i.test(entry.text)) browserErrors.push(`log: ${entry.text}`);
        });
        cdp.on('Runtime.consoleAPICalled', (params) => {
            if (params.type !== 'error') return;
            const args = (params.args as Array<{ value?: unknown; description?: string }>) ?? [];
            browserErrors.push(`console: ${args.map((arg) => (arg.value !== undefined ? String(arg.value) : (arg.description ?? ''))).join(' ')}`);
        });
        cdp.on('Runtime.exceptionThrown', (params) => {
            const details = params.exceptionDetails as { text: string; exception?: { description?: string } };
            browserErrors.push(`exception: ${details.exception?.description ?? details.text}`);
        });

        await mkdir(out, { recursive: true });
        for (const page of selected) {
            browserErrors = [];
            await cdp.send('Page.navigate', { url: 'about:blank' });
            const url = new URL(page, `${site.origin}${EXAMPLES_SITE_BASE}`);
            const isRail = page.startsWith('cascades/11-radiance-cascades/');
            if (isRail) url.searchParams.set('verify', '1');
            await cdp.send('Page.navigate', { url: url.href });
            if (isRail) {
                if (compare) await captureComparison(cdp, out, url.searchParams.get('backend')!);
                else await captureRail(cdp, out);
                for (const problem of browserErrors) console.log(`    ERROR: ${problem}`);
                if (browserErrors.length > 0) failures++;
                continue;
            }
            let state: PageState | null = null;
            const deadline = Date.now() + READY_TIMEOUT_MS;
            while (Date.now() < deadline) {
                await new Promise((wait) => setTimeout(wait, 250));
                state = await cdp.evaluate<PageState | null>(PAGE_STATE);
                if (state?.error || (state && state.frames >= 60 && state.giMean !== null)) break;
            }
            await new Promise((wait) => setTimeout(wait, SETTLE_MS));
            state = await cdp.evaluate<PageState | null>(PAGE_STATE);
            const file = join(out, `${page.replace(/\/\?/, '-').replace(/[/=?]+/g, '-').replace(/-$/, '')}.png`);
            await saveScreenshot(cdp, file);
            const problems = [...browserErrors, ...(state?.error ? [state.error] : []), ...(state ? [] : ['reported nothing'])];
            console.log(`${page}: ${state?.frames ?? 0} GI frames, GI mean ${state?.giMean?.toFixed(4) ?? '-'} -> ${file}`);
            for (const problem of problems) console.log(`    ERROR: ${problem}`);
            if (problems.length > 0) failures++;
        }
    } finally {
        await closeChrome();
        await closeSite();
    }
    return failures > 0 ? 1 : 0;
}

main().then(
    async (code) => {
        await runCleanups();
        process.exit(code);
    },
    async (error: unknown) => {
        console.error(error instanceof Error ? error.message : error);
        await runCleanups();
        process.exit(1);
    },
);
