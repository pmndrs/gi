import { mkdtemp, mkdir, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { discoverGpuLuid, findBrowser, removeProfile, startChrome } from '../gpu/chrome.ts';
import { CdpClient } from '../gpu/cdp.ts';
import { withBenchLock } from '../reference/bench-lock.ts';

const out = process.env.AUDIT_OUTPUT || 'bench/results/incoming/audit';
await mkdir(out, { recursive: true });
const gpu = process.env.AUDIT_GPU;
if (gpu && gpu !== 'nvidia' && gpu !== 'intel') throw new Error('AUDIT_GPU must be nvidia or intel');
const luid = gpu ? await discoverGpuLuid(gpu) : null;
let sequence = 0;
async function run(query) {
    const shadow = new URLSearchParams(query).has('shadow');
    const height = shadow ? Number(new URLSearchParams(query).get('display') ?? 1080) : 720;
    const profileDir = await mkdtemp(join(tmpdir(), 'pmndrs-gi-'));
    const chrome = startChrome(findBrowser(null), { profileDir, luid, withoutGpu: false });
    try {
        await chrome.ready();
        const [page] = (await (await fetch(chrome.devtoolsOrigin + '/json/list')).json()).filter((p) => p.type === 'page');
        const c = await CdpClient.connect(page.webSocketDebuggerUrl);
        let failure;
        c.on('Runtime.exceptionThrown', ({ exceptionDetails: d }) => {
            failure = d.exception?.description ?? d.text;
        });
        c.on('Runtime.consoleAPICalled', ({ type, args }) => {
            const line = args.map((a) => a.value ?? a.description).join(' ');
            if (type === 'error') failure = line;
            if (type === 'warning' || type === 'error') console.error(line.slice(0, 500));
        });
        await c.send('Runtime.enable');
        await c.send('Emulation.setDeviceMetricsOverride', { width: Math.round((height * 16) / 9), height, deviceScaleFactor: 1, mobile: false });
        await c.send('Page.navigate', {
            url: (shadow ? (process.env.SHADOW_ORIGIN ?? 'http://127.0.0.1:5199') + '/?batch&' : (process.env.AUDIT_ORIGIN || 'http://127.0.0.1:5196') + '/audit/?batch&') + query,
        });
        const end = Date.now() + 180000;
        while (Date.now() < end) {
            await sleep(250);
            if (failure) throw new Error(failure);
            // Lossless crops can exceed the DevTools WebSocket message limit.
            // Serialize once in the page and return bounded chunks after capture.
            let result;
            if (new URLSearchParams(query).has('transport') || new URLSearchParams(query).has('crops') || new URLSearchParams(query).has('diagnostics')) {
                const size = await c.evaluate('window.auditResult ? (window.auditExport = JSON.stringify(window.auditResult)).length : 0');
                if (!size) continue;
                const chunks = [];
                for (let i = 0; i < size; i += 524288) chunks.push(await c.evaluate('window.auditExport.slice(' + i + ',' + (i + 524288) + ')'));
                result = JSON.parse(chunks.join(''));
                await c.evaluate('delete window.auditExport');
            } else result = await c.evaluate('window.auditResult');
            if (!result) continue;
            if (gpu && result.adapter?.[0]?.toLowerCase() !== gpu) throw new Error('Unexpected adapter ' + JSON.stringify(result.adapter));
            // Keep filenames short on Windows. The JSON retains the full query.
            const name = join(out, process.env.AUDIT_SHORT_NAMES === '1' ? String(++sequence).padStart(3, '0') : query.replace(/[^a-z0-9.-]/gi, '_'));
            await writeFile(name + '.json', JSON.stringify(result, null, 2));
            // Keep the DevTools payload small on detailed high-resolution frames.
            const format = height > 1080 ? 'jpeg' : 'png';
            const { data } = await c.send('Page.captureScreenshot',format === 'jpeg' ? { format, quality:92 } : {format});
            await writeFile(name + '.' + format, Buffer.from(data, 'base64'));
            console.log(query, result.summary, result.quality?.summary ?? '');
            c.close();
            return;
        }
        throw new Error('Page timed out');
    } finally {
        await chrome.stop();
        await removeProfile(profileDir);
    }
}
await withBenchLock(
    async () => {
        for (const query of process.argv.slice(2)) {
            try {
                await run(query);
            } catch (error) {
                console.error(query, error);
                process.exitCode = 1;
            }
        }
    },
    { what: 'GI audit' },
);
