import { describe, expect, it } from 'vitest';
import { browserReplacementReason, BrowserReplacementError, runPageBatch, type PageSession } from './batch.ts';
import { type PageVerdict } from './evaluate.ts';
import { type TestPage } from './pages.ts';
import { type PageEnding, type PageResult, type PageRunOptions } from './session.ts';

function page(name: string): TestPage {
    return { name, urlPath: `/pages/${name}/index.html`, description: '', expectFailure: false, expectMessage: null, timeoutMs: 1000, manual: false };
}

const PASSED: PageVerdict = { outcome: 'pass', reasons: [], acceptable: true };

function failed(...reasons: string[]): PageVerdict {
    return { outcome: 'fail', reasons, acceptable: false };
}

/** What a pretend page does: how it ends, and its verdict. */
interface Scripted {
    ending: PageEnding;
    verdict: PageVerdict;
}

/** The words Chrome and our client used when the Intel hung on 2026-11-19 (PROGRESS). */
const DEVICE_HUNG: Scripted = {
    ending: 'reported',
    verdict: failed('GPU device error: Device lost (unknown): D3D12 reported DXGI_ERROR_DEVICE_HUNG (0x887A0006)'),
};

/**
 * A pretend Chrome. Each session is numbered in launch order; once a page in
 * it loses the device, every later page in the SAME session gets no adapter,
 * which is the cascade seen on the Intel (PROGRESS, M1 Intel suite).
 */
class PretendBrowsers {
    readonly opened: PretendSession[] = [];
    failOpeningAfter = Infinity;
    private readonly script: Record<string, Scripted>;

    constructor(script: Record<string, Scripted>) {
        this.script = script;
    }

    open = async (): Promise<PretendSession> => {
        if (this.opened.length >= this.failOpeningAfter) throw new Error('WebGPU is not available: requestAdapter() returned null.');
        const session = new PretendSession(this.opened.length + 1, this.script);
        this.opened.push(session);
        return session;
    };
}

class PretendSession implements PageSession {
    closed = false;
    poisoned = false;
    readonly ran: string[] = [];
    readonly number: number;
    private readonly script: Record<string, Scripted>;

    constructor(number: number, script: Record<string, Scripted>) {
        this.number = number;
        this.script = script;
    }

    async runPage(testPage: TestPage, _run: PageRunOptions): Promise<PageResult> {
        if (this.closed) throw new Error(`session ${this.number} was used after close`);
        this.ran.push(testPage.name);
        let scripted = this.script[testPage.name] ?? { ending: 'reported', verdict: PASSED };
        if (this.poisoned) {
            scripted = { ending: 'reported', verdict: failed('The page reported failure: WebGPU is available but requestAdapter() returned null (no usable GPU).') };
        } else if (browserReplacementReason(scripted) !== null) {
            this.poisoned = true;
        }
        return { page: testPage, ending: scripted.ending, verdict: scripted.verdict, report: null, messages: [], durationMs: 1, screenshotPath: null };
    }

    async close(): Promise<void> {
        this.closed = true;
    }
}

const RUN_OPTIONS: PageRunOptions = { timeoutMs: 1000, expectFailure: false, screenshotDir: '', gpuLabel: 'intel' };

async function runBatch(browsers: PretendBrowsers, names: string[]) {
    const printed: string[] = [];
    const outcome = await runPageBatch({
        pages: names.map(page),
        openSession: browsers.open,
        runOptions: () => RUN_OPTIONS,
        onPageResult: (result) => printed.push(`${result.page.name}: ${result.verdict.outcome}`),
        onReplaceBrowser: ({ afterPage, reason }) => printed.push(`replace after ${afterPage}: ${reason}`),
    });
    return { ...outcome, printed };
}

describe('runPageBatch', () => {
    it('gives the page after a lost device a fresh browser, so only the page that hung fails', async () => {
        const browsers = new PretendBrowsers({ 'ddgi-leak': DEVICE_HUNG });
        const { results, browserReplacements, printed } = await runBatch(browsers, ['ddgi-change-still', 'ddgi-leak', 'ddgi-furnace', 'smoke']);

        expect(results.map((result) => [result.page.name, result.verdict.outcome])).toEqual([
            ['ddgi-change-still', 'pass'],
            ['ddgi-leak', 'fail'],
            ['ddgi-furnace', 'pass'],
            ['smoke', 'pass'],
        ]);
        // The hung page keeps its own reason; nothing after it says "no usable GPU".
        expect(results[1]?.verdict.reasons[0]).toContain('DXGI_ERROR_DEVICE_HUNG');
        expect(browserReplacements).toEqual([{ afterPage: 'ddgi-leak', reason: 'the GPU device was lost' }]);
        expect(browsers.opened.map((session) => session.ran)).toEqual([['ddgi-change-still', 'ddgi-leak'], ['ddgi-furnace', 'smoke']]);
        expect(browsers.opened.every((session) => session.closed)).toBe(true);
        expect(printed).toEqual([
            'ddgi-change-still: pass',
            'ddgi-leak: fail',
            'replace after ddgi-leak: the GPU device was lost',
            'ddgi-furnace: pass',
            'smoke: pass',
        ]);
    });

    it('without the replacement the same script cascades (the pretend browser models the real failure)', async () => {
        const session = await new PretendBrowsers({ 'ddgi-leak': DEVICE_HUNG }).open();
        const outcomes = [];
        for (const name of ['ddgi-leak', 'ddgi-furnace']) outcomes.push((await session.runPage(page(name), RUN_OPTIONS)).verdict.outcome);
        expect(outcomes).toEqual(['fail', 'fail']);
    });

    it('replaces the browser after a hang past the timeout and after a crash', async () => {
        const browsers = new PretendBrowsers({
            'trace-bench-hploc-quick': { ending: 'timeout', verdict: failed('Timed out after 20000 ms without a report.') },
            'trace-inline': { ending: 'crash', verdict: failed('The page crashed.') },
        });
        const { results, browserReplacements } = await runBatch(browsers, ['trace-bench-hploc-quick', 'trace-inline', 'trace-oracle']);
        expect(results.map((result) => result.verdict.outcome)).toEqual(['fail', 'fail', 'pass']);
        expect(browserReplacements.map((replacement) => replacement.reason)).toEqual(['the page hung past its timeout', 'the page crashed']);
        expect(browsers.opened).toHaveLength(3);
    });

    it('keeps the browser after an ordinary failure', async () => {
        const browsers = new PretendBrowsers({ 'ddgi-furnace': { ending: 'reported', verdict: failed('The page reported failure: E/pi 0.47 is outside 0.495-0.505') } });
        const { results, browserReplacements } = await runBatch(browsers, ['smoke', 'ddgi-furnace', 'ddgi-leak']);
        expect(results.map((result) => result.verdict.outcome)).toEqual(['pass', 'fail', 'pass']);
        expect(browserReplacements).toEqual([]);
        expect(browsers.opened).toHaveLength(1);
        expect(browsers.opened[0]?.closed).toBe(true);
    });

    it('does not open a browser no page will use when the last page loses the device', async () => {
        const browsers = new PretendBrowsers({ 'trace-materials': DEVICE_HUNG });
        const { browserReplacements } = await runBatch(browsers, ['smoke', 'trace-materials']);
        expect(browserReplacements).toEqual([]);
        expect(browsers.opened).toHaveLength(1);
        expect(browsers.opened[0]?.closed).toBe(true);
    });

    it('stops with a plain message naming the pages not run when no fresh browser can be opened', async () => {
        const browsers = new PretendBrowsers({ 'ddgi-leak': DEVICE_HUNG });
        browsers.failOpeningAfter = 1;
        const recorded: string[] = [];
        const run = runPageBatch({
            pages: ['ddgi-leak', 'ddgi-furnace', 'smoke'].map(page),
            openSession: browsers.open,
            runOptions: () => RUN_OPTIONS,
            onPageResult: (result) => recorded.push(result.page.name),
        });
        await expect(run).rejects.toThrow(BrowserReplacementError);
        await expect(run).rejects.toThrow(/After ddgi-leak \(the GPU device was lost\), a fresh browser could not be opened: .*Not run: ddgi-furnace, smoke\./);
        // The failed page was still recorded before the run stopped, and its browser closed.
        expect(recorded).toEqual(['ddgi-leak']);
        expect(browsers.opened[0]?.closed).toBe(true);
    });
});

describe('browserReplacementReason', () => {
    const reported = (...reasons: string[]) => ({ ending: 'reported' as const, verdict: failed(...reasons) });

    it('names device loss however it is worded', () => {
        expect(browserReplacementReason(reported('The page reported failure: the GPU device was lost'))).toBe('the GPU device was lost');
        expect(browserReplacementReason(reported('Browser log (warning): ID3D12Device::GetDeviceRemovedReason failed with DXGI_ERROR_DEVICE_REMOVED (0x887A0005)'))).toBe('the GPU device was lost');
        expect(browserReplacementReason(reported('GPU device error: Device lost (unknown): Device was lost'))).toBe('the GPU device was lost');
    });

    it('ignores a device the page destroyed itself', () => {
        expect(browserReplacementReason(reported('GPU device error: Device lost (destroyed): Device was destroyed.'))).toBeNull();
    });

    it('names a page that got no adapter, the cascade symptom', () => {
        expect(browserReplacementReason(reported('The page reported failure: WebGPU is available but requestAdapter() returned null (no usable GPU).'))).toBe('the page got no GPU adapter');
    });

    it('leaves passes and ordinary failures alone', () => {
        expect(browserReplacementReason({ ending: 'reported', verdict: PASSED })).toBeNull();
        expect(browserReplacementReason(reported('GPU device error: Error while parsing WGSL: :3:5 error'))).toBeNull();
    });

    it('names how the page ended when it never reported', () => {
        expect(browserReplacementReason({ ending: 'browser-error', verdict: failed('DevTools call Runtime.evaluate timed out after 30000 ms') })).toBe('the browser stopped answering');
    });
});
