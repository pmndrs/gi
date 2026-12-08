/**
 * Runs a list of pages one after another, and keeps one bad page from
 * poisoning the rest of the batch (pmndrs/gi#7).
 *
 * Why: on the Intel UHD a page now and then hangs the GPU
 * (`DXGI_ERROR_DEVICE_HUNG`). Windows resets the adapter, but the Chrome that
 * saw the hang stays unusable: every later page in it got "requestAdapter()
 * returned null (no usable GPU)", so one hang failed a whole suite. The cause
 * of the hang itself is not known.
 *
 * What: when a page ends in a way that can leave the browser unusable (the GPU
 * device was lost, the page hung past its timeout, the tab crashed, Chrome
 * stopped answering, or the page got no adapter), that page is recorded as
 * failed with its reason, the browser is closed, and the next page runs in a
 * freshly launched one (new process, new profile, adapter checked again). An
 * ordinary failure (a wrong number, a validation error) keeps the browser.
 *
 * Kept free of Chrome so the decision and the replacement can be unit-tested
 * with a pretend session (batch.test.ts).
 */

import { type PageResult, type PageRunOptions } from './session.ts';
import { type TestPage } from './pages.ts';

/** What the batch needs from a browser session; `BrowserSession` is one. */
export interface PageSession {
    runPage(page: TestPage, run: PageRunOptions): Promise<PageResult>;
    close(): Promise<void>;
}

/** One time the batch threw a browser away. Written to `--json` as `browserReplacements`. */
export interface BrowserReplacement {
    /** The page that left the browser unusable. Its own result is a failure with the full reasons. */
    afterPage: string;
    /** Why, in one short phrase. */
    reason: string;
}

/**
 * Device loss as the page, the device's `lost` promise or Chrome's own log words it.
 * `Device lost (destroyed)` is a page calling `device.destroy()` itself, which
 * harms nothing, so it is left out. The DXGI codes are what Dawn puts in the
 * message on Windows: 0x887A0005 removed, 0x887A0006 hung, 0x887A0007 reset.
 */
const DEVICE_LOSS_PATTERN = /DXGI_ERROR_DEVICE_(HUNG|REMOVED|RESET)|0x887A000[567]|device (was )?lost(?! \(destroyed\))/i;

/** A page that got no adapter at all: what every page after a hang saw in the same browser. */
const NO_ADAPTER_PATTERN = /requestAdapter\(\) returned null|no usable GPU/i;

/**
 * Why this page's browser should not run another page, or null if it can.
 * Looks at how the page ended first, then at the failure reasons for device
 * loss, because a lost device often still lets the page write a (failing) report.
 */
export function browserReplacementReason(result: Pick<PageResult, 'ending' | 'verdict'>): string | null {
    switch (result.ending) {
        case 'timeout':
            return 'the page hung past its timeout';
        case 'crash':
            return 'the page crashed';
        case 'browser-error':
            return 'the browser stopped answering';
        case 'reported':
            break;
    }
    if (result.verdict.reasons.some((reason) => DEVICE_LOSS_PATTERN.test(reason))) return 'the GPU device was lost';
    if (result.verdict.reasons.some((reason) => NO_ADAPTER_PATTERN.test(reason))) return 'the page got no GPU adapter';
    return null;
}

/** A fresh browser could not be opened after a page broke the old one. The run stops here. */
export class BrowserReplacementError extends Error {}

export interface PageBatch<Session extends PageSession> {
    pages: readonly TestPage[];
    /**
     * Opens a session ready to run pages: Chrome launched and the adapter checked.
     * Called once before the first page, and again after each page that leaves
     * the browser unusable (and has pages after it).
     */
    openSession: () => Promise<Session>;
    runOptions: (page: TestPage) => PageRunOptions;
    /** Called with each page's result as soon as it is known, before any replacement. */
    onPageResult?: (result: PageResult) => void;
    /** Called when the batch is about to replace the browser. */
    onReplaceBrowser?: (replacement: BrowserReplacement) => void;
}

export interface BatchOutcome {
    results: PageResult[];
    browserReplacements: BrowserReplacement[];
}

/**
 * Runs every page, replacing the browser after any page that leaves it
 * unusable. Owns its sessions: each one is closed before this returns or throws.
 * Throws whatever the first `openSession` throws (no WebGPU, wrong GPU), and a
 * {@link BrowserReplacementError} if a replacement cannot be opened; the results
 * so far are then lost to the caller, so `onPageResult` is where to record them.
 */
export async function runPageBatch<Session extends PageSession>(batch: PageBatch<Session>): Promise<BatchOutcome> {
    const results: PageResult[] = [];
    const browserReplacements: BrowserReplacement[] = [];
    let session: Session | null = await batch.openSession();
    // The page that broke the last browser, for the message if its replacement cannot be opened.
    let brokenBy: BrowserReplacement | null = null;
    try {
        for (const [index, page] of batch.pages.entries()) {
            // Null after a page broke the browser: the old session is closed, and this page needs a new one.
            if (session === null) {
                try {
                    session = await batch.openSession();
                } catch (error) {
                    const notRun = batch.pages.slice(index).map((each) => each.name).join(', ');
                    const after = brokenBy ? `After ${brokenBy.afterPage} (${brokenBy.reason}), a` : 'A';
                    throw new BrowserReplacementError(
                        `${after} fresh browser could not be opened: ` +
                            `${error instanceof Error ? error.message : String(error)} Not run: ${notRun}.`,
                        { cause: error },
                    );
                }
            }

            const result = await session.runPage(page, batch.runOptions(page));
            results.push(result);
            batch.onPageResult?.(result);

            const reason = browserReplacementReason(result);
            const morePagesFollow = index < batch.pages.length - 1;
            if (reason !== null && morePagesFollow) {
                brokenBy = { afterPage: page.name, reason };
                browserReplacements.push(brokenBy);
                batch.onReplaceBrowser?.(brokenBy);
                const broken: Session = session;
                session = null;
                await broken.close();
            }
        }
    } finally {
        await session?.close();
    }
    return { results, browserReplacements };
}
