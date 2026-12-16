# GPU test runner

```
pnpm test:gpu [--gpu nvidia|intel] [--filter name] [--json file] [--verbose] [--timeout ms] [--out dir] [--chrome path] [--no-webgpu]
```

It starts a vite server for the pages in `pages/`, launches your installed Chrome headless on the GPU you ask for, runs each page in turn, and exits non-zero if anything is wrong. It prints the adapter (`vendor=nvidia architecture=ampere`), one line per page, and a screenshot path.

It fails when:

- WebGPU is missing or `requestAdapter()` gives nothing (clear message, not a timeout);
- Chrome gives a different GPU than `--gpu` asked for, or a software fallback adapter (checked on the runner's own probe and again on the adapter each page reports);
- a page reports failure, throws, hangs past its timeout, or crashes;
- the browser logs any error, an uncaught exception, or a WebGPU/WGSL validation warning (collected from `Log.entryAdded`, `console.*` and `Runtime.exceptionThrown`), even if the page itself said "pass".

**One bad page does not poison the rest of a run** (`batch.ts`, pmndrs/gi#7). A page that loses the GPU device (`DXGI_ERROR_DEVICE_HUNG` and the like, but not a `device.destroy()` of its own), hangs past its timeout, crashes the tab, stops Chrome answering, or gets no adapter is recorded as a failure with its reasons, and the next page runs in a freshly launched Chrome (new process, new profile, the Intel LUID looked up again, the adapter checked again). The output says `<page>: <reason>; closing this browser and opening a fresh one for the next page`, and `--json` lists each one in `browserReplacements`. A page that fails in an ordinary way (a wrong number, a validation error) keeps the browser. If a fresh browser cannot be opened, the run stops and names the pages it did not run.

**On the Intel UHD, pages don't share compiled pipelines** (pmndrs/gi#7). `--gpu intel` starts Chrome with `--enable-dawn-features=disable_blob_cache`, so each page compiles its own shaders, as it does when run alone. With Dawn's cache on, a DDGI page that ran after another page that had compiled DDGI's kernels hung the Intel's GPU (`DXGI_ERROR_DEVICE_HUNG`) on its first frame: that was the batch hang ([the note](../../docs/notes/2026-12-07-webgpu-intel-hang-blob-cache.md)). Later pages in an Intel batch now take their compile time again (a few seconds each on DDGI pages). The NVIDIA runs keep the cache. The rule lives in one place, `withoutBlobCacheFor` in `chrome.ts`, and the other tools that start Chrome for GPU work follow it too: `scenes/check/contact-sheet.ts`, `tools/examples/screenshots.ts` and `examples/webgpu/hello/scripts/screenshot.ts`, each with `--gpu intel`.

A run with no `--filter` also runs the runner's own self-tests. The `wgsl-error` page (a deliberately broken shader) must fail with the message its `test.json` names, and a Chrome started with the GPU disabled must fail with "WebGPU is not available". If either is not caught, or the wrong failure happens (a timeout, say), the run fails. `--filter wgsl-error` runs that page as an ordinary test, so it fails and shows the shader error text.

How the GPU is chosen is explained at the top of `chrome.ts`. In short, headless Chrome gives NVIDIA by default, and Intel is reached by pinning Chrome to the adapter's LUID, which the runner looks up from Windows device properties each run (about 2 s). Nothing in Windows settings or the registry is touched. `--gpu intel` needs Windows; it says so, and says which devices it found, if the lookup fails.

## Writing a test page

Make a folder `pages/<name>/` with an `index.html` and a script. The folder name is what `--filter` matches (substring). Copy `pages/smoke/`.

```html
<!doctype html>
<html><head><meta charset="utf-8" /><title>my-test</title></head>
<body><script type="module" src="./main.ts"></script></body></html>
```

```ts
import { assert, runGpuTest } from '../../client.ts';

await runGpuTest(async ({ adapter, device, log }) => {
    // ... create shaders, dispatch, read back ...
    assert(result === expected, 'what was wrong');   // or just throw
    return { milliseconds: 3.2 };                    // optional: printed by the runner
}, { optionalFeatures: ['timestamp-query'] });
```

`runGpuTest` (in `client.ts`) requests the adapter and device, records every `uncapturederror` with `addEventListener`, runs your function, drains the queue so late validation errors show up, and writes the report. You may import anything else vite can serve, including the repo's packages.

### When something else owns the device (three.js, Babylon)

Use the low-level helpers instead of `runGpuTest`. They are what `runGpuTest` is built from:

```ts
import { drainDevice, reportGpuTest, summarizeAdapterInfo, watchDevice } from '../../client.ts';

const startTime = performance.now();
const renderer = new WebGPURenderer();
await renderer.init();
const device = renderer.backend.device as GPUDevice;
const deviceErrors = watchDevice(device);          // addEventListener, never onuncapturederror
try {
    // ... render, read back, compare ...
    await drainDevice(device);                     // queue idle + 50 ms for late errors
    reportGpuTest({ status: 'pass', data: { ms: 3.2 }, deviceErrors, startTime,
        adapter: summarizeAdapterInfo(device.adapterInfo, device.features) });
} catch (error) {
    reportGpuTest({ status: 'fail', message: String(error), deviceErrors, startTime });
}
```

`reportGpuTest` publishes `window.__gpuTestReport` and draws the summary. It fails the test if `deviceErrors` is not empty. Passing the adapter lets the runner check it against `--gpu`.

### The contract (`contract.ts`)

- The runner opens `/pages/<name>/index.html?token=<id>&gpu=<nvidia|intel>`. The `gpu` parameter is only present when `--gpu` was given.
- The page ends by setting `window.__gpuTestReport` to a `GpuTestReport`: `{ token, status: 'pass' | 'fail', message?, data, adapter, deviceErrors, durationMs }`. `token` must echo the query parameter, so a stale page cannot answer for the current one. `runGpuTest` and `reportGpuTest` do all of this.
- `data` is free-form JSON. The runner prints it and writes it to `--json`. The runner reads the report through DevTools `returnByValue`, which turns typed arrays into plain objects keyed by index (`{"0": 1, "1": 2}`). `reportGpuTest` converts typed arrays and bigints for you; if you write the report by hand, convert them to arrays first.
- A page with no report by its deadline is a timeout failure. Default is 20 s.
- Anything the browser logs that looks like an error fails the page regardless of the report (see the list above), so you cannot forget to check for WGSL errors.
- Opening the page by hand in Chrome works too: it draws a green or red summary.

### `test.json` (optional)

```json
{ "description": "One line shown in the output.", "timeoutMs": 60000, "expectFailure": false, "expectMessage": "Error while parsing WGSL" }
```

`"exposeGc": true` says the page calls `gc()` (a check that something can be garbage collected, as `platform-dispose-release` does). When any page in a run says so, that run's Chrome starts with `--js-flags=--expose-gc` (and `--enable-precise-memory-info`); `GPU_TEST_EXPOSE_GC=1` does the same for a whole run.

`GPU_TEST_CHROME_ARGS` adds Chrome switches to a whole run, separated by spaces, for bisecting a driver or compiler question with Dawn's toggles (`GPU_TEST_CHROME_ARGS=--enable-dawn-features=disable_robustness`). Such a run measures a browser no host has: say so next to its numbers. Chrome keeps only the last `--enable-dawn-features`, so with `--gpu intel` add `disable_blob_cache` to yours.

`expectFailure: true` marks a self-test of the runner: in a full run it passes only if the runner catches a failure. `expectMessage` (required in practice, or any failure counts) is a substring that one failure reason must contain, or a regular expression written as `/pattern/flags`. Use self-tests sparingly; `wgsl-error` is the model.

### Quick and full forms

A whole test effort on the laptop stops at about an hour, so a page should finish in about a minute. The radiance-cache pages that took 5 to 17 minutes on the RTX run a quick form by default: the same gates and thresholds on fewer frames, cases or rounds, or a smaller screen, as each page's header explains. The full form is behind an environment variable, per page or for every page at once, and needs a longer `--timeout` than the page's `test.json`, which fits the quick form:

```
VITE_RC_CHANGE_NOISE_FULL=1 pnpm test:gpu --filter radiance-cache-change-noise --timeout 3600000
VITE_GPU_FULL=1 pnpm test:gpu --filter radiance-cache --timeout 3600000
```

A page asks with `pageForm('VITE_<PAGE>_FULL')` (`page-form.ts`) and puts the answer in its data as `form`, so a quick run's numbers aren't taken for the full run's. Quote the full form's numbers in PROGRESS or a decision.

## `--json <file>`: results for other tools

Writes the whole run as JSON (`RunSummary` in `contract.ts`): `{ schema, startedAt, gpuRequested, adapter, ok, totalMs, error, pages: [{ name, outcome, acceptable, durationMs, reasons, data, adapter, screenshot }], selfTests, browserReplacements: [{ afterPage, reason }] }`. Benchmark tasks take `pages[].data` from it and turn it into CSV rows, with no copying from the console. The file is written even when the run fails.

## Notes

- Errors in a shader module surface only after the queue has drained. The page's drain window is `onSubmittedWorkDone()` plus 50 ms (`DRAIN_GRACE_MS` in `client.ts`). A validation error that arrives later than that is missed by the page's own check; the runner still sees it if it reaches the browser log before the 100 ms it waits after the report, but later than that it can be missed too. A page that creates a bad shader and exits at once can slip through; `runGpuTest` waits for you.
- Screenshots go to a temp folder (printed at the end) or `--out`.
- Chrome, its throwaway profile folder and the vite server are stopped and removed on normal exit, on a failed run, on Ctrl-C (SIGINT), and on SIGTERM, an uncaught exception or an unhandled rejection. They are registered for cleanup the moment they exist, including while Chrome is still starting and while the Intel GPU is being looked up.
  - Windows only delivers real signals for Ctrl-C, Ctrl-Break and closing the console. Another process calling `taskkill` or `process.kill(pid)` on the runner kills it outright with no cleanup, as does power loss. A leftover `ddgi-gpu-chrome-*` folder in your temp directory, or a headless `chrome.exe` using one, is such a case; delete the folder and end the process.
- Tests of the runner's pure logic (`*.test.ts` here) run in `pnpm test`; they need no GPU.
