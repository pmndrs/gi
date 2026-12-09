# Split RC on Windows: runs asked for on 2026-12-09

For the session on Dennis's Windows laptop (RTX 3060 Laptop 6 GB and Intel UHD). Written by the Mac session that leads the Split RC work. Everything below has run on the Mac only (Apple M5 Pro, Chrome 158 headless); this is the list of what needs a Windows run, in order of how much it matters.

Read `CLAUDE.md` first. Use the `gpu-tester` agent's rules: measure, don't change code. If a page fails, record the failure with its numbers and move on; do not loosen a limit and do not fix the code here. Raise it in your progress entry.

## How to run

- Every GPU page goes through the bench lock, one at a time:
  `node tools/reference/bench-lock.ts run --what "<label>" -- node tools/gpu/run.ts --gpu <nvidia|intel> --filter <page> --json <file>`
- Manual pages (marked `"manual": true` in their `test.json`) need their exact name in `--filter`.
- Page settings are `VITE_*` environment variables; each page's `test.json` and the comment at the top of its `main.ts` list them.
- Run each part on both adapters (`--gpu nvidia`, then `--gpu intel`) unless it says otherwise.
- Intel runs start Chrome with Dawn's blob cache off (decision of 2026-12-07); the runner does this already.
- The gallery pages (`rc-split-timing`, `rc-port-kernels`, `rc-rail-budget`, `rc-split-upscale`) are served from `examples/dist`. Build it first with the base path or they fail with "RC demo did not initialize": `PAGES_BASE=/gi/ pnpm examples:build` (PowerShell: `$env:PAGES_BASE='/gi/'; pnpm examples:build`). Rebuild after every checkout.
- Every part runs on `main` at or after the merge of pull request 247. This branch only carries these instructions.
- Run `pnpm install --frozen-lockfile` after every checkout; dependencies changed on main this week.

## Part 1, on `main`: the fused trace kernel on Intel (closes #146)

This is the one that blocks an issue. On 2026-12-02 the Windows run for #147 saw the fused trace kernel take 27.6 ms on the Intel UHD against 16.5 ms for the separate passes (1.7 times), and about even on the RTX. Those timings were not judged: the RTX was throttled and the clock check could not read the Intel. On the Mac the fused kernel is 2.6 to 3.6% faster, and it is the default.

Wanted: a proper answer to "is the fused kernel slower on the Intel UHD, and by how much".

1. Find how #147's run got its two numbers (its progress entry and pull request 183; `rc-split-technique`'s `path-checks.ts` runs both paths on the same rays, and `--max-storage-buffers 8` forces the separate passes) and say in your entry which page and settings you used.
2. Time fused against separate on Intel and on the RTX with the machine otherwise idle: at least five repeats per arm, arms interleaved inside one run or back to back, never compared across runs made at different times. A difference under about 10% is no finding.
3. Also run `rc-split-timing` and `rc-port-kernels` (gallery pages, see the build note) on both adapters and record their rows.
4. Report median and spread per arm per adapter. If Intel is slower by more than 10% with the fused kernel, say so plainly; the lead will then decide whether Intel should default to the separate passes. Do not change the default here.

## Part 2, on `main`: what merged this week

Pull requests 238, 239, 240, 241, 242 and 247 are in main and have not run on Windows.

1. All Split RC pages: `--filter rc-split` (13 pages) on both adapters. `rc-split-technique` has one known noisy check on the Mac (about 8.4% against an 8% limit after a resize, one run in four); if only that fails, rerun once and say so.
2. The hash grid now reacts to scene changes by default (pull request 241): `rc-split-bounce-hit-grid` and `rc-split-bounce-energy` are in the 13 above. Then the lamp step with the hash grid as the bounce: `viewer-split-rc-response` with `VITE_SPLIT_RC_RESPONSE_LINK=splitsource=hit-grid&splithits=4096`, and the same with `&splitgridkept=off`. On the Mac, two-room reaches 90% of a lamp step in 129 frames reacting and 186 not.
3. 16-bit light storage (pull request 239): `--filter rc-split` again with `VITE_SPLIT_RC_LIGHT_STORAGE=float16`, and `viewer-split-rc` with `VITE_SPLIT_RC_VIEWER_LINK=splitlight=float16`.
4. The motion page (pull request 240 and 241): `viewer-split-rc-motion` with defaults, then with `VITE_SPLIT_RC_MOTION_FLICKER=1`, then `VITE_SPLIT_RC_MOTION_CASES=sponza:box-slide` if the Sponza assets are on the machine.
5. The accuracy page against Cycles (pull request 238), only if `bench/references/` is on the machine: `viewer-split-rc-accuracy` with `VITE_SPLIT_RC_ACCURACY_VIEWS=all`. It takes a long time on the Intel; the RTX alone is enough. Mac numbers to compare with are under `bounce-res/accuracy/today/` in `bench/results/split-rc-bounce-source.csv` , and in pull request 238's description.

## Part 3, on `main`: the low-memory preset (pull request 247, merged 2026-12-09)

The low-memory preset: 12.5 cm probes, 8,192 probes, 16-bit light, one ray per 4 × 4 pixels, 52 MiB against 228 MiB on the Mac. It is meant for small devices, and the Intel UHD is the nearest thing we have to one. It has only been prepared on a simulated device with WebGPU's default limits.

1. The default run is Part 2's first step (nothing may change with defaults).
2. The preset on a real device held to default limits: `viewer-split-rc` with `VITE_SPLIT_RC_VIEWER_LINK=splitpreset=low-memory`, on Intel, with and without `--max-storage-buffers 8`. Record whether it starts, the memory the viewer reports, and the frame time.
3. `viewer-split-rc-accuracy` with `VITE_SPLIT_RC_ACCURACY_LINK=splitpreset=low-memory` against a default run in the same session, on the RTX, scenes `cornell-box,two-room,sponza` at least. On the Mac the preset is within 1.5 points of the defaults on 8 of 15 views and 7% darker on the Bistro street, where it runs out of probes.

## Part 4, on `main`: the turned layout (pull request 242, merged 2026-12-09)

Two settings whose defaults are unchanged: the turned direction layout and the bounce level.

1. The default run is Part 2's first step.
2. `--filter rc-split` with `VITE_SPLIT_RC_DIRECTION_FRAME=diagonal` on both adapters. On the Mac all 13 pass; `rc-split-bounce-energy` once hit a browser timeout in the batch and passed alone.
3. Not needed: `VITE_SPLIT_RC_SECONDARY_LEVELS_COARSER=1`. It fails `rc-split-technique`'s glowing-box check on the Mac (1.95 to 1.97 against 2.00) and the setting stays at 2.

## What to hand back

- One progress entry, `progress/YYYY-MM-DD-split-rc-windows-<what>.md`, using the template in `progress/README.md`: per part, per adapter, what passed, what failed with its numbers, what was not run and why. Name the adapter, driver and browser.
- Timing and accuracy rows in `bench/results/*.csv` beside the Mac's rows for the same pages (see `bench/results/README.md` for how each file's rows are named), with the device column saying which adapter.
- A durable fact about Windows, D3D12 or the Intel driver goes in a new file under `docs/notes/`.
- Open one pull request with the entry and the rows (no code changes), and say in it whether #146 can close.
