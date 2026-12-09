## Tooling and environment

- **The gallery test pages need the examples site built with its base: `PAGES_BASE=/gi/ pnpm examples:build`.** The test server serves `examples/dist` under `/gi/`, as GitHub Pages does. A plain `pnpm examples:build` writes asset links from `/`, every script 404s, and the pages (`rc-split-timing`, `rc-port-kernels`, `rc-rail-budget`, `rc-split-upscale`) fail after two minutes with "RC demo did not initialize: Starting WebGPU…", which reads like a broken gallery. Source: the lead's run of 2026-12-08 on the M5 Pro, `tools/gpu/contract.ts` (`EXAMPLES_SITE_BASE`).
