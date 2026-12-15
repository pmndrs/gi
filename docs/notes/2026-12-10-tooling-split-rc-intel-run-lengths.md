# Split RC pages on the Intel UHD take far longer than their timeouts assume

2026-12-10, Windows laptop (Intel UHD `gen-12lp`, driver 31.0.101.5333, Chrome 158 headless, D3D12), main `4417a4a7`.

- `rc-split-technique` takes about 520 s on the Intel UHD (47 s on the RTX 3060). Its `timeoutMs` is 300 s, so on Intel it fails as "Timed out after 300000 ms without a report" every time. Run it with `--timeout 1200000`; it then passes. Most of the time goes to its timing sections (light storage, paper probes, cut history).
- A whole `--filter rc-split` batch on Intel takes about 17 minutes. `rc-split-bounce-hit-grid` alone is 366 s, `rc-split-bounce-world-cache` 238 s.
- `rc-port-kernels` (gallery) does not finish inside its own 1,500 s on Intel. `rc-split-timing` takes 7 minutes there.
- `rc-split-bounce-energy` and `rc-split-bounce-network` only run when `@pathtracer/mlp` is found. A worktree looks for it at `.claude/worktrees/pmndrs-pathtracer`; without it the batch quietly runs 11 pages instead of 13. A junction to the main checkout's sibling (`dev/pmndrs-pathtracer`) is enough.

Plan an Intel pass with these lengths in mind, and pass `--timeout` for the technique page.
