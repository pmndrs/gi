# Windows validation of the Sponza cache

Use a fresh short path and PowerShell with Node 22.22+, pnpm 10.23.0 and Chrome. Leave other worktrees, issues, PRs and GPU settings alone. No pushes. Record both commit IDs, browser, GPU, driver and clock behavior. Prioritize the RTX 3060. Target about 45 minutes and report partial results if needed.

## Setup

Start in an empty directory. If you already cloned the GI branch, just place Denoiser beside it. Only the FFX source is needed from Denoiser. Skip LFS weights.

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone --depth 1 --branch codex/gi-windows-decay https://github.com/pmndrs/gi.git gi
git clone --depth 1 --branch codex/gi-windows-decay https://github.com/pmndrs/denoiser.git Denoiser
if ((git -C Denoiser rev-parse HEAD) -ne 'd47cc9e0e040d9ecb061ddcaa1bdd3b37b7d34a2') { throw 'Check Denoiser revision' }
Set-Location gi
git rev-parse HEAD
pnpm install --frozen-lockfile
node tools/audit/setup.mjs
$env:GI_DENOISER_SOURCE = '../Denoiser'
pnpm examples --host 127.0.0.1 --port 5197 --strictPort
```

## Run

Use a second PowerShell in the same new gi folder. Keep the server running. Use AC power, avoid competing GPU loads and flag any clock cap, especially 780 MHz. Keep the clock file for each run. Each batch uses fresh output and the shared GPU lock.

```powershell
$env:AUDIT_ORIGIN = 'http://127.0.0.1:5197'
$env:AUDIT_GPU = 'nvidia'
$env:AUDIT_REPEATS = '2'
$env:AUDIT_GATE = 'both'
$env:AUDIT_OUTPUT = "bench/results/incoming/rtx-$(Get-Date -Format yyyyMMdd-HHmmss)"
node tools/reference/bench-lock.ts run --what "Sponza RTX" --clock-file "$env:AUDIT_OUTPUT.clock.json" -- node tools/audit/decay.mjs throw spikes timed rail mixed park room
```

If time allows run the five lookup diagnostics on RTX once and save their scores.

```powershell
$env:AUDIT_REPEATS = '1'
$env:AUDIT_OUTPUT = "bench/results/incoming/ages-$(Get-Date -Format yyyyMMdd-HHmmss)"
node tools/audit/decay.mjs ages
node tools/audit/lookup-score.mjs (Get-ChildItem "$env:AUDIT_OUTPUT/raw/*.json").FullName
```

On Intel UHD try a single pass, starting with the room. Report unsupported features and timeouts. Keep resolution at 1080p.

```powershell
$env:AUDIT_GPU = 'intel'
$env:AUDIT_REPEATS = '1'
$env:AUDIT_OUTPUT = "bench/results/incoming/intel-$(Get-Date -Format yyyyMMdd-HHmmss)"
node tools/audit/decay.mjs room throw mixed park
```

## Report

Return summary.json per batch, clock notes and a short comparison. Retain raw data locally. All arms keep a 5 m, 32-frame world window. Compare world only, the standard gate (`fast`, 4× and eight votes) and lower gate (`fast=3&votes=6`). Repeat order reverses. Mixed leaves six lamps at 1% power and subtracts the measured background.

1. Prioritize stability. Compare daylight mean, worst ten-frame mean and peak brightness reversal on both curtains, 32-light tile peaks and individual pixel spikes. Flag regressions over 10% and any visible boiling.
2. Report throw and rail FPS, p95, frames above 20 ms and GI timestamps separately. Flag p95 above 16.67 ms. Timing comparisons require stable clocks. Avoid cross-machine speed claims.
3. Compare filtered and raw half-rise and half-decay, late energy and residual vs CPU on both curtains and floor. Under 20 frames is a secondary goal. See [the Mac results](DECAY.md).
