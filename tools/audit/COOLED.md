# Comparing cooled Sponza bursts

Use fresh sibling checkouts of `pmndrs/gi` and `pmndrs/denoiser`, both on `codex/gi-windows-response`. The previous [Windows validation](WINDOWS.md) uses older branches. From a new directory in PowerShell run

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone --depth 1 --branch codex/gi-windows-response https://github.com/pmndrs/gi.git gi
git clone --depth 1 --branch codex/gi-windows-response https://github.com/pmndrs/denoiser.git Denoiser
if ((git -C Denoiser rev-parse HEAD) -ne '45f9893fd828b060ce977ba4302b301b6bf9d512') { throw 'Check Denoiser revision' }
Set-Location gi
pnpm install --frozen-lockfile
node tools/audit/setup.mjs
$env:GI_DENOISER_SOURCE = '../Denoiser'
pnpm examples --host 127.0.0.1 --port 5197 --strictPort
```

Use Node 22.22+ and pnpm 10.23.0. Keep AC power, unchanged settings and a visible Chrome window. Avoid competing GPU loads. Run from the GI root in a second PowerShell window. The runner takes the shared bench lock itself.

```powershell
$env:GI_DENOISER_SOURCE = '../Denoiser'
$env:AUDIT_ORIGIN = 'http://127.0.0.1:5197'
$env:AUDIT_GPU = 'nvidia'
$env:AUDIT_OUTPUT = "bench/results/incoming/cool-$(Get-Date -Format yyyyMMdd-HHmmss)"
node --test tools/audit/cooled-check.mjs
node tools/audit/cooled.mjs opening late
node tools/audit/cooled.mjs --score
```

Use a new output directory for each capture. The last command replays a completed capture without launching Chrome. On macOS leave AUDIT_GPU unset for descriptive results. The commands default to two passes in opposite orders. Set AUDIT_REPEATS to change that count. With no positional arguments the runner measures only opening and late.

- All arms use 1080p, 32 moving lights, up to 49,728 probe rays and 115,200 shadow rays. The first three arms use the 3× gate. Compare the control, depth tiles alone and the combined candidate. The fourth arm (response) changes only the combined candidate’s whole-probe threshold to 1.5×. All arms retain six votes at 3× each. Set AUDIT_STEPS=1 for eight cumulative arms adding depthTiles, drawLast, denseSun, edges=grazing, fine, motionScale=32 and the 1.5× threshold in sequence.
- Opening uses 60 stationary warmup frames followed by camera ticks 0–59. Late primes ticks 240–299 and measures ticks 300–359 with fresh history. This matches poses across variants and skips the thermal cost of running the whole rail. It cannot reproduce 300 frames of accumulated history or establish sustained speed.
- earlyFlash and lateFlash use the fixed camera, measuring 60 frames each starting at ticks 120 and 300. Their readbacks are for quality only. Compare clear-pixel events over five display levels, peak reversal and tile metrics across both passes. Check visible boiling separately.
- Each burst waits for the GPU to drop below 63°C for up to 15 minutes. The runner reads NVIDIA telemetry every 200 ms when available. Keep the raw files, plan.json, clock.json, telemetry.json and summary.json. Report clocks, power limiting, frame p95, intervals over 20 ms, GI and resolve time in both orders.
- An accepted comparison requires visible frames, common GPU source ticks and valid [clock verdicts](../gpu/clock-note.ts) for both the whole process and the timed slice in both arms. Both verdicts use the launch temperature. The slice uses host reading times and the browser clock. Short bursts may lack five loaded readings. Missing telemetry or multiple NVIDIA adapters cannot qualify. Power limiting alone is allowed, so inspect clock differences before attributing speed changes.
- Deltas are destination minus source. GPU deltas use common source ticks only, including separate light-list cost in resolve. CPU and intervals cover all 60 ticks. Check coverage and missing timestamps before drawing conclusions. Avoid ranking candidates on a single pass.

## Separate quality pass

Run this after the timings. It uses the same lock, without clock qualification. Save the JSON summaries and report partial results if time runs out. Do not change power or clock settings. Use a fresh folder if repeating any step.

```powershell
$env:AUDIT_GATE = 'response'
$env:AUDIT_REPEATS = '2'
$env:AUDIT_OUTPUT = "bench/results/incoming/quality-$(Get-Date -Format yyyyMMdd-HHmmss)"
node tools/audit/decay.mjs mixed long dark throw room early spikes
```

For the matched dark controls run the following with a fresh output directory. Compare the 3×, 2× and 1.5× ratios in summary.json. For each receiver report filtered own.rise, own.decay, darkDrift and remaining. Use this pass to check for background loss before ranking the faster settings.

```powershell
$env:AUDIT_GATE = 'paired'
$env:AUDIT_REPEATS = '1'
$env:AUDIT_OUTPUT = "bench/results/incoming/paired-$(Get-Date -Format yyyyMMdd-HHmmss)"
node tools/audit/decay.mjs mixed bright
```

Report half-rise, half-decay, late energy, residual, absolute filtered floor reversal against quiet, curtain mean and worst ten-frame reversal, tile peak and clear-pixel events over five. Include both commits, device, driver and Chrome build. For a shorter first check use one pass and `mixed dark throw`. See [response measurements](RESPONSE.md) for the Mac comparison. No PRs or issue changes are needed.
