# Native calibration for the rendering lab

[Task K](PHASES.md) · [WebGPU baseline](../../REALTIME.md) · [Local replay setup](README.md)

There are two different questions. How much faster could this same code run with cheaper ray traversal? How well do our images compare with the original solvers at a fixed cost? Keep those comparisons separate.

## What can already be checked

| Evidence inspected on December 17, 2026 | What it can support |
| --- | --- |
| [Capsaicin v1.3](../../research/gi-1.0/native-capsaicin.md), commit `914b9159`, also present in the sibling Capsaicin checkout | The [Windows runner](../reference/capsaicin/run-capsaicin.ps1) records GI-1.2 on D3D12/DXR. Its historical 720p figures include a different resolution and workload. For the closest web comparison, start with [`method=gi12-rays`](../../packages/cache/src/compare-toggles.ts), which uses GI-1.2's hash grid and its own second bounce. `method=realtime` uses SHaRC. |
| [Chandra comparison](../../docs/radiance-cascades/chandra.md) and [driver](../reference/chandra/capture.rs), upstream `9af00e8` | Windows CUDA/OptiX, bundled Sponza OBJ, 640 × 360, 128 updates, one bounce. Use its primary masks and linear diffuse output to check calibration. The authors' scene differs from our ultra-light model. Its old matched images cannot certify today's rebuilt solver. |
| Local `rc-metal-run/rc-metal-results-20261126-150911/host.json` and `gi-rc-metal/docs/radiance-cascades/metal.md` | Chrome 158 on Apple M5 Pro. This is WebGPU on Metal. The [original solver was replaced](../../docs/radiance-cascades/divergence.md) after that capture. The newer [timing CSV](../../bench/results/split-rc-quiet-timings.csv) also identifies Chrome. |
| [Split RC timing fixture](../gpu/pages/rc-split-sponza-timing/main.ts) | Compares our WebGPU solver against the Three.js port, with fused and separate passes, still and moving views, back-to-back and paced runs. Useful for separating trace, lighting and deposit. Example 11 renders 960 × 540 for 1920 × 1080 presentation. |

No standalone Metal executable or matching native M5 timing trace was identified in those checkouts. A separately maintained port may exist. Record its binary or source revision, graphics API, actual traversal backend and stage timings before reporting a native speed ratio.

## What if the expensive tracing passes were free?

The [1080p audit](../../REALTIME.md) already gives a useful sensitivity test. Remove entire passes containing primary traversal, two bounce passes and SHaRC lighting, or both fused Split RC trace/deposit passes. Leave every other measured pass unchanged. This deliberately gives away some shading and deposit work too.

| Fixed Sponza, six balls | Samples of 300 | Mean timed GPU ms | Removed ms | Remaining ms |
| --- | ---: | ---: | ---: | ---: |
| Cache, full | 273 | 17.88 | 6.68 | 11.20 |
| Cache, repeat | 290 | 10.75 | 5.33 | 5.42 |
| Split RC, full | 264 | 11.98 | 6.58 | 5.41 |
| Split RC, repeat | 298 | 7.89 | 5.35 | 2.54 |

Even in the faster cache repeat, reaching **6 ms** by changing only this group would require removing about **89%** of its cost. In the slower run the other passes alone exceeded 6 ms. Profile reconstruction and GI-1 denoising alongside traversal. For Split RC the fused kernels deserve early separation.

This is fixed-cost arithmetic on sample means. GPU clocks, overlap, missing samples, untimed host passes and the roadmap's median and p95 criteria limit what these numbers imply. They predict neither frame rate nor hardware RT speedup.

### Recompute from local JSON

Run from the repository root. Replace the two ignored directories with fresh profiled output folders when needed. The script uses existing JSON only. It rejects incompatible pass sets and skips diagnostic readbacks.

```sh
node --input-type=module - bench/results/incoming/gi-{final,repeat} <<'JS'
import { readFileSync, readdirSync } from 'node:fs'
const rows = []
for (const dir of process.argv.slice(2)) {
  for (const file of readdirSync(dir).filter(name => name.endsWith('.json'))) {
    const r = JSON.parse(readFileSync(dir + '/' + file, 'utf8'))
    const p = new URLSearchParams(r.query)
    const method = p.get('method')
    if (!['realtime', 'cascades'].includes(method) || p.has('lab') || p.has('rail')) continue
    if ((p.get('scene') ?? 'sponza') !== 'sponza' || p.has('static')) continue
    if (r.width !== 1920 || r.height !== 1080 || r.intervals.length !== 300) continue
    const cache = method === 'realtime'
    const group = cache
      ? ['PopulateScreenProbesCells (trace)', 'SharcBounce1', 'SharcBounce2', 'SharcLight'].map(x => 'radiance-cache/' + x)
      : ['split-rc/trace-deposit', 'split-rc/hits/trace-deposit']
    const check = cache ? ['gi1 reproject', 'gi1 filter_x', 'gi1 filter_y'].map(x => 'radiance-cache/' + x) : ['split-rc/shading']
    for (const name of [...group, ...check]) {
      if (!Number.isFinite(r.perPass?.[name])) throw new Error(file + ' missing ' + name)
    }
    const total = r.summary.giMs
    const removed = group.reduce((sum, name) => sum + r.perPass[name], 0)
    if (!r.summary.samples || !Number.isFinite(total) || total < removed) throw new Error(file)
    rows.push({dir, method, samples:r.summary.samples, ms:total.toFixed(2),
      removed:removed.toFixed(2), remaining:(total-removed).toFixed(2), query:r.query})
  }
}
if (!rows.length) throw new Error('No qualifying runs')
console.table(rows)
JS
```

## First matched experiment

1. **Match the work.** Begin with a frozen diffuse room, then the same Sponza camera and recorded throw. Save hashes for geometry, materials, lights, camera matrices, frame inputs and settings. Match internal resolution, jitter, sun visibility method, secondary bounces, denoiser and exposure. Check linear light, primary surface IDs and emitter masks at the start and end. Report image differences first.
2. **Replay identical ray buffers.** Export origins, directions, distance bounds, masks and hit policies for one frame per ray class. Replay on WebGPU and native software traversal using the same BVH bytes, then hardware RT with its own structure. Validate hit/miss, distance and primitive identity, allowing documented shared-edge ties. Record actual ray counts, build/refit time and tracing time separately. Ray or lane limits alone cannot establish equal work.
3. **Time full pipelines independently.** Run each backend on the same machine in alternating order, three repetitions, 60 warmup frames and 300 measured frames. Include a direct control. Collect GPU timestamps under sustained load, then repeat with display pacing. Measure cold setup separately. Keep image readbacks out of timing runs. Report sample counts, per-stage and whole-frame median and p95, memory and late frames. Fused trace/deposit must be compared to the sum of equivalent native work.
4. **Publish only comparable ratios.** Report web GPU time divided by matched native software GPU time. Keep hardware RT separate. Different scene, device, work or clock conditions warrant a labeled observation only. If the alternative has a different algorithm, compare quality at equal cost instead.
