# Moving emitters and receiver history

December 17, 2026 · Apple M5 Pro · Chrome WebGPU on Metal · 1920 × 1080

[Rendering lab](http://127.0.0.1:5196/audit/lab.html) · [Interactive candidate](http://127.0.0.1:5196/audit/?method=realtime&h=1080&merged&map&local=1&directional) · [Measured lighting](response-m5.json) · [Timings](directional-m5.csv) · [CPU references](REFERENCES.md) · [Task board](PHASES.md)

**Decision** — Keep this opt-in. The moving lamp responds 43% sooner at the same primary ray budget. Both curtains are steadier. The newly spawned ball still takes several frames to light the curtains, and the floor reversal score increased. A visibility test for a single directional cell cannot identify every affected surface.

## What changed

```ts
const cache = new RadianceCacheTechnique({
    ...RADIANCE_CACHE_REALTIME,
    geometryReceiverRadius: 1,
    compactDenoiserResets: true,
    directionalMotion: true,
});
```

1. The [previous experiment](CURTAINS.md) reduced the margin on emissive geometry and compacted the eight-frame GI-1 reset list. It stopped global pulses on collision at the expense of response to a continuously moving lamp.
2. For motion, send the original previous and current emitter boxes to the screen probes in the existing uniform. Preserve expanded regions for SHaRC and the denoiser. Preserve the hard reset path for a new object and material switches.
3. For each probe direction, test the receiving hemisphere, approximate angular footprint and last hit distance. A closer hit suggests an occluder. Keep history for unrelated directions. Use one sample of history within 3.5 emitter bounding sphere radii, six out to six radii, and regular history farther away. Skip spatial filtering on the closest affected directions with a measured hit distance. This avoids mixing in adjacent probes still showing an earlier pose. Empty cells can still keep old light until sampled.
4. This changes how samples are reused. The underlying screen dispatch, 131,072 primary ray budget and two SHaRC bounces are unchanged. There is no extra visibility ray. A historical hit is an approximate blocker, especially on thin geometry. Bounds ignore emitter intensity and shape. A long bright light or fast motion can exceed the assumed footprint. The 16 slots prioritize hard events. Excess movers share a broad region, and simultaneous hard events can displace moving regions. The shader tests exercise old and new positions, backfaces, a nearer hit, a different direction and two distances.

## Matched room

The CPU reference integrates 138,240 paths at each pose. Discard the first cycle and compare the next two at corresponding timestamps, including phase error. The new summary uses those same frames for brightness and temporal metrics. Older swing summaries averaged frames 60–119 for brightness, a partial cycle. The comparison below uses the recorded series.

| Solver | Lag at 60 Hz | Swing gain | Mean bias | Relative RMSE |
| --- | ---: | ---: | ---: | ---: |
| Real-time cache | 9.62 frames | 83.9% | −4.0% | 29.1% |
| Compact + 1 m, prior run | 10.58 frames | 73.1% | −1.1% | 30.5% |
| Compact + 1 m + directional | 5.51 frames | 83.9% | −3.8% | 18.0% |
| Real-time Split RC | 3.03 frames | 90.1% | −5.9% | 12.9% |

The candidate reached 90% on in 10 frames and 10% off in 9. Its settled level was 1.511 against 1.582 on the sampled grid. A separate swing repeat measured 5.50 frames. In exploratory runs, shortening history by angle alone still took 7.7 frames. Disabling spatial filtering throughout gave 5.3 frames. Selective bypass kept most of that gain. Keeping two samples nearby increased delay to 7.8 frames. Changing the share of guided rays offered little benefit.

## Sponza

The replay settles six balls, records 60 quiet frames, then tracks a seventh ball for 120 frames. All three 360-frame pre-roll captures share a camera and trajectory. Values below are the mean of per-frame display reversals relative to local brightness. Reversals include legitimate motion. The floor especially needs a foreground mask.

| Area | Original after throw | Candidate after throw | Candidate quiet | Original → candidate during collision |
| --- | ---: | ---: | ---: | ---: |
| Left curtain | 0.487% | 0.150% | 0.097% | 0.424% → 0.118% |
| Right curtain | 0.312% | 0.102% | 0.104% | 0.421% → 0.095% |
| Far wall | 0.0106% | 0.0048% | 0.0047% | 0.0159% → 0.0042% |
| Floor | 0.137% | 0.167% | 0.107% | 0.119% → 0.150% |

Global GI-1 resets fell from 29 to zero. The earlier compact + 1 m run alone measured 0.123% / 0.096%. Most stability comes from that change. Directional updates trade a little of it for much faster lamp tracking.

### Light that is still missing

Subtract the dark throw from the glowing throw at the same phase. The CPU column is the seventh sphere's direct contribution only. The measured differences include indirect bounces, stochastic error and different invalidation events. These are linear irradiance values before tone mapping.

| Patch and frames | CPU direct | Raw GI difference | Filtered GI difference |
| --- | ---: | ---: | ---: |
| Left 0–4 | 0.02746 | 0.01221 | 0.00212 |
| Left 5–10 | 0.02512 | 0.02437 | 0.01302 |
| Left 11–20 | 0.02044 | 0.02116 | 0.01960 |
| Right 5–10 | 0.01027 | 0.00730 | 0.00309 |
| Right 26–54 | 0.00852 | 0.00766 | 0.00724 |

The first few frames implicate both sampling and denoising. By frames 5–10 the largest left-side loss occurs after the raw stage. **Next experiment** — record GI-1 history weight and emitter-hit confidence alongside a receiver ID. Shorten denoiser history only where multiple fresh samples support an irradiance change. Check for trails after the lamp leaves, and for false updates on the far side of a blocker. Require a faster rise without increasing the floor or curtain scores.

## Performance

The full replay passed all five cache checks. Fixed Sponza, the moving camera and Classroom averaged 60 fps at frame p95 of 17.3, 17.2 and 16.8 ms. Profiled GI including GI-1 averaged 8.30, 8.77 and 6.11 ms respectively. Sponza used 359 MiB of tracked GI resources. Split RC averaged 60 fps too, but both Sponza runs measured 18.4 ms p95 against the 18 ms gate. On the repeat rail the original cache and candidate measured 8.84 and 8.80 ms of GI. Their frame p95 was 16.8 and 18.6 ms. None of these 300-frame runs had intervals over 20 ms. Some earlier exploratory 200-frame tests fell to roughly 44 fps. This device does not hold identical timing across runs. The result does not establish a general speedup or sustained 60 Hz.

The timing CSV records the first replay followed by the corrected swing and paired rail check. It omits the first replay's partial-cycle swing rows. The lighting JSON retains those runs' complete time-series comparisons. The lab's displayed pre-roll timing excludes crop readback and precedes the event. Use profiled runs to judge GPU cost.

## Reproduction

Follow [setup](README.md) and run these from the checkout root. The regression command will report missed gates even when all captures succeeded.

```sh
node tools/audit/check-swing-reference.mjs
node tools/audit/curtains.mjs
node tools/audit/replay.mjs --directional
pnpm test:gpu --filter radiance-cache-image
```

The curtain batch produces standalone original vs. compact and original vs. directional comparisons plus a response report. To rescore existing files, pass the original lit run, candidate lit run, candidate dark run and any room swings to `node tools/audit/response.mjs` in that order. The script checks the saved 1080p camera, patch definitions, sphere positions and candidate settings. For the second scene follow the [Classroom guide](CLASSROOM.md).
