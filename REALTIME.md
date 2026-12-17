# Live GI at 1920 × 1080

December 17, 2026 · Apple M5 Pro, 20 GPU cores · Chrome 159 headless, Metal via WebGPU · Three r187

[Run the lab](tools/audit/README.md) · [Measurements and exact queries](tools/audit/realtime-m5.csv) · [Original audit](GI-AUDIT.md) · [Cache API](docs/api/radiance-cache.md)

**Keep both presets opt-in.** Split RC tracked the moving lamp fastest and had the lower measured cost. The cache cleared old light more completely after a switch. Both passed the lighting checks. Neither held a consistent 60 fps through the full test set.

## What changed

The platform's world-space probe budget leaves the screen passes unrestricted. At 1080p, the standalone cache could launch 522,240 primary probe rays per frame before bounce and shadow work. The library's original Split RC path could launch 2,073,600 screen rays and a second set of bounce rays. Both traverse software acceleration structures in these tests.

- **RADIANCE_CACHE_REALTIME** uses a standalone SHaRC world cache, two bounce rays, 32-pixel world cells and 50% uniform sampling. A 131,072-ray cap chooses the finest screen probe spacing that fits. At 1080p that is 16 pixels with 130,560 primary rays. The angular atlas, reprojection and scratch buffers scale with probe count. All 64 directional cells per probe remain. The aligned hemisphere uses the linear cosine term, fading back to the clamped lobe as normals diverge.
- A switch rejects stale spherical harmonics around receivers and suppresses the old world-cache tail there. Motion uses softer local updates around the previous and current emitter bounds, including the GI-1 denoiser. The five-unit receiver margin assumes meter-scale geometry. Adjust it to the range of the sources. Light beyond that margin can retain its history longer.
- **SPLIT_RC_REALTIME** caps primary lanes at 140,000. This resolves to stride 4 at 1080p, or 129,600 lanes, plus the cascades' second bounce. The preset uses half-precision light storage, 16,384 base probes, 0.125-unit spacing and adaptive levels. The optional allocation helper uses recorded occupancy from a representative path. It adds no per-frame GPU readback.
- During continuous emitter motion, Split RC uses recent bounds, keeps up to four rays in affected directions and gives fresh irradiance 25% weight in surviving probe slots. A switch uses a 0.25-ray history cap and skips smoothing, as do new slots. This avoids periodically resetting the entire swept path.

## Frame pacing

Both methods use full-resolution depth, normals, velocity, irradiance and output. No DDGI, bake, proxy point lights or upscaler. The host groups static geometry and permits sun shadow map reuse. Moving emitters stay separate. The Sponza scene has six emissive balls. The rail moves the camera as well. Classroom has a moving amber emitter. Each row pairs the complete run with a timing-only repeat on the same solver code. Quality readbacks start after timing.

| Method and view | fps, full / repeat | p95 frame ms | Frames over 20 ms of 300 | Timed GI ms | GI MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cache, Sponza | 30.3 / 59.2 | 57.6 / 18.3 | 276 / 2 | 17.88 / 10.75 | 359 |
| Cache, rail | 35.9 / 42.0 | 35.5 / 28.0 | 292 / 294 | 15.89 / 15.62 | 359 |
| Cache, Classroom | 43.7 / 60.0 | 28.1 / 17.7 | 225 / 0 | 12.60 / 8.21 | 305 |
| Split RC, Sponza | 37.7 / 60.0 | 33.3 / 18.5 | 286 / 0 | 11.98 / 7.89 | 250 |
| Split RC, rail | 48.8 / 60.0 | 26.5 / 18.4 | 155 / 0 | 10.05 / 8.21 | 250 |
| Split RC, Classroom | 60.0 / 60.0 | 17.9 / 17.4 | 0 / 0 | 4.62 / 5.75 | 197 |

Original standalone cache with the same host optimizations measured 25.1 fps in Sponza (29.50 ms, 512 MiB) and 34.2 in Classroom (20.79 ms, 459 MiB). Original Split RC measured 10.5 fps in Sponza (87.86 ms, 504 MiB, shorter 60-frame run). Those are single observations. The first candidate also reached 60 in all six views, but produced flashes in Classroom. The table uses the later implementation.

**Where the time went.** In Sponza the primary cache trace went from 8.24 ms to 2.60 / 2.06 ms. The two bounce passes plus SHaRC lighting went from 10.72 ms to 4.08 / 3.27 ms. GI-1 denoising alone still cost 5.18 / 2.65 ms and interpolation 2.06 / 0.96 ms. The measured cost of these full-screen passes varies even at fixed resolution. The rail spends nearly the entire 16.67 ms frame budget on GI alone. Direct-only Sponza ran at 60.0 fps immediately before and after the repeat, with p95 of 17.2 and 18.1 ms. Those controls cannot explain the variation during each run. Its cause remains open.

## Temporal response

The closed room's wall patch excludes the emitter. A step runs for 120 frames on and 120 off. Rise and fall require five consecutive samples above 90% or below 10% of the measured plateau. The [idealized diffuse reference](tools/audit/room-reference.mjs) estimates 1.586. The sweep measures the first harmonic of the wall response to an 80-frame horizontal lamp cycle, after discarding the first cycle.

| Method | Rise / fall frames | Plateau | Light left 30 frames after off | Sweep lag, frames | Amplitude |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original cache | 56 / 86 | 1.329 | 24.76% | 16.54 | 0.647 |
| Real-time cache | 10 / 9 | 1.511 | 0.068% | 9.64 | 0.746 |
| Real-time Split RC | 6 / 9 | 1.585 | 6.16% | 3.10 | 0.808 |

At 60 fps the new cache still trails the swinging lamp by about 161 ms, Split RC by 52 ms. Both take longer in wall time when frames drop. The cache is 4.7% below the room reference. The measurement is specific to this patch, motion and lighting.

| Scene | Held mean absolute change, original cache / cache / Split RC | Moving tile reversal p99, cache / Split RC |
| --- | ---: | ---: |
| Sponza | 0.252% / 0.320% / 0.272% | 0.849% / 0.643% |
| Classroom | 0.129% / 0.179% / 0.192% | 0.853% / 0.682% |

Split RC's Classroom moving reversal score fell from 3.85% before projection smoothing to 0.68%. Its sweep lag increased from 0.18 to 3.10 frames. The cache trades slightly higher held noise and softer spatial detail for speed. Samples come from linear irradiance every eight pixels for 60 frames after a 120-frame hold, then another 60 in motion. Some balls have settled by then. A tile reversal measures a change immediately followed by an opposite change. These checks can miss isolated flashes, light leaks, trailing light or detail lost to smoothing. The rail has timing coverage only.

## Reproduction and scope

Run `node tools/audit/replay.mjs --baseline` with the [local server and assets](tools/audit/README.md). The [checks](tools/audit/regression.mjs) require at least 59 fps, p95 at most 18 ms and zero intervals over 20 ms in each 300-frame view after 60 warmup frames. The full run failed timing in five of six views. All response, sampled stability and recorded cascade capacity checks passed. The two direct controls show how little margin this p95 threshold leaves on this host. The thresholds were kept unchanged.

The CSV separates the initial candidate and original methods (live), intermediate moving bounds (track), final quality suite (final), timing controls (repeat) and reduced ray budget (compact). The query identifies every variation. The local JSON and PNG files remain in `bench/results/incoming/gi-<stage>/`. Short room timings are incidental. GI pass times include the GI-1 denoiser for profiled cache scenes, and exclude host rendering, presentation and untimed copies. Memory is the platform estimate. The headless canvas renders 1920 × 1080 even when scaled for the preview. No matched native Metal or hardware RT timing was taken. The baked TypeGPU scene is outside this comparison.

## Can a smaller cap sustain 60?

An [84,000-ray override](http://127.0.0.1:5196/audit/?method=realtime&merged&map&film&h=1080&rays=84000) selects 20-pixel spacing and 82,944 primary rays. Use `{ ...RADIANCE_CACHE_REALTIME, maxProbeRays: 84000 }` to try it. In the profiled run it delivered 59.0 fps in Sponza (11 frames over 20 ms), 60.0 on the rail and 60.0 in Classroom. Estimated Sponza GI allocations fell to 341 MiB.

The four additional rail runs (pairs in the CSV) used the ordinary cache technique without the lab's denoiser timestamp wrapper. Compare frame pacing within the block. Its GPU totals exclude the denoiser.

| Run order | Ray cap | fps | p95 frame ms | Frames over 20 ms |
| --- | ---: | ---: | ---: | ---: |
| 1 | 131,072 | 59.2 | 17.8 | 7 |
| 2 | 84,000 | 60.0 | 17.7 | 0 |
| 3 | 84,000 | 60.0 | 17.5 | 0 |
| 4 | 131,072 | 55.1 | 20.5 | 20 |

**Keep the higher cap for lighting quality.** At the lower cap the swing stayed close to 9.6 frames, but the switch took 16 frames to reach 90%. The plateau missed the reference by 5.18% and Sponza's held change rose to 0.344%. Neither cap met all the requirements together.

The next experiment should keep the lower steady ray count and reassign work toward changed receivers right after a switch. Measure the displaced samples' effect on distant surfaces at the same time. Next, profile the full-resolution GI-1 reprojection and filters against the same rail before reducing output resolution. A comparison with native implementations needs the same camera, lighting, ray counts, scene acceleration structures and GPU timing boundaries, with hardware traversal recorded separately.
