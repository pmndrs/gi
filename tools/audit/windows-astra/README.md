# Windows Astra calibration

GI e6b7e0be · RTX 3060 Laptop · driver 592.00 · D3D12 DXR vs WebGPU software BVH. Quality and timing were captured separately.

[Replay and file guide](REPLAY.md) · [Manifest and hashes](manifest.json) · [Clock records](clocks/) · [Images and masks](images/) · [Reports](reports/)

## Findings

The two-room hash grid was darker than Capsaicin, while SHaRC was brighter. Changing the native clipping planes and lamp range had little effect. Chandra agreed on all 230,400 primary labels. Intel Sponza needs better material alignment before a whole-scene comparison.

All three sustained Capsaicin runs and all three short hash-grid runs passed their clock checks. No sustained hash-grid timing passed. The solver scopes differ, so these measurements cannot establish a speed ratio. The next test should replay the same probe rays through both traversal backends.

| Capsaicin | WebGPU hash grid | SHaRC |
|---|---|---|
| ![Native](images/cap-linear.png) | ![Hash grid](images/web-quality-linear.png) | ![SHaRC](images/sharc-quality-linear.png) |

| Chandra | WebGPU | Absolute difference |
|---|---|---|
| ![Chandra](images/ch-live-native.png) | ![WebGPU](images/ch-live-web.png) | ![Difference](images/ch-live-abs.png) |

Previews apply x/(1+x) and gamma 2.2. Metrics use linear values. Full EXRs, CSV traces, intermediate buffers, assets and binaries remain on the Windows machine.

## Linear diffuse

Errors are absolute linear RGB channel differences, with equal pixel weights. Means are RGB, without exposure or gain fitting.

| Scene and WebGPU arm | Matched pixels | Native mean | WebGPU mean | MAE | RMSE | p95 absolute |
|---|---:|---|---|---:|---:|---:|
| Two-room alignedVs-web-quality | 914,987 | 0.66112 / 0.53386 / 0.39909 | 0.47773 / 0.39323 / 0.30273 | 0.14518 | 0.18805 | 0.35850 |
| Two-room alignedVs-sharc-quality | 914,987 | 0.66112 / 0.53386 / 0.39909 | 0.87965 / 0.65111 / 0.45492 | 0.13289 | 0.17260 | 0.37003 |
| Two-room web-quality | 914,987 | 0.65946 / 0.53250 / 0.39810 | 0.47773 / 0.39323 / 0.30273 | 0.14407 | 0.18671 | 0.35653 |
| Two-room sharc-quality | 914,987 | 0.65946 / 0.53250 / 0.39810 | 0.87965 / 0.65111 / 0.45492 | 0.13403 | 0.17375 | 0.37273 |
| Intel Sponza + curtains sp-capture | 17,382 | 0.00094 / 0.00059 / 0.00041 | 0.00087 / 0.00051 / 0.00036 | 0.00010 | 0.00018 | 0.00041 |
| ch-archive ordinary | 226,329 | 0.02051 / 0.04748 / 0.04748 | 0.02025 / 0.04617 / 0.04617 | 0.00604 | 0.02087 | 0.02354 |
| ch-live ordinary | 226,329 | 0.02050 / 0.04739 / 0.04739 | 0.02024 / 0.04604 / 0.04604 | 0.00603 | 0.02104 | 0.02394 |

Capsaicin v1.3 914b9159 uses raster visibility and inline DXR by default. Its GlobalIllumination EXR with specular disabled is emissive + albedo × E / π. WebGPU uses denoised irradiance × albedo / π, excluding the separate direct buffer. Black sky, static first camera, 1280 × 720. The native AOV incorporates near-field SSGI. Shading, jitter, path selection and reconstruction differ. The differences measure agreement with this reference, not accuracy against ground truth.

The two-room rig and original GLB share binary geometry and materials. Lamp [2, 2.45, 2], RGB [1, .96, .88], 12 × 683 / (4π) glTF candela for the native importer, WebGPU intensity 12. Native original range 14 m, WebGPU fixture unlimited. Supplemental aligned native uses 10 km range and the WebGPU .05–2000 clip planes in place of .1–10000. Near-source falloff and finite range math still differ. The aligned row uses the original surface mask. The aligned control changes native RGB by only 0.00184 MAE versus the original.

Surface proxy uses positive native forward depth, WebGPU depth below far, depth difference under 2 cm, normal dot above .99, and maximum albedo channel difference below .005. Native resolve diagnostics export world position, shading normal and BRDF albedo separately. WebGPU uses geometric normals. Pixel classes do not prove triangle identity. Sponza normal maps, texture filtering, edges and metalness can exclude many pixels. On Sponza, median absolute RGB channel difference in albedo after normal and depth gating is 0.02777. Only 1.89% of the image passes the strict test. The small error on this dark subset is not a whole-scene estimate. The two-room WebGPU variants have bit-identical primary depth, normal and albedo buffers.

cap · 921,600 pixels → 921,600 valid → 917,010 depth → 914,987 normals → 914,987 albedo (99.28% of image).
sp-cap · 921,600 pixels → 921,513 valid → 838,323 depth → 450,470 normals → 17,382 albedo (1.89% of image).

Chandra 9af00e8 · emitter-only OBJ · 640 × 360 · 128 updates · one bounce. The WebGPU mask is a separate depth-tested class render checked against direct emission. Rows in quality.json are native miss, ordinary, red, cyan and columns are WebGPU in the same order. No upstream GPU timestamps are exported. The archive rows use GI’s checked-in reference, with SHA-256 validation. The fresh native run used Sefirot 571a946, LuisaCompute CUDA/OptiX, CUDA 12.4.1 and the GI capture.rs driver. The driver printed 237,506 rays at updates 1, 33, 65, 97 and 128. The fixture reports 393 groups and 262,267 triangles. The fresh native primary file is byte-identical to the archive. Native diffuse differs from the archive by 0.0007723 mean absolute RGB over the whole image. No native device memory measurement is available for Chandra. Its untimed native capture used the supplied run.ps1 lock with no cool wait, starting at 62 °C. See reports/ch-live-upstream.log.

ch-archive primary matrix [[0, 0, 0, 0], [0, 226329, 0, 0], [0, 0, 68, 0], [0, 0, 0, 4003]]
ch-live primary matrix [[0, 0, 0, 0], [0, 226329, 0, 0], [0, 0, 68, 0], [0, 0, 0, 4003]]

## Timing and clock gates

Median / nearest-rank p95 in ms from framewise sums. Native shows the diffuse subtotal from summarize.py. WebGPU shows the sum of stamped solver stages. Separate coverage and clocks preclude speed ratios.

| Run | Samples | Verdict | Median / p95 | Start °C | Loaded SM MHz min / median / max | Loaded n | Thermal / power | Memory MiB |
|---|---:|---|---|---:|---|---:|---|---:|
| cap-1 | 300 | VALID | 2.95900 / 3.06500 | 56 | 802 / 1417 / 1440 | 12 | 0.0% / 83.3% | 2091 |
| cap-2 | 300 | VALID | 2.88900 / 3.10400 | 61 | 1207 / 1425 / 1515 | 10 | 0.0% / 70.0% | 2091 |
| cap-3 | 300 | VALID | 2.81100 / 2.92900 | 60 | 1440 / 1518.5 / 1552 | 10 | 0.0% / 100.0% | 2091 |
| cap-b60 | 60 | NO VERDICT | — | 61 | 1665 / 1665 / 1747 | 4 | 0.0% / 25.0% | 2090 |
| cap-b60r2 | 60 | NO VERDICT | — | 60 | 1507 / 1507 / 1507 | 3 | 0.0% / 100.0% | 2090 |
| cap-b60r3 | 60 | NO VERDICT | — | 61 | 1447 / 1473.5 / 1500 | 4 | 0.0% / 100.0% | 2090 |
| sharc-1 | 256 | VALID | 4.04136 / 4.18406 | 58 | 210 / 1537 / 1822 | 17 | 0.0% / 88.2% | 217.4 |
| sharc-2 | 256 | INVALID | — | 61 | 1425 / 1552 / 1582 | 16 | 18.8% / 62.5% | 217.4 |
| sharc-3 | 256 | INVALID | — | 61 | 1380 / 1485 / 1567 | 15 | 13.3% / 66.7% | 217.4 |
| sharc-b300 | 256 | VALID | 3.92013 / 4.16256 | 61 | 210 / 1612 / 1830 | 18 | 0.0% / 72.2% | 217.4 |
| sharc-b60 | 60 | VALID | 4.05504 / 4.10624 | 61 | 1425 / 1425 / 1552 | 5 | 0.0% / 40.0% | 217.4 |
| sponza-cap-b60 | 60 | VALID | 6.38950 / 6.97400 | 61 | 210 / 1447.5 / 1507 | 10 | 0.0% / 70.0% | 3649 |
| sponza-web-b60 | 60 | INVALID | — | 61 | 1050 / 1417 / 1822 | 37 | 75.7% / 24.3% | 1219.7 |
| sponza-web-b60r2 | 60 | INVALID | — | 61 | 1380 / 1537 / 1740 | 35 | 8.6% / 80.0% | 1219.7 |
| web-1 | 256 | INVALID | — | 56 | 1425 / 1717 / 1800 | 22 | 9.1% / 81.8% | 1219.7 |
| web-2 | 256 | INVALID | — | 61 | 1492 / 1679.5 / 1710 | 22 | 31.8% / 59.1% | 1219.7 |
| web-3 | 256 | INVALID | — | 61 | 210 / 1567 / 1687 | 25 | 40.0% / 48.0% | 1219.7 |
| web-b300 | 256 | INVALID | — | 61 | 1582 / 1717 / 1852 | 23 | 21.7% / 78.3% | 1219.7 |
| web-b60 | 60 | VALID | 8.21896 / 8.48227 | 59 | 337 / 1687 / 1702 | 10 | 0.0% / 80.0% | 1219.7 |
| web-b60r2 | 60 | VALID | 8.05189 / 8.20170 | 60 | 1425 / 1725 / 1732 | 8 | 0.0% / 62.5% | 1219.7 |
| web-b60r3 | 60 | VALID | 8.32486 / 8.52336 | 61 | 360 / 1642 / 1642 | 10 | 0.0% / 70.0% | 1219.7 |

Native memory is the observed device-wide peak increase. WebGPU memory is solver accounting, including 1085.1 MiB of hash grid or 82.9 MiB of SHaRC for two-room. Native CSV columns 61–360 or 61–120. WebGPU requested 300, retained the last 256 due to MAX_BUFFERED_SAMPLES, or retained 60 of 60. b300 adds a 30 s idle period after warmup. b60 means a separate 60-frame burst. r2 and r3 denote repeats. Sponza web b60r2 includes a 45 s pause after warmup. The limits snapshot recorded a target of 87 °C and a dynamic limit of 73.46 W, default 80 W. Clocks were unlocked.

## Selected stage times

| Run | Probe trace + population | Update + resolve | Screen probes | Interpolation within probes | Denoise + resolve | Reflections | Visibility | SSGI | FSR |
|---|---|---|---|---|---|---|---|---|---|
| cap-1 | 0.93700 / 0.97800 | 0.52600 / 0.53900 | 1.06500 / 1.10300 | 0.38400 / 0.40800 | 0.43200 / 0.44200 | 0.14600 / 0.16100 | 0.52500 / 0.55800 | 0.30500 / 0.34400 | 0.76000 / 0.79400 |
| cap-2 | 0.91300 / 0.99300 | 0.51900 / 0.54400 | 1.04000 / 1.12100 | 0.37400 / 0.41500 | 0.42400 / 0.44700 | 0.14900 / 0.15700 | 0.51500 / 0.56600 | 0.30900 / 0.33300 | 0.73900 / 0.80300 |
| cap-3 | 0.87900 / 0.92700 | 0.50900 / 0.52200 | 1.00800 / 1.05200 | 0.35900 / 0.38100 | 0.41500 / 0.42800 | 0.14200 / 0.15600 | 0.49400 / 0.52100 | 0.29050 / 0.32700 | 0.71800 / 0.75000 |
| sharc-1 | 0.83149 / 0.86426 | 1.71275 / 1.77869 | 1.49504 / 1.55341 | 0.46899 / 0.48742 | — | — | — | — | — |
| sharc-b300 | 0.80179 / 0.85606 | 1.68338 / 1.76026 | 1.43667 / 1.53907 | 0.45107 / 0.48435 | — | — | — | — | — |
| sharc-b60 | 0.83405 / 0.84480 | 1.71776 / 1.75798 | 1.50374 / 1.51859 | 0.47206 / 0.48435 | — | — | — | — | — |
| sponza-cap-b60 | 3.71500 / 4.05100 | 0.65150 / 0.67700 | 1.11750 / 1.26400 | 0.42200 / 0.48500 | 0.90350 / 0.98400 | 0.75800 / 0.84000 | 1.92100 / 2.09800 | 0.30200 / 0.34800 | 0.83000 / 0.90000 |
| web-b60 | 4.32384 / 4.42573 | 2.50603 / 2.57584 | 1.39315 / 1.46227 | 0.43571 / 0.45875 | — | — | — | — | — |
| web-b60r2 | 4.23782 / 4.31923 | 2.46621 / 2.50838 | 1.34502 / 1.38547 | 0.42189 / 0.43520 | — | — | — | — | — |
| web-b60r3 | 4.36634 / 4.46157 | 2.53517 / 2.60301 | 1.41773 / 1.46944 | 0.44698 / 0.45978 | — | — | — | — | — |

SHaRC update column covers its full SharcBegin through SharcLookup sequence, including SharcBounce2. Its GI-1 secondBounceInUse field is null. The hash grid reports gi1-rays, populated multibounce cells and a second reservoir pass. No DDGI stack. The 230,400 probe ray figure is a capacity, not a measured ray count. No per-frame ray counters were read back.

WebGPU PageScreen, scene sync, BVH build/refit, presentation and GI denoiser are outside the selected stamps. The denoiser runs with timestamps disabled. Native build/refit and presentation are not separately exposed. Shading is partly fused with probe tracing and cache population. See reports/timings.json for per-pass distributions, memory, counters and clock records. Quality captures never contribute timing.

## Next controlled test

Export one two-room PopulateScreenProbesCells trace batch with a canonical triangle map, instance transforms, origins, directions, tMin/tMax, masks and sidedness. Replay the same bytes with the WebGPU software BVH and D3D12 inline RayQuery. Disable material evaluation and secondary rays. Compare miss bits, instance/triangle IDs, distances and barycentrics before timing traversal alone. Separate ties at shared edges. A native software replay of the same BVH bytes is needed to isolate API overhead.
