# When does reconstruction earn its cost?

## Tracing (measured)

- **The receiver filter still helps.** At 1080p in Sponza, removing the spatial pass from Traced Receivers (TR) increased stationary variation after the stop from 0.38% to 1.45%. Keeping both the receiver pass and GI-1 image denoising improved motion error and early cut stability. It also raised the allocation from 0.95 to 167.06 MiB.
- **Reset scope matters.** The image filter's soft response kept three quarters of the lit reference immediately after shutoff. Resetting its history on edits removed that residual but lost thin-source smoothing during motion.
- **Use drained frame time to judge upscaling.** Solver time, frame throughput, completion latency and GPU memory can move in different directions. On the small room route, upscaling saved solver time without improving the browser-paced frame interval.

[Per-run CSV](../../bench/results/gi-qual-reconstruction.csv) · [Native controls](https://github.com/pmndrs/gi/pull/305) · [Coverage and source experiments](https://github.com/pmndrs/gi/pull/306)

### GI-QUAL-900 · What filtering fixes

Use the same viewer, native output and linear diffuse irradiance score as the earlier comparisons. The TR base uses a 20 px pitch, early roulette, up to 18 segments and the Latch placement rule. `unfiltered` disables the receiver spatial pass. It still uses the receiver history. `combined` retains the pass and adds `Gi1Denoiser` from denoiser 2.1.0. `replaceFilter` runs the image denoiser without the spatial pass. The denoiser uses neighborhood history clipping, the current screen normal and depth, its own history, depth-derived camera motion and no alpha hint. No object velocity is available.

| Native moving error, seed 4 | Room | Sponza | Bistro Interior | Solver and filter |
| --- | ---: | ---: | ---: | ---: |
| TR-200, preserved control | 3.79% | 14.49% | 15.75% | 0.95 MiB |
| Without receiver spatial pass | 4.20% | 15.79% | — | 0.95 MiB |
| Combined | 3.41% | 11.48% | 14.59% | 167.06 MiB |
| Replace receiver spatial pass | 3.72% | 11.94% | 14.21% | 167.06 MiB |
| Selective Hybrid plus image denoiser | 4.07% | 9.24% | 11.68% | 189.36 MiB |

Selective Hybrid uses the sparse fallback rule from [#306](https://github.com/pmndrs/gi/pull/306). With the image filter it took 8.34 ms in Sponza and 16.58 ms in Bistro, over the respective 8 and 12 ms solver budgets. Combined TR took 7.23, 5.95 and 10.22 ms. Its Sponza reveal error remained 62.81%, compared with 53.81% for hits only on the original seed 4. In the central room crop, combined TR reduced zero pixels to 28.21% yet left 75.39% block error. The selective Hybrid with filtering had no zero pixels and 11.02% error. Smoothing a hole can hide it without restoring its energy.

TR-200 previously showed 1.34% and 3.99% early variation after the room and Sponza cuts on seed 7. Combined filtering brought those down to 0.39% and 2.21%. Sponza variation after the full stationary hold was still 0.39% with both filters, versus 0.27% for the base TR stress run. These are different windows and should be reported separately.

| Edit metric | Receiver filter | Combined, soft response | Combined, reset on every edit |
| --- | ---: | ---: | ---: |
| First dark frame / lit reference | 0% | 75.57% | 0% |
| Moving point light, block error | 6.9% | 97.83% | 6.85% |
| Door step, first frame | 4.6% | 7.12% | 4.58% |
| 4 cm emitter, moving error | 34.41% | 26.38% | 34.46% |
| Longer move behind grille, moving error | 32.43% | 29.68% | 32.45% |

Point light and door rows use TR. The last two rows use the enumerated source method with one primary projection per receiver. `reset` and `resetSource` discard image history whenever the platform reports any global, light or region change. The receiver solver still handles its own invalidation. On the plain strip the soft filter met the three-frame recovery rule at sample 3, the reset version at 7 and the receiver filter alone did not recover in 13 samples. The soft filter's late error was still 28.11%. Recovery means proximity to the final six-frame mean error, not agreement with the true solution. The wall-cut control measured zero sampled carryover for both denoiser arrangements at both extents.

The additional 166.11 MiB includes the image denoiser's allocation, the intermediate RGBA16F irradiance, an RGBA16F motion texture, two R32F depth textures and the camera constants. The first trial incorrectly applied a receiver-only memory guard to the postprocessing allocation. Its failed page is excluded. The rerun required zero field updates and at most 4 MiB for the base receiver solver and charged the entire filter in the combined size. No externally denoised solution fits a 4 MiB total.

### GI-QUAL-1000 · Native versus upscaled presentation

The first number in each cell is solver GPU time. The second is drained whole-frame time. Both are ms. These camera replays use a shorter out-and-back route than the irradiance qualification, so compare columns within the same row.

| Method and scene | Native 1080p | 720p → 1080p | 540p → 1080p |
| --- | ---: | ---: | ---: |
| Breakfast Room · Hybrid | 4.37 / 16.78 | 2.26 / 16.59 | 1.90 / 16.63 |
| Room · TR | 5.60 / 16.70 | 4.50 / 16.62 | 3.64 / 16.70 |
| Sponza · Hybrid hits only | 5.90 / 16.71 | 3.33 / 16.77 | 2.07 / 16.68 |
| Sponza · Split RC V2 | 14.14 / 20.75 | 7.91 / 17.17 | 5.41 / 16.70 |
| Bistro Interior · Hybrid | 14.13 / 37.53 | 6.75 / 40.75 | 4.76 / 39.47 |
| Bistro · TR | 7.95 / 35.24 | 5.07 / 41.57 | 4.59 / 40.01 |
| Bistro · Split RC V2 | 28.63 / 51.95 | 14.34 / 41.46 | 9.46 / 41.62 |

The native and 720p cells for V2 and Bistro Hybrid are medians of seeds 16–18. Seed 17 launched 720p first. The other cells are seed 16 diagnostics. All three paired comparisons moved in the same direction across all three seeds.

- **V2 earned a 720p follow-up.** Its median whole-frame time fell 17.3% in Sponza and 20.2% in Bistro. The Bistro 720p solver still exceeded the 12 ms target. One 540p screen passed that solver limit but was no faster end to end than 720p. V2's 720p mean absolute final RGB change from native was 0.86% in Sponza and 1.11% in Bistro. These differences describe the composite. They do not establish path-reference accuracy.
- **Native remained competitive for the receiver methods.** Bistro Hybrid's median solver time dropped 52% at 720p but the median frame became 8.6% slower. The native frame times ranged from 37.52 to 38.33 ms versus 39.72 to 43.14 ms at 720p. The measurements isolate the end-to-end effect of changing input size. They do not identify the bottleneck inside the host.
- **Pitch accounts for part of the apparent gain.** TR normally holds 20 input pixels per tile. In the room, using 13 px at 720p and 10 px at 540p approximately preserved native site density. That reduced the 540p display difference from 1.84% to 1.28%, with solver time increasing from 3.64 to 5.42 ms. Frame time stayed near 16.7 ms.
- **The memory trade is real.** Room TR's solver fell from 0.95 to 0.42 MiB at 720p. Tracked viewer allocations rose from 517.25 to 694.28 MiB. Bistro V2 rose from 3,681 to 3,853 MiB. Lower solver storage does not imply lower application memory.

### Decision

Keep TR-200 as the low-memory control. Retain the built-in receiver spatial pass. A full-resolution temporal denoiser can help selected moving views at substantial memory cost, but even good post-stop stability can coexist with lost lighting or stale history. Prioritize a local change policy that distinguishes an extinguished light from continuous emitter motion. Recheck the plain switch, moving lamp, thin emitter and door independently. For the existing V2 line, investigate the 720p operating point with display-resolution references and a second adapter. No general renderer, denoiser or upscaling default qualifies on this evidence.

### Display measurement contract

The display test uses a 1920 × 1080 canvas. Native has no jitter. Quality and performance use the viewer's built-in temporal upscaler with jitter at 1280 × 720 and 960 × 540. Each solver and the V2 receiver adapter operate at the actual input size. The method labels refer to the TR-200 baseline, full Hybrid, hits-only Hybrid and the CMP.62 WaveSpan60 snapshot (`wave`). The method-specific GI path runs alone. In particular, a Split host provides common inputs but does not add another solve.

Each timed replay warmed for 32 frames, moved forward for 16 and reversed over 16. The measured time windows wait for queue completion every eight frames. `us` and `p95` are GPU microseconds for the solver including its own reconstruction. The first moving frame is excluded from those two statistics. `wallMs` includes all 32 moving frames, camera work, the browser frame loop, rendering, upscaling where applicable and queue drains. Frame pacing limits what this shows near 60 Hz. A separate replay measures four single-frame synchronized completion times (`latency` is their lower median in ms). Neither metric measures physical display latency.

During the separate replay we captured the final canvas as 240 × 135 RGB thumbnails. `nativeDelta` averages absolute RGB differences from the same method's native replay over frames 8, 16, 17, 24 and 32 divided by 255. `turnDelta` compares frames 16 and 17 within a replay. `settleDelta` compares the return frame to stationary frame 12 and `lateDelta` compares stationary frames 3 and 12. They include scene shading and tone mapping. They can miss small artifacts. A low value means similar final pixels and says nothing about whether the native GI was physically accurate. Only the linear reference comparisons address that question.

`bytes` is the method allocation. `postBytes` is an included subset. `tracked` counts WebGPU buffers and textures requested from the device during viewer mount and the first replay, subtracting explicit releases. `setupPeak` includes temporary preparation. These totals include the scene and other viewer work and already include solver resources. Texture counts use logical formats, mip sizes, layers and samples. No observed format was unclassified. Exclusions include device resources created before instrumentation, driver alignment, internal allocations and the effect of implicit frees. The figures measure requested resource sizes. Physical residency remains unknown. The larger upscaled totals cannot all be attributed to a single pass.

All runs used a single Apple Metal 3 adapter and Chrome 159.0.8154.113. CSV keys give protocol, method, seed, optional extent or quality and metric. Errors and changes are fractions. The `curve`, `crop`, `stress` and edit protocols retain [the earlier masks and definitions](https://github.com/pmndrs/gi/pull/305). Source and reset tests use [the emitter and edit fixtures](https://github.com/pmndrs/gi/pull/306). The CSV commit is the local experimental revision. The research PR carries no renderer implementation.
