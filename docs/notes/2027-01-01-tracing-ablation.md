# Traced Receivers · Separate sample reduction and temporal reuse

[Per-run data](../../bench/results/gi-qual-ablation.csv) · [Bounded scheduler](https://github.com/pmndrs/gi/pull/317) · [Dense controls](https://github.com/pmndrs/gi/pull/314)

## GI-QUAL-3600 · Hold tile selection fixed

The 14 px scheduler from #317 trades away both updates and samples per update. We repeated its 14-tile ranking with the same history confidence rules. For the second run, every selected tile gets eight rays. Retained tiles still perform no tracing. A selected tile with two distinct sites gets four samples per site. Offsets, placement and history weight increments are unchanged.

To check selection, we recorded a two-bit state per tile (invalid, held, traced) on **every** moving frame and compared all 32 maps per pair. This verifies the decisions after warm-up. It does not constrain individual path identities when the ray count changes.

| Original route | Four-ray fallback, motion / reveal | Eight rays, same selected tiles | Full update every frame |
| --- | ---: | ---: | ---: |
| Sponza | 13.45% / 67.39% | 12.27% / 64.94% | 11.82% / 62.39% |
| Breakfast Room | 2.95% / 14.10% | 2.93% / 14.13% | 2.76% / 14.03% |
| Bistro Interior | 14.23% / 33.27% | 14.13% / 32.39% | 13.30% / 30.41% |

The Sponza and Breakfast Room pairs use `rankMatch` and `rankEight`. Bistro uses `wide` and `wideEight`. Every reported pair matched across all 32 moving frames. The original Bistro replay changed workgroup width from 64 to 128 and its selection maps diverged starting at frame 10. We retained that first eight-ray result as `diagnosticOnly` and repeated the pair using one 128-lane shader with a runtime switch. The repeated selection matched the original 64-lane control as well. The exact cause of the first divergence remains unknown. Workgroup width, padding and extra diagnostic readbacks limit timing comparisons here.

Across the four scored poses, restoring the missing four rays on selected tiles added 32,720 primary samples in Sponza, 3,712 in Breakfast Room and 5,520 in Bistro. This closed roughly 73% of the Sponza motion gap between the scheduler and full updates. In Bistro it closed only about 11%. The remainder includes the effects of skipped updates and their history. The test also changes the random sample identities within upgraded tiles. Motion and reveal rankings need separate checks. In Sponza both schedules still measured 1.36% variation at the end of the original 32-frame hold.

## GI-QUAL-3700 · Restore full updates only after the stop

Keep the previous scheduler through the last moving frame. At the known stop, continue scheduling (`rankHold`) or update every live tile with eight rays (`rankStop`). No history reset occurs at the switch. This is an experimental switch at a fixed frame, with no automatic stop detector. Each pair matched in motion error, reveal error and audited ray counts before the stop. `denseHold` traces the full layout throughout.

| Sponza | First eight variation | At 32 | At 96 | Error at 32 | Error at 96 | Stopped GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, scheduled | 5.71% | 1.36% | 0.16% | 8.99% | 7.97% | 4.39 |
| Original, restore | 6.14% | 0.43% | 0.14% | 8.76% | 7.80% | 6.62 |
| Original, dense throughout | 5.32% | 0.40% | 0.14% | 8.67% | 7.79% | 6.51 |
| Reversal and cut, scheduled | 3.51% | 0.70% | 0.11% | 7.76% | 7.36% | 4.87 |
| Reversal and cut, restore | 3.77% | 0.28% | 0.09% | 7.55% | 7.25% | 7.31 |

Variation is the mean relative change between consecutive stopped images. The columns at 32 and 96 use the last six images in each window. Error compares the average of those six with the endpoint reference. Times cover stopped frames 2–32 and exclude readbacks. The extra update work slightly worsened early variation on both routes. It sped up convergence by frame 32 at a cost of over 2 ms per stopped frame. By frame 96 the large variation gap had mostly closed even with continued scheduling. The earlier 32-frame result alone cannot establish a persistent noise floor.

### Scope

Native 1920 × 1080 on Apple Metal 3, Chrome 159.0.8154.113. Solver storage is 4,133,744 bytes (3.94 MiB), excluding the shared scene, acceleration structures, diagnostic readback and driver overhead. No external denoiser, upscaler or world field. Original seed 4, cut seed 7, 64 warm frames. Reference paths use 128 samples to depth 24 at moving frames 8, 16, 24 and 32 on the distributed 128 × 72 grid. Bistro uses the prior reference pack with mask validation. Motion averages normalized block errors. Reveal pools absolute linear RGB error over reference energy on previously occluded in-frustum samples.

CSV errors are fractions, times are GPU microseconds and counts cover four scored poses. `matchedFrames` appears on the eight-ray run in each verified pair. The extended holds record additional stationary metrics. These are limited single-device runs. Only data and findings are proposed for main.
