# Windows replication of the emitter update gates

Reported by the Windows agent on December 17, 2026. This is the supplied summary, without independent inspection of the raw Windows captures. Both repositories used `codex/gi-windows-decay`. GI 3a109759, Denoiser d47cc9e0, Chrome 159, NVIDIA 592.00, RTX 3060 Laptop, 1920 × 1080, AC power and unchanged GPU settings. The results predate depth tiles, finer probe sums, grazing weights and displacement-limited GI-1 resets.

Two passes reversed the gate order. World means localized world updates only. Standard requires a fourfold energy change and eight votes. Lower requires a threefold change and six votes.

## Stability

| Display metric | World | Standard | Lower |
| --- | ---: | ---: | ---: |
| Left mean reversal | 0.0888% | 0.0873% | 0.0916% |
| Left worst ten | 0.1283% | 0.1263% | 0.1333% |
| Left peak | 0.4875% | 0.4927% | 0.4182% |
| Right mean reversal | 0.1019% | 0.0982% | 0.0953% |
| Right worst ten | 0.1364% | 0.1224% | 0.1227% |
| Right peak | 0.2960% | 0.2636% | 0.2310% |
| 32-light tile peak | 0.3479% | 0.3605% | 0.3667% |
| Pixel peak in levels | 16.97 | 16.83 | 17.11 |
| Pixel events above five | 18 | 16.5 | 16 |

The standard left peak regressed 17.2% in pass two. No averaged flicker regression exceeded 10%. Headless metrics cannot certify visual stability.

## Response

| Filtered half-decay in frames | World | Standard | Lower |
| --- | ---: | ---: | ---: |
| Mixed left | 60.5 | 18 | 16.5 |
| Mixed right | 71 | 21.5 | 17.5 |
| Mixed floor | 41 | 38 | 34 |
| Isolated left | 53 | 15 | 14 |
| Isolated right | 51 | 15 | 14 |
| Isolated floor | 27 | 14.5 | 14 |
| Divided room | 36 | 27 | 25 |

Intel UHD reproduced the room results. The lower gate reached raw mixed half-decay at 9, 9 and 19 frames for left, right and floor. Filtered residuals relative to CPU fell from 22.85%, 19.22% and 15.02% to 7.87%, 9.63% and 13.73%. Filtered half-rise exceeded 20 frames throughout. The raw and filtered crossings use their own plateaus. Their difference indicates where to investigate lag, without implying a fixed pipeline delay.

## Pacing

| Scene | Gate | FPS | Frame p95, ms | Intervals above 20 ms | Mean GI, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Throw | World | 54.3 | 21.6–23.3 | 24/120 | 10.01 |
| Throw | Standard | 57.1 | 20.5–22.3 | 21/120 | 9.53 |
| Throw | Lower | 54.9 | 22.6–24.1 | 30/120 | 9.78 |
| Rail | World | 51.1 | 22.2–22.9 | 41/120 | 12.44 |
| Rail | Standard | 48.8 | 23.0–26.2 | 60/120 | 13.09 |
| Rail | Lower | 47.5 | 22.4–28.1 | 74/120 | 13.75 |

The full batch was invalid for timing with 95.4% thermal throttling and 307 MHz median loaded clock. The 120-frame pilot also throttled. The table uses only the 12 valid cooled opening bursts. Each had 60 warmup and 60 measured frames. Cooldowns took 20–56 seconds to reach 62°C. Thermal throttling was zero, loaded median clocks ranged from 971 to 1395 MHz and power limiting remained frequent at 71–100%. No p95 met 16.67 ms. These samples support no sustained performance claim or reliable ranking of gate cost.

## Decision

Keep the lower gate experimental. Test the next revision with the same cooled protocol and matched source frames. Isolate depth tiles from the gate, compare the two 60-frame flicker windows, and check floor response and contact shadows separately. Do not extrapolate between Windows opening bursts and full Mac camera paths.
