# 2026-12-11 · SRC.5 · Sponza speed, clean runs: the gap to the port is the ray tracing

Follows `2026-12-11-src-5-sponza-speed-like-for-like.md`, whose numbers came from one clean run and one spoiled one. These replace them.

**Did.** `rc-split-sponza-timing` gains arms and a switch to pick them (`VITE_RC_SPONZA_ARMS`, names separated by `|`): the port kernel by kernel, the rebuilt solver with separate trace, light and deposit passes, both solvers without point lights, the rebuilt solver on tinybvh's trees and with the fixed meshes in one tree. No library change.

**Measured.** Apple M5 Pro, metal-3, headless Chrome through the bench lock, two runs of two rounds each on a quiet GPU (92.9 s and 92.7 s; the rounds and the runs agree within 0.06 ms back to back). Example 11's Sponza, the demo's settings, 960 × 540 rendered. Medians, GPU ms, frames drawn back to back:

| | Rebuilt | Port | Rebuilt over port |
|---|---|---|---|
| Whole frame, still view | 6.18 to 6.26 | 5.08 to 5.09 | 1.22 |
| Whole frame, scripted walk | 5.50 to 5.54 | 4.63 to 4.67 | 1.19 |
| Solver alone, still view | 4.84 to 4.86 | 3.71 to 3.72 | 1.31 |
| Solver alone, scripted walk | 4.25 to 4.29 | 3.42 to 3.44 | 1.24 |

At the display's rate the same frames read 5 to 9 ms on both arms and move by 2 ms from round to round (the GPU's clock, NOTES 2026-12-02), so the panel in a browser cannot settle this; back to back is the comparison.

Where the time goes, still view, GPU ms:

| Work | Rebuilt (separate passes) | Port (kernel by kernel) |
|---|---|---|
| Tracing the first-bounce rays | 1.57 | 1.20 (`Trace`, which also makes the rays and lights the hits) |
| Tracing the second-bounce rays | 1.62 | 1.22 (`TraceSecondary`) |
| Bounce light at the hits | 0.15 | in the trace kernels |
| Adding rays to the probes | 0.36 | 0.69 (four `Accumulate`) |
| History | 0.28 | in `Accumulate` |
| Merge | 0.27 | 0.32 (four `Merge`) |
| Probes and making rays | 0.39 | 0.11 (`Gather`, `GatherSecondary`) and in the trace kernels |
| Per-pixel light | 0.29 (`shading`) | 0.12 (`Irradiance`) plus a part in the picture's own draw, untimed |

- **The gap is the tracing.** Ours takes 3.19 ms for the two bounces' rays where the port's trace kernels take 2.42 ms and do more in them. That is 0.77 ms of the 1.1 ms between the solvers. Everything else adds up to about the same on both.
- The fused kernel (what runs by default) takes 3.62 ms for trace, bounce light and deposit together, against 3.70 ms as separate passes: fusing gains 0.08 ms.
- Not the cause, each measured: the fixed meshes in one tree (6.18 to 6.22 against 6.21 to 6.24 still; 5.42 against 5.52 on the walk; the scene is three meshes); point lights (the scene has none: both arms read the same without them); the tree builder (tinybvh's trees are 2% slower still and 5% slower on the walk than the GPU's H-PLOC, the default).

**Verified.** Typecheck. The two GPU runs above passed. A third short run of the rebuilt arm alone (19.2 s) read the same (6.21 and 5.50 to 5.61).

**Not verified.** Why our walk of the trees is slower: nothing inside the trace kernels was timed. Windows. The changed panel in a browser.

**Next.** Inside the trace: time ours and the port's nearest-hit walk on the same rays on this Sponza (`rc-trace-compare` does it on the gallery), then the candidates one at a time: the see-through test on alpha-cut triangles (the port has none), the texture read at the hit, the sun's shadow ray, the watertight triangle test, the top level of three instances.
