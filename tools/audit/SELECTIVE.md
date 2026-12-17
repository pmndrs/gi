# Selective visibility and moving light stability

December 17, 2026 · Apple M5 Pro · Chrome WebGPU on Metal · 1920 × 1080

[8 mixed lights](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=80000&multi&shapes&indirectMotion&capacity=12&shadows=115200&orbitLights&fraction=0.125&surface&lists&period=1) · [16 lights](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=80000&multi&indirectMotion&lights=16&shadows=115200&fraction=0.125&surface&lists&period=1) · [32 lights](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=80000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.125&surface&lists&period=1) · [Only two moving](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=80000&multi&indirectMotion&lights=32&movers=2&shadows=115200&fraction=0.125&surface&lists&period=1)

[Raw timing summary](selective-timing-m5.csv) · [Matched scores](selective-score-m5.json) · [Prior experiment](MULTI.md)

## Recommendation

Start with `surfaceWeights: true, tileLists: true, visibilityPeriod: 1` on the experimental emitter path, with `separateEmitterMotion: true` and a positive receiver radius. Keep 80k probe rays, two SHaRC update bounces, 1/8 update fraction and a shared 115,200 shadow-ray limit on this hardware. All new features default off. Choose the live 8-light scene for throwing extra balls. The 16/32 workloads have fixed trajectories. The latter doubles the emitted power, keeping the first 16 unchanged.

## Frame pacing

Use the rail for timing. All lights and the camera move. Fresh Chrome profiles, 60 warmup frames, then a fixed-step simulation. Timing excludes readbacks. GPU timestamps cover the GI passes. The frame interval also includes rendering, submission and presentation.

| Lights | Frames | FPS | Frame p95 (ms) | Over 20 ms | Mean GI (ms) | Trace / resolve emitters (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1,800 | 60.00 | 17.4 | 1 | 7.24 | 0.66 / 0.61 |
| 16 | 900 | 60.00 | 17.5 | 0 | 7.91 | 0.90 / 1.30 |
| 32 | 900 | 60.00 | 17.2 | 0 | 9.21 | 1.06 / 2.28 |
| 32 repeat | 900 | 60.00 | 17.0 | 0 | 9.41 | 1.05 / 2.22 |

The 32-light resolve is the most expensive part of the explicit pass. The shadow budget bounds the number of rays. Full-resolution lighting still grows with supported source count. A moving camera generally invalidates same-pixel receiver reuse. The 32-light test includes 16 spheres and 16 rotating meshes with 2,304 source triangles. The 90-frame textured test leaves one striped torus on the ordinary hit path.

## Selective updates

The CPU checks instance identity, exact packed geometry, pose and continuity. For each stationary light the GPU validates the receiver position and normal. It rejects a cached shadow sample if any changed blocker can intersect the segment widened by the light's bounds. Touching a stochastic material during traversal marks the ray for refresh on the next frame, even if the light and geometry are stationary. The first prototype missed this and froze random alpha decisions in the fabric. Backends without the feedback capability fall back to tracing.

The optional tile pass builds a 32-bit light mask from positive visibility taps. The centered grid uses four taps. The interleaved grid takes a conservative nine-tap union. The full-resolution resolve visits surviving lights, in lane order. Zero-support lights contribute nothing. The grid dispatch still runs to validate history. This saves visibility rays and resolve work, without eliminating the entire dispatch.

In the fixed-camera 32-light stress test with two moving sources, the final frame of the 300-frame run required **24,826 fresh shadow traces instead of 75,594**. Of 115,200 pairs, 39,606 were inactive. Of the remaining pairs, 67.2% reused visibility. About 74% of the lights survived the average grid mask. Mean trace time fell from 1.04 to 0.59 ms. Resolve fell from 3.21 to 2.23 ms. Mean timed GI was 9.66 ms for full retrace without lists and 8.37 ms with reuse and lists. This is one paired run. The counters describe the last dispatch, not a time average.

Both 60-frame hash comparisons matched on every pixel. The controls used the same sampling and reconstruction with the list disabled and fresh rays forced. With one of six spheres moving, the sample reused 16,213 of 38,497 active paths (42.1%). With two of 32 sources moving it reused 48,843 of 75,689 (64.5%). The latter counts differ from the 300-frame profile because the trajectory ends at a different pose. With all six spheres stationary, 29,892 of 38,672 paths reused visibility. The remaining 8,780 had stochastic tests. In the continuously moving eight-light run, period 1 correctly reused zero paths. Period 4 skipped 7,285 of 50,463 (14.4%) at the sampled pose. The approximate mode has no pixel equivalence guarantee.

With periods 2–4 the renderer can additionally hold visibility on distant moving spheres. It refreshes near grazing, after a fraction of a radius of displacement, on a blocker change or at the staggered deadline. Color, distance and cosine still update every frame. This mode is approximate. It cannot predict every shadow edge swept across static geometry. Adaptive visibility and reuse are mutually exclusive.

Changes to the indirect cache are separate. SHaRC reserves 16 boxes for edits and motion. When the remaining space is insufficient, spatial median splits merge the explicit lights' soft receiver bounds. This covers all lights when at least one slot remains. Existing edits and ordinary motion keep priority. No soft update fits if they use all slots.

## Brightness spikes

A single visibility grid placed every light's sample at the same pixel. One passing object could take away all four compatible taps on a nearby curtain. Interleaving stable sample locations by light reduces shared misses. Depth and geometric normal weights limit interpolation across folds. Weakly supported samples have bounded gain. Near mesh lights, the temporal filter tracks the integrated signal while the local surface remains compatible. Farther away the projected solid angle responds immediately.

Compare the original sampling with all three options enabled at period 1. These are fixed-camera, 60-frame measurements. A reversal counts the smaller magnitude of two consecutive changes with opposite signs. Each number below is the worst tile reversal as a percentage of the corresponding frame series mean.

| Metric | 8 original | 8 selective | 32 original | 32 selective |
| --- | ---: | ---: | ---: | ---: |
| Linear irradiance, all tiles | 98.16% | 36.46% | 117.69% | 45.36% |
| Linear irradiance, receiver tiles | 5.46% | 2.81% | 2.04% | 2.60% |
| Display luma, receiver tiles | 1.21% | 0.83% | 0.69% | 1.01% |
| Display luma, all tiles | 7.05% | 7.08% | 5.99% | 5.35% |

The CPU raycaster explains three very different signals.

- At (704, 608) on frames 307–309 the same torus triangle remains visible. Irradiance changed from 1.47 → 0.16 → 1.44 to 1.53 → 1.38 → 1.32. Its own emission hid the original flash on the display.
- At (696, 640) the display still jumps from bright to dark to bright. The torus actually reveals the floor for one frame. This is real motion through its opening.
- At (824, 624) on frames 325–327 with 32 lights the camera stays on curtain face 9822. Display luma changed from 69.0 → 7.3 → 63.2 to 57.8 → 57.8 → 57.8. A neighboring light crossed the tile, so the whole-tile exclusion had hidden the error.

The 32-light receiver-only maximum got worse even as the original flash disappeared. Its new display maximum is at (424, 464) on frame 350. Mean linear irradiance decreased about 1% with eight lights and 3.5% with 32. Some of the stabilization comes at the cost of weaker lighting where support is poor. This is an experimental choice. Next compare actual surface identity and projected visibility across frames, then test wider fallback samples only where support is missing.

The three-source wall reference measured 0.064% relative RMSE of the direct patch mean over two complete cycles. It covers a sphere, a panel and a faceted shade. It cannot validate all occlusion or near-field light transport. The 32-light courtyard has no path-traced absolute reference.

## Reproduce

Follow [asset setup](README.md) and use sibling Denoiser revision `d47cc9e`. From the GI checkout start the lab.

```sh
GI_DENOISER_SOURCE=../Denoiser pnpm examples --host 127.0.0.1 --port 5197 --strictPort
```

Close other GPU-heavy previews before timing. In a second terminal run

```sh
node tools/audit/check-stress-lights.mjs
AUDIT_ORIGIN=http://127.0.0.1:5197 node tools/audit/selective.mjs
```

The runner checks frame counts, active lights, ray budgets and SHA-256 hashes of full-resolution RGBA16F direct frames. Use `AUDIT_OUTPUT=path/to/results node tools/audit/selective.mjs --score` to re-score. The output includes `summary.csv`, `checks/selective.json` and `checks/silhouettes.json`. The CPU verifier uses 64 subpixel rays per selected point for the emitters and a center ray for static geometry. It ignores blended decals. The 60-frame spike window reads both the linear signal and the displayed canvas every eighth pixel, then scores 64 × 64 pixel tiles. The projected-emitter exclusion is conservative, so inspect the unmasked signal too.
