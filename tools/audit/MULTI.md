# Moving emitters in the radiance cache

December 17, 2026 · M5 Pro · Chrome WebGPU on Metal · 1920 × 1080

[Live Sponza](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=80000&multi&shapes&indirectMotion&capacity=12&shadows=115200&orbitLights&fraction=0.125) · [Bouncing balls](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=80000&multi&shapes&indirectMotion&capacity=12&shadows=115200&fraction=0.125) · [Throw inspector](http://127.0.0.1:5197/audit/lab.html?directional&adaptive&guide&diagnostics&rays=80000&multi&indirectMotion) · [Measurements](multi-timing-m5.csv) · [Reference scores](multi-score-m5.json)

The live scene has six spheres, a rotating torus and an icosahedron. Right-click to throw another ball or use **Throw ball**. The first four additions fit within the 12 reserved slots. Subsequent balls stay on the usual hit path. Turn off **Sample emitters** and press **Load** for the guided cache control. Continuous motion uses scripted trajectories for the eight starting sources, independent of physics. Turn it off for the ordinary starter ball simulation.

## Measurements

Use **80k probe rays, two SHaRC update bounces and an update fraction of 1/8** as the starting point on this machine. It leaves the direct pass intact. Keep the feature opt-in until frame pacing and near-light artifacts improve.

### Sponza timing

The rail moves the camera and all eight emitters at a fixed 1/60 simulation step. Each run uses a fresh browser profile and 60 warmup frames. These are separate runs with substantial timing variation. The shadow cap of 115,200 across 12 slots allows up to 73,728 visibility rays with eight active sources at 1080p. The effective probe cap is 76,544. GI time is the mean of timed passes. The frame interval includes the rest of the application and presentation.

| Mode | Frames | FPS | Frame p95 (ms) | Frames over 20 ms | GI (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guided hits, 80k, 1/4 | 900 | 60.01 | 18.0 | 0 | 9.03 |
| Explicit, 80k, 1/4 | 900 | 56.43 | 21.4 | 101 | 10.88 |
| Repeat | 900 | 60.00 | 17.3 | 3 | 9.80 |
| Explicit, 80k, 1/8 | 900 | 59.74 | 18.0 | 6 | 9.77 |
| Repeat | 900 | 60.00 | 17.3 | 0 | 7.78 |
| Confirmation | 1,800 | 60.00 | 18.1 | 1 | 7.13 |

The confirmation ran for 30 seconds. The direct visibility and resolve passes took 0.635 and 0.416 ms respectively. Timed GI p95 was 7.77 ms. Only one frame exceeded 20 ms, but p95 still exceeded the 16.67 ms presentation interval.

At 95k with 1/4 updates the same 300-frame run went from 60.00 to 50.13 fps on repeat. One update bounce or a coarser shadow grid also missed 60 in some runs. The CSV preserves both slow and fast runs. Timing alone cannot isolate the cause of the variation. For a release decision, repeat with controlled device load, check the smaller update budget against a multi-bounce reference and test lower-end WebGPU devices.

### Stability and response

For a fixed camera at 80k with 1/8 updates, the lab sampled linear irradiance on an eight-pixel grid over 60 moving frames after the stationary measurement. It counted the smaller side of each one-frame reversal, averaged over 64 × 64 pixel tiles and normalized by whole-image mean irradiance. The receiver metric excludes every tile sampled inside a projected bounding sphere at any time in the window. Both runs retained 92.55% of tiles.

| Reversal | Guided hits | Explicit + separate motion |
| --- | ---: | ---: |
| All tiles, p99 | 5.49% | 1.99% |
| All tiles, maximum | 17.63% | **98.02%** |
| Receivers, p99 | 3.29% | 0.29% |
| Receivers, maximum | 13.24% | 5.47% |

At 95k with 1/4 updates the receiver p99 also dropped from 3.21% to 0.29%. The worst all-tile spike lies within the projected light paths. The mask also excludes nearby surfaces, so it cannot establish whether the spike is correct motion, a silhouette issue or a bad lighting sample. This measurement includes real illumination changes. It cannot certify flicker-free playback.

In the separate lit-minus-dark seventh-ball test at 110k, the filtered left and right curtain patches reached **88.4% and 81.6%** of the two-bounce CPU estimate over frames 0–4, then 93.4% and 82.5% over frames 95–119. All 10 blocked and 23 back-facing points measured zero isolated direct light in the first window. Indirect residuals remain. This replay isolates a single source with a 6-pixel visibility grid. The mixed scene has a 15-pixel grid.

The three-light room tests an unoccluded wall. The CPU integrates a sphere, two-triangle panel and six-triangle shade at 8,640 receiver samples per frame. Against two complete motion cycles after warmup, relative RMSE of the **patch mean** was 0.064% combined, 0.036% sphere, 0.081% panel and 0.084% shade. The initial one-random-face prototype had 5.05% combined error. The controlled fixture does not validate concave geometry or penumbrae.

## What the cache does

- Sample the **first** segment from each visible receiver to each selected source separately. Exclude only that instance's first-hit emission from the probes. Keep reflected light and secondary hits. Add the result once after GI-1 so a newly visible light does not wait for indirect history to converge.
- For spheres, sample a direction over the solid angle and trace up to the near intersection. Use the analytic cosine integral above the horizon and a smooth approximation for a clipped cone. For open or closed meshes, weight outward faces by projected solid angle, integrating large nearby triangles and approximating smaller ones at their centroids. Select a shadow target by weighted reservoir sampling and sample a point on its triangle. This is approximate at partial occlusion, grazing angles, self-occlusion and near contact.
- Build a world-area distribution per instance. Above 128 faces, choose a deterministic representative per equal-area stratum, weighted by represented area. The two Sponza meshes have 532 triangles and upload 148 candidates. CPU packing still visits all supplied vertices and faces each frame. Deformation or changing face areas can switch representatives.
- Allocate a fixed visibility grid from capacity and the shadow budget. Keep visibility history per light and tile. Reconstruct geometric receiver normals from depth and resolve four nearby depth-weighted samples at full resolution. Grid pitch stays fixed when adding lights up to capacity. The bound counts shadow rays, excluding probe and bounce rays. The full-screen resolve still loops over all active lights.
- With `separateEmitterMotion`, keep screen history on geometry moves by sampled lights. Apply local old/new bounds to indirect SHaRC updates, merging overlapping bounds of the same instance. Creation still changes geometry history. Unclassified and material changes follow the normal path. SHaRC accepts 16 change boxes including existing edits. Excess soft updates can be dropped. The visibility pass still tests the grid each frame.

## Use the experimental API

Set `emitterLighting` on the SHaRC technique before prepare. Supply one complete opaque instance per light with stable order, world-space coordinates and linear radiance. The [Three adapter example](../../examples/audit/emitters.ts) reads the synchronized instance slots and transforms vertex positions. See the [API](../../docs/api/radiance-cache.md).

```ts
const cache = new RadianceCacheTechnique({
    ...RADIANCE_CACHE_REALTIME,
    maxProbeRays: 80000,
    sharc: { ...RADIANCE_CACHE_REALTIME.sharc, updateFraction: 0.125 },
    geometryReceiverRadius: 1,
    separateEmitterMotion: true,
    emitterLighting: {
        capacity: 12,
        maxShadowRays: 115200,
        sources: () => [
            { instance: ballSlot, center: ballCenter, radius, radiance: [2, 0.25, 0.1] },
            { instance: shadeSlot, positions: worldXYZ, indices, radiance: [1, 2, 4] },
        ],
    },
});
```

Use winding that faces the emitting side. Leave textured emission, mixed-material instances, alpha cutouts and two-sided emitters on their ordinary path. The example reader targets the lab's rigid meshes. It does not skin vertices, handle mirrored winding or automatically discover arbitrary scene lights. Avoid replacing the source identity in a slot without resetting history. A light leaving the explicit list resumes conventional sampling, so changing membership can change noise.

## Reproduce

Follow [asset setup](README.md) and use sibling Denoiser commit `d47cc9e` with adaptive history. The GI-1 shader skips a spatial neighborhood read for mature history and keeps the denoiser probe size at 8. The server uses that local source only when the environment variable is set.

```sh
GI_DENOISER_SOURCE=../Denoiser pnpm examples --host 127.0.0.1 --port 5197 --strictPort
```

Close other GPU-heavy tabs, then from the GI root in a second terminal run

```sh
node tools/audit/check-multi-reference.mjs
AUDIT_ORIGIN=http://127.0.0.1:5197 node tools/audit/multi.mjs
```

The last two fixed-camera 80k quality runs in the archived CSV overlapped with CPU unit tests. Use them for quality only. The runner stores fresh profiles, PNGs, JSON captures, a CSV and scores under the printed directory. Use `AUDIT_OUTPUT=path/to/results node tools/audit/multi.mjs --score` to regenerate. It checks dimensions, frame counts, the active light count, triangle budget, overflow and GPU pass presence. Performance varies with system load. Compare repeated rail passes without readback. The inspector samples all balls by default when **Sample all balls directly** is checked. The scored throw uses only the seventh ball to preserve comparability with the [single-light experiment](SPHERES.md).

## Next experiments

1. Capture the worst tile in direct, indirect and displayed light. Compare against per-pixel emitter IDs, including the previous and next frames. Check silhouette crossings, self-light and partial visibility before changing history weights.
2. Build receiver tile light lists and reuse visibility on unchanged tiles. Include moving occluders and invalidate both ends of each move. Track skipped pairs, false negatives and direct error against the all-light pass.
3. Test 8, 12, 16 and 32 simultaneous lights with overlapping penumbrae and occluded mesh motion. Match wall response and the lit-minus-dark curtain score before promoting a default. Repeat rail timing on a second GPU.
