# Physical occlusion by the dark seventh sphere

Run the CPU control from the GI root after the [Sponza setup](COOLED.md), with FFmpeg on PATH. It decodes local geometry and textures without opening Chrome.

```sh
node tools/audit/throw-bounces.mjs tools/audit/throw-fixture.json 32 --park --decals --background > background.json
```

The six starter balls emit at 0.1 intensity in their original colors. The seventh ball emits zero. Compare its hidden position at y = −30 with the first parked pose. Each light is sampled directly at the surface and after one and two diffuse reflections. The same paths and connections are used in both states. Other spheres block those segments. All spheres absorb incoming light in this model. Their material reflections, later bounces and sky lighting are excluded. With no other light sources, changing all six intensities by a common factor scales all results equally.

The original GPU park test explicitly samples only ball seven. The six starter lights reach the GPU's “Raw indirect” output through ray hits, so compare that output with the sum of the CPU direct and reflected terms. An unlit seventh sphere can still cast a real shadow. After it moves back below the floor, both states have the same physical target as before the event.

## Results

The 32-path run sampled every point of the 48 × 32 grid in each fixed patch. Each direct estimate used 64 solid-angle samples per light. For this fixture all 1,536 points per patch were static and visible in the parked pose. The standard GPU temporal monitor uses a three-pixel stride. Its patch means need not coincide with the CPU grid.

| Receiver | Hidden total | Parked total | Physical change | Direct with actual cosine, hidden | Direct with cell cosine, hidden |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left curtain | 0.001436 | 0.001188 | −17.30% | 0.001202 | 0.001202 |
| Right curtain | 0.001179 | 0.001174 | −0.41% | 0.000981 | 0.000981 |
| Floor | 0.002677 | 0.002666 | −0.40% | 0.002492 | 0.002728 |

These are linear luminance estimates of incident irradiance. The eight interleaved batches estimate the standard error of the **change in reflected light** (`indirectDeltaSE`). At 32 paths it was about 0.00000087 left, 0.00000010 right and 0.00000018 floor. This excludes receiver sampling, direct quadrature error and material differences. The CPU sees analytic radius-0.48 m spheres, geometric normals, 128² texture estimates and expected decal transmission. The GPU uses tessellated spheres and stochastic decal tests.

## Grazing-angle check

`binnedDirect` uses the same visible connections as `direct`, replacing each cosine by the corresponding aligned probe cell's mean cosine. This reproduces the 8 × 8 hemisphere mapping and the 4 × 4 quadrature used by the realtime linear SH projection, assuming aligned normals, static probes and perfect directional sampling. The reference `total` always uses the actual cosine.

On the M5 Pro, the pre-arrival raw floor mean for the 0.1 control at 1.5× was about 0.00505. Quantizing the first-segment cosine adds about 0.000235 to the 0.002677 CPU target, accounting for only about a tenth of that discrepancy in this simplified model. Reprojection, ray guiding, probe filtering and spatial interpolation remain unmodeled. Sampling [all seven sources explicitly](LIFETIMES.md) brought the floor to about 0.00272 including direct light. That closes most of the discrepancy for this view. The hit-only background path remains unexplained. The nearly unchanged physical floor target makes this a useful test for spurious darkening.
