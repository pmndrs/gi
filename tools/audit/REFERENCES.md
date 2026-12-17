# Independent CPU lighting references

Run from the GI checkout. Both scripts work without a GPU. They evaluate linear incident irradiance before the receiving surface's albedo, exposure and tone mapping. Use them to check whether suppressing temporal noise also suppresses real illumination.

## Moving-room path trace

```sh
node tools/audit/check-swing-reference.mjs
node tools/audit/swing-reference.mjs
node tools/audit/swing-reference.mjs bench/results/incoming/gi-final/*swing*.json
```

The optional final command requires your own 1080p [room replays](README.md). Pass any number of matching JSON paths. The [saved result](swing-reference.json) includes the waveform, left/center/right thirds of the sampled wall patch, and comparisons from the local audit.

The camera, room dimensions, color, lamp power and all 8,640 sampled pixel centers match the 1080p lab. Each of the 41 unique lamp positions and the stationary step uses 16 batches of one cosine-weighted path per pixel. At each of up to 20 wall vertices the solver integrates the sphere's projected solid angle analytically. Paths stop on hitting the emitter. Repeating draws across poses reduces noise in differences. Reported standard errors use the spread across batches, accounting for this reuse in each batch's harmonic. The mirrored return path gives zero lag by symmetry.

| Quantity | CPU estimate | Sampling standard error |
| --- | ---: | ---: |
| Step plateau | 1.58168 | 0.00080 |
| Swing mean | 1.58182 | 0.00072 |
| First harmonic amplitude | 0.89217 | 0.00029 |

The [earlier room reference](room-reference.mjs) sampled a continuous area and 16 wall terms. The lab samples alternating pixels, shifting the center slightly. The two estimates have different sampling conventions. Neither accounts for the tessellated sphere, reflected light off its dark surface, glossy BRDFs or raster quantization. Those differences are outside the sampling error.

Discard the first 80 frames and score the next 160 at matching times. Gain is measured amplitude divided by reference amplitude. Relative RMSE is the root mean squared error of the full waveform divided by reference mean. Lag is included in the error.

| Recorded 1080p run | Gain | Lag in frames | Relative RMSE |
| --- | ---: | ---: | ---: |
| Original cache | 72.6% | 16.54 | 44.3% |
| Real-time cache | 83.6% | 9.64 | 29.2% |
| Real-time Split RC | 90.6% | 3.10 | 12.9% |
| Cache, geometry radius 1.5 | 82.5% | 9.68 | 29.1% |
| Cache, geometry radius 1 | 73.1% | 10.58 | 30.5% |

## Sponza throw visibility

Prepare [the lab assets](README.md) first. Supply the [saved positions and camera](throw-fixture.json) or a lit 120-frame replay with seven sphere transforms. The optional second argument sets the number of visibility rays per sample.

```sh
node tools/audit/throw-reference.mjs tools/audit/throw-fixture.json 64
```

The [saved 64-ray result](throw-reference.json) measures only the direct contribution from the seventh sphere. The CPU traces through 1,218,640 triangles with three-mesh-bvh, rejects camera rays blocked by a ball at any time and integrates cosine-weighted visibility over the emitter's apparent solid angle. Each patch retained 96 stationary receivers. The other six spheres cast shadows. Frame zero is the first frame after the throw.

| Patch | At throw | Frame 26 | Frame 54 | Frame 119 |
| --- | ---: | ---: | ---: | ---: |
| Left curtain | 0.02805 | 0.01453 | 0.01474 | 0.01071 |
| Right curtain | 0.01025 | 0.00858 | 0.00834 | 0.00659 |
| Far wall | 0.00157 | 0.00156 | 0.00150 | 0.00125 |
| Floor | 0.04031 | 0.04158 | 0.04711 | 0.04903 |

Both curtains should brighten at spawn. The larger left-side contribution then falls substantially. Over frames 26–54 a sudden widespread pulse would warrant inspecting temporal history. The 16- and 64-ray estimates of each curtain's patch mean differed by at most 0.000071 at any frame. This checks angular sampling only.

The Sponza solver uses geometric normals facing the camera, ideal spherical emitters and two-sided opaque blockers. It omits translucent decals, normal maps, sky, sun, reflections, other emission and interreflection. It uses a sparse fixed grid rather than the lab's dense grid. Compare the shape and scale of the incremental contribution with matched lit and dark captures. Avoid comparing these absolute values directly to total GI or displayed colors. The returned reversal values are in linear units and only cover frames after the throw.
