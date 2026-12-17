# Sponza throw with two diffuse reflections

This CPU test asks how much extra irradiance the seventh glowing sphere should contribute at each pose. Compare it to lit minus dark in **linear irradiance**, before surface albedo and display processing. The camera, all seven moving bodies and visibility are held equal across the two conditions. For a linear diffuse model the other light sources cancel exactly, so tracing only the seventh sphere's energy gives the difference without subtracting two noisy images.

## Replay

Prepare the [lab assets](README.md) and put FFmpeg with AVIF decoding on PATH. The fast checks also work with the [saved output](throw-bounces.json) alone plus the [direct reference](throw-reference.json). Run from the GI root.

```sh
node tools/audit/check-throw-bounces.mjs
node tools/audit/throw-bounces.mjs > /tmp/my-trace.json
node tools/audit/check-throw-bounces.mjs /tmp/my-trace.json
```

The [tracer](throw-bounces.mjs) defaults to the [recorded trajectory](throw-fixture.json), 120 poses and 64 cosine paths per stationary point. Pass a fixture path and a positive multiple of eight to change the path count. The checks compare against the saved trajectory and asset revision. A full run took about 30 seconds on the M5 Pro CPU.

## Reference values

Each patch contains 96 world-surface points. Columns give window means. SE estimates the sampling error in the sum of reflected terms from eight groups of paths, retaining the same paths across poses. The first column of light is the sphere's visibility-weighted contribution at the receiver. The reflected terms have one or two intervening diffuse surfaces.

| Patch | Frames | Direct | One reflection | Two reflections | Total | Reflected SE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Left | 0–4 | .027461 | .001606 | .000112 | .029179 | .000037 |
| Left | 5–10 | .025116 | .001548 | .000111 | .026774 | .000038 |
| Left | 11–20 | .020439 | .001438 | .000105 | .021982 | .000034 |
| Left | 26–54 | .014607 | .001293 | .000099 | .015999 | .000031 |
| Right | 0–4 | .010283 | .000957 | .000079 | .011319 | .000017 |
| Right | 5–10 | .010274 | .000951 | .000078 | .011304 | .000015 |
| Right | 11–20 | .009842 | .000937 | .000077 | .010855 | .000012 |
| Right | 26–54 | .008523 | .000862 | .000071 | .009455 | .000017 |

For the [earlier directional run](RECEIVERS.md), the left-side filtered difference of .00212 in frames 0–4 corresponds to about 7% of the new .029179 estimate. In frames 5–10 the raw difference of .02437 is about 91% of .026774, and the filtered difference of .01302 about 49%. These are approximate patch comparisons. Retain per-pixel alignment for diagnosis.

## Which pixels are blocked?

Each patch contains a point list with zero-based top-left pixel coordinates, a CPU surface ID, and measurements averaged over frames 0–4. Resolve the ID through that patch's surface table for asset, mesh and material. IDs depend on CPU mesh traversal order. Use coordinates to look up the corresponding GPU sample. Reject pixels with mismatched geometry. Only 83 of 96 left patch samples and 61 of 96 right samples land on fabric.

- A **blocked** point would receive positive direct energy in open space but all sampled paths to the sphere were blocked. We found eight in the left patch, two on the right and two on the far wall.
- A **back** point has negligible incoming energy even without occluders. **Partial** points lose some energy. **Visible** points retain at least 99.99% of their unobstructed contribution.
- Pixels (422, 269) and (441, 269) hit the same mesh and material. The first receives .01237 directly. The second receives zero directly even though removing blockers would yield .03799. Reflected energy can reach blocked surfaces, so a nonzero value alone cannot prove leakage.

The tracer tests a synthetic panel before and beyond the emitter and a sphere blocking a ray. The [checker](check-throw-bounces.mjs) verifies surface membership, visibility bounds, the reflected sum and all 480 patch means against the earlier direct calculation. The direct values agreed to eight decimal places. Four measured windows include occlusion by other spheres.

## Scope

Paths use a cosine hemisphere at each bounce. The Lambertian cosine and sampling density cancel, leaving diffuse RGB reflectance as throughput. At each vertex sample the solid angle of the spherical emitter and trace visibility. Each static path segment is retested for interception by the moving spheres. Stopping on sphere hits avoids double counting explicit source connections. Direct integrals use a 64-direction spiral. The extra reflected terms use one random emitter sample at each vertex per path.

The solver uses two-sided geometric normals, opaque blockers, 128 × 128 nearest-sampled base color and metallic textures, ideal spheres, and no normal maps, translucent decals, glossy reflections or light reflected from the balls. Base color is decoded from sRGB. FFmpeg scaling and color conversion can vary by build. Sampling uncertainty excludes these modeling choices, the sparse receiver grid, direct quadrature and omitted higher bounces. Individual point estimates are noisier than patch averages. Use this model to test response and distinguish illuminated from occluded regions. It does not establish full-image convergence.
