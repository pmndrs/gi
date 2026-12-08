## Split Radiance Cascades

- **Weighting each first-cascade direction by its cosine averaged over its patch does not make Split RC read rooms closer to the exact light, in either direction frame.** The review's sums are right. With centre-cosine weights (the paper's and Chandra's), Σ cos(centre) × patch / π is 1.065 for a ±x or ±y normal and 1.000 for ±z in the world frame. With the layout turned (`'diagonal'`) it is 0.968 to 0.981 at the six axes. Averaged over each patch, the weights add up to exactly 1 everywhere. But the CPU models also hold light that varies inside a patch, and that error is larger. It can push either way, and it remains whichever weight is used. A direction holds its patch's mean light, and the read counts that light at one cosine for the whole patch. Integrated weights read 0.92 to 0.96 of the exact light in the two-room model, even when worked out at the normal itself. In the Cornell model they read 3 to 6% bright. They read head-on narrow light 0.82 (world) and 0.88 (diagonal). The diagonal frame's centre weights read a few percent high, which partly cancels the light near the normal that every arm reads low.
  - CPU numbers, solver over exact, `gather-response`, `gather-rooms` and `gather-cornell` tests in `packages/radiance-cascades/src/`. Each row reads today / diagonal with centre weights → world / diagonal with integrated weights:
    - 12° cone light head-on at the axis normals, through the map: 0.815 / 0.941 → 0.820 / 0.881.
    - Same light at 45° walls: 0.927 / 0.911 → 0.856 / 0.885.
    - Cornell panel's direct light on floor / red wall / back wall, diagonal frame: 0.974 / 0.970 / 0.957 → 0.916 / 0.927 / 0.921.
    - two-room, every bounce, room A / room B: today 0.970 / 0.911, diagonal 1.001 / 1.009 → world 0.965 / 0.915, diagonal 0.962 / 0.924.
    - Cornell `inside-from-red-wall` view, point light: 0.989 / 1.036 → 1.031 / 1.035.
    - Same view, panel: 0.988 / 1.077 → 1.045 / 1.058.
  - The Cornell model matches the GPU's pattern: today -0.1 / -0.3% and diagonal +4.9 / +8.1% against the path tracer.
  - It also shows where the overshoot comes from. Both blocks are turned about 17°, and their faces read 2 to 11% high in every arm. Today's near-exact view is the blocks reading 2 to 5% high while the axis walls read 4 to 12% low.
  - Source: Part 1 of the review follow-up on `split-rc-bounce-resolution`. CPU only, no GPU arm was built. The helpers are in `packages/radiance-cascades/src/testing/lobe-weights.ts`.
- **What the paper and Chandra weight a direction by.**
  - The paper (arXiv 2607.20384v2, read from the PDF): Eq. 2 is 2π / |Ω_I ∩ Ω(x)| × Σ ρ · Interp(I)(x, ω_p) · (ω_p · n). That is a point cosine per direction, divided by the count of directions on the normal's side. Section 6 says only that the irradiance maps "evaluate the rendering equation for each direction".
  - Chandra (`entropylost/chandra` at `9af00e8`, `src/algorithm/splat.rs`, read 2026-12-08 through a summarising fetch, so the line numbers are approximate):
    - The default irradiance maps (`calculate_irradiance`, 32 directions) weight by `max(out_dir · dir, 0)` at the direction's centre and divide by the summed weight when read (`get_radiance`).
    - Chandra also has `get_lambertian_weight`, which averages `max(subdir · normal, 0)` over a 4 × 4 grid inside a direction's cell. Only its 8-direction shading (`shade_optimized_8`) and the per-pixel splat path (`splat_radiance_raw`, draw mode 0) call it, not the default irradiance maps.
  - Source: the same work.
