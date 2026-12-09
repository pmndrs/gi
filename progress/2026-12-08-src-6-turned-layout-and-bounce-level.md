## 2026-12-08 · SRC.6 (dark views, #158) · the directions' layout turned and the bounce probes' level as settings, measured; review follow-up · implementer (Opus 5.5)

Did, on branch `split-rc-bounce-resolution` (from `split-rc-dark-rooms`, merged with `split-rc-139-cycles-reference` for the accuracy page's Cycles comparison; not pushed): two solver settings, defaults unchanged. `directionFrame: 'world' | 'diagonal'` (`directions.ts`; the turn in encode, decode and the rays' lines only, GPU `wgsl/math.ts` and every CPU twin, the frame a required argument). The pole is on world (1, 1, 1), turned 3.75° about it so no axis sits on a column edge of the first two cascades (a CPU search of poles and turns: poles near a cube diagonal read axis normals best, (1, 1, 1) the most evenly; its price, the diagonal itself on the pole and six face diagonals on the equator). `secondaryLevelsCoarser` (2) replaces `SECONDARY_LEVELS_COARSER`. Viewer links `splitframe=diagonal`, `splitbouncelevel=1`; page env `VITE_SPLIT_RC_DIRECTION_FRAME`, `VITE_SPLIT_RC_SECONDARY_LEVELS_COARSER`. `viewer-split-rc-accuracy` leaves out samples in a gap narrower than Split RC's ray lift (the panel's sliver; `_GAPS=keep` for the old way).
Review follow-up, same branch:
- **Part 1, the integrated cosine weight: studied on the CPU, not taken up.** The review's sums reproduce exactly. Centre-cosine weights add up to 1.065 of the lobe at ±x and ±y and 1.000 at ±z in the world frame, and 0.968 to 0.981 at the six axes turned; integrated weights add up to 1.000. But the integrated weights read no closer, in either frame, so no setting was built.
  - Light varies inside a patch, and that error is larger than the sums'. A direction holds its patch's mean light, and any weight counts it at one cosine for the whole patch.
  - The paper's Eq. 2 and Chandra's default irradiance maps use the centre cosine. Chandra averages the cosine over a 4 × 4 grid inside a direction only in its 8-direction and splat paths. Details are in the note `docs/notes/2026-12-08-split-rc-integrated-cosine-weight.md`.
  - A new CPU model of the Cornell box (`gather-cornell.test.ts`) reproduces the GPU's pattern on the inside-from-red-wall view. It also explains the diagonal frame's overshoot (table below).
- **Part 2:**
  - `rc-split-shade`'s turned split case now checks against the true answer. The floor's mean must be within 1.5% of [0.3, 0, 0.2]; the reason is the layout's own 0.97%, worked out on the CPU, plus noise. The worst pixel is reported, not checked.
  - `rc-split-technique`'s sky checks and its trees-building box give the floor the light the check expects, so rays that 0..1 normals send below its plane bring that light. The lean allowance is gone. This also explains and fixes the diagonal frame's 0.22% "first frame after the box's tree" failure: a black floor seen by those rays, not cut bins holding few rays as guessed before.
  - New test in `split.test.ts`: the diagonal frame's bins, checked on world directions only. It found `binOf()` giving bin -16 for (-1, -1, -1)/√3 on the CPU, where the GPU gives row 0. Fixed by clamping the row, as the GPU does.
  - The gap clearance's doubling per level is noted in `viewer-split-rc-accuracy/reference.ts` as a limit of the method.

Verified (Apple M5 Pro, metal-3, Chrome 158 headless, bench lock):
- Lint, typecheck, `pnpm test` (172 files, 2,439 tests).
- Default shader texts unchanged: the fingerprints held, then moved for one WGSL comment, in its own commit. The review follow-up changes no WGSL.
- After the review fixes, every `--filter rc-split` page passes with defaults and with `directionFrame: 'diagonal'`. With both settings on, every page passes except `rc-split-technique`'s glowing, reflecting box under B (1.949 to 1.971 × the glow against 2.002 exact; a finding, not changed).
- `rc-split-technique` with the diagonal frame: the two runs before the trees-building fix gave 1 pass and 1 fail at 0.22%. After it, 4 of 4 runs pass, with the first frame at 0.062% (the world frame's figure).

Numbers (rows `bounce-res/` in `bench/results/split-rc-bounce-source.csv`). Split RC against the path tracer | against Cycles:
| View | today | A | B | A+B | A+B, hit grid |
| --- | --- | --- | --- | --- | --- |
| Cornell point | -6.1 / -4.2 | -3.8 / -2.6 | -2.8 / -0.6 | +0.2 / +1.7 | +1.0 / +2.6 |
| Cornell panel | -12.0 / -9.0 | -7.5 / -5.2 | -6.7 / -3.1 | -0.5 / +1.9 | +1.6 / +4.6 |
| two-room lit / doorway / dark | -5.9 / -5.1 / -16.0 | -3.8 / -3.4 / -14.3 | -4.3 / -3.8 / -12.9 | -1.9 / -1.8 / -10.6 | -0.9 / -0.9 / -6.5 |
| Sponza colonnade / gallery | -4.8 / +2.4 (Cycles +0.7 / +8.8) | -5.1 / +1.4 | -9.5 / -3.0 (pool full) | -9.6 / -3.9 (full) | -5.5 / +1.3 |
| Bistro dining / street | +2.5 / -1.1 (Cycles +8.5 / +5.3) | +2.4 / +1.0 (+7.0 / +5.2) | +3.0 / -8.5 (full) | +2.3 / -6.6 (full) | +2.7 / +1.1 |
- With 65,536 probes, B and A+B match today on Sponza and Bistro within about a point.
- A pushes the two Cornell "inside-from-red-wall" views from about 0 to +4.9% and +8.1% (A+B: +6.0% and +9.0%; no Cycles there). The CPU Cornell model gives the same pattern:
  - Point light: today 0.989, A 1.036.
  - Panel: today 0.988, A 1.077.
  - The turned blocks' faces read 2 to 11% high in every arm. Today's near-exact view is those blocks high and the axis walls 4 to 12% low, cancelling.
- Runs repeat within 0.9 points.
- Cost of B:
  - It fills the 32,768 pool on Sponza (8,700 keys a frame unassigned) and Bistro (570). Bounce probes on two-room go from 1,700 to 6,500.
  - GPU time, medians of three rounds, B against today: history +0.09 to 0.15 ms, merge +0.14 to 0.18 ms (two-room 0.747 against 0.612, Sponza 0.848 against 0.667), shading +0.01 to 0.08 ms. Two-room, Sponza and Bistro; Bistro's whole frame is 3% slower.
- Cost of A: within noise (+0.02 ms on `hits/trace-deposit` in `rc-split-technique`).
- Memory is unchanged by either setting. A 65,536 pool is 437 MiB against 218.
- Flicker, A+B against today: two-room +10%, Sponza +14%, Bistro −10%.
- Lamp step, light still to go after 100 frames: today 12%, A 12%, B 17%, A+B 17%. 90% reached at frame 176, 183, 218, 227.
- The gap exclusion moved the panel view from -19.0% to -12.0%, and the path tracer against Cycles there from +4.8% to +0.3%. Every other view moved at most 0.3 points, except Bistro dining at 0.9 to 1.2 (its run-to-run spread is 0.6).
- Samples left out as in a gap (`in_gap_share` rows): Cornell panel `front` 0.1%; Sponza colonnade 0.62% and upper gallery 0.94%; Bistro dining 0.18% and bar 0.25%; street 0.67% and across-the-street 0.34%; none in Cornell point, the panel's other views or two-room.
- CPU, solver over exact, centre → integrated weights, world / diagonal:
  - two-room room B: 0.911 / 1.009 → 0.915 / 0.924.
  - Cornell view, point light: 0.989 / 1.036 → 1.031 / 1.035.
  - Cornell view, panel: 0.988 / 1.077 → 1.045 / 1.058.
  - 12° cone light head-on at the axis normals: 0.815 / 0.941 → 0.820 / 0.881.

Not verified:
- Windows, NVIDIA, Intel.
- Cycles on the six views without a reference.
- The integrated weight on the GPU: not built, so nothing was measured.
- B's losses, as hypotheses:
  - In the glowing box, a hit landing in a probe with no light yet reflects nothing, and finer probes are new more often.
  - Its slower lamp response fits more directions at or below `heldRays` (2), which never fade.
- Spacing 0.125's brighter Cornell views: not investigated.
- The black-sky check's 0..1-normal limit in `rc-split-technique` (below) is a scale, not a derived bound.

Next:
- The lead's choices:
  - A as the default. For it: every closed-room view is 1.5 to 4.5 points closer, Bistro dining is closer to Cycles, and it costs nothing. Against it: two-room flicker is up 10%, and the two Cornell views overshoot. The CPU model says that overshoot is the turned blocks, which A reads high as today does but no longer offsets with low walls.
  - B stays 2: with B the pool needs doubling, and the glowing box loses 2%.
  - Integrated weights: not worth a setting on this evidence.
- Every page limit and measurement method this branch changed or added, with what it measured on Apple M5 Pro:
  - `rc-split-shade` `SPLIT_TURNED_TOLERANCE`, new, diagonal frame only. Limit: the floor's mean within 1.5% of the true [0.3, 0, 0.2]. Measured: 0.95% (the layout's own error is 0.97% on the CPU). The worst pixel, 16.2%, is reported, not checked. The world frame keeps `FLAT_TOLERANCE` (0.2%).
  - `rc-split-merge` `LEAST_EXACT_SHARE` (98%) is counted over the directions the surface doesn't cut, in either frame (`cutBySurface()`). Measured 100% in both frames; counted over all directions, the diagonal frame gave 97.3%. Cut directions are still checked against their bounds.
  - `rc-split-technique` sky checks (open sky, ceiling the sky's colour) and trees-building check: the 0..1-normal lean allowance (0.55% on top of 0.2%) is removed, and the floor gets the light the check expects (`FLOOR_THE_SKYS_LIGHT`). Limit: `FLAT_TOLERANCE` 0.2% in every frame. Measured in the diagonal frame with 0..1 normals: 0.114% (open sky), 0.062% (sky-coloured ceiling), 0.062% (first frame in the box). Before, against grey and black floors: 0.37 to 0.48%, 0.27%, and up to 0.22%.
  - `rc-split-technique` black sky under a lamp: the limit for 0..1 normals in the diagonal frame is `UNORM_NORMAL_LEAN` × π × the floor's brightest light, 0.69. Measured 2.7e-5. The world frame keeps exactly 0. It is a scale, not a derived bound; this check's floor is its subject, so it can't be given other light.
  - `rc-split-bounce` pool sizes now follow the bounce level: `HIT_PROBES_BY_LEVELS_COARSER` 64 at level 2 and 520 at level 1, from the 663 probes measured at the most. Test setup, not a tolerance.
  - Measurement method: `viewer-split-rc-accuracy` leaves out samples in a gap narrower than the ray lift (`SAMPLE_STATUS.inGap`). The clearance doubles with every level (3 mm to 5 cm across five levels at 6.25 cm spacing, 20 cm at the fifth with 25 cm), so far from the camera it leaves out ordinary detail. Shares are above and in each run's `inGapShare`.
- Outside the task:
  - `secondaryLight()` and the shading weigh a direction at one cosine whatever the light inside it does. Finer first-cascade directions near the normal would address that; the weight can't.
