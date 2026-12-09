## Split Radiance Cascades

- **The turned direction layout (`directionFrame: 'diagonal'`): the case for and against, written to be read on its own.** It stays opt-in and `'world'` stays the default ([the decision](../decisions/2026-12-09-split-rc-direction-layout-stays-world.md)). Every number below is from the Apple M5 Pro (Chrome 158 headless). The GPU rows are `bounce-res/` in `bench/results/split-rc-bounce-source.csv`: arm `today` is the default and arm `A` is the turned layout. The CPU numbers are from [the progress entry](../../progress/2026-12-08-src-6-turned-layout-and-bounce-level.md) and the notes it cites. Source: #158, SRC.6g, branch `split-rc-bounce-resolution`.

### What the layout is, and what "turned" means

Split RC stores the light arriving at a probe from 32 directions. Each direction is a patch of the sphere of equal area, laid out as the paper's Algorithm 2 lays them out. That layout is built around world z: its pole points up z, and patch edges fall every 45 degrees around it. So the walls, floors and ceilings of a box room, which face along the world axes, always sit on a corner or a pole of the layout. "Turned" puts the layout's pole on world (1, 1, 1) instead, then turns it 3.75 degrees about that pole so that no world axis lies on a patch edge. Only the mapping between directions and patches changes. The memory, the passes and the number of directions stay the same.

### Why it was tried

Walls that face along an axis read low today. A direction holds the mean light over its patch, and the shading weights it by the cosine at the patch's centre. When a normal sits on a corner of four patches (±x, ±y: centres 26.6 degrees away) or on a pole (±z: 41 degrees away), light near the normal counts for less than it is worth. CPU models, as solver over exact (`docs/notes/2026-12-08-split-rc-direction-layout-on-world-axes.md`, `docs/notes/2026-12-08-split-rc-integrated-cosine-weight.md`):

| Case | Today | Turned |
| --- | --- | --- |
| A 12° cone of light head-on at an axis normal, read through the map | 0.815 | 0.941 |
| two-room with every bounce, room B / room A | 0.911 / 0.970 | 1.009 / 1.001 |
| Cornell panel's direct light, floor / side walls | 0.90 / 0.84 | 0.98 to 1.01 |

### Against the path tracer and Cycles, the nine views that have a Cycles reference

Split RC's bias in percent. The rows are `bounce-res/accuracy/<arm>/bias` (against the path tracer) and `bounce-res/accuracy/<arm>/vs_cycles/bias` (against Cycles). Both arms used 512 warm frames, 64 measured frames and 256 paths of 12 rays, with DDGI and the radiance cache left out.

| View | Path tracer, today | Path tracer, turned | Cycles, today | Cycles, turned |
| --- | --- | --- | --- | --- |
| Cornell, point light, `front` | -6.12 | -3.81 | -4.19 | -2.61 |
| Cornell, glowing panel, `front` | -12.05 | -7.49 | -9.05 | -5.20 |
| two-room `lit-room` | -5.90 | -3.80 | -6.35 | -4.46 |
| two-room `through-the-doorway` | -5.06 | -3.38 | -5.53 | -3.96 |
| two-room `dark-room-leak-view` | -15.98 | -14.29 | -17.44 | -15.81 |
| Sponza `colonnade-from-the-floor` | -4.79 | -5.07 | +0.71 | +1.91 |
| Sponza `upper-gallery` | +2.42 | +1.38 | +8.80 | +8.29 |
| Bistro interior `dining-room` | +2.53 | +2.42 | +8.47 | +7.00 |
| Bistro exterior `street` | -1.12 | +1.04 | +5.27 | +5.21 |

The six views without a Cycles reference, against the path tracer, today and then turned:
- Cornell point `inside-from-red-wall`: -0.15, then +4.86.
- Cornell point `diagonal-to-the-red-wall`: -3.43, then +0.26.
- Cornell panel `inside-from-red-wall`: -0.30, then +8.05.
- Cornell panel `diagonal-to-the-red-wall`: -6.47, then +0.02.
- Bistro `bar`: -1.92, then +0.18.
- Bistro `across-the-street`: -2.61, then -1.18.

Runs of the same arm repeat within 0.9 points (`today-repeat`).

In short, every closed-room view moves 1.5 to 4.5 points closer, while Sponza and Bistro move by about their run-to-run spread, in either direction.

### The two Cornell views that overshoot

The two Cornell `inside-from-red-wall` views go from near exact (-0.15% and -0.30%) to +4.86% and +8.05% too bright. A CPU model of the Cornell box (`gather-cornell.test.ts`) gives the same pattern: point light 0.989 today and 1.036 turned, panel 0.988 and 1.077. It also shows the cause. Both blocks in the box are turned about 17 degrees, so their faces are not axis-facing in either layout, and they read 2 to 11% high in every arm. Today's near-exact reading is two errors cancelling: the blocks read 2 to 5% high and the axis walls 4 to 12% low. The turned layout fixes the walls, so the blocks' error shows. The views look exact today by luck, not because they are right.

### Flicker, cost, and response to a moving lamp

- Flicker, per pixel after removing the trend (`bounce-res/flicker/<arm>/round<k>/detrended_per_pixel`), today and then turned:
  - two-room: 0.00134, 0.00135, 0.00141, then 0.00154, 0.00153, 0.00142.
  - Sponza: 0.01054, 0.00996, 0.01054, then 0.01058, 0.01085, 0.01074.
  - Bistro interior: 0.01283, 0.01279, 0.01322, then 0.01143, 0.0115, 0.0121.
  - So two-room flickers about 10% more, Sponza about the same, and Bistro less.
- Cost: within noise. The only difference seen was +0.02 ms on `hits/trace-deposit` in `rc-split-technique`. Memory is unchanged.
- Lamp step on two-room (`bounce-res/light-change/<arm>/`): 12% of the step is still to go after 100 frames in both arms. The light reaches 90% at frame 183 turned and 176 today.

### The integrated cosine weight, and why it did not help

One idea was to weight each direction by its cosine averaged over the whole patch instead of at the patch's centre. Those weights add up exactly (1.000 at every normal). The centre-cosine weights do not: 1.065 at ±x and ±y and 1.000 at ±z today, and 0.968 to 0.981 at the axes when turned. But on the CPU the integrated weights read no closer, in either layout. Each pair below is world / turned; the arrow goes from centre weights to integrated weights:
- Head-on cone: 0.815 / 0.941 → 0.820 / 0.881.
- two-room room B: 0.911 / 1.009 → 0.915 / 0.924.
- Cornell view, point light: 0.989 / 1.036 → 1.031 / 1.035.
- Cornell view, panel: 0.988 / 1.077 → 1.045 / 1.058.

The reason is that light varies inside each of the 32 patches. A direction stores only the patch's mean light, so any single weight counts that mean at one cosine for the whole patch. That error is larger than the weights' sum error and can push either way. No weight can fix it; only finer directions near the normal can. Nothing was built on the GPU.

### What the paper and Chandra's source do

- The paper (arXiv 2607.20384v2): Eq. 2 sums each direction's light times the cosine at that one direction, divided by the count of directions on the normal's side. It does not discuss how the layout is oriented.
- Chandra (`entropylost/chandra` at `9af00e8`): the default irradiance maps weight by the cosine at the direction's centre. A cosine averaged over a 4 × 4 grid inside a direction (`get_lambertian_weight`) appears only in its 8-direction shading and its per-pixel splat path. Its world is z-up, so floors sit on the layout's poles.

### What would change the answer

- Finer first-cascade directions near the normal ([#158](https://github.com/pmndrs/gi/issues/158)). That would shrink the error the turned layout partly offsets, and the comparison should then be run again.
- A Windows run (NVIDIA or Intel) whose numbers disagree with the Mac's.
- Cycles references for the two `inside-from-red-wall` views. If the path tracer itself reads high there, the overshoot would be smaller than it looks.
- A scene whose main surfaces are not axis-aligned, which today's layout does not favour.

### How to try it

- In the viewer, add `splitframe=diagonal` to the link.
- The pages with known answers take `VITE_SPLIT_RC_DIRECTION_FRAME=diagonal`, for example:
  `VITE_SPLIT_RC_DIRECTION_FRAME=diagonal node tools/reference/bench-lock.ts run --what "rc-split, turned layout" -- node tools/gpu/run.ts --filter rc-split --json bench/results/incoming/rc-split-turned.json`
- To get the accuracy table above for both arms, run these one after the other through the bench lock:
  - `VITE_SPLIT_RC_ACCURACY_VIEWS=all VITE_SPLIT_RC_ACCURACY_DDGI=0 VITE_SPLIT_RC_ACCURACY_RC=0 node tools/reference/bench-lock.ts run --what "accuracy, today" -- node tools/gpu/run.ts --filter viewer-split-rc-accuracy --json bench/results/incoming/accuracy-today.json`
  - `VITE_SPLIT_RC_ACCURACY_VIEWS=all VITE_SPLIT_RC_ACCURACY_DDGI=0 VITE_SPLIT_RC_ACCURACY_RC=0 VITE_SPLIT_RC_ACCURACY_LINK=splitframe=diagonal node tools/reference/bench-lock.ts run --what "accuracy, turned" -- node tools/gpu/run.ts --filter viewer-split-rc-accuracy --json bench/results/incoming/accuracy-turned.json`
- The CPU models are in `packages/radiance-cascades/src/` and run with `pnpm vitest run <file>`:
  - `gather-response.test.ts`: the cone and the panel's direct light.
  - `gather-rooms.test.ts`: two-room with every bounce.
  - `gather-cornell.test.ts`: the Cornell views and their blocks.
  - `split.test.ts`: the turned layout's directions, checked on world directions.
  - `light-storage.test.ts`: the turned layout with 16-bit light storage.

### What was not verified

- Windows, NVIDIA and Intel: everything above ran on the Apple M5 Pro only.
- No Cycles reference exists for the two overshooting views.
- The integrated weight was studied on the CPU only.
