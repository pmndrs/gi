# Two-room indirect light response

From a GI checkout with the workspace dependencies and Chrome installed, run the procedural scene on a hardware adapter. No Sponza download is needed.

```sh
node tools/reference/bench-lock.ts run --cpu-timed --what room-response -- pnpm test:gpu --filter radiance-cache-light-response --json room-response.json
```

Expect one passing page with 20 rows under `pages[0].data.response`. Use the existing [world-cache slab test](../radiance-cache-world-cache/main.ts) as a separate blocked-receiver control. Its shadow check compares lit and hidden cells away from the boundary. The prefix also selects the SHaRC page.

```sh
node tools/reference/bench-lock.ts run --cpu-timed --what blocked-receivers -- pnpm test:gpu --filter radiance-cache-world-cache
```

The camera is the Two-room lit-room view at 1280×720. Remove the range window on A, add B and leave the environment black. Measure indirect RGB by subtracting the direct image from the linear composite on the same draw. Each record has the two visibility counts, resolves, overflow, frame, phase, draw, RGB mean and target. Require activity on both segments, positive resolves, zero overflow and finite means. These counts alone cannot establish per-receiver support.

After warmup, isolate B, restore both, isolate A, dim B to a quarter with A on, switch both off and restore both. For each channel allow less than 25% error at warmup, draw 32 and the final restored draw. During blackout use 10% of the fully lit target as an absolute bound at draw 32. The margins catch a stuck source or a missing indirect field while accommodating stochastic sampling and finite history. Draws 1 and 6 are diagnostic. A pass does not establish immediate response, local shadow quality or time to presentation.

The reference uses 18 oriented boxes, cosine-weighted Lambertian paths and next-event estimation at both indirect hits. It excludes direct illumination. To regenerate, use the [pinned reference sources](https://github.com/pmndrs/gi/tree/d809843a65da528891d227d8fbf4bdfb1d9ef04d/lab/evidence) outside the checkout. Run `targets.sh` under the CPU lock as described in its replay guide. The following NumPy calculation in the reference directory gives A and B. Each independent seed uses 256 samples per 8×8 block. Linearity gives the target at any pair of powers.

```python
import numpy as np
for lamp in ('paths', 'lamp-b'):
    frames = [np.fromfile(f'{lamp}-{seed}.bin', dtype='<f8').reshape(90, 160, 5, 3) for seed in (281, 919)]
    print(np.mean([frame[:, :, 1:3].sum(axis=2) for frame in frames], axis=(0, 1, 2)))
```
