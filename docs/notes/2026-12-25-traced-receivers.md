# Traced Receivers · Where shorter paths buy detail

**Keep the 20 px adaptive tracer as a Breakfast Room candidate.** In this high-bounce interior, using the saved tracing time to place receivers closer together improved moving accuracy and cut median solver time by 29%. Sponza and Bistro still favor a denser, shallower control for accuracy. None of these results justify switching the general preset.

[TR-100 measurements](../../bench/results/tr100.csv) · 63 screening trials, 21 confirmation trials, 15 historical controls and 10 thin-wall checks.

## What passed

We set a 4 MiB solver budget and median time targets of 8 ms in Breakfast Room and Sponza and 12 ms in Bistro. The room also required moving error at or below 5% and absolute held bias at or below 3%. In the other scenes the candidate had to beat the 12 px control on moving error and add at most one percentage point of reveal error. All candidates had to keep the blocked side of a wall dark.

These are medians across runs 4–6 of the full camera route. Lower error is better. The time columns show the median of the per-run median and p95 GPU times. The controls in this table were rerun alongside the candidates.

| Scene | Setting | MiB | ms | p95 ms | Moving | Held | Held bias | Reveal |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Breakfast Room | 28 px · long | 0.49 | 7.75 | 8.22 | 4.36% | 3.83% | −2.27% | 18.23% |
| Breakfast Room | 20 px · rr | 0.95 | 5.48 | 5.79 | 3.95% | 3.82% | −2.14% | 16.29% |
| Sponza | 12 px · quarter | 2.64 | 7.55 | 8.29 | 11.07% | 8.62% | −0.77% | 59.06% |
| Sponza | 14 px · rr | 1.97 | 6.56 | 7.29 | 11.84% | 8.91% | +0.23% | 60.70% |
| Bistro Interior | 12 px · quarter | 2.64 | 18.85 | 19.40 | 12.59% | 10.71% | −3.87% | 31.18% |
| Bistro Interior | 20 px · rr | 0.95 | 7.91 | 8.25 | 15.21% | 13.20% | −1.82% | 33.56% |
| Bistro Interior | 20 px · late | 0.95 | 11.27 | 11.64 | 14.69% | 12.84% | −1.96% | 33.31% |

- **Breakfast Room passed on every seed.** The main gain was during movement. Held error barely changed. In the short screen at 20 px, capping paths at eight segments lost 14.92% of held brightness. The adaptive policy lost 2.74% while retaining the chance of reaching segment 18. This is why a fixed small cap is risky in an enclosed room.
- **Sponza missed both accuracy targets.** In the short screen at 14 px, increasing the cap from two to 18 changed moving error from 12.22% to 12.16% while time rose from 7.94 to 61.85 ms. At a fixed two segments, tightening spacing from 28 to 14 px cut moving error from 17.56% to 12.22%. The full-route adaptive candidate was faster than quarter but added 1.64 points of reveal error.
- **Bistro missed both accuracy targets.** Guaranteeing a second segment after a hit improved moving error by 0.52 points over early roulette at the same spacing, at a cost of 3.36 ms. Even then it trailed quarter by 2.10 points on movement and 2.13 on reveals. Quarter missed the time target. Better average brightness did not recover the missing spatial detail.
- **Thin-wall checks passed.** All five settings saw positive light after eight lit frames and zero sampled leakage through five frames on the blocked side. The harness repeated the cut at nominal and fourfold extent with a one-eighth-cell offset. This grid-free method ignores the grid extent. These are repeat checks of one cut, with no guarantee for other geometry.

For context, the historical 28 px long control took 18.48 ms with 16.80% moving error in Sponza and 48.21 ms with 17.00% in Bistro. Both adaptive choices improved on those figures. The more demanding comparison is to quarter. Each candidate differed from its paired control by more than the 5% window for claiming equal cost.

## How Traced Receivers works

A receiver is a visible surface point selected from the camera's position and normal buffers. At 1920 × 1080, one receiver per 28 × 28 pixel tile gives 2,691 candidate sites. The tracer launches eight cosine-weighted diffuse paths per site on average. History support can redistribute the budget within groups of eight. Rays travel through the scene acceleration structure and can hit surfaces outside the view. No lighting grid is built or sampled.

At a hit, accumulate emission and reflected direct light, then multiply the path weight by diffuse reflectance. A miss collects sky light and stops. A segment counts one diffuse ray, excluding the camera and shadow queries. The frozen `long` control stops after at most 18 segments. The denser `quarter` control uses 12 px tiles and continues a rotating quarter of paths to a second segment with four times the weight. Both use the same reprojection, history, filtering and full-resolution reconstruction as the new trials.

In `tr20xrr`, 20 is the tile width in input pixels. The suffix is either a fixed segment cap or a continuation policy. Both policies use Russian roulette, which lets paths with more remaining weight survive more often. The `rr` policy can stop after the first hit. The `late` policy starts testing after the second. Only the remaining contribution gets reweighted.

```text
after each hit, once its contribution is recorded and the weight updated
    stop if we have traced 18 segments
    for late only, always trace segment two after a first hit
    otherwise
        stop if the largest RGB weight is zero
        p = clamp(largest RGB weight, 0.10, 0.95)
        stop if a separate uniform random draw is at least p
        divide the remaining RGB weight by p
    trace another cosine-weighted direction
```

This preserves the expected contribution of the remaining finite path before filtering. Noise, the depth cap and reconstruction can still move the result away from the reference. Spacing stays fixed for a run. The adaptation happens per path.

## How to read the measurements

- **Budget.** Three 64-byte records per site cover current data, history and anchors. Add 368 bytes of state and bindings. For pitch `s`, the total is `192 × ceil(1920/s) × ceil(1080/s) + 368`. The harness checked actual allocations against that formula and counted grid work. The 4 MiB limit covers solver buffers. Shared geometry, acceleration structures, render targets, driver memory and measurement storage are outside it.
- **Screen.** One seed (4), 24 warm frames, 32 moving frames scored at 16 and 32, then an independent 24-frame hold at the endpoint. Three pitches crossed with five fixed caps and two adaptive policies give 21 configurations per scene. The 28 px fixed 18-segment cell uses `long`.
- **Confirmation.** Runs 4–6 each warm for 64 frames and score movement at 8, 16, 24 and 32. Each pose also gets an independent 32-frame hold. Held scores use the average of the last six images. The screen helped choose the candidates and shares seed 4, so this is a paired follow-up with two additional seeds. Keep the two protocols separate.
- **Reference.** Compare diffuse irradiance at matched visible surfaces on a 128 × 72 sample grid with 128 paths and a 24-segment cap. Bistro reuses saved targets after comparing the matched and newly visible masks byte for byte. For each scene and seed we checked match and reveal counts and reference energy against the controls.
- **Errors.** Within each 4 × 4 block of samples, sum signed residuals per color channel. Sum their absolute magnitudes and divide by total reference energy. Average the pose scores for `moving` and `held`. The `heldBias` metric keeps the sign, so negative values indicate lost light. The `reveal` metric uses individual absolute RGB differences on newly visible samples divided by their total reference energy across poses. The `noise` metric compares two halves of the reference. It measures disagreement between two estimates and gives no confidence interval.
- **Timing.** Chrome WebGPU on Apple Metal 3. GPU timestamps cover solver work during movement. Omit the departure frame and compute the median (`us`) and 95th percentile (`p95`) of the other 31 frames in microseconds. Each page took the shared GPU lock separately, and the runner paused 12 seconds after each success. Treat differences under 5% as comparable time on this device.

## Recheck the table

In the CSV, `metric` is `tr100/phase/setting/run/measure`. The `cut` phase inserts an extent before the measure. For cuts, `current` is lit irradiance, and `leak` and `last` are the maximum and last blocked readings divided by that lit value. `orders` counts grid steps. Dates are UTC. The setting names encode spacing and policy as described above. Use the separate `control` phase for historical comparisons only.

```python
import csv
from collections import defaultdict
from statistics import median

groups = defaultdict(lambda: defaultdict(list))
with open("bench/results/tr100.csv") as data:
    for row in csv.DictReader(data):
        _, phase, name, run, *fields = row["metric"].split("/")
        if phase == "confirm":
            groups[row["scene"], name][fields[0]].append(float(row["value"]))
for key, values in sorted(groups.items()):
    m = {field: median(series) for field, series in values.items()}
    print(key, m["bytes"] / 2**20, m["us"] / 1000, m["p95"] / 1000,
          *(100 * m[k] for k in ("moving", "held", "heldBias", "reveal")))
```

The measured revisions identify isolated experiments. The 18-segment control was frozen at `a5701cd3` and the new trials ran at `71bd217f`. This research record includes measurements and method details. Rerunning the GPU pages requires the experimental worktree. One combined Bistro run timed out without measurements. Run 6 used three individually locked pages with the same reference instead. Reference halves disagreed by about 3.31%, 9.99% and 14.55% in the room, Sponza and Bistro. Small differences deserve caution, especially on newly visible surfaces. These runs cover diffuse lighting on one device with fixed lighting and three camera paths.

**Next experiment.** Hold the path policy and first-ray budget constant. Compare uniform placement with reallocating receivers to newly visible surfaces and depth discontinuities. Keep the dense quarter control, measure both reveal error and the cost to stable regions, and retain the same memory and time gates. Defer extra path depth until the denser control can be matched in motion.
