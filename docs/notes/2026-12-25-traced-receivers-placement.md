# Traced Receivers · Keep a moved receiver on its surface

**Use the retained placement rule as a Breakfast Room candidate. Keep centered controls for Sponza and Bistro.** In the room we moved about 1.7% of valid sites. At 0.95 MiB and nearly the same GPU time, both motion and newly visible surfaces improved on all three seeds. Moving sites based on weak history alone caused a flicker when the camera stopped. Remembering the new location fixed the flicker in the tested views.

[Per-run measurements](../../bench/results/tr200.csv) · TR-200 · 43 successful WebGPU pages · 109 trials including 26 thin-wall checks.

## Full camera routes

Each cell is the median of three run values. All accuracy columns are percentages. Lower is better except for signed bias, where zero is best. The first number after the scene is the receiver spacing in input pixels. The room is Breakfast Room (`furnished-room`) and Bistro is the interior. The time columns cover the solver.

| Scene and tracing | Placement | ms | p95 ms | Moving | Reveal | Stable | Held bias |
|---|---|---:|---:|---:|---:|---:|---:|
| Room 20 rr | Center | 5.52 | 5.80 | 3.95 | 16.29 | 8.71 | -2.14 |
| Room 20 rr | Fresh | 5.53 | 5.82 | 3.78 | 16.07 | 8.49 | -1.86 |
| Room 20 rr | Latch | 5.60 | 5.78 | 3.79 | 15.88 | 8.49 | -1.73 |
| Sponza 14 rr | Center | 6.40 | 6.89 | 11.84 | 60.70 | 34.27 | 0.23 |
| Sponza 14 rr | Fresh | 6.36 | 7.01 | 11.76 | 61.01 | 34.22 | 0.42 |
| Sponza 14 rr | Latch | 6.37 | 6.94 | 11.73 | 60.83 | 34.21 | 0.36 |
| Sponza 12 q | Center | 7.63 | 8.22 | 11.07 | 59.06 | 32.86 | -0.77 |
| Sponza 12 q | Fresh | 7.67 | 8.29 | 11.12 | 59.00 | 32.87 | -0.61 |
| Sponza 12 q | Latch | 7.68 | 8.25 | 11.13 | 58.83 | 32.85 | -0.58 |
| Bistro 20 late | Center | 11.36 | 12.03 | 14.69 | 33.31 | 32.98 | -1.96 |
| Bistro 20 late | Edge | 11.45 | 11.84 | 15.01 | 32.95 | 32.49 | -0.83 |
| Bistro 20 late | Latch | 11.45 | 11.87 | 14.91 | 33.06 | 32.87 | -0.46 |
| Bistro 12 q | Center | 18.94 | 19.43 | 12.59 | 31.18 | 30.38 | -3.87 |
| Bistro 12 q | Edge | 18.96 | 19.42 | 12.54 | 32.72 | 30.14 | -3.53 |
| Bistro 12 q | Pair | 18.99 | 19.57 | 12.71 | 30.89 | 30.41 | -3.05 |

We required ≤4 MiB, median cost ≤8 ms in the room and Sponza or ≤12 ms in Bistro, and no sampled wall leakage. Placement had to improve motion and reveal at its own pitch with at most 0.5 points of additional error on stable surfaces. The room also required ≤5% moving error and ≤3% absolute held bias. Elsewhere we required lower moving error than the centered 12 px control and no more than one point of additional reveal error.

- **Breakfast Room passed.** Relative to Center, Latch reduced moving error by 0.154, 0.178 and 0.202 percentage points and reveal error by 0.459, 0.418 and 0.719 points. The effect is small and consistent on this path. Latch and Center took comparable time.
- **Sponza missed the motion target.** At 14 px, Latch reduced motion error on each seed but still trailed 12 px Center. At 12 px its moving error increased on every seed. The lower median reveal error at 12 px hides paired changes of +0.553, +1.101 and −0.227 points. The median of the paired changes is +0.553 points.
- **Bistro missed the combined target.** At 20 px Latch improved reveal on all seeds and worsened overall motion on all seeds. At 12 px Edge slightly improved motion, but added 1.2–1.96 points to reveal error and took almost 19 ms. Pair moved about a third of valid sites and did worse on motion. The 12 px Edge screen suggested a reveal gain of 0.95 points. The full route reversed that conclusion.

## What happened when the camera stopped

Fresh relies on missing history to choose a destination. Once that destination gains history, the rule can send the receiver back to its original location. The vacated surface may then lose support again. To test this explanation we counted how often the location changed after stopping the camera and tried retaining the moved site while its surface remained in place.

All values below are percentages. The last column compares the average of the final six images against the endpoint reference. We continued the live motion history for these tests, separately from the independent holds used above.

| Scene and tracing | Placement | Sites switching per frame | Image variation | Endpoint error |
|---|---|---:|---:|---:|
| Room 20 rr | Center | 0.000 | 0.088 | 3.862 |
| Room 20 rr | Fresh | 2.135 | 0.706 | 3.628 |
| Room 20 rr | Latch | 0.000 | 0.090 | 3.497 |
| Sponza 14 rr | Center | 0.000 | 0.349 | 9.127 |
| Sponza 14 rr | Fresh | 4.287 | 1.852 | 9.027 |
| Sponza 14 rr | Latch | 0.000 | 0.353 | 9.032 |
| Sponza 12 q | Center | 0.000 | 0.341 | 8.913 |
| Sponza 12 q | Fresh | 4.112 | 2.019 | 8.919 |
| Sponza 12 q | Latch | 0.000 | 0.346 | 8.870 |

Latch restored variation to within 0.005 points of Center in these median comparisons, inside the follow-up tolerance of 0.1 points. The stop test covers the room and Sponza. Bistro has only independent cold holds.

## What moves and what stays fixed

[TR-100](https://github.com/pmndrs/gi/pull/302) traces diffuse paths from a sparse set of visible surfaces. A camera sample supplies a position and normal. Cosine-weighted rays can reach off-screen geometry. The tracer accumulates sky, emission and reflected direct light, then reprojects previous estimates and reconstructs the image with a surface-aware filter. No lighting grid participates. We froze TR-100 at experimental revision `89ca5a06`.

Each pitch keeps its original tracing rules. At 14 and 20 px, `rr` can terminate after any hit. `late` guarantees segment two after a first hit. Both use the largest RGB path weight clamped to 0.10–0.95 as the survival probability, compensate survivors, and cap paths at 18 diffuse segments. At 12 px, `q` continues one quarter of paths for one extra segment with fourfold compensation. Compare placement within a pitch to isolate its effect. Comparing with the denser 12 px control changes both pitch and transport.

1. **Center** keeps the original tile center. Invalid center samples remain invalid in every variant. One group still allocates 64 initial ray lanes across eight receivers, favoring sites with weak history. Misses and path termination still change the cost of later segments.
2. **Edge** allows a move if at least two of the four adjacent centers support the original surface. Inspect the four axial locations about 0.3 tile widths from the center. Prefer a different surface with the fewest supporting neighbors, at most one. Support requires normal agreement above 0.94 and a small distance to both tangent planes.
3. **Pair** also searches at 0.7 tile widths. It can borrow a location across a tile boundary. It has no guarantee that another site will avoid the same surface.
4. **Fresh** restricts Edge to centers with at least two units of reprojected history and destinations with less than one. A history miss is only a proxy for newly visible geometry. The independent visibility mask is never an input.
5. **Latch** keeps a previous shifted location if its world position and normal still match at that pixel. A reset discards the choice. Otherwise it runs Fresh again. This is a local decision per receiver.

The spare component in the existing 64-byte record stores the signed pixel offset and a ray count. Reprojection and final reconstruction use the offset. The spatial prefilter still uses the regular tile neighborhood. The three record arrays plus 368 fixed bytes cost 0.95 MiB at 20 px, 1.97 MiB at 14 px and 2.64 MiB at 12 px. The 4 MiB gate covers solver buffers only. Shared acceleration structures, geometry, render targets and diagnostic readbacks are excluded.

## How to check the evidence

- **Trials.** Screen seed 4 used 24 warm frames, 32 moving frames scored at 16 and 32 and an independent 24-frame endpoint hold. The full runs used seeds 4–6, 64 warm frames and motion scores at 8, 16, 24 and 32. Each pose had a separate cold 32-frame hold, averaging the last six images. The stop experiment additionally kept the moving history for 32 frames at the endpoint. The screen and follow-up share a seed, and there are only two additional seeds.
- **Reference.** Compare RGB irradiance at matched visible surfaces on a 128 × 72 grid against 128 paths capped at 24 segments. Bistro reused saved reference poses after checking exact matched and reveal masks. The two halves of the reference disagree by about 3.3% in the room, 10.0% in Sponza and 14.6% in Bistro. Small effects on one route need independent replication.
- **Metrics.** Moving and held errors pool signed residuals by channel in 4 × 4 sample blocks, then sum absolute values relative to reference energy and average over poses. Held bias retains the sign. Reveal uses absolute error on individual newly visible samples, stable uses previously visible samples, and both divide by the corresponding total reference energy. These two populations exclude ambiguous matches and samples outside the old view. Variation is mean absolute frame-to-frame RGB change divided by image energy over five transitions. Switch rate compares offsets at sites valid in both frames.
- **Timing.** GPU timestamps measure solver work at native 1920 × 1080 on Apple Metal 3 in Chrome 159. Each run excludes the first movement frame, then reports median and p95 in microseconds. Readbacks sit outside the timed region. We treat medians within 5% as comparable on this device. No total frame-time claim follows from these measurements.

## Audit and reproduction

The isolated runner used `cb7466d6` for the screen and initial confirmation and `f04f209b` for the retention follow-up. A shader compilation failure before the screen yielded no measurements. Every successful page ran under a separate shared lock with a 12-second pause afterward. The longest successful page took 22.02 seconds. Measured solver bytes matched the formula and no grid steps ran. At scored poses, valid site counts matched and initial rays differed by at most 0.124% from Center. Partial groups and invalid sites can leave lanes unused. This checks the first-ray budget only. We did not count secondary or shadow rays.

The thin-wall test used eight lit frames and five blocked frames. All 26 checks had positive lit irradiance and zero sampled blocked irradiance. The two nominal extents exercise the same wall because this tracer ignores the grid extent. Repeated checks do not establish a guarantee for other geometry.

CSV metrics are `tr200/phase/setting/run/measure`, with an extra extent before the measure for `cut`, `seal` and `extraCut`. These phases repeat the wall test for the initial and later policies. The `screen` phase is diagnostic. Use `stop` for the room and Sponza table and `confirm` for Bistro. The latter includes the additional Latch run matched by seed to the earlier Center, on separate pages. Repeated Center results matched TR-100 to within 0.001 percentage points on the compared accuracy metrics. Dates are UTC. GPU replay requires the experimental worktree. This snippet reproduces the accuracy comparison from the public CSV.

```python
import csv
from collections import defaultdict
from statistics import median

runs = defaultdict(dict)
with open("bench/results/tr200.csv") as f:
    for row in csv.DictReader(f):
        _, phase, name, run, *fields = row["metric"].split("/")
        scene = row["scene"]
        if phase == ("confirm" if scene == "bistro-interior" else "stop"):
            runs[scene, name, run][fields[0]] = float(row["value"])

def values(scene, name, field):
    return [runs[scene, name, "run" + str(i)][field] for i in (4, 5, 6)]

def change(scene, setting, base, field):
    a, b = values(scene, setting, field), values(scene, base, field)
    return [round(100 * (x - y), 3) for x, y in zip(a, b)]

for scene, name in sorted({(s, n) for s, n, run in runs}):
    print(scene, name, *(round(median(values(scene, name, k)) * scale, 3)
          for k, scale in (("us", .001), ("moving", 100), ("reveal", 100), ("stable", 100))))
print(change("sponza", "tr12xqLatch", "tr12xqCenter", "reveal"))
```

**Next test.** Keep the original receiver and place a second one at a missed surface by splitting the existing ray allocation. Compare to moving that single receiver under the same ray and memory limits. Measure errors on the surface that gave up rays as well as the surface that received them. The present tests show a tradeoff between revealing detail and preserving existing coverage. They do not isolate which surface paid the cost.
