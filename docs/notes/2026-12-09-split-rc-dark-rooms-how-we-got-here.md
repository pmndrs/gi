## Split Radiance Cascades

- **Why Split RC reads closed rooms dark, and how we found out: the whole trail, written to be read on its own.** It covers 2026-12-02 to 2026-12-09 and ends at the `intervalLength` setting. Every GPU number is from the Apple M5 Pro (Chrome 158 headless), judged against the accuracy page's own path tracer unless it says Cycles. Source: #139, #158, SRC.5d, SRC.6, SRC.6g, SRC.6h.

### The problem

On 2026-12-02 the accuracy page (`viewer-split-rc-accuracy`) got Cycles references and a path tracer of its own. Split RC matched both within a few percent in Sponza and Bistro, and read low in closed rooms:

| View | Split RC against the path tracer |
| --- | --- |
| Cornell box, point light | about -6% |
| Cornell box, glowing panel | about -12% |
| two-room, lit room | about -6% |
| two-room, dark room | about -16% |

The path tracer itself is within 2% of Cycles in these rooms ([note](2026-12-02-split-rc-src-5d-cycles-reference.md)), so the gap is Split RC's.

### What we ruled out, in order

1. **Sampling and history (2026-12-08).** One ray a pixel with 2,048 warm frames, a slower decay, no held rays, four times the probe pool, the change response off, longer-lived bounce probes: each moved the views by under half a point. Treating "no far light known" as unknown instead of dark changed nothing. ([note](2026-12-08-split-rc-dark-views-lose-the-bounce.md))
2. **The first gather alone.** With the bounce off, Split RC held 0.96 to 1.00 of what a one-ray path holds. The loss showed in light that arrives by bounces: 0.77 to 0.86 kept in the dark views. So the error grows with every gather a ray of light goes through. (same note)
3. **A page fault.** A sliver of samples between the Cornell panel and the ceiling sat in a gap narrower than Split RC's ray lift. They are now left out; against Cycles the panel view went from -19% to -12%. ([note](2026-12-08-split-rc-accuracy-page-panel-sliver.md))

### What helped, and why none of it was the answer

4. **Turning the direction layout (2026-12-08, `directionFrame: 'diagonal'`).** The 32 directions are laid out around world z, so a box room's walls face a corner or a pole of the layout and read light near their normal low. Turned, closed rooms moved 1.5 to 4.5 points closer, but two Cornell views went from near exact to +5% and +8%, and Sponza and Bistro did not move. It stays opt-in. ([for and against](2026-12-09-split-rc-turned-layout-for-and-against.md), [decision](../decisions/2026-12-09-split-rc-direction-layout-stays-world.md))
5. **A cosine averaged over each direction's patch.** Its weights add up exactly, but it read no closer on the CPU: the error is light varying inside a patch, which no single weight fixes. Not built. ([note](2026-12-08-split-rc-integrated-cosine-weight.md))
6. **Finer bounce probes (`secondaryLevelsCoarser: 1`).** 3 to 6 points in the dark views, but it fills the probe pool on Sponza and Bistro and forgets a moved lamp slower. Opt-in. ([note](2026-12-08-split-rc-diagonal-frame-and-bounce-level.md))
7. **The hit grid as the bounce's source.** With the turned layout it put all four views within 1.5%, by replacing the bounce's gather with an even estimate. It is a different bounce, not a fix of the cascades.
8. **128 directions instead of 32.** The dark room went to -6% and the panel to +2%, the best of any arm, but the history alone is 628 MiB.

### The step that split the problem in two (2026-12-09)

The 128-direction arm changed two things at once: finer angles, and a first interval twice as long (the paper ties the interval to the direction count, t₀ = Δ₀·√(directions / 4π)). Run apart ([note](2026-12-09-split-rc-finer-directions-and-interval-length.md)):

| Arm | Cornell point | Cornell panel | Lit room | Dark room |
| --- | --- | --- | --- | --- |
| Today | -6.5 | -12.5 | -6.0 | -16.4 |
| 128 directions, today's interval | -5.4 | -9.2 | -4.3 | -13.4 |
| 32 directions, interval doubled | +2.1 | +0.9 | -3.7 | -9.8 |

Finer angles alone were worth 1 to 3 points. The interval was worth up to 13, and unevenly: the Cornell back wall went 14 to 17% too bright while its side walls stayed low. A light-weighted mean direction per direction, studied on the CPU as a cheap stand-in for finer angles, is exact at a surface's normal and capped by the 6 × 6 irradiance map through it; not built.

### Why the interval matters

A CPU model that runs the solver's own rules on an empty Cornell box, direct light only (`packages/radiance-cascades/src/merge-room.test.ts`, solver over exact):

| Case | Light read |
| --- | --- |
| The panel, today's intervals | 0.880 |
| The panel, every hit in the first cascade (no merge) | 0.924 |
| Light that depends on direction alone, today's intervals | 0.912 |
| The same, no merge | 0.906 |

The merge between cascades loses nearby light and no other. A surface's light from beyond the first interval is read from the next cascade, whose probes are twice as far apart, then four and eight times. Light from far away looks the same from every probe, so nothing is lost. Light from a lamp or a wall a few metres away changes direction from probe to probe, and three things each cost 1.7 to 3.2 points in the model: the larger cells, the blend between eight probes, and the weighting of those probes by the rays they have seen.

On the GPU, one interval end moved at a time confirmed it: each end pushed out brightens the rooms, the first most in Cornell (+6 and +11 points), the third not at all. Dropping the rays-seen weights is no fix: light leaks through two-room's wall (dark room -16% to 0%, lit room 2 points darker).

So there are two errors, and each hid the other:

- **Level.** Every gather that passes through the coarser cascades loses a few percent of nearby light. Bounced light passes through more gatherings, which is why the dark views (all bounce) are worst and why step 2 saw the loss in the bounce.
- **Evenness.** With no merge loss at all, 32 directions still read a box's side walls about 15% low and its back wall right (steps 4 and 5).

Longer intervals fix the level and leave the walls uneven; finer angles even the walls and leave the level. Steps 4 to 8 each moved some of both without separating them.

### What was built: `intervalLength`

A solver setting, default 1: every cascade's interval as a multiple of the paper's. It moves the interval ends and nothing else: no buffer, no pass, no extra rays (a ray is traced to its full length either way). In the viewer: `splitinterval=2` in the link (0.5, 1, 1.5, 2, 3 or 4).

Split RC's bias in percent on all 15 views, against the path tracer (512 warm frames, 64 measured, 256 paths of 12 rays; rows `interval-length/accuracy/` in `bench/results/split-rc-bounce-source.csv`). The 1 and 2 columns are two runs each, which agree within 1.3 points:

| View | 1 (today) | 1.5 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| Cornell point `front` | -6.1, -6.5 | -3.0 | +2.2, +2.2 | -0.7 | -1.0 |
| Cornell point `inside-from-red-wall` | -0.2, 0.0 | +0.5 | +1.1, +1.2 | +0.8 | +3.9 |
| Cornell point `diagonal-to-the-red-wall` | -3.7, -3.5 | -4.3 | -3.7, -3.7 | -3.5 | -0.9 |
| Cornell panel `front` | -12.7, -11.5 | -6.7 | +1.1, +0.9 | -4.2 | -3.8 |
| Cornell panel `inside-from-red-wall` | +0.1, -0.4 | +0.4 | +1.4, +1.6 | -0.1 | +5.2 |
| Cornell panel `diagonal-to-the-red-wall` | -5.7, -6.2 | -7.1 | -5.9, -6.3 | -5.8 | -1.8 |
| two-room `lit-room` | -6.0, -5.9 | -4.8 | -3.6, -3.6 | -3.8 | -3.4 |
| two-room `through-the-doorway` | -5.0, -5.1 | -3.9 | -3.4, -3.4 | -3.5 | -3.0 |
| two-room `dark-room-leak-view` | -16.2, -16.2 | -11.6 | -9.9, -9.8 | -9.3 | -8.1 |
| Sponza `colonnade-from-the-floor` | -4.8, -4.9 | -4.6 | -4.7, -4.6 | -4.8 | -4.9 |
| Sponza `upper-gallery` | +2.1, +2.2 | +2.3 | +2.3, +2.5 | +2.7 | +2.8 |
| Bistro interior `dining-room` | +3.0, +2.6 | +3.9 | +2.0, +3.3 | +2.5 | +2.2 |
| Bistro interior `bar` | -1.8, -1.6 | -2.3 | -2.6, -2.2 | -1.3 | -1.0 |
| Bistro exterior `street` | -1.1, -1.2 | -1.0 | -1.0, -0.9 | -1.0 | -0.8 |
| Bistro exterior `across-the-street` | -2.6, -2.6 | -2.3 | -2.1, -2.2 | -1.9 | -1.8 |
| Mean size of the bias | 4.7 | 3.9 | 3.1 | 3.1 | 3.0 |
| Mean error of 8 × 8 blocks | 11.7 | 10.6 | 9.8 | 10.0 | 9.8 |

Against Cycles, the nine views with a reference, at 1 / 1.5 / 2 / 3 / 4: Cornell point -4.2 / -0.7 / +4.6 / +1.4 / +1.2; Cornell panel -9.3 / -3.2 / +5.1 / -0.8 / -0.5; lit room -6.4 / -5.1 / -4.0 / -4.2 / -3.8; doorway -5.5 / -4.3 / -3.9 / -3.9 / -3.4; dark room -17.6 / -13.1 / -11.4 / -10.7 / -9.7. Sponza, Bistro's dining room and street stay where they are (+0.7, +8.5, +9.2, +5.3 at 1; within 1.4 of that at every length), which is the path tracer's own offset against Cycles there (+3 to +7).

What it does and does not do:

- The closed rooms gain most of what there is to gain by 2: two-room 1.5 to 6.5 points, the Cornell `front` views 8 and 13. Sponza and Bistro do not move, in either direction.
- No view gets worse by more than its run-to-run spread up to 3. At 4 the two `inside-from-red-wall` views start to overshoot (+3.9, +5.2).
- The Cornell `front` views do not move evenly (+2 at 2, back to -1 and -4 at 3): where an interval's end falls against the room's 5.5 m matters. So a single room is not evidence for one length over another; the mean over views is.
- The dark room is still -8 to -10%. That is the evenness error and the bounce, which this setting does not touch.

Cost (`viewer-split-rc-budget`, stride 4, arms alternating, two rounds; rows `interval-length/budget/`):

- GPU time and memory: unchanged. two-room 5.58 / 5.62 / 5.58 / 5.38 ms at 1 / 1.5 / 2 / 3 and again 5.63 / 5.66 / 5.58 / 5.51; 228.3 MiB at every length. Sponza's total swung between the machine's two speed states inside the run (6.9 to 8.9 ms with no order by length), so it says nothing; Bistro's street 13.09 / 13.14 / 13.04 / 13.02 ms at 1 / 2 / 1 / 2.
- **Flicker goes up, and this is the price.** Per pixel, trend removed, at 1 / 1.5 / 2 / 3: two-room 0.00137 / 0.00173 / 0.00231 / 0.00264 (+26%, +69%, +93%); Sponza 0.01032 / 0.01170 / 0.01256 / 0.01462 (+13%, +22%, +42%); Bistro's street 0.00817 at 1 and 0.00985 at 2 (+21%). The second round repeats within 4%. The likely cause, not checked: more hits fall in the first cascade, whose cells are the smallest, so each of its directions holds the same rays spread over more distance and fewer of the next cascade's well-averaged cells.

### Where it stands

- `intervalLength` stays 1 by default ([decision](../decisions/2026-12-09-split-rc-interval-length-stays-the-papers.md)). 1.5 is the cautious setting for a closed room (about half the gain for 13 to 26% more flicker); 2 takes most of the gain for 21 to 69% more.
- Still open: the walls' evenness (finer angles near the normal, or the mean direction per direction, [#158](https://github.com/pmndrs/gi/issues/158)), and a merge that loses less nearby light without leaking, which would give the level back without the flicker.

### How to try it

- Viewer: add `splitinterval=2` to the link.
- The table above, one length a run: `VITE_SPLIT_RC_ACCURACY_VIEWS=all VITE_SPLIT_RC_ACCURACY_DDGI=0 VITE_SPLIT_RC_ACCURACY_RC=0 VITE_SPLIT_RC_ACCURACY_LINK=splitinterval=2 node tools/reference/bench-lock.ts run --what "accuracy, interval 2" -- node tools/gpu/run.ts --filter viewer-split-rc-accuracy --json bench/results/incoming/accuracy-interval-2.json`
- Time and flicker: `VITE_SPLIT_RC_BUDGET_SCENE=two-room VITE_SPLIT_RC_BUDGET_STRIDES=4 VITE_SPLIT_RC_BUDGET_ARMS='splitinterval=1|splitinterval=2|splitinterval=1|splitinterval=2' node tools/reference/bench-lock.ts run --what "budget, interval" -- node tools/gpu/run.ts --filter viewer-split-rc-budget --json bench/results/incoming/budget-interval.json`
- The CPU model: `pnpm vitest run packages/radiance-cascades/src/merge-room.test.ts --silent=false --reporter=verbose`.

### What was not verified

- Windows, NVIDIA and Intel: everything ran on the Apple M5 Pro.
- Motion: a moving lamp or camera with longer intervals (`viewer-split-rc-motion`, `viewer-split-rc-response`) was not run.
- Why flicker rises was reasoned, not measured.
- The CPU model holds direct light in an empty box only: no bounce, no blocks, one level of detail.

