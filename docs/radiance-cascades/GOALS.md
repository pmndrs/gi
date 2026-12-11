# Split Radiance Cascades: goals

**Draft, 2026-12-10, with Dennis's answers of 2026-12-11 worked in. Not yet confirmed as a whole.** Once confirmed, each bar below becomes a decision in `docs/decisions/`, and [PLAN.md](PLAN.md) is reordered to follow the steps here.

## Why this page exists

This work began with a Three.js demo of the paper on a simple Sponza, fed into our upscaler. We then rebuilt the solver on plain WebGPU to the paper's structure, expecting to gain speed and quality. Since then the checks have been numbers on still pictures, and nobody has looked at the moving picture next to the demo. On 2026-12-10 Dennis reported that it looks blurry, breaks up when the camera moves, and that he could not tell when that started.

So the goal is restated here in terms a person can check by looking.

## The goal

We have our own WebGPU code and our own ray tracer. **The minimum: Split RC in `@pmndrs/gi` is not slower, worse-looking or harder to use than the Three.js demo.** Where it is, that is a defect, whatever the other checks say.

**The target: clearly faster than the demo** at the same picture (Dennis, 2026-12-11). Level with the port passes the minimum and is not yet the goal.

## The reference

The Three.js port as the demo runs it: live at <https://pmndrs.github.io/upscaler/s5-radiance-cascades/>, and as the "Three.js reference" solver in example 11 on the scene "Sponza (the Three.js demo's)".

We compare against it, and later against the authors' own program (Chandra, on Windows) if a third opinion is needed. We do not compare against older versions of ourselves.

## The bars

Each is judged on example 11's Sponza walk, both solvers on the same settings, the same display size and the same upscaler setting.

| | Bar | How it is judged |
| --- | --- | --- |
| 1. Looks, in motion | No more noise, smear, dark patches or popping than the port while the camera walks and turns. | Dennis's eye first. A number may support the verdict; it never replaces it. |
| 2. Looks, standing still | At least as clean and as correct as the port. | Dennis's eye, then the accuracy page against the path tracer. |
| 3. Speed | Minimum: the whole frame takes no longer than the port's. Target: clearly shorter. | Frame time on the page, both arms measured in one sitting on a quiet machine. |
| 4. Memory | No more GPU memory than the port at the same settings. | The page's storage readout. |
| 5. Ease of use | The settings a new user gets look right without tuning, at any window size and with the upscaler on. | Open the viewer on Sponza and Bistro with no link settings and look. |

**Device:** the Apple M5 Pro for now. The Windows machine (RTX 3060, Intel) is tried after the bars hold on the Mac (Dennis, 2026-12-11).

**Frame rate and "clearly faster"** (Dennis, 2026-12-11). The aim is always 60 frames a second for the whole picture, and what "clearly faster" means depends on where the two arms stand:

- *Both below about 30:* the comparison is not worth scoring. The job is to reach a usable rate first.
- *In between:* clearly faster is a jump a person notices, such as 40 against 55.
- *The port at 60 or above:* we hold 60 too, and clearly faster is visible headroom: a shorter frame for the same picture.

60 is an aim, not a pass mark: where neither the port nor ours reaches it on a scene, missing it is not a failure there.

A change that helps one bar and hurts another is put to Dennis with both arms to look at. It is not settled by a number alone.

## What "the paper" means from now on

Matching the paper stays a goal, as a setting. "The paper's settings" (one ray a pixel, probes a fixed size in the world, a narrow blend between levels) remain selectable and keep their checks. They are not automatically what the viewer opens on. What it opens on is whatever meets the bars above.

## Steps

Each step ends with something Dennis can look at, and the next does not start until he has.

1. **Look.** Dennis runs the two example 11 links in motion and says where ours falls short. *Built; waiting on Dennis.*
2. **Match the port on the demo's Sponza.** Fix what step 1 finds, in the solver if the solver is behind, until bars 1 to 4 hold on that page. The port's one feature we lack (probes split by which way a surface faces) is decided here: build it, or show it is not needed.
3. **Bring the viewer's defaults in line.** Today they give each probe about a tenth of the rays the demo does, and the probe pool is 96% full on a still Sponza view. Likely changes: probes sized on the screen, a wider blend between levels, a pool sized from the picture. Bar 5 is the test.
4. **Big scenes.** Intel's Sponza and Bistro in the viewer, in motion, with the upscaler. The port cannot load these as they are, so here the bar is Dennis's eye and the 60 frames a second aim above.
5. **Only if needed: the authors' program on Windows** as a third reference, where the port and ours disagree and it is unclear which is right.

## Not in scope here

New bounce sources, the low-memory preset, reflections and other "better than the paper" experiments wait until steps 1 to 3 are done, unless one of them is the fix a step needs.

## Sponza for sharing: its own piece of work

Sponza is the scene people use, so a Sponza that can be opened from a link matters beyond this comparison. It is likely a separate sprint, not a step here (Dennis, 2026-12-11). What is known:

- The demo's flat-colour Sponza is small and public, and example 11 reads it from the demo's address.
- A compressed copy of Intel's Sponza is on the examples site for example X3; the hosted viewer cannot open it yet.
- Toji also publishes a Sponza for sharing. Which Sponza is the long-term one is undecided.

## Still open

- The port has two things the rebuilt solver lacks, both on in the comparison: it coarsens the levels of detail while the probe pool is nearly full (`adaptiveLOD`), and it splits a cell's probes by which way the surface faces (`orientations`). Step 2 decides each: build it, or show it is not needed.
