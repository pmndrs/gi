# Persistent world-cache updates for moving emitters

[Throw a ball in Sponza](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&shapes&capacity=12&orbitLights&shadows=115200&fraction=0.0625&surface&lists&period=1&stable&reach=5&duration=32) · [32 moving sources](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&period=1&stable&sunFilter=3&reach=5&duration=32)

Start with **5 scene units for 32 frames** when using explicit emitter lighting in meter-scale Sponza. This remains opt-in. It shortens the afterglow considerably. It still takes about a second to lose half the reflected light on the left curtain.

```ts
// With a configured emitterLighting source list and the realtime SHaRC preset
settings.separateEmitterMotion = true;
settings.emitterMotionWindow = { reach: 5, frames: 32 };
```

## What changes

A moving emitter used to soften world history only during motion and near the geometry. A sparse cell could miss the whole event. The new setting expands the old and new bounds, keeps them active after motion stops and gives fresh samples at least 25% weight when a cell receives samples. Unvisited cells retain their history. The window adds no rays or dispatches. It can affect later cache reuse. Screen probes and GI-1 retain their existing history rules.

The CPU stores up to 32 groups, including up to 16 groups for the current frame. Nearby footprints coalesce. The oldest distinct footprints can expire early under pressure. The existing SHaRC upload holds 16 boxes total. Hard resets and ordinary motion take priority, then spatial grouping covers all current emitters when at least one slot remains. Grouping can wake unrelated surfaces, especially in dense scenes. This is a spatial approximation without a visibility test. Full history reset clears the window. Camera cuts retain it.

## Sponza stop and departure

Keep the six starter spheres as dark occluders, remove the sun and sky, and move the lit seventh sphere from below the floor to the first recorded throw pose for 120 frames. On frame 120 move it back below the floor. Measure the filtered indirect texture before adding explicit direct lighting. The scorer checks the camera, all seven poses, consecutive encoded frames, the direct witness and the duration of each update.

| Reach / frames | Update share | Half-rise L / R | Half-decay L / R | Late vs CPU L / R | Residual vs CPU L / R |
| --- | --- | --- | --- | --- | --- |
| Original margin / 1 | 1/16 | 53 / 47 | >119 / >119 | 52% / 37% | 35% / 23% |
| 5 / 1 | 1/16 | 48 / 37 | >119 / 95 | 57% / 44% | 33% / 20% |
| **5 / 32** | **1/16** | **41 / 27** | **58 / 49** | **74% / 59%** | **23% / 12%** |
| 5 / 64 | 1/16 | 42 / 29 | 56 / 46 | 77% / 59% | 24% / 12% |
| 5 / 32 | 1/8 | 35 / 28 | 57 / 46 | 73% / 60% | 23% / 12% |
| 5 / 32 | 1/4 | 38 / 28 | 56 / 47 | 77% / 59% | 24% / 12% |
| 8 / 64 | 1/8 | 37 / 25 | 54 / 45 | 71% / 59% | 22% / 11% |

Times are zero-based rendered frame offsets. The crossing must hold for three frames. Half levels use each run’s own late signal above background. Late and residual average the last 20 frames of each phase. The CPU comparator uses the [two-bounce reference](throw-bounces.json) minus its direct term. Its sparse surface samples differ from the GPU patch grid and the cache can carry longer paths. These ratios indicate response and remaining energy, with uncertainty in absolute accuracy. Against one common threshold of half the CPU estimate, the control took 104 frames on the left and never reached it on the right. The 5 / 32 candidate reached it in 58 and 72 frames.

The candidate’s raw half-decay was 42 / 40 frames before GI-1, versus 58 / 49 after filtering. Start the next investigation upstream of GI-1. Track which cells contribute stale light through lookup and tail reuse. Compare their last update and level to the last emitter movement before spending more rays or resetting screen history.

## Motion, flicker and timing

With only the seventh ball emitting during the normal throw, the 5 / 32 window raised the filtered reflected signal from 21% / 16% to 44% / 35% of the CPU estimate during frames 26–54. The one-frame 5 m control already reached 37% / 37%. Reach matters during movement. Persistence has its clearest effect after motion stops. Frames 5–10 still reached only 6% / 5% with the candidate.

In two daylight throws per setting at 1/16, mean display reversal averaged 0.088% / 0.098% for the control and 0.091% / 0.097% for 5 / 32. The worst left-curtain frame was frame 1 in all four runs, reaching 0.472% in one candidate run and 0.418% in the worst control. The separate fixed 32-light replay had a small regression in peak tile reversal (0.354% to 0.387%) and 22 to 23 eligible pixel reversals over five levels. The maximum was 27.06 levels in both. No evidence of a large return of sustained boiling in these views. Individual spikes remain.

| 32-light camera run | Frames | FPS | Frame p95 ms | Over 20 ms | GI ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control 1/16 | 900 | 59.87 | 17.0 | 11 | 9.12 |
| 5 / 32 at 1/16 | 900 | 60.00 | 17.2 | 0 | 10.48 |
| 5 / 32 at 1/8 | 900 | 60.00 | 17.2 | 0 | 8.46 |
| 5 / 32 at 1/4 | 900 | 60.00 | 17.6 | 0 | 8.59 |
| 8 / 64 at 1/8 | 900 | 60.00 | 17.2 | 0 | 8.40 |
| 5 / 32 at 1/16 | 1,800 | 60.00 | 17.6 | 0 | 8.28 |
| Control 1/16 | 1,800 | 60.00 | 18.5 | 0 | 8.21 |

GI base feebeac6 plus this change, Denoiser d47cc9e, local Apple Metal, Chrome 159, 1920 × 1080, 52k probe cap, two SHaRC bounces, stable visibility. The rail uses 115,200 shadow rays and a three-texel sun filter. The throw explicitly samples only ball seven with a 57,600 shadow-ray cap. Two separate 120-frame daylight throw timings with 5 / 32 at 1/16 gave 59.66 and 60.01 FPS with one interval over 20 ms between them. Timing runs exclude diagnostic readback. Uncontrolled load and clocks limit comparisons across runs. Average 60 FPS leaves some frames above 16.67 ms.

## Divided room cross-check

A small divider blocks the entire lamp from a left-wall patch. Direct illumination must be zero there and appear immediately on the right witness. At 1/16 the control reached 42% of a 250,000-path CPU estimate and never faded by half during 180 frames. With 5 / 32 this became 85%, with 41 / 36 frames to half-rise / decay. Keeping only the 1 m margin for 32 frames gave 45%. Widening to 5 m for a single frame gave 48%. Raising the minimum new weight to 50% or 75% slowed half-rise to 46 or 49 frames. The 1/4 update share with the ordinary 25% minimum reached 93% and 31 / 32 frames.

## Reproduce

Start the [lab](README.md) with local Sponza assets and the sibling Denoiser. Use a fresh results directory and run from the GI root. The runner takes the shared GPU lock.

```sh
GI_DENOISER_SOURCE=../Denoiser pnpm examples --host 127.0.0.1 --port 5197 --strictPort
```

In a second terminal run the core comparison. Append `&duration=1` to isolate reach alone, `&weight=.5` to test stronger weighting, or change `fraction` to vary the nominal SHaRC path share.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
export AUDIT_OUTPUT=bench/results/incoming/bounce-$(date +%s)
room='method=realtime&merged&h=1080&local=1&directional&adaptive&guide&rays=52000&multi&capacity=1&shadows=57600&indirectMotion&scene=room&warm=60&frames=60&stepLab&fraction=0.0625'
park='method=realtime&merged&h=1080&local=1&directional&adaptive&rays=52000&fraction=0.0625&lab=lit&guide&multi&seventh&capacity=1&shadows=57600&indirectMotion&surface&lists&period=1&stable&secondary&solo&park'
throw='method=realtime&merged&map&h=1080&local=1&directional&adaptive&rays=52000&fraction=0.0625&lab=lit&guide&multi&seventh&capacity=1&shadows=57600&indirectMotion&surface&lists&period=1&matchMotion&stable'
rail='profile&method=realtime&merged&map&h=1080&frames=900&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&work&period=1&rail&stable&sunFilter=3'
spikes='profile&method=realtime&merged&map&h=1080&frames=300&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&work&period=1&stable&sunFilter=3&spikes'
timed='method=realtime&merged&map&h=1080&local=1&directional&adaptive&rays=52000&fraction=0.0625&profileThrow&frames=120&profile&guide&multi&seventh&capacity=1&shadows=57600&indirectMotion&surface&lists&period=1&stable'
for query in "$room" "$park" "$throw&secondary&solo" "$throw" "$rail" "$spikes" "$timed"; do
    node tools/audit/run.mjs "$query" "$query&reach=5&duration=32" || exit 1
done
node tools/audit/bounce-score.mjs "$AUDIT_OUTPUT" > "$AUDIT_OUTPUT-summary.json"
```
