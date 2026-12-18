# Secondary light after a moving emitter leaves

The screen-probe history explains much of the visible delay in the isolated Sponza test. Use the [world-cache window](BOUNCE.md) together with the opt-in probe response to reproduce this pass. Defaults are unchanged.

[Interactive Sponza](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&shapes&capacity=12&orbitLights&shadows=115200&fraction=0.0625&surface&lists&period=1&stable&reach=5&fast) · [32 moving emitters](http://127.0.0.1:5197/audit/?method=realtime&merged&map&h=1080&local=1&directional&film&adaptive&guide&rays=52000&multi&indirectMotion&lights=32&shadows=115200&fraction=0.0625&surface&lists&period=1&stable&sunFilter=3&reach=5&fast)

```ts
// Configure before prepare, with explicit lighting and SHaRC.
settings.separateEmitterMotion = true;
settings.emitterMotionWindow = { reach: 5, frames: 32 };
settings.emitterDirectionGate = { ratio: 4, minVotes: 8 };
```

## Where the energy went

The new lookup diagnostic replays the resolved hash lookup, including segment length, normal bin, level selection and last update stamp. It reads back the incoming rays separately to check the replay. Values below compare the second ten frames after departure with the last ten lit frames. Each stage has its own normalization. The first two stages average probe rays without interpolation weights. The last two average image patches.

| World-only control | Fresh paths | Delivered rays | Raw indirect | After GI-1 |
| --- | ---: | ---: | ---: | ---: |
| Left curtain | 0.03% | 5.62% | 75.30% | 91.34% |
| Right curtain | 0.34% | 6.39% | 71.96% | 84.20% |

Reconstructed ray luminance differed from delivered luminance by less than 0.04% on both patches in this interval. Only 13% / 18% of remaining incoming energy came from slots untouched since departure. Recently updated cells can still contain old radiance. The rays are associated with probe seeds inside the patch. The interpolation footprint can extend beyond it.

### Three controls

- The isolated world-only control took 57 / 49 frames to lose half its light after GI-1.
- `priority=4` offered up to one extra path per four rays to hits in motion boxes whose selected slot was at least two frames old. About 615 extra paths per frame in this interval reduced incoming residuals to 3.73% / 5.37%. Filtered half-decay barely moved to 57 / 48 frames. The list reserves extra capacity at prepare time.
- `tails=local` bypassed tail cache reads in the window while retaining second-vertex insertion. Tail reuse fell from 56% to 33%, with 57 / 49 frame half-decay. Global bypass gave 57 / 48. Local bypass plus priority gave 58 / 46. Bypassing tails truncates higher-order light and can increase shadow work. Leave both diagnostics off for normal rendering.

## Screen probe response

The new option uses the existing change buffer, with a separate set of boxes for comparing lighting. Each emitter expands those boxes by up to six times its reported displacement, limited by the world reach. The factor six is experimental. Small movements can still leave history far away. Overlap and spatial grouping can include unaffected surfaces under region pressure. The hard reset and motion-guiding counts exclude this extra set.

Within the eligible volume, compare old and fresh luminance in matching angular bins. A direction votes only if brightness changes by over a factor of three plus a small absolute floor. The total must change by over a factor of four. At least eight directions, two thirds of lit directions, and four times as many agreeing as opposing votes are required. Each agreeing sampled direction can adopt current RGB. Hit distance and history counts follow the existing blend. The method adds a workgroup barrier, no new rays or full-screen textures. The detector measures agreement and can still mistake correlated noise for a real change.

An earlier version applied a one-sample cap across the wider 5 m footprint. It reached 13 frames but increased daylight display reversal from 0.086% / 0.098% to 0.142% / 0.148%. Increasing the brightness threshold alone still left excessive noise. The final version limits the spatial scope and leaves the sample count alone. These changes were evaluated together.

## WebGPU measurements

Local Apple Metal, Chrome 159, GI 87067d10 and Denoiser d47cc9e. All cases ran at 1920 × 1080 with a 52k probe cap, 1/16 SHaRC update share, two bounces, stable visibility and adaptive GI-1. The control keeps the 5 m / 32-frame world window. The candidate adds `fast`. The direct segment uses explicit sampling. Diagnostic readbacks are separate from timing.

The park test holds ball seven in the first throw pose for 120 frames, then moves it below the floor for 120 frames. The sun, sky and other emitters are off. Half-times are the first of three consecutive rendered frames beyond half of the late signal. Late energy and residuals compare the last 20 frames in each phase with the same CPU two-bounce estimate. See [the fixture and limitations](BOUNCE.md).

| Park test | Half-rise L / R | Half-decay L / R | Late vs CPU L / R | Residual vs CPU L / R |
| --- | ---: | ---: | ---: | ---: |
| World only | 37 / 31 | 58 / 48 | 76% / 59% | 25% / 13% |
| Travel limit | 40 / 26 | 14 / 14 | 79% / 58% | 5% / 7% |
| Travel limit repeat | 39 / 27 | 14 / 15 | 76% / 58% | 6% / 8% |

The left patch took 50 frames and the right patch took 77 frames to reach half the absolute CPU estimate in the first candidate run. Rise remains slow. In the shadowed divided room, half-decay changed from 36 to 27 frames with similar late energy and zero direct leakage.

The daylight throw measured display reversal over 120 frames. Two paired runs gave the following mean percentages.

| Order | World only L / R | Travel limit L / R |
| --- | ---: | ---: |
| Control first | 0.088 / 0.098 | 0.086 / 0.099 |
| Candidate first | 0.087 / 0.098 | 0.087 / 0.101 |

The 32-light spike test gave 0.365% to 0.363% peak tile reversal. Eligible pixel reversals over five levels rose from 23 to 26. The maximum stayed at 27.06 levels. This leaves a pixel-level regression to investigate. The measured daylight test checks stability and brightness, while the park test isolates response to a large drop in the absence of ambient lighting.


A mixed test left six stationary lamps on at 1% of normal power. We subtracted the measured background before comparing against the original ball-only reference. Filtered half-decay improved from 58 / 66 to 16 / 21 frames on the curtains, but only from 40 to 38 frames on the floor. With the lamps still contributing light, the total signal takes longer to fade. The background measurement includes noise, and this test does not measure a full daylight step.

## Pacing

Each cell lists world only / travel limit. GI time is the mean of GPU timestamps. Frame p95 uses the full frame interval. The 32-light test uses a 900-frame camera rail and the throw runs for 120 frames.

| Scene and order | FPS | Frame p95, ms | Frames over 20 ms | GI, ms |
| --- | ---: | ---: | ---: | ---: |
| Throw, control first | 43.17 / 47.44 | 36.3 / 34.0 | 67 / 42 | 9.73 / 8.57 |
| Throw, candidate first | 60.01 / 60.00 | 17.6 / 17.5 | 0 / 0 | 6.41 / 6.07 |
| Rail, control first | 36.20 / 41.87 | 42.0 / 40.8 | 764 / 482 | 15.81 / 14.10 |
| Rail, candidate first | 60.00 / 60.00 | 17.6 / 17.6 | 0 / 0 | 7.99 / 8.05 |

The first pass was slow in both arms. Other Chrome renderers were active and there was no thermal warning. The cause of the variation is unresolved. On the 60 fps rail repeat, the screen probe blend took 0.035 / 0.041 ms. Both versions still exceeded a strict 16.67 ms p95 frame target. These runs establish feasibility on this Mac. They cannot establish sustained frame pacing or a speedup.

## Lower threshold

A follow-up using `&reach=5&fast=3&votes=6` reduced the required total change to threefold and accepted six votes. The spatial limit and direction agreement stayed the same. Use `settings.emitterDirectionGate = { ratio: 3, minVotes: 6 }` for this variant.

| Filtered half-decay in frames | World only | Fourfold, eight votes | Threefold, six votes |
| --- | ---: | ---: | ---: |
| Isolated curtains L / R | 58 / 48 | 14 / 14 | 13 / 13 |
| Mixed curtains L / R | 58 / 66 | 16 / 21 | 15 / 18 twice |
| Mixed floor | 40 | 38 | 35 and 36 |
| Shadowed divided room | 36 | 27 | 25 |

The isolated curtains reached 72% / 59% of the CPU estimate late in the lit phase and retained 5% / 7% after removal. Half-rise took 38 / 30 frames. With the six dim lamps on, late energy reached 70–73% / 60–61% and the filtered residual was 7–8% / 8–9% of the ball reference. The left side may be losing energy. Pair against a stationary reference before choosing this setting.

The lower threshold had mean daylight reversal of 0.090% / 0.098% and peak reversal of 0.403% / 0.154%. The left curtain's worst ten-frame mean increased to 0.137% from 0.122–0.125% in the controls. The 32-light peak tile reversal was 0.371%, with 21 pixel events over five levels. These results do not establish flicker-free motion.

In a separate unpaired timing run, the throw averaged 60.01 fps with 17.2 ms p95 and 4.95 ms GI. The 900-frame rail averaged 60.01 fps with 17.6 ms p95 and 7.99 ms GI. Neither recorded a frame over 20 ms. Recheck this variant with alternating order across devices.

## Reproduce

Use Node 22.22 or newer with the matching Denoiser checkout next to GI. From the GI root run

```sh
pnpm install --frozen-lockfile
node tools/audit/setup.mjs
GI_DENOISER_SOURCE=../Denoiser pnpm examples --host 127.0.0.1 --port 5197 --strictPort
```

In a second shell, use fresh output paths. The runner takes the GPU lock and alternates comparison order across repeats.

```sh
export AUDIT_ORIGIN=http://127.0.0.1:5197
AUDIT_REPEATS=2 AUDIT_OUTPUT=bench/results/incoming/decay-paired node tools/audit/decay.mjs park throw timed rail spikes room
AUDIT_OUTPUT=bench/results/incoming/decay-trace node tools/audit/decay.mjs ages
node tools/audit/lookup-score.mjs bench/results/incoming/decay-trace/raw/*.json
```

For the lower threshold, replace the bare `&fast` in candidate queries with `&fast=3&votes=6`. For the mixed test, append `&background=.02` to the park queries in the paired summary and run them through `tools/audit/run.mjs`. Set `AUDIT_SHORT_NAMES=1` and a fresh `AUDIT_OUTPUT`. Pass that directory to `node tools/audit/bounce-score.mjs`.

Keep this option experimental. Test multiple background powers and repeat the right curtain and floor measurements with matched stationary-light controls. Track the residual of the departing emitter separately from steady illumination. Measure rising light, late energy, small displacements, per-pixel reversals and frame pacing before considering a default change.
