# Windows seven-light results before the flash fix

**Investigate the direct-light transition at launch first.** On the RTX 3060 Laptop, the seven-light candidate more than doubled the left-curtain launch peak in the lossless comparison even as average reversal fell. The two motion passes place the flash in the same frame as a direct-light reversal. Wide accumulation also reduced dim-light loss on both Windows GPUs. Keep these two changes separate when testing the next fix.

## Launch and sustained motion

For the 24-bit, 18-frame candidate, the left curtain's mean direct light went from 0.020733 to 0.046257 to 0.045797 across frames −1, 0 and 1 in both passes. The probe reports reversal at the last frame of a triplet.

| Left curtain, frame 1 | Lit pass 1 | Lit pass 2 | Dark pass 1 | Dark pass 2 |
|---|---:|---:|---:|---:|
| Display | 1.005% | 0.953% | 0.112% | 0.054% |
| Emitter direct | 1.041% | 1.041% | 0.033% | 0.033% |
| Filtered indirect | 0.047% | 0.044% | 0.045% | 0.044% |

This pattern points to direct lighting. It does not identify a specific shader operation. Check source visibility and sampling at launch and again at **frame 96**, where floor display reversal peaked at 0.310% and 0.308% alongside 0.632% emitter direct reversal in both lit passes.

The worst ten-frame mean on the lit left curtain was 0.139% and 0.135%, starting at frame 0. Excluding frames 0–3, it fell to 0.077% and 0.082%, starting at frame 18. During frames 53–62 the lit left curtain averaged 0.066% and 0.052% versus 0.063% and 0.064% in the dark throws. The right averaged 0.069% and 0.080% versus 0.086% and 0.080%. Neither curtain showed a repeatable increase over the dark control in this later window.

### Separate lossless comparison

| Display reversal | Earlier mean | Candidate mean | Earlier peak | Candidate peak |
|---|---:|---:|---:|---:|
| Left curtain | 0.0897% | 0.0622% | 0.4614% | 0.9493% |
| Right curtain | 0.0994% | 0.0802% | 0.2569% | 0.2565% |
| Floor | 0.1082% | 0.0125% | 0.2814% | 0.3130% |

The inspected crops showed a brief launch change and no obvious sustained boiling later. This pair changes the number of explicit emitters and the probe policy together. The frame review cannot establish flicker-free presentation.

## Matched dark controls

Variant names give fractional bits / probe lifetime in frames. The three variants use seven explicit lights, 50% uniform weight and a 32-frame world window. The two RTX values in each cell below follow pass order.

| RTX mixed left curtain | 16/18 | 24/18 |
|---|---:|---:|
| Total dark drift | −6.20% / −5.70% | −0.38% / −0.91% |
| Raw indirect drift | −32.12% / −29.69% | −3.39% / −5.62% |
| Filtered indirect drift | −31.41% / −28.64% | −1.97% / −4.83% |

The 16-bit loss is present before filtering. Check for excess energy on the right as well. At 24/18 the dim right curtain gained 0.69% and 1.75% total, 4.28% and 9.58% raw indirect, and 4.69% and 10.44% filtered indirect.

- **RTX bright right curtain.** Extending the wide lifetime from 18 to 24 frames changed filtered half-decay from 20 and 21 frames to 19 in both passes. Remaining light fell from 26.05% and 26.92% to 22.76% and 23.20%. On dim right it fell from 24.71% and 23.07% to 20.37% and 21.68%.
- **Intel mixed, one pass.** At 24/18 filtered half-rise and half-decay were 11/15 frames on the left, 13/17 on the right and 14/15 on the floor. Left and right filtered indirect drift improved from −25.37% and −29.55% at 16/18 to −3.43% and +2.75%. Extending to 24/24 reduced right remaining light from 22.44% to 19.50% but increased total drift from +0.53% to +2.53% and indirect drift from +2.75% to +13.27%. Recheck this tradeoff before choosing a longer lifetime.

## Data and reproduction

December 19, 2026. GI `e35d6e26b7aac6bc3fb0bd365d19df6b0cb03007` with Denoiser `45f9893fd828b060ce977ba4302b301b6bf9d512`. Windows on AC, Chrome 159.0.8154.108 headless, 1920 × 1080, Node 24.13.1, pnpm 10.23.0. NVIDIA RTX 3060 Laptop driver 592.00 and Intel UHD Gen12LP driver 31.0.101.5333. Quality only. Pass 2 reverses variant order. Repetition measures run variability without independent seeds.

Use [PowerShell setup](COOLED.md) with the revisions above and a fresh AUDIT_OUTPUT for each command. The 44 captures comprise the following batches.

| Device | AUDIT_GATE | Repeats | Command or procedure | Results |
|---|---|---:|---|---|
| NVIDIA | wide | 2 | `node tools/audit/decay.mjs mixed bright` | [Paired RTX](windows-lifetimes/rtx-paired.csv) |
| NVIDIA | wideMotion | 2 | `node tools/audit/decay.mjs throw dark` | [Windows](windows-lifetimes/motion-windows.csv) · [Frames −1 to 3 and 53–62](windows-lifetimes/motion-frames.csv) · [Floor 94–96](windows-lifetimes/floor-94-96.csv) |
| NVIDIA | explicit queries | 1 | [Daylight comparison](LIFETIMES.md#replay-the-daylight-comparison) | [Windows](windows-lifetimes/shots-windows.csv) · [Frames](windows-lifetimes/shots-frames.csv) |
| Intel | wide | 1 | `node tools/audit/decay.mjs mixed` | [Paired Intel](windows-lifetimes/intel-paired.csv) |

Mixed uses background 0.02 and bright uses 0.10. In the paired CSVs, unprefixed columns are filtered. Rise and decay are the first of three consecutive frames beyond the paired midpoint. Dark drift compares the final 20 frames to the 40 before arrival and includes explicit direct light. Indirect drift excludes it. Remaining is the final paired change above baseline divided by the late lit change.

Reversal percentages use each frame’s own layer and patch mean. Absolute reversal and brightness means use native layer units. Quiet covers −50 through −1, launch 0–3 and active 0–119. Rolling starts identify the first of ten consecutive frames. The earlier lossless recording lacks the Emitter direct layer. Raw JSON, PNGs and the interactive replay remain local.
