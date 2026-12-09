## Split Radiance Cascades

- **Most of what 128 first-cascade directions gained in the dark views came from their longer first interval, not their finer angles.** The first cascade's ray length is tied to its direction count (`intervalScale()`, Eq. 3: 1.6 spacings for 32 directions, 3.2 for 128), so the 2026-12-08 arm with 128 directions changed both. Taken apart on `viewer-split-rc-accuracy` (Apple M5 Pro, Chrome 158 headless, source patched per run, bias against the page's path tracer, DDGI and the radiance cache left out):

  | Arm | Cornell point `front` | Cornell panel `front` | two-room `lit-room` | two-room dark room |
  | --- | --- | --- | --- | --- |
  | today (32 directions, 1.6 spacings) | -6.5% | -12.5% | -6.0% | -16.4% |
  | 128 directions, 1.6 spacings (angles only) | -5.4% | -9.2% | -4.3% | -13.4% |
  | 32 directions, 3.2 spacings (length only) | +2.1% | +0.9% | -3.7% | -9.8% |
  | 32 directions, 0.8 spacings | -5.2% | -8.6% | -8.0% | -15.9% |
  | 128 directions, 3.2 spacings (2026-12-08, before the page's sliver fix) | +1.5% | -5.8% | -2.0% | -6.4% |

  - A repeat of `today` and of the length-only arm agreed within 1 point on every view.
  - Finer angles alone are worth 1 to 3 points, for four times the history. What they do is even the walls out: in the Cornell point view the side walls go from -12.8% to -8.1%, the floor from -5.1% to -0.7% and the back wall from +3.8% to +0.3%.
  - The longer interval alone is worth 2 to 13 points of the mean, but it is not a clean gain. The Cornell back wall goes from +3.8% to +14.3% (point) and from +3.2% to +17.1% (panel) while the side walls stay 5 to 10% low. The ceiling under the panel goes from -37.5% to -7.1%.
  - Halving the interval does not simply darken: the Cornell views read brighter (floor +1 to +3%, back wall +5 to +8%) and two-room's lit room 2 points darker.
  - With the bounce off (`splitbounce=0`), against paths of one ray: today's first gather is -1.1 / -3.1 / -4.4 / -3.9% on the four views and the doubled interval's +3.5 / +3.0 / -3.5 / -3.6%. So in the Cornell views about half of the lift is the first gather reading too bright, and in two-room nearly all of it is in the bounce: the second-bounce probes keep more of the bounced light when their intervals are longer.
  - So the picture depends strongly on where the first cascade hands over to the second, in a way the paper's rule for that length does not predict. That hand-over is the next thing to look at, ahead of anything that refines the angles.
  - Rows: `directions/<arm>/` in `bench/results/split-rc-bounce-source.csv`.
- **A light-weighted mean direction kept per first-cascade direction makes the cosine sum exact at a surface's own normal.** The cosine to a normal n is n · ω, linear in the direction ω, so for a patch in front of the surface ∫ L (n · ω) dω = n · ∫ L ω dω whatever the light does inside the patch. A direction that keeps the light's mean direction d beside its mean light L can be counted at max(n · d, 0) times the share of its patch in front of the surface, in place of the cosine at the patch's centre.
  - CPU, one probe, a 12° cone light (`direction-moment.test.ts` in `packages/radiance-cascades/src/`): at the normal it reads 1.000 at every angle and every normal tried, the horizon included, where today's centre cosine reads head-on light at an axis normal at 0.82. Worked out from the four next-cascade directions inside each patch it reads 0.95, as 128 directions do (0.94).
  - Through the 6 × 6 irradiance map the gain is capped by the map. At slanted normals every reading is about 8% low on head-on narrow light, 128 directions included (0.92, 0.91; today 0.88). Even light read with a mean direction is up to 7% off through the map, because a texel reads light that was gathered in front of another normal; today's reading is exact there because it divides by the weights it sums with.
  - Not built on the GPU. It can buy at most what finer angles buy, which the table above puts at 1 to 3 points, and through the map less. It would cost three more values per first-cascade direction in the merged light (about 24 MiB at 32-bit).
  - The 8% the map loses at slanted normals is a finding for the irradiance map's own issue (pmndrs/gi#149).
