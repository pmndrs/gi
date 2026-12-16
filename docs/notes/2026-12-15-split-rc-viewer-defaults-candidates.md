## Split RC (measured)

- **A wide blend between levels with levels that coarsen when the pool fills cuts flicker and the error in motion at no cost in time; it costs a little sharpness.** Source: GOALS step 3, `viewer-split-rc-budget`, `viewer-split-rc-motion`, `viewer-split-rc-accuracy`, 2026-12-15, M5 Pro (metal-3), headless Chrome, 1280 x 720, the viewer's own code. No default changed.

  **The settings compared.** *Today:* the viewer's defaults (blend 1.1, finest level to 4 m, one ray per 4 x 4 pixels). *Wide blend:* `splitblend=2&splitadaptive=1`. *Demo-like:* `splitblend=2&splitreach=2`, probes twice the size from 2 m on, as the Three.js demo sizes them.

  **Standing still** (Sponza, then Bistro's street):

  | | Solver | Flicker | First cascade's pool | Cells with no probe |
  | --- | --- | --- | --- | --- |
  | Today | 8.9, 13.5 ms | 1.03%, 0.83% | 96%, 100% full | 0, 37 |
  | Blend 2 alone | 9.2, 12.8 ms | 0.80%, 0.73% | full | 1,136, 2,837 (the street 7% darker) |
  | Wide blend | 8.9, 13.6 ms | 0.71%, 0.61% | 75%, 81% | 0, 0 (probes 1.27 and 1.22 times larger) |
  | Demo-like | 8.1, 12.7 ms | 0.53%, 0.45% | 32%, 35% | 0, 0 |

  So a wide blend needs more probes than the pool has, and must come with the coarsening levels or a shorter reach. One ray per 2 x 2 pixels halves the flicker of any row and takes 2.2 to 2.5 times as long.

  **Moving** (a walk down Sponza's courtyard, the fly down Bistro's street; a pixel's error against the same pose once settled, mean of six moments):

  | | No upscaler: error, solver | Upscaler at Performance: error, solver |
  | --- | --- | --- |
  | Today | 5.0%, 4.0%; 6.7, 10.5 ms | 14.6%, 13.0%; 3.4, 4.6 ms |
  | Wide blend | 3.7%, 2.4%; 6.7, 10.6 ms | 8.4%, 7.8%; 4.7, 4.6 ms |
  | Demo-like | 3.9%, 2.3%; 5.9, 9.8 ms | not run |
  | Wide blend, a ray per 2 x 2 | not run | 6.1%, 5.1%; 6.3, 10.2 ms |
  | Demo-like, a ray per 2 x 2 | not run | 6.3%, 4.8%; 5.5, 9.5 ms |

  Under the upscaler a still picture already differs from its average by 4 to 7% a pixel (the jitter), so 6% moving is near the floor. Sponza's 4.7 ms under the upscaler with the wide blend, against 3.4 ms today, is one run and not explained; the street shows no such rise.

  **Against the path tracer** (15 views, settled; mean over the views):

  | | Brightness off by | Error of 8 x 8 blocks | Worst 5% of blocks |
  | --- | --- | --- | --- |
  | Today | 4.8% | 11.8% | 38.7% |
  | Wide blend | 5.0% | 12.3% | 41.8% |
  | Demo-like | 5.3% | 13.6% | 52.8% |

  Larger probes blur corners and small shadows: on Sponza's floor view the worst blocks go from 22% to 33% (wide blend) and 50% (demo-like).

  **Not measured:** anything by eye; Windows; the wide blend without the upscaler at a ray per 2 x 2 in motion; Bistro's interior in motion. Each motion figure is one run.

  **To look:** `pnpm dev`, then the viewer with `?scene=sponza&technique=split-rc&motion=courtyard-walk`, and the same link with `&splitblend=2&splitadaptive=1` added. `&upscale=performance` adds the upscaler; `scene=bistro-exterior&motion=fly-through` is the street.
