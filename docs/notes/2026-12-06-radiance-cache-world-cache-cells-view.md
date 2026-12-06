## Radiance cache (measured lessons)

- **The world caches' cells can be seen in world space, through the `World-cache cells` debug view.** It is `RADIANCE_CACHE_DEBUG_VIEW.worldCacheCells`, an `image` entry in `debugViews`. The viewer shows it with `rcdebug=world-cache-cells`; C6's overlay and X2's `show cells` use it.
  - The hash grid has no single cell for a point, because its key holds the ray's direction bin and length. The view shows the fullest of every cell a ray could reach the point's front side through. SHaRC shows the point's own cell at its own level.
  - At the defaults, a Cornell box fills both caches' cells in a frame or two (cap 16 samples, `minSamples` 16), so the view is mostly red. A test that wants to see the fill grow has to raise what counts as full.
  - The hash grid's view does about 100 `FindCell`s a pixel; SHaRC's does one. Both took about 10 ms at 720p on the RTX 3060 (wall time, one run without the bench lock).
  - A floor at y = 0 lies on a cell boundary plane, so a cell grid drawn by `floor(p / size)` across the surface's own axis flickers with rounding. Draw edges along the surface's two axes only.

  Source: EX.1, #106 (`radiance-cache-cells`).
