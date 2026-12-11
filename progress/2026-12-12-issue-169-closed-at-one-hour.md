## 2026-12-12 · #169 · second RTX piece, then the issue closed at the one-hour rule · Windows run (Opus 5.5)

Did: no code. After `2026-12-12-issue-169-rtx-suite-partial.md` (59 of 128 RTX pages, all PASS), one more piece ran on the RTX: the 16 radiance-cache pages the first run didn't reach (`--timeout 2400000`). It was stopped by hand after 55 minutes on Dennis's call: timing and correctness passes on this laptop stop at about an hour, and a page that needs much longer is a page design problem, not something to wait for.
Verified (RTX 3060 Laptop `nvidia/ampere`, Chrome 158 headless, D3D12, main plus PR 257's commits): 12 more pages PASS, none failed:
- `radiance-cache-probe-mask` 10.3 s: PASS. It failed on 2026-12-06 ("buffers mapped during frames"), as did `radiance-cache-depth-motion` (PASS in the first piece), so both of that run's failures are fixed (PR 230).
- `radiance-cache-overflow` 291 s, `-probes` 6.7 s, `-scenes` 67 s, `-ssgi-cost` 15 s, `-stability` 867 s, `-stability-sharc` 820 s, `-surface-light` 9.6 s, `-switch-off` 174 s, `-temporal` 134 s, `-three` 36 s, `-trees-building` 4.4 s.
Not verified: `radiance-cache-neural-tail` (no line in the log; it was first in the piece), `-viewer`, `-world-cache`, `-world-cache-sharc`, about 55 pages after `radiance-cache-*`, and every page on the Intel UHD. Not run on purpose.
Totals: 71 of 128 RTX pages run today, 71 PASS, 0 FAIL.
Next: (1) Pages that take many minutes (`radiance-cache-change-noise` 1039 s, `-stability` 867 s, `-stability-sharc` 820 s, `-ddgi-bounce` 493 s) should get a short default and keep the long form behind a setting; a full suite that can't finish in an hour on the RTX isn't usable here. (2) Intel: run only the pages for a change that touches Intel, by filter, not the suite.
