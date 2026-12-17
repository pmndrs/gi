## 2026-12-17 · #263, PR #275 · read-only passes without atomics, timed and checked on the Mac · main session (Claude Opus 5.5)

Did: no code. The Mac timing PR #275's progress entry owed. `rc-split-sponza-timing` with arms `rebuilt | rebuilt, sun by shadow map | port | port, sun by shadow rays`, two rounds each, in the order main (`f0191d50`), PR (`9543d102`), PR, main, each in its own bench-lock hold. Then on the PR's branch `rc-split-math`, `-probes`, `-rays`, `-deposit`, `-merge`, `-shade`, `-solver`, `-technique`. Rows in `bench/results/split-rc-quiet-timings.csv` (`275/<main|pr275>/<run>/...`).
Verified: Apple M5 Pro (metal-3), headless Chrome 159.0.8154.107, nothing else on the GPU. All runs PASS, all 8 pages PASS. Every round of a branch agreed within 0.1 ms.
Not verified: the long `rc-split-bounce-*`, `-upscale` and `-gallery` pages on the PR (queued after this entry; see the PR's comments).
Numbers (back-to-back medians, ms, main → PR):
- shading 0.290-0.292 → 0.279-0.281 still, 0.262-0.263 → 0.250-0.254 walking; merge 0.264-0.268 → 0.255-0.257, 0.217-0.220 → 0.212-0.216; rays 0.107-0.113 → 0.100-0.105. Trace-deposit unchanged.
- Solver, traced sun: 4.85-4.86 → 4.80-4.83 still, 4.28-4.30 → 4.24-4.26 walking. With the shadow map: 3.78-3.80 → 3.74-3.75, 3.25-3.26 → 3.23-3.25. The port: 3.75-3.77 still, 3.42-3.46 walking, the same on both branches.
- So Metal gains a little (shading −3.5%, merge −4%, rays −6%) and loses nothing. With the shadow map our solver is now level with the port standing still and 0.2 ms ahead walking.
Next: the Intel row of #263 (Windows).
