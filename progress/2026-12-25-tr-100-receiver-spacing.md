## 2026-12-25 · TR-100 · Adaptive path depth and receiver spacing · Codex

- Recorded the [method and decision](../docs/notes/2026-12-25-traced-receivers.md) and [per-run measurements](../bench/results/tr100.csv). The renderer stays in its experimental worktree.
- Verified 37 successful WebGPU pages on Apple Metal 3 with Chrome 159.0.8154.113 at 1920 × 1080. Validation covered 109 results including 15 historical controls, 2,768 new frame records, reference matching, solver bytes and zero grid work. One grouped timeout was excluded and repeated as separate pages.
- The 20 px adaptive policy passed in Breakfast Room. Faster candidates missed both the motion and reveal targets in Sponza and Bistro. The 18-segment control is preserved.
- Other devices, lighting changes and total renderer memory remain untested.
- Next, test receiver placement at fixed tracing budget against the 12 px partial second-segment control.
