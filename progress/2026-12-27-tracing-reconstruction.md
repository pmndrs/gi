## 2026-12-27 · GI-QUAL-900 and 1000 · Denoising and display costs · Codex

- Added [the decision and protocol](../docs/notes/2026-12-27-tracing-reconstruction.md) and [per-run measurements](../bench/results/gi-qual-reconstruction.csv).
- Verified 57 pages, 70 rows and 2,052 frame records on Apple Metal 3, Chrome 159. The primary display comparisons use alternating launch order over three seeds.
- V2 with 720p input improved median whole-frame time by 17% in Sponza and 20% in Bistro. Bistro Hybrid's frame time increased by 9%.
- The full-resolution image filter added 166.11 MiB to TR. Explicit resets removed stale point lighting but reduced thin-emitter stability.
- Final RGB differences use thumbnails of the composite. Recheck V2 at full display resolution and on a second adapter. No production change.
