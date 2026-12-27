## 2026-12-27 · GI-QUAL-100 · Check mixed emitters and light retirement · Codex

- Added [the fixture interpretation](../docs/notes/2026-12-27-radiance-cache-furnace-controls.md) and [control rows](../bench/results/gi-qual-controls.csv). No runtime changes.
- Verified analytic furnace energy, positive lit controls, zero reference after shutoff and the two wall extents on Apple Metal 3, Chrome 159.
- The hash grid lost half the furnace energy even without denoising. SHaRC ended within 2% but retained 47% after shutoff in the late window.
- Single-seed checks on one adapter. Investigate reflected continuation for mixed emitters and check dark recovery independently.
