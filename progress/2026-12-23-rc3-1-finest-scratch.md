## 2026-12-23 · RC3.1 · Finest-level scratch · Codex

- Store four update words per finest cell in each layer. All 85 value records per tile remain available to the filter. Update the pending-deposit test added by #284 to use the new stride.
- Full capacity saves 168 MiB with two bounces and 84 MiB with one. The two new storage assertions failed on the old layout.
- Chrome 159 on Apple Metal 3 passed the hash-grid, world-cache and quick cell-shading pages with the same cache edits in a combined build.
- In a separate 1080p comparison with 4,096 × 64 slots, all 2,948,875 sampled grid resolves had support. The six measured draws had no refused inserts. The largest RGB block RMSE was 0.0058.
- This measures buffer sizes. Frame cost, moving-camera quality and coverage on other adapters remain open. The SHaRC sibling selected by the world-cache filter lacked a local Sponza asset.
