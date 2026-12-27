## 2026-12-27 · GI-QUAL-500 · Compare receiver coverage and swept reuse · Codex

- Added the [qualification note](../docs/notes/2026-12-27-tracing-receiver-coverage.md) and [per-run scorecard](../bench/results/gi-qual-scorecard.csv). Fixture controls are in [#304](https://github.com/pmndrs/gi/pull/304).
- Checked 96 diagnostic and comparison pages, 264 rows and 6,588 trace frames on Apple Metal 3, Chrome 159. Seven overlaps exactly reproduced the checked TR-200 metrics.
- TR used 0.95 MiB. Full Hybrid covered the missed room crop. Hits only improved Sponza reveals. Neither Hybrid preset met 12 ms in Bistro.
- No general winner. One GPU, incomplete whole-frame memory accounting and suspect small-scene cache timings limit the comparison.
- Keep production unchanged. Check geometric support and ordinary thin-source sampling before adding reconstruction stages.
