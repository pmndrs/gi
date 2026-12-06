## 2026-12-06

- **Both halves of #19 are won't-do: DV-10 (normal maps at ray hits) and DV-11 (blending in place in the atlas)** (#19, Dennis, 2026-12-06, approving the recommendation).
  - *DV-10:* it goes against the scene contract's "Normal maps are deliberately not supported: their detail is far below probe resolution" (`packages/core/src/platform/contract/scene.ts:44`). The expected gain on diffuse GI is small, the cost is tangents in the scene copy plus a normal layer in the texture store, and the untextured Cycles references use no normal maps, so no gap has been measured.
  - *DV-11:* it needs `texture-formats-tier2` for read-write `rgba16float`, so the scratch buffer and the `ddgi/write` pass would stay as the fallback. That is two GPU paths for one feature, which the one-declared-fallback rule forbids (DECISIONS 2026-11-09, "Subgroups first: what 'fallback' means"). The gain would be one dispatch and a little memory.
  - *Revisit when:* `texture-formats-tier2` is part of core WebGPU, or a Cycles reference rendered with normal maps on shows a real gap.
