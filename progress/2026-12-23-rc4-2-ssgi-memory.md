## 2026-12-23 · RC4.2 · Resident SSGI memory · Codex

- Include the screen-space GI owner in the cache technique total while its buffers exist. Pausing sampling retains them.
- The regression in `packages/cache/src/ssgi-memory.test.ts` covers preparation, active sampling, pause and release using a stand-in owner.
- On Chrome 159 with Apple Metal 3, a combined development build reported 132,710,800 additional bytes with SSGI at 1920 × 1080. That matches eight RGBA16Float textures and 400 uniform bytes.
- This changes reporting only. Driver allocation overhead and process residency were outside the measurement.
