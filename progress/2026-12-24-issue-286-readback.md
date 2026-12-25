## 2026-12-24 · #286 · Lost camera verdicts

- Did — Invalidate history on a current failed map. Keep older epochs inert and measured cuts separate from conservative resets. Detection stays opt-in.
- Verified — Local TypeScript, scoped lint, cache and Three tests, and the radiance-cache-cut WebGPU page on Apple M5 Pro.
- Not verified — A real device loss, display latency and a second adapter. Mapping failures and delays were injected in host tests.
- Numbers — 513 passed, 1 skipped. A 35-submission backlog stayed bounded and required one conservative reset.
- Next — Track hardware latency separately from the draw that consumes the result.
