## 2026-12-24 · GI-1 · Two-room light response

- Did — Add a [GPU regression](../tools/gpu/pages/radiance-cache-light-response/README.md) for independent source changes, dimming, blackout and restoration on the ordinary two-bounce grid. Pair it with the existing world-cache slab control.
- Verified — Chrome on Apple M5 Pro at 1280×720, development run on 8c1da217. TypeScript, scoped lint and 510 cache and Three tests passed with one skip. The initial page recorded 20 rows with positive first and second counts, positive resolves and no refused inserts.
- Numbers — Warm indirect red averaged 0.764. With only B active the first draw was 0.761 and draw 32 was 0.339 against 0.307 from the path reference. After blackout draw 32 was 0.023 and after restoration draw 96 was 0.755.
- Limits — Use late bounds for positive power and blackout. Keep the first draws diagnostic. Means do not establish per-pixel quality, presentation time or cross-adapter behavior.
- Next — Use the same inputs to test source retirement in #294. Keep the isolated-lamp experiment separate.
