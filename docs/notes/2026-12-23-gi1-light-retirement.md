## Distinguishing old indirect light from new stale deposits

**A cell reset can succeed while new paths keep depositing obsolete light.** This affects the second bounce in the [GI-1 grid](../internal/design/radiance-cache.md). Use a neutral closed fixture with two independent downward lights, pure red and green. Leave blue unlit. Disable feedback and the neural tail. Keep per-hit shading, both bounces and the original one-frame deposit delay.

1. Warm both lights. Before turning red off, copy the red component of stored indirect light and its pending quantized scratch into blue. Leave counts and the direct field unchanged. Use the correct scratch stride for the branch under test.
2. Verify a separate untagged control stays blue-free. For each resolved non-bypass probe, record tile ownership, the two selected mip values and their counts. Exclude changed owners and distinguish absent support from a measured zero. Reconstruct the final RGB before attributing any error.
3. On the ceiling, indirect blue follows inherited red. Later indirect red minus that inherited contribution measures deposits made after the switch. With this fixture the direct field can never supply blue. This diagnostic relies on that property.
4. Keep green lit, restore red and repeat in a partitioned room with a blocked strip. Compare the first relit draw as well as the settled result. Record spatial variation and the unmodified room's response.

A development experiment kept the individual second hit's direct sample during a change. It reduced residual red but raised spatial noise and slowed early recovery. Keep the estimator experimental. The diagnostic is described here for reproduction and has no production shader hook. See the [observations](../../progress/2026-12-23-gi1-audit.md).
