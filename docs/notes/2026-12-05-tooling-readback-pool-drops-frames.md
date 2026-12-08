## Tooling and environment

- **A per-frame readback through a small pool of mapped buffers drops frames when the map takes longer than the pool:** C4's chart had 6 buffers, and in dark-room after a switch-off (RTX 3060 Laptop, headless Chrome, about 30 GI frames a second) only 395 of 450 frames got a reading. Its settle reading (`framesToSettle`) counts only from the last gap and needs 10 frames after it, so it showed "settling…" for good. With 16 buffers, no frame went without a reading. Source: #111.
