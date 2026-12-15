# Split RC: adaptive level of detail needs no readback (2026-12-11, M5 Pro)

- The Three.js port's `adaptiveLOD` reads the probe counters back every frame and moves a bias on the CPU. Ours (`adaptiveLevels`) moves it on the GPU: one word of the probe storage, set by the first thread of `clearTables` from last frame's counters, read by every later pass of the frame. No buffer, binding or pass added.
- Sponza, 1280 × 720, a pool of 8,192 first-cascade probes: off, 31,753 cells get no probe and 8.9% of pixels no light; on, none are left out, at probes 2.57 × larger. At the default 32,768 the pool sits at 77% and not 96%, with probes 1.16 × larger.
- Not in the paper (fixed levels). The port's comment credits an adaptive bias written for Chandra; our audit of Chandra's source does not mention one.
- Measured on a still view only.
