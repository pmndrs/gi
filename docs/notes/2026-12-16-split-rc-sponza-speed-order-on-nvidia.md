## Split RC (measured)

- **On the RTX 3060 (D3D12) the rebuilt Split RC solver costs about twice the Three.js port's on example 11's Sponza, like for like; on the Mac they are level.** Source: #263, `rc-split-sponza-timing`, 2026-12-16, RTX 3060 Laptop, driver 592.00, Chrome headless.

  The laptop throttled every run (SM clock 307 to 480 MHz), so the milliseconds are not usable. What holds at any clock is each arm's solver time divided by the rest of its own frame (G-buffer, shadow map, upscaler): within about 10% over 20 readings.

  | Solver over rest of frame (still / walking) | RTX 3060 | M5 Pro (2026-12-15) |
  | --- | --- | --- |
  | Port, its shadow map | 3.1 / 3.1 | 2.8 / 2.9 |
  | Port, shadow rays | 4.6 / 4.1 | 4.0 / 3.9 |
  | Ours, shadow map | 6.9 / 6.6 | 2.9 / 2.5 |
  | Ours, shadow rays (default) | 8.4 / 7.6 | 3.8 / 3.5 |

  The rest of the frame costs both solvers the same on the Mac (1.32 against 1.33 ms), so if it does on the RTX too, ours is 2.2 times the port's with the map and 1.8 times with shadow rays. The port's ratios hardly move between the machines; ours more than double. Our two fused trace-deposit passes are about 63% of our solver on the RTX.

  **Where the gap is (bisect, 2026-12-17).** Not in tracing: timed beside the port kernel by kernel, our two trace passes are about 1.2 times the port's two, as on the Mac. Not the walk's loop counters: `@pmndrs/bvh` 0.1.3 bounds its loops with constants, and Dawn's `disable_robustness` changed nothing. It is our small passes: shading about 11 times the port's `Irradiance` (Mac 2.4), merge about 2 times its `Merge` kernels (Mac 0.8), probes and history 2 to 3 times their Mac share. Computing shading's cosine weights in place of the 1,152-entry `const` table cut shading by about 20% on the RTX only, so the table is a small part.

  **Cause: `atomicLoad` is a read-modify-write on D3D12.** HLSL has no atomic load, so Dawn writes WGSL's `atomicLoad` as `InterlockedOr(address, 0)`. The probe storage is one `array<atomic<u32>>`, and the hash lookup reads it that way at every step. In `shadePixels` thousands of pixels look up the same few probes, so they queue on the same words. Declared as plain `u32` in the two passes that only read it, shading went from 3.4 to 1.6 ms and the merge from 2.1 to 0.55 ms; the whole frame went from about 1.45 to 1.25 times the port's. Metal reads atomics plainly and does not show it. On D3D12, read hot shared words without atomics wherever no thread of the dispatch writes them. Fixed for the shading, merge and ray passes the same day (`SplitRcProbes.readingShaderHead`): whole frame 25.3 to 21.6 ms still, 1.25 times the port's; tracing, which also writes the storage, still reads it atomically. Small private arrays (`alloca` in the DXIL) were not the problem here: removing them changed nothing.

  **Measuring.** Solver over rest of frame overstates the gap to the port, whose rest of the frame is longer than ours (4.2 against 3.1 ms at steady clocks). Use milliseconds from one run when the port's frame reads the same in every run.

- **The sun from the shadow map moves the picture the same on Windows as on the Mac.** Bounce light alone, levels of 255: +0.19 to +0.48 (Mac +0.2 to +0.6); with traced edges inside the floor of two traced runs. Bounce light at the middle, port over ours: 0.95 to 1.02 (Mac 0.96 to 1.03).

- **Tooling.** In Git Bash, `PAGES_BASE=/gi/ pnpm examples:build` builds a site whose base is `/Program Files/Git/gi/` (MSYS turns the leading `/` into a Windows path), and every Sponza page then fails with "RC demo did not initialize" and a 404. `MSYS_NO_PATHCONV=1` breaks pnpm's own launcher there. Build from PowerShell: `$env:PAGES_BASE = '/gi/'; pnpm examples:build`. And `rc-split-sponza-timing` with four arms does not finish on the Intel UHD within 25 minutes; it reports only at the end, so a timeout leaves nothing.
