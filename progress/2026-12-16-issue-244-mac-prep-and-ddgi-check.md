## 2026-12-16 · #244 · merged statics: DDGI's picture checked, the Mac's costs measured · implementer (Opus 5.5)

Did:
- New manual page `tools/gpu/pages/ddgi-merged-statics` (+ `compare.ts`, unit tested). It runs DDGI through the three adapter with the lever off, then on, from the same platform frame, so both use the same ray rotations. At each camera bookmark it renders the engine-free test view twice, a paused frame apart. It does that once after 200 frames of 4,096 probes, and again after a static object moves 0.25 m (world space) and 100 more frames. Static marking is now shared with `trace-merged-statics-cost` (`three-shared/single-use-statics.ts`, unit tested).
- Its first run failed. The cause was the page, not merging. Transparent surfaces are traced with stochastic alpha, hashed from the instance and the triangle (`giMaterialStochasticValue`), and merging renumbers both, so each such pixel is a fresh draw. The failing share of "hits elsewhere" (up to 9.3%) matched the instanced mode against itself one frame later (9.3%). Sampled pixels hit a curtain or the wall 2 cm behind it, nowhere near the moved column. The fix: per-pixel shares are now judged against the instanced mode's own draw-to-draw change (`NOISE_FACTOR` 1.2, plus `HIT_SLACK` 0.2% and `IMAGE_SLACK` 1% of pixels; the reasons and measured spreads are in the file). The image means are still held within 1%.
- Appended the Mac cost holds m1 (Sponza) and m2 (Bistro interior) to `bench/results/trace-levers.csv` (README updated). Added a note: `docs/notes/2026-12-17-tracing-merged-statics-stochastic-and-mac-costs.md`.

Verified:
- Apple M5 Pro (metal-3), headless Chrome 159, through the bench lock: `ddgi-merged-statics` PASS on Sponza and Bistro interior. Merged against instanced came to 0.96-1.08 times the instanced draw-to-draw share of hits elsewhere. The image means agree within 0.41%.
- Deliberate break, reverted: curtain_01 shifted 10 cm in merged mode only. The page FAILED with 6.4% hits elsewhere against 1.9% draw to draw. Shifting a median-sized mesh no camera sees went unnoticed.
- `trace-oracle`, `tlas-oracle` and `trace-materials` with `VITE_GI_TRACE_LEVERS=merged-statics`: PASS on the M5 Pro (the coordinator's run).
- `pnpm typecheck`, `pnpm lint` and `pnpm test` clean.

Not verified:
- Bistro exterior.
- The viewer and X3 by hand.
- The Mac holds have no clock verdict: there is no nvidia-smi.
- On the Mac, the GPU span of a move frame reads 0, so only CPU and wall times are measured there.

Numbers (M5 Pro, holds m1 and m2, runs instanced, merged, merged, instanced). The two runs of each mode agree within about 5% on every line:

| | Sponza instanced | Sponza merged | Bistro int. instanced | Bistro int. merged |
| --- | --- | --- | --- | --- |
| First load, handover to ready | 260-261 ms | 331 ms | 193-194 ms | 199-200 ms |
| Main thread in that load | 160-161 ms | 222-223 ms | 115 ms | 153-154 ms |
| Static's move frame, wall / CPU | 0.7-0.9 / 0.2-0.7 ms | 70-74 / 34-39 ms | 1.4-1.6 / 0.7-1.3 ms | 13.4-14.3 / 12-13 ms |
| Extra time until the group's tree is switched (1 frame later) | 0 | 80-92 ms | 0-0.2 ms | 14-17 ms |
| New GPU buffers in the move frame | 0 | 1,554 MB | 0 | 285 MB |
| Arrays the trees keep (CPU) | 0 | 81.8 + 169.4 = 251 MB | 0 | 16 + 34 = 50 MB |
| `ddgi/trace`, 1,024 probes (median) | 1.58-1.61 ms | 1.16-1.18 ms | 1.92 ms | 1.56 ms |
| `ddgi/gi-direct` (median) | 0.48 ms | 0.28 ms | 1.94-2.01 ms | 1.46-1.47 ms |

- The page heap: before the measured handover, merged was 251 MB (Sponza) and 50 MB (Bistro) above instanced. That is the trees' arrays, held by the disposed cold platform that stays reachable. `heap_delta_mb` is not comparable between the modes on the Mac (see the note).
- Against the RTX 3060 Laptop (#251, VALID holds): the move frame is about half as long on the Mac (RTX: 121-161 ms Sponza, 27-41 ms Bistro). The extra load time is smaller on the Mac (+70 ms against +60-180 ms on Sponza). The DDGI speed-up is the same on both: trace about 1.4x on Sponza and 1.2x on Bistro, gi-direct about 1.7x and 1.35-1.45x.

**Recommendation (Dennis decides):** keep `mergedStatics` off by default, and document it as a switch for hosts whose static objects never move.
- On both GPUs it makes DDGI's passes 1.2-1.7x faster, and it gives the same picture (this page).
- But the first move, hide or show of any marked object stalls one frame: 70 ms on the M5 Pro and 120-200 ms on the RTX, on Sponza.
- That frame also asks for 1.55 GB of new GPU buffers at once, and the trees keep about 250 MB more CPU arrays on Sponza.
- Flip the default once a leave rebuilds only part of a group and reuses the build buffers.

Next:
- Bounded group rebuilds and reused build buffers (pmndrs/bvh).
- Why `FrameProbe`'s GPU span reads 0 on Metal.
- Why the measured merged run on the Mac adds only 15-19 MB of heap: its arrays may be shared with the disposed cold platform's.
- Bistro exterior on both pages (`VITE_MERGED_COST_SCENES` / `VITE_DDGI_MERGED_SCENES=bistro-exterior`).
- The cost page moves objects in local space (`position.y` += 0.05). A move's cost doesn't depend on its distance, so its numbers stand.
- An agent worktree on the Mac needs `assets/downloads` linked to the main checkout's.

Run on Windows afterwards (main session, 2026-12-17, branch at `4f13712e`, headless Chrome 158.0.8127.109, D3D12, driver 592.00): `ddgi-merged-statics`, a correctness run.
- RTX 3060 Laptop (`nvidia/ampere`, bench lock without the cool wait): PASS, 82 s. Merged against instanced: hits elsewhere 0.93-1.02 times the instanced mode's own draw-to-draw share (Sponza upper gallery 9.2% against 9.4%, colonnade 1.7-1.8%; Bistro interior bar 2.5-2.6%, dining room 0.4%); image means within 0.33%. The moved object (`column_2ndfloor_17_3`) left its group (one regroup, 447 meshes still merged).
- Intel UHD (`intel/gen-12lp`, no lock): PASS, 359 s. Hits elsewhere 0.94-1.03 times draw to draw; image means within 0.59%.
- So the picture holds on all three GPUs.
Not run: the cost holds (`trace-merged-statics-cost`) on the RTX. Its VALID holds from #251 (move frame 121-161 ms on Sponza, 27-41 ms Bistro interior) measure the same code path this branch leaves untouched, and the card was held at 780 MHz all day, so a new hold would have measured a capped clock. Owed only if the 1.55 GB move frame's time on a cool, full-clock card is wanted. The recommendation to keep `mergedStatics` off stands.
