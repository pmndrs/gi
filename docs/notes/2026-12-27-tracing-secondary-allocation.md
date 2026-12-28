# Traced Receivers · History resets, sampling cost and qualification

[Per-run data](../../bench/results/gi-qual-allocation.csv) · [Adaptive pairing](https://github.com/pmndrs/gi/pull/310) · [Preserved controls](https://github.com/pmndrs/gi/pull/309)

## GI-QUAL-1800 · Why did different histories produce identical stopped frames?

The receiver path skips world-grid work, yet its inherited Hybrid schedule still advanced the completed order count. Every scheduled continuation could mark the receiver history invalid. Recording the exact tag sent to the receiver shader showed six consecutive invalidations immediately after the 12-step mesh move. All six frames skipped valid previous-site reuse with zero world-grid integration. This affects the experimental path and warrants an explicit regression test. It does not establish a defect in Split RC or V2.

The matched control keeps the same adaptive placement, ray budget, four secondary light samples per vertex and three-measurement limit on history during geometry edits. `shortMesh` retains the old schedule. `carryMesh` disables it during the entire run, including warm-up. The first six held frames are the six immediately following the final change. Late error averages the next six. Motion samples use steps 1, 3, 6, 9 and 12. All errors are normalized block errors. These trials use no external denoiser, upscaler or world grid.

| Fixture and policy | Grid resets after stop | Moving | First held | First six held | Late |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strip, shortMesh | 6 | 34.66% | 47.94% | 49.02% | 39.84% |
| Strip, carryMesh | 0 | 34.42% | 36.16% | 35.32% | 34.41% |
| Slats, shortMesh | 6 | 36.77% | 43.78% | 42.94% | 29.01% |
| Slats, carryMesh | 0 | 36.37% | 34.51% | 31.18% | 30.34% |
| Slats, carryLocal | 0 | 36.67% | 31.79% | 29.13% | 29.38% |

All five observed 12 short-history edit tags. For carryLocal the local RGB change additionally attenuates the history as in [#310](https://github.com/pmndrs/gi/pull/310). Restricting short history to explicitly emitting regions (`classMesh`) matched carryMesh on the strip. Removing the old scheduler consistently helped early recovery. The final six frames on slats show a small regression with carryMesh, so the late result depends on the fixture.

### Which secondary hits warrant extra shadow samples?

The primary estimator uses stratified power sampling in all arms. At each secondary vertex, oneMesh takes one area sample. earlyMesh takes four on the first secondary vertex only. nearMesh takes four if squared distance to the world-space emitter bounds is below four times the total emitter area, and one elsewhere. carryMesh always takes four. The near rule adds one 64-byte uniform record outside the probability table. A large empty space between distant lights still falls inside their common bounds.

| Motion error | One | First secondary | Near bounds | Always four |
| --- | ---: | ---: | ---: | ---: |
| 32-triangle strip, seed 7 | 41.37% | 37.92% | 34.42% | 34.42% |
| Slatted strip, seed 14 | 39.14% | 37.48% | 36.37% | 36.37% |
| 34 triangles, two colors, seed 19 | 34.43% | 32.63% | 30.85% | 30.83% |

The near rule tracked four samples closely. On the two-color page the respective sustained medians were 4.92, 4.89, 5.16 and 4.82 ms. Timing excludes CPU table construction. No reliable speed advantage emerged. The 23.29 s strip page had unusually high medians of 22–28 ms for the three alternative strategies. Keep those values visible for diagnosis and exclude that page from performance comparisons. Even identical strip outputs on another page had very different times. More repetitions and direct counters of visibility rays are needed before promoting a sampling policy.

## GI-QUAL-1900 · Stress the combination

`joint` uses adaptive pairing at 20 px, disables the inherited schedule and retains short matched history only when every dirty region is marked emissive and there is no ordinary light or global edit. Explicit lamps, mixed changes and blockers take the hard reset path. `jointSlow` also uses the earlier smoothing option. `jointMesh` adds the near-bounds estimator on complete mesh lists and `otherMesh` changes the receiver random stream while keeping the external reference fixed. Ordinary camera runs use hit emission. They do not test a textured-emitter table.

| Edit | Short history for geometry | Emissive changes only |
| --- | ---: | ---: |
| Door, initial | 7.16% | 4.89% |
| Door, next six | 5.67% | 3.81% |
| Door, late | 4.86% | 3.85% |

The classified path reset on the door and all 12 sliding lamp frames. Lamp motion error was 7.09%. Both slatted mesh runs retained short history on all 12 steps. Motion error was 36.37% on the original stream and 37.09% on the alternate stream. That difference is larger than the gap between the near rule and four samples on the original stream. The sealed mesh test measured zero far-side energy for five frames at 1× and 4× extent with lit-side means of 1.398.

The room reversal and cut measured 3.31% motion, 13.23% reveal and 1.31% early stopped variation. With jointSlow these were 3.33%, 13.31% and 1.05%. The first eight stopped frames define early variation. The cut retained the standard extra batch. Both variants traced 205,824 primary rays across the four audited frames, including a second batch on 5,136 live tiles. This is a per-cut work spike even though the storage budget is unchanged.

## GI-QUAL-2000 · Held-out routes

The combined rule was evaluated on the alternate seed-10 routes after choosing the policy. These routes have prior control results. No settings were fitted on the new alternate runs. TR-200 uses 995,696 bytes and joint uses 1,991,024 bytes. Both fit 4 MiB. The GPU columns are individual run medians excluding the first moving frame.

| Scene | TR-200 motion | Joint motion | TR-200 reveal | Joint reveal | TR-200 ms | Joint ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Breakfast Room | 3.78% | 2.98% | 15.10% | 15.21% | 7.56 | 6.29 |
| Sponza | 13.55% | 12.60% | 60.95% | 56.73% | 3.81 | 3.97 |
| Bistro Interior | 15.85% | 13.69% | 31.86% | 31.28% | 7.91 | 8.49 |

The three motion scores improved. Room reveal slightly worsened, and both larger scenes took longer in these runs. On the same alternate routes the fixed balanced pair in #309 had motion error of 12.60% in Sponza and 13.93% in Bistro. Most of the improvement over TR-200 is already available from the second site. The CMP.62 V2 snapshot still led the alternate Sponza test at 7.56% motion and 38.53% reveal.

At reference seed 19 the endpoint crop had 65 zero samples out of 982 matched pixels on both receiver streams. With the default stream, joint measured 17.75% error versus 77.06% for TR-200. Changing only the receiver draws gave 18.90% versus 73.86%. The fixed balanced pair had 16.67% and 19.03%. The evidence supports the coverage gain and leaves the best split policy unresolved.

## Decision

Keep TR-200 as a control. For the standalone candidate, separate receiver invalidation from the unused grid schedule, reset on explicit lamps and ordinary blockers, and retain short history on known emitter motion. Apply this classification only where the edit stream reliably identifies emitting geometry. A transition to non-emitting must remain eligible for a full reset. Keep four-sample secondary lighting as the complete-list reference until a selective rule demonstrates a repeatable time benefit. The bandwidth and filter costs of two receiver columns remain even when they share an estimate.

The next decision should focus on Sponza disocclusions and early history quality. Test whether a second site has matching neighbors before giving it half the rays, and measure newly visible surfaces separately from existing ones. Preserve the room crop and seal as regression checks. No change to a production preset is proposed.

## Measurement details

Apple Metal 3, Chrome 159.0.8154.113, native 1920 × 1080. The 128 × 72 distributed screen grid uses matched linear irradiance at frames 8, 16, 24 and 32 after a 64-frame warm-up with 128 reference paths to depth 24. The room crop uses the 128 × 72 contiguous center region at frame 32 only. The Bistro alternate reference is cached from the prior protocol. Fixtures use 12 bounces, 512 reference paths for lamp and door tests, 2,048 for moving mesh emission and 128 for the wall. The 4 cm × 2 m strip moves 6 mm on the thin test or 80 cm on travel. Seeds vary the external reference and material sampling. `otherMesh` and `jointAlt` also change the receiver draw stream using the fixed XOR from #309. The new CSV uses fractions, bytes and GPU microseconds. `shortMeshRecheck` denotes the instrumented repeat of the earlier shortMesh control. The additional gridResets and localEdits count shader invalidation modes. The resets column refers only to the optional external filter, which was off. Revisions identify local experimental commits. The PR carries research only.

This part includes 14 pages, 30 rows and 848 timed frames. The median page took 8.80 s. Each launch released the shared lock before the 12-second handoff gap.
