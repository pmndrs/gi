# 2026-12-11 · SRC.5 · Dennis's eye test, ours against the Three.js port (GOALS step 1)

**Did.** Dennis ran the eye test guide on example 11's Sponza: the rebuilt solver against the Three.js port (the demo's own port file and settings), on the Mac, Chrome, his own `pnpm examples` server. No code changed. His answers, as he gave them:

| Round | Check | Verdict |
|---|---|---|
| 1. Is our copy of the port honest? | The port in example 11 against the live demo | He answered about ours instead: "Ours has better darkness in the bounced area. Seems better." So this check is not answered |
| 2. Standing still | Overall brightness and colour | Ours is better |
| | The red and cyan glow | Ours is better |
| | Light leaking where it should not | Same |
| | Blotches and crawling while nothing moves | Same |
| | Sharpness | Not checked |
| 3. The scripted walk | Fuzz and boiling while moving | Same |
| | Darkness when the view turns | Same |
| | Popping | Same |
| | Light lagging behind | Same |
| 4. Free camera | Spin on the spot | Ours is better |
| | Walk through an arch into the side aisle | Same |
| | Back up against a wall, then look up | Same |
| | Run the length of the atrium | Ours is better ("port has a lot of tearing/darkness") |
| 5. Adaptive level of detail, ours only | "Cells left without a probe" with it off? | Could not tell |
| | Picture jumps when "probes N × larger" changes? | Could not tell |
| | Which would you ship? | Could not tell |
| 6. Speed | Standing still | Port is faster: ours 9 ms of a 16.63 ms frame, the port's RC compute 7.2 ms of 16.67 ms. "I'm less worried as the quality on ours is higher" |
| | During the walk | About the same |

**What it means against GOALS.md.**

- The minimum, "no worse than the port", is met on picture quality on this scene: 4 checks better, 9 the same, none worse.
- The goal, "clearly faster", is not met. Both hold 60 frames a second (a frame every 16.6 ms), so by the speed rule ours has to show more room to spare, and it shows less: 9 ms against 7.2 ms standing still.
- The two times may not cover the same work. Ours is the panel's solver time; the port's is its own "RC compute" line. Nobody has checked that they start and stop at the same places.
- Adaptive level of detail stays off by default. Dennis could not tell it on from off on this scene, which fits the still-view numbers: at the default pool Sponza never runs out of probes.

**Verified.** Nothing by me. These are Dennis's judgements by eye and the numbers he read off the panel, Apple M5 Pro, Chrome.

**Not verified.** Round 1 (that example 11's port matches the live demo). Sharpness. Whether the two timings measure the same work. Anything on Windows. Any scene but the demo's Sponza.

**Next.**

- Speed is now the gap, not quality: find where our 9 ms goes on example 11's Sponza, and make the two timings cover the same work so the comparison is fair.
- The port's `orientations` (probes split by surface direction) is still unbuilt. With ours already at or above the port's picture on every check, it has less to prove; decide after the speed work whether to build it or show it is not needed.
- A scene that does run out of probes at the default pool, so adaptive level of detail can be judged by eye.
