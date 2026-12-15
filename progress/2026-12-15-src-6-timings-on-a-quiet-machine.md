## 2026-12-15 · #157, SRC.6 · timings and flicker again with the machine mostly to itself · main session (Claude Fable 5.2)

Did: no code. Ran `rc-split-sponza-timing` three times (five arms, two rounds each) and `viewer-split-rc-budget` four times a scene with `bounceFromScreenProbes` off and on. Corrected the flicker line in `docs/notes/2026-12-14-split-rc-bounce-from-screen-probes.md` and in the 2026-12-14 progress entry.
Verified: Apple M5 Pro, metal-3, headless Chrome, through the bench lock. All runs PASS. Three of the six timing rounds were clean (they agree within 0.1 ms); the other three read 1.5 to 2 times slower on every arm, so something else used the GPU during them and they are left out. No other GPU job was running at the start or end of any run.
Not verified: the times at the display's rate, which varied by 2 ms between rounds and say nothing. Windows. Anything by eye.
Numbers, clean rounds, back to back, whole frame then solver, ms:
- Standing still: port (its shadow map) 5.05 to 5.09, 3.74 to 3.75. Rebuilt with the shadow map 5.04 to 5.06, 3.77. Port with shadow rays 6.71 to 6.86, 5.40 to 5.44. Rebuilt (shadow rays, the default) 6.10 to 6.17, 4.84 to 4.85. Rebuilt with bounce from screen probes 6.16 to 6.25, 4.85 to 4.86.
- Walking: port 4.62 to 4.66, 3.43 to 3.45. Rebuilt with the shadow map 4.46 to 4.71, 3.28. Port with shadow rays 6.18 to 6.42, 4.96 to 5.03. Rebuilt 5.49 to 5.64, 4.30 to 4.34. Rebuilt with bounce from screen probes 5.48 to 5.57, 4.29 to 4.33.
- So, like for like: with the shadow map the two are level standing still and ours is 0.15 ms ahead in the solver walking; with shadow rays ours is 0.6 to 0.7 ms ahead. Same as the 2026-12-11 numbers.
- Flicker, off then on: two-room 0.00133 to 0.00143, 0.00136 to 0.00141. Sponza 0.01019 to 0.01034, 0.01003 to 0.0106. Cornell 0.01221 to 0.01389, 0.01176 to 0.0122. No change from the setting.
Next: "clearly faster than the port" is not met like for like; the remaining gap to it is in the tracing itself. The default for `bounceFromScreenProbes` still waits on Dennis's eye in motion.
