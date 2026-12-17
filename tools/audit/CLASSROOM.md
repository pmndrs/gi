### Classroom replay

Use the Classroom export from [setup](README.md#start-the-scenes). With the examples server running, call `node tools/audit/run.mjs 'scene=classroom&method=realtime&h=1080&merged&map&lab=lit&crops'`. Substitute `method=cascades` for Split RC. The runner adds `batch` automatically.

The amber lamp rests at (1.65, 1.45, 0.6) during timing and the 60 quiet frames. The event begins at frame zero and lasts 120 frames.

- `lab=lit` starts the normal horizontal swing with intensity 10.
- `lab=none` holds the lit lamp still.
- `lab=switch` turns the stationary lamp from 0 to 10.

The four patches are **Left desk**, **Right desk**, **Chalkboard** and **Left wall**. All stay outside the lamp silhouette in the supplied camera. `crops` stores lossless PNGs for both desks. The lamp occupies `transforms[0]` with position and quaternion and `ball` with position. Timing covers the fixed scene, with capture and readbacks afterward.
