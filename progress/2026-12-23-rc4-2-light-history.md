## 2026-12-23 · RC4.2 · Lighting after a gap · Codex

- The cache now checks the last combined image against the screen size and frame sequence before SSGI reads it. A reset or skip also invalidates the running means.
- Run the GPU suite with `--filter radiance-cache-light-history`. The fixture keeps depth and normals fixed and uses black albedo to isolate the supplied light.
- On Chrome 159 with Apple Metal 3 the combined development build returned near-field means of 3.977 cold and 3.975 warm. Both reset and gap returned zero. Omitting required host input was rejected.
- The control covers a static receiver. Motion with depth loss and other adapters need independent checks.
