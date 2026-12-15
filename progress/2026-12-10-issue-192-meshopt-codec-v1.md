## 2026-12-10 · #192 · X3's Sponza copy: meshopt codec v1 and 16-bit wide texture coordinates, 64.26 → 60.42 MB · implementer (Opus 5.5)

Did: Two lossless steps in `tools/assets/sponza-web.ts`:
- step 7, `tools/assets/meshopt-codec-v1.ts`: re-encodes the vertex streams with meshoptimizer 1.1.1's codec version 1 under `KHR_meshopt_compression`;
- in step 3, `tools/assets/quantize-wide-texcoords.ts`: signed 16-bit for texture-coordinate sets outside [0, 1] that fit after whole-repeat moves.

Also:
- The copy is regenerated (sponza-main 44,510,708 B, curtains 15,914,168 B), and `MAX_SPONZA_BYTES` goes 62 → 58 MiB (`docs/decisions/2026-12-09-sponza-copy-meshopt-codec-v1.md`).
- New manual page `tools/gpu/pages/x3-frame-time`: X3's frame from X3's code, any build of the copy through `VITE_X3_SPONZA_COPY`. `loadSponza` takes an optional file list.

Verified:
- `pnpm lint`, `pnpm typecheck`, `pnpm test` (172 files, 2454 passed). That includes 8 new unit tests (decoded streams equal, headers 0xa1, filters kept, wraps respected).
- Geometry decodes byte-identical to main's copy: 355 of 359 lists. The other 4 are texture coordinates moved by whole repeats, within 0.016 texel.
- Renders of six views against the uncompressed 1k conversion are equal to main's copy to 0.01 of 255 (Intel UHD 770, headless Chrome 158, a scratch page; numbers in the PR).
- `examples-site` passes on the RTX 3060 Laptop with the built site (PAGES_BASE=/gi/).
- `x3-frame-time` passes on both GPUs.

Not verified:
- No VALID timing. Both RTX holds were INVALID for thermal throttling: h1 45.2% of loaded samples, SM median 1,732 MHz, loaded 61-87 C; h3 78.8%, 900 MHz, each run started at 57 C, examples-site ran in it. No other GPU user was seen. The 30-minute box ran out.
- The tangent angle check wasn't re-run (the geometry is identical, so #199's numbers stand).
- `examples-site` on Intel.
- The texture options (near-lossless 40/20, AVIF colour; the only build under 50 MB is 49.39 MB) are measured but left to Dennis.

Numbers: x3-frame-time, information only (INVALID holds, so not in `timing.csv`). Gallery frame GPU ms:
- main 8.7/8.8/8.4/8.7;
- new 8.5/8.5/8.7/8.5;
- #188's copy 7.3/7.35/7.15/7.1.

CPU ms in render: about 2.3 for main and new, about 5.7 for #188. Draw calls: 150 for main and new, 732 for #188. Gzipped download: 49.27 → 48.91 MB. Pages gzips `.glb` (`docs/notes/2026-12-09-assets-sponza-copy-download-is-gzipped.md`).

Next:
- Dennis picks a texture option, or none.
- A VALID x3-frame-time hold, when the laptop is cool: run one copy pair per hold.
- `curtain_01`'s UVs need `KHR_texture_transform` to quantize.
