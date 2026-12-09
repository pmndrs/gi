# RESUME: issue #192 (X3's Sponza copy under 50 MB), paused 2026-12-09

Paused on the coordinator's instruction (Dennis travelling). WIP branch `fix/issue-192-sponza-size`, from origin/main 1dbbe407. No PR opened. Delete this file before the real PR.

## Where it stands

Current copy on main: 64,262,632 B (47,141,672 main + 17,120,960 curtains), 77 draws.
Breakdown: normal maps 18.8 MB (25 maps, near-lossless WebP 60), base colour 3.3 MB, metal/rough 3.2 MB, geometry 38.8 MB
(TEXCOORD 11.4, POSITION 10.5, indices 6.5, NORMAL 5.4, TANGENT 5.0).

### Measured so far (scratch, not committed)
- **GitHub Pages already gzips the .glb** (`content-encoding: gzip` on pmndrs.github.io/gi/assets/sponza/*.glb). So today's download is about
  49.27 MB (gzip -9: main 36,280,232 + curtains 12,985,778). Brotli would be 41.69 MB, but headless Chrome 158 has no
  `DecompressionStream('brotli')` (gzip/deflate only), so a self-unpacked brotli copy needs a JS/wasm decoder. Not pursued.
- **Lead A, done (code in this commit): meshopt codec v1 under KHR_meshopt_compression** (`tools/assets/meshopt-codec-v1.ts`, step 7 of
  sponza-web.ts). Lossless: decoded data byte-identical; renders identical to the old copy (Intel UHD, scratch page, 0.00 difference).
  File 64.26 → 60.91 MB (main 44,706,748, curtains 16,204,152). BUT after gzip it is the same download (main 36,236,027,
  curtains 13,030,782): it shrinks the file in git, not the transfer.
- **Lead B, code in this commit, maybe drop: signed 16-bit texture coordinates for float sets that fit [-1, 1] after whole-repeat moves**
  (`tools/assets/quantize-wide-texcoords.ts`, in step 3). Only 0.5 MB on top of A (60,405,416 B at 13 bits, 60,424,876 at 16 bits;
  prefer 16 bits: 0.03-texel step for 19 KB). The big float set, curtain_01 (575,932 vertices, u -0.0000..1.0005, v -0.0267..1.0032),
  can't fit [-1, 1] by whole repeats; only KHR_texture_transform could take it (GLTFLoader clones textures for that; GI's convert.ts
  does read texture.matrix). Not rendered yet.
- **Normal maps, texture-level only** (4 kept maps, mean angle vs source PNG): near-lossless 60 (now) 6.27 MB / 0.86 deg;
  nl40 4.87 MB / 1.63 deg; nl20 3.63 MB / 3.10 deg; lossless 9.28 MB. AVIF 4:4:4 is worse per byte (q90 4.04 MB / 2.59 deg,
  curtain q90 4.0 deg mean). Not rendered yet. Any of these is a quality-for-size trade: Dennis's call, not to ship silently.
- Rough total even with A + B + nl20 + AVIF colour maps is about 51 MB: under 50 MB isn't reachable without visible trades
  (or a gzip-wrapped file, which only games the file size since Pages gzips anyway). Expect "Part of #192".

### Scratch tools (local only, in ignored `bench/screenshots/issue-192-size/`)
- `scratch-192-compare-page/`: render-compare page (move back to `tools/gpu/pages/scratch-192-compare/` to run; never commit). Views
  curtain, curtain-near, colonnade, gallery, floor, column, x3-default; reference = uncompressed 1k gltf via `/__downloads/`.
  Run: `VITE_SPONZA_COPY_ROOT=<abs>/bench/screenshots/issue-192-size/copies VITE_SPONZA_COPIES=baseline,v1 pnpm test:gpu --gpu intel
  --filter scratch-192-compare --json <file>` then `node scripts/summarize.mjs <file> <crop folder>`. Don't let the runner print to a
  tool (data is 16 MB of crops). Intel result, baseline (= main's copy) vs uncompressed: curtain 2.74, curtain-near 4.15, colonnade 1.58,
  gallery 1.71, floor 1.78, column 2.88 (of 255); v1 identical.
- `scripts/`: breakdown.mjs, codec-v1-trial.mjs, apply-v1.ts, uv-ranges.ts, normal-map-trial*.mjs, build-variants.sh.
- `copies/`: baseline (= main), v1, uv13, uv16, pr188 (#188's 448-draw copy from 536af1c2). nl40 build was killed mid-run (incomplete).

## Next
1. Remove the temporary env hooks in `tools/assets/sponza-web.ts` (`SPONZA_NL`, `SPONZA_COLOR_FORMAT`, `SPONZA_COLOR_QUALITY`,
   `SPONZA_WIDE_TEXCOORD_BITS`); set the wide texcoord bits to 16; rewrite the file's header comment for steps 3 and 7.
2. Decide on lead B (keep for 0.5 MB, or drop the module). Render it on the scratch page first.
3. Build and render nl40 / nl20 / AVIF colour variants (`build-variants.sh "nl40 SPONZA_NL=40" ...`), report numbers, leave as Dennis's call.
4. Regenerate `examples/public/assets/sponza/` (junction script `.junction-192.cjs`, untracked), lower `MAX_SPONZA_BYTES` in
   `tools/gpu/pages/examples-site/main.ts` (62 → about 58-59 MiB), decision file, LICENSE.md "changes", examples/README and X3's
   "about 64 MB" loading text.
5. Tangent check (#188/#199 measure) on the new copy: geometry is decoded-identical except the re-quantized UV sets, so tangents are unchanged.
6. `x3-frame-time` page (new, untested): run once on Intel for correctness, then RTX timing holds (denoiser FIFO lock first, then bench lock;
   respect `quiet-run-waiting.flag`): copies main (77 draws), new, pr188 (448 draws), interleaved, VALID holds only, ~30 min. CSV rows
   `x3frame/...` in bench/results/timing.csv + README section.
7. `examples-site` on RTX (one hold) and Intel; lint, typecheck, test; progress entry, note (Pages gzips .glb; codec v1 vs gzip), PR.

Leftover temp folders from killed sponza-web runs may be in %TEMP% (`sponza-web-*`, three found; at least one is this session's). Not deleted.
