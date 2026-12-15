# Sponza (Intel New Sponza, with the curtains add-on): licence

`sponza-main.glb` and `sponza-curtains.glb` are a compressed web copy of two packages from Intel's Sample Library, made for example X3 (`examples/together/x3-courtyard-balls`). They are not this repository's MIT code.

- **`sponza-main.glb`:** Sponza 2022 Scene commissioned by Frank Meinl, sponsored by Anton Kaplanyan. Intel Sample Library, base package.
- **`sponza-curtains.glb`:** the curtains add-on, by the Sponza Addon Package Crew (Katica Putica, Cristiano Siqueira, Timothy Heath, Justin Prazen, Sebastian Herholz, Bruce Cherniak, Anton Kaplanyan), for Intel's Sample Library. It builds on the Sponza 2022 Scene above.

**Licence:** the licence text in both packages is [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/legalcode) (CC BY 4.0), with Intel's preface: "For personal use and educational use. Limited commercial use for marketing and print purposes."

**Source:** Intel's Sample Library, "Sponza" samples page ([archived copy, 2025-12-06](https://web.archive.org/web/20251206023318/https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html)); packages `main_sponza.zip` and `pkg_a_curtains.zip`.

**Changes made:** the textures were reduced to 1024 × 1024 (`tools/assets/convert/gltf-downsize-textures.py`), and those of the 14 materials that X3 never shows at that resolution (the upper columns, ceilings, roof, doors, window frames and ornaments) to 512 × 512 (#192); then the normal maps re-encoded as near-lossless WebP and every other texture as lossy WebP, duplicate data merged and vertices welded, meshes with the same material joined into one draw (#192), texture coordinates outside [0, 1] stored as 16-bit integers where they fit (#192), and the geometry quantized and compressed with meshopt (`KHR_meshopt_compression`, codec version 1, #192). `tools/assets/sponza-web.ts` rebuilds both files from the downloaded packages. The record of the decision to publish this copy is `docs/DECISIONS.md`, 2026-11-29 (and 2026-12-05, `docs/decisions/2026-12-06-sponza-copy-joins-every-node.md` `docs/decisions/2026-12-06-sponza-copy-halves-unseen-textures.md` and `docs/decisions/2026-12-09-sponza-copy-meshopt-codec-v1.md` for how it is compressed now).
