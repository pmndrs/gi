## 2026-12-16 · #192 · X3 loads Sponza from `@pmndrs/sponza`; the committed copy and `sponza-web.ts` are gone · implementer (Opus)

Did: root devDependency `@pmndrs/sponza` 0.2.0 (exact). X3 loads its `standard/sponza.gltf` and `curtains/curtains.gltf` (`examples/together/x3-courtyard-balls/sponza-files.ts`; `standard` is Intel's geometry with 1024 textures, the closest to the old copy). `tools/examples/sponza-package.ts` serves those two folders at `<base>assets/sponza/` in dev and copies only them plus `LICENSE.txt` into the build. `place.ts` reports load progress by files (`LoadingManager`), the credit and about-page link point at the package. `x3-frame-time` loads the package by default, `VITE_X3_SPONZA_COPY` now takes a folder laid out like it, and its byte count includes each `.gltf`'s `.bin` and textures. `examples-site`'s `MAX_SPONZA_BYTES` 58 → 79 MiB (docs/decisions/2026-12-16-x3-sponza-from-pmndrs-sponza.md). Deleted: `examples/public/assets/sponza/` (`sponza-main.glb` 44,510,708 B, `sponza-curtains.glb` 15,914,168 B, `LICENSE.md` 2,327 B), `tools/assets/sponza-web.ts` and its helpers only it used (`bake-node-transforms`, `meshopt-codec-v1`, `quantize-wide-texcoords`, `texture-resolution`, each with its test), root devDependencies `@gltf-transform/core|extensions|functions` and `meshoptimizer`. `sources.json` webCopy lines, examples/README and X3's texts updated.
Verified (Mac, no GPU): `pnpm lint`, `pnpm typecheck`, `pnpm test` (176 files, 2,499 passed) pass. `PAGES_BASE=/gi/ pnpm examples:build` passes: `dist/assets/sponza/` holds `standard/`, `curtains/`, `LICENSE.txt`, 85 files, 82,063,556 B (78.26 MiB); the rest of the site 11.9 MB. The dev server answers 200 with the right types for the `.gltf`, `.bin`, an AVIF texture and `LICENSE.txt`. With gltf-transform in node, the package's `standard` base has the old copy's bounds and triangles (3,747,023 against 3,747,018); the curtains have the same bounds.
Not verified: nothing on a GPU or in a browser (the GPU was held for timings): X3 drawing the package's Sponza, the `examples-site` and `x3-frame-time` pages. Whether Pages gzips the `.bin` and `.gltf` (it gzipped `.glb`).
Numbers: files 60.42 → 82.06 MB; gzipped (`gzip -6`) about 49.3 → 70.8 MB; draws 77 → 476 (406 base + 70 curtains primitives); curtains 2.0 M → 0.52 M triangles.
Next: run X3 and the pages below on a GPU; time `x3-frame-time` on the package against the old copy (draws went up 6×); after deploy, `curl -sI -H 'Accept-Encoding: gzip' https://pmndrs.github.io/gi/assets/sponza/standard/sponza.bin`. Issue #192 can close once X3 is seen to render. The collision boxes in `place.ts` came from the unsimplified curtains; check balls still pass through the bays.

Checked on the GPU afterwards (main session, 2026-12-17, Apple M5 Pro, metal-3, headless Chrome 159, bench lock):
- `tools/examples/screenshots.ts --filter together/x3`: X3 shows Sponza's atrium with the curtains and the package's credit bottom left; 1,084 GI frames, GI mean 0.084, no errors.
- `examples-site`: PASS, site 11.34 MB, Sponza 78.26 MB (under the new 79 MiB cap).
- `x3-frame-time`, committed copy (main `f0191d50`) against the package, in the order old, new, new, old, medians per view (gallery / floor):

  | | Committed copy | `@pmndrs/sponza` standard |
  | --- | --- | --- |
  | Frame GPU ms | 8.0-8.2 / 8.1-8.4 | 8.4-8.5 / 8.1-8.2 |
  | three's render pass GPU ms | 11.6 / 11.8-12.2 | 11.6-11.7 / 10.7-10.9 |
  | CPU ms in `render` | 2.5-2.7 / 2.1-2.4 | 2.7-2.8 / 2.9-3.1 |
  | Draw calls | 150 / 143 | 785 / 694 |
  | Triangles drawn | 11.4 M | 7.1 M / 6.3 M |

  So on the Mac the GPU frame is the same, and the extra draws cost 0.2-0.7 ms of CPU a frame. Not measured: the RTX and Intel (Windows).

Timed on the RTX afterwards (main session, 2026-12-17, RTX 3060 Laptop, driver 592.00, headless Chrome 158.0.8127.109, D3D12): `x3-frame-time`, the committed copy from main `1f05d5dc` against this branch at `32665e60`. Two bench-lock holds, both VALID (0% throttled), but the card never went over 780-810 MHz today (its maximum is 2,100), so the GPU milliseconds are low-clock numbers: compare them within a hold. Medians per view (gallery / floor):

| | Committed copy | `@pmndrs/sponza` standard |
| --- | --- | --- |
| Hold 1 (old, new, new, old; the Intel GPU running a page beside it), CPU ms in `render` | 3.5-3.6 / 2.8-3.7 | 8.9-9.3 / 10.3-11.7 |
| Hold 2 (new, old; GPU and CPU locks, nothing else running), CPU ms in `render` | 3.4 / 2.4 | 6.7 / 6.1 |
| Frame GPU ms (both holds) | 18.6-19.3 / 18.7-19.1 | 12.5-13.0 / 13.9-14.4 |
| three's render pass GPU ms | 14.3-14.6 / 13.8-14.2 | 9.2-9.6 / 10.0-10.4 |
| Draw calls | 150 / 143 | 785 / 694 |

**The CPU cost is worse on Windows:** 785 draws cost about 3.3-3.7 ms more CPU a frame than 150 here (quiet hold), against 0.2-0.7 ms on the Mac; with other CPU work running it was 5-8 ms. On the GPU the package is faster here (about 5 ms less a frame, at the capped clock): it draws 7.1 M triangles to the copy's 11.4 M. At this clock the frame is still GPU-bound (13-14 ms GPU against 6-7 ms CPU), so X3's frame gets faster on this laptop; on a full-clock RTX (GPU about 2.5 times faster) the two would be close, and the CPU could become the limit. Not run: the Intel UHD; X3 by hand. Whether that is worth merging the package's 694-785 draws into fewer (by material) is Dennis's call.
