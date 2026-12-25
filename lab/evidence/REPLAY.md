# Reproducing the final GI-1 qualification

This is a source archive for [#291](https://github.com/pmndrs/gi/pull/291) and [#293](https://github.com/pmndrs/gi/issues/293). The measured proposal has the same packages tree as a1db4c16. The replay reconstructs each exact instrumented tree. The room and Sponza controls have different reference types. Read [the limits](PLAN.md) before running.

Copy this directory outside the source repository. Use Node 22.22.2, Python 3 with NumPy and a C++17 compiler. From an installed GI checkout, use `node tools/reference/bench-lock.ts run --lock cpu --what room-targets -- sh /path/to/evidence/targets.sh` to generate the synthetic path references inside the copy. No images or scene assets ship here.

## Source trees

Use isolated checkouts of pmndrs/gi at 1f05d5dc21c6294c942d0856490b8575136ddf5a (base) and ef8bfe7630dcae4659cbadeac76742969e88798e (draft). Start each group from its pinned commit, with locked dependencies and the established sibling links. Apply patches with `git apply --index` and commit locally for each measured state. The [collector](collect.mjs) verifies the exact committed Git tree against [the capture list](trees.json), so local commit IDs may differ. The [integration patch](lighting.patch) contains only package changes and unit tests. Test instrumentation stays in private fixtures.

| Source | Patches in order | Captures |
|---|---|---|
| Base | modules.patch, trace.patch | control1, control2 |
| Same base fixture | add constant.patch | base1, base2 |
| Draft | lighting.patch, modules.patch, trace.patch, constant.patch | proposal1, proposal2 |
| Draft | lighting.patch, fixture.patch | asset |
| Same paired fixture | add assetReverse.patch | assetReverse, first |
| Same reversed fixture | add roomReverse.patch | reverse |

Verify the generated shaders with `node --experimental-transform-types shaders.mjs /path/to/base /path/to/proposal`. The earlier four Sponza runs contributed only receiver counts and shader hashes in [earlier.json](earlier.json) for the provenance check. The older draft images for the offline gallery and historical score tables came from the previous Mac review.

## New hardware measurements

Provide all 85 files in [the asset manifest](assets.sha256.json), including Intel Sponza, curtains, 1K textures, and the generated Two-room GLB. Use a fresh directory for the reports outside the source checkout. Run one launch at a time, allowing the CPU and GPU locks to release between each pair of commands. Use a single output directory for all ten launches, in this order.

1. control1 and control2
2. base1, proposal1, proposal2 and base2
3. asset and assetReverse
4. first and reverse

For example, in the appropriate checkout run

```sh
node /path/to/evidence/collect.mjs control1 apple /path/to/results --verify
node /path/to/evidence/collect.mjs control1 apple /path/to/results
```

Select apple, intel or nvidia to match the physical adapter. The launcher enforces both benchmark locks and 18 s gaps.

Copy the ten new JSON reports into the directory with the generated references. Run `python3 -B replay.py --new` there. Keep the reports separate per adapter. The draft score tables and earlier shader and receiver records describe the original Mac run. Use matched controls on the new device. Do not treat a comparison to the historical Mac as a within-device speedup. Windows users can use a POSIX shell and a C++ compiler with CXX set.
