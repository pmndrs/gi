# Notes: facts worth not relearning

One file per fact. Notes up to 2026-12-05 are in [docs/NOTES.md](../NOTES.md), the archive, grouped by topic; it gets no new bullets. Check both before you investigate something:

```
grep -ri "<word>" docs/NOTES.md docs/notes/
```

Why one file each: the same as for the progress log. Two pull requests that each add a note in their own file never conflict ([the decision](../decisions/2026-12-05-one-file-per-log-entry.md)).

## Adding a note

Add a note when something cost you time. Name the file `docs/notes/YYYY-MM-DD-<topic>-<what>.md`: the date you learned it, a topic word from the list below, and a few words on the fact, lowercase with dashes. For example `docs/notes/2026-12-05-tooling-github-ignores-merge-drivers.md`.

Inside, the archive's topic heading, then the fact as one bullet with a bold lead and its source, as in the archive:

```
## Tooling and environment

- **The fact in a few words.** What happened, what to do about it. Source: the task or issue, the file:line, the device.
```

A few closely related facts learned together may share one file, as bullets under the one heading.

| Topic word | The archive's heading |
| --- | --- |
| `three` | three.js (r187) |
| `babylon` | Babylon.js |
| `three-mesh-bvh` | three-mesh-bvh |
| `webgpu` | WebGPU |
| `tooling` | Tooling and environment |
| `assets` | Test assets |
| `references` | Ground-truth renderers |
| `sky` | Sky |
| `scene-copy` | Platform scene copy |
| `texture-store` | Texture store |
| `tracing` | Tracing (measured) |
| `ddgi` | DDGI (measured lessons) |
| `split-rc` | Split Radiance Cascades |
| `radiance-cache` | Radiance cache (measured lessons) |

A fact that fits none of them gets a new short topic word and heading.

## Fixing a note

Fix or delete notes that turn out wrong. A note in this folder: edit or delete its file. A bullet in the archive: a one-line fix in place is fine (edits to different lines rarely conflict); for anything longer, write a new note and end the old bullet with "Replaced by docs/notes/<file>".
