# pmndrs/gi: start here

A WebGPU-native GI platform with DDGI as its first technique (AMD GI-1.0's radiance cache is the second, on its own branch), published as `@pmndrs/gi` from the repo `pmndrs/gi` (DECISIONS 2026-11-10). The workspace folders and private package names still say `ddgi` until the radiance-cache branch merges. The core is plain WebGPU and WGSL, and engines plug in through adapters; three.js r187 is first. Sibling libraries: `@pmndrs/upscaler`, `@pmndrs/denoiser`.

## Read in this order

1. **This file.**
2. **[TASKS.md](TASKS.md):** find your task row. It is your scope.
3. **The files your task row links,** plus the matching sections of [SPEC.md](SPEC.md) (what and why) and [PLAN.md](PLAN.md) (order, and how "done" works).
4. **The last few progress entries for your task,** in [progress/](progress/README.md) and, before 2026-12-05, in [PROGRESS.md](PROGRESS.md): what the previous agent did and left.
5. **Notes, in [docs/notes/](docs/notes/README.md) and [docs/NOTES.md](docs/NOTES.md):** facts already learned. Search both before you investigate something.
6. **Decisions, in [docs/decisions/](docs/decisions/README.md) and [docs/DECISIONS.md](docs/DECISIONS.md):** settled choices. Don't reopen them inside a task. Raise a conflict in your progress entry instead.

## When you finish a session

Each progress entry, note and decision is a new file of its own, never an edit to the top of a shared file: every pull request that added to the same file conflicted with all the others on GitHub. `PROGRESS.md`, `docs/NOTES.md` and `docs/DECISIONS.md` are the archive up to 2026-12-05 and get no new entries.

1. Add a progress entry as a new file, `progress/YYYY-MM-DD-<task>-<what>.md`, using the template in [progress/README.md](progress/README.md). Say plainly what you verified, on which device and browser, and what you didn't.
2. Update your task's status in TASKS.md (`review` when you think it's done; the main session marks `done`).
3. Add any durable fact as a new note, `docs/notes/YYYY-MM-DD-<topic>-<what>.md` ([docs/notes/README.md](docs/notes/README.md)).
4. Put numbers in your progress entry or `bench/results/*.csv`. Never in new report files.

## Rules

- **Stay inside your task.** Note anything else you find under "Next" in your progress entry.
- **Respect the boundaries:** the platform (`packages/core`) and the techniques (`packages/ddgi`, `packages/cache`) never import an engine; `packages/three` never imports a technique; no package reaches into another's files (import it by name, through its `exports`). Lint enforces all three.
- **Readable code:** normal formatting, names that say what they are, and comments that explain *why*. No minified one-liners, magic parameter indices or test hooks in production shaders.
- **Verify GPU work on a real GPU** with `pnpm test:gpu` and say which adapter. "It builds" is not "it works".
- **No checks that only check other reports.** No byte-identical-repeat requirements, since temporal DDGI is stochastic.
- **Changing a threshold or target is a decision:** add it as a new file in `docs/decisions/` with the reason ([docs/decisions/README.md](docs/decisions/README.md)).
- **Plain language** in docs, UI text and status: Dennis reads these.

## Agents

Subagent definitions are in [.claude/agents/](.claude/agents/). [PLAN.md](PLAN.md#how-work-flows) lists which agent does what.

The main session (strongest model) owns design, task breakdown and review. Cheaper agents do scoped work.
