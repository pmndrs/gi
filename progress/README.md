# Progress log

One file per work session on a task. This is how agents hand work to each other across contexts, so write for someone with no memory of the conversation. Entries up to 2026-12-05 are in [PROGRESS.md](../PROGRESS.md), the archive, newest first; it gets no new entries.

Why one file each: every pull request used to add an entry at the top of PROGRESS.md, and GitHub's merge button reports two branches that insert at the same line as a conflict, so each merge put every other open pull request into conflict. Two pull requests that each add their own file never touch the same file ([the decision](../docs/decisions/2026-12-05-one-file-per-log-entry.md)).

## Adding an entry

Name the file `progress/YYYY-MM-DD-<task>-<what>.md`: the date, the task or issue (`t2-4`, `src-5d`, `issue-164`), and a few words on what the session did, lowercase with dashes. For example `progress/2026-12-05-issue-164-one-file-per-entry.md`. A second session on the same task and day adds `-2`. Names sort by date; within a day they sort by name, not by time.

Template, under 15 lines:

```
## YYYY-MM-DD · T0.x or #issue · what the session did · agent (model)

Did: what changed, with file paths.
Verified: the command or check, and its result. Say which device and browser.
Not verified: anything not checked, and why.
Numbers: the measurements, or a link to the CSV rows.
Next: what's left or blocked, and who should take it.
```

Rules:

- "Verified" means you ran it and saw it pass. "It builds" is not "it works".
- Keep numbers here or in `bench/results/*.csv`. Don't create report files.
- If you learned something that will matter again, add a note too ([docs/notes/](../docs/notes/README.md)).
- Fix your own entry in its file while your pull request is open. After it merges, add a new entry rather than editing an old one.

## Reading the log

The folder is the combined view: file names sort by date, and each file starts with the same heading line the archive uses.

- The newest entries: `ls -r progress/2*.md | head`.
- One task's entries, newest first: `grep -l "T2.4" progress/2*.md | sort -r`, then the archive: `grep -n "^## .*T2.4" PROGRESS.md`.
- The whole log in one file, newest first, if you want it: `cat $(ls -r progress/2*.md) PROGRESS.md`.
