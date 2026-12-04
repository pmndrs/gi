# Decisions

Settled choices, one file per decision. Decisions up to 2026-12-05 are in [docs/DECISIONS.md](../DECISIONS.md), the archive, newest first; it gets no new entries. Don't reopen a settled choice inside a task: raise the conflict in your progress entry. Search both before deciding something:

```
grep -ri "<word>" docs/DECISIONS.md docs/decisions/
```

Why one file each: two pull requests that each add a decision in their own file never conflict ([the decision](2026-12-05-one-file-per-log-entry.md)).

## Adding a decision

Changing a threshold or target counts as a decision and gets a file. Name it `docs/decisions/YYYY-MM-DD-<what>.md`: the date, and a few words on the decision, lowercase with dashes. For example `docs/decisions/2026-12-05-one-file-per-log-entry.md`. Names sort by date, so `ls -r docs/decisions/2*.md` lists the newest first.

Inside, the same shape as the archive: the date heading, then one entry with the decision in bold, who decided and for which task or issue, why, and what would make us revisit it:

```
## YYYY-MM-DD

- **The decision in one sentence** (#issue or task, who). Why, with the numbers it rests on. *Revisit when:* what would change it.
```

A set of limits decided together (the limits of one new test page, say) may share one file, as bullets under the one heading. Dennis's decisions are written with his exact words.

**License approvals for assets** point at the decision's file: in `tools/assets/sources.json`, `licenseApproval.record` is the file's path, `date` its heading and `title` its bold title, alone on its line (`- **<title>**`, details on the next lines). `pnpm assets:fetch` checks the entry exists.

## Revisiting a decision

Write a new decision file that says what it replaces. Then end the old entry, in its file or in the archive, with "Replaced by docs/decisions/<file>", so a reader of the old one finds the new one.
